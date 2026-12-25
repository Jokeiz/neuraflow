"""90 percent bounds for the 3D cars' drag (D4 of the December plan): split conformal intervals around the AI's
total drag (car Transolver pressure drag plus the friction model, total_drag.py) and around the Transolver's
pressure drag alone.

The score of a car is its relative error, |CFD / AI - 1|, so a bound is a percentage of the AI's own value. The
conformal quantile of n calibration scores (the ceil((n + 1) 0.9)-th smallest) gives an interval that holds for at
least 90 percent of new cars from the same population, whatever the model, if the cars are exchangeable [Vovk et
al.; Angelopoulos and Bates]. The plan was to calibrate on the official validation cars, which needs a Kaggle GPU
session to predict them; until then the 1,154 test cars are split at random into two halves, one to calibrate and
one to check, 2,000 times, and the bound shown in the Studio is calibrated on all of them. The pressure model never
saw a test car, and the friction values are out of fold (total_drag.py), so every residual is an honest one.

    python 7_Code/cars3d/drag_bounds.py
Reads  7_Code/cars3d/results/total_drag_per_car.csv (written by total_drag.py)
Writes NeuraFlow_Studio/docs/results/evals/cars3d_drag_bounds.json,
       NeuraFlow_Studio/docs/results/figures/cars3d_drag_bounds.png
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
EVALS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "evals"
FIGS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "figures"
ALPHA = 0.10
SPLITS = 2000
VIEWER_CARS = ("E_S_WWC_WM_550", "E_S_WW_WM_615", "F_D_WM_WW_1877", "F_S_WWC_WM_541", "N_S_WWC_WM_444",
               "N_S_WW_WM_256")


def conformal_quantile(scores, alpha: float = ALPHA) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    return float(s[min(n, math.ceil((n + 1) * (1 - alpha))) - 1])


def scores(y, p) -> np.ndarray:
    return np.abs(np.asarray(y, float) / np.asarray(p, float) - 1.0)


def split_check(s: np.ndarray, splits: int = SPLITS, seed: int = 0) -> dict:
    """Calibrate on a random half, check on the other half, many times."""
    rng = np.random.default_rng(seed)
    n = len(s)
    cov, q = np.empty(splits), np.empty(splits)
    for i in range(splits):
        perm = rng.permutation(n)
        cal, test = perm[: n // 2], perm[n // 2:]
        q[i] = conformal_quantile(s[cal])
        cov[i] = np.mean(s[test] <= q[i])
    return {"splits": splits, "n_calibrate": n // 2, "n_check": n - n // 2, "q_mean": float(q.mean()),
            "q_sd": float(q.std()), "coverage_mean": float(cov.mean()), "coverage_sd": float(cov.std()),
            "coverage_p05": float(np.percentile(cov, 5)), "coverage_p95": float(np.percentile(cov, 95)),
            "share_of_splits_in_88_92": float(np.mean((cov >= 0.88) & (cov <= 0.92)))}


def main():
    with open(RES / "total_drag_per_car.csv") as fh:
        rows = list(csv.DictReader(fh))
    cid = [r["cid"] for r in rows]
    cd = np.array([float(r["cd_dataset"]) for r in rows])
    cdp = np.array([float(r["cdp_cfd"]) for r in rows])
    ai_p = np.array([float(r["cdp_ai"]) for r in rows])
    ai_t = np.array([float(r["cd_total_ai"]) for r in rows])
    full = np.array([r["full_resolution"] == "1" for r in rows])
    ai_p_full = np.array([float(r["cdp_ai_full"]) if r["cdp_ai_full"] else np.nan for r in rows])
    ai_t_full = np.array([float(r["cd_total_ai_full"]) if r["cd_total_ai_full"] else np.nan for r in rows])

    out = {"what": "split conformal 90 percent bounds, relative to the AI's value: CFD within AI x (1 +/- q)",
           "alpha": ALPHA, "n_test_cars": len(rows),
           "calibration_note": "test cars split at random into halves (the validation cars need a Kaggle GPU "
                               "session to predict; planned for January 2027)"}
    for name, y, p, yf, pf in (("total", cd, ai_t, cd, ai_t_full), ("pressure", cdp, ai_p, cdp, ai_p_full)):
        s = scores(y, p)
        q_all = conformal_quantile(s)
        # the 150 cars at full resolution, with a bound calibrated on the other 1,004 cars (stored point samples)
        q_rest = conformal_quantile(s[~full])
        s_full = scores(yf[full], pf[full])
        out[name] = {"q": q_all, "q_pct": 100 * q_all, "split_check": split_check(s),
                     "mean_abs_pct": float(100 * s.mean()),
                     "full_resolution": {"n": int(full.sum()), "q_from_other_cars": q_rest,
                                         "coverage": float(np.mean(s_full <= q_rest)),
                                         "mean_abs_pct": float(100 * s_full.mean())}}
    q = out["total"]["q"]
    pos = {c: i for i, c in enumerate(cid)}
    cars = {}
    for c in VIEWER_CARS:
        if c in pos:
            i = pos[c]
            p = ai_t_full[i] if full[i] and not np.isnan(ai_t_full[i]) else ai_t[i]
            cars[c] = {"ai_total": float(p), "lo": float(p * (1 - q)), "hi": float(p * (1 + q)),
                       "cfd_total": float(cd[i]), "inside": bool(abs(cd[i] / p - 1) <= q),
                       "full_resolution": bool(full[i])}
    out["viewer_cars"] = cars
    EVALS.mkdir(parents=True, exist_ok=True)
    (EVALS / "cars3d_drag_bounds.json").write_text(json.dumps(out, indent=1))
    plot(out, scores(cd, ai_t))
    t = out["total"]
    print(json.dumps({"total_q_pct": round(t["q_pct"], 2), "split_coverage": round(t["split_check"]["coverage_mean"], 4),
                      "full_res_coverage": round(t["full_resolution"]["coverage"], 4),
                      "pressure_q_pct": round(out["pressure"]["q_pct"], 2),
                      "pressure_split_coverage": round(out["pressure"]["split_check"]["coverage_mean"], 4),
                      "viewer_inside": sum(v["inside"] for v in cars.values())}, indent=1))


def plot(out: dict, s_total: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax[0].hist(100 * s_total, bins=40, color="#9aa5b1")
    ax[0].axvline(out["total"]["q_pct"], color="black", lw=1.2)
    ax[0].set_xlabel("relative error of the AI's total drag, %")
    ax[0].set_ylabel("test cars")
    ax[0].set_title(f"90 percent bound: {out['total']['q_pct']:.1f} %", fontsize=10)
    rng = np.random.default_rng(1)
    n = len(s_total)
    cov = []
    for _ in range(out["total"]["split_check"]["splits"]):
        perm = rng.permutation(n)
        qq = conformal_quantile(s_total[perm[: n // 2]])
        cov.append(100 * np.mean(s_total[perm[n // 2:]] <= qq))
    ax[1].hist(cov, bins=30, color="#1b4f72")
    ax[1].axvline(90, color="black", lw=1.2)
    ax[1].set_xlabel("share of the held out half inside the bound, %")
    ax[1].set_title("2,000 random calibration splits", fontsize=10)
    for a in ax:
        a.grid(color="#eaecee", lw=0.5)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "cars3d_drag_bounds.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
