"""Total drag for the DrivAerNet++ test cars: the car Transolver's pressure drag plus a friction model.

The car Transolver predicts surface pressure only, so its drag is pressure drag, about 90 percent of a car's total.
The rest (mostly skin friction) is estimated here by a small model fitted on the difference between the dataset's
total drag coefficient and the pressure drag integrated from the CFD surface pressure:

    friction = Cd_total (dataset) - Cd_pressure (CFD surface pressure, our integration)
    Cd_total (AI) = Cd_pressure (car Transolver) + friction (model)

The friction model is a ridge regression on the car's configuration, read from its design id (body style E, F or N;
underbody S or D; wheel and mirror variants), and its frontal area. It never sees the Transolver's predictions.

Honest testing:
  * 1,154 test cars (pressure from the stored 32,000 point samples): 5 fold out of fold friction predictions.
  * 150 test cars at full resolution: friction model fitted on the other 1,004 test cars, never on these 150.
The pressure model never saw any test car. The friction labels come from the test cars because the training cars'
CFD pressure integrals live in the Kaggle preprocessing output (meta.json), not in this repository; refitting on the
training split is a possible refinement and is noted in the results.

Note on the ceiling: the dataset's own drag coefficients scatter by about 0.006 over their converged iterations
(mean "Std Cd"), so no model can match them much more closely than that.

    python 7_Code/cars3d/total_drag.py
Writes NeuraFlow_Studio/docs/results/evals/cars3d_total_drag.json,
       7_Code/cars3d/results/total_drag_per_car.csv,
       NeuraFlow_Studio/docs/results/figures/cars3d_total_drag.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
EVALS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "evals"
FIGS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "figures"
TOKENS = ["D", "E", "F", "N", "S", "WM", "WW", "WWC", "WWS"]   # configuration tokens found in the design ids


def features(cid: str, area: float) -> list[float]:
    t = cid.split("_")[:-1]
    return [1.0 if k in t else 0.0 for k in TOKENS] + [float(area)]


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def stats(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    e = np.abs(p - y)
    return {"n": int(len(y)), "r2": r2(y, p), "mae": float(e.mean()), "mean_abs_pct": float(100 * np.mean(e / y)),
            "median_abs_pct": float(100 * np.median(e / y)), "mean_signed_pct": float(100 * np.mean((p - y) / y))}


def model():
    return RidgeCV(alphas=np.logspace(-4, 2, 25))


def main():
    per = [r for r in csv.DictReader(open(RES / "test_per_car.csv")) if r["cd"] and r["cdp_full"] and r["cdp_pred"]]
    full = [r for r in csv.DictReader(open(RES / "test_full_resolution.csv"))
            if r["cd"] and r["cdp_true"] and r["cdp_pred"]]
    cid = [r["cid"] for r in per]
    X = np.array([features(r["cid"], r["frontal_area"]) for r in per])
    cd = np.array([float(r["cd"]) for r in per])
    cdp_cfd = np.array([float(r["cdp_full"]) for r in per])
    cdp_ai = np.array([float(r["cdp_pred"]) for r in per])
    friction = cd - cdp_cfd

    # 1) all 1,154 test cars, out of fold friction
    oof = np.zeros(len(per))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        oof[te] = model().fit(X[tr], friction[tr]).predict(X[te])
    samples = {"pressure_only_vs_total": stats(cd, cdp_ai), "ai_total": stats(cd, cdp_ai + oof),
               "cfd_pressure_plus_friction_model": stats(cd, cdp_cfd + oof), "friction_model": stats(friction, oof),
               "ai_pressure_vs_cfd_pressure": stats(cdp_cfd, cdp_ai)}

    # 2) 150 cars at full resolution, friction model fitted on the other test cars
    fids = {r["cid"] for r in full}
    keep = np.array([c not in fids for c in cid])
    m150 = model().fit(X[keep], friction[keep])
    Xf = np.array([features(r["cid"], r["frontal_area"]) for r in full])
    fr_f = m150.predict(Xf)
    cd_f = np.array([float(r["cd"]) for r in full])
    cdp_cfd_f = np.array([float(r["cdp_true"]) for r in full])
    cdp_ai_f = np.array([float(r["cdp_pred"]) for r in full])
    full_res = {"pressure_only_vs_total": stats(cd_f, cdp_ai_f), "ai_total": stats(cd_f, cdp_ai_f + fr_f),
                "cfd_pressure_plus_friction_model": stats(cd_f, cdp_cfd_f + fr_f),
                "ai_pressure_vs_cfd_pressure": stats(cdp_cfd_f, cdp_ai_f)}

    # the model used in the Studio: fitted on all test cars; the viewer shows out of fold values for its cars
    final = model().fit(X, friction)
    out = {
        "what": "total drag = car Transolver pressure drag + friction model (ridge on configuration and frontal area)",
        "friction_label": "dataset total Cd minus Cd from the CFD surface pressure (our integration)",
        "friction_mean": float(friction.mean()), "friction_sd": float(friction.std()),
        "friction_share_of_total_mean": float(np.mean(friction / cd)),
        "label_scatter_note": "dataset Cd scatters by about 0.006 over converged iterations (mean Std Cd)",
        "test_1154_samples": samples, "test_150_full_resolution": full_res,
        "final_model": {"features": TOKENS + ["frontal_area"], "coef": final.coef_.tolist(),
                        "intercept": float(final.intercept_), "alpha": float(final.alpha_)},
        "limits": "friction labels come from the test cars (out of fold); refitting on the training split needs the "
                  "Kaggle preprocessing output; the friction model explains little of the variation (label scatter)",
    }
    EVALS.mkdir(parents=True, exist_ok=True)
    (EVALS / "cars3d_total_drag.json").write_text(json.dumps(out, indent=1))
    pos = {c: i for i, c in enumerate(cid)}
    with open(RES / "total_drag_per_car.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cid", "cd_dataset", "cdp_cfd", "cdp_ai", "friction_oof", "cd_total_ai", "full_resolution",
                    "cdp_ai_full", "cd_total_ai_full"])
        ffull = {r["cid"]: (float(r["cdp_pred"]), float(v)) for r, v in zip(full, fr_f)}
        for c in cid:
            i = pos[c]
            fa = ffull.get(c)
            w.writerow([c, cd[i], cdp_cfd[i], cdp_ai[i], oof[i], cdp_ai[i] + oof[i], int(fa is not None),
                        fa[0] if fa else "", (fa[0] + fa[1]) if fa else ""])
    plot(cd_f, cdp_ai_f, cdp_ai_f + fr_f)
    print(json.dumps({"1154": samples["ai_total"], "150": full_res["ai_total"],
                      "150_ceiling": full_res["cfd_pressure_plus_friction_model"]}, indent=1))


def plot(cd, cdp, tot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lo, hi = 0.18, 0.36
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
    ax.scatter(cd, cdp, s=12, color="#9aa5b1", label="AI pressure drag only")
    ax.scatter(cd, tot, s=12, color="#1b4f72", label="AI pressure drag + friction model")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("total drag coefficient, DrivAerNet++ CFD")
    ax.set_ylabel("predicted drag coefficient")
    ax.set_title("150 unseen test cars at full resolution", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color="#eaecee", lw=0.5)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "cars3d_total_drag.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
