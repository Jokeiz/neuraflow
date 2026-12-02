"""How well do the design parameters alone predict lift and drag? A baseline for the surrogate.

The AirfRANS designs are NACA sections at a Reynolds number and an incidence, so a small model
on those few numbers can be trained on the 800 training cases' coefficients (the benchmark's own
values, from the truth table) and scored on the same 200 test cases as the surrogate. It knows
nothing about the flow field and only works inside one parametric family, which is exactly why
it is the right yardstick for the coefficients: if it beats the field model on drag, the Studio
should use it next to the field model rather than pretend otherwise.

    python scripts/airfoil_parametric_baseline.py --truth docs/results/evals/airfrans_truth.json \
        --surrogate docs/results/evals/eval_v1_best_rows.json --out docs/results/airfoil_parametric_baseline.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.geometry.naca import NacaSection  # noqa: E402

FEATURES = ("aoa_deg", "log10_reynolds", "thickness", "max_camber", "camber_position", "five_digit")


def features(row: dict) -> list[float]:
    sec = NacaSection(tuple(row["naca"]))
    mc, mp = sec.max_camber()
    return [row["aoa_deg"], math.log10(row["reynolds"]), sec.thickness_ratio, mc, mp, float(len(row["naca"]) == 4)]


def scores(t, p) -> dict:
    from scipy.stats import spearmanr
    t, p = np.asarray(t), np.asarray(p)
    mae = float(np.abs(p - t).mean())
    return {"r2": float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()), "mae": mae,
            "rel": mae / float(np.abs(t).mean()), "median_abs_rel": float(np.median(np.abs(p - t) / np.abs(t))),
            "spearman": float(spearmanr(t, p).statistic)}


def ranking(cl_t, cd_t, cl_p, cd_p) -> dict:
    from scipy.stats import spearmanr
    ld_t, ld_p = np.asarray(cl_t) / np.abs(cd_t), np.asarray(cl_p) / np.abs(cd_p)
    top = {str(k): len(set(np.argsort(-ld_t)[:k]) & set(np.argsort(-ld_p)[:k])) / k for k in (5, 10, 20, 50)}
    return {"ld_spearman": float(spearmanr(ld_t, ld_p).statistic), "top_k": top}


def gp(X, y, Xt):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(X)
    m, sd = y.mean(), y.std()
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) \
        + WhiteKernel(1e-3, (1e-8, 1))
    g = GaussianProcessRegressor(k, n_restarts_optimizer=1, random_state=0).fit(s.transform(X), (y - m) / sd)
    mu, st = g.predict(s.transform(Xt), return_std=True)
    return mu * sd + m, st * sd, g.kernel_


def gbm(X, y, Xt):
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = [HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=5,
                                       early_stopping=False, random_state=s).fit(X, y).predict(Xt) for s in range(5)]
    return np.mean(P, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="docs/results/evals/airfrans_truth.json")
    ap.add_argument("--surrogate", default="", help="evaluation rows of a surrogate on the same test cases")
    ap.add_argument("--out", default="docs/results/airfoil_parametric_baseline.json")
    ap.add_argument("--studies", default="", help="comma separated study JSONs whose verified designs to check")
    a = ap.parse_args()
    rows = json.loads(Path(a.truth).read_text())["rows"]
    tr = [r for r in rows if "full_train" in r["splits"]]
    te = [r for r in rows if "full_test" in r["splits"]]
    X, Xt = np.array([features(r) for r in tr]), np.array([features(r) for r in te])
    res = {"n_train": len(tr), "n_test": len(te), "features": FEATURES}
    cd_t = np.array([r["cd"] for r in te])
    cl_t = np.array([r["cl"] for r in te])
    lcd, lcd_sd, k_cd = gp(X, np.log([r["cd"] for r in tr]), Xt)
    cl_g, cl_sd, k_cl = gp(X, np.array([r["cl"] for r in tr]), Xt)
    cd_g = np.exp(lcd)
    res["gp"] = {"cd": scores(cd_t, cd_g), "cl": scores(cl_t, cl_g), **ranking(cl_t, cd_t, cl_g, cd_g),
                 "kernel_cd": str(k_cd), "kernel_cl": str(k_cl)}
    cd_b = np.exp(gbm(X, np.log([r["cd"] for r in tr]), Xt))
    cl_b = gbm(X, np.array([r["cl"] for r in tr]), Xt)
    res["gbm"] = {"cd": scores(cd_t, cd_b), "cl": scores(cl_t, cl_b), **ranking(cl_t, cd_t, cl_b, cd_b)}
    if a.surrogate:
        srows = {r["name"]: r for r in json.loads(Path(a.surrogate).read_text())}
        cd_s = np.array([srows[r["name"]]["pred"]["cd"] for r in te])
        cl_s = np.array([srows[r["name"]]["pred"]["cl"] for r in te])
        res["surrogate"] = {"cd": scores(cd_t, cd_s), "cl": scores(cl_t, cl_s), **ranking(cl_t, cd_t, cl_s, cd_s)}
        # the two together: drag from the parameter GP, lift from the field model
        res["field_lift_with_gp_drag"] = {**ranking(cl_t, cd_t, cl_s, cd_g)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k in ("gp", "gbm", "surrogate"):
        if k in res:
            r = res[k]
            print(f"{k:<10} Cd R2 {r['cd']['r2']:7.4f} med err {100 * r['cd']['median_abs_rel']:5.1f}%  "
                  f"Cl R2 {r['cl']['r2']:.4f}  L/D rho {r['ld_spearman']:.4f}  top10 {r['top_k']['10']:.0%}")
    if "field_lift_with_gp_drag" in res:
        print("field lift with GP drag:", res["field_lift_with_gp_drag"])
    if a.studies:
        res["verified_designs"] = verified_check(rows, a.studies.split(","))
        Path(a.out).write_text(json.dumps(res, indent=1))


def verified_check(rows, study_files) -> dict:
    """The parameter model, trained on all 1000 benchmark cases, against our own CFD runs of the
    designs the optimiser picked: an independent test in the region the benchmark covers thinly."""
    X = np.array([features(r) for r in rows])
    des = []
    for f in study_files:
        d = json.loads(Path(f).read_text())
        for v in d.get("verifications") or []:
            if v.get("verified") and v.get("converged"):
                g = v["design"]
                des.append({"study": Path(f).stem, "trial": v["trial"], "label": g.get("label"),
                            "row": {"naca": g["digits"], "aoa_deg": g["aoa_deg"], "reynolds": g["reynolds"]},
                            "cfd": v["verified"], "screened": v.get("predicted", {}),
                            "calibrated": v.get("calibrated")})
    Xv = np.array([features(x["row"]) for x in des])
    lcd, lsd, _ = gp(X, np.log([r["cd"] for r in rows]), Xv)
    cl, clsd, _ = gp(X, np.array([r["cl"] for r in rows]), Xv)
    out = []
    for i, x in enumerate(des):
        c = x["cfd"]
        o = {"study": x["study"], "trial": x["trial"], "design": x["label"], "aoa": x["row"]["aoa_deg"],
             "cd_cfd": c["cd"], "cd_gp": float(np.exp(lcd[i])), "cd_gp_sd_log": float(lsd[i]),
             "cl_cfd": c["cl"], "cl_gp": float(cl[i]), "cl_gp_sd": float(clsd[i]),
             "cd_screened": x["screened"].get("cd"), "cl_screened": x["screened"].get("cl")}
        if x["calibrated"]:
            o["cd_calibrated"] = x["calibrated"].get("cd")
            o["cl_calibrated"] = x["calibrated"].get("cl")
        out.append(o)
    err = lambda k: [abs(o[k] - o["cd_cfd"]) / o["cd_cfd"] for o in out if o.get(k) is not None]
    ld = lambda o, cl_k, cd_k: o[cl_k] / o[cd_k]
    ld_err = lambda cl_k, cd_k: [abs(ld(o, cl_k, cd_k) - ld(o, "cl_cfd", "cd_cfd")) / ld(o, "cl_cfd", "cd_cfd")
                                 for o in out if o.get(cd_k) is not None]
    summ = {"n": len(out),
            "cd_mean_abs_rel": {k: float(np.mean(err(k))) for k in ("cd_gp", "cd_screened", "cd_calibrated")
                                if err(k)},
            "ld_mean_abs_rel": {"gp": float(np.mean(ld_err("cl_gp", "cd_gp"))),
                                "screened": float(np.mean(ld_err("cl_screened", "cd_screened")))},
            "cd_within_2sd_gp": float(np.mean([abs(np.log(o["cd_cfd"] / o["cd_gp"])) <= 2 * o["cd_gp_sd_log"]
                                               for o in out]))}
    print("verified designs:", json.dumps(summ, indent=1))
    for o in out:
        print(f"  {o['study'][:14]:<14} {o['trial']:>3} {o['design']:<24} Cd CFD {o['cd_cfd']:.5f}  GP {o['cd_gp']:.5f}"
              f"  screened {o['cd_screened'] or 0:.5f}   Cl CFD {o['cl_cfd']:.3f} GP {o['cl_gp']:.3f}")
    return {"summary": summ, "designs": out}


if __name__ == "__main__":
    main()
