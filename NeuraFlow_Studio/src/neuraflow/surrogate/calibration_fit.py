"""Fitting and validating the surrogate calibrator (needs scikit-learn and scipy).

Prediction lives in neuraflow.surrogate.calibration and needs numpy only. This module
builds a calibrator from verified cases, so it can run wherever scikit-learn is: on a
laptop (scripts/fit_calibrator.py) or as a platform job on Modal (studio_app.py,
fit_calibrator_job), which is how the loop refits after each round of verification.

Calibration cases: dicts with cl_pred, cd_pred, cl_true, cd_true, aoa_deg, reynolds,
digits and thickness. Sources: the Phase 3 evaluation of the no slip Transolver on the
200 AirfRANS test cases (the Studio screening reproduces those predictions to 1e-7),
and every converged CFD verification from saved studies.

Validation written into the artefact:
  split    held out coverage over repeated random splits (GP and conformal quantiles
           fitted on 75 percent, bounds checked on the rest), overall and for the high
           lift cases (Cl_pred >= 1.2) the optimiser goes after; errors of the raw and
           the corrected predictions on the held out cases
  ranking  out of fold: whether ranking by the corrected value or the lower bound picks
           better designs than ranking by the raw prediction
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from neuraflow.geometry.naca import NacaSection
from neuraflow.surrogate.calibration import (
    BASIC,
    SHAPE,
    Calibrator,
    GPResidual,
    conformal_quantiles,
    feature_row,
)

HIGH_LIFT = 1.2          # Mondrian group edge on predicted Cl: the region optimisers go after
CLIP_CD = 0.7            # drag mean fitted to log residuals capped at a factor of two


# --------------------------------------------------------------------------- data
def phase3_cases(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        parts = r["name"].split("_")
        digits = [float(v) for v in parts[4:]]
        out.append({"source": "airfrans_test", "name": r["name"], "cl_pred": r["cl_pred"], "cd_pred": r["cd_pred"],
                    "cl_true": r["cl_true"], "cd_true": r["cd_true"], "aoa_deg": float(parts[3]),
                    "digits": digits, "thickness": NacaSection(digits).max_thickness(),
                    "reynolds": r["reynolds"]})
    return out


def study_cases(study: dict) -> list[dict]:
    out = []
    for v in study.get("verifications") or []:
        if "verified" not in v or not v.get("converged") or v["verified"].get("cd") is None:
            continue
        des = v["design"]
        out.append({"source": f"study:{study['spec']['name']}", "name": v.get("name"),
                    "cl_pred": v["predicted"]["cl"], "cd_pred": v["predicted"]["cd"],
                    "cl_true": v["verified"]["cl"], "cd_true": v["verified"]["cd"], "aoa_deg": des["aoa_deg"],
                    "digits": des["digits"], "thickness": NacaSection(des["digits"]).max_thickness(),
                    "reynolds": des["reynolds"]})
    return out


def arrays(cases: list[dict], names=SHAPE):
    X = np.array([feature_row(c["cl_pred"], c["aoa_deg"], c["thickness"], c["reynolds"], c["digits"], names)
                  for c in cases])
    r_cd = np.log(np.array([c["cd_true"] / c["cd_pred"] for c in cases]))
    r_cl = np.array([c["cl_true"] - c["cl_pred"] for c in cases])
    return X, r_cd, r_cl


# --------------------------------------------------------------------------- fitting
def fit_gp(X, y, restarts: int, seed: int = 0) -> dict:
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    mx, sx = X.mean(0), X.std(0)
    sx[sx == 0] = 1.0
    kernel = (ConstantKernel(1.0, (1e-3, 1e2)) * RBF(np.ones(X.shape[1]), (1e-2, 1e3))
              + WhiteKernel(0.1, (1e-6, 1e1)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=restarts, random_state=seed)
    with warnings.catch_warnings():
        # a length scale at its upper bound only says that feature does not matter there
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit((X - mx) / sx, y)
    k = gp.kernel_
    return {"x_mean": mx.tolist(), "x_scale": sx.tolist(), "X": X.tolist(), "y": y.tolist(),
            "length_scales": np.atleast_1d(k.k1.k2.length_scale).tolist(),
            "signal_var": float(k.k1.k1.constant_value), "noise_var": float(k.k2.noise_level),
            "_sk": gp}


def _clip(y, clip):
    return np.clip(y, -clip, clip) if clip else y


def oof_predictions(X, y, folds: int, restarts: int, seed: int, clip=None) -> tuple[np.ndarray, np.ndarray]:
    """Out of fold mean and spread, each GP refitted (on clipped targets) without its fold."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    mu, sd = np.empty(len(y)), np.empty(len(y))
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        p = fit_gp(X[train], _clip(y[train], clip), restarts, seed)
        p.pop("_sk")
        mu[test], sd[test] = GPResidual(**p).predict(X[test])
    return mu, sd


def fit_residual(X, y, alpha: float, folds: int, restarts: int, seed: int,
                 edges=(HIGH_LIFT,), clip=None) -> GPResidual:
    p = fit_gp(X, _clip(y, clip), restarts=max(restarts, 4), seed=seed)
    sk = p.pop("_sk")
    res = GPResidual(**p, alpha=alpha, group_edges=list(edges), clip=clip)
    # the numpy rebuild must agree with scikit-learn
    mx, sx = np.asarray(p["x_mean"]), np.asarray(p["x_scale"])
    mu_sk, sd_sk = sk.predict((X - mx) / sx, return_std=True)
    mu, sd = res.predict(X)
    if not (np.allclose(mu, mu_sk, atol=1e-6) and np.allclose(sd, sd_sk, rtol=1e-4)):
        raise RuntimeError("numpy GP differs from scikit-learn")
    # conformal scores use the residuals as they are, so the bounds see the full tails
    mu_o, sd_o = oof_predictions(X, y, folds, restarts, seed, clip)
    z = (y - mu_o) / sd_o
    groups = np.array([res.group(c) for c in X[:, 0]])
    res.q_lo, res.q_hi = [], []
    for g in range(len(edges) + 1):
        lo, hi = conformal_quantiles(z[groups == g], alpha)
        res.q_lo.append(lo)
        res.q_hi.append(hi)
    return res


def fit_calibrator(cases, alpha, name, model, folds=10, restarts=2, seed=0, edges=(HIGH_LIFT,),
                   names=SHAPE, clip_cd=CLIP_CD) -> Calibrator:
    X, r_cd, r_cl = arrays(cases, names)
    return Calibrator(name=name, model=model, alpha=alpha, features=tuple(names),
                      cd=fit_residual(X, r_cd, alpha, folds, restarts, seed, edges, clip_cd),
                      cl=fit_residual(X, r_cl, alpha, folds, restarts, seed + 1, edges))


# --------------------------------------------------------------------------- validation
def check(cal: Calibrator, cases: list[dict]) -> dict:
    """Coverage of the one sided bounds and error of raw and corrected predictions."""
    rows = []
    for c in cases:
        a = cal.apply(c["cl_pred"], c["cd_pred"], c["aoa_deg"], c["thickness"], c["reynolds"], c["digits"])
        ld_true = c["cl_true"] / c["cd_true"]
        rows.append({"cd_ok": c["cd_true"] <= a["cd_hi"], "cl_ok": c["cl_true"] >= a["cl_lo"],
                     "ld_ok": ld_true >= a["ld_lo"], "high_lift": c["cl_pred"] >= HIGH_LIFT,
                     "cd_err_raw": abs(c["cd_pred"] / c["cd_true"] - 1), "cd_err_cor": abs(a["cd"] / c["cd_true"] - 1),
                     "ld_err_raw": abs(c["cl_pred"] / c["cd_pred"] / ld_true - 1) if c["cl_true"] > 0.3 else None,
                     "ld_err_cor": abs(a["ld"] / ld_true - 1) if c["cl_true"] > 0.3 else None,
                     "cd_width": a["cd_hi"] / a["cd"] - 1})

    def agg(sel):
        if not sel:
            return None
        m = lambda k: float(np.mean([r[k] for r in sel if r[k] is not None]))  # noqa: E731
        return {"n": len(sel), "cover_cd_hi": m("cd_ok"), "cover_cl_lo": m("cl_ok"), "cover_ld_lo": m("ld_ok"),
                "cd_err_raw": m("cd_err_raw"), "cd_err_corrected": m("cd_err_cor"),
                "ld_err_raw": m("ld_err_raw"), "ld_err_corrected": m("ld_err_cor"),
                "cd_upper_margin": m("cd_width")}
    return {"all": agg(rows), "high_lift": agg([r for r in rows if r["high_lift"]])}


def _parallel(fn, args_list, n_jobs):
    if n_jobs == 1:
        return [fn(*a) for a in args_list]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(fn)(*a) for a in args_list)


def _ranking_fold(cases, train, test, alpha, edges, names, clip_cd, f):
    cal = fit_calibrator([cases[i] for i in train], alpha, "cv", "cv", folds=5, restarts=1, seed=f,
                         edges=edges, names=names, clip_cd=clip_cd)
    return [(int(i), cal.apply(cases[i]["cl_pred"], cases[i]["cd_pred"], cases[i]["aoa_deg"],
                               cases[i]["thickness"], cases[i]["reynolds"], cases[i]["digits"])) for i in test]


def ranking(cases, alpha, edges, names, clip_cd, folds=10, seed=0, n_jobs=1) -> dict:
    """Does acting on the calibrated numbers pick better designs? Out of fold scores for
    every case, then the rank correlation with the true L/D and the true L/D of the top
    k designs when ranked by the raw prediction, the corrected value or the lower bound."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(cases))
    jobs = [(cases, np.setdiff1d(idx, idx[f::folds]), idx[f::folds], alpha, edges, names, clip_cd, f)
            for f in range(folds)]
    a = [None] * len(cases)
    for part in _parallel(_ranking_fold, jobs, n_jobs):
        for i, v in part:
            a[i] = v
    true = np.array([c["cl_true"] / c["cd_true"] for c in cases])
    scores = {"raw": np.array([c["cl_pred"] / c["cd_pred"] for c in cases]),
              "corrected": np.array([x["ld"] for x in a]), "lower_bound": np.array([x["ld_lo"] for x in a])}
    r_cd = np.log(np.array([c["cd_true"] / c["cd_pred"] for c in cases]))
    r_cd_cor = np.log(np.array([c["cd_true"] / x["cd"] for c, x in zip(cases, a)]))
    hl = np.array([c["cl_pred"] >= HIGH_LIFT for c in cases])
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))  # noqa: E731
    keep = ("cl", "cd", "ld", "cl_lo", "cd_lo", "cd_hi", "ld_lo", "group")
    return {"spearman_ld": {k: float(spearmanr(s, true)[0]) for k, s in scores.items()},
            "top_k_true_ld": {str(k): {**{n: float(true[np.argsort(-s)[:k]].mean()) for n, s in scores.items()},
                                       "best_possible": float(np.sort(true)[-k:].mean())} for k in (5, 10, 20)},
            "log_cd_rmse": {"raw": rmse(r_cd), "corrected": rmse(r_cd_cor),
                            "raw_high_lift": rmse(r_cd[hl]), "corrected_high_lift": rmse(r_cd_cor[hl])},
            "median_abs_cd_error": {"raw": float(np.median(np.abs(np.expm1(-r_cd)))),
                                    "corrected": float(np.median(np.abs(np.expm1(-r_cd_cor))))},
            # per case out of fold numbers, for calibration plots
            "cases": [{"name": c["name"], "cl_pred": c["cl_pred"], "cd_pred": c["cd_pred"], "cl_true": c["cl_true"],
                       "cd_true": c["cd_true"], **{k: x[k] for k in keep}} for c, x in zip(cases, a)]}


def _split(cases, alpha, edges, names, clip_cd, r, idx):
    cut = int(0.75 * len(cases))
    cal = fit_calibrator([cases[i] for i in idx[:cut]], alpha, "split", "split", folds=5, restarts=1, seed=r,
                         edges=edges, names=names, clip_cd=clip_cd)
    return check(cal, [cases[i] for i in idx[cut:]])


def repeated_splits(cases, alpha, repeats, seed=0, edges=(HIGH_LIFT,), names=SHAPE, clip_cd=CLIP_CD,
                    n_jobs=1) -> dict:
    rng = np.random.default_rng(seed)
    jobs = [(cases, alpha, edges, names, clip_cd, r, rng.permutation(len(cases))) for r in range(repeats)]
    runs = _parallel(_split, jobs, n_jobs)
    out = {}
    for part in ("all", "high_lift"):
        vals = [x[part] for x in runs if x[part]]
        out[part] = {k: {"mean": float(np.mean([v[k] for v in vals])), "sd": float(np.std([v[k] for v in vals]))}
                     for k in vals[0] if k != "n"}
        out[part]["n_test_mean"] = float(np.mean([v["n"] for v in vals]))
    out["repeats"] = repeats
    return out


def _loo_one(cases, extra, i, alpha, names, clip_cd):
    others = [c for j, c in enumerate(extra) if j != i]
    cal = fit_calibrator(cases + others, alpha, "loo", "loo", folds=5, restarts=1, seed=i, names=names,
                         clip_cd=clip_cd)
    c = extra[i]
    return cal.apply(c["cl_pred"], c["cd_pred"], c["aoa_deg"], c["thickness"], c["reynolds"], c["digits"])


def active_calibration(benchmark_rows: list[dict], studies: list[dict], alpha: float = 0.1,
                       features: str = "shape", clip_cd: float | None = CLIP_CD, n_jobs: int = 1) -> dict:
    """Does feeding verified designs back in help? For each verified study design, the
    calibrator fitted on the benchmark alone (v1) is compared with one fitted on the
    benchmark plus every other verified design (leave one out), both predicting a design
    neither has seen."""
    names = SHAPE if features == "shape" else BASIC
    cases = phase3_cases(benchmark_rows)
    extra = [c for s in studies for c in study_cases(s)]
    v1 = fit_calibrator(cases, alpha, "v1", "v1", folds=5, restarts=1, names=names, clip_cd=clip_cd)
    loo = _parallel(_loo_one, [(cases, extra, i, alpha, names, clip_cd) for i in range(len(extra))], n_jobs)
    rows = []
    for c, b in zip(extra, loo):
        a = v1.apply(c["cl_pred"], c["cd_pred"], c["aoa_deg"], c["thickness"], c["reynolds"], c["digits"])
        ld = c["cl_true"] / c["cd_true"]
        rows.append({"name": c["name"], "source": c["source"], "ld_true": ld, "ld_raw": c["cl_pred"] / c["cd_pred"],
                     "ld_v1": a["ld"], "ld_v1_lo": a["ld_lo"], "ld_loo": b["ld"], "ld_loo_lo": b["ld_lo"],
                     "cd_true": c["cd_true"], "cd_raw": c["cd_pred"], "cd_v1": a["cd"], "cd_loo": b["cd"],
                     "cd_v1_hi": a["cd_hi"], "cd_loo_hi": b["cd_hi"],
                     "cl_true": c["cl_true"], "cl_raw": c["cl_pred"], "cl_v1_lo": a["cl_lo"], "cl_loo_lo": b["cl_lo"]})
    err = lambda k: float(np.mean([abs(r[k] / r["ld_true"] - 1) for r in rows])) if rows else None  # noqa: E731
    held = lambda k: int(sum(r["ld_true"] >= r[k] for r in rows))  # noqa: E731
    cd_err = lambda k: float(np.mean([abs(r[k] / r["cd_true"] - 1) for r in rows])) if rows else None  # noqa: E731
    cd_held = lambda k: int(sum(r["cd_true"] <= r[k] for r in rows))  # noqa: E731
    return {"rows": rows, "n": len(rows),
            "mean_abs_ld_error": {"raw": err("ld_raw"), "v1": err("ld_v1"), "with_feedback": err("ld_loo")},
            "ld_lower_bound_held": {"v1": held("ld_v1_lo"), "with_feedback": held("ld_loo_lo")},
            "mean_abs_cd_error": {"raw": cd_err("cd_raw"), "v1": cd_err("cd_v1"), "with_feedback": cd_err("cd_loo")},
            "cd_upper_bound_held": {"v1": cd_held("cd_v1_hi"), "with_feedback": cd_held("cd_loo_hi")}}


# --------------------------------------------------------------------------- one call
def build(benchmark_rows: list[dict], studies: list[dict] | None = None, *, name: str,
          model: str = "transolver-noslip-v1", alpha: float = 0.1, repeats: int = 30, groups: bool = True,
          features: str = "shape", clip_cd: float | None = CLIP_CD, n_jobs: int = 1,
          rows_label: str = "") -> Calibrator:
    """Validate on the benchmark cases, then fit on benchmark plus verified study cases."""
    edges = (HIGH_LIFT,) if groups else ()
    names = SHAPE if features == "shape" else BASIC
    cases = phase3_cases(benchmark_rows)
    extra = [c for s in studies or [] for c in study_cases(s)]
    validation = {"alpha_each": alpha, "group_edges_cl_pred": list(edges), "features": list(names),
                  "clip_cd": clip_cd,
                  "split": repeated_splits(cases, alpha, repeats, edges=edges, names=names, clip_cd=clip_cd,
                                           n_jobs=n_jobs),
                  "ranking": ranking(cases, alpha, edges, names, clip_cd, n_jobs=n_jobs)}
    cal = fit_calibrator(cases + extra, alpha, name, model, edges=edges, names=names, clip_cd=clip_cd)
    validation["in_sample"] = check(cal, cases + extra)
    if extra:
        validation["study_cases_in_sample"] = check(cal, extra)
    cal.validation = validation
    digest = hashlib.sha256(json.dumps(benchmark_rows, sort_keys=True).encode()).hexdigest()[:16]
    cal.data = {"benchmark_rows": rows_label, "benchmark_rows_sha256_16": digest, "n_benchmark": len(cases),
                "n_study": len(extra), "studies": [s["spec"]["name"] for s in studies or []],
                "study_cases": [c["name"] for c in extra]}
    return cal


def summary(cal: Calibrator) -> str:
    v = cal.validation
    s, rk = v["split"], v["ranking"]
    lines = []
    for part in ("all", "high_lift"):
        p = s[part]
        lines.append(f"held out ({part}, about {p['n_test_mean']:.0f} cases per split, {s['repeats']} splits): "
                     f"Cd upper bound covers {p['cover_cd_hi']['mean']:.3f}, Cl lower {p['cover_cl_lo']['mean']:.3f}, "
                     f"L/D lower {p['cover_ld_lo']['mean']:.3f} (targets {1 - cal.alpha:.2f}, "
                     f"{1 - 2 * cal.alpha:.2f}); Cd error raw {p['cd_err_raw']['mean']:.3f} -> corrected "
                     f"{p['cd_err_corrected']['mean']:.3f}; L/D error raw {p['ld_err_raw']['mean']:.3f} -> "
                     f"corrected {p['ld_err_corrected']['mean']:.3f}")
    r = lambda d, k=3: {a: round(b, k) for a, b in d.items() if isinstance(b, float)}  # noqa: E731
    lines.append(f"ranking (out of fold): Spearman L/D {r(rk['spearman_ld'])}; top 5 true L/D "
                 f"{r(rk['top_k_true_ld']['5'], 1)}; log Cd RMSE {r(rk['log_cd_rmse'])}; "
                 f"median Cd error {r(rk['median_abs_cd_error'])}")
    lines.append(f"q_cd lo {np.round(cal.cd.q_lo, 3).tolist()} hi {np.round(cal.cd.q_hi, 3).tolist()}, "
                 f"q_cl lo {np.round(cal.cl.q_lo, 3).tolist()} hi {np.round(cal.cl.q_hi, 3).tolist()}; "
                 f"length scales cd {np.round(cal.cd.length_scales, 2).tolist()}, "
                 f"cl {np.round(cal.cl.length_scales, 2).tolist()}")
    return "\n".join(lines)


def load_inputs(rows_path: Path, study_paths: list[Path]) -> tuple[list[dict], list[dict]]:
    return (json.loads(Path(rows_path).read_text()),
            [json.loads(Path(p).read_text()) for p in study_paths])
