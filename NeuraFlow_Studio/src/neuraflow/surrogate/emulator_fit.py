"""Fitting and validating the coefficient emulator (scikit-learn for the hyperparameters).

Inputs
    the truth table built on Modal (train_app.py::prepare): the benchmark's own lift and drag
    for all 1000 AirfRANS cases, from the routine that defines them
    optionally, study results whose CFD verified designs join the training rows

Validation recorded in the artefact
    split:     hyperparameters and posterior from the official full_train (800), scored on
               full_test (200), the same 200 cases the field surrogate is scored on
    verified:  fitted on the 1000 benchmark cases only, scored on our own converged CFD runs
               of designs the optimiser picked (never seen by the emulator)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuraflow.surrogate.calibration import conformal_quantiles
from neuraflow.surrogate.emulator import FEATURES, GP, CoefficientEmulator, design_features


def truth_cases(truth: dict, split: str | None = None) -> list[dict]:
    rows = truth["rows"]
    if split:
        rows = [r for r in rows if split in r["splits"]]
    return [{"name": r["name"], "digits": r["naca"], "aoa_deg": r["aoa_deg"], "reynolds": r["reynolds"],
             "cl": r["cl"], "cd": r["cd"], "source": "airfrans"} for r in rows]


def verified_cases(study: dict) -> list[dict]:
    out = []
    for v in study.get("verifications") or []:
        if v.get("verified") and v.get("converged"):
            g = v["design"]
            out.append({"name": v.get("name"), "digits": g["digits"], "aoa_deg": g["aoa_deg"],
                        "reynolds": g["reynolds"], "cl": v["verified"]["cl"], "cd": v["verified"]["cd"],
                        "source": f"{study['spec']['name']} trial {v['trial']}"})
    return out


def _features(cases):
    return np.array([design_features(c["digits"], c["aoa_deg"], c["reynolds"]) for c in cases])


def fit_hyper(X, y, restarts: int = 2, seed: int = 0) -> dict:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    mx, sx = X.mean(0), X.std(0)
    sx[sx == 0] = 1.0
    Z = (X - mx) / sx
    t = (y - y.mean()) / (y.std() or 1.0)
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) \
        + WhiteKernel(1e-3, (1e-9, 1.0))
    g = GaussianProcessRegressor(k, n_restarts_optimizer=restarts, random_state=seed).fit(Z, t)
    kk = g.kernel_
    return {"x_mean": mx.tolist(), "x_scale": sx.tolist(),
            "length_scales": np.atleast_1d(kk.k1.k2.length_scale).tolist(),
            "signal_var": float(kk.k1.k1.constant_value), "noise_var": float(kk.k2.noise_level)}


def make_gp(X, y, hyper: dict) -> GP:
    return GP(x_mean=hyper["x_mean"], x_scale=hyper["x_scale"], X=X.tolist(), y=np.asarray(y).tolist(),
              length_scales=hyper["length_scales"], signal_var=hyper["signal_var"], noise_var=hyper["noise_var"])


def oof_scores(X, y, hyper: dict, folds: int = 10, seed: int = 0) -> np.ndarray:
    """Normalised out of fold residuals (y - mean) / sd, hyperparameters held fixed."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % folds
    s = np.zeros(len(y))
    for f in range(folds):
        tr, te = fold != f, fold == f
        mu, sd = make_gp(X[tr], y[tr], hyper).predict(X[te])
        s[te] = (y[te] - mu) / sd
    return s


def loo_scores(X, y, hyper: dict, idx) -> np.ndarray:
    """Normalised leave one out residuals of the rows idx (each predicted without itself)."""
    s = []
    for i in idx:
        keep = np.arange(len(y)) != i
        mu, sd = make_gp(X[keep], y[keep], hyper).predict(X[i:i + 1])
        s.append(float((y[i] - mu[0]) / sd[0]))
    return np.array(s)


def fit(cases: list[dict], name: str, alpha: float = 0.1, folds: int = 10, restarts: int = 2, seed: int = 0,
        hyper: dict | None = None, min_selected: int = 10) -> CoefficientEmulator:
    """Hyperparameters, posterior, conformal multipliers and training box.

    The multipliers come from out of fold residuals over all rows. Designs an optimiser picked are
    not drawn like the benchmark: there the emulator is a little optimistic (6 October: drag 0.6
    to 1.4 percent low on its own optima, bounds missed). So when at least min_selected verified
    designs are among the rows, their leave one out residuals get their own multipliers and each
    bound uses the wider of the two (selection aware bounds)."""
    X = _features(cases)
    lcd = np.log([c["cd"] for c in cases])
    cl = np.array([c["cl"] for c in cases])
    h = hyper or {"log_cd": fit_hyper(X, lcd, restarts, seed), "cl": fit_hyper(X, cl, restarts, seed)}
    q = {}
    q["cd_lo"], q["cd_hi"] = conformal_quantiles(oof_scores(X, lcd, h["log_cd"], folds, seed), alpha)
    q["cl_lo"], q["cl_hi"] = conformal_quantiles(oof_scores(X, cl, h["cl"], folds, seed), alpha)
    data = {"hyper": h, "q_benchmark": dict(q)}
    sel = [i for i, c in enumerate(cases) if c["source"] != "airfrans"]
    if len(sel) >= min_selected:
        qs = {}
        qs["cd_lo"], qs["cd_hi"] = conformal_quantiles(loo_scores(X, lcd, h["log_cd"], sel), alpha)
        qs["cl_lo"], qs["cl_hi"] = conformal_quantiles(loo_scores(X, cl, h["cl"], sel), alpha)
        data["q_selected"] = qs
        q = {k: (min(q[k], qs[k]) if k.endswith("_lo") else max(q[k], qs[k])) for k in q}
    box = {f: (float(X[:, i].min()), float(X[:, i].max())) for i, f in enumerate(FEATURES)}
    sources = {}
    for c in cases:
        key = "airfrans" if c["source"] == "airfrans" else "verified"
        sources[key] = sources.get(key, 0) + 1
    data["rows"] = sources
    return CoefficientEmulator(name=name, log_cd=make_gp(X, lcd, h["log_cd"]), cl=make_gp(X, cl, h["cl"]),
                               alpha=alpha, q=q, box=box, data=data)


def score(emu: CoefficientEmulator, cases: list[dict]) -> dict:
    from scipy.stats import spearmanr
    P = [emu.predict(c["digits"], c["aoa_deg"], c["reynolds"]) for c in cases]
    cd_t = np.array([c["cd"] for c in cases])
    cl_t = np.array([c["cl"] for c in cases])
    cd_p = np.array([p["cd"] for p in P])
    cl_p = np.array([p["cl"] for p in P])

    def m(t, p):
        return {"r2": float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()) if len(t) > 2 else None,
                "mean_abs_rel": float(np.mean(np.abs(p - t) / np.abs(t))),
                "median_abs_rel": float(np.median(np.abs(p - t) / np.abs(t))),
                "max_abs_rel": float(np.max(np.abs(p - t) / np.abs(t))),
                "spearman": float(spearmanr(t, p).statistic) if len(t) > 2 else None}

    ld_t, ld_p = cl_t / cd_t, cl_p / cd_p
    out = {"n": len(cases), "cd": m(cd_t, cd_p), "cl": {**m(cl_t, cl_p), "mae": float(np.abs(cl_p - cl_t).mean())},
           "ld": m(ld_t, ld_p),
           "bounds_hold": {"cd_hi": float(np.mean([c["cd"] <= p["cd_hi"] for c, p in zip(cases, P)])),
                           "cl_lo": float(np.mean([c["cl"] >= p["cl_lo"] for c, p in zip(cases, P)])),
                           "ld_lo": float(np.mean([c["cl"] / c["cd"] >= p["ld_lo"] for c, p in zip(cases, P)]))},
           "in_range": float(np.mean([p["in_range"] for p in P]))}
    if len(cases) >= 50:
        out["top_k"] = {str(k): len(set(np.argsort(-ld_t)[:k]) & set(np.argsort(-ld_p)[:k])) / k
                        for k in (5, 10, 20, 50)}
    return out


def build(truth: dict, studies: list[dict], name: str, alpha: float = 0.1, restarts: int = 2, log=print):
    """Split check, verified check, then the artefact fitted on everything."""
    tr, te = truth_cases(truth, "full_train"), truth_cases(truth, "full_test")
    split_emu = fit(tr, name + "-split", alpha, restarts=restarts)
    v_split = score(split_emu, te)
    log(f"official split: Cd R2 {v_split['cd']['r2']:.4f}, median {100 * v_split['cd']['median_abs_rel']:.2f} %")
    bench = truth_cases(truth)
    bench_emu = fit(bench, name + "-benchmark", alpha, restarts=restarts)
    ver = [c for s in studies for c in verified_cases(s)]
    v_ver = score(bench_emu, ver) if ver else None
    if v_ver:
        log(f"verified designs: Cd mean error {100 * v_ver['cd']['mean_abs_rel']:.2f} % over {v_ver['n']}")
    # the verified rows are a few percent of the data: keep the benchmark's hyperparameters
    emu = fit(bench + ver, name, alpha, hyper=bench_emu.data["hyper"])
    emu.validation = {"official_split": v_split, "verified_designs": v_ver,
                      "note": "split: fitted on full_train, scored on full_test; verified: fitted on the 1000 "
                              "benchmark cases only, scored on our CFD runs of optimiser picked designs"}
    emu.data["truth"] = truth.get("source")
    emu.data["studies"] = [s["spec"]["name"] for s in studies]
    return emu


def load_inputs(truth_path: Path, study_paths: list[Path]):
    truth = json.loads(Path(truth_path).read_text())
    studies = [json.loads(Path(p).read_text()) for p in study_paths]
    return truth, studies
