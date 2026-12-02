"""DrivAerNet++ stage A, version 2: a better drag model from the design parameters, with
bounds that hold.

Stage A (parametric.py) reached R² 0.906 on the official test split with a gradient boosted
ensemble, but its spread was not a usable uncertainty: the truth fell inside mean plus or minus
two spreads only 55 percent of the time. Version 2:

* candidates fitted on the official train split and compared on the official val split:
  the stage A ensemble, a Gaussian process with one length scale per parameter (Matern 5/2),
  and an ensemble of small neural networks;
* the final predictor is a blend of the candidates with weights fitted on val, refitted on
  train plus val;
* bounds by conformal prediction: out of fold residuals over train plus val, normalised by
  the Gaussian process's predictive standard deviation, give the multiplier that makes the
  interval hold 90 percent of the time. The test split is touched once, at the end.

Licence of the data: CC BY-NC 4.0, research and teaching only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from neuraflow.cars.parametric import TARGET, GBMEnsemble, metrics


def conformal_quantile(scores, alpha: float = 0.1) -> float:
    """The finite sample conformal quantile of nonnegative scores: ceil((n+1)(1-alpha))/n."""
    import numpy as np
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(s[k - 1])


@dataclass
class GPModel:
    """Gaussian process on standardised parameters. Hyperparameters are fitted on a random
    subset (the gradient of the likelihood for 31 hyperparameters is an n by n by 31 array),
    then the model is refitted on all rows with the kernel fixed. Pass kernel to reuse fitted
    hyperparameters and only refit the posterior (cheap)."""
    n_fit: int = 1000
    seed: int = 0
    nu: float = 2.5
    kernel: object = None
    model: object = None
    scaler: object = None
    y_mean: float = 0.0
    y_std: float = 1.0

    def fit(self, X, y):
        import numpy as np
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        t = (y - self.y_mean) / self.y_std
        if self.kernel is None:
            rng = np.random.default_rng(self.seed)
            sub = rng.choice(len(Z), min(self.n_fit, len(Z)), replace=False)
            k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(Z.shape[1], 3.0), (0.05, 1e4), nu=self.nu) \
                + WhiteKernel(1e-2, (1e-6, 1.0))
            self.kernel = GaussianProcessRegressor(k, n_restarts_optimizer=0, random_state=self.seed
                                                   ).fit(Z[sub], t[sub]).kernel_
        self.model = GaussianProcessRegressor(self.kernel, optimizer=None).fit(Z, t)
        return self

    def predict(self, X, return_std: bool = False):
        mu, sd = self.model.predict(self.scaler.transform(X), return_std=True)
        mu = mu * self.y_std + self.y_mean
        return (mu, sd * self.y_std) if return_std else mu

    def describe(self, features) -> dict:
        import numpy as np
        k = self.model.kernel_
        ls = np.atleast_1d(k.k1.k2.length_scale)
        order = np.argsort(ls)
        return {"kernel": str(k), "noise_std_cd": float(math.sqrt(k.k2.noise_level) * self.y_std),
                "most_influential": [(features[i], float(ls[i])) for i in order[:10]],
                "least_influential": [(features[i], float(ls[i])) for i in order[-5:]]}


@dataclass
class MLPEnsemble:
    n_members: int = 3
    hidden: tuple = (512, 256)
    alpha: float = 1e-3
    seed: int = 0
    members: list = field(default_factory=list)
    scaler: object = None
    y_mean: float = 0.0
    y_std: float = 1.0

    def fit(self, X, y):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        t = (y - self.y_mean) / self.y_std
        self.members = [MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, learning_rate_init=1e-3,
                                     max_iter=800, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
                                     random_state=self.seed + i).fit(Z, t) for i in range(self.n_members)]
        return self

    def predict(self, X, return_std: bool = False):
        import numpy as np
        Z = self.scaler.transform(X)
        P = np.stack([m.predict(Z) for m in self.members]) * self.y_std + self.y_mean
        return (P.mean(0), P.std(0)) if return_std else P.mean(0)


def blend_weights(preds: dict, y) -> dict:
    """Nonnegative weights summing to one that minimise squared error on held out rows."""
    import numpy as np
    from scipy.optimize import nnls
    names = list(preds)
    A = np.stack([preds[n] for n in names], 1)
    w, _ = nnls(np.vstack([A, 1e3 * np.ones((1, len(names)))]), np.concatenate([y, [1e3]]))
    w = w / w.sum()
    return dict(zip(names, w.tolist()))


def make(name: str, seed: int = 0, kernel=None):
    return {"gbm": lambda: GBMEnsemble(seed=seed), "gp": lambda: GPModel(seed=seed, kernel=kernel),
            "mlp": lambda: MLPEnsemble(seed=seed)}[name]()


def run(df, features, folds: int = 5, alpha: float = 0.1, seed: int = 0, log=print) -> dict:
    """The whole version 2 protocol. Returns the results and the refitted models."""
    import numpy as np

    X = lambda d: d[features].to_numpy(float)
    y = lambda d: d[TARGET].to_numpy(float)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    trva = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    res = {"n": {"train": len(tr), "val": len(va), "test": len(te)}, "alpha": alpha}

    # 1. candidates on the official val split
    val_pred, cand, kernel = {}, {}, None
    for n in ("gbm", "gp", "mlp"):
        m = make(n, seed).fit(X(tr), y(tr))
        if n == "gp":
            kernel = m.kernel           # hyperparameters fitted once, on the train split only
        val_pred[n] = m.predict(X(va))
        cand[n] = metrics(y(va), val_pred[n])
        log(f"val {n}: R2 {cand[n]['r2']:.4f} MAE {cand[n]['mae']:.5f}")
    w = blend_weights(val_pred, y(va))
    bv = sum(w[n] * val_pred[n] for n in w)
    cand["blend"] = metrics(y(va), bv)
    res["val"] = cand
    res["blend_weights"] = w
    log(f"val blend {w}: R2 {cand['blend']['r2']:.4f}")
    used = [n for n, v in w.items() if v > 1e-3]

    # 2. out of fold predictions over train plus val, for the conformal multiplier
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(trva)) % folds
    oof = np.zeros(len(trva))
    oof_sd = np.zeros(len(trva))
    for f in range(folds):
        a, b = trva[fold != f], trva[fold == f]
        idx = np.flatnonzero(fold == f)
        parts = {n: make(n, seed, kernel).fit(X(a), y(a)) for n in set(used) | {"gp"}}
        mu_gp, sd_gp = parts["gp"].predict(X(b), return_std=True)
        oof[idx] = sum(w[n] * (mu_gp if n == "gp" else parts[n].predict(X(b))) for n in used)
        oof_sd[idx] = sd_gp
        log(f"fold {f + 1}/{folds} done")
    scores = np.abs(y(trva) - oof) / oof_sd
    q = conformal_quantile(scores, alpha)
    res["oof"] = {**metrics(y(trva), oof), "q": q,
                  "coverage_in_sample_check": float((scores <= q).mean())}

    # 3. refit on train plus val, evaluate on test once
    final = {n: make(n, seed, kernel).fit(X(trva), y(trva)) for n in set(used) | {"gp"}}
    mu_gp, sd_gp = final["gp"].predict(X(te), return_std=True)
    preds = {n: (mu_gp if n == "gp" else final[n].predict(X(te))) for n in final}
    p = sum(w[n] * preds[n] for n in used)
    lo, hi = p - q * sd_gp, p + q * sd_gp
    yt = y(te)
    res["test"] = {
        "blend": {**metrics(yt, p), "interval_coverage": float(((yt >= lo) & (yt <= hi)).mean()),
                  "interval_mean_half_width": float((q * sd_gp).mean())},
        **{n: metrics(yt, preds[n]) for n in preds},
    }
    gbm_old = GBMEnsemble(seed=seed).fit(X(trva), y(trva))
    mo, so = gbm_old.predict(X(te), return_std=True)
    res["test"]["stage_a_reference"] = {**metrics(yt, mo), "coverage_2std": float((abs(yt - mo) <= 2 * so).mean())}
    res["gp"] = final["gp"].describe(features)
    return res, {"models": final, "weights": w, "q": q, "features": features}
