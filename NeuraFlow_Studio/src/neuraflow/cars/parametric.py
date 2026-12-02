"""DrivAerNet++ stage A: drag of a car from its design parameters.

Data: ParametricModels/DrivAerNet_ParametricData.csv in the DrivAerNet repository
(github.com/Mohamedelrefaie/DrivAerNet), 4,165 designs with 23 morphing parameters and
the drag coefficient averaged over the converged iterations ('Average Cd', with
'Std Cd' as its iteration scatter). Splits: train_val_test_splits/*_design_ids.txt.
Licence CC BY-NC 4.0: research and teaching only. The data file is never committed.

Models
    ridge baseline
    gradient boosted trees, an ensemble of 8 with bootstrap rows and different seeds;
    the ensemble spread is the uncertainty used to keep the optimiser in distribution
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

TARGET = "Average Cd"
NOISE = "Std Cd"
ID_COL = "Experiment"


BODIES = ("E", "F", "N")              # estateback, fastback, notchback
WHEELS = ("WW", "WWC", "WWS")          # wheel variants encoded in the design id


def configuration_features(ids):
    """The body style and wheel variant are not among the morphing parameters; they are
    encoded in the design id (for example E_S_WWC_WM_005), and they shift drag by more
    than the model's error, so they become one hot features."""
    import pandas as pd
    toks = pd.Series(ids).str.split("_")
    out = pd.DataFrame(index=range(len(toks)))
    for b in BODIES:
        out[f"body_{b}"] = (toks.str[0] == b).astype(float).to_numpy()
    for w in WHEELS:
        out[f"wheels_{w}"] = (toks.str[2] == w).astype(float).to_numpy()
    return out


def load(repo_dir: Path):
    import pandas as pd
    repo_dir = Path(repo_dir)
    df = pd.read_csv(repo_dir / "ParametricModels" / "DrivAerNet_ParametricData.csv")
    morph = [c for c in df.columns if c not in (ID_COL,) and not c.startswith(("Average", "Std"))]
    conf = configuration_features(df[ID_COL].tolist())
    df = pd.concat([df.reset_index(drop=True), conf], axis=1)
    features = morph + list(conf.columns)
    splits = {}
    for name in ("train", "val", "test"):
        ids = (repo_dir / "train_val_test_splits" / f"{name}_design_ids.txt").read_text().split()
        splits[name] = set(ids)
    df["split"] = df[ID_COL].map(lambda s: next((k for k, v in splits.items() if s in v), "unassigned"))
    return df, features


def metrics(y, p) -> dict:
    import numpy as np
    from scipy.stats import spearmanr
    y, p = np.asarray(y), np.asarray(p)
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot, "mae": float(np.abs(y - p).mean()),
            "max_abs_err": float(np.abs(y - p).max()), "mape": float((np.abs(y - p) / np.abs(y)).mean()),
            "spearman": float(spearmanr(y, p).statistic), "n": int(len(y))}


@dataclass
class GBMEnsemble:
    n_members: int = 8
    seed: int = 0
    members: list = field(default_factory=list)

    def fit(self, X, y):
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(self.seed)
        self.members = []
        for i in range(self.n_members):
            idx = rng.integers(0, len(X), len(X))
            m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=10, l2_regularization=1e-3,
                                              early_stopping=False, random_state=self.seed + i)
            m.fit(X[idx], y[idx])
            self.members.append(m)
        return self

    def predict(self, X, return_std: bool = False):
        import numpy as np
        P = np.stack([m.predict(X) for m in self.members])
        return (P.mean(0), P.std(0)) if return_std else P.mean(0)


def train_and_evaluate(repo_dir: Path, out: Path | None = None) -> dict:
    import numpy as np
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df, features = load(repo_dir)
    tr = df[df.split.isin(["train", "val"])]
    te = df[df.split == "test"]
    Xtr, ytr = tr[features].to_numpy(float), tr[TARGET].to_numpy(float)
    Xte, yte = te[features].to_numpy(float), te[TARGET].to_numpy(float)

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, ytr)
    ens = GBMEnsemble().fit(Xtr, ytr)
    mean, std = ens.predict(Xte, return_std=True)
    # how often the truth falls inside mean +/- 2 std, a quick calibration check
    coverage = float((np.abs(yte - mean) <= 2 * std).mean())
    res = {
        "data": {"designs": int(len(df)), "features": features, "n_train": int(len(tr)), "n_test": int(len(te)),
                 "unassigned": int((df.split == "unassigned").sum()),
                 "cd_range": [float(df[TARGET].min()), float(df[TARGET].max())],
                 "cfd_iteration_scatter_mean_std_cd": float(df[NOISE].mean())},
        "mean_predictor": metrics(yte, np.full_like(yte, ytr.mean())),
        "ridge": metrics(yte, ridge.predict(Xte)),
        "gbm_ensemble": {**metrics(yte, mean), "coverage_2std": coverage, "mean_std": float(std.mean())},
    }
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res, ens, features, df


def optimise_drag(ens: GBMEnsemble, df, features, n_candidates: int = 20000, kappa: float = 1.0, seed: int = 0,
                  body: str = "F", wheels: str = "WWC", trust_radius: float = 0.3):
    """Lowest predicted drag for one body and wheel configuration, searching the morphing
    parameters near designs the model has seen (within trust_radius in normalised units of
    a training design of that configuration), scored by mean + kappa * std."""
    import numpy as np
    rng = np.random.default_rng(seed)
    morph = [f for f in features if not f.startswith(("body_", "wheels_"))]
    sub = df[(df[f"body_{body}"] == 1) & (df[f"wheels_{wheels}"] == 1)]
    lo = df[morph].min().to_numpy(float)
    hi = df[morph].max().to_numpy(float)
    base = sub[morph].to_numpy(float)[rng.integers(0, len(sub), n_candidates)]
    step = (rng.random((n_candidates, len(morph))) * 2 - 1) * trust_radius / np.sqrt(len(morph))
    Xm = np.clip(base + step * (hi - lo), lo, hi)
    conf = np.zeros((n_candidates, len(features) - len(morph)))
    conf_cols = [f for f in features if f.startswith(("body_", "wheels_"))]
    conf[:, conf_cols.index(f"body_{body}")] = 1
    conf[:, conf_cols.index(f"wheels_{wheels}")] = 1
    X = np.hstack([Xm, conf])
    mean, std = ens.predict(X, return_std=True)
    score = mean + kappa * std
    i = int(np.argmin(score))
    return {"configuration": f"{body}_{wheels}", "params": dict(zip(morph, Xm[i].round(4).tolist())),
            "cd_mean": float(mean[i]), "cd_std": float(std[i]),
            "best_in_dataset_for_configuration": float(sub[TARGET].min()),
            "nearest_dataset_distance": float(np.min(np.linalg.norm((sub[morph].to_numpy(float) - Xm[i]) /
                                                                    (hi - lo), axis=1)))}
