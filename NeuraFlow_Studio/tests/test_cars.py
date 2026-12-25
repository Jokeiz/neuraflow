"""The car models: DrivAerNet++ parametric drag (stage A and version 2 with conformal bounds) and the 3D cars'
total drag (car Transolver pressure drag plus the friction model). Synthetic data stands in for DrivAerNet++,
whose licence keeps it out of the repository."""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from neuraflow.cars import parametric, parametric_v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def synthetic(n=360, d=5, seed=0, noise=0.002):
    rng = np.random.default_rng(seed)
    bodies, wheels = ["E", "F", "N"], ["WW", "WWC", "WWS"]
    ids = [f"{bodies[i % 3]}_S_{wheels[(i // 3) % 3]}_WM_{i:03d}" for i in range(n)]
    X = rng.random((n, d))
    body_shift = np.array([{"E": 0.01, "F": 0.0, "N": -0.005}[s[0]] for s in ids])
    y = 0.25 + 0.03 * X[:, 0] - 0.02 * X[:, 1] ** 2 + 0.01 * np.sin(3 * X[:, 2]) + body_shift
    y = y + noise * rng.standard_normal(n)
    df = pd.DataFrame(X, columns=[f"p{i}" for i in range(d)])
    df.insert(0, parametric.ID_COL, ids)
    df[parametric.TARGET] = y
    df[parametric.NOISE] = 0.006
    return df


def write_repo(tmp_path, df, split=(0.6, 0.2, 0.2)):
    (tmp_path / "ParametricModels").mkdir()
    (tmp_path / "train_val_test_splits").mkdir()
    df.to_csv(tmp_path / "ParametricModels" / "DrivAerNet_ParametricData.csv", index=False)
    ids = df[parametric.ID_COL].tolist()
    a, b = int(split[0] * len(ids)), int((split[0] + split[1]) * len(ids))
    for name, part in (("train", ids[:a]), ("val", ids[a:b]), ("test", ids[b:])):
        (tmp_path / "train_val_test_splits" / f"{name}_design_ids.txt").write_text("\n".join(part))
    return tmp_path


def test_configuration_features_from_design_ids():
    f = parametric.configuration_features(["E_S_WWC_WM_005", "F_D_WW_WM_010", "N_S_WWS_WM_111"])
    assert f.loc[0, "body_E"] == 1 and f.loc[0, "wheels_WWC"] == 1 and f.loc[0, "body_F"] == 0
    assert f.loc[1, "body_F"] == 1 and f.loc[1, "wheels_WW"] == 1
    assert f.loc[2, "body_N"] == 1 and f.loc[2, "wheels_WWS"] == 1
    assert f.sum(axis=1).tolist() == [2.0, 2.0, 2.0]          # one body and one wheel variant per car


def test_metrics():
    y = np.array([0.25, 0.27, 0.30, 0.28])
    m = parametric.metrics(y, y)
    assert m["r2"] == pytest.approx(1.0) and m["mae"] == 0 and m["spearman"] == pytest.approx(1.0) and m["n"] == 4
    m = parametric.metrics(y, y + 0.01)
    assert m["mae"] == pytest.approx(0.01) and m["max_abs_err"] == pytest.approx(0.01)


def test_load_assigns_the_official_splits(tmp_path):
    df = synthetic(60)
    write_repo(tmp_path, df)
    out, features = parametric.load(tmp_path)
    assert out["split"].value_counts().to_dict() == {"train": 36, "val": 12, "test": 12}
    assert [c for c in features if c.startswith("p")] == [f"p{i}" for i in range(5)]
    assert {"body_E", "body_F", "body_N", "wheels_WW", "wheels_WWC", "wheels_WWS"} <= set(features)
    assert not any(c.startswith(("Average", "Std")) for c in features)


def test_gbm_ensemble_learns_and_reports_spread():
    df = synthetic(300)
    X, y = df[[f"p{i}" for i in range(5)]].to_numpy(), df[parametric.TARGET].to_numpy()
    ens = parametric.GBMEnsemble(n_members=2, seed=1).fit(X[:240], y[:240])
    mean, std = ens.predict(X[240:], return_std=True)
    assert mean.shape == std.shape == (60,) and np.all(std >= 0)
    assert parametric.metrics(y[240:], mean)["r2"] > 0.5


def test_optimise_drag_stays_in_bounds_and_configuration():
    df = synthetic(240)
    conf = parametric.configuration_features(df[parametric.ID_COL].tolist())
    df = pd.concat([df, conf], axis=1)
    features = [f"p{i}" for i in range(5)] + list(conf.columns)
    ens = parametric.GBMEnsemble(n_members=2).fit(df[features].to_numpy(float), df[parametric.TARGET].to_numpy())
    r = parametric.optimise_drag(ens, df, features, n_candidates=500, body="F", wheels="WWC")
    assert r["configuration"] == "F_WWC"
    for k, v in r["params"].items():
        assert df[k].min() - 1e-9 <= v <= df[k].max() + 1e-9
    assert r["cd_std"] >= 0 and r["nearest_dataset_distance"] >= 0


def test_conformal_quantile_is_the_finite_sample_rank():
    s = np.arange(1, 20, dtype=float)                 # 19 scores: ceil(20 * 0.9) = 18th smallest
    assert parametric_v2.conformal_quantile(s, 0.1) == 18.0
    assert parametric_v2.conformal_quantile(s[:5], 0.1) == 5.0      # small n: the largest score


def test_conformal_bounds_hold_at_the_stated_rate():
    rng = np.random.default_rng(3)
    hits = []
    for _ in range(300):
        cal, new = np.abs(rng.standard_normal(99)), abs(rng.standard_normal())
        hits.append(new <= parametric_v2.conformal_quantile(cal, 0.1))
    assert 0.86 <= np.mean(hits) <= 0.95                 # 90 percent, with sampling noise over 300 trials


def test_blend_weights_are_a_convex_combination_favouring_the_better_model():
    rng = np.random.default_rng(0)
    y = rng.random(200)
    w = parametric_v2.blend_weights({"good": y + 0.01 * rng.standard_normal(200),
                                     "bad": y + 0.3 * rng.standard_normal(200)}, y)
    assert sum(w.values()) == pytest.approx(1.0) and min(w.values()) >= 0
    assert w["good"] > 0.9


def test_gp_model_reuses_its_kernel():
    df = synthetic(160)
    X, y = df[[f"p{i}" for i in range(5)]].to_numpy(), df[parametric.TARGET].to_numpy()
    gp = parametric_v2.GPModel(n_fit=120).fit(X[:120], y[:120])
    mu, sd = gp.predict(X[120:], return_std=True)
    assert np.all(sd > 0) and parametric.metrics(y[120:], mu)["r2"] > 0.5
    again = parametric_v2.GPModel(kernel=gp.kernel).fit(X[:120], y[:120])
    assert np.allclose(again.predict(X[120:]), mu)
    d = gp.describe([f"p{i}" for i in range(5)])
    assert d["noise_std_cd"] > 0 and len(d["most_influential"]) == 5


def test_version_2_protocol_end_to_end(monkeypatch, tmp_path):
    """The whole version 2 run on synthetic cars, with small models so that it runs in seconds."""
    def small(name, seed=0, kernel=None):
        return {"gbm": lambda: parametric.GBMEnsemble(n_members=2, seed=seed),
                "gp": lambda: parametric_v2.GPModel(n_fit=200, seed=seed, kernel=kernel),
                "mlp": lambda: parametric_v2.MLPEnsemble(n_members=1, hidden=(16,), seed=seed)}[name]()
    monkeypatch.setattr(parametric_v2, "make", small)
    monkeypatch.setattr(parametric_v2, "GBMEnsemble", lambda seed=0: parametric.GBMEnsemble(n_members=2, seed=seed))
    df, features = parametric.load(write_repo(tmp_path, synthetic(400, noise=0.003)))
    res, models = parametric_v2.run(df, features, folds=3, log=lambda s: None)
    assert res["n"] == {"train": 240, "val": 80, "test": 80}
    assert sum(res["blend_weights"].values()) == pytest.approx(1.0)
    assert res["oof"]["q"] > 0 and res["oof"]["coverage_in_sample_check"] >= 0.9
    t = res["test"]["blend"]
    assert t["r2"] > 0.6
    assert 0.75 <= t["interval_coverage"] <= 1.0                  # 90 percent bounds on 80 unseen cars
    assert models["q"] == res["oof"]["q"] and set(models["weights"]) == {"gbm", "gp", "mlp"}


# ---------------------------------------------------------------------- 3D cars: total drag
TOTAL = REPO / "7_Code" / "cars3d" / "total_drag.py"


@pytest.fixture(scope="module")
def total_drag():
    if not TOTAL.exists():
        pytest.skip("7_Code/cars3d/total_drag.py not present")
    spec = importlib.util.spec_from_file_location("total_drag", TOTAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_friction_features_read_the_design_id(total_drag):
    f = total_drag.features("F_D_WM_WW_1877", 2.31)
    assert len(f) == len(total_drag.TOKENS) + 1 and f[-1] == 2.31
    on = {t for t, v in zip(total_drag.TOKENS, f) if v == 1.0}
    assert on == {"F", "D", "WM", "WW"}                  # the number at the end is not a token
    assert total_drag.features("E_S_WWC_WM_550", 2.0)[total_drag.TOKENS.index("WWC")] == 1.0


def test_total_drag_statistics(total_drag):
    y = np.array([0.25, 0.30, 0.28])
    s = total_drag.stats(y, y * 1.02)
    assert s["mean_abs_pct"] == pytest.approx(2.0) and s["mean_signed_pct"] == pytest.approx(2.0)
    assert total_drag.r2(y, y) == pytest.approx(1.0)


def test_total_drag_results_match_the_studio():
    """Every number on the 3D cars page is read from the result file, not typed in."""
    res = ROOT / "docs" / "results" / "evals" / "cars3d_total_drag.json"
    data = ROOT / "web" / "studio" / "data" / "data.js"
    if not (res.exists() and data.exists()):
        pytest.skip("result file or Studio bundle not present")
    r = json.loads(res.read_text())
    m = re.search(r"=\s*(\{.*\})\s*;?\s*$", data.read_text(), re.S)
    studio = json.loads(m.group(1))["cars3d_total"]
    full = r["test_150_full_resolution"]
    for shown, source in (("ai_total", "ai_total"), ("pressure_only", "pressure_only_vs_total")):
        for k, v in studio[shown].items():          # the page shows a subset of each record
            assert v == pytest.approx(full[source][k]), (shown, k)
    assert studio["friction_share"] == pytest.approx(r["friction_share_of_total_mean"])
    # the friction model makes the AI total close to the dataset's total, pressure alone falls about 10 % short
    assert full["ai_total"]["mean_abs_pct"] < 3.0 < full["pressure_only_vs_total"]["mean_abs_pct"]
    assert -11 < full["pressure_only_vs_total"]["mean_signed_pct"] < -8
