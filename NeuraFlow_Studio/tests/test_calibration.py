import math

import numpy as np
import pytest

from neuraflow.surrogate.calibration import GPResidual, conformal_quantiles, load


def test_conformal_quantiles_follow_the_finite_sample_rule():
    s = np.arange(1, 20)                       # 19 scores: 1..19
    lo, hi = conformal_quantiles(s, 0.1)
    assert hi == 18                             # ceil(20 * 0.9) = 18th smallest
    assert lo == 2                              # floor(20 * 0.1) = 2nd smallest
    with pytest.raises(ValueError):
        conformal_quantiles(np.arange(5), 0.1)  # too few scores for a 90 percent bound


def toy_gp(**kw):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(40, 4))
    y = np.sin(2 * X[:, 0]) + 0.05 * rng.standard_normal(40)
    base = dict(x_mean=X.mean(0).tolist(), x_scale=X.std(0).tolist(), X=X.tolist(), y=y.tolist(),
                length_scales=[0.8, 5.0, 5.0, 5.0], signal_var=1.0, noise_var=0.01)
    base.update(kw)
    return GPResidual(**base), X, y


def test_gp_interpolates_and_widens_away_from_data():
    gp, X, y = toy_gp()
    mu, sd = gp.predict(X)
    assert np.abs(mu - y).mean() < 0.06
    _, sd_far = gp.predict([[8.0, 0, 0, 0]])
    assert sd_far[0] > 3 * sd.mean()


def test_gp_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.gaussian_process")
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    gp, X, y = toy_gp()
    mx, sx = X.mean(0), X.std(0)
    kern = ConstantKernel(1.0, "fixed") * RBF([0.8, 5.0, 5.0, 5.0], "fixed") + WhiteKernel(0.01, "fixed")
    ref = sk.GaussianProcessRegressor(kern, normalize_y=True, optimizer=None).fit((X - mx) / sx, y)
    q = np.random.default_rng(1).uniform(-1.5, 1.5, size=(7, 4))
    mu_ref, sd_ref = ref.predict((q - mx) / sx, return_std=True)
    mu, sd = gp.predict(q)
    assert np.allclose(mu, mu_ref, atol=1e-8) and np.allclose(sd, sd_ref, rtol=1e-6)


def synthetic_rows(n, seed=0):
    """Benchmark style rows whose drag error grows with lift, like the real surrogate's."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        m, p, xx, aoa = rng.uniform(0, 6), rng.uniform(2, 6), rng.uniform(10, 18), rng.uniform(-2, 10)
        cl = 0.11 * (aoa + 1.1 * m)
        cd = 0.006 + 0.004 * cl ** 2 + 0.0004 * xx
        spread = 0.05 + 0.15 * max(cl - 0.8, 0)
        rows.append({"name": f"airFoil2D_SST_46.494_{aoa:.3f}_{m:.3f}_{p:.3f}_{xx:.3f}", "reynolds": 3e6,
                     "cl_pred": cl, "cd_pred": cd, "cl_true": cl - 0.01 + 0.01 * rng.standard_normal(),
                     "cd_true": cd * float(np.exp(0.1 * max(cl - 0.8, 0) + spread * rng.standard_normal()))})
    return rows


def test_fit_builds_a_valid_calibrator_and_reports_on_it():
    pytest.importorskip("sklearn")
    from neuraflow.surrogate.calibration import Calibrator
    from neuraflow.surrogate.calibration_fit import build, summary
    cal = build(synthetic_rows(90), [], name="synthetic", repeats=2, clip_cd=0.7)
    again = Calibrator.from_dict(cal.to_dict())                 # survives the JSON round trip
    a = again.apply(1.3, 0.014, 7.0, 0.12, 3e6, digits=[4, 4, 12])
    assert a["cd_hi"] > a["cd"] > 0 and a["ld_lo"] < a["ld"]
    v = cal.validation
    assert 0.7 <= v["split"]["all"]["cover_cd_hi"]["mean"] <= 1.0
    assert set(v["ranking"]["spearman_ld"]) == {"raw", "corrected", "lower_bound"}
    assert len(cal.cd.q_hi) == 2 and cal.cd.clip == 0.7 and cal.cl.clip is None
    assert "held out (all" in summary(cal)


def test_mondrian_groups_pick_their_own_quantiles():
    gp, _, _ = toy_gp(group_edges=[1.2], q_lo=[-1.0, -2.0], q_hi=[1.0, 2.5])
    assert gp.quantiles(0.9) == (-1.0, 1.0)
    assert gp.quantiles(1.2) == (-2.0, 2.5) and gp.quantiles(1.6) == (-2.0, 2.5)


def test_max_camber_of_both_families():
    from neuraflow.geometry.naca import NacaSection
    m, p = NacaSection((2, 4, 12)).max_camber()
    assert m == pytest.approx(0.02, abs=1e-6) and p == pytest.approx(0.4, abs=1e-3)
    m5, p5 = NacaSection((2, 3, 0, 12)).max_camber()      # NACA 23012: highest point at 15 percent chord
    assert 0.01 < m5 < 0.03 and p5 == pytest.approx(0.15, abs=0.01)


def test_shipped_calibrator_corrects_high_lift_drag_upwards():
    cal = load("transolver-noslip-v1.cal-v1")
    assert cal.model == "transolver-noslip-v1" and cal.data["n_benchmark"] == 200
    assert "max_camber" in cal.features
    with pytest.raises(ValueError):
        cal.apply(1.4228, 0.013261, 7.72, 0.13797, 3.0e6)        # shape features need the digits
    # the design the first study verified: predicted Cl 1.423, Cd 0.01326; CFD Cd 0.01836
    a = cal.apply(1.4228, 0.013261, 7.72, 0.13797, 3.0e6, digits=[5.972, 5.618, 13.797])
    assert a["cd"] > 0.013261                       # drag corrected upwards
    assert a["cd_lo"] <= a["cd"] <= a["cd_hi"] and a["cl_lo"] <= a["cl"] <= a["cl_hi"]
    assert a["ld_lo"] <= a["ld"] <= a["ld_hi"]
    assert a["ld_lo"] == pytest.approx(a["cl_lo"] / a["cd_hi"])
    assert a["group"] == 1 and math.isclose(a["confidence_ld"], 1 - 2 * cal.alpha)
    # a low lift design sits in the other group
    assert cal.apply(0.4, 0.009, 2.0, 0.12, 3.0e6, digits=[2, 4, 12])["group"] == 0
    # held out coverage recorded with the artefact meets its targets
    split = cal.validation["split"]["all"]
    assert split["cover_cd_hi"]["mean"] >= 0.85 and split["cover_ld_lo"]["mean"] >= 1 - 2 * cal.alpha


def test_a_calibrator_is_refused_for_another_model():
    from neuraflow.surrogate.calibration import load_for
    assert load_for("transolver-noslip-v3.cal-v2", "transolver-noslip-v3").model == "transolver-noslip-v3"
    with pytest.raises(ValueError, match="belongs to transolver-noslip-v3"):
        load_for("transolver-noslip-v3.cal-v2", "transolver-noslip-v4")


def test_the_field_model_in_production_has_a_valid_calibrator():
    """The Studio screens with FIELD_MODEL (services/workers/studio_app.py, which needs Modal to import, so the
    name is read from the source). That model must have weights listed and a calibrator of its own whose held
    out coverage meets the targets, and the inference it screens with must be the one the calibrator was fitted
    on (v4 since 16 November 2026: one pass, rows from the one pass evaluation)."""
    import re
    from pathlib import Path

    from neuraflow.surrogate.calibration import ARTEFACTS
    src = (Path(__file__).resolve().parents[1] / "services" / "workers" / "studio_app.py").read_text(encoding="utf-8")
    model = re.search(r'^FIELD_MODEL = "([\w.-]+)"', src, re.M).group(1)
    assert f'"{model}": ("' in src                                  # its weights are listed
    versions = sorted(ARTEFACTS.glob(f"{model}.cal-v*.json"))
    assert versions, f"no calibrator for {model}"
    cal = load(versions[-1].stem)
    assert cal.model == model and cal.data["n_benchmark"] == 200
    split = cal.validation["split"]["all"]
    assert split["cover_cd_hi"]["mean"] >= 1 - cal.alpha - 0.02
    assert split["cover_cl_lo"]["mean"] >= 1 - cal.alpha - 0.02
    assert split["cover_ld_lo"]["mean"] >= 1 - 2 * cal.alpha
    # rows from a matched pass evaluation carry an sp tag (cal_rows_v3sp.json), one pass rows do not (cal_rows_v4.json)
    one_pass = f'"{model}": {{' not in src.split("SURFACE_PASSES = ", 1)[1].split("\n\n", 1)[0]
    rows = cal.data["benchmark_rows"]
    assert one_pass == (re.search(r"sp(\d+k)?\.json$", rows) is None), \
        f"{model} screens {'in one pass' if one_pass else 'with the matched pass'}, calibrated on {rows}"
