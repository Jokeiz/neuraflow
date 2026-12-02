import math

import numpy as np
import pytest

from neuraflow.surrogate import emulator as E
from neuraflow.surrogate import emulator_fit as F


def _cases(n=60, seed=0):
    """Synthetic sections with a smooth made up lift and drag, enough to exercise the code."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m, p, t = rng.uniform(0, 6), rng.uniform(2, 6), rng.uniform(10, 18)
        a, re = rng.uniform(-2, 10), 10 ** rng.uniform(6.3, 6.7)
        cl = 0.11 * a + 0.1 * m
        cd = 0.006 + 0.0004 * t + 0.0002 * a ** 2 / 10
        out.append({"digits": [m, p, t], "aoa_deg": a, "reynolds": re, "cl": cl, "cd": cd, "source": "airfrans"})
    return out


def test_features_of_a_four_digit_section():
    x = E.design_features([2, 4, 12], 4.0, 3e6)
    assert x[0] == 4.0 and x[1] == pytest.approx(math.log10(3e6))
    assert x[2] == pytest.approx(0.12) and x[3] == pytest.approx(0.02, abs=1e-3)
    assert x[4] == pytest.approx(0.4, abs=1e-2)
    assert x[5] == 1.0
    assert E.design_features([2, 3, 0, 12], 4.0, 3e6)[5] == 0.0


def test_numpy_posterior_matches_scikit_learn():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = np.sin(X[:, 0]) + 0.1 * X[:, 1]
    h = F.fit_hyper(X, y, restarts=0)
    gp = F.make_gp(X, y, h)
    Z = (X - np.array(h["x_mean"])) / np.array(h["x_scale"])
    k = ConstantKernel(h["signal_var"], "fixed") * Matern(h["length_scales"], "fixed", nu=2.5) \
        + WhiteKernel(h["noise_var"], "fixed")
    sk = GaussianProcessRegressor(k, optimizer=None).fit(Z, (y - y.mean()) / y.std())
    Xq = rng.normal(size=(5, 3))
    mu, sd = gp.predict(Xq)
    m2, s2 = sk.predict((Xq - np.array(h["x_mean"])) / np.array(h["x_scale"]), return_std=True)
    assert np.allclose(mu, m2 * y.std() + y.mean(), atol=1e-6)
    assert np.allclose(sd, s2 * y.std(), rtol=1e-2, atol=1e-6)    # sklearn adds 1e-10 jitter to the diagonal


def test_fit_predict_save_load(tmp_path):
    cases = _cases()
    emu = F.fit(cases, "test-emulator", folds=5, restarts=0)
    p = emu.predict([3, 4, 14], 4.0, 3e6)
    for k in ("cl", "cd", "ld", "cl_lo", "cd_hi", "ld_lo", "in_range"):
        assert k in p
    assert p["cd_lo"] <= p["cd"] <= p["cd_hi"] and p["cl_lo"] <= p["cl"] <= p["cl_hi"]
    assert p["in_range"]
    assert not emu.predict([3, 4, 14], 25.0, 3e6)["in_range"]
    s = F.score(emu, cases)
    assert s["cd"]["median_abs_rel"] < 0.01 and s["cl"]["mae"] < 0.01
    path = tmp_path / "emu.json"
    emu.save(path)
    again = E.load(str(path))
    assert again.predict([3, 4, 14], 4.0, 3e6)["cd"] == pytest.approx(p["cd"])


def test_screening_and_bounds_interfaces():
    emu = F.fit(_cases(), "test-emulator", folds=5, restarts=0)
    design = {"digits": [2.0, 4.0, 12.0], "aoa_deg": 3.0, "reynolds": 3e6, "label": "NACA 2 4 12"}
    out = E.EmulatorScreening(emu)([design])[0]
    assert set(("cl", "cd", "ld", "flags")) <= set(out) and out["flags"]["in_distribution"]
    b = E.EmulatorBounds(emu).apply(None, None, 3.0, 0.12, 3e6, digits=[2.0, 4.0, 12.0])
    assert b["cd"] == pytest.approx(out["cd"])


def test_shipped_artefact_loads_and_answers():
    emu = E.load("airfrans-emulator-v1")
    p = emu.predict([3.661, 4.043, 13.436], 4.96, 3e6)     # study B, trial 46: CFD Cd 0.01183, Cl 0.908
    assert p["cd"] == pytest.approx(0.01183, rel=0.02)
    assert p["cl"] == pytest.approx(0.908, abs=0.01)
    assert emu.validation["official_split"]["cd"]["r2"] > 0.95


def test_v2_bounds_are_selection_aware():
    v1, v2 = E.load("airfrans-emulator-v1"), E.load("airfrans-emulator-v2")
    assert v2.data["rows"]["verified"] == 20
    assert v2.q["cd_hi"] >= v2.data["q_benchmark"]["cd_hi"] and v2.q["cd_hi"] > v1.q["cd_hi"]
