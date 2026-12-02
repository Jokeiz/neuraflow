"""Training and evaluation helpers. The torch tests run where torch is installed (the Modal
training image, through train_app.py::selftest); the rest run everywhere."""
import numpy as np
import pytest

from neuraflow.surrogate import evaluation as E
from neuraflow.surrogate import training as T
from neuraflow.surrogate.transolver import standardise_inputs


def _fake_split():
    names = [f"sim{i:03d}" for i in range(30)]
    man = {"full_train": names[:24], "full_test": names[24:]}
    return names, man


def test_split_reproducible_and_disjoint():
    names, man = _fake_split()
    a = T.split_ids(names, man, n_val=5, seed=0)
    b = T.split_ids(names, man, n_val=5, seed=0)
    assert a == b
    tr, va, te = a
    assert len(tr) == 19 and len(va) == 5 and len(te) == 6
    assert not (set(tr) & set(va)) and not (set(tr) | set(va)) & set(te)


def test_config_rejects_unknown_options():
    with pytest.raises(ValueError):
        T.config(w_bnad=0.1)
    c = T.config(name="x", w_band=0.2)
    assert c["w_band"] == 0.2 and c["npts"] == 16_000


def test_own_cfd_joins_training_and_leaves_the_split_alone():
    names, man = _fake_split()
    tr0, va0, te0 = T.split_ids(names, man, n_val=5, seed=0)
    # an extended cache: our own cases appended after the benchmark's, in new splits
    names2 = names + ["own_a", "own_b", "own_test"]
    man2 = dict(man, v5_corner_train=["own_a", "own_b"], v5_corner_test=["own_test"])
    tr, va, te = T.split_ids(names2, man2, n_val=5, seed=0)
    assert (tr, va, te) == (tr0, va0, te0)
    extra = T.extra_training_ids(names2, man2, ["v5_corner_train"], repeat=3)
    assert sorted(set(extra)) == [30, 31] and len(extra) == 6
    assert names2.index("own_test") not in extra and not set(extra) & (set(va) | set(te))
    with pytest.raises(ValueError):
        T.extra_training_ids(names2, dict(man2, bad=[names[0]]), ["bad"])
    c = T.config(cache="cache_v5", extra_train=["v5_corner_train"], extra_repeat=4)
    assert c["cache"] == "cache_v5" and T.config()["extra_train"] == []


def test_lr_schedule_warms_up_then_decays_to_floor():
    total = 1000
    f = [T.lr_factor(s, total, 0.03, 0.01) for s in range(total)]
    assert f[0] < f[10] < f[29] <= 1.0
    assert abs(max(f) - 1.0) < 1e-9
    assert f[-1] == pytest.approx(0.01, abs=1e-3)
    assert all(a >= b - 1e-12 for a, b in zip(f[30:], f[31:]))


def test_standardise_inputs_adds_log_distance():
    mu, sd = np.zeros(12), np.ones(12)
    raw = np.zeros((3, 7), np.float32)
    raw[:, 4] = [0.0, 1e-5, 1e-2]
    cfg = {"extra_inputs": ["log_sdf"], "extra_mu": [-3.0], "extra_sd": [2.0]}
    x = standardise_inputs(np, raw, mu, sd, cfg)
    assert x.shape == (3, 8)
    assert x[:, 7] == pytest.approx((np.log10(raw[:, 4] + 1e-6) + 3.0) / 2.0, rel=1e-5)
    assert standardise_inputs(np, raw, mu, sd, {}).shape == (3, 7)


def _rows(n=40, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cd = 0.01 + 0.01 * rng.random()
        cl = 1.5 * rng.random()
        true = {"cd": cd, "cd_pressure": 0.3 * cd, "cd_viscous": 0.7 * cd,
                "cl": cl, "cl_pressure": cl, "cl_viscous": 0.0}
        pred = {k: v * (1 + bias + 0.01 * rng.standard_normal()) for k, v in true.items()}
        rows.append({"name": f"s{i}", "n": 1000, "rl2": [0.04, 0.1, 0.02, 0.03], "surf_vel_err": 0.0,
                     "surf_p_err": 0.03, "true": true, "pred": pred,
                     "near_wall": {"0-0.0001": 0.5, "0.0001-0.001": 0.2}, "forward_ms": 10.0})
    return rows


def test_summary_keeps_phase3_keys_and_detects_bias():
    s = E.summarize(_rows())
    for k in ("field_mean", "cd", "cl", "ld_spearman", "top_k", "surf_vel_over_freestream"):
        assert k in s
    assert s["cd"]["r2"] > 0.95 and s["field_mean"] == pytest.approx(0.0475)
    low = E.summarize(_rows(bias=-0.2))
    assert low["cd"]["median_signed_rel"] == pytest.approx(-0.2, abs=0.01)
    assert low["viscous_share_of_drag_true"] == pytest.approx(0.7)


def test_gates():
    prod = E.summarize(_rows())
    better = E.summarize(_rows(seed=0))
    assert E.gates(better, prod)["passed"]
    worse = dict(better, field_mean=prod["field_mean"] + 0.01)
    g = E.gates(worse, prod)
    assert not g["passed"] and not g["checks"]["fields no worse than production by more than 0.2 points"]


def test_near_wall_bands():
    true = np.zeros((4, 4))
    true[:, 0] = [1.0, 2.0, 10.0, 30.0]
    pred = true.copy()
    pred[0, 0] = 1.5                     # 50 percent wrong in the first band
    sdf = np.array([5e-5, 5e-4, 5e-3, 5e-2])
    nw = E.near_wall(pred, true, sdf, u_inf=30.0)
    assert nw["0-0.0001"] == pytest.approx(0.5)
    assert nw["0.0001-0.001"] == 0.0


# ----------------------------------------------------------------------------------- torch
def _models(torch, nn):
    from neuraflow.surrogate.transolver import build_model
    rng = np.random.default_rng(1)
    mu, sd = rng.standard_normal(12), 1.0 + rng.random(12)
    base = {"dim": 16, "heads": 2, "slices": 4, "layers": 2, "mlp_ratio": 2, "wall_eps": 0.02, "mask_nut": True}
    v1 = build_model(torch, nn, base, mu, sd)
    v2cfg = dict(base, extra_inputs=["log_sdf"], extra_mu=[-2.0], extra_sd=[1.5], wall_eps_small=2e-4)
    v2 = build_model(torch, nn, v2cfg, mu, sd)
    return v1, v2, mu, sd


def test_expanded_model_starts_exactly_at_v1():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    torch.manual_seed(0)
    v1, v2, _, _ = _models(torch, nn)
    v2.load_state_dict(T.expand_state(v1.state_dict(), v2))
    x = torch.randn(2, 50, 7)
    sdf = torch.rand(2, 50) * 0.05
    sdf[:, :5] = 0.0
    extra = torch.randn(2, 50, 1)
    with torch.no_grad():
        a = v1(x, sdf)
        b = v2(torch.cat([x, extra], -1), sdf)
    assert torch.allclose(a, b, atol=1e-6)


def test_added_blocks_start_at_zero():
    """A deeper model grown from a trained one (add_layers) computes the same output until it trains."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from neuraflow.surrogate.transolver import build_model
    torch.manual_seed(0)
    _, v2, mu, sd = _models(torch, nn)
    with torch.no_grad():
        v2.head_wall.weight.normal_()              # a trained looking start, not all zeros
    cfg3 = {"dim": 16, "heads": 2, "slices": 4, "layers": 4, "mlp_ratio": 2, "wall_eps": 0.02, "mask_nut": True,
            "extra_inputs": ["log_sdf"], "extra_mu": [-2.0], "extra_sd": [1.5], "wall_eps_small": 2e-4}
    v3 = build_model(torch, nn, cfg3, mu, sd)
    v3.load_state_dict(T.expand_state(v2.state_dict(), v3))
    assert float(v3.blocks[3].att.out.weight.abs().sum()) == 0.0
    assert float(v3.blocks[3].att.inp.weight.abs().sum()) > 0.0       # inner layers start as usual
    x = torch.randn(2, 60, 8)
    sdf = torch.rand(2, 60) * 0.05
    sdf[:, :6] = 0.0
    with torch.no_grad():
        assert torch.allclose(v2(x, sdf), v3(x, sdf), atol=1e-6)


def test_mixed_selection_draws_the_surface_share():
    rng = np.random.default_rng(3)
    ns, n = 900, 32000
    a = np.ones((n, 12), np.float32)
    a[:ns, 4] = 0.0                                   # surface nodes first, wall distance zero
    assert T.surface_count(np, a) == ns
    shares = []
    for _ in range(200):
        sel = T.mixed_selection(np, a, 16000, [0.004, 0.04], rng)
        assert len(sel) == 16000 and len(np.unique(sel)) == 16000
        shares.append(np.count_nonzero(sel < ns) / 16000)
    shares = np.array(shares)
    assert shares.min() >= 0.004 - 1e-4 and shares.max() <= 0.04 + 1e-4
    assert shares.min() < 0.007 and shares.max() > 0.025         # the whole range is used
    # a share above what the simulation has is capped at its surface nodes
    sel = T.mixed_selection(np, a, 16000, [0.2, 0.3], rng)
    assert np.count_nonzero(sel < ns) == ns


def test_two_scale_head_keeps_no_slip():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    torch.manual_seed(0)
    _, v2, mu, sd = _models(torch, nn)
    with torch.no_grad():
        v2.head_wall.weight.normal_()
        v2.head_wall.bias.normal_()
    x = torch.randn(1, 20, 8)
    sdf = torch.rand(1, 20) * 1e-3
    sdf[0, :4] = 0.0
    with torch.no_grad():
        out = v2(x, sdf)
    phys = out * torch.tensor(sd[7:11], dtype=torch.float32) + torch.tensor(mu[7:11], dtype=torch.float32)
    assert torch.all(phys[0, :4, :2].abs() < 1e-5)
    assert torch.any(phys[0, 4:, :2].abs() > 1e-3)


def test_band_error():
    torch = pytest.importorskip("torch")
    u_true = torch.tensor([[[1.0, 0.0], [10.0, 0.0], [30.0, 0.0], [0.0, 0.0]]])
    sdf = torch.tensor([[1e-5, 1e-3, 0.5, 0.0]])          # only the first two are in the band
    u_inf = torch.tensor([30.0])
    assert T.band_error(torch, u_true.clone(), u_true, sdf, u_inf).item() == 0.0
    u_pred = u_true.clone()
    u_pred[0, 0, 0] = 1.5                                   # 50 percent off: squared error 0.25
    u_pred[0, 2, 0] = 0.0                                   # outside the band, ignored
    e = T.band_error(torch, u_pred, u_true, sdf, u_inf, delta=0.02, floor=0.0)
    assert e.item() == pytest.approx(0.25 / 2)
    u_pred[0, 1, 0] = 1000.0
    capped = T.band_error(torch, u_pred, u_true, sdf, u_inf, delta=0.02, floor=0.0, cap=25.0)
    assert capped.item() == pytest.approx((0.25 + 25.0) / 2)


def test_surface_error_uses_only_wall_nodes():
    torch = pytest.importorskip("torch")
    p_true = torch.tensor([[2.0, -1.0, 5.0, 7.0]])
    sdf = torch.tensor([[0.0, 0.0, 1e-3, 0.5]])             # the first two are on the section
    p_pred = p_true.clone()
    p_pred[0, 2:] = 0.0                                     # errors off the wall do not count
    assert T.surface_error(torch, p_pred, p_true, sdf).item() == 0.0
    p_pred[0, 0] = 2.0 * 1.1                                # 10 percent on one of the two
    expected = ((0.2 ** 2) / (2.0 ** 2 + 1.0 ** 2)) ** 0.5
    assert T.surface_error(torch, p_pred, p_true, sdf).item() == pytest.approx(expected, rel=1e-5)


def _circle(n=400, r=0.5):
    """A closed polygon (lines a -> a+1) with outward unit normals at the points."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    lines = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)
    lengths = np.linalg.norm(pts[lines[:, 1]] - pts[lines[:, 0]], axis=1)
    pn = pts / r
    cell_normals = 0.5 * (pn[lines[:, 0]] + pn[lines[:, 1]])
    return pts, lines, lengths, cell_normals


def test_surface_node_weights_match_the_cell_integral():
    pts, lines, lengths, cn = _circle()
    rng = np.random.default_rng(0)
    p = rng.normal(size=len(pts))
    W = T.surface_node_weights(np, lines, lengths, cn, len(pts))
    cell = (0.5 * (p[lines[:, 0]] + p[lines[:, 1]]))[:, None] * cn * lengths[:, None]
    assert np.allclose(p @ W, cell.sum(0), rtol=1e-12, atol=1e-12)
    # a constant pressure gives no net force on a closed body
    assert np.allclose(np.ones(len(pts)) @ W, 0.0, atol=1e-12)


def test_coefficient_weights_rotate_into_drag_and_lift():
    pts, lines, lengths, cn = _circle()
    W = T.surface_node_weights(np, lines, lengths, cn, len(pts))
    p = pts[:, 0].copy()                    # pressure growing with x pushes along +x (n points outward)
    for aoa in (0.0, np.radians(5.0), np.radians(-3.0)):
        wd, wl = T.coefficient_weights(np, W, aoa, 30.0)
        F = p @ W
        cd = 2.0 / 30.0 ** 2 * (np.cos(aoa) * F[0] + np.sin(aoa) * F[1])
        cl = 2.0 / 30.0 ** 2 * (-np.sin(aoa) * F[0] + np.cos(aoa) * F[1])
        assert np.isclose(p @ wd, cd) and np.isclose(p @ wl, cl)


def test_force_batch_puts_every_surface_node_first():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n, ns, npts = 300, 40, 120
    a = rng.normal(size=(2, n, 12)).astype(np.float32)
    a[:, :, 11] = 0.0
    a[:, :ns, 11] = 1.0
    a[:, :ns, 4] = 0.0                       # wall distance zero on the section
    fw = {"ns": np.array([ns, ns]), "wd": rng.normal(size=(2, ns)).astype(np.float32),
          "wl": rng.normal(size=(2, ns)).astype(np.float32)}
    cfg = T.config(npts=npts)
    mu, sd = np.zeros(12), np.ones(12)
    x, y, d, u, wd, wl = T.make_batch(np, torch, a, [0, 1], cfg, mu, sd, rng, train=True, fw=fw)
    assert x.shape == (2, npts, 7) and wd.shape == (2, npts)
    assert torch.equal(d[:, :ns], torch.zeros(2, ns))
    assert torch.allclose(wd[:, :ns], torch.tensor(fw["wd"])) and torch.count_nonzero(wd[:, ns:]) == 0
    # the force error is zero for a perfect prediction and positive otherwise
    p = torch.tensor(a[:, :npts, 9])
    e0 = T.force_error(torch, p, p, wd, wl)
    e1 = T.force_error(torch, p * 1.1, p, wd, wl)
    assert torch.all(e0 == 0) and torch.all(e1 > 0)


def test_train_seed_varies_training_and_keeps_the_split():
    from neuraflow.surrogate import training as T
    base = T.config(name="a")
    assert T.train_seed(base) == base["seed"] == 0
    assert T.train_seed(T.config(name="b", train_seed=2)) == 2
    with pytest.raises(ValueError):
        T.config(name="c", trainseed=2)
