"""Training the surrogate: data splits, batches, losses and the learning rate schedule.

The recipe is the one that produced the Phase 3 model (relative L2 on standardised fields,
16,000 random points of the 32,000 point cache per simulation, two simulations per step,
AdamW, gradient clipping at 1, non finite steps skipped), so a run started from the v1
weights continues exactly where the study project stopped. Two additions, both off by default:

* a near wall loss (w_band > 0): the squared relative velocity error at nodes closer to the
  wall than band_delta. The standard loss is a relative L2 over the whole field, where nodes
  in the viscous sublayer carry velocities of 1 to 2 m/s against 50 m/s outside, so being 50
  percent wrong there barely moves it. Yet those nodes set the wall velocity gradient, hence
  the wall shear, hence most of the drag at these Reynolds numbers.
* the two scale wall head and the log wall distance input (see transolver.py).
* more depth on top of a trained model (add_layers > 0, November 2026): the extra Transolver blocks start
  with their output layers at zero, so the deeper model computes exactly what it started from.
* a random point mix (mix_surface = [lo, hi], November 2026): every training sample draws its share of
  surface nodes log uniformly between lo and hi (for example 0.4 to 4 percent), so the model sees both the
  share of its usual training batches (about 3 percent) and that of a full mesh (about 0.6 percent).
  Transolver pools over the whole point set, and a model trained at one share predicts the surface
  pressure worse at another (30 October); this asks it to be indifferent to the share.
* a pressure force loss (w_force > 0, October 2026): the error of the pressure parts of drag and
  lift, integrated over the section with the benchmark's own rule. Pressure drag is a small
  difference of large forces on the front and back of the section, so a model can have a good
  surface pressure and still a poor pressure drag; this loss asks for the integral itself. It
  needs every surface node in each batch (all_surface) and the per node weights from
  surface_node_weights, precomputed once per simulation (train_app.py::force_weights).

torch is passed in or imported lazily, so the rest of the library never needs it.
"""
from __future__ import annotations

import math

from neuraflow.surrogate.transolver import IN_COLS, OUT_COLS, SDF_COL, extra_features

DEFAULTS = {
    "dim": 256, "heads": 8, "slices": 64, "layers": 8, "mlp_ratio": 2,
    "wall_eps": 0.02, "mask_nut": True,
    "npts": 16_000, "batch": 2, "n_val": 100, "seed": 0,
    "epochs": 100, "lr": 1e-4, "wd": 1e-5, "warmup_frac": 0.03, "lr_floor": 0.01, "clip": 1.0,
    "w_band": 0.0, "band_delta": 0.02, "band_floor": 0.01, "band_cap": 25.0, "w_surf_p": 0.0,
    "w_force": 0.0, "force_floor_cd": 1e-3, "force_floor_cl": 0.1, "force_cap": 4.0, "force_power": 2,
    "all_surface": False,
    "extra_inputs": [], "wall_eps_small": None,
    "init": "v1", "time_budget_h": 5.0, "amp": "fp16",
    "add_layers": 0, "mix_surface": None,
    # seed of the training randomness only (initial weights of added layers, batch order, point draws); "seed"
    # also draws the validation split, so a seed study changes train_seed and keeps the split (14 Nov 2026)
    "train_seed": None,
    # our own CFD added to the training set (field model v5, 27 Nov 2026): the cache directory on the volume,
    # the manifest splits whose cases join the training set, and how many times each of them is drawn per epoch.
    # The validation and test sets stay the benchmark's (split_ids draws them from full_train and full_test only).
    "cache": "cache", "extra_train": [], "extra_repeat": 1,
}


def extra_training_ids(names, manifest, splits, repeat=1):
    """Indices of the cases in the given manifest splits, each listed `repeat` times, for the training set."""
    pos = {n: i for i, n in enumerate(names)}
    base = set(manifest["full_train"]) | set(manifest["full_test"])
    ids = []
    for s in splits:
        for n in manifest[s]:
            if n in base:
                raise ValueError(f"{n} is a benchmark case; extra training cases must be new")
            ids.append(pos[n])
    return ids * int(repeat)


def train_seed(cfg: dict) -> int:
    return int(cfg["seed"] if cfg.get("train_seed") is None else cfg["train_seed"])


def config(**overrides) -> dict:
    unknown = set(overrides) - set(DEFAULTS) - {"name", "notes"}
    if unknown:
        raise ValueError(f"unknown training options: {sorted(unknown)}")
    cfg = dict(DEFAULTS)
    cfg.update(overrides)
    return cfg


def split_ids(names, manifest, n_val=100, seed=0):
    """The study project's split: the official full_test is the test set; 100 of full_train,
    drawn with seed 0, are held out for validation. Indices refer to the sorted name list."""
    import numpy as np

    pos = {n: i for i, n in enumerate(names)}
    tr_all = [pos[n] for n in manifest["full_train"]]
    te = [pos[n] for n in manifest["full_test"]]
    rng = np.random.default_rng(seed)
    rng.shuffle(tr_all)
    va, tr = tr_all[:n_val], tr_all[n_val:]
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    return tr, va, te


def extra_stats(np, sub, ids, names):
    """Mean and spread of the extra input columns over the training simulations (every 16th
    point of the first 200, the sample the v1 normalisation used)."""
    if not names:
        return [], []
    acc = np.concatenate([np.asarray(sub[i][::16, SDF_COL]) for i in ids[:200]], 0)
    e = extra_features(np, acc, names)
    return e.mean(0).tolist(), (e.std(0) + 1e-8).tolist()


def make_batch(np, torch, sub, ids, cfg, mu, sd, rng=None, train=True, fw=None):
    """Standardised inputs and targets, raw wall distance and free stream speed for a batch.

    With fw (the force weights: per simulation surface node count ns and weights wd, wl), every
    surface node is in the batch (the cache stores them first) and two more tensors are returned:
    the drag and lift weights of each batch node, zero away from the section."""
    xs, ys, ds, us, wds, wls = [], [], [], [], [], []
    extras = cfg.get("extra_inputs") or []
    for i in ids:
        a = sub[i]
        ns = int(fw["ns"][i]) if fw is not None else 0
        if train and fw is not None:
            rest = rng.choice(a.shape[0] - ns, cfg["npts"] - ns, replace=False) + ns
            sel = np.concatenate([np.arange(ns), rest])
        elif train and cfg.get("mix_surface"):
            sel = mixed_selection(np, a, cfg["npts"], cfg["mix_surface"], rng)
        elif train:
            sel = rng.choice(a.shape[0], cfg["npts"], replace=False)
        else:
            sel = np.arange(min(cfg["npts"], a.shape[0]))
        if fw is not None:
            wd, wl = np.zeros(len(sel), np.float32), np.zeros(len(sel), np.float32)
            wd[:ns], wl[:ns] = fw["wd"][i, :ns], fw["wl"][i, :ns]    # surface rows come first either way
            wds.append(wd)
            wls.append(wl)
        raw = np.asarray(a[sel])
        x = (raw[:, IN_COLS] - mu[IN_COLS]) / sd[IN_COLS]
        if extras:
            e = extra_features(np, raw[:, SDF_COL], extras)
            x = np.concatenate([x, (e - np.asarray(cfg["extra_mu"])) / np.asarray(cfg["extra_sd"])], -1)
        xs.append(x)
        ys.append((raw[:, OUT_COLS] - mu[OUT_COLS]) / sd[OUT_COLS])
        ds.append(raw[:, SDF_COL])
        us.append(float(np.hypot(raw[0, 2], raw[0, 3])))
    f = lambda v: torch.tensor(np.stack(v), dtype=torch.float32)
    if fw is not None:
        return f(xs), f(ys), f(ds), torch.tensor(us, dtype=torch.float32), f(wds), f(wls)
    return f(xs), f(ys), f(ds), torch.tensor(us, dtype=torch.float32)


def surface_count(np, a, head=4096):
    """Number of surface nodes of a cached simulation: the cache stores them first, with wall distance 0."""
    return int(np.count_nonzero(np.asarray(a[: min(head, a.shape[0]), SDF_COL]) == 0))


def mixed_selection(np, a, npts, share, rng):
    """Indices of npts nodes whose share of surface nodes is drawn log uniformly in share = [lo, hi]."""
    lo, hi = float(share[0]), float(share[1])
    ns = surface_count(np, a)
    f = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    k = int(min(ns, max(1, round(f * npts))))
    s = rng.choice(ns, k, replace=False)
    v = rng.choice(a.shape[0] - ns, npts - k, replace=False) + ns
    return np.concatenate([s, v])


def surface_node_weights(np, lines, lengths, cell_normals, n_points):
    """Per node weights W (n_points, 2) with sum_i p_i W_i equal to the benchmark's pressure force
    integral sum_c L_c n_c (p_a + p_b) / 2 over the line cells c = (a, b) of the section.

    airfrans (Simulation.force) moves the point pressure to the cells by averaging the two end
    points, then integrates p n over each cell's length; that is linear in p, so it can be written
    once per simulation as a weight per surface node."""
    W = np.zeros((n_points, 2))
    half = 0.5 * np.asarray(lengths, dtype=float)[:, None] * np.asarray(cell_normals, dtype=float)[:, :2]
    lines = np.asarray(lines)
    np.add.at(W, lines[:, 0], half)
    np.add.at(W, lines[:, 1], half)
    return W


def coefficient_weights(np, W, aoa_rad, u_inf):
    """Weights that turn kinematic surface pressure (p over rho) into the pressure parts of the drag
    and lift coefficients, for a chord of 1 as in AirfRANS: cdp = sum_i p_i wd_i."""
    d = np.array([math.cos(aoa_rad), math.sin(aoa_rad)])
    lift = np.array([-math.sin(aoa_rad), math.cos(aoa_rad)])
    k = 2.0 / u_inf ** 2
    return k * (W @ d), k * (W @ lift)


def pressure_coefficients(torch, p, wd, wl):
    """Pressure parts of Cd and Cl per simulation from the batch's kinematic pressure (B, N)."""
    return (p * wd).sum(1), (p * wl).sum(1)


def force_error(torch, p_pred, p_true, wd, wl, floor_cd=1e-3, floor_cl=0.1, cap=4.0, power=2):
    """Relative error of the pressure drag plus that of the pressure lift, per simulation, squared
    (power 2) or absolute (power 1). Floors keep the few simulations with almost no pressure drag
    bounded; each term is capped. The absolute form keeps the gradient the same size however large
    the error is: the squared form made training unstable at full learning rate (30 October)."""
    cdp, clp = pressure_coefficients(torch, p_pred, wd, wl)
    cdt, clt = pressure_coefficients(torch, p_true, wd, wl)
    ed = ((cdp - cdt) / (cdt.abs() + floor_cd)).abs() ** power
    el = ((clp - clt) / (clt.abs() + floor_cl)).abs() ** power
    return ed.clamp(max=cap) + el.clamp(max=cap)


def field_loss(torch, pred, true):
    """Mean over the batch of the relative L2 error of each standardised field (Phase 3 loss)."""
    num = torch.linalg.norm(pred - true, dim=1)
    den = torch.linalg.norm(true, dim=1) + 1e-8
    return (num / den).mean()


def band_error(torch, u_pred, u_true, sdf, u_inf, delta=0.02, floor=0.01, cap=25.0):
    """Squared relative velocity error per simulation over nodes with 0 < d < delta.

    u_pred, u_true: (B, N, 2) physical velocity; sdf: (B, N) physical wall distance;
    u_inf: (B,) free stream speed. The denominator has a floor of floor * u_inf so that nodes
    in reversed flow, where the true speed passes through zero, stay bounded, and each node's
    term is capped. Returns (B,) values; a simulation with no band nodes contributes zero.
    """
    band = (sdf > 0) & (sdf < delta)
    den = ((u_true ** 2).sum(-1) + (floor * u_inf[:, None]) ** 2).clamp(min=1e-12)
    err = (((u_pred - u_true) ** 2).sum(-1) / den).clamp(max=cap)
    err = torch.where(band, err, torch.zeros_like(err))     # nodes outside the band never reach the sum
    n = band.sum(1).clamp(min=1)
    return err.sum(1) / n


def surface_error(torch, p_pred, p_true, sdf):
    """Relative L2 error of the pressure on the section's nodes (wall distance exactly zero),
    per simulation. Pressure drag is a small difference of large pressure forces on the front
    and the back of the section, so it needs the surface pressure more accurately than the
    whole field loss asks for."""
    surf = (sdf == 0).float()
    num = (((p_pred - p_true) ** 2) * surf).sum(1)
    den = ((p_true ** 2) * surf).sum(1).clamp(min=1e-12)
    return (num / den).sqrt()


def lr_factor(step: int, total: int, warmup_frac: float = 0.03, floor: float = 0.01) -> float:
    """Linear warm up, then cosine decay to floor times the peak."""
    w = max(1, int(total * warmup_frac))
    if step < w:
        return (step + 1) / w
    p = min(1.0, (step - w) / max(1, total - w))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


def expand_state(v1_state: dict, model) -> dict:
    """Map a v1 state dict onto a model with extra inputs and or the wall head.

    New input columns get zero weights and the wall head starts at zero, so the expanded
    model computes exactly what v1 computed until training moves those weights.
    """
    import re

    import torch

    new = model.state_dict()
    buffers = {k for k, _ in model.named_buffers()}
    old_blocks = {int(m.group(1)) for k in v1_state for m in [re.match(r"blocks\.(\d+)\.", k)] if m}
    n_old = max(old_blocks) + 1 if old_blocks else 0
    out = {}
    for k, v in new.items():
        m = re.match(r"blocks\.(\d+)\.", k)
        if m and int(m.group(1)) >= n_old and k not in v1_state:
            # an added block: fresh weights, but its two output layers at zero, so the block adds nothing
            # to the residual stream until training moves them
            out[k] = torch.zeros_like(v) if (".att.out." in k or ".mlp.2." in k) else v.clone()
            continue
        if k in v1_state:
            old = v1_state[k]
            if old.shape == v.shape:
                out[k] = old.clone()
            elif k == "embed.0.weight" and old.shape[0] == v.shape[0] and old.shape[1] < v.shape[1]:
                w = torch.zeros_like(v)
                w[:, : old.shape[1]] = old
                out[k] = w
            else:
                raise ValueError(f"cannot map {k}: {tuple(old.shape)} -> {tuple(v.shape)}")
        elif k.startswith("head_wall.") or k in buffers:
            out[k] = v.clone()
        else:
            raise ValueError(f"{k} is neither in the v1 weights nor a new layer")
    return out
