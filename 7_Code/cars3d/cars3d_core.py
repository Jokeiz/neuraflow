"""Transolver for the surface pressure of DrivAerNet++ cars: the model, batching, the training loop,
evaluation and full resolution prediction.

Used by the Kaggle training notebook (inlined) and by modal_timing.py (speed and smoke test on
synthetic data). Physics attention as in Wu et al. (ICML 2024) and in our 2D field model; here the
input per surface point is its position (standardised) and outward normal, the output is the
standardised pressure.

The point mix lesson from the 2D model is built in: training draws random subsets of NPTS vertices
from each car's stored sample (itself a uniform draw over the vertices), and full resolution
prediction splits all vertices of a car into random chunks of the same size, so the model always
sees the same kind of point set.
"""
from __future__ import annotations

import math
import time

import numpy as np


def build_model(torch, nn, d=256, heads=8, slices=64, layers=10, mlp_ratio=2, c_in=6, c_out=1, ckpt=False,
                sums32=True):
    """ckpt: recompute each block in the backward pass (activation checkpointing) to fit a wider or deeper
    model into a T4's 16 GB, at about a third more compute per step.
    sums32: the sum over the points and the slice attention run in float32 with autocast off. False gives
    the arithmetic of the models trained up to 12 November 2026, where both ran in half precision; the
    weights are the same either way (see PhysicsAttention.forward)."""
    class PhysicsAttention(nn.Module):
        def __init__(s):
            super().__init__()
            s.h, s.m, s.dh = heads, slices, d // heads
            s.inp = nn.Linear(d, d)
            s.slice = nn.Linear(s.dh, slices)
            s.temp = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
            s.q = nn.Linear(s.dh, s.dh)
            s.k = nn.Linear(s.dh, s.dh)
            s.v = nn.Linear(s.dh, s.dh)
            s.out = nn.Linear(d, d)

        def forward(s, x):
            B, N, _ = x.shape
            z = s.inp(x).view(B, N, s.h, s.dh).transpose(1, 2)                 # B h N dh
            logits = s.slice(z)                                                 # B h N m
            if not sums32:
                w = torch.softmax((logits / s.temp.clamp(min=0.1)).float(), -1)
                t = torch.einsum("bhnm,bhnd->bhmd", w, z.float()) / w.sum(2).unsqueeze(-1).clamp(min=1e-3)
                t, w = t.to(z.dtype), w.to(z.dtype)
                a = torch.softmax((s.q(t).float() @ s.k(t).float().transpose(-1, -2)) / math.sqrt(s.dh), -1).to(z.dtype)
                y = torch.einsum("bhnm,bhmd->bhnd", w, a @ s.v(t))
                return s.out(y.transpose(1, 2).reshape(B, N, -1))
            # Under fp16 autocast, torch.einsum and @ compute in half precision whatever the dtype of their
            # inputs, so the .float() calls above never protected the sum over the points. A slice that
            # gathers a few thousand of a car's 32,000 points sums past the fp16 limit of 65,504, and the
            # step's loss is lost. The heavier model's first full session skipped up to two thirds of its
            # steps and saw NaN on most validations for this reason (12 November 2026, logs/fp16_sums.json).
            with torch.autocast(device_type=x.device.type, enabled=False):
                zf = z.float()
                w = torch.softmax(logits.float() / s.temp.clamp(min=0.1), -1)
                t = torch.einsum("bhnm,bhnd->bhmd", w, zf) / w.sum(2).unsqueeze(-1).clamp(min=1e-3)
                a = torch.softmax(s.q(t) @ s.k(t).transpose(-1, -2) / math.sqrt(s.dh), -1)
                v = s.v(t)
            # back under autocast: each point mixes its slices with weights that sum to one, so this sum
            # stays inside the range of the slice values and half precision is safe
            y = torch.einsum("bhnm,bhmd->bhnd", w.to(z.dtype), (a @ v).to(z.dtype))
            return s.out(y.transpose(1, 2).reshape(B, N, -1))

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.att = PhysicsAttention()
            s.mlp = nn.Sequential(nn.Linear(d, d * mlp_ratio), nn.GELU(), nn.Linear(d * mlp_ratio, d))

        def forward(s, x):
            # the residual stream stays in float32 under fp16 autocast: after a few epochs its values
            # outgrow fp16 (the first run went to NaN at step 7,000 when they did)
            x = x + s.att(s.n1(x)).float()
            return x + s.mlp(s.n2(x)).float()

    class CarTransolver(nn.Module):
        def __init__(s):
            super().__init__()
            s.embed = nn.Sequential(nn.Linear(c_in, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            s.blocks = nn.ModuleList([Block() for _ in range(layers)])
            s.norm = nn.LayerNorm(d)
            s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c_out))

        def forward(s, x):
            h = s.embed(x).float()
            for b in s.blocks:
                if ckpt and s.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    h = checkpoint(b, h, use_reentrant=False)
                else:
                    h = b(h)
            return s.head(s.norm(h)).float().squeeze(-1)

    return CarTransolver()


class Norm:
    """Standardisation of inputs (position) and target (pressure), from the training cars."""

    def __init__(self, xyz_mu, xyz_sd, p_mu, p_sd):
        self.xyz_mu = np.asarray(xyz_mu, np.float32)
        self.xyz_sd = np.asarray(xyz_sd, np.float32)
        self.p_mu, self.p_sd = float(p_mu), float(p_sd)

    def inputs(self, xyz, nrm):
        return np.concatenate([(np.asarray(xyz, np.float32) - self.xyz_mu) / self.xyz_sd,
                               np.asarray(nrm, np.float32)], -1)

    def target(self, p):
        return (np.asarray(p, np.float32) - self.p_mu) / self.p_sd

    def pressure(self, y):
        return np.asarray(y, np.float32) * self.p_sd + self.p_mu

    def to_dict(self):
        return dict(xyz_mu=self.xyz_mu.tolist(), xyz_sd=self.xyz_sd.tolist(), p_mu=self.p_mu, p_sd=self.p_sd)


def make_batch(rows, xyz, nrm, pp, norm: Norm, npts, rng, train=True):
    """Stack one random NPTS subset per car (fixed first NPTS rows when not training).
    Training mirrors half the cars in y (the cars and the flow are symmetric about y = 0)."""
    B = len(rows)
    X = np.empty((B, npts, 6), np.float32)
    Y = np.empty((B, npts), np.float32)
    n_keep = xyz.shape[1]
    for i, r in enumerate(rows):
        idx = np.sort(rng.choice(n_keep, npts, replace=False)) if train else np.arange(npts)
        cx, cn, cp = np.asarray(xyz[r])[idx], np.asarray(nrm[r])[idx], np.asarray(pp[r])[idx]
        X[i] = norm.inputs(cx, cn)
        if train and rng.random() < 0.5:
            X[i, :, 1] = (-cx[:, 1] - norm.xyz_mu[1]) / norm.xyz_sd[1]
            X[i, :, 4] = -X[i, :, 4]
        Y[i] = norm.target(cp)
    return X, Y


def lr_at(frac, lr_max, warm=0.03, floor=0.02):
    """Time based schedule: linear warm up, then cosine to floor * lr_max at the end of the budget."""
    frac = min(max(frac, 0.0), 1.0)
    if frac < warm:
        return lr_max * (0.05 + 0.95 * frac / warm)
    t = (frac - warm) / (1 - warm)
    return lr_max * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


def train_step(torch, net, model, opt, scaler, xb, yb, clip=1.0):
    """One optimisation step under fp16 autocast: mean squared error on the standardised pressure.
    Returns the loss as a float, or None when the loss is not finite (the step is then skipped).

    Nothing of the graph outlives the call. The first version of the loop kept the loss tensor of a
    skipped step alive, and with it every activation of that forward pass, through the next forward
    pass. The deployed model (5.9 GB a car) had room for both on a T4; the heavier one (9.7 GB) did not,
    and its first Kaggle session stopped with an out of memory error after 39 minutes (11 November 2026).
    """
    with torch.autocast("cuda", dtype=torch.float16):
        loss = ((net(xb).float() - yb) ** 2).mean()
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        return None
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()
    return float(loss.item())


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-12))


def predict_points(torch, model, X, npts, device, rng, amp=True, chunk_batch=1):
    """Predict standardised pressure for all rows of X (N, 6): random partition into chunks of npts
    points (the last chunk is filled up with random repeats), so every forward pass sees a point set
    drawn like the training sets. Returns (N,) float32 and the GPU seconds spent."""
    N = len(X)
    perm = rng.permutation(N)
    n_chunks = max(1, math.ceil(N / npts))
    pad = n_chunks * npts - N
    if pad:
        perm = np.concatenate([perm, rng.choice(N, pad, replace=N < pad)])
    chunks = perm.reshape(n_chunks, npts)
    out = np.zeros(N, np.float32)
    cnt = np.zeros(N, np.float32)
    secs = 0.0
    with torch.no_grad():
        for i in range(0, n_chunks, chunk_batch):
            ids = chunks[i:i + chunk_batch]
            xb = torch.from_numpy(X[ids]).to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                yb = model(xb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            secs += time.perf_counter() - t0
            yb = yb.float().cpu().numpy()
            np.add.at(out, ids.ravel(), yb.ravel())
            np.add.at(cnt, ids.ravel(), 1.0)
    return out / np.maximum(cnt, 1.0), secs


def force_from_vertices(p, nrm, area_v):
    """Pressure force from vertex values: F = - sum p n a (outward normals, vertex areas)."""
    return -(np.asarray(p, np.float64)[:, None] * np.asarray(nrm, np.float64) * np.asarray(area_v, np.float64)[:, None]).sum(0)


def r2(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(1 - ((pred - true) ** 2).sum() / max(((true - true.mean()) ** 2).sum(), 1e-30))
