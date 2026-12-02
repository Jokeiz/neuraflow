"""Data, model, training, evaluation and export for the browser fluid surrogate.

Everything here runs on one GPU. Data comes from LabFluid, the verified port of
the lab's solver, so the network learns the same dynamics the page runs.

Scenarios, mixed within every batch:
  cavity   edge walls and the sustained lid of the lab's default fluid scene,
           dye blobs and brush dots, sometimes a drawn wall
  tg       the lab's Taylor Green preset, varied in wavenumber, amplitude, phase
  vortex   random vortex fields, with or without walls and lid

Each trajectory is simulated at 256 x 256 and stored every EVERY steps on the
64 x 64 grid the page's surrogate uses (down4, the page's own resampling).
Training pairs are frames HORIZON / EVERY apart.
"""
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab_ns_torch import LabFluid, down4, wall_down4, lab_vorticity

N, M = 256, 64
HORIZON, EVERY = 16, 8
GAP = HORIZON // EVERY
SCEN = ["cavity", "tg", "vortex"]


# ======================================================================= fields
def _xy(dev):
    j, i = torch.meshgrid(torch.arange(N, device=dev, dtype=torch.float32),
                          torch.arange(N, device=dev, dtype=torch.float32), indexing="ij")
    return i, j


def blobs(rng, dev, n, amp=(0.4, 1.5), sig=(0.03, 0.15)):
    i, j = _xy(dev)
    out = torch.zeros(N, N, device=dev)
    for _ in range(n):
        cx, cy = rng.uniform(0.1, 0.9) * N, rng.uniform(0.1, 0.9) * N
        s = rng.uniform(*sig) * N
        out += rng.uniform(*amp) * torch.exp(-((i - cx) ** 2 + (j - cy) ** 2) / (2 * s * s))
    return out


def brush_dots(rng, dev, n):
    """Dye dropped the way the page's brush drops it: discs with a 1 - r^2/R^2 falloff."""
    i, j = _xy(dev)
    out = torch.zeros(N, N, device=dev)
    for _ in range(n):
        cx, cy = rng.uniform(0.05, 0.95) * N, rng.uniform(0.05, 0.95) * N
        R = rng.uniform(6, 20)
        r2 = (i - cx) ** 2 + (j - cy) ** 2
        out += torch.where(r2 < R * R, 1 - r2 / (R * R), 0.0) * rng.uniform(0.5, 1.4)
    return out


def wall_strokes(rng, dev, n):
    """Walls drawn like shift drag: runs of discs along short segments."""
    i, j = _xy(dev)
    w = torch.zeros(N, N, device=dev)
    for _ in range(n):
        x0, y0 = rng.uniform(0.15, 0.85) * N, rng.uniform(0.15, 0.85) * N
        ang, L = rng.uniform(0, 2 * math.pi), rng.uniform(10, 70)
        R = rng.uniform(5, 14)
        for t in np.linspace(0, 1, 12):
            cx, cy = x0 + t * L * math.cos(ang), y0 + t * L * math.sin(ang)
            w[((i - cx) ** 2 + (j - cy) ** 2) < R * R] = 1.0
    return w


def edge(dev):
    w = torch.zeros(N, N, device=dev)
    w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = 1.0
    return w


def vortex_field(rng, dev):
    i, j = _xy(dev)
    psi = torch.zeros(N, N, device=dev)
    for _ in range(rng.randint(3, 10)):
        cx, cy = rng.uniform(0.1, 0.9) * N, rng.uniform(0.1, 0.9) * N
        s = rng.uniform(0.04, 0.14) * N
        psi += rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * torch.exp(
            -((i - cx) ** 2 + (j - cy) ** 2) / (2 * s * s))
    pp = F.pad(psi[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    u = 0.5 * (pp[2:, 1:-1] - pp[:-2, 1:-1])
    v = -0.5 * (pp[1:-1, 2:] - pp[1:-1, :-2])
    sp = torch.sqrt(u * u + v * v).max().clamp(min=1e-6)
    s = rng.uniform(0.2, 1.0) / sp
    return u * s, v * s


def tg_field(rng, dev):
    i, j = _xy(dev)
    k = rng.choice([2, 3, 4, 4, 4, 5, 6])
    amp = 1.0 if rng.random() < 0.3 else rng.uniform(0.3, 1.2)
    phx, phy = (0.0, 0.0) if rng.random() < 0.3 else (rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi))
    x, y = 2 * math.pi * i / N + phx, 2 * math.pi * j / N + phy
    u = amp * torch.sin(k * x) * torch.cos(k * y)
    v = -amp * torch.cos(k * x) * torch.sin(k * y)
    kd = k if rng.random() < 0.5 else rng.choice([2, 3, 4, 5, 6])
    dye = 0.5 + 0.5 * torch.sin(kd * x) * torch.cos(kd * y)
    if rng.random() < 0.4:
        dye = blobs(rng, dev, rng.randint(1, 4))
    return u, v, dye


def scenario(rng, dev):
    """One initial state: (u, v, dye, wall, lid, scenario index)."""
    z = torch.zeros(N, N, device=dev)
    kind = rng.choices([0, 1, 2], weights=[0.4, 0.3, 0.3])[0]
    if kind == 0:                                    # cavity, the lab's default fluid scene
        wall = edge(dev)
        lid = 0.6 if rng.random() < 0.7 else rng.uniform(0.3, 0.9)
        u, v = (z.clone(), z.clone()) if rng.random() < 0.5 else vortex_field(rng, dev)
        if rng.random() < 0.3:                       # the preset's own central blob
            i, j = _xy(dev)
            s = 0.18 * N
            dye = 1.5 * torch.exp(-((i - N / 2) ** 2 + (j - N / 2) ** 2) / (2 * s * s))
        else:
            dye = blobs(rng, dev, rng.randint(1, 5))
        dye = dye + brush_dots(rng, dev, rng.randint(0, 6))
        if rng.random() < 0.2:
            wall = torch.maximum(wall, wall_strokes(rng, dev, rng.randint(1, 3)))
    elif kind == 1:                                  # Taylor Green
        u, v, dye = tg_field(rng, dev)
        wall = edge(dev) if rng.random() < 0.2 else z.clone()
        lid = 0.0
        if rng.random() < 0.15:
            wall = torch.maximum(wall, wall_strokes(rng, dev, rng.randint(1, 2)))
    else:                                            # random vortices
        u, v = vortex_field(rng, dev)
        r = rng.random()
        wall = z.clone() if r < 0.5 else edge(dev)
        if r > 0.8:
            wall = torch.maximum(wall, wall_strokes(rng, dev, rng.randint(1, 3)))
        lid = rng.uniform(0.3, 0.9) if (r >= 0.5 and rng.random() < 0.3) else 0.0
        dye = blobs(rng, dev, rng.randint(1, 5)) + brush_dots(rng, dev, rng.randint(0, 5))
        if rng.random() < 0.3:
            dye = dye + 0.5 + 0.5 * torch.sin(2 * math.pi * rng.randint(2, 6) * _xy(dev)[1] / N)
    return u, v, dye, wall, lid, kind


# ======================================================================= data
@torch.no_grad()
def simulate(n_traj, seed, dev, batch=128, steps=800, log=print):
    """Returns frames [n, T, 3, 64, 64] (fp16), walls [n, 64, 64], lids [n], kinds [n]."""
    rng = random.Random(seed)
    T = steps // EVERY
    frames = torch.empty(n_traj, T, 3, M, M, dtype=torch.float16, device=dev)
    walls = torch.empty(n_traj, M, M, device=dev)
    lids = torch.empty(n_traj, device=dev)
    kinds = torch.empty(n_traj, dtype=torch.long, device=dev)
    t0 = time.time()
    for b0 in range(0, n_traj, batch):
        B = min(batch, n_traj - b0)
        sim = LabFluid(B, N=N, device=dev)
        init = [scenario(rng, dev) for _ in range(B)]
        sim.u = torch.stack([s[0] for s in init])
        sim.v = torch.stack([s[1] for s in init])
        sim.dye = torch.stack([s[2] for s in init])
        w = torch.stack([s[3] for s in init])
        sim.set_walls(w)
        sim.u = torch.where(sim.isw, 0.0, sim.u)
        sim.v = torch.where(sim.isw, 0.0, sim.v)
        sim.dye = torch.where(sim.isw, 0.0, sim.dye)
        sim.lid = torch.tensor([s[4] for s in init], device=dev, dtype=torch.float32)
        walls[b0:b0 + B] = wall_down4(w)
        lids[b0:b0 + B] = sim.lid
        kinds[b0:b0 + B] = torch.tensor([s[5] for s in init], device=dev)
        for t in range(steps):
            if t % EVERY == 0:
                frames[b0:b0 + B, t // EVERY, 0] = down4(sim.u).half()
                frames[b0:b0 + B, t // EVERY, 1] = down4(sim.v).half()
                frames[b0:b0 + B, t // EVERY, 2] = down4(sim.dye).half()
            sim.frame()
        bad = ~torch.isfinite(frames[b0:b0 + B].float()).all(dim=(1, 2, 3, 4))
        if bad.any():
            log("  warning: {} trajectories went non finite and are zeroed".format(int(bad.sum())))
            frames[b0:b0 + B][bad] = 0
        log("  simulated {}/{} trajectories, {:.0f} s".format(b0 + B, n_traj, time.time() - t0))
    return frames, walls, lids, kinds


# ======================================================================= model
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        s = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(s * torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x.float())
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.m1, self.m2
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w1)
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))


class SpectralConvMatmul(nn.Module):
    """The same operator with DFT matrices, because ONNX has no FFT (mirrors
    rfft2 and irfft2, including the Hermitian weights on the inverse)."""

    def __init__(self, src, H, W=None):
        super().__init__()
        W = W or H
        self.m1, self.m2, self.H, self.W = src.m1, src.m2, H, W
        p = torch.arange(H).float(); h = torch.arange(H).float()
        q = torch.arange(W).float(); w = torch.arange(W // 2 + 1).float()
        ang = -2 * math.pi * torch.outer(h, p) / H
        self.register_buffer("Fr", torch.cos(ang)); self.register_buffer("Fi", torch.sin(ang))
        ang2 = -2 * math.pi * torch.outer(q, w) / W
        self.register_buffer("Gr", torch.cos(ang2)); self.register_buffer("Gi", torch.sin(ang2))
        ang3 = 2 * math.pi * torch.outer(p, h) / H
        self.register_buffer("Ir", torch.cos(ang3) / H); self.register_buffer("Ii", torch.sin(ang3) / H)
        c = torch.full((W // 2 + 1,), 2.0); c[0] = 1.0
        if W % 2 == 0:
            c[-1] = 1.0
        ang4 = 2 * math.pi * torch.outer(w, q) / W
        self.register_buffer("A", (c[:, None] * torch.cos(ang4)) / W)
        self.register_buffer("B", (-c[:, None] * torch.sin(ang4)) / W)
        self.register_buffer("w1r", src.w1.real.detach().clone())
        self.register_buffer("w1i", src.w1.imag.detach().clone())
        self.register_buffer("w2r", src.w2.real.detach().clone())
        self.register_buffer("w2i", src.w2.imag.detach().clone())

    def forward(self, x):
        a = torch.einsum("bcpq,qw->bcpw", x, self.Gr)
        b = torch.einsum("bcpq,qw->bcpw", x, self.Gi)
        Xr = torch.einsum("hp,bcpw->bchw", self.Fr, a) - torch.einsum("hp,bcpw->bchw", self.Fi, b)
        Xi = torch.einsum("hp,bcpw->bchw", self.Fr, b) + torch.einsum("hp,bcpw->bchw", self.Fi, a)
        m1, m2 = self.m1, self.m2
        Co = self.w1r.shape[1]

        def cmul(ar, ai, wr, wi):
            return (torch.einsum("bixy,ioxy->boxy", ar, wr) - torch.einsum("bixy,ioxy->boxy", ai, wi),
                    torch.einsum("bixy,ioxy->boxy", ar, wi) + torch.einsum("bixy,ioxy->boxy", ai, wr))

        r1, i1 = cmul(Xr[:, :, :m1, :m2], Xi[:, :, :m1, :m2], self.w1r, self.w1i)
        r2, i2 = cmul(Xr[:, :, -m1:, :m2], Xi[:, :, -m1:, :m2], self.w2r, self.w2i)
        # assemble the truncated spectrum with padding, which exports cleanly to ONNX
        mid = self.H - 2 * m1
        padw = (self.W // 2 + 1) - m2
        Yr = torch.cat([r1, torch.zeros(x.shape[0], Co, mid, m2, device=x.device, dtype=x.dtype), r2], 2)
        Yi = torch.cat([i1, torch.zeros(x.shape[0], Co, mid, m2, device=x.device, dtype=x.dtype), i2], 2)
        Yr = F.pad(Yr, (0, padw))
        Yi = F.pad(Yi, (0, padw))
        Zr = torch.einsum("ph,bchw->bcpw", self.Ir, Yr) - torch.einsum("ph,bchw->bcpw", self.Ii, Yi)
        Zi = torch.einsum("ph,bchw->bcpw", self.Ir, Yi) + torch.einsum("ph,bchw->bcpw", self.Ii, Yr)
        return torch.einsum("bcpw,wq->bcpq", Zr, self.A) + torch.einsum("bcpw,wq->bcpq", Zi, self.B)


class FNO2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes=12, width=32, blocks=4):
        super().__init__()
        self.blocks = blocks
        self.lift = nn.Conv2d(in_ch + 2, width, 1)
        self.sp = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(blocks)])
        self.wc = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(blocks)])
        self.nm = nn.ModuleList([nn.GroupNorm(8, width) for _ in range(blocks)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_ch, 1))
        gx = torch.linspace(0, 1, M).view(1, 1, M, 1).expand(1, 1, M, M)
        gy = torch.linspace(0, 1, M).view(1, 1, 1, M).expand(1, 1, M, M)
        self.register_buffer("grid", torch.cat([gx, gy], 1).clone())

    def forward(self, x):
        x = torch.cat([x, self.grid.expand(x.shape[0], -1, -1, -1)], 1)
        x = self.lift(x)
        for i in range(self.blocks):
            x = x + F.gelu(self.nm[i](self.sp[i](x) + self.wc[i](x)))
        return self.proj(x)


class FluidNet(nn.Module):
    """Raw lab fields in, raw fields HORIZON steps later out.

    Plain:  input u, v, dye, wall, lid; the network adds a correction to the
            current u, v, dye.
    Hybrid: a sixth input, the dye carried along the frozen velocity by the page's
            own advection stand in; the network corrects that forecast for dye and
            the current fields for velocity."""

    def __init__(self, in_mu, in_sd, out_sd, hybrid=False, **kw):
        super().__init__()
        C = 6 if hybrid else 5
        self.hybrid = hybrid
        self.register_buffer("in_mu", in_mu.view(1, C, 1, 1).float())
        self.register_buffer("in_sd", in_sd.view(1, C, 1, 1).float())
        self.register_buffer("out_sd", out_sd.view(1, 3, 1, 1).float())
        self.fno = FNO2d(C, 3, **kw)

    def forward(self, x):
        z = (x - self.in_mu) / self.in_sd
        if self.hybrid:
            base = torch.cat([x[:, :2], x[:, 5:6]], 1)
        else:
            base = x[:, :3]
        return base + self.fno(z) * self.out_sd


# ======================================================================= batches
def make_xy(frames, walls, lids, s, t, gap=GAP, hybrid=False):
    """Input [B,5 or 6,64,64] and target [B,3,64,64] for trajectories s at frames t."""
    x3 = frames[s, t].float()
    y = frames[s, t + gap].float()
    w = walls[s][:, None]
    lid = lids[s].view(-1, 1, 1, 1).expand(-1, 1, M, M)
    x = torch.cat([x3, w, lid], 1)
    if hybrid:
        x = torch.cat([x, advect_standin(x)[:, 2:3]], 1)
    return x, y


def flip_x(x, y):
    """Mirror left to right: u changes sign, and so does the lid's direction."""
    x = torch.flip(x, dims=[3]).clone()
    y = torch.flip(y, dims=[3]).clone()
    x[:, 0] = -x[:, 0]
    y[:, 0] = -y[:, 0]
    x[:, 4] = -x[:, 4]
    return x, y


# ======================================================================= metrics
def rel_l2(p, y, eps=1e-6):
    num = (p - y).flatten(2).norm(dim=2)
    den = y.flatten(2).norm(dim=2)
    return num / (den + eps)                   # [B, C]


def advect_standin(x, steps=HORIZON, dt=0.004, diss=0.004):
    """The page's analytic fluid stand in on the 64 grid: dye carried along the frozen
    velocity for `steps` sub steps, velocity left unchanged."""
    B = x.shape[0]
    u, v, dye = x[:, 0], x[:, 1], x[:, 2]
    j, i = torch.meshgrid(torch.arange(M, device=x.device, dtype=torch.float32),
                          torch.arange(M, device=x.device, dtype=torch.float32), indexing="ij")
    disp, keep = dt * M, 1 - min(0.5, diss)
    px = (i - u * disp).clamp(0.5, M - 1.5)
    py = (j - v * disp).clamp(0.5, M - 1.5)
    x0, y0 = px.floor(), py.floor()
    fx, fy = px - x0, py - y0
    x0, y0 = x0.long(), y0.long()
    x1, y1 = x0 + 1, y0 + 1
    a = dye
    for _ in range(steps):
        f = a.reshape(B, -1)
        g = lambda yy, xx: torch.gather(f, 1, (yy * M + xx).reshape(B, -1)).reshape(B, M, M)
        a = ((g(y0, x0) * (1 - fx) + g(y0, x1) * fx) * (1 - fy) +
             (g(y1, x0) * (1 - fx) + g(y1, x1) * fx) * fy) * keep
    return torch.stack([u, v, a], 1)


@torch.no_grad()
def evaluate(net, frames, walls, lids, kinds, dev, max_pairs=None):
    n, T = frames.shape[:2]
    rows = []
    for s0 in range(n):
        s = torch.full((T - GAP,), s0, device=dev, dtype=torch.long)
        t = torch.arange(T - GAP, device=dev)
        x, y = make_xy(frames, walls, lids, s, t, hybrid=net.hybrid)
        p = net(x)
        base = x[:, :3]
        adv = advect_standin(x[:, :5])
        rows.append(torch.stack([rel_l2(p, y), rel_l2(base, y), rel_l2(adv, y)], 0))  # [3, P, 3]
    R = torch.cat(rows, 1)                     # [3 methods, pairs, 3 channels]
    kind_pairs = kinds.repeat_interleave(T - GAP)
    out = {}
    for mi, name in enumerate(["network", "persistence", "advection_standin"]):
        d = {}
        for ci, ch in enumerate(["u", "v", "dye"]):
            d[ch] = float(R[mi, :, ci].mean())
        d["mean"] = float(R[mi].mean())
        for k, nm in enumerate(SCEN):
            sel = kind_pairs == k
            if sel.any():
                d["mean_" + nm] = float(R[mi, sel].mean())
                d["dye_" + nm] = float(R[mi, sel, 2].mean())
        out[name] = d
    return out


@torch.no_grad()
def rollout_error(net, frames, walls, lids, passes=3):
    """Apply the network repeatedly and compare with the solver each HORIZON steps."""
    n, T = frames.shape[:2]
    s = torch.arange(n, device=frames.device)
    t0 = torch.full((n,), T // 4, device=frames.device, dtype=torch.long)
    x, _ = make_xy(frames, walls, lids, s, t0, hybrid=net.hybrid)
    errs = []
    for k in range(1, passes + 1):
        p = net(x)
        y = frames[s, t0 + k * GAP].float()
        errs.append(float(rel_l2(p, y).mean()))
        x = torch.cat([p, x[:, 3:5]], 1)
        if net.hybrid:
            x = torch.cat([x, advect_standin(x)[:, 2:3]], 1)
    return errs
