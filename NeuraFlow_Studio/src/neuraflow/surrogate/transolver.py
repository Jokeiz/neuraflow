"""The no slip Transolver from the study project, packaged for inference and training.

Architecture (Wu et al., ICML 2024) as trained on AirfRANS in Phase 3: physics
attention with 64 slices, width 256, 8 layers, 8 heads, 3.28 M parameters. The
wall condition is built in: the velocity and turbulent viscosity outputs are
multiplied by tanh(|d| / 0.02 chord), so they are exactly zero on the section.

Inputs per node (7): x, y, inlet u, inlet v, signed distance, normal x, normal y
Outputs per node (4): u, v, p / rho, nu_t
Normalisation constants (MU, SD over the 12 benchmark columns) ship with the weights.

Two optional extensions, both off for v1 and both exactly neutral when their new weights are
zero, so a v1 checkpoint can be fine tuned into them without changing a single prediction at
the start:

* extra_inputs, for example ["log_sdf"]: log10 of the wall distance as an additional input.
  With the plain distance the first cells (about 1e-5 chord) and the edge of the boundary
  layer (about 1e-2) differ by less than a hundredth of the feature's spread, so the network
  can hardly tell them apart, and drag depends on exactly that region.
* wall_eps_small, for example 2e-4: a second velocity head whose output is multiplied by
  tanh(|d| / wall_eps_small). Velocity becomes tanh(d / 0.02) g + tanh(d / eps_small) delta.
  Both terms vanish on the wall, so no slip still holds by construction. Wall shear needs a
  velocity slope of the order of 1e5 per second at the wall; through the first term alone that
  takes outputs hundreds of standard deviations large, through the second it takes ordinary
  values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

IN_COLS = [0, 1, 2, 3, 4, 5, 6]
OUT_COLS = [7, 8, 9, 10]
SDF_COL = 4
EXTRA_INPUTS = ("log_sdf",)


def extra_features(xp, sdf, names):
    """Additional input columns computed from the raw signed distance (numpy or torch)."""
    cols = []
    for n in names:
        if n == "log_sdf":
            cols.append(xp.log10(xp.abs(sdf) + 1e-6))
        else:
            raise ValueError(f"unknown extra input {n!r}; known: {EXTRA_INPUTS}")
    return xp.stack(cols, -1)


def build_model(torch, nn, cfg: dict, mu, sd):
    """Rebuild the network described by cfg (the dict stored with the weights)."""

    class PhysicsAttention(nn.Module):
        def __init__(s, d, h, m):
            super().__init__()
            s.h, s.m, s.d = h, m, d // h
            s.inp = nn.Linear(d, d)
            s.slice = nn.Linear(s.d, m)
            s.temp = nn.Parameter(torch.full((1, h, 1, 1), 0.5))
            s.q = nn.Linear(s.d, s.d)
            s.k = nn.Linear(s.d, s.d)
            s.v = nn.Linear(s.d, s.d)
            s.out = nn.Linear(d, d)

        def forward(s, x):
            B, N, _ = x.shape
            z = s.inp(x).view(B, N, s.h, s.d).transpose(1, 2)
            w = torch.softmax((s.slice(z) / s.temp.clamp(min=0.5)).float(), -1)
            t = torch.einsum("bhnm,bhnd->bhmd", w, z.float()) / w.sum(2).unsqueeze(-1).clamp(min=1e-3)
            t = t.to(z.dtype)
            w = w.to(z.dtype)
            a = torch.softmax(s.q(t) @ s.k(t).transpose(-1, -2) / math.sqrt(s.d), -1)
            return s.out(torch.einsum("bhnm,bhmd->bhnd", w, a @ s.v(t)).transpose(1, 2).reshape(B, N, -1))

    class Block(nn.Module):
        def __init__(s, d, h, m, r):
            super().__init__()
            s.n1 = nn.LayerNorm(d)
            s.n2 = nn.LayerNorm(d)
            s.att = PhysicsAttention(d, h, m)
            s.mlp = nn.Sequential(nn.Linear(d, d * r), nn.GELU(), nn.Linear(d * r, d))

        def forward(s, x):
            x = x + s.att(s.n1(x))
            return x + s.mlp(s.n2(x))

    class Transolver(nn.Module):
        def __init__(s, ci, co, d, h, m, L, r, mu_out, sd_out, eps, mask_nut, eps_small=None):
            super().__init__()
            s.embed = nn.Sequential(nn.Linear(ci, d), nn.GELU(), nn.Linear(d, d))
            s.blocks = nn.ModuleList([Block(d, h, m, r) for _ in range(L)])
            s.norm = nn.LayerNorm(d)
            s.head = nn.Linear(d, co)
            s.register_buffer("eps_wall", torch.tensor(float(eps)))
            s.mask_nut = mask_nut
            s.register_buffer("mu_o", torch.tensor(mu_out, dtype=torch.float32))
            s.register_buffer("sd_o", torch.tensor(sd_out, dtype=torch.float32))
            s.two_scale = eps_small is not None
            if s.two_scale:
                s.register_buffer("eps_small", torch.tensor(float(eps_small)))
                s.head_wall = nn.Linear(d, 2)
                nn.init.zeros_(s.head_wall.weight)
                nn.init.zeros_(s.head_wall.bias)

        def forward(s, x, sdf_phys):
            h = s.embed(x)
            for b in s.blocks:
                h = b(h)
            # The heads run in float32 even under autocast: near the wall the velocity is the
            # product of a large output and a small mask, and bfloat16 would keep 3 digits of it.
            with torch.autocast(device_type=x.device.type, enabled=False):
                hn = s.norm(h.float())
                out = s.head(hn)
                m = torch.tanh(sdf_phys.abs().clamp(min=0.0) / s.eps_wall).unsqueeze(-1)
                phys = out * s.sd_o + s.mu_o
                cols = [0, 1] + ([3] if s.mask_nut else [])
                keep = torch.ones_like(phys)
                for c in cols:
                    keep[..., c] = 0.0
                phys = phys * keep + (phys * m) * (1 - keep)
                if s.two_scale:
                    ms = torch.tanh(sdf_phys.abs() / s.eps_small).unsqueeze(-1)
                    delta = s.head_wall(hn) * s.sd_o[:2] * ms
                    phys = phys + torch.cat([delta, torch.zeros_like(phys[..., 2:])], -1)
                return (phys - s.mu_o) / s.sd_o

    n_in = 7 + len(cfg.get("extra_inputs", []) or [])
    return Transolver(n_in, 4, cfg["dim"], cfg["heads"], cfg["slices"], cfg["layers"], cfg["mlp_ratio"],
                      mu[OUT_COLS], sd[OUT_COLS], cfg.get("wall_eps", 0.02), cfg.get("mask_nut", True),
                      cfg.get("wall_eps_small"))


def standardise_inputs(np, inputs, mu, sd, cfg):
    """(N, >=7) raw benchmark features -> the network's standardised input columns."""
    x = (inputs[:, :7] - mu[IN_COLS]) / sd[IN_COLS]
    extras = cfg.get("extra_inputs") or []
    if extras:
        e = extra_features(np, inputs[:, SDF_COL], extras)
        e = (e - np.asarray(cfg["extra_mu"])) / np.asarray(cfg["extra_sd"])
        x = np.concatenate([x, e], axis=-1)
    return x.astype(np.float32)


@dataclass
class Prediction:
    fields: "object"          # (N, 4) float32: u, v, p/rho, nu_t
    forward_ms: float
    wall_velocity_max: float


class TransolverSurrogate:
    """Load once, predict many. Works on CPU for tests and on CUDA in production."""

    def __init__(self, weights_path: str, norm_path: str, device: str | None = None):
        import numpy as np
        import torch
        import torch.nn as nn

        self.np, self.torch = np, torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(weights_path, map_location=self.device, weights_only=False)
        self.cfg = state["cfg"]
        self.mu, self.sd = np.load(norm_path)
        self.model = build_model(torch, nn, self.cfg, self.mu, self.sd).to(self.device)
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in the weights: {list(unexpected)[:5]}")
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, inputs, surface_mask=None) -> Prediction:
        """inputs: (N, 7) raw benchmark features. Returns raw physical fields."""
        import time
        np, torch = self.np, self.torch
        x = standardise_inputs(np, inputs, self.mu, self.sd, self.cfg)
        tx = torch.tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
        td = torch.tensor(inputs[:, SDF_COL], dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(tx, td)
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        fields = out.squeeze(0).float().cpu().numpy() * self.sd[OUT_COLS] + self.mu[OUT_COLS]
        wall = 0.0
        if surface_mask is not None and surface_mask.any():
            wall = float(np.abs(fields[surface_mask.astype(bool)][:, :2]).max())
        return Prediction(fields=fields.astype(np.float32), forward_ms=ms, wall_velocity_max=wall)

    def predict_matched(self, inputs, surface_mask, points: int = 32000, sets: int = 4, seed: int = 0) -> Prediction:
        """Full field prediction, with the pressure on the section taken from point sets mixed like
        the training batches: every surface node plus random volume nodes, points in all, averaged
        over sets random draws.

        Transolver's physics attention pools over the whole point set, so the mix of points changes
        what it predicts. The model was trained on 16,000 point draws of a 32,000 point cache in
        which surface nodes are about 3 percent; on a full mesh of 180,000 nodes they are 0.6
        percent. On the 200 test meshes this pass cuts v2's median drag error from 15.1 to 4.7
        percent and its surface pressure error from 2.7 to 1.2 percent (30 October 2026); the rest
        of the field still comes from the full mesh pass."""
        np = self.np
        full = self.predict(inputs, surface_mask)
        surf = np.asarray(surface_mask).astype(bool)
        si, vi = np.flatnonzero(surf), np.flatnonzero(~surf)
        if si.size == 0 or points <= si.size or sets < 1:
            return full
        rng = np.random.default_rng(seed)
        acc, ms = np.zeros(si.size), full.forward_ms
        for _ in range(sets):
            sel = np.concatenate([si, rng.choice(vi, min(points - si.size, vi.size), replace=False)])
            part = self.predict(inputs[sel], surf[sel])
            acc += part.fields[: si.size, 2]
            ms += part.forward_ms
        fields = full.fields.copy()
        fields[si, 2] = acc / sets
        return Prediction(fields=fields, forward_ms=ms, wall_velocity_max=full.wall_velocity_max)
