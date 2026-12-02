"""Lab check 1: the live lab's solvers and networks against exact solutions and a published benchmark.

Until now the lab's numbers compared the networks with the lab's own solvers. This script brings in outside
references that do not depend on our code:

  heat   exact decay of cosine modes (the eigenfunctions of the lab's insulated box) under u_t = alpha lap u
  wave   exact standing waves under u_tt = c^2 lap u
  fluid  the Taylor Green vortex, an exact steady solution of the inviscid Navier Stokes (Euler) equations,
         which is what the lab's fluid solver integrates (it has no viscosity term)
  cavity the lab's lid driven cavity against the primary vortex centres of Ghia, Ghia and Shin (1982)

Solvers: the browser's schemes re-implemented in NumPy from the WGSL in NeuraFlow_App/index.html (heat and wave:
WGSL_HEAT and WGSL_WAVE, borders by edge replication; fluid: a NumPy copy of 7_Code/fluid/lab_ns_torch.py, the
verified port of the page's Navier Stokes shaders). Networks: the ONNX files the page loads, run with onnxruntime
exactly as the page feeds them (heat and wave: one 64 x 64 field; fluid: u, v, dye, wall, lid and the advected dye
stand in, 64 x 64).

    python 7_Code/lab_validation/lab_exact_checks.py
Writes NeuraFlow_Studio/docs/results/evals/lab_exact_checks.json and docs/results/figures/lab_exact_checks.png
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "NeuraFlow_App"
# The heat and wave networks this check scored (June 2026) were replaced in the page by the retrained ones of
# Lab check 2B; they are kept here so the script still reproduces the Lab check 1 note.
OLD_NETS = ROOT / "6_Models" / "lab_networks_old_2026-06"
EVALS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "evals"
FIGS = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "figures"
F32 = np.float32

# Ghia, Ghia and Shin (1982), primary vortex centre (x, y), lid at y = 1, as tabulated in their paper
GHIA_CENTRES = {100: (0.6172, 0.7344), 400: (0.5547, 0.6055), 1000: (0.5313, 0.5625)}


def rel(a, b) -> float:
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))


# ============================================================================ heat and wave, browser schemes
def lap_clamp(u):
    """WGSL 5 point Laplacian with border neighbours replicated (the idx clamp): an insulated box."""
    p = np.pad(u, 1, mode="edge")
    return p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1] - 4 * u


def lap_periodic(u):
    return np.roll(u, 1, -1) + np.roll(u, -1, -1) + np.roll(u, 1, -2) + np.roll(u, -1, -2) - 4 * u


def cos_mode(N, k, l):
    """Cosine mode of the insulated box on the cell centred grid (an exact eigenvector of lap_clamp)."""
    i = np.arange(N, dtype=np.float64)
    cx = np.cos(math.pi * k * (i + 0.5) / N)
    cy = np.cos(math.pi * l * (i + 0.5) / N)
    return np.outer(cy, cx)


def heat_browser(N=128, alpha_dt=0.2):
    """The browser's explicit heat scheme against the exact solution exp(-alpha kappa^2 t) of each mode."""
    rows = []
    for k, l in [(1, 1), (2, 3), (4, 4), (8, 8), (16, 16), (32, 32)]:
        kap2 = (math.pi * k / N) ** 2 + (math.pi * l / N) ** 2       # continuous eigenvalue, dx = 1
        n = max(1, round(1.0 / (alpha_dt * kap2)))              # steps until the exact amplitude is 1/e
        u0 = cos_mode(N, k, l)
        u = u0.astype(F32)
        for _ in range(n):
            u = u + F32(alpha_dt) * lap_clamp(u)
        exact = u0 * math.exp(-alpha_dt * n * kap2)
        rows.append({"k": k, "l": l, "steps": n, "rel_err_vs_exact_pde": rel(u, exact),
                     "amplitude_ratio": float(np.sum(u * u0) / np.sum(exact * u0))})
    return {"N": N, "alpha_dt": alpha_dt, "modes": rows}


def wave_browser(N=128, c_dt=0.5, damp=0.0):
    """The browser's leapfrog wave scheme (from rest) against the exact standing wave cos(omega t)."""
    rows = []
    for k, l in [(1, 1), (2, 3), (4, 4), (8, 8), (16, 16)]:
        kap = math.hypot(math.pi * k / N, math.pi * l / N)
        n = max(2, round(2 * math.pi / (c_dt * kap)))         # one exact period
        u0 = cos_mode(N, k, l)
        u = u0.astype(F32)
        up = u.copy()                                              # at rest: the page sets prev = current
        for _ in range(n):
            un = (2 * u - up + F32(c_dt * c_dt) * lap_clamp(u)) * F32(1 - damp)
            up, u = u, un
        exact = u0 * math.cos(c_dt * kap * n)
        rows.append({"k": k, "l": l, "steps_one_period": n, "rel_err_vs_exact_pde": rel(u, exact)})
    return {"N": N, "c_dt": c_dt, "damp": damp, "modes": rows}


# ============================================================================ heat and wave networks
def sin_cos_mode(N, kx, ky, phi):
    xs = np.linspace(0, 2 * np.pi, N, endpoint=False)
    xv, yv = np.meshgrid(xs, xs)
    return np.sin(kx * xv + phi) * np.cos(ky * yv + phi)


def run_onnx(sess, x):
    name = sess.get_inputs()[0].name
    return sess.run(None, {name: x.astype(F32)[None, None]})[0][0, 0]


def heat_network(sess, alpha=0.5, dt=0.05, k_ahead=8, N=64):
    """fno_heat.onnx (trained on the periodic scheme, alpha 0.5, dt 0.05, 8 steps ahead) on exact modes."""
    rows = []
    rng = np.random.default_rng(7)
    cases = [(kx, ky) for kx in (1, 3, 5) for ky in (1, 3, 5)]
    for kx, ky in cases:
        phi = rng.uniform(0, 2 * np.pi)
        u0 = 0.6 * sin_cos_mode(N, kx, ky, phi)
        kap2 = (2 * np.pi / N) ** 2 * (kx ** 2 + ky ** 2)
        exact = u0 * math.exp(-alpha * dt * k_ahead * kap2)
        solver = u0.copy()
        for _ in range(k_ahead):
            solver = solver + alpha * dt * lap_periodic(solver)
        pred = run_onnx(sess, u0)
        rows.append({"kx": kx, "ky": ky, "net_vs_exact": rel(pred, exact), "solver_vs_exact": rel(solver, exact),
                     "net_vs_solver": rel(pred, solver), "exact_change": rel(exact, u0)})
    # in distribution: sums of 2 to 5 modes, as in training
    mixed = []
    for _ in range(40):
        u0 = np.zeros((N, N))
        exact = np.zeros((N, N))
        for _ in range(rng.integers(2, 6)):
            kx, ky = rng.integers(1, 6, 2)
            phi, amp = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 1.0)
            m = amp * sin_cos_mode(N, kx, ky, phi)
            u0 += m
            exact += m * math.exp(-alpha * dt * k_ahead * (2 * np.pi / N) ** 2 * (kx ** 2 + ky ** 2))
        mixed.append(rel(run_onnx(sess, u0), exact))
    return {"modes": rows, "mixed_mean_rel_err_vs_exact": float(np.mean(mixed)),
            "mixed_max_rel_err_vs_exact": float(np.max(mixed)), "n_mixed": len(mixed)}


def wave_network(sess, c=0.9, dt=0.04, damp=0.001, k_ahead=8, N=64):
    """fno_wave.onnx (periodic leapfrog, c 0.9, dt 0.04, damping 0.001, 8 steps ahead) on standing waves from rest."""
    rows = []
    rng = np.random.default_rng(11)
    for kx, ky in [(1, 1), (2, 2), (3, 1), (4, 4), (5, 3)]:
        phi = rng.uniform(0, 2 * np.pi)
        u0 = 0.6 * sin_cos_mode(N, kx, ky, phi)
        kap = (2 * np.pi / N) * math.hypot(kx, ky)
        exact = u0 * math.cos(c * kap * dt * k_ahead)              # undamped exact standing wave
        u, up = u0.copy(), u0.copy()
        for _ in range(k_ahead):
            un = (2 * u - up + (c * dt) ** 2 * lap_periodic(u)) * (1 - damp)
            up, u = u, un
        pred = run_onnx(sess, u0)
        rows.append({"kx": kx, "ky": ky, "net_vs_exact": rel(pred, exact), "solver_vs_exact": rel(u, exact),
                     "net_vs_solver": rel(pred, u), "exact_change": rel(exact, u0)})
    return {"modes": rows}


# ============================================================================ fluid: NumPy copy of LabFluid
def neighbours(f):
    p = np.pad(f, 1, mode="edge")
    return p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]     # x-1, x+1, y-1, y+1


def sample(field, px, py):
    H, W = field.shape
    x0f, y0f = np.floor(px), np.floor(py)
    fx, fy = px - x0f, py - y0f
    x0 = np.clip(x0f.astype(np.int64), 0, W - 1)
    y0 = np.clip(y0f.astype(np.int64), 0, H - 1)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    v0 = field[y0, x0] * (1 - fx) + field[y0, x1] * fx
    v1 = field[y1, x0] * (1 - fx) + field[y1, x1] * fx
    return v0 * (1 - fy) + v1 * fy


class LabFluidNP:
    """One sample of the lab's Navier Stokes solver (lab_ns_torch.LabFluid), float32."""

    def __init__(self, N=256, dt=0.004, diss=0.004, jacobi=40):
        self.N, self.dt, self.diss, self.jacobi = N, F32(dt), F32(diss), jacobi
        ys, xs = np.meshgrid(np.arange(N, dtype=F32), np.arange(N, dtype=F32), indexing="ij")
        self.xs, self.ys = xs, ys
        z = np.zeros((N, N), F32)
        self.u, self.v, self.dye = z.copy(), z.copy(), z.copy()
        self.lid = 0.0
        self.set_walls(z)

    def set_walls(self, wall):
        self.isw = wall > 0.5
        self.wl, self.wr, self.wd, self.wu = [w > 0.5 for w in neighbours(wall.astype(F32))]

    def sustain_lid(self):
        if self.lid:
            N = self.N
            row = np.zeros(N, F32)
            row[2:N - 2] = self.lid
            self.u[2, :] = row
            self.v[2, :] = 0.0

    def step(self):
        N, dt = self.N, self.dt
        lo, hi = F32(0.5), F32(N - 1.5)
        px = np.clip(self.xs - self.u * dt * N, lo, hi)
        py = np.clip(self.ys - self.v * dt * N, lo, hi)
        u = np.where(self.isw, 0, sample(self.u, px, py)).astype(F32)
        v = np.where(self.isw, 0, sample(self.v, px, py)).astype(F32)
        px = np.clip(self.xs - u * dt * N, lo, hi)
        py = np.clip(self.ys - v * dt * N, lo, hi)
        dye = np.where(self.isw, 0, sample(self.dye, px, py) * (1 - self.diss)).astype(F32)
        ul, ur, _, _ = neighbours(u)
        _, _, vd, vu = neighbours(v)
        ul, ur = np.where(self.wl, 0, ul), np.where(self.wr, 0, ur)
        vd, vu = np.where(self.wd, 0, vd), np.where(self.wu, 0, vu)
        div = np.where(self.isw, 0, 0.5 * ((ur - ul) + (vu - vd))).astype(F32)
        p = np.zeros_like(div)
        for _ in range(self.jacobi):
            pl, pr, pd, pu = neighbours(p)
            pl, pr = np.where(self.wl, p, pl), np.where(self.wr, p, pr)
            pd, pu = np.where(self.wd, p, pd), np.where(self.wu, p, pu)
            p = np.where(self.isw, 0, (pl + pr + pd + pu - div) * 0.25).astype(F32)
        pl, pr, pd, pu = neighbours(p)
        pl, pr = np.where(self.wl, p, pl), np.where(self.wr, p, pr)
        pd, pu = np.where(self.wd, p, pd), np.where(self.wu, p, pu)
        self.u = np.where(self.isw, 0, u - 0.5 * (pr - pl)).astype(F32)
        self.v = np.where(self.isw, 0, v - 0.5 * (pu - pd)).astype(F32)
        self.dye = dye
        self.div_rms = float(np.sqrt(np.mean(div ** 2)))

    def frame(self):
        self.sustain_lid()
        self.step()


def taylor_green(N, k=4, amp=1.0):
    j, i = np.meshgrid(np.arange(N, dtype=np.float64), np.arange(N, dtype=np.float64), indexing="ij")
    x, y = 2 * np.pi * i / N, 2 * np.pi * j / N
    u = amp * np.sin(k * x) * np.cos(k * y)
    v = -amp * np.cos(k * x) * np.sin(k * y)
    dye = 0.5 + 0.5 * np.sin(k * x) * np.cos(k * y)
    return u.astype(F32), v.astype(F32), dye.astype(F32)


def bi_resample(src, M):
    """The page's biResample (cell centred bilinear), any square size to M x M."""
    S = src.shape[0]
    s = (np.arange(M) + 0.5) * S / M - 0.5
    i0 = np.maximum(0, np.floor(s).astype(int))
    i1 = np.minimum(S - 1, i0 + 1)
    f = s - i0
    a = src[np.ix_(i0, i0)] * (1 - f)[None, :] + src[np.ix_(i0, i1)] * f[None, :]
    b = src[np.ix_(i1, i0)] * (1 - f)[None, :] + src[np.ix_(i1, i1)] * f[None, :]
    return (a * (1 - f)[:, None] + b * f[:, None]).astype(F32)


def advect64(u, v, dye, steps, dt, diss):
    """fluidAdvect64 of the page: the dye carried along the frozen velocity on the 64 grid."""
    M = u.shape[0]
    disp, keep = dt * M, 1 - min(0.5, diss)
    ys, xs = np.meshgrid(np.arange(M, dtype=np.float64), np.arange(M, dtype=np.float64), indexing="ij")
    px = np.clip(xs - u * disp, 0.5, M - 1.5)
    py = np.clip(ys - v * disp, 0.5, M - 1.5)
    a = dye.astype(np.float64)
    for _ in range(steps):
        a = sample(a, px, py) * keep
    return a.astype(F32)


def fluid_checks(sess_fluid):
    N, k = 256, 4
    sim = LabFluidNP(N)
    u0, v0, d0 = taylor_green(N, k)
    sim.u, sim.v, sim.dye = u0.copy(), v0.copy(), d0.copy()
    e0 = float(np.sum(u0 ** 2 + v0 ** 2))
    hist, net_rows = [], []
    snap = {}
    for s in range(257):
        if s % 16 == 0:
            ke = float(np.sum(sim.u ** 2 + sim.v ** 2)) / e0
            err = rel(np.stack([sim.u, sim.v]), np.stack([u0, v0]))
            hist.append({"step": s, "t": round(s * 0.004, 4), "kinetic_energy_ratio": ke, "rel_err_vs_exact": err})
            snap[s] = (sim.u.copy(), sim.v.copy(), sim.dye.copy())
        sim.step()
    # network: forecasts 16 steps ahead from the solver's state, compared with the solver and with the exact flow
    if sess_fluid is not None:
        C = sess_fluid.get_inputs()[0].shape[1]
        name = sess_fluid.get_inputs()[0].name
        ue, ve = bi_resample(u0, 64), bi_resample(v0, 64)
        for s0 in (0, 64, 128, 192):
            if s0 + 16 not in snap:
                continue
            u, v, d = (bi_resample(a, 64) for a in snap[s0])
            x = np.zeros((C, 64, 64), F32)
            x[0], x[1], x[2] = u, v, d
            if C == 6:
                x[5] = advect64(u, v, d, 16, 0.004, 0.004)
            y = sess_fluid.run(None, {name: x[None]})[0][0]
            us, vs, _ = (bi_resample(a, 64) for a in snap[s0 + 16])
            net_rows.append({"start_step": s0, "net_vs_solver": rel(np.stack([y[0], y[1]]), np.stack([us, vs])),
                             "net_vs_exact": rel(np.stack([y[0], y[1]]), np.stack([ue, ve])),
                             "solver_vs_exact": rel(np.stack([us, vs]), np.stack([ue, ve]))})
    return {"N": N, "k": k, "dt": 0.004, "jacobi": 40, "history": hist, "network": net_rows}


def cavity_check(N=128, steps=6000):
    """The lab's cavity (edge walls, lid at 0.6 on row 2) run to a steady state; primary vortex centre."""
    sim = LabFluidNP(N)
    wall = np.zeros((N, N), F32)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = 1.0
    sim.set_walls(wall)
    sim.lid = 0.6
    t0 = time.time()
    prev = None
    change = None
    interior = np.zeros((N, N), bool)
    interior[3:-4, 3:-3] = True

    def centre_of(u_field):
        # stream function from the bottom wall upwards (rows grow downwards, the lid is at the top, row 2)
        psi_ = np.cumsum(u_field[::-1, :].astype(np.float64), axis=0) / N
        j_, i_ = np.unravel_index(np.argmin(np.where(interior, psi_, np.inf)), psi_.shape)
        # the fluid region spans rows 1 .. N-3 below the lid row and columns 1 .. N-2
        return psi_, (i_ - 0.5) / (N - 2), (j_ - 0.5) / (N - 3)

    psi_sum, centres = None, []
    for s in range(steps):
        sim.frame()
        if s % 500 == 499:
            cur = np.stack([sim.u, sim.v])
            if prev is not None:
                change = rel(cur, prev)
            prev = cur.copy()
        if s >= steps // 2 and s % 50 == 0:                  # the flow does not settle: average the second half
            psi_s, xs_, ys_ = centre_of(sim.u)
            psi_sum = psi_s if psi_sum is None else psi_sum + psi_s
            centres.append((xs_, ys_))
    psi = psi_sum / len(centres)
    j, i = np.unravel_index(np.argmin(np.where(interior, psi, np.inf)), psi.shape)
    xc, yc = (i - 0.5) / (N - 2), (j - 0.5) / (N - 3)
    cs = np.array(centres)
    dist = {re: math.hypot(xc - gx, yc - gy) for re, (gx, gy) in GHIA_CENTRES.items()}
    return {"N": N, "steps": steps, "seconds": round(time.time() - t0, 1), "last_500_step_change": change,
            "centre_time_averaged": (round(xc, 4), round(yc, 4)),
            "centre_instantaneous_sd": (round(float(cs[:, 0].std()), 4), round(float(cs[:, 1].std()), 4)),
            "ghia_centres": GHIA_CENTRES, "distance_to_ghia": {str(k): round(v, 4) for k, v in dist.items()},
            "closest_ghia_re": int(min(dist, key=dist.get)), "centre": (round(xc, 4), round(yc, 4)), "psi": psi}


def tg_jacobi_sensitivity(N=256, steps=64):
    """How much of the Taylor Green error comes from the 40 sweep pressure solve: rerun with more sweeps."""
    u0, v0, d0 = taylor_green(N, 4)
    e0 = float(np.sum(u0 ** 2 + v0 ** 2))
    out = {}
    for jac in (40, 200, 1000):
        sim = LabFluidNP(N, jacobi=jac)
        sim.u, sim.v, sim.dye = u0.copy(), v0.copy(), d0.copy()
        rows = []
        for s in range(1, steps + 1):
            sim.step()
            if s in (16, 32, 64):
                rows.append({"step": s, "kinetic_energy_ratio": float(np.sum(sim.u ** 2 + sim.v ** 2)) / e0,
                             "rel_err_vs_exact": rel(np.stack([sim.u, sim.v]), np.stack([u0, v0])),
                             "divergence_rms": sim.div_rms})
        out[str(jac)] = rows
    return out


def wave_network_in_distribution(sess, c=0.9, dt=0.04, damp=0.001, N=64, n=20):
    """fno_wave.onnx on fields like its training data (positive Gaussian bumps released from rest)."""
    rng = np.random.default_rng(1)
    e0, e8 = [], []
    xs, ys = np.meshgrid(np.arange(N), np.arange(N))
    for _ in range(n):
        u = np.zeros((N, N))
        for _ in range(rng.integers(1, 4)):
            cx, cy = rng.uniform(0.2, 0.8, 2)
            sig = rng.uniform(0.03, 0.10) * N
            u += rng.uniform(0.3, 1.0) * np.exp(-((xs - cx * N) ** 2 + (ys - cy * N) ** 2) / (2 * sig * sig))
        traj, up, cur = [u.copy()], u.copy(), u.copy()
        for _ in range(16):
            nxt = (2 * cur - up + (c * dt) ** 2 * lap_periodic(cur)) * (1 - damp)
            up, cur = cur, nxt
            traj.append(cur.copy())
        e0.append(rel(run_onnx(sess, traj[0]), traj[8]))
        e8.append(rel(run_onnx(sess, traj[8]), traj[16]))
    return {"n": n, "from_rest_0_to_8_mean": float(np.mean(e0)), "steps_8_to_16_mean": float(np.mean(e8))}


def figure(heat, wave, fluid, cav):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.2))
    kk = [m["k"] for m in heat["modes"]]
    ax[0].semilogy(kk, [100 * m["rel_err_vs_exact_pde"] for m in heat["modes"]], "o-", color="#1b4f72")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("mode number k (= l), 128 x 128 grid")
    ax[0].set_ylabel("error against exact solution (%)")
    ax[0].set_title("(a) Heat solver, at 1/e decay", fontsize=9, loc="left")
    kw = [m["k"] for m in wave["modes"]]
    ax[1].semilogy(kw, [100 * m["rel_err_vs_exact_pde"] for m in wave["modes"]], "s-", color="#b9770e")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("mode number k (= l), 128 x 128 grid")
    ax[1].set_title("(b) Wave solver, damping off, one period", fontsize=9, loc="left")
    t = [h["t"] for h in fluid["history"]]
    ax[2].plot(t, [100 * h["rel_err_vs_exact"] for h in fluid["history"]], "o-", color="#2e86c1", ms=3,
               label="velocity error")
    ax[2].plot(t, [100 * (1 - h["kinetic_energy_ratio"]) for h in fluid["history"]], "^-", color="#7f8c8d", ms=3,
               label="energy lost")
    ax[2].set_xlabel("time")
    ax[2].set_ylabel("percent")
    ax[2].set_title("(c) Taylor Green vortex (exact: steady)", fontsize=9, loc="left")
    ax[2].legend(frameon=False, fontsize=7)
    psi = cav["psi"]
    N = psi.shape[0]
    ext = [(-0.5) / (N - 2), (N - 1.5) / (N - 2), (-0.5) / (N - 3), (N - 1.5) / (N - 3)]
    ax[3].contour(psi, levels=20, colors="#5d6d7e", linewidths=0.5, extent=ext, origin="lower")
    ax[3].plot(*cav["centre"], "o", color="#c0392b", label="lab, time averaged")
    offsets = {100: (5, 2), 400: (6, 0), 1000: (-58, -4)}
    for re, (gx, gy) in GHIA_CENTRES.items():
        ax[3].plot(gx, gy, "x", color="black")
        ax[3].annotate(f"Ghia Re {re}", (gx, gy), xytext=offsets[re], textcoords="offset points", fontsize=6.5,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    ax[3].set_xlim(0, 1)
    ax[3].set_ylim(0, 1)
    ax[3].set_aspect("equal")
    ax[3].set_title("(d) Cavity: primary vortex centre", fontsize=9, loc="left")
    ax[3].legend(frameon=True, facecolor="white", edgecolor="none", fontsize=7, loc="lower left")
    for a in ax[:3]:
        a.grid(color="#eaecee", lw=0.5, which="both")
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "lab_exact_checks.png", dpi=170)
    plt.close(fig)


def main():
    import onnxruntime as ort
    opts = {"providers": ["CPUExecutionProvider"]}
    s_heat = ort.InferenceSession(str(OLD_NETS / "fno_heat.onnx"), **opts)
    s_wave = ort.InferenceSession(str(OLD_NETS / "fno_wave.onnx"), **opts)
    s_fluid = ort.InferenceSession(str(APP / "fno_fluid_64.onnx"), **opts)
    out = {"date": time.strftime("%Y-%m-%d")}
    out["heat_solver"] = heat_browser()
    out["wave_solver"] = wave_browser()
    out["wave_solver_with_damping_0.001"] = wave_browser(damp=0.001)
    out["heat_network"] = heat_network(s_heat)
    out["wave_network"] = wave_network(s_wave)
    out["wave_network_in_distribution"] = wave_network_in_distribution(s_wave)
    out["fluid"] = fluid_checks(s_fluid)
    out["fluid_tg_jacobi_sensitivity"] = tg_jacobi_sensitivity()
    cav = cavity_check()
    out["cavity"] = {k: v for k, v in cav.items() if k != "psi"}
    EVALS.mkdir(parents=True, exist_ok=True)
    (EVALS / "lab_exact_checks.json").write_text(json.dumps(out, indent=1, default=float))
    figure(out["heat_solver"], out["wave_solver"], out["fluid"], cav)
    print(json.dumps({k: (v if k != "fluid" else {"history_end": v["history"][-1], "network": v["network"]})
                      for k, v in out.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
