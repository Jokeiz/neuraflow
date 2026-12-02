"""The live lab's fluid solver, ported line for line from WGSL to PyTorch.

The browser surrogate has to forecast what *this* solver will do, so its
training data must come from exactly the same numerics. Each function below
mirrors one compute shader in NeuraFlow_App/index.html:

  advect_vel   WGSL_NS_ADVECT_VEL  semi Lagrangian backtrace, clamp to [0.5, N-1.5]
  advect_dye   WGSL_NS_ADVECT_DYE  same backtrace with the new velocity, times (1 - diss)
  force        WGSL_NS_FORCE       brush impulse and dye; zeroes every wall cell
  divergence   WGSL_NS_DIV         central difference, wall neighbours count as zero velocity
  jacobi       WGSL_NS_JACOBI      40 sweeps from p = 0, wall neighbours mirror the cell
  subtract     WGSL_NS_GRAD        velocity minus half the central pressure difference

plus the lid of the cavity preset, which the page rewrites into row 2 before
every step (sustainBC). Index clamping at the borders (the WGSL idx function)
is edge replication, which is what F.pad(mode="replicate") does.

Arrays are [batch, H, W] with y down the rows and x across the columns, the same
layout as the GPU buffers (index = y * W + x). Velocity is in domain lengths per
unit time, so a step moves a particle u * dt * W cells, as in the shaders.
"""
import math

import torch
import torch.nn.functional as F

DT, DISS, JACOBI, LID_U = 0.004, 0.004, 40, 0.6   # the lab's defaults at 256 x 256


def _pad(f):
    return F.pad(f.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)


def neighbours(f):
    """Values at x-1, x+1, y-1, y+1 with the border clamped (the WGSL idx)."""
    p = _pad(f)
    return p[:, 1:-1, :-2], p[:, 1:-1, 2:], p[:, :-2, 1:-1], p[:, 2:, 1:-1]


def _sample(field, px, py):
    """Bilinear sample at clamped positions, the WGSL sampleVel and the dye version."""
    B, H, W = field.shape
    x0f, y0f = torch.floor(px), torch.floor(py)
    fx, fy = px - x0f, py - y0f
    x0, y0 = x0f.long().clamp(0, W - 1), y0f.long().clamp(0, H - 1)
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    flat = field.reshape(B, -1)

    def g(yy, xx):
        return torch.gather(flat, 1, (yy * W + xx).reshape(B, -1)).reshape(B, H, W)

    v0 = g(y0, x0) * (1 - fx) + g(y0, x1) * fx      # WGSL mix(a, b, t) = a(1-t) + bt
    v1 = g(y1, x0) * (1 - fx) + g(y1, x1) * fx
    return v0 * (1 - fy) + v1 * fy


class LabFluid:
    """Batched copy of the lab's Navier Stokes solver."""

    def __init__(self, B, N=256, device="cuda", dt=DT, diss=DISS, jacobi=JACOBI):
        self.B, self.N, self.dev = B, N, device
        self.dt, self.diss, self.jacobi = dt, diss, jacobi
        ys, xs = torch.meshgrid(torch.arange(N, device=device, dtype=torch.float32),
                                torch.arange(N, device=device, dtype=torch.float32), indexing="ij")
        self.xs, self.ys = xs.expand(B, N, N), ys.expand(B, N, N)
        z = torch.zeros(B, N, N, device=device)
        self.u, self.v, self.dye, self.wall = z.clone(), z.clone(), z.clone(), z.clone()
        self.lid = torch.zeros(B, device=device)         # lid speed per sample, 0 = no lid
        self.set_walls(self.wall)

    # -------------------------------------------------------------- geometry
    def set_walls(self, wall):
        self.wall = wall.float()
        self.isw = self.wall > 0.5
        self.wl, self.wr, self.wd, self.wu = [w > 0.5 for w in neighbours(self.wall)]

    # -------------------------------------------------------------- one step
    def sustain_lid(self):
        """sustainBC: the whole of row 2 is rewritten, lid speed on x in [2, N-3], zero outside."""
        if not bool((self.lid != 0).any()):
            return
        N = self.N
        on = self.lid != 0
        row = torch.zeros(self.B, N, device=self.dev)
        row[:, 2:N - 2] = self.lid[:, None]
        self.u[on, 2, :] = row[on]
        self.v[on, 2, :] = 0.0

    def step(self, brush=None):
        N, dt = self.N, self.dt
        lo, hi = 0.5, N - 1.5
        # 1. advect velocity
        px = (self.xs - self.u * dt * N).clamp(lo, hi)
        py = (self.ys - self.v * dt * N).clamp(lo, hi)
        u = torch.where(self.isw, 0.0, _sample(self.u, px, py))
        v = torch.where(self.isw, 0.0, _sample(self.v, px, py))
        # 2. advect dye with the new velocity
        px = (self.xs - u * dt * N).clamp(lo, hi)
        py = (self.ys - v * dt * N).clamp(lo, hi)
        dye = torch.where(self.isw, 0.0, _sample(self.dye, px, py) * (1.0 - self.diss))
        # 3. forces: optional brush, and every wall cell zeroed
        if brush is not None:
            bx, by, br, bvx, bvy, bstr = brush            # tensors of shape [B]
            dx = self.xs - bx[:, None, None]
            dy = self.ys - by[:, None, None]
            r2, rr = dx * dx + dy * dy, (br * br)[:, None, None]
            inside = (r2 < rr) & (rr > 0)
            fall = torch.where(inside, 1.0 - r2 / rr.clamp(min=1e-9), 0.0)
            k = fall * bstr[:, None, None]
            u = u + bvx[:, None, None] * k * dt * 20.0
            v = v + bvy[:, None, None] * k * dt * 20.0
            dye = dye + k * 0.7
        u = torch.where(self.isw, 0.0, u)
        v = torch.where(self.isw, 0.0, v)
        dye = torch.where(self.isw, 0.0, dye)
        # 4. divergence, wall neighbours treated as zero velocity
        ul, ur, _, _ = neighbours(u)
        _, _, vd, vu = neighbours(v)
        ul = torch.where(self.wl, 0.0, ul)
        ur = torch.where(self.wr, 0.0, ur)
        vd = torch.where(self.wd, 0.0, vd)
        vu = torch.where(self.wu, 0.0, vu)
        div = torch.where(self.isw, 0.0, 0.5 * ((ur - ul) + (vu - vd)))
        # 5. Jacobi from zero, wall neighbours mirror the cell
        p = torch.zeros_like(div)
        for _ in range(self.jacobi):
            pl, pr, pd, pu = neighbours(p)
            pl = torch.where(self.wl, p, pl)
            pr = torch.where(self.wr, p, pr)
            pd = torch.where(self.wd, p, pd)
            pu = torch.where(self.wu, p, pu)
            p = torch.where(self.isw, 0.0, (pl + pr + pd + pu - div) * 0.25)
        # 6. subtract the pressure gradient
        pl, pr, pd, pu = neighbours(p)
        pl = torch.where(self.wl, p, pl)
        pr = torch.where(self.wr, p, pr)
        pd = torch.where(self.wd, p, pd)
        pu = torch.where(self.wu, p, pu)
        self.u = torch.where(self.isw, 0.0, u - 0.5 * (pr - pl))
        self.v = torch.where(self.isw, 0.0, v - 0.5 * (pu - pd))
        self.dye = dye

    def frame(self, brush=None):
        """What the page does per frame for the fluid: lid, then one solver step."""
        self.sustain_lid()
        self.step(brush)


# ---------------------------------------------------------------- resampling
def down4(f):
    """The page's biResample from 256 to 64: sample points fall at 4j + 1.5, so each
    coarse cell is the mean of rows 4j+1, 4j+2 and columns 4i+1, 4i+2."""
    return 0.25 * (f[:, 1::4, 1::4] + f[:, 1::4, 2::4] + f[:, 2::4, 1::4] + f[:, 2::4, 2::4])


def wall_down4(w):
    """Walls on the coarse grid: a coarse cell is solid if any of its 16 cells is."""
    return F.max_pool2d(w.unsqueeze(1), 4).squeeze(1)


def lab_vorticity(u, v, N):
    """WGSL_VORT on a grid of size N: (dv/dx - du/dy) in cell units times N * 0.5."""
    vl, vr, _, _ = neighbours(v)
    _, _, ud, uu = neighbours(u)
    return ((vr - vl) * 0.5 - (uu - ud) * 0.5) * N * 0.5


# ---------------------------------------------------------------- presets
def taylor_green(N, k=4, amp=1.0, phx=0.0, phy=0.0, device="cpu"):
    """The page's Taylor Green preset, with optional amplitude and phase."""
    j, i = torch.meshgrid(torch.arange(N, device=device, dtype=torch.float32),
                          torch.arange(N, device=device, dtype=torch.float32), indexing="ij")
    x, y = 2 * math.pi * i / N + phx, 2 * math.pi * j / N + phy
    u = amp * torch.sin(k * x) * torch.cos(k * y)
    v = -amp * torch.cos(k * x) * torch.sin(k * y)
    dye = 0.5 + 0.5 * torch.sin(k * x) * torch.cos(k * y)
    return u, v, dye


def edge_walls(N, device="cpu"):
    w = torch.zeros(N, N, device=device)
    w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = 1.0
    return w
