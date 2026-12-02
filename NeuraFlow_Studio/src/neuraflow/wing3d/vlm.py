"""Vortex lattice method for finite wings.

Each panel carries a horseshoe vortex: a bound segment on its quarter chord line and two trailing legs that
run downstream, parallel to x, to a far distance. The no flow through condition holds at every control point
(three quarter chord, middle of the panel) on the mean camber surface, which gives a linear system for the
circulations. Twist, camber, sweep, taper and dihedral all enter through the panel geometry and normals.

Lift and induced drag come from the Trefftz plane far downstream, where the trailing legs of each strip edge
form two dimensional vortices: lift = rho U sum(Gamma dy). The induced drag of the discrete sheet,
-(rho / 2) sum(Gamma w l) with w the normal wash at each strip, underestimates the drag by about 1.25 / N
for N strips even for an exactly elliptic loading (16 November 2026: span efficiency 1.016 at 80 strips,
1.008 at 160). So the induced drag factor is taken from a Glauert series fitted to the strip circulations,
Gamma = 2 b U sum A_n sin(n theta), which gives CDi = CL^2 (1 + delta) / (pi AR) with
delta = sum over n >= 2 of n (A_n / A_1)^2: exact for elliptic loading, converged to 0.1 percent at 40 strips.
The discrete Trefftz sum and the near field Kutta Joukowski sum are kept as checks.

References: Katz and Plotkin, Low Speed Aerodynamics, chapter 12; Bertin and Cummings, Aerodynamics for
Engineers, chapter 7.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from neuraflow.wing3d.geometry import Lattice

try:
    from scipy.linalg import lu_factor, lu_solve
except ImportError:                       # numpy only fallback
    lu_factor = lu_solve = None


def segment_velocity(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Velocity induced at points P (M, 3) by straight vortex segments of unit circulation from A to B
    (N, 3 each), by the Biot Savart law. Returns (M, N, 3). A point on a segment's line gets zero."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = np.einsum("mnk,mnk->mn", cr, cr)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    lim = 1e-10 * np.einsum("mnk,mnk->mn", r0, r0)
    bad = (cr2 <= lim) | (n1 < 1e-12) | (n2 < 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        dot = np.einsum("mnk,mnk->mn", r0, r1 / n1[..., None] - r2 / n2[..., None])
        k = np.where(bad, 0.0, dot / (4.0 * math.pi * cr2))
    return cr * k[..., None]


def horseshoe_velocity(P: np.ndarray, a: np.ndarray, b: np.ndarray, far: float) -> np.ndarray:
    """Velocity at P from unit horseshoes: a leg from far behind a to a, the bound segment a to b, and a leg
    from b to far behind b (legs parallel to +x). Returns (M, N, 3)."""
    off = np.array([far, 0.0, 0.0])
    return (segment_velocity(P, a + off, a) + segment_velocity(P, a, b) + segment_velocity(P, b, b + off))


def _rotate(v: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of vectors v (N, 3) about unit axes (N, 3) by angles (N,), radians."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(axis, v) * s + axis * np.einsum("nk,nk->n", axis, v)[:, None] * (1.0 - c)


@dataclass
class VLMSolution:
    alpha_deg: float
    gamma: np.ndarray            # (N,) panel circulations, per unit free stream speed
    strip_gamma: np.ndarray      # (S,) circulation of each strip (sum over its chordwise panels)
    cl_strip: np.ndarray         # (S,) section lift coefficient 2 Gamma / (U c)
    alpha_i_strip: np.ndarray    # (S,) induced angle at the lifting line, radians (half the Trefftz wash)
    wash_strip: np.ndarray       # (S,) Trefftz plane normal wash per unit speed (negative is downwash)
    CL: float
    CDi: float                   # from the Glauert series fit (see the module notes)
    CL_near: float               # Kutta Joukowski sum on the bound segments (check)
    CDi_near: float
    Cm: float                    # about the root quarter chord, nose up positive, on the mean aerodynamic chord
    CDi_trefftz: float = float("nan")   # discrete Trefftz plane sum (check; biased low by about 1.25 / N)
    delta: float = 0.0           # induced drag factor: CDi = CL^2 (1 + delta) / (pi AR)


class VLM:
    """A lattice with its influence matrix factorised once; each incidence or virtual twist is one solve."""

    def __init__(self, lattice: Lattice, far_factor: float = 1.0e3):
        self.L = lattice
        self.far = far_factor * lattice.wing.span
        L = lattice
        V = horseshoe_velocity(L.control, L.bound_a, L.bound_b, self.far)            # (N, N, 3)
        self.aic = np.einsum("mnk,mk->mn", V, L.normal)
        if lu_factor is not None:
            self._lu = lu_factor(self.aic)
        else:
            self._inv = np.linalg.inv(self.aic)
        # near field: velocity at bound segment midpoints, for Kutta Joukowski forces and moments
        self.mid = 0.5 * (L.bound_a + L.bound_b)
        self.seg = L.bound_b - L.bound_a
        self._vmid = horseshoe_velocity(self.mid, L.bound_a, L.bound_b, self.far)   # (N, N, 3)
        # Trefftz plane: strip edges at the trailing edge, projected on the y z plane
        te = L.te_points
        self._ey, self._ez = te[:, 1], te[:, 2]
        cy = 0.5 * (te[:-1, 1] + te[1:, 1])
        cz = 0.5 * (te[:-1, 2] + te[1:, 2])
        ty, tz = te[1:, 1] - te[:-1, 1], te[1:, 2] - te[:-1, 2]
        self._tlen = np.hypot(ty, tz)
        self._ny, self._nz = -tz / self._tlen, ty / self._tlen
        self._dy = ty                                   # projected widths, for the lift
        dY = cy[:, None] - self._ey[None, :]
        dZ = cz[:, None] - self._ez[None, :]
        r2 = dY ** 2 + dZ ** 2
        # wash at strip centres per unit edge vortex: 2D vortex along +x, (v, w) = g / (2 pi r^2) (-dz, dy)
        self._wash = ((-dZ) * self._ny[:, None] + dY * self._nz[:, None]) / (2.0 * math.pi * r2)
        w = lattice.wing
        self.S_ref, self.c_ref, self.AR = w.area, w.mean_aerodynamic_chord, w.aspect_ratio
        # Glauert series on the strip centres: theta from y = -(b/2) cos(theta), modes 1..M
        th = np.arccos(np.clip(-lattice.strip_eta, -1.0, 1.0))
        M = int(min(max(lattice.n_span // 2, 3), 31))
        self._glauert = np.sin(np.outer(th, np.arange(1, M + 1)))                  # (S, M)
        self._gpinv = np.linalg.pinv(self._glauert)
        self._modes = np.arange(1, M + 1)

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        if lu_factor is not None:
            return lu_solve(self._lu, rhs)
        return self._inv @ rhs

    def normals(self, extra_twist_rad: np.ndarray | None = None) -> np.ndarray:
        """Panel normals, optionally turned nose up by a virtual twist per strip (radians)."""
        if extra_twist_rad is None:
            return self.L.normal
        ang = np.asarray(extra_twist_rad, float)[self.L.strip_of]
        return _rotate(self.L.normal, self.L.strip_axis[self.L.strip_of], ang)

    def solve(self, alpha_deg: float, extra_twist_rad: np.ndarray | None = None) -> VLMSolution:
        L = self.L
        a = math.radians(alpha_deg)
        vinf = np.array([math.cos(a), 0.0, math.sin(a)])
        n = self.normals(extra_twist_rad)
        gamma = self._solve(-(n @ vinf))
        sg = np.bincount(L.strip_of, weights=gamma, minlength=L.n_span)
        edge = np.concatenate([[0.0], sg]) - np.concatenate([sg, [0.0]])        # gamma_e = G(e-1) - G(e)
        wash = self._wash @ edge
        CL = float(2.0 * np.sum(sg * self._dy) / self.S_ref)
        CDi_t = float(-np.sum(sg * wash * self._tlen) / self.S_ref)
        An = self._gpinv @ sg
        delta = float(np.sum(self._modes[1:] * (An[1:] / An[0]) ** 2)) if abs(An[0]) > 1e-12 else 0.0
        CDi = CL ** 2 * (1.0 + delta) / (math.pi * self.AR)
        # near field Kutta Joukowski with the local velocity at each bound segment
        vloc = vinf[None, :] + np.einsum("mnk,n->mk", self._vmid, gamma)
        F = gamma[:, None] * np.cross(vloc, self.seg)
        lift_dir = np.array([-math.sin(a), 0.0, math.cos(a)])
        drag_dir = vinf
        CLn = float(2.0 * np.sum(F @ lift_dir) / self.S_ref)
        CDn = float(2.0 * np.sum(F @ drag_dir) / self.S_ref)
        My = float(np.sum(np.cross(self.mid, F)[:, 1]))
        Cm = 2.0 * My / (self.S_ref * self.c_ref)
        cl_strip = 2.0 * sg / L.strip_chord
        return VLMSolution(alpha_deg=alpha_deg, gamma=gamma, strip_gamma=sg, cl_strip=cl_strip,
                           alpha_i_strip=-0.5 * wash, wash_strip=wash, CL=CL, CDi=CDi, CL_near=CLn,
                           CDi_near=CDn, Cm=Cm, CDi_trefftz=CDi_t, delta=delta)

    def efficiency(self, sol: VLMSolution) -> float:
        """Span efficiency e = 1 / (1 + delta), 1 for an elliptic loading."""
        return 1.0 / (1.0 + sol.delta)

    def lift_slope(self, d_alpha: float = 1.0) -> float:
        """dCL/d alpha per radian, by a central difference about zero incidence."""
        return (self.solve(d_alpha).CL - self.solve(-d_alpha).CL) / math.radians(2.0 * d_alpha)

    def velocity(self, P: np.ndarray, sol: VLMSolution) -> np.ndarray:
        """Velocity per unit free stream speed at points P (M, 3), for streamlines and wake pictures."""
        a = math.radians(sol.alpha_deg)
        vinf = np.array([math.cos(a), 0.0, math.sin(a)])
        out = np.empty((len(P), 3))
        for i in range(0, len(P), 400):                    # chunks keep the (M, N, 3) array small
            Vi = horseshoe_velocity(P[i:i + 400], self.L.bound_a, self.L.bound_b, self.far)
            out[i:i + 400] = vinf + np.einsum("mnk,n->mk", Vi, sol.gamma)
        return out
