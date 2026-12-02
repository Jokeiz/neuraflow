"""Finite wings with real section data: the vortex lattice carries the three dimensional flow (induced angle,
span loading, induced drag), and the sections' own lift and drag come from our coefficient emulator, which
was trained on the benchmark's CFD and checked against our CFD verified designs.

Coupling (the alpha correction or virtual twist method, after van Dam and coworkers): the lattice is flat
(twist kept, camber left to the polars) so that a strip of it behaves as a thin flat section, cl = 2 pi
alpha_eff, where alpha_eff already contains everything three dimensional the lattice sees. Each iteration
takes a strip's effective angle, alpha_eff = cl_lattice / (2 pi) minus the strip's virtual twist, reads the
real section's lift there from its polar, and turns the strip's panels by a virtual twist proportional to the
difference between that lift and the lattice's strip lift, until the two agree. The lattice then carries the
real lift curve (slope and zero lift angle from CFD, camber included, not thin aerofoil theory); with thin
aerofoil polars of a symmetric section it gives back the plain lattice exactly. Each strip's profile drag is
read from the polar at the same effective angle:

    CD = CDi (Trefftz plane) + sum over strips of cd(alpha_eff, Re) c dy / S

Strips are two dimensional sections at their own Reynolds number U c / nu. The polar is only trusted inside
the benchmark's range (incidence -5 to 15 degrees, Reynolds number 2 to 6 million); strips outside it are
flagged, never silently scored. What the method cannot see: spanwise flow in the boundary layer, tip
separation and stall beyond the data, so results near the end of the polar need CFD.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from neuraflow.wing3d.geometry import Wing, build_lattice, zero_lift_angle_thin
from neuraflow.wing3d.vlm import VLM

NU_AIR = 1.56e-5          # the benchmark's kinematic viscosity, m^2/s (AirfRANS)
RHO_AIR = 1.225


class SectionPolars:
    """Lift and drag of NACA sections from the coefficient emulator, tabulated once per section over
    incidence and Reynolds number and interpolated bilinearly (in incidence and log Reynolds number).

    The incidence table reaches a few degrees beyond the benchmark's data on both sides, so that a strip just
    outside it (the tip of a strongly cambered wing, working near zero lift) gets the emulator's own
    extrapolation, as the browser does, rather than a clamped value that the coupling cannot match. Such strips
    are flagged all the same: the in range flag is tested against the data's box, not the table."""

    def __init__(self, emulator: str = "airfrans-emulator-v3", aoa=None, reynolds=None, margin_deg: float = 4.0):
        from neuraflow.surrogate.emulator import load
        self.emu = load(emulator)
        box = self.emu.box
        a_lo, a_hi = box["aoa_deg"]
        r_lo, r_hi = box["log10_reynolds"]
        self.box = (float(a_lo), float(a_hi), float(r_lo), float(r_hi))
        if aoa is None:       # quarter degree nodes, so that the values inside the data do not depend on the margin
            aoa = np.arange(math.floor((a_lo - margin_deg) * 4) / 4, a_hi + 0.5 * margin_deg + 1e-9, 0.25)
        self.aoa = np.asarray(aoa, float)
        lre = np.log10(reynolds) if reynolds is not None else np.linspace(r_lo + 1e-3, r_hi - 1e-3, 7)
        self.log_re = np.asarray(lre, float)
        self.name = self.emu.name
        self._cache: dict = {}

    def table(self, digits) -> tuple[np.ndarray, np.ndarray]:
        key = tuple(round(float(d), 4) for d in digits)
        if key not in self._cache:
            from neuraflow.surrogate.emulator import design_features
            base = design_features(key, 0.0, 1e6)
            A, R = np.meshgrid(self.aoa, self.log_re)                     # (n_re, n_aoa)
            X = np.tile(np.asarray(base, float), (A.size, 1))
            X[:, 0], X[:, 1] = A.ravel(), R.ravel()
            cl = self.emu.cl.predict(X)[0].reshape(A.shape)
            cd = np.exp(self.emu.log_cd.predict(X)[0]).reshape(A.shape)
            self._cache[key] = (cl, cd)
        return self._cache[key]

    def __call__(self, digits_list, aoa_deg, reynolds):
        """Arrays of section lift, drag and an in range flag for strips with their own digits, incidence
        (degrees) and Reynolds number."""
        aoa_deg = np.atleast_1d(np.asarray(aoa_deg, float))
        lre = np.log10(np.atleast_1d(np.asarray(reynolds, float)))
        cl, cd = np.empty_like(aoa_deg), np.empty_like(aoa_deg)
        a_lo, a_hi, r_lo, r_hi = self.box
        ok = (aoa_deg >= a_lo) & (aoa_deg <= a_hi) & (lre >= r_lo) & (lre <= r_hi)
        for i, (d, a, r) in enumerate(zip(digits_list, aoa_deg, lre)):
            tcl, tcd = self.table(d)
            cl[i], cd[i] = _bilinear(self.log_re, self.aoa, tcl, r, a), _bilinear(self.log_re, self.aoa, tcd, r, a)
        return cl, cd, ok


class ThinPolars:
    """Thin aerofoil theory, cl = 2 pi (alpha - alpha_L0), no drag: with it the coupled method must give back
    the plain lattice (a consistency check)."""
    name = "thin aerofoil theory"

    def __call__(self, digits_list, aoa_deg, reynolds):
        a = np.radians(np.atleast_1d(np.asarray(aoa_deg, float)))
        a0 = np.array([zero_lift_angle_thin(d) for d in digits_list])
        return 2.0 * math.pi * (a - a0), np.zeros_like(a), np.ones_like(a, dtype=bool)


def _bilinear(xs, ys, table, x, y):
    """Bilinear interpolation, clamped at the table's edges (the caller flags points outside)."""
    x = min(max(x, xs[0]), xs[-1])
    y = min(max(y, ys[0]), ys[-1])
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
    tx = (x - xs[i]) / (xs[i + 1] - xs[i])
    ty = (y - ys[j]) / (ys[j + 1] - ys[j])
    return float((1 - tx) * (1 - ty) * table[i, j] + tx * (1 - ty) * table[i + 1, j]
                 + (1 - tx) * ty * table[i, j + 1] + tx * ty * table[i + 1, j + 1])


@dataclass
class WingResult:
    wing: dict
    alpha_deg: float
    speed: float
    CL: float
    CDi: float
    CDp: float
    CD: float
    LD: float
    e: float                     # span efficiency, CL^2 / (pi AR CDi)
    Cm: float
    iterations: int
    converged: bool
    strips: dict = field(default_factory=dict)     # y, chord, Re, alpha_eff, cl, cd, in_range per strip
    all_in_range: bool = True
    polars: str = ""

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("wing", "alpha_deg", "speed", "CL", "CDi", "CDp", "CD", "LD", "e", "Cm",
                                           "iterations", "converged", "all_in_range", "polars")}
        d["strips"] = {k: [float(x) if not isinstance(x, (bool, np.bool_)) else bool(x) for x in v]
                       for k, v in self.strips.items()}
        return d


class FiniteWing:
    """A wing, its lattice and its section polars, ready to be flown at any incidence."""

    def __init__(self, wing: Wing, polars=None, speed: float = 50.0, nu: float = NU_AIR, n_span: int = 40,
                 n_chord: int = 4, vlm: VLM | None = None):
        self.wing = wing
        self.polars = polars if polars is not None else SectionPolars()
        self.speed, self.nu = speed, nu
        # flat lattice: camber comes from the section polars through the virtual twist
        self.vlm = vlm or VLM(build_lattice(wing, n_span=n_span, n_chord=n_chord, camber=False))
        L = self.vlm.L
        self.eta = np.abs(L.strip_eta)
        self.y = L.strip_eta * wing.semi_span
        self.chord = L.strip_chord
        self.reynolds = speed * self.chord / nu
        self.twist = wing.twist_deg(self.eta)
        self.digits = [wing.section(e) for e in self.eta]
        self.width = L.strip_width

    def solve(self, alpha_deg: float, relax: float = 0.9, tol: float = 2e-5, max_iter: int = 80) -> WingResult:
        dth = np.zeros(self.vlm.L.n_span)
        converged, it = False, 0
        while it < max_iter:
            it += 1
            sol = self.vlm.solve(alpha_deg, dth)
            a_eff = np.degrees(sol.cl_strip / (2.0 * math.pi) - dth)
            cl2, cd2, ok = self.polars(self.digits, a_eff, self.reynolds)
            dcl = cl2 - sol.cl_strip
            if np.max(np.abs(dcl)) < tol:
                converged = True
                break
            dth = dth + relax * dcl / (2.0 * math.pi)
        S = self.wing.area
        CDp = float(np.sum(cd2 * self.chord * self.width) / S)
        CL, CDi = sol.CL, sol.CDi
        CD = CDi + CDp
        e = 1.0 / (1.0 + sol.delta)
        strips = {"y": self.y, "chord": self.chord, "reynolds": self.reynolds, "alpha_eff": a_eff,
                  "alpha_i_deg": alpha_deg + self.twist - a_eff, "cl": sol.cl_strip, "cl_section": cl2, "cd": cd2,
                  "in_range": ok, "virtual_twist_deg": np.degrees(dth)}
        return WingResult(wing=self.wing.to_dict(), alpha_deg=alpha_deg, speed=self.speed, CL=CL, CDi=CDi,
                          CDp=CDp, CD=CD, LD=CL / CD if CD > 0 else float("nan"), e=e, Cm=sol.Cm, iterations=it,
                          converged=converged, strips=strips, all_in_range=bool(np.all(ok)),
                          polars=getattr(self.polars, "name", ""))

    def at_lift(self, cl_target: float, alpha0: float = 2.0, tol: float = 1e-5, max_iter: int = 30) -> WingResult:
        """Fly at a required lift coefficient: secant iteration on the incidence."""
        a0, a1 = alpha0, alpha0 + 1.0
        r0, r1 = self.solve(a0), self.solve(a1)
        for _ in range(max_iter):
            f0, f1 = r0.CL - cl_target, r1.CL - cl_target
            if abs(f1) < tol:
                return r1
            if f1 == f0:
                break
            a2 = a1 - f1 * (a1 - a0) / (f1 - f0)
            a0, r0, a1, r1 = a1, r1, a2, self.solve(a2)
        return r1
