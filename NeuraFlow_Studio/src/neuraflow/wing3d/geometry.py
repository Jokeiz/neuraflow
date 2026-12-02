"""Finite wings built from NACA sections: planform, twist, dihedral and the lattice of panels on the mean
camber surface.

Axes: x downstream along the free stream at zero incidence, y spanwise to the right, z up. The root
quarter chord point is the origin. A wing is symmetric about y = 0; the lattice covers the whole span so
that unsymmetric cases (roll, sideslip) can be added without changing the solver.

Planforms
    trapezoidal  chord falls linearly from root_chord to taper * root_chord at the tips
    elliptic     chord = root_chord * sqrt(1 - eta**2), straight quarter chord line (used for validation)

Twist is linear in |y| (twist_tip_deg at the tips, negative for washout) and turns each section about its
quarter chord point. The section can change linearly from root_section to tip_section: NACA digits are
geometric parameters (camber, its position, thickness), so blending them gives a valid section in between.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from neuraflow.geometry.naca import camber_line

_trapz = getattr(np, "trapezoid", None) or np.trapz       # numpy 2 renamed trapz


@dataclass
class Wing:
    span: float                                   # tip to tip, m
    root_chord: float                             # m
    taper: float = 1.0                            # tip chord over root chord (trapezoidal planform)
    sweep_deg: float = 0.0                        # quarter chord sweep
    dihedral_deg: float = 0.0
    twist_tip_deg: float = 0.0                    # tip incidence relative to the root, linear in |y|
    root_section: tuple = (0.0, 0.0, 12.0)        # NACA digits (four digit: M, P, XX)
    tip_section: tuple | None = None              # None: the root section all along the span
    planform: str = "trapezoidal"                 # or "elliptic"
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.span <= 0 or self.root_chord <= 0:
            raise ValueError("span and root chord must be positive")
        if self.planform not in ("trapezoidal", "elliptic"):
            raise ValueError(f"unknown planform {self.planform}")
        if self.planform == "trapezoidal" and not 0.0 < self.taper <= 1.5:
            raise ValueError("taper must lie in (0, 1.5]")
        self.root_section = tuple(float(v) for v in self.root_section)
        if self.tip_section is not None:
            self.tip_section = tuple(float(v) for v in self.tip_section)
            if len(self.tip_section) != len(self.root_section):
                raise ValueError("root and tip sections must be of the same family")

    # ------------------------------------------------------------------ planform
    @property
    def semi_span(self) -> float:
        return 0.5 * self.span

    def chord(self, eta):
        """Chord at eta = |y| / semi span."""
        eta = np.clip(np.abs(np.asarray(eta, float)), 0.0, 1.0)
        if self.planform == "elliptic":
            return self.root_chord * np.sqrt(np.maximum(1.0 - eta ** 2, 0.0))
        return self.root_chord * (1.0 - (1.0 - self.taper) * eta)

    def x_quarter(self, eta):
        return np.abs(np.asarray(eta, float)) * self.semi_span * math.tan(math.radians(self.sweep_deg))

    def z_dihedral(self, eta):
        return np.abs(np.asarray(eta, float)) * self.semi_span * math.tan(math.radians(self.dihedral_deg))

    def twist_deg(self, eta):
        return np.abs(np.asarray(eta, float)) * self.twist_tip_deg

    def section(self, eta) -> tuple:
        if self.tip_section is None:
            return self.root_section
        e = float(min(abs(eta), 1.0))
        return tuple((1 - e) * r + e * t for r, t in zip(self.root_section, self.tip_section))

    @property
    def area(self) -> float:
        if self.planform == "elliptic":
            return math.pi * self.span * self.root_chord / 4.0
        return self.span * self.root_chord * (1.0 + self.taper) / 2.0

    @property
    def aspect_ratio(self) -> float:
        return self.span ** 2 / self.area

    @property
    def mean_aerodynamic_chord(self) -> float:
        eta = np.linspace(0.0, 1.0, 2001)
        c = self.chord(eta)
        return float(_trapz(c ** 2, eta) / _trapz(c, eta))

    @property
    def mean_chord(self) -> float:
        return self.area / self.span

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(area=self.area, aspect_ratio=self.aspect_ratio, mac=self.mean_aerodynamic_chord)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Wing":
        keys = ("span", "root_chord", "taper", "sweep_deg", "dihedral_deg", "twist_tip_deg", "root_section",
                "tip_section", "planform", "name", "meta")
        return cls(**{k: d[k] for k in keys if k in d})

    # ------------------------------------------------------------------ surface points
    def surface_point(self, eta_signed: float, xi, camber: bool = True, twist: bool = True) -> np.ndarray:
        """Points on the mean camber surface at a span station (eta in [-1, 1], negative on the left) and
        chordwise fractions xi in [0, 1] from leading to trailing edge. camber=False, twist=False gives the
        flat reference surface (with sweep, taper and dihedral)."""
        xi = np.atleast_1d(np.asarray(xi, float))
        e = abs(eta_signed)
        c = float(self.chord(e))
        xq = float(self.x_quarter(e))
        z0 = float(self.z_dihedral(e))
        y = eta_signed * self.semi_span
        x = xq - 0.25 * c + xi * c
        if camber:
            digits = self.section(e)
            zc = c * camber_line(_camber_params(digits), np.clip(xi, 0.0, 1.0))[0]
        else:
            zc = np.zeros_like(xi)
        th = math.radians(float(self.twist_deg(e))) if twist else 0.0     # nose up about the quarter chord
        dx, dz = x - xq, zc
        xr = xq + dx * math.cos(th) + dz * math.sin(th)
        zr = z0 - dx * math.sin(th) + dz * math.cos(th)
        return np.stack([xr, np.full_like(xr, y), zr], axis=-1)


def _camber_params(digits) -> tuple:
    """Mean line parameters of naca.camber_line: (M, P) for four digit, (L, P, Q) for five digit sections."""
    d = tuple(float(v) for v in digits)
    return d[:2] if len(d) == 3 else d[:3]


def zero_lift_angle_thin(digits, n: int = 400) -> float:
    """Zero lift angle of the mean line by thin aerofoil theory, radians:
    alpha_L0 = -(1/pi) * integral over [0, pi] of dz/dx (cos(theta) - 1) d theta, with x = (1 - cos theta) / 2."""
    th = (np.arange(n) + 0.5) * math.pi / n
    x = 0.5 * (1.0 - np.cos(th))
    dz = camber_line(_camber_params(digits), x)[1]
    return float(-np.sum(dz * (np.cos(th) - 1.0)) * (math.pi / n) / math.pi)


def span_stations(n_span: int, spacing: str = "cosine") -> np.ndarray:
    """Strip edges in eta over the whole span, -1 to 1 (n_span strips). Cosine spacing packs strips at the
    tips, where the loading changes fastest."""
    if spacing == "cosine":
        return -np.cos(np.linspace(0.0, math.pi, n_span + 1))
    if spacing == "uniform":
        return np.linspace(-1.0, 1.0, n_span + 1)
    raise ValueError(f"unknown spacing {spacing}")


@dataclass
class Lattice:
    """Panels of the vortex lattice. Arrays are indexed [strip, chordwise panel] then flattened strip major."""
    wing: Wing
    n_span: int
    n_chord: int
    eta_edges: np.ndarray       # (n_span + 1,)
    corners: np.ndarray         # (n_span + 1, n_chord + 1, 3) points on the mean camber surface
    bound_a: np.ndarray         # (N, 3) left end of each bound vortex
    bound_b: np.ndarray         # (N, 3) right end
    control: np.ndarray         # (N, 3) control points, three quarter panel chord
    normal: np.ndarray          # (N, 3) unit normals, pointing up
    strip_of: np.ndarray        # (N,) strip index of each panel
    strip_eta: np.ndarray       # (n_span,) eta at strip centres (signed)
    strip_chord: np.ndarray     # (n_span,) streamwise chord at strip centres
    strip_width: np.ndarray     # (n_span,) strip width projected on y
    strip_axis: np.ndarray      # (n_span, 3) unit spanwise vector of the strip (bound vortex direction)
    te_points: np.ndarray       # (n_span + 1, 3) trailing edge points of the strip edges

    @property
    def n_panels(self) -> int:
        return self.n_span * self.n_chord


def build_lattice(wing: Wing, n_span: int = 60, n_chord: int = 6, spacing: str = "cosine",
                  chord_spacing: str = "uniform", camber: bool = True, planar: bool = True) -> Lattice:
    """Horseshoe vortex lattice: bound vortex on each panel's quarter chord line, control point at the middle of
    its three quarter chord line (the classic 1/4, 3/4 rule).

    planar=True (the default) puts vortices and control points on the flat reference surface (sweep, taper and
    dihedral kept) and brings camber and twist in through the normals of the true panels, the classic
    linearised lattice. Vortices placed on the curved camber surface leave trailing legs a small height away
    from the control points behind them; with the narrow strips of cosine spacing at the tips the system then
    becomes ill conditioned (a cambered rectangular wing gave a condition number of 9e3 and nonsense induced
    drag at 80 strips, 16 November 2026), which the planar lattice avoids."""
    if n_span < 2 or n_chord < 1:
        raise ValueError("need at least two strips and one chordwise panel")
    eta = span_stations(n_span, spacing)
    if chord_spacing == "uniform":
        xi = np.linspace(0.0, 1.0, n_chord + 1)
    elif chord_spacing == "cosine":
        xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_chord + 1)))
    else:
        raise ValueError(f"unknown chordwise spacing {chord_spacing}")
    true = np.stack([wing.surface_point(e, xi, camber=camber) for e in eta])          # (S+1, C+1, 3)
    corners = (np.stack([wing.surface_point(e, xi, camber=False, twist=False) for e in eta]) if planar else true)
    A = corners[:-1, :-1]
    B = corners[1:, :-1]
    C = corners[1:, 1:]
    D = corners[:-1, 1:]
    bound_a = A + 0.25 * (D - A)
    bound_b = B + 0.25 * (C - B)
    control = 0.5 * ((A + 0.75 * (D - A)) + (B + 0.75 * (C - B)))
    tA, tB, tC, tD = true[:-1, :-1], true[1:, :-1], true[1:, 1:], true[:-1, 1:]
    nrm = np.cross(tC - tA, tB - tD)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    strip_eta = 0.5 * (eta[:-1] + eta[1:])
    strip_chord = wing.chord(np.abs(strip_eta))
    y_edges = eta * wing.semi_span
    axis = bound_b[:, 0] - bound_a[:, 0]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    S, Cn = n_span, n_chord
    return Lattice(wing=wing, n_span=S, n_chord=Cn, eta_edges=eta, corners=corners,
                   bound_a=bound_a.reshape(-1, 3), bound_b=bound_b.reshape(-1, 3), control=control.reshape(-1, 3),
                   normal=nrm.reshape(-1, 3), strip_of=np.repeat(np.arange(S), Cn), strip_eta=strip_eta,
                   strip_chord=np.asarray(strip_chord, float), strip_width=np.diff(y_edges), strip_axis=axis,
                   te_points=corners[:, -1])
