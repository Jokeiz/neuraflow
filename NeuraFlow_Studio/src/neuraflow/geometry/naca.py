"""NACA four and five digit sections, generated exactly as the AirfRANS benchmark generates them.

The functions thickness, camber_line and coordinates are a port of
naca_generator.py from Extrality/NACA_simulation (ODbL 1.0, see NOTICE.md).
They must stay numerically identical to the original: the CFD verifier meshes
these coordinates with the benchmark's own blockMesh recipe, and a different
point distribution would give a different mesh and a different answer.

AirfRANS allows non integer "digits" (for example NACA 2.123 3.832 1 9.902),
so a section is a tuple of floats, not a string:

    four digit:  (M, P, XX)      M camber in percent, P its position in tenths, XX thickness in percent
    five digit:  (L, P, Q, XX)   L design lift (x 3/20), P camber position (x 1/20), Q 0 normal or 1 reflex
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def thickness(t: float, x: np.ndarray, closed_trailing_edge: bool = True) -> np.ndarray:
    a = -0.1036 if closed_trailing_edge else -0.1015
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 + a * x ** 4)


def camber_line(params: Sequence[float], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean line ordinate and slope for 2 (four digit) or 3 (five digit) camber parameters."""
    if not np.all(np.logical_and(x >= 0, x <= 1)):
        raise ValueError("x must lie in [0, 1]")
    y_c = np.zeros_like(x)
    dy_c = np.zeros_like(x)

    if len(params) == 2:
        m = params[0] / 100
        p = params[1] / 10
        if p == 0:
            dy_c = -2 * m * x
            return y_c, dy_c
        elif p == 1:
            dy_c = 2 * m * (1 - x)
            return y_c, dy_c
        mask1 = np.logical_and(x >= 0, x < p)
        mask2 = np.logical_and(x >= p, x <= 1)
        y_c[mask1] = (m / p ** 2) * (2 * p * x[mask1] - x[mask1] ** 2)
        dy_c[mask1] = (2 * m / p ** 2) * (p - x[mask1])
        y_c[mask2] = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[mask2] - x[mask2] ** 2)
        dy_c[mask2] = (2 * m / (1 - p) ** 2) * (p - x[mask2])

    elif len(params) == 3:
        l, p, q = params
        c_l, x_f = 3 / 20 * l, p / 20

        def f(z):
            return z * (1 - np.sqrt(z / 3)) - x_f

        def df(z):
            return 1 - 3 * np.sqrt(z / 3) / 2

        old_m = 0.5
        while True:
            new_m = np.max([old_m - f(old_m) / df(old_m), 0])
            done = np.abs(old_m - new_m) <= 1e-15
            old_m = new_m
            if done:
                break
        m = old_m
        r = ((3 * m - 7 * m ** 2 + 8 * m ** 3 - 4 * m ** 4) / np.sqrt(m * (1 - m))
             - 3 / 2 * (1 - 2 * m) * (np.pi / 2 - np.arcsin(1 - 2 * m)))
        k_1 = c_l / r
        mask1 = np.logical_and(x >= 0, x <= m)
        mask2 = np.logical_and(x > m, x <= 1)
        if q == 0:
            y_c[mask1] = k_1 * (x[mask1] ** 3 - 3 * m * x[mask1] ** 2 + m ** 2 * (3 - m) * x[mask1])
            dy_c[mask1] = k_1 * (3 * x[mask1] ** 2 - 6 * m * x[mask1] + m ** 2 * (3 - m))
            y_c[mask2] = k_1 * m ** 3 * (1 - x[mask2])
            dy_c[mask2] = -k_1 * m ** 3 * np.ones_like(dy_c[mask2])
        elif q == 1:
            k = (3 * (m - x_f) ** 2 - m ** 3) / (1 - m) ** 3
            y_c[mask1] = k_1 * ((x[mask1] - m) ** 3 - k * (1 - m) ** 3 * x[mask1] - m ** 3 * x[mask1] + m ** 3)
            dy_c[mask1] = k_1 * (3 * (x[mask1] - m) ** 2 - k * (1 - m) ** 3 - m ** 3)
            y_c[mask2] = k_1 * (k * (x[mask2] - m) ** 3 - k * (1 - m) ** 3 * x[mask2] - m ** 3 * x[mask2] + m ** 3)
            dy_c[mask2] = k_1 * (3 * k * (x[mask2] - m) ** 2 - k * (1 - m) ** 3 - m ** 3)
        else:
            raise ValueError("Q must be 0 for normal camber or 1 for reflex camber")
    else:
        raise ValueError("camber parameters must have 2 (four digit) or 3 (five digit) entries")
    return y_c, dy_c


def coordinates(digits: Sequence[float], nb_samples: int = 2000, scale: float = 1.0,
                origin: tuple[float, float] = (0.0, 0.0), cosine_spacing: bool = True,
                closed_trailing_edge: bool = True) -> np.ndarray:
    """Closed loop of section coordinates, trailing edge first, upper surface to the
    leading edge, then the lower surface back to the trailing edge. The CFD case
    builder uses nb_samples=2000, as the benchmark did."""
    if len(digits) == 3:
        params_c, t = tuple(digits[:2]), digits[2] / 100
    elif len(digits) == 4:
        params_c, t = tuple(digits[:3]), digits[3] / 100
    else:
        raise ValueError("a section needs 3 (four digit) or 4 (five digit) numbers")

    if cosine_spacing:
        beta = np.pi * np.linspace(1, 0, nb_samples + 1, endpoint=True)
        x = (1 - np.cos(beta)) / 2
    else:
        x = np.linspace(1, 0, nb_samples + 1, endpoint=True)

    y_c, dy_c = camber_line(params_c, x)
    y_t = thickness(t, x, closed_trailing_edge)
    theta = np.arctan(dy_c)
    x_u = x - y_t * np.sin(theta)
    x_l = x + y_t * np.sin(theta)
    y_u = y_c + y_t * np.cos(theta)
    y_l = y_c - y_t * np.cos(theta)
    xs = np.concatenate([x_u, x_l[:-1][::-1]], axis=0)
    ys = np.concatenate([y_u, y_l[:-1][::-1]], axis=0)
    pos = np.stack([xs * scale + origin[0], ys * scale + origin[1]], axis=-1)
    pos[0], pos[-1] = np.array([1, 0]), np.array([1, 0])
    return pos


@dataclass(frozen=True)
class NacaSection:
    """A NACA section in the benchmark's float parametrisation, rounded to 3 decimals
    as the benchmark rounds them."""

    digits: tuple[float, ...]

    def __post_init__(self):
        d = tuple(round(float(v), 3) for v in self.digits)
        if len(d) not in (3, 4):
            raise ValueError("a section needs 3 (four digit) or 4 (five digit) numbers")
        object.__setattr__(self, "digits", d)

    @classmethod
    def parse(cls, spec) -> "NacaSection":
        """'2412', '23012', '2412 ' or a list such as [2.1, 4.0, 12.5] or [2, 3, 0, 12]."""
        if isinstance(spec, NacaSection):
            return spec
        if isinstance(spec, (list, tuple, np.ndarray)):
            return cls(tuple(float(v) for v in spec))
        s = str(spec).strip().upper().replace("NACA", "").strip()
        if s.isdigit() and len(s) == 4:
            return cls((float(s[0]), float(s[1]), float(s[2:])))
        if s.isdigit() and len(s) == 5:
            # NACA LPQXX: L, P, Q single digits, XX thickness
            return cls((float(s[0]), float(s[1]), float(s[2]), float(s[3:])))
        parts = [p for p in s.replace(",", " ").split() if p]
        if len(parts) in (3, 4):
            return cls(tuple(float(p) for p in parts))
        raise ValueError(f"cannot read a NACA section from {spec!r}")

    @property
    def family(self) -> int:
        return 4 if len(self.digits) == 3 else 5

    @property
    def thickness_ratio(self) -> float:
        return self.digits[-1] / 100

    def coordinates(self, nb_samples: int = 2000) -> np.ndarray:
        return coordinates(self.digits, nb_samples=nb_samples)

    def label(self) -> str:
        def fmt(v: float) -> str:
            return str(int(v)) if float(v).is_integer() else f"{v:g}"
        return "NACA " + " ".join(fmt(v) for v in self.digits)

    def max_thickness(self, nb_samples: int = 2000) -> float:
        """Largest vertical extent of the section, a geometric constraint the optimiser uses."""
        pts = self.coordinates(nb_samples)
        n = nb_samples + 1
        upper = pts[:n][::-1]
        lower = pts[n - 1:]
        # near a cambered leading edge x is not monotonic, so sort before interpolating
        upper = upper[np.argsort(upper[:, 0], kind="stable")]
        lower = lower[np.argsort(lower[:, 0], kind="stable")]
        xs = np.linspace(0.0, 1.0, 801)
        yu = np.interp(xs, upper[:, 0], upper[:, 1])
        yl = np.interp(xs, lower[:, 0], lower[:, 1])
        return float(np.max(yu - yl))

    def max_camber(self, nb_samples: int = 2001) -> tuple[float, float]:
        """Height of the mean line's highest point (fraction of chord) and where it is.
        For a four digit section that is M/100 at P/10; for a five digit one it comes from
        the benchmark's own mean line, so the two families share one description."""
        xs = np.linspace(0.0, 1.0, nb_samples)
        y, _ = camber_line(list(self.digits[:-1]), xs)
        i = int(np.argmax(y))
        return float(y[i]), float(xs[i])
