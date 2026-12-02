"""A coefficient emulator: lift and drag of a NACA section straight from its design parameters.

Every AirfRANS case is a NACA four or five digit section at one Reynolds number and one
incidence, and its lift and drag are smooth functions of those few numbers. A Gaussian process
over six of them (incidence, log10 Reynolds number, thickness, the height and position of the
mean line's highest point, and the family) trained on the benchmark's own coefficients predicts
them far better than integrating the field surrogate's flow (6 October 2026):

                                   field surrogate (v1)    emulator
    drag, 200 benchmark test cases   R² 0.37, median 18.5 %   R² 0.98, median 0.3 %
    drag, our 14 CFD verified        mean 16.8 %              mean 0.4 %
    lift to drag rank correlation    0.940                    0.999

It needs no mesh and answers in about a millisecond, so a study can screen thousands of designs
in seconds. What it cannot do: say anything outside the parametric family and the benchmark's
range of Reynolds number and incidence (flagged, never silently scored), or give flow fields.
Those remain the field surrogate's job, and CFD still verifies every recommended design.

Bounds: one sided conformal multipliers on out of fold normalised residuals, as for the
calibrator (calibration.py), so Cd <= cd_hi and Cl >= cl_lo each hold with probability 1 - alpha
for designs drawn like the training set.

Prediction needs numpy only; fitting lives in emulator_fit.py (scikit-learn).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FEATURES = ("aoa_deg", "log10_reynolds", "thickness", "max_camber", "camber_position", "four_digit")
ARTEFACTS = Path(__file__).resolve().parent / "artifacts"


def design_features(digits, aoa_deg: float, reynolds: float) -> list[float]:
    from neuraflow.geometry.naca import NacaSection
    sec = NacaSection(tuple(float(d) for d in digits))
    mc, mp = sec.max_camber()
    return [float(aoa_deg), math.log10(float(reynolds)), float(sec.thickness_ratio), float(mc), float(mp),
            float(len(digits) == 3)]


@dataclass
class GP:
    """Posterior of a Gaussian process with a Matern 5/2 kernel, one length scale per feature,
    and white noise, rebuilt from its training rows and hyperparameters (the model scikit-learn
    fits as ConstantKernel * Matern(nu=2.5) + WhiteKernel on standardised inputs and targets)."""

    x_mean: list[float]
    x_scale: list[float]
    X: list[list[float]]
    y: list[float]
    length_scales: list[float]
    signal_var: float
    noise_var: float

    def __post_init__(self):
        self._mx, self._sx = np.asarray(self.x_mean, float), np.asarray(self.x_scale, float)
        self._X = (np.asarray(self.X, float) - self._mx) / self._sx
        y = np.asarray(self.y, float)
        self._ym, self._ys = float(y.mean()), float(y.std()) or 1.0
        K = self._k(self._X, self._X) + self.noise_var * np.eye(len(y))
        L = np.linalg.cholesky(K)
        t = (y - self._ym) / self._ys
        try:                       # triangular solves keep the mean accurate when K is badly conditioned
            from scipy.linalg import solve_triangular
            self._a = solve_triangular(L.T, solve_triangular(L, t, lower=True), lower=False)
            self._Linv = solve_triangular(L, np.eye(len(y)), lower=True)
        except ImportError:
            self._Linv = np.linalg.inv(L)
            self._a = self._Linv.T @ (self._Linv @ t)

    def _k(self, A, B):
        ls = np.asarray(self.length_scales, float)
        r = np.sqrt((((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(-1))
        s5 = math.sqrt(5.0) * r
        return self.signal_var * (1.0 + s5 + s5 ** 2 / 3.0) * np.exp(-s5)

    def predict(self, rows):
        """Mean and predictive standard deviation, noise included, in target units."""
        Xq = (np.atleast_2d(np.asarray(rows, float)) - self._mx) / self._sx
        ks = self._k(Xq, self._X)
        v = self._Linv @ ks.T
        var = self.signal_var + self.noise_var - (v ** 2).sum(0)
        return self._ym + self._ys * (ks @ self._a), self._ys * np.sqrt(np.maximum(var, 1e-12))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CoefficientEmulator:
    name: str
    log_cd: GP                         # log of the drag coefficient
    cl: GP                             # lift coefficient
    alpha: float = 0.1
    q: dict = field(default_factory=dict)   # conformal multipliers: cd_lo, cd_hi, cl_lo, cl_hi
    box: dict = field(default_factory=dict)  # feature ranges of the training rows
    data: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    features: tuple = FEATURES

    def in_range(self, x: list[float], margin: float = 0.0) -> bool:
        for name, v in zip(self.features, x):
            lo, hi = self.box[name]
            pad = margin * (hi - lo)
            if not (lo - pad <= v <= hi + pad):
                return False
        return True

    def predict(self, digits, aoa_deg: float, reynolds: float) -> dict:
        x = design_features(digits, aoa_deg, reynolds)
        mcd, scd = (float(v[0]) for v in self.log_cd.predict([x]))
        mcl, scl = (float(v[0]) for v in self.cl.predict([x]))
        q = self.q
        cd, cd_lo, cd_hi = math.exp(mcd), math.exp(mcd + q["cd_lo"] * scd), math.exp(mcd + q["cd_hi"] * scd)
        cl_lo, cl_hi = mcl + q["cl_lo"] * scl, mcl + q["cl_hi"] * scl
        ld_lo = cl_lo / cd_hi if cl_lo >= 0 else cl_lo / cd_lo
        ld_hi = cl_hi / cd_lo if cl_hi >= 0 else cl_hi / cd_hi
        return {"cl": mcl, "cd": cd, "ld": mcl / cd, "cl_lo": cl_lo, "cl_hi": cl_hi, "cd_lo": cd_lo,
                "cd_hi": cd_hi, "ld_lo": ld_lo, "ld_hi": ld_hi, "sd_log_cd": scd, "sd_cl": scl,
                "in_range": self.in_range(x), "confidence_each": 1 - self.alpha, "confidence_ld": 1 - 2 * self.alpha}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["features"] = list(self.features)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CoefficientEmulator":
        return cls(name=d["name"], log_cd=GP(**d["log_cd"]), cl=GP(**d["cl"]), alpha=d.get("alpha", 0.1),
                   q=d["q"], box={k: tuple(v) for k, v in d["box"].items()}, data=d.get("data", {}),
                   validation=d.get("validation", {}), features=tuple(d.get("features", FEATURES)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))


def load(name_or_path: str) -> CoefficientEmulator:
    p = Path(name_or_path)
    if p.suffix != ".json":
        p = ARTEFACTS / f"{name_or_path}.json"
    return CoefficientEmulator.from_dict(json.loads(p.read_text()))


class EmulatorScreening:
    """The study runner's evaluator: a batch of design dicts in, results out, no mesh, no cloud."""

    def __init__(self, emulator: CoefficientEmulator):
        self.emulator = emulator

    def __call__(self, designs: list[dict]) -> list[dict]:
        out = []
        for d in designs:
            p = self.emulator.predict(d["digits"], d["aoa_deg"], d["reynolds"])
            out.append({"name": d.get("label"), "cl": p["cl"], "cd": p["cd"], "ld": p["ld"],
                        "flags": {"in_distribution": p["in_range"]}, "model": self.emulator.name})
        return out


class EmulatorBounds:
    """Supplies the runner's calibrated values and bounds (the calibrator interface)."""

    def __init__(self, emulator: CoefficientEmulator):
        self.emulator = emulator
        self.name = emulator.name

    def apply(self, cl_pred, cd_pred, aoa_deg, thickness, reynolds, digits=None) -> dict:
        p = self.emulator.predict(digits, aoa_deg, reynolds)
        p["calibrator"] = self.name
        return p
