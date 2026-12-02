"""Calibrated surrogate predictions: bias correction and conformal bounds.

The no slip Transolver predicts lift well, but its drag error grows with lift. Across
the 200 AirfRANS test cases the true drag is on average about a quarter above the
prediction when the predicted Cl is 1.4 or more, and up to twice it near stall. An
optimiser that maximises predicted L/D drifts into exactly that region (study
maxLD_Re3e6_t12_cl05: predicted L/D 107, CFD 77).

Two residual models correct the bias and say how far a prediction can be trusted:

    r_cd = log(Cd_true / Cd_pred)          r_cl = Cl_true - Cl_pred

each a Gaussian process over x = (Cl_pred, angle of attack, thickness, log10 Re, height
and position of the mean line's highest point). The shape terms matter: without them a
12 percent section at 8 degrees borrows its correction from 8 percent sections at the
same lift, which separate earlier. The GP mean corrects the prediction (for drag it is
fitted to residuals clipped at a factor of two, so a few separated flow cases do not
drag their neighbours along). Its predictive spread, rescaled by conformal quantiles of
out of fold normalised residuals (not clipped), gives one sided bounds with a finite
sample coverage guarantee for designs drawn like the calibration set:

    P(Cd_true <= Cd_hi) >= 1 - alpha,   P(Cl_true >= Cl_lo) >= 1 - alpha,
    so P(L/D_true >= Cl_lo / Cd_hi) >= 1 - 2 alpha   (union bound)

The guarantee is marginal, not conditional. Designs picked by an optimiser are not
drawn like the calibration set, which is why verified CFD results go back in as
calibration data (scripts/fit_calibrator.py --extra) and why the study reports check
the bounds against every verified design.

Prediction needs numpy only; fitting the hyperparameters (scikit-learn) lives in
scripts/fit_calibrator.py. A fitted calibrator is a small JSON artefact, versioned
next to the surrogate it belongs to.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

BASIC = ("cl_pred", "aoa_deg", "thickness", "log10_reynolds")
SHAPE = BASIC + ("max_camber", "camber_position")
ARTEFACTS = Path(__file__).resolve().parent / "artifacts"


def feature_row(cl_pred: float, aoa_deg: float, thickness: float, reynolds: float, digits=None,
                names=SHAPE) -> list[float]:
    v = {"cl_pred": cl_pred, "aoa_deg": aoa_deg, "thickness": thickness,
         "log10_reynolds": math.log10(float(reynolds))}
    if "max_camber" in names or "camber_position" in names:
        if digits is None:
            raise ValueError("this calibrator needs the section digits")
        from neuraflow.geometry.naca import NacaSection
        v["max_camber"], v["camber_position"] = NacaSection(tuple(digits)).max_camber()
    return [float(v[n]) for n in names]


def conformal_quantiles(scores, alpha: float) -> tuple[float, float]:
    """Lower and upper one sided split conformal quantiles at miscoverage alpha each:
    the floor((n+1) alpha)-th and ceil((n+1)(1 - alpha))-th smallest scores."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k_hi = math.ceil((n + 1) * (1 - alpha))
    k_lo = math.floor((n + 1) * alpha)
    if k_hi > n or k_lo < 1:
        raise ValueError(f"{n} calibration scores are too few for alpha {alpha}")
    return float(s[k_lo - 1]), float(s[k_hi - 1])


@dataclass
class GPResidual:
    """GP posterior for one residual, rebuilt from its training data and hyperparameters
    (the same model scikit-learn fits with C * RBF(ARD) + White and normalize_y)."""

    x_mean: list[float]
    x_scale: list[float]
    X: list[list[float]]            # raw feature rows
    y: list[float]                  # residuals the posterior is fitted to (clipped if clip is set)
    length_scales: list[float]      # in standardised feature units
    signal_var: float
    noise_var: float
    # conformal quantiles of the normalised residual, one pair per Mondrian group of
    # predicted lift (edges on Cl_pred), so high lift designs get their own coverage
    group_edges: list[float] = field(default_factory=list)
    q_lo: list[float] = field(default_factory=lambda: [0.0])
    q_hi: list[float] = field(default_factory=lambda: [0.0])
    alpha: float = 0.1
    clip: float | None = None       # |residual| cap used when fitting the mean, if any

    def __post_init__(self):
        self._mx, self._sx = np.asarray(self.x_mean, float), np.asarray(self.x_scale, float)
        self._X = (np.asarray(self.X, float) - self._mx) / self._sx
        y = np.asarray(self.y, float)
        self._ym, self._ys = float(y.mean()), float(y.std()) or 1.0
        K = self._k(self._X, self._X) + self.noise_var * np.eye(len(y))
        self._Kinv = np.linalg.inv(K)
        self._a = self._Kinv @ ((y - self._ym) / self._ys)

    def _k(self, A, B):
        ls = np.asarray(self.length_scales, float)
        d2 = (((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(-1)
        return self.signal_var * np.exp(-0.5 * d2)

    def predict(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """Mean and predictive standard deviation (noise included) of the residual."""
        Xq = (np.atleast_2d(np.asarray(rows, float)) - self._mx) / self._sx
        ks = self._k(Xq, self._X)
        mu = ks @ self._a
        var = self.signal_var + self.noise_var - np.einsum("ij,jk,ik->i", ks, self._Kinv, ks)
        return self._ym + self._ys * mu, self._ys * np.sqrt(np.maximum(var, 1e-12))

    def group(self, cl_pred: float) -> int:
        return int(np.searchsorted(np.asarray(self.group_edges, float), cl_pred, side="right"))

    def quantiles(self, cl_pred: float) -> tuple[float, float]:
        g = self.group(cl_pred)
        return self.q_lo[g], self.q_hi[g]

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items()}


@dataclass
class Calibrator:
    name: str                       # artefact name, for example transolver-noslip-v1.cal-v1
    model: str                      # the surrogate it calibrates
    cd: GPResidual                  # residual log(Cd_true / Cd_pred)
    cl: GPResidual                  # residual Cl_true - Cl_pred
    alpha: float = 0.1              # per side; the L/D bound holds with at least 1 - 2 alpha
    features: tuple = SHAPE
    data: dict = field(default_factory=dict)        # where the calibration cases came from
    validation: dict = field(default_factory=dict)  # held out coverage and error figures

    @property
    def ld_confidence(self) -> float:
        return 1 - 2 * self.alpha

    def apply(self, cl_pred: float, cd_pred: float, aoa_deg: float, thickness: float,
              reynolds: float, digits=None) -> dict:
        """Corrected values and one sided bounds for one screened design."""
        x = [feature_row(cl_pred, aoa_deg, thickness, reynolds, digits, self.features)]
        mcd, scd = (float(v[0]) for v in self.cd.predict(x))
        mcl, scl = (float(v[0]) for v in self.cl.predict(x))
        qd_lo, qd_hi = self.cd.quantiles(cl_pred)
        ql_lo, ql_hi = self.cl.quantiles(cl_pred)
        cd = cd_pred * math.exp(mcd)
        cd_lo = cd_pred * math.exp(mcd + qd_lo * scd)
        cd_hi = cd_pred * math.exp(mcd + qd_hi * scd)
        cl = cl_pred + mcl
        cl_lo, cl_hi = cl_pred + mcl + ql_lo * scl, cl_pred + mcl + ql_hi * scl
        # lower and upper L/D bounds that hold whenever both one sided bounds hold
        ld_lo = cl_lo / cd_hi if cl_lo >= 0 else cl_lo / cd_lo
        ld_hi = cl_hi / cd_lo if cl_hi >= 0 else cl_hi / cd_hi
        return {"cl": cl, "cd": cd, "ld": cl / cd, "cl_lo": cl_lo, "cl_hi": cl_hi, "cd_lo": cd_lo,
                "cd_hi": cd_hi, "ld_lo": ld_lo, "ld_hi": ld_hi, "sd_log_cd": scd, "sd_cl": scl,
                "group": self.cd.group(cl_pred), "confidence_each": 1 - self.alpha,
                "confidence_ld": self.ld_confidence, "calibrator": self.name}

    def to_dict(self) -> dict:
        return {"name": self.name, "model": self.model, "alpha": self.alpha, "features": list(self.features),
                "cd": self.cd.to_dict(), "cl": self.cl.to_dict(), "data": self.data,
                "validation": self.validation}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(name=d["name"], model=d["model"], alpha=d["alpha"], cd=GPResidual(**d["cd"]),
                   cl=GPResidual(**d["cl"]), features=tuple(d.get("features", BASIC)),
                   data=d.get("data", {}), validation=d.get("validation", {}))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))


def load(name_or_path: str) -> Calibrator:
    """By artefact name (looked up next to this module) or by path."""
    p = Path(name_or_path)
    if p.suffix != ".json":               # names contain dots (model.cal-v1), so test the suffix
        p = ARTEFACTS / f"{name_or_path}.json"
    return Calibrator.from_dict(json.loads(p.read_text()))


def load_for(name_or_path: str, model: str) -> Calibrator:
    """Load a calibrator and refuse it unless it belongs to the model that screens. A calibrator learns how one
    model's lift and drag differ from CFD, so another model's would correct errors the screening model does not
    make (a study spec written for v3 would otherwise run silently with v4, which screens since 16 November 2026)."""
    cal = load(name_or_path)
    if cal.model != model:
        raise ValueError(f"calibrator {cal.name} belongs to {cal.model}, but the screening model is {model}")
    return cal
