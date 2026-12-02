"""Design spaces: what the optimiser is allowed to vary, and how far the surrogate can be trusted.

The training distribution of the surrogate is the AirfRANS design space
(Bonnet et al. 2022, Table 1, and Extrality/NACA_simulation dataset_generator.py):

    four digit   M  in [0, 7]   P in {0} or [1.5, 7]   XX in [5, 20]
    five digit   L  in [0, 4]   P in [3, 8]   Q in {0, 1}   XX in [5, 20]
    flow         Reynolds in [2e6, 6e6], angle of attack in [-5, 15] degrees

A design outside these bounds can still be meshed and solved, but the surrogate
is then extrapolating. The platform never hides that: every evaluation carries
an in_distribution flag.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Literal

from neuraflow.geometry.naca import NacaSection
from neuraflow.physics import FlowCondition

FOUR_DIGIT_BOUNDS = {"M": (0.0, 7.0), "P": (1.5, 7.0), "XX": (5.0, 20.0)}
FIVE_DIGIT_BOUNDS = {"L": (0.0, 4.0), "P": (3.0, 8.0), "XX": (5.0, 20.0)}
REYNOLDS_BOUNDS = (2.0e6, 6.0e6)
AOA_BOUNDS = (-5.0, 15.0)


@dataclass(frozen=True)
class Design:
    """One candidate: a section at a flow condition."""

    section: NacaSection
    flow: FlowCondition

    @classmethod
    def make(cls, digits, reynolds: float, aoa_deg: float) -> "Design":
        return cls(NacaSection.parse(digits), FlowCondition.from_reynolds(reynolds, aoa_deg))

    def to_dict(self) -> dict:
        return {"digits": list(self.section.digits), "inlet_speed": self.flow.inlet_speed,
                "aoa_deg": self.flow.aoa_deg, "reynolds": self.flow.reynolds,
                "label": self.section.label()}

    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        if "inlet_speed" in d:
            flow = FlowCondition(float(d["inlet_speed"]), float(d["aoa_deg"]))
        else:
            flow = FlowCondition.from_reynolds(float(d["reynolds"]), float(d["aoa_deg"]))
        return cls(NacaSection.parse(d["digits"]), flow)


def section_in_distribution(section: NacaSection, tol: float = 1e-9) -> bool:
    d = section.digits
    if section.family == 4:
        m, p, xx = d
        lo, hi = FOUR_DIGIT_BOUNDS["M"]
        if not (lo - tol <= m <= hi + tol):
            return False
        if not (p == 0 or FOUR_DIGIT_BOUNDS["P"][0] - tol <= p <= FOUR_DIGIT_BOUNDS["P"][1] + tol):
            return False
        return FOUR_DIGIT_BOUNDS["XX"][0] - tol <= xx <= FOUR_DIGIT_BOUNDS["XX"][1] + tol
    l, p, q, xx = d
    return (FIVE_DIGIT_BOUNDS["L"][0] - tol <= l <= FIVE_DIGIT_BOUNDS["L"][1] + tol
            and FIVE_DIGIT_BOUNDS["P"][0] - tol <= p <= FIVE_DIGIT_BOUNDS["P"][1] + tol
            and q in (0.0, 1.0)
            and FIVE_DIGIT_BOUNDS["XX"][0] - tol <= xx <= FIVE_DIGIT_BOUNDS["XX"][1] + tol)


def design_in_distribution(design: Design) -> bool:
    re_ok = REYNOLDS_BOUNDS[0] * 0.995 <= design.flow.reynolds <= REYNOLDS_BOUNDS[1] * 1.005
    aoa_ok = AOA_BOUNDS[0] <= design.flow.aoa_deg <= AOA_BOUNDS[1]
    return re_ok and aoa_ok and section_in_distribution(design.section)


@dataclass
class Constraint:
    """A requirement on the evaluated design. kind 'min' means value >= bound."""

    quantity: Literal["thickness", "cl", "cd", "ld"]
    kind: Literal["min", "max"]
    bound: float

    def satisfied(self, value: float) -> bool:
        return value >= self.bound if self.kind == "min" else value <= self.bound

    def violation(self, value: float) -> float:
        """Positive when violated, zero when satisfied (Optuna's constraint convention)."""
        return max(0.0, self.bound - value) if self.kind == "min" else max(0.0, value - self.bound)


@dataclass
class SearchSpace:
    """The region an optimisation study explores. Bounds default to the full
    AirfRANS space; a study normally narrows them. Flow can be fixed (a design
    point, the usual engineering case) or searched."""

    family: Literal[4, 5] = 4
    m: tuple[float, float] = FOUR_DIGIT_BOUNDS["M"]
    p4: tuple[float, float] = FOUR_DIGIT_BOUNDS["P"]
    l: tuple[float, float] = FIVE_DIGIT_BOUNDS["L"]
    p5: tuple[float, float] = FIVE_DIGIT_BOUNDS["P"]
    # In the benchmark's generator Q = 1 draws the same section as Q = 0 (see tests), so
    # searching over Q would only produce duplicate designs.
    q_values: tuple[int, ...] = (0,)
    xx: tuple[float, float] = FOUR_DIGIT_BOUNDS["XX"]
    reynolds: tuple[float, float] = (3.0e6, 3.0e6)
    aoa: tuple[float, float] = (4.0, 4.0)
    constraints: list[Constraint] = field(default_factory=list)

    def validate(self) -> None:
        def check(name, rng, bounds):
            lo, hi = rng
            if lo > hi:
                raise ValueError(f"{name}: lower bound {lo} is above upper bound {hi}")
            if lo < bounds[0] - 1e-9 or hi > bounds[1] + 1e-9:
                raise ValueError(f"{name}: {rng} leaves the trained range {bounds}")
        check("thickness XX", self.xx, FOUR_DIGIT_BOUNDS["XX"])
        check("Reynolds", self.reynolds, REYNOLDS_BOUNDS)
        check("angle of attack", self.aoa, AOA_BOUNDS)
        if self.family == 4:
            check("camber M", self.m, FOUR_DIGIT_BOUNDS["M"])
            check("camber position P", self.p4, FOUR_DIGIT_BOUNDS["P"])
        else:
            check("design lift L", self.l, FIVE_DIGIT_BOUNDS["L"])
            check("camber position P", self.p5, FIVE_DIGIT_BOUNDS["P"])
            if not set(self.q_values) <= {0, 1}:
                raise ValueError("Q must be 0 or 1")

    def sample(self, rng: random.Random) -> Design:
        """Uniform sample, used for space filling designs and tests."""
        u = lambda r: r[0] if r[0] == r[1] else rng.uniform(*r)  # noqa: E731
        if self.family == 4:
            digits = (u(self.m), u(self.p4), u(self.xx))
        else:
            digits = (u(self.l), u(self.p5), float(rng.choice(self.q_values)), u(self.xx))
        return Design.make(digits, u(self.reynolds), u(self.aoa))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["constraints"] = [asdict(c) for c in self.constraints]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SearchSpace":
        d = dict(d)
        cons = [Constraint(**c) for c in d.pop("constraints", [])]
        for k in ("m", "p4", "l", "p5", "xx", "reynolds", "aoa"):
            if k in d:
                d[k] = tuple(d[k])
        if "q_values" in d:
            d["q_values"] = tuple(int(v) for v in d["q_values"])
        s = cls(**d, constraints=cons)
        s.validate()
        return s


def lift_to_drag(cl: float, cd: float) -> float:
    return cl / cd if cd > 0 and math.isfinite(cd) else float("nan")
