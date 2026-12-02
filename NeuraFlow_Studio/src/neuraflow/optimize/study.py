"""The optimisation loop: propose designs in batches, evaluate them, keep a shortlist for CFD.

The evaluator is injected (a function from a list of design dicts to a list of
result dicts), so the same loop runs against the real surrogate on Modal, against
a stub in tests, or against CFD for a small study.

Search parameters
    four digit sections:  M (camber, %), P (camber position, tenths), XX (thickness, %)
    five digit sections:  L (design lift x 3/20), P (camber position x 1/20), XX
    flow, when a range:    aoa (degrees), reynolds
Objectives
    max_ld        maximise lift to drag
    max_cl        maximise lift
    min_cd        minimise drag
    max_ld_max_cl two objectives, Pareto set
Constraints are SearchSpace.constraints; thickness is checked on the geometry before
any evaluation is spent on the design.

Robust modes (StudySpec.robust, with a calibrator, see neuraflow.surrogate.calibration)
    none          the surrogate's own numbers (the calibrated ones are still recorded)
    corrected     bias corrected Cl, Cd and L/D
    lcb           the pessimistic side of each conformal bound: a maximised objective
                  uses its lower bound, a minimised one its upper bound, and a
                  constraint must hold at its pessimistic bound
    chance        the objective as predicted, constraints at their pessimistic bound
                  (chance constraints: a requirement is met with the bound's confidence)
    calibrated    the objective on calibrated values, constraints at their pessimistic
                  bound (the recommended default, ADR 0007)

Which to use is an evidence question (docs/results/2026-10-02_calibration_and_studies.md).
On random benchmark designs the raw and corrected values rank equally well (Spearman 0.94
and 0.93) and the lower bound ranks worse (0.90). On designs an optimiser picked, the
calibrated ranking was as good or much better: in one study the surrogate's ranking of the
verified designs was exactly backwards. CFD still picks the winner from the shortlist.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from neuraflow.geometry.design_space import Design, SearchSpace

OBJECTIVES = {
    "max_ld": (("ld", "maximize"),),
    "max_cl": (("cl", "maximize"),),
    "min_cd": (("cd", "minimize"),),
    "max_ld_max_cl": (("ld", "maximize"), ("cl", "maximize")),
}
ROBUST_MODES = ("none", "corrected", "lcb", "chance", "calibrated")


@dataclass
class StudySpec:
    name: str
    space: SearchSpace
    objective: str = "max_ld"
    n_initial: int = 16
    batch_size: int = 8
    max_evaluations: int = 96
    shortlist_size: int = 5
    diversity: float = 0.05            # minimum normalised distance between shortlisted designs
    patience_batches: int = 3          # stop when the best improved by < 0.5 % over this many batches
    require_mesh_ok: bool = True       # keep designs whose benchmark mesh fails checkMesh off the shortlist
    seed: int = 0
    robust: str = "none"               # none, corrected or lcb (see the module notes)
    calibrator: str | None = None      # calibrator artefact, for example transolver-noslip-v1.cal-v1

    def validate(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {list(OBJECTIVES)}")
        if self.robust not in ROBUST_MODES:
            raise ValueError(f"robust must be one of {ROBUST_MODES}")
        if self.robust != "none" and not self.calibrator:
            raise ValueError("robust modes need a calibrator")
        self.space.validate()
        if not (1 <= self.batch_size <= 16):
            raise ValueError("batch_size must be between 1 and 16")
        if self.max_evaluations < self.n_initial:
            raise ValueError("max_evaluations must be at least n_initial")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["space"] = self.space.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StudySpec":
        d = dict(d)
        d["space"] = SearchSpace.from_dict(d["space"])
        s = cls(**d)
        s.validate()
        return s


@dataclass
class TrialRecord:
    number: int
    params: dict
    design: dict
    status: str                       # complete, infeasible_geometry, failed
    values: list | None = None
    cl: float | None = None
    cd: float | None = None
    ld: float | None = None
    thickness: float | None = None
    violation: float = 0.0
    in_distribution: bool | None = None
    mesh_ok: bool | None = None
    error: str | None = None
    result: dict | None = None
    uq: dict | None = None            # calibrated values and conformal bounds, when calibrated

    @property
    def feasible(self) -> bool:
        return self.status == "complete" and self.violation == 0.0


@dataclass
class StudyResult:
    spec: dict
    trials: list[TrialRecord] = field(default_factory=list)
    best: list[int] = field(default_factory=list)          # trial numbers, Pareto set if two objectives
    shortlist: list[int] = field(default_factory=list)
    history: list[float] = field(default_factory=list)     # best feasible value after each evaluation
    stopped_because: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# --------------------------------------------------------------------------- parameters
def parameter_ranges(space: SearchSpace) -> dict[str, tuple[float, float]]:
    """The free parameters of a search space and their ranges (fixed ones are left out)."""
    if space.family == 4:
        ranges = {"M": space.m, "P": space.p4, "XX": space.xx}
    else:
        ranges = {"L": space.l, "P": space.p5, "XX": space.xx}
    ranges["aoa"] = space.aoa
    ranges["reynolds"] = space.reynolds
    return {k: (float(lo), float(hi)) for k, (lo, hi) in ranges.items() if hi > lo}


def fixed_values(space: SearchSpace) -> dict[str, float]:
    if space.family == 4:
        allv = {"M": space.m, "P": space.p4, "XX": space.xx}
    else:
        allv = {"L": space.l, "P": space.p5, "XX": space.xx}
    allv["aoa"] = space.aoa
    allv["reynolds"] = space.reynolds
    return {k: float(lo) for k, (lo, hi) in allv.items() if hi <= lo}


def params_to_design(space: SearchSpace, params: dict) -> Design:
    v = {**fixed_values(space), **params}
    if space.family == 4:
        digits = (v["M"], v["P"], v["XX"])
    else:
        digits = (v["L"], v["P"], float(space.q_values[0]), v["XX"])
    return Design.make(digits, v["reynolds"], v["aoa"])


def normalised(params: dict, ranges: dict) -> list[float]:
    return [(params[k] - lo) / (hi - lo) for k, (lo, hi) in ranges.items()]


def sobol_points(ranges: dict, n: int, seed: int) -> list[dict]:
    from scipy.stats import qmc
    keys = list(ranges)
    sampler = qmc.Sobol(d=len(keys), scramble=True, seed=seed)
    m = math.ceil(math.log2(max(n, 2)))
    pts = sampler.random_base2(m)[:n]
    lo = [ranges[k][0] for k in keys]
    hi = [ranges[k][1] for k in keys]
    pts = qmc.scale(pts, lo, hi)
    return [{k: float(round(p[i], 3)) for i, k in enumerate(keys)} for p in pts]


# --------------------------------------------------------------------------- the loop
class StudyRunner:
    def __init__(self, spec: StudySpec, evaluate_batch: Callable[[list[dict]], list],
                 on_progress: Callable[[StudyResult], None] | None = None, storage: str | None = None,
                 calibrator=None):
        spec.validate()
        self.spec = spec
        self.evaluate_batch = evaluate_batch
        self.on_progress = on_progress
        self.storage = storage
        self.ranges = parameter_ranges(spec.space)
        self.objectives = OBJECTIVES[spec.objective]
        if calibrator is None and spec.calibrator:
            from neuraflow.surrogate.calibration import load
            calibrator = load(spec.calibrator)
        self.calibrator = calibrator

    # ---------------------------------------------------------------- helpers
    def _value(self, rec: TrialRecord, quantity: str, side: str, role: str = "objective") -> float | None:
        """The number the study acts on. side is 'lo' where larger is better (a maximised
        objective, a minimum constraint) and 'hi' where smaller is better; role is
        'objective' or 'constraint'."""
        if quantity == "thickness":
            return rec.thickness
        mode = self.spec.robust
        if mode == "chance":
            mode = "lcb" if role == "constraint" else "none"
        elif mode == "calibrated":
            mode = "lcb" if role == "constraint" else "corrected"
        if mode == "none" or rec.uq is None:
            return getattr(rec, quantity)
        if mode == "corrected":
            return rec.uq[quantity]
        return rec.uq[f"{quantity}_{side}"]

    def _violation(self, rec: TrialRecord) -> float:
        total = 0.0
        for c in self.spec.space.constraints:
            value = self._value(rec, c.quantity, "lo" if c.kind == "min" else "hi", role="constraint")
            if value is None or (isinstance(value, float) and math.isnan(value)):
                total += 1.0
            else:
                total += c.violation(value)
        return total

    def _geometry_violation(self, thickness: float) -> float:
        return sum(c.violation(thickness) for c in self.spec.space.constraints if c.quantity == "thickness")

    def _objective_values(self, rec: TrialRecord) -> list[float]:
        return [self._value(rec, k, "lo" if d == "maximize" else "hi") for k, d in self.objectives]

    def _scalar(self, rec: TrialRecord) -> float:
        v = self._objective_values(rec)[0]
        return v if self.objectives[0][1] == "maximize" else -v

    def _make_sampler(self):
        import optuna
        constraints = lambda t: t.user_attrs.get("constraints", (1.0,))  # noqa: E731
        if len(self.objectives) == 1:
            return optuna.samplers.TPESampler(seed=self.spec.seed, constraints_func=constraints,
                                              n_startup_trials=0, multivariate=True)
        return optuna.samplers.NSGAIISampler(seed=self.spec.seed, constraints_func=constraints,
                                             population_size=max(8, self.spec.batch_size))

    # ---------------------------------------------------------------- run
    def run(self) -> StudyResult:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        t0 = time.perf_counter()
        directions = [d for _, d in self.objectives]
        study = optuna.create_study(study_name=self.spec.name, directions=directions,
                                    sampler=self._make_sampler(), storage=self.storage,
                                    load_if_exists=True)
        dists = {k: optuna.distributions.FloatDistribution(lo, hi) for k, (lo, hi) in self.ranges.items()}
        for p in sobol_points(self.ranges, self.spec.n_initial, self.spec.seed):
            study.enqueue_trial(p)

        result = StudyResult(spec=self.spec.to_dict())
        best_so_far, stale, batch_no = None, 0, 0
        while len(result.trials) < self.spec.max_evaluations:
            n = min(self.spec.batch_size, self.spec.max_evaluations - len(result.trials))
            asked, records, to_eval = [], [], []
            for _ in range(n):
                trial = study.ask(dists)
                params = {k: float(round(trial.params[k], 3)) for k in self.ranges}
                design = params_to_design(self.spec.space, params)
                rec = TrialRecord(number=trial.number, params=params, design=design.to_dict(),
                                  status="pending", thickness=design.section.max_thickness())
                asked.append(trial)
                records.append(rec)
                if self._geometry_violation(rec.thickness) > 0:
                    rec.status = "infeasible_geometry"      # no evaluation spent
                else:
                    to_eval.append(rec)

            outcomes = self.evaluate_batch([r.design for r in to_eval]) if to_eval else []
            for rec, out in zip(to_eval, outcomes):
                if isinstance(out, Exception) or (isinstance(out, dict) and out.get("error")):
                    rec.status, rec.error = "failed", str(out if isinstance(out, Exception) else out["error"])
                    continue
                rec.status = "complete"
                rec.cl, rec.cd, rec.ld = float(out["cl"]), float(out["cd"]), float(out["ld"])
                if self.calibrator is not None:
                    rec.uq = self.calibrator.apply(rec.cl, rec.cd, rec.design["aoa_deg"], rec.thickness,
                                                   rec.design["reynolds"], digits=rec.design["digits"])
                rec.in_distribution = bool(out.get("flags", {}).get("in_distribution", True))
                if "mesh_ok" in out.get("flags", {}):
                    rec.mesh_ok = bool(out["flags"]["mesh_ok"])
                rec.result = {k: out[k] for k in ("name", "timings", "seconds", "forward_ms", "flags") if k in out}

            for trial, rec in zip(asked, records):
                if rec.status == "failed":
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    result.trials.append(rec)
                    continue
                if rec.status == "infeasible_geometry":
                    rec.violation = self._geometry_violation(rec.thickness)
                    # tell the sampler the design is infeasible, with a neutral value
                    trial.set_user_attr("constraints", (rec.violation,))
                    worst = [0.0 if d == "maximize" else 1.0 for d in directions]
                    study.tell(trial, worst)
                    result.trials.append(rec)
                    continue
                rec.violation = self._violation(rec)
                trial.set_user_attr("constraints", (rec.violation,))
                rec.values = self._objective_values(rec)
                study.tell(trial, rec.values)
                result.trials.append(rec)
            batch_no += 1

            # progress and stopping
            feas = [r for r in result.trials if r.feasible]
            if len(self.objectives) == 1 and feas:
                best = max(self._scalar(r) for r in feas)
                result.history.extend([best] * len(records))
                if best_so_far is None or best > best_so_far + 0.005 * abs(best_so_far):
                    best_so_far, stale = best, 0
                elif len(result.trials) > self.spec.n_initial:
                    stale += 1
                if stale >= self.spec.patience_batches:
                    result.stopped_because = f"no improvement over {stale} batches"
                    break
            if self.on_progress:
                self.on_progress(result)
        if not result.stopped_because:
            result.stopped_because = "evaluation budget reached"

        result.best = self._best(result)
        result.shortlist = self._shortlist(result)
        result.seconds = time.perf_counter() - t0
        return result

    # ---------------------------------------------------------------- selection
    def _best(self, result: StudyResult) -> list[int]:
        feas = [r for r in result.trials if r.feasible]
        if not feas:
            return []
        if len(self.objectives) == 1:
            return [max(feas, key=self._scalar).number]
        # Pareto set for two maximised objectives
        pts = [(r.number, r.values) for r in feas]
        front = []
        for n, v in pts:
            dominated = any(all(o >= s for o, s in zip(w, v)) and any(o > s for o, s in zip(w, v))
                            for m, w in pts if m != n)
            if not dominated:
                front.append(n)
        return front

    def _shortlist(self, result: StudyResult) -> list[int]:
        """Top feasible designs, at least spec.diversity apart in normalised parameter space."""
        feas = [r for r in result.trials if r.feasible and r.in_distribution is not False
                and not (self.spec.require_mesh_ok and r.mesh_ok is False)]
        if len(self.objectives) == 1:
            ranked = sorted(feas, key=self._scalar, reverse=True)
        else:
            front = set(result.best)
            ranked = sorted(feas, key=lambda r: (r.number not in front, -r.values[0]))
        chosen: list[TrialRecord] = []
        for r in ranked:
            x = normalised(r.params, self.ranges) if self.ranges else []
            if all(math.dist(x, normalised(c.params, self.ranges)) >= self.spec.diversity for c in chosen):
                chosen.append(r)
            if len(chosen) >= self.spec.shortlist_size:
                break
        return [c.number for c in chosen]
