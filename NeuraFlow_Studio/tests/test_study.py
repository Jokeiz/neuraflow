import math

import pytest

optuna = pytest.importorskip("optuna")

from neuraflow.geometry.design_space import Constraint, SearchSpace  # noqa: E402
from neuraflow.optimize.study import (  # noqa: E402
    StudyRunner,
    StudySpec,
    normalised,
    parameter_ranges,
    params_to_design,
)


def toy_aero(design: dict) -> dict:
    """A smooth stand in for the surrogate: thin aerofoil lift plus a drag polar."""
    m, p, xx = design["digits"][:3]
    a = math.radians(design["aoa_deg"])
    cl = 2 * math.pi * (a + 0.9 * m / 100 * (1 + 0.1 * (p - 4)))
    cd = 0.0055 + 0.012 * (xx / 100) ** 2 * 10 + 0.009 * (cl - 0.6) ** 2
    return {"cl": cl, "cd": cd, "ld": cl / cd, "flags": {"in_distribution": True}, "name": "toy"}


def batch(designs):
    return [toy_aero(d) for d in designs]


def space(**kw):
    base = dict(family=4, m=(0.0, 6.0), p4=(2.0, 6.0), xx=(8.0, 18.0), reynolds=(3e6, 3e6), aoa=(0.0, 8.0),
                constraints=[Constraint("thickness", "min", 0.12)])
    base.update(kw)
    return SearchSpace(**base)


def test_parameter_ranges_skip_fixed():
    r = parameter_ranges(space())
    assert set(r) == {"M", "P", "XX", "aoa"}
    d = params_to_design(space(), {"M": 2, "P": 4, "XX": 12, "aoa": 3})
    assert d.section.digits == (2.0, 4.0, 12.0) and d.flow.reynolds == pytest.approx(3e6, rel=1e-4)


def test_study_finds_feasible_optimum_and_respects_thickness():
    spec = StudySpec(name="t1", space=space(), objective="max_ld", n_initial=16, batch_size=8,
                     max_evaluations=80, patience_batches=10, seed=1)
    res = StudyRunner(spec, batch).run()
    assert res.best, "no feasible design found"
    best = next(t for t in res.trials if t.number == res.best[0])
    assert best.thickness >= 0.12 - 1e-9
    # every evaluated design passed the geometric check before evaluation
    assert all(t.thickness >= 0.12 - 1e-9 for t in res.trials if t.status == "complete")
    # better than the best of the space filling start
    start = [t.ld for t in res.trials[:16] if t.feasible]
    assert best.ld >= max(start)
    # the best feasible history never decreases
    assert all(b >= a for a, b in zip(res.history, res.history[1:]))


def test_shortlist_is_diverse_and_sized():
    spec = StudySpec(name="t2", space=space(), n_initial=16, batch_size=8, max_evaluations=64,
                     shortlist_size=5, diversity=0.1, patience_batches=10, seed=2)
    runner = StudyRunner(spec, batch)
    res = runner.run()
    assert 1 <= len(res.shortlist) <= 5
    pts = [normalised(next(t for t in res.trials if t.number == n).params, runner.ranges) for n in res.shortlist]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            assert math.dist(pts[i], pts[j]) >= 0.1


class StubCalibrator:
    """Drag uncertainty that grows with incidence, as the real surrogate's grows with lift."""

    name = "stub"

    def apply(self, cl, cd, aoa, thickness, reynolds, digits=None):
        spread = 1.0 + 0.25 * max(0.0, aoa - 4.0)
        return {"cl": cl, "cd": cd, "ld": cl / cd, "cl_lo": cl - 0.02, "cl_hi": cl + 0.02,
                "cd_lo": cd / spread, "cd_hi": cd * spread, "ld_lo": (cl - 0.02) / (cd * spread),
                "ld_hi": (cl + 0.02) * spread / cd, "calibrator": "stub"}


def test_lcb_mode_stays_out_of_the_unreliable_region():
    common = dict(space=space(), objective="max_ld", n_initial=16, batch_size=8, max_evaluations=80,
                  patience_batches=10, seed=4)
    naive = StudyRunner(StudySpec(name="n", **common), batch, calibrator=StubCalibrator()).run()
    robust = StudyRunner(StudySpec(name="r", robust="lcb", calibrator="stub", **common), batch,
                         calibrator=StubCalibrator()).run()
    b_n = next(t for t in naive.trials if t.number == naive.best[0])
    b_r = next(t for t in robust.trials if t.number == robust.best[0])
    assert b_n.uq is not None and b_n.values[0] == pytest.approx(b_n.ld)    # recorded, not acted on
    assert b_r.values[0] == pytest.approx(b_r.uq["ld_lo"])                  # acted on
    assert b_r.design["aoa_deg"] < b_n.design["aoa_deg"]
    assert b_r.uq["ld_lo"] > b_n.uq["ld_lo"]


def test_chance_mode_meets_the_requirement_at_its_lower_bound():
    sp = space(constraints=[Constraint("thickness", "min", 0.12), Constraint("cl", "min", 0.8)])
    common = dict(space=sp, objective="min_cd", n_initial=16, batch_size=8, max_evaluations=96,
                  patience_batches=12, seed=5)
    naive = StudyRunner(StudySpec(name="n", **common), batch, calibrator=StubCalibrator()).run()
    chance = StudyRunner(StudySpec(name="c", robust="chance", calibrator="stub", **common), batch,
                         calibrator=StubCalibrator()).run()
    b_n = next(t for t in naive.trials if t.number == naive.best[0])
    b_c = next(t for t in chance.trials if t.number == chance.best[0])
    assert b_n.cl >= 0.8 and b_n.uq["cl_lo"] < 0.8          # naive sits on the boundary
    assert b_c.uq["cl_lo"] >= 0.8 and b_c.cl >= 0.82        # chance keeps the margin
    assert b_c.values[0] == pytest.approx(b_c.cd)           # objective still the prediction
    assert b_c.cd > b_n.cd                                  # and the margin costs some drag


class ShiftCalibrator(StubCalibrator):
    """Says the surrogate under predicts drag for strongly cambered sections."""

    def apply(self, cl, cd, aoa, thickness, reynolds, digits=None):
        out = super().apply(cl, cd, aoa, thickness, reynolds, digits)
        f = 1.0 + 0.1 * digits[0]
        out.update(cd=cd * f, ld=cl / (cd * f))
        return out


def test_calibrated_mode_ranks_by_the_corrected_value():
    sp = space(constraints=[Constraint("thickness", "min", 0.12), Constraint("cl", "min", 0.8)])
    common = dict(space=sp, objective="min_cd", n_initial=16, batch_size=8, max_evaluations=64,
                  patience_batches=12, seed=6)
    raw = StudyRunner(StudySpec(name="r", robust="chance", calibrator="s", **common), batch,
                      calibrator=ShiftCalibrator()).run()
    cal = StudyRunner(StudySpec(name="c", robust="calibrated", calibrator="s", **common), batch,
                      calibrator=ShiftCalibrator()).run()
    b_r = next(t for t in raw.trials if t.number == raw.best[0])
    b_c = next(t for t in cal.trials if t.number == cal.best[0])
    assert b_c.values[0] == pytest.approx(b_c.uq["cd"]) and b_c.uq["cl_lo"] >= 0.8
    # the toy surrogate cannot tell camber from incidence; the calibrator can, and the
    # calibrated study gets its lift from incidence instead
    assert b_c.design["digits"][0] < 1.5
    assert b_c.uq["cd"] <= b_r.uq["cd"] + 1e-12


def test_robust_mode_needs_a_calibrator():
    with pytest.raises(ValueError):
        StudySpec(name="x", space=space(), robust="lcb").validate()


def test_failures_are_recorded_not_fatal():
    def flaky(designs):
        return [RuntimeError("mesh rejected") if i % 3 == 0 else toy_aero(d) for i, d in enumerate(designs)]
    spec = StudySpec(name="t3", space=space(), n_initial=8, batch_size=8, max_evaluations=24, seed=3)
    res = StudyRunner(spec, flaky).run()
    assert any(t.status == "failed" for t in res.trials)
    assert res.best


def test_two_objectives_give_a_pareto_set():
    spec = StudySpec(name="t4", space=space(), objective="max_ld_max_cl", n_initial=16, batch_size=8,
                     max_evaluations=48, seed=4)
    res = StudyRunner(spec, batch).run()
    front = [t for t in res.trials if t.number in res.best]
    assert len(front) >= 2
    for a in front:
        for b in front:
            if a is not b:
                assert not (b.ld >= a.ld and b.cl >= a.cl and (b.ld > a.ld or b.cl > a.cl))


def test_spec_round_trip_and_validation():
    spec = StudySpec(name="t5", space=space())
    again = StudySpec.from_dict(spec.to_dict())
    assert again.space.constraints[0].bound == 0.12
    with pytest.raises(ValueError):
        StudySpec(name="bad", space=space(), objective="max_everything").validate()


def test_shortlist_skips_designs_whose_mesh_fails_checks():
    def with_mesh_flags(designs):
        out = []
        for d in designs:
            r = toy_aero(d)
            r["flags"]["mesh_ok"] = d["digits"][0] < 4.0          # pretend high camber meshes fail
            out.append(r)
        return out
    spec = StudySpec(name="t6", space=space(), n_initial=16, batch_size=8, max_evaluations=48, seed=6)
    res = StudyRunner(spec, with_mesh_flags).run()
    picked = [t for t in res.trials if t.number in res.shortlist]
    assert picked and all(t.mesh_ok for t in picked)
    spec2 = StudySpec(name="t7", space=space(), n_initial=16, batch_size=8, max_evaluations=48, seed=6,
                      require_mesh_ok=False)
    res2 = StudyRunner(spec2, with_mesh_flags).run()
    # without the mesh filter the top of the shortlist is simply the best design
    assert res2.shortlist[0] == res2.best[0]
    best2 = next(t for t in res2.trials if t.number == res2.best[0])
    if best2.mesh_ok is False:          # the toy optimum has high camber, so the filter must bite
        assert res.shortlist[0] != res.best[0]


def test_a_study_run_in_the_web_app_can_be_verified():
    """The web app's New study page exports the Python result format (web/studio/lib/study.js), so
    studio_app.py::verify_trials and the report treat it like any other study. Fixture written by
    running lib/study.js in node on a five digit study."""
    import json
    from pathlib import Path

    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.geometry.design_space import Design
    from neuraflow.optimize.study import StudySpec
    from neuraflow.verification.report import recommendation, study_report_md, verification_row

    d = json.loads((Path(__file__).parent / "data" / "browser_study.json").read_text())
    spec = StudySpec.from_dict(d["spec"])
    assert spec.robust == "calibrated" and spec.space.family == 5
    by = {t["number"]: t for t in d["trials"]}
    t = by[d["shortlist"][0]]
    des = Design.from_dict(t["design"])
    assert AirfoilCase(des.section, des.flow).name.startswith("airFoil2D_SST_")
    assert t["uq"]["cl_lo"] >= 0.9 and t["values"][0] == t["cd"]
    cfd = {"name": "x", "converged": True, "cl": t["cl"], "cd": t["cd"] * 1.01, "ld": t["cl"] / (t["cd"] * 1.01),
           "mesh": {"mesh_ok": True}, "wall_seconds": 1500.0}
    d["verifications"] = [verification_row(t, cfd)]
    d["recommendation"] = recommendation(d["verifications"], d["spec"])
    assert d["recommendation"]["trial"] == t["number"]
    assert study_report_md(d).startswith("# Study ")
