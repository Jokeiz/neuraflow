"""What the deployed API runs outside its own process, as plain functions; services/api/modal_app.py gives each one
its machine.

run_study       a design study screened by the coefficient emulator: no mesh, no GPU, seconds
check_design    one design of its shortlist solved with OpenFOAM: 16 cores, about half an hour

Both take the payload the API stored with the job and return what the API stores: the numbers and what they cost.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import time
from pathlib import Path
from typing import Callable

from neuraflow.platform.costs import OperationProfile

EMULATOR = "airfrans-emulator-v3"
STUDY_CORES, STUDY_GIB = 2, 2
CHECK_CORES, CHECK_GIB = 16, 16
KEEP = ("number", "params", "design", "status", "cl", "cd", "ld", "thickness", "violation", "in_distribution", "error",
        "uq", "values")


def run_study(payload: dict) -> dict:
    from neuraflow.optimize.study import StudyRunner, StudySpec
    from neuraflow.surrogate.emulator import EmulatorBounds, EmulatorScreening, load

    t0 = time.perf_counter()
    if payload.get("screening") != "emulator":
        raise ValueError("this worker screens with the emulator only")
    emu = load(EMULATOR)
    spec = StudySpec.from_dict(payload["spec"])
    d = StudyRunner(spec, EmulatorScreening(emu), calibrator=EmulatorBounds(emu)).run().to_dict()
    d["trials"] = [{k: t.get(k) for k in KEEP} for t in d["trials"]]
    d["screening_model"] = emu.name
    d["cost_usd"] = round(OperationProfile(STUDY_CORES, STUDY_GIB, time.perf_counter() - t0).cost(), 4)
    return d


def check_design(payload: dict, root: str | Path, commit: Callable[[], None] = lambda: None,
                 solve: Callable[..., dict] | None = None) -> dict:
    """Solve payload["design"] and keep the result under root/<case name>. The case name holds every number of the
    design, so a design that was solved before, in any study, is answered from its stored result at no cost."""
    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.geometry.design_space import Design

    t0 = time.perf_counter()
    d = Design.from_dict(payload["design"])
    case = AirfoilCase(section=d.section, flow=d.flow, turbulence="SST", n_proc=CHECK_CORES)
    done = Path(root) / case.name / "result.json"
    if done.exists():
        return {**json.loads(done.read_text()), "reused": True, "cost_usd": 0.0}
    res = (solve or solve_case)(case, Path(root), commit)
    wall = time.perf_counter() - t0
    res.update(design=case.to_dict(), wall_seconds=wall, reused=False,
               solved_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               cost_usd=round(OperationProfile(CHECK_CORES, CHECK_GIB, wall).cost(), 4))
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(res, indent=1, default=float))
    commit()
    shutil.rmtree(Path(root) / "checkpoints" / case.name, ignore_errors=True)    # only once the result is safe
    commit()
    return res


def solve_case(case, root: Path, commit: Callable[[], None]) -> dict:
    """The same solve as the Studio's verification (services/workers/studio_app.py, solve_design): the benchmark's
    mesh and solver settings, OpenFOAM v2112, and lift and drag from the benchmark's own force routine."""
    from neuraflow.aero.coefficients import reference_coefficients
    from neuraflow.cfd.checkpoint import Checkpointer
    from neuraflow.cfd.export import simulation_features
    from neuraflow.cfd.pipeline import converged, solve_and_export

    ckpt = Checkpointer(root=root / "checkpoints", case_name=case.name, commit=commit, every=2500)
    res = solve_and_export(case, Path("/tmp/work"), root, timeout=2.5 * 3600, checkpointer=ckpt)
    sim, table = simulation_features(root, case.name)
    co = reference_coefficients(sim)
    res.update(coefficients=co.to_dict(), cl=co.cl, cd=co.cd, ld=co.ld, n_points=int(len(table)),
               converged=converged(res["openfoam_coefficients"]))
    return res
