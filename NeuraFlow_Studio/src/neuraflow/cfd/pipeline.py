"""The two CFD pipelines the platform runs, as plain functions (no cloud code).

mesh_and_export     design -> benchmark mesh -> time zero fields in AirfRANS format
                    (input to surrogate screening; about 280k cells, 180k exported nodes)
solve_and_export    design -> benchmark mesh -> converged RANS solution -> AirfRANS format,
                    with OpenFOAM's own force coefficients, y+ and solver statistics
                    (CFD verification)

Both return plain dicts with per step timings, so the caller can log and bill them.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from neuraflow.cfd import foam
from neuraflow.cfd.case import AirfoilCase, build_case
from neuraflow.cfd.export import export_airfrans


class MeshRejected(RuntimeError):
    """checkMesh failed or blockMesh built a different mesh from the one planned."""


def mesh_and_export(case: AirfoilCase, work_dir: Path, out_root: Path, check_mesh: bool = True) -> dict:
    timings: dict[str, float] = {}
    t = time.perf_counter()
    case_dir = Path(work_dir) / case.name
    info = build_case(case, case_dir)
    timings["build"] = time.perf_counter() - t

    t = time.perf_counter()
    foam.run(case_dir, ["blockMesh"], "blockMesh", timeout=1800)
    timings["blockMesh"] = time.perf_counter() - t
    report = None
    if check_mesh:
        t = time.perf_counter()
        foam.run(case_dir, ["checkMesh"], "checkMesh", timeout=1800)
        timings["checkMesh"] = time.perf_counter() - t
        report = foam.check_mesh_report(case_dir / "log.checkMesh", timings["blockMesh"] + timings["checkMesh"])
        # A different cell count means blockMesh did not build the planned mesh: reject.
        # Failed quality checks are recorded, not fatal: the benchmark's generator ran its
        # solver regardless of checkMesh, so such meshes are part of the training data.
        if report.cells != info["expected_cells"]:
            raise MeshRejected(f"{case.name}: cells={report.cells} expected={info['expected_cells']}")

    t = time.perf_counter()
    vtk_dir = foam.foam_to_vtk(case_dir, time_arg="0")
    timings["foamToVTK"] = time.perf_counter() - t

    t = time.perf_counter()
    export_airfrans(vtk_dir, out_root, case.name)
    timings["export"] = time.perf_counter() - t
    shutil.rmtree(case_dir, ignore_errors=True)
    return {"name": case.name, "expected_cells": info["expected_cells"],
            "mesh": foam.report_dict(report) if report else None, "timings": timings}


def solve_and_export(case: AirfoilCase, work_dir: Path, out_root: Path, keep_logs: bool = True,
                     timeout: float | None = None, mesh_policy: str = "benchmark", checkpointer=None) -> dict:
    """mesh_policy 'benchmark' solves even when checkMesh reports failed quality checks,
    as the AirfRANS generator did, and records them; 'strict' rejects such meshes.
    With a checkpointer the solve survives pre emption (neuraflow.cfd.checkpoint)."""
    timings: dict[str, float] = {}
    case_dir = Path(work_dir) / case.name
    t = time.perf_counter()
    info = build_case(case, case_dir)
    mesh = foam.mesh(case_dir)
    timings["mesh"] = time.perf_counter() - t
    if mesh.cells != info["expected_cells"] or (mesh_policy == "strict" and not mesh.mesh_ok):
        raise MeshRejected(f"{case.name}: {foam.report_dict(mesh)}")

    if checkpointer is not None and case.n_proc > 1:
        solve = foam.solve_resumable(case_dir, n_proc=case.n_proc, ckpt=checkpointer, timeout=timeout)
    else:
        solve = foam.solve(case_dir, n_proc=case.n_proc, timeout=timeout)
    timings["solve"] = solve.seconds
    coeffs = foam.read_force_coefficients(case_dir)
    yplus = foam.read_yplus(case_dir)

    t = time.perf_counter()
    vtk_dir = foam.foam_to_vtk(case_dir, time_arg="latest")
    out = export_airfrans(vtk_dir, out_root, case.name)
    timings["export"] = time.perf_counter() - t

    if keep_logs:
        keep = out / "openfoam"
        keep.mkdir(parents=True, exist_ok=True)
        for f in case_dir.glob("log.*"):
            shutil.copy(f, keep / f.name)
        for f in case_dir.glob("postProcessing/forceCoeffs1/*/coefficient*.dat"):
            shutil.copy(f, keep / f.name)
        for f in ("system/controlDict", "system/fvSchemes", "system/fvSolution",
                  "constant/turbulenceProperties", "system/blockMeshDict"):
            if (case_dir / f).exists():
                shutil.copy(case_dir / f, keep / Path(f).name)
    return {"name": case.name, "expected_cells": info["expected_cells"], "mesh": foam.report_dict(mesh),
            "solve": foam.report_dict(solve), "openfoam_coefficients": coeffs, "yplus_aerofoil": yplus,
            "timings": timings}


def converged(openfoam_coefficients: dict, tol: float = 5e-3, cl_abs_tol: float = 2e-3) -> bool:
    """The benchmark ran until lift and drag settled. We accept a run when drag moved less
    than tol (relative) over the last 1000 iterations, and lift moved less than tol relative
    or less than cl_abs_tol absolute. The absolute floor matters for sections near zero lift,
    where a tiny wobble is a large fraction (benchmark case 31.812_1.334: Cl 0.149, band 0.0008)."""
    c = openfoam_coefficients
    cl_band_abs = c.get("Cl_range_last_1000_rel", 1.0) * abs(c.get("Cl", 0.0))
    cl_ok = c.get("Cl_range_last_1000_rel", 1.0) < tol or cl_band_abs < cl_abs_tol
    return cl_ok and c.get("Cd_range_last_1000_rel", 1.0) < tol
