"""NeuraFlow Studio CFD workers on Modal: mesh, solve and export aerofoil cases with OpenFOAM v2112.

Functions
    probe                 smoke test of the image: OpenFOAM environment, MPI, Python stack
    mesh_case             build and mesh one design, export the time 0 fields in AirfRANS format
                          (this is what surrogate screening runs on)
    solve_case            full RANS solve of one design, the CFD verification step
    reproduce_reference   solve an AirfRANS test case from its name and compare against the
                          benchmark: OpenFOAM coefficients, airfrans coefficients, and the fields
                          node by node when the benchmark files can be fetched

Run (from the NeuraFlow_Studio folder):
    modal run services/workers/cfd_app.py::probe
    modal run services/workers/cfd_app.py::mesh_smoke
    modal run --detach services/workers/cfd_app.py::reference_batch

Results go to the Modal volume neuraflow-studio-data:
    /references/<case name>/result.json  plus the AirfRANS formatted folder
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# locally this file sits in services/workers; inside the container it is /root/cfd_app.py
SRC = HERE.parents[1] / "src" if len(HERE.parents) > 1 else Path("/root/src")

OPENFOAM_IMAGE = "opencfd/openfoam-run:2112"     # the version AirfRANS was generated with

image = (
    modal.Image.from_registry(OPENFOAM_IMAGE, add_python="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2",
                 "airfrans==0.1.5.1", "remotezip==0.12.3", "pyyaml")
    .env({"PYVISTA_OFF_SCREEN": "true", "PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)

app = modal.App("neuraflow-studio-cfd", image=image)
data = modal.Volume.from_name("neuraflow-studio-data", create_if_missing=True)
DATA = "/data"

AIRFRANS_ZIP = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"


def _src():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")


@app.function(cpu=2.0, memory=4096, timeout=600)
def probe() -> dict:
    """Is the image usable? OpenFOAM version, a tiny blockMesh run, MPI, Python packages."""
    import subprocess
    _src()
    from neuraflow.cfd.foam import openfoam_env
    env = openfoam_env()
    out = {"WM_PROJECT_VERSION": env.get("WM_PROJECT_VERSION"), "nproc": os.cpu_count()}
    out["mpirun"] = subprocess.run(["mpirun", "--version"], env=env, capture_output=True,
                                   text=True).stdout.splitlines()[:1]
    out["simpleFoam"] = subprocess.run(["bash", "-c", "command -v simpleFoam"], env=env,
                                       capture_output=True, text=True).stdout.strip()
    import airfrans  # noqa: F401
    import numpy
    import pyvista
    import vtk
    out["python"] = sys.version.split()[0]
    out["numpy"], out["pyvista"] = numpy.__version__, pyvista.__version__
    out["vtk"] = vtk.vtkVersion.GetVTKVersion()
    print(json.dumps(out, indent=1))
    return out


def _mesh_and_export(case, work: Path, out_root: Path) -> dict:
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import build_case
    from neuraflow.cfd.export import export_airfrans

    case_dir = work / case.name
    info = build_case(case, case_dir)
    rep = foam.mesh(case_dir)
    if not rep.mesh_ok:
        raise RuntimeError(f"checkMesh failed for {case.name}: {foam.report_dict(rep)}")
    if rep.cells != info["expected_cells"]:
        raise RuntimeError(f"cell count {rep.cells} != expected {info['expected_cells']}")
    vtk_dir = foam.foam_to_vtk(case_dir, time_arg="0")
    export_airfrans(vtk_dir, out_root, case.name)
    return {"mesh": foam.report_dict(rep), "expected_cells": info["expected_cells"], "case_dir": str(case_dir)}


@app.function(cpu=2.0, memory=8192, timeout=1800, volumes={DATA: data})
def mesh_case(case_dict: dict, keep: bool = False) -> dict:
    """Mesh one design and export its time 0 fields in the AirfRANS layout. Returns the
    model input table (N x 7 features plus the surface flag) ready for the surrogate."""
    import numpy as np
    _src()
    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.cfd.export import simulation_features

    case = AirfoilCase.from_name(case_dict["name"], n_proc=1) if "name" in case_dict else None
    t0 = time.perf_counter()
    work = Path("/tmp/work")
    out_root = Path("/tmp/export")
    res = _mesh_and_export(case, work, out_root)
    _, table = simulation_features(out_root, case.name)
    res.update({"name": case.name, "n_points": int(len(table)), "n_surface": int(table[:, 11].sum()),
                "seconds": time.perf_counter() - t0})
    if keep:
        dst = Path(DATA) / "meshes" / case.name
        dst.mkdir(parents=True, exist_ok=True)
        np.save(dst / "inputs.npy", table[:, [0, 1, 2, 3, 4, 5, 6, 11]].astype(np.float32))
        data.commit()
    res["inputs"] = table[:, [0, 1, 2, 3, 4, 5, 6, 11]].astype(np.float32)
    return res


def _fetch_reference(name: str, dest: Path) -> Path | None:
    """Pull one case of the official AirfRANS Dataset.zip with HTTP range requests."""
    try:
        from remotezip import RemoteZip
        with RemoteZip(AIRFRANS_ZIP, timeout=120) as z:
            members = [m for m in z.namelist() if f"/{name}/" in m and not m.endswith("/")]
            for m in members:
                z.extract(m, path=dest)
        hits = list(dest.rglob(f"{name}_internal.vtu"))
        return hits[0].parent.parent if hits else None
    except Exception as e:  # network or server without range support: report, do not fail the run
        print("reference fetch failed:", type(e).__name__, e)
        return None


def _compare_fields(ours_root: Path, ref_root: Path, name: str) -> dict:
    import numpy as np
    from scipy.spatial import cKDTree
    _src()
    from neuraflow.cfd.export import simulation_features

    _, a = simulation_features(ours_root, name)
    _, b = simulation_features(ref_root, name)
    tree = cKDTree(b[:, :2])
    dist, idx = tree.query(a[:, :2])
    out = {"n_ours": int(len(a)), "n_reference": int(len(b)), "max_node_distance": float(dist.max())}
    b = b[idx]

    def rel(x, y):
        return float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30))
    out["rel_l2"] = {"u": rel(a[:, 7], b[:, 7]), "v": rel(a[:, 8], b[:, 8]),
                     "p": rel(a[:, 9], b[:, 9]), "nut": rel(a[:, 10], b[:, 10])}
    out["inputs_max_abs_diff"] = {"sdf": float(np.abs(a[:, 4] - b[:, 4]).max()),
                                  "normals": float(np.abs(a[:, 5:7] - b[:, 5:7]).max()),
                                  "surface_flag_mismatch": int((a[:, 11] != b[:, 11]).sum())}
    return out


@app.function(cpu=16.0, memory=16384, timeout=4 * 3600, volumes={DATA: data})
def solve_case(case_dict: dict, n_proc: int = 16, reference: dict | None = None,
               subdir: str = "verifications") -> dict:
    """Mesh, solve and post process one design. With reference values (Cl, Cd from the
    benchmark) it also reports the agreement; with fetch_reference it compares fields."""
    import shutil

    _src()
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.cfd.export import export_airfrans, simulation_features

    reference = reference or {}
    case = AirfoilCase.from_name(case_dict["name"], n_proc=n_proc)
    if "turbulence" in case_dict and case_dict["turbulence"] != case.turbulence:
        case = AirfoilCase(case.section, case.flow, turbulence=case_dict["turbulence"], n_proc=n_proc,
                           n_iter=case_dict.get("n_iter"))
    t_start = time.perf_counter()
    work = Path("/tmp/work")
    case_dir = work / case.name
    from neuraflow.cfd.case import build_case
    info = build_case(case, case_dir)
    mesh = foam.mesh(case_dir)
    if not mesh.mesh_ok:
        raise RuntimeError(f"checkMesh failed: {foam.report_dict(mesh)}")
    solve = foam.solve(case_dir, n_proc=n_proc, timeout=4 * 3600 - 900)
    coeffs = foam.read_force_coefficients(case_dir)
    yplus = foam.read_yplus(case_dir)
    vtk_dir = foam.foam_to_vtk(case_dir, time_arg="latest")

    out_root = Path(DATA) / subdir
    export_airfrans(vtk_dir, out_root, case.name)
    sim, table = simulation_features(out_root, case.name)
    (cd, cdp, cdv), (cl, clp, clv) = sim.force_coefficient(reference=True)

    result = {
        "case": case.to_dict(),
        "expected_cells": info["expected_cells"],
        "mesh": foam.report_dict(mesh),
        "solve": foam.report_dict(solve),
        "openfoam_coefficients": coeffs,
        "airfrans_coefficients": {"cd": float(cd), "cd_pressure": float(cdp), "cd_viscous": float(cdv),
                                  "cl": float(cl), "cl_pressure": float(clp), "cl_viscous": float(clv)},
        "yplus_aerofoil": yplus,
        "n_points_export": int(len(table)),
        "wall_seconds": time.perf_counter() - t_start,
        "container_cpus": os.cpu_count(),
    }
    if "cl" in reference and "cd" in reference:
        result["benchmark_coefficients"] = reference
        result["agreement"] = {
            "cl_rel_err_airfrans": abs(cl - reference["cl"]) / abs(reference["cl"]),
            "cd_rel_err_airfrans": abs(cd - reference["cd"]) / abs(reference["cd"]),
            "cl_rel_err_openfoam": abs(coeffs["Cl"] - reference["cl"]) / abs(reference["cl"]),
            "cd_rel_err_openfoam": abs(coeffs["Cd"] - reference["cd"]) / abs(reference["cd"]),
        }
    if case_dict.get("fetch_reference"):
        ref_dir = Path("/tmp/reference")
        ref_root = _fetch_reference(case_dict["name"], ref_dir)
        if ref_root is not None:
            try:
                result["field_comparison"] = _compare_fields(out_root, ref_root, case.name)
                rsim, _ = simulation_features(ref_root, case.name)
                (rcd, _, _), (rcl, _, _) = rsim.force_coefficient(reference=True)
                result["benchmark_file_coefficients"] = {"cd": float(rcd), "cl": float(rcl)}
            except Exception as e:
                result["field_comparison_error"] = f"{type(e).__name__}: {e}"
        else:
            result["field_comparison_error"] = "benchmark files not reachable"

    # keep the logs and the force history next to the export, drop the heavy raw case
    keep = out_root / case.name / "openfoam"
    keep.mkdir(parents=True, exist_ok=True)
    for f in case_dir.glob("log.*"):
        shutil.copy(f, keep / f.name)
    for f in case_dir.glob("postProcessing/forceCoeffs1/*/coefficient*.dat"):
        shutil.copy(f, keep / f.name)
    shutil.copy(case_dir / "system" / "controlDict", keep / "controlDict")
    (out_root / case.name / "result.json").write_text(json.dumps(result, indent=1))
    data.commit()
    print(json.dumps({k: v for k, v in result.items() if k in ("agreement", "airfrans_coefficients",
                                                                "openfoam_coefficients", "wall_seconds")}, indent=1))
    return result


# --------------------------------------------------------------------------- entrypoints
REFERENCE_CASES = {
    # AirfRANS full_test cases; Cl and Cd from airfrans.Simulation.force_coefficient on the
    # benchmark's own fields (Phase 3 evaluation rows, airfrans_noslip_eval_rows.json)
    "airFoil2D_SST_85.752_6.341_0.382_6.715_8.448": None,
    "airFoil2D_SST_31.812_1.334_0.371_3.287_0.0_19.548": None,
}


@app.local_entrypoint()
def mesh_smoke(name: str = "airFoil2D_SST_85.752_6.341_0.382_6.715_8.448"):
    r = mesh_case.remote({"name": name})
    print({k: v for k, v in r.items() if k != "inputs"})
    print("inputs", r["inputs"].shape, "surface nodes", int(r["inputs"][:, 7].sum()))


@app.local_entrypoint()
def reference_batch(rows_json: str = "", n_proc: int = 16):
    """Solve the reference cases in parallel and compare them with the benchmark."""
    refs = {}
    if rows_json:
        for row in json.loads(Path(rows_json).read_text()):
            refs[row["name"]] = {"cl": row["cl_true"], "cd": row["cd_true"]}
    calls = []
    for name in REFERENCE_CASES:
        ref = refs.get(name)
        calls.append(solve_case.spawn({"name": name, "fetch_reference": True}, n_proc=n_proc,
                                      reference=ref, subdir="references"))
    for c in calls:
        r = c.get()
        print(json.dumps({"name": r["case"]["name"], "agreement": r.get("agreement"),
                          "field_comparison": r.get("field_comparison"),
                          "minutes": r["wall_seconds"] / 60}, indent=1))
