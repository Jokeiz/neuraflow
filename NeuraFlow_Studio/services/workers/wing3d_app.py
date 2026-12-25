"""D1, the 3D CFD check of the winning wing: one OpenFOAM v2112 RANS case of the 2,002 wing study's winner on
Modal, on two grids, compared with the strip method that chose it (neuraflow.wing3d.cfd3d builds the case).

    python -m modal run --detach services/workers/wing3d_app.py::run --level smoke     (a tiny grid, 8 cores)
    python -m modal run --detach services/workers/wing3d_app.py::run --level coarse
    python -m modal run --detach services/workers/wing3d_app.py::run --level medium
    python -m modal volume get neuraflow-studio-data wing3d/<label>/result.json docs/results/wings3d/

The local entrypoint reads the winner and its cruise incidence from docs/results/wings3d/design_study.json, so
the CFD flies exactly the wing and the incidence the strip method reported (lift coefficient 0.5). Each level
has a time limit that caps its cost: at about 1.3 dollars an hour for 16 cores, the smoke run stays under 0.3,
the coarse grid under 1.7 and the medium grid under 3.5 dollars (the plan of 21 November allows 6 to 8 dollars
for both grids, stop at 10; on 19 December Shlok asked to keep 4 to 5 dollars of December's credit for the test
run, which these limits respect). While a case runs, its logs and force history are copied to the volume every
two minutes (wing3d/<label>/progress), so a run can be watched and stopped (modal app stop) if it goes wrong.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" if len(HERE.parents) > 1 else Path("/root/src")
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else Path("/root")

image = (
    modal.Image.from_registry("opencfd/openfoam-run:2112", add_python="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2")
    .env({"PYVISTA_OFF_SCREEN": "true", "PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)
app = modal.App("neuraflow-wing3d")
data = modal.Volume.from_name("neuraflow-studio-data", create_if_missing=True)
DATA = "/data"

# Grids. coarse and medium differ only in the background cell (a factor of sqrt 2), so every refinement level,
# box and relative layer setting scales together; cell counts grow by about 2.8.
LEVELS = {
    "smoke": {"base_cell": 4.0, "surface_levels": (5, 6), "feature_level": 6, "box_level": 3, "wake_level": 2,
              "n_layers": 3, "n_iter": 60, "n_chord_stl": 150, "n_span_stl": 48, "n_proc": 8, "limit_s": 1500},
    "coarse": {"base_cell": 2.0, "n_iter": 2000, "n_proc": 16, "limit_s": 4500},
    "medium": {"base_cell": 2.0 / math.sqrt(2.0), "n_iter": 2000, "n_proc": 16, "limit_s": 9600},
    # a third grid (19 December 2026) so that the order of convergence can be measured: about 4.5 M cells,
    # about an hour on 16 cores (about 1.2 USD); the limit keeps it inside the function's 3 hour timeout
    "fine": {"base_cell": 1.0, "n_iter": 2000, "n_proc": 16, "limit_s": 10200},
}


def _copy_progress(work: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for log in work.glob("log.*"):
        lines = log.read_text(errors="replace").splitlines()
        (dest / log.name).write_text("\n".join(lines[-400:]) + "\n")
    for fp in (work / "postProcessing" / "forceCoeffs1").glob("*/*.dat"):
        shutil.copy(fp, dest / f"forceCoeffs_{fp.parent.name}_{fp.name}")


@app.function(image=image, cpu=16.0, memory=24576, timeout=3 * 3600, volumes={DATA: data})
def solve_wing(spec: dict) -> dict:
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    from neuraflow.wing3d.cfd3d import Wing3DCase, collect, mesh_case, solve_case
    from neuraflow.wing3d.geometry import Wing

    level = spec["level"]
    opts = dict(LEVELS[level])
    n_proc, limit = opts.pop("n_proc"), opts.pop("limit_s")
    label = spec.get("label") or f"winner_{level}"
    case = Wing3DCase(Wing.from_dict(spec["wing"]), alpha_deg=spec["alpha_deg"], speed=spec.get("speed", 51.0),
                      nu=spec.get("nu", 1.56e-5), label=label, meta=spec.get("meta", {}), **opts)
    out = Path(DATA) / "wing3d" / label
    done = out / "result.json"
    if done.exists():                       # a result is never paid for twice
        return json.loads(done.read_text())
    work = Path("/tmp/wing3d") / label
    case.write(work, n_proc=n_proc)
    t0 = time.time()
    stop = threading.Event()

    def watch():
        while not stop.wait(120):
            try:
                _copy_progress(work, out / "progress")
                (out / "progress" / "elapsed.txt").write_text(f"{time.time() - t0:.0f} s\n")
                data.commit()
            except Exception as e:  # noqa: BLE001   (progress copies must never stop the run)
                print("progress copy failed:", e, flush=True)

    threading.Thread(target=watch, daemon=True).start()
    timings, error = {}, None
    try:
        timings["mesh"] = mesh_case(work, n_proc, timeout=max(60.0, 0.4 * limit))
        left = limit - (time.time() - t0)
        timings["solve"] = solve_case(work, n_proc, timeout=max(60.0, left - 120))
    except Exception as e:  # noqa: BLE001   (keep whatever ran: the logs say why it stopped)
        error = f"{type(e).__name__}: {str(e)[-3000:]}"
    stop.set()
    res = {"label": label, "level": level, "n_proc": n_proc, "timings_s": timings, "error": error,
           "wall_seconds": time.time() - t0, "strip_method": spec.get("strip_method")}
    try:
        res.update(collect(work, case))
    except Exception as e:  # noqa: BLE001
        res["collect_error"] = f"{type(e).__name__}: {e}"
    _copy_progress(work, out / "progress")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("constant/triSurface/wing.stl", "system/snappyHexMeshDict", "system/controlDict", "case.json"):
        src = work / sub
        if src.exists():
            (out / "case").mkdir(parents=True, exist_ok=True)
            shutil.copy(src, out / "case" / src.name)
    surf = work / "postProcessing" / "wingSurface"
    if surf.exists():
        shutil.copytree(surf, out / "wingSurface", dirs_exist_ok=True)
    if error is None:
        done.write_text(json.dumps(res, indent=1, default=float))
    else:
        (out / "result_failed.json").write_text(json.dumps(res, indent=1, default=float))
    data.commit()
    return res


@app.local_entrypoint()
def run(level: str = "smoke", label: str = "", alpha_deg: float = float("nan"), point: str = "cruise",
        wait: bool = False):
    """Flies the study's winner at the strip method's incidence for the cruise lift (point cruise) or the climb
    lift (point climb), or at alpha_deg when given."""
    if level not in LEVELS:
        raise SystemExit(f"level must be one of {list(LEVELS)}")
    if point not in ("cruise", "climb"):
        raise SystemExit("point must be cruise or climb")
    study = json.loads((ROOT / "docs" / "results" / "wings3d" / "design_study.json").read_text())
    sol = study["detail"][f"winner_{point}"]
    a = sol["alpha_deg"] if math.isnan(alpha_deg) else alpha_deg
    strip = {k: sol[k] for k in ("alpha_deg", "CL", "CDi", "CDp", "CD", "LD", "e", "Cm")}
    strip["strips"] = {k: sol["strips"][k] for k in ("y", "chord", "cl", "cd", "alpha_eff", "reynolds")}
    default = f"winner_{level}" if point == "cruise" else f"winner_{level}_{point}"
    spec = {"level": level, "label": label or default, "wing": sol["wing"], "alpha_deg": a,
            "speed": study["scenario"]["speed"], "nu": study["scenario"]["nu"], "strip_method": strip,
            "meta": {"section": study["winner"], "point": point, "cl_target": study["scenario"][f"cl_{point}"],
                     "from": f"docs/results/wings3d/design_study.json, detail.winner_{point}"}}
    if wait:
        res = solve_wing.remote(spec)
        print(json.dumps({k: res.get(k) for k in ("label", "error", "wall_seconds", "force_coeffs", "mesh")},
                         indent=1, default=float))
    else:
        call = solve_wing.spawn(spec)
        print(f"started {spec['label']} at incidence {a:.4f} deg; call {call.object_id}; results go to "
              f"neuraflow-studio-data/wing3d/{spec['label']}/")
