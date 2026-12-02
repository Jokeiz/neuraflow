"""NeuraFlow Studio workers on Modal.

    Surrogate          GPU class (T4): the no slip Transolver, loaded once per container
    screen_design      CPU: benchmark mesh -> AirfRANS export -> surrogate -> benchmark force routine
    solve_design       CPU (16 cores): full OpenFOAM v2112 RANS solve, the CFD verification step
    run_study          CPU: the optimisation loop (Optuna), dispatching screen_design in batches

Entrypoints
    modal run services/workers/studio_app.py::screen_one --digits "2 4 12" --reynolds 3e6 --aoa 4
    modal run services/workers/studio_app.py::screen_validation --rows-json <phase 3 rows> --n 12
    modal run --detach services/workers/studio_app.py::study --spec-json <study spec>

Artefacts live on the volume neuraflow-studio-data; weights on neuraflow-weights.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" if len(HERE.parents) > 1 else Path("/root/src")

cfd_image = (
    modal.Image.from_registry("opencfd/openfoam-run:2112", add_python="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2",
                 "airfrans==0.1.5.1", "remotezip==0.12.3", "optuna==4.1.0", "pyyaml")
    .env({"PYVISTA_OFF_SCREEN": "true", "PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "numpy<2")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)

tab_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy<2", "pandas<2.3", "scikit-learn==1.5.2", "huggingface_hub<0.27", "scipy<1.14")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)

app = modal.App("neuraflow-studio")
data = modal.Volume.from_name("neuraflow-studio-data", create_if_missing=True)
weights = modal.Volume.from_name("neuraflow-weights")
DATA, WEIGHTS = "/data", "/weights"

# The field model the Studio screens with.
# v2 replaced v1 on 30 October 2026: it passed the four promotion gates on 6 October, has its own calibrator
# (transolver-noslip-v2.cal-v1, then cal-v2 for the matched pass), and the Studio pipeline reproduces its
# evaluation (screen_validation).
# v3 replaced v2 on 12 November 2026: v2's architecture trained with a random share of surface nodes in every
# sample (run ft-mix-e100, examples/train_v3_ablate_mix_only.json). Against v2 with the matched pass it passes
# all four gates: fields 2.12 to 1.39 percent, drag rank correlation 0.960 to 0.963, drag on the 24 verified
# designs 3.34 to 2.97 percent (docs/results/2026-11-11_heavier_models_and_renders.md). Its calibrator is
# transolver-noslip-v3.cal-v1, refitted as cal-v2 on 14 November 2026 with the eight designs verified in the two
# studies it screened (32 verified designs in all; a study names its calibrator in its spec).
# v4 replaced v3 on 16 November 2026: v3's recipe trained for 200 epochs instead of 100 (run ft-mix-e200,
# examples/train_v3_long_e200.json). Against v3 as it screened (matched pass) it passes all four gates in one
# pass over the whole mesh: fields 1.39 to 1.27 percent, drag rank correlation 0.963 to 0.967, wall velocity
# zero, drag on the 24 verified designs 2.97 to 2.12 percent. Its calibrator is transolver-noslip-v4.cal-v1,
# fitted on the benchmark and all 36 verified designs.
# v5 replaced v4 on 1 December 2026: v4 fine tuned for 40 epochs with 32 CFD cases of our own in the corner where
# it was weak (high camber placed far forward, Reynolds 4.5 to 6 million; run ft-v5-corner-e40,
# examples/train_v5_corner.json, docs/results/2026-12-01_field_model_v5.md). Against v4, both in one pass, it
# passes the benchmark gates (fields 1.27 to 1.21 percent, drag rank correlation 0.967 to 0.971, wall velocity
# zero), and drag on the 36 verified designs goes from 5.63 to 3.04 percent, on the 8 held out corner cases from
# 11.4 to 3.5 percent, and on study G's four designs from 25.4 percent low to 0.1 percent low. Its calibrator is
# transolver-noslip-v5.cal-v1, fitted on the benchmark and all 39 verified designs. v1 to v4 stay on the volume;
# change the name here to screen with one of them.
FIELD_MODEL = "transolver-noslip-v5"
# Inference per model. v2 and v3 take the section's pressure from point sets mixed like v2's training batches
# (all surface nodes plus random volume nodes, 32,000 in all, four draws averaged; TransolverSurrogate.predict_matched).
# That cut v2's median drag error on the 200 test meshes from 15.1 to 4.7 percent (30 October 2026) and still
# helped v3 on the verified designs (3.7 to 3.0 percent). v4 does better without it: on the 36 verified designs
# one pass beats its own matched pass (drag 6.6 to 5.6 percent, lift and L/D better too), on the benchmark the two
# are level on drag, and one pass takes 0.6 instead of 1.05 s on a T4 (16 November 2026).
SURFACE_PASSES = {"transolver-noslip-v2": {"points": 32000, "sets": 4},
                  "transolver-noslip-v3": {"points": 32000, "sets": 4}}
SURFACE_PASS = SURFACE_PASSES.get(FIELD_MODEL)      # None: one pass over the whole mesh
FIELD_MODEL_FILES = {"transolver-noslip-v1": ("best.pt", "norm.npy"),
                     "transolver-noslip-v2": ("transolver-noslip-v2/best.pt", "transolver-noslip-v2/norm.npy"),
                     "transolver-noslip-v3": ("transolver-noslip-v3/best.pt", "transolver-noslip-v3/norm.npy"),
                     "transolver-noslip-v4": ("transolver-noslip-v4/best.pt", "transolver-noslip-v4/norm.npy"),
                     "transolver-noslip-v5": ("transolver-noslip-v5/best.pt", "transolver-noslip-v5/norm.npy")}


def _src():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")


def _case_from(design: dict, n_proc: int = 1):
    _src()
    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.geometry.design_space import Design

    if "name" in design:
        return AirfoilCase.from_name(design["name"], n_proc=n_proc)
    d = Design.from_dict(design)
    return AirfoilCase(section=d.section, flow=d.flow, turbulence=design.get("turbulence", "SST"),
                       n_proc=n_proc, n_iter=design.get("n_iter"))


# --------------------------------------------------------------------------- surrogate
@app.cls(gpu="T4", image=gpu_image, volumes={WEIGHTS: weights}, scaledown_window=120,
         min_containers=0, max_containers=1, timeout=900)
@modal.concurrent(max_inputs=2)
class Surrogate:
    @modal.enter()
    def load(self):
        _src()
        from neuraflow.surrogate.transolver import TransolverSurrogate
        t0 = time.perf_counter()
        w, n = FIELD_MODEL_FILES[FIELD_MODEL]
        self.s = TransolverSurrogate(f"{WEIGHTS}/{w}", f"{WEIGHTS}/{n}")
        self.load_seconds = time.perf_counter() - t0
        import numpy as np
        self.s.predict(np.zeros((4096, 7), dtype=np.float32))     # warm the kernels
        print(f"surrogate {FIELD_MODEL} loaded: {self.s.n_params:,} parameters on {self.s.device} "
              f"in {self.load_seconds:.1f} s")

    @modal.method()
    def predict(self, inputs) -> dict:
        if inputs.shape[1] > 7 and SURFACE_PASS:
            p = self.s.predict_matched(inputs[:, :7], inputs[:, 7], SURFACE_PASS["points"], SURFACE_PASS["sets"])
        else:
            p = self.s.predict(inputs[:, :7], inputs[:, 7] if inputs.shape[1] > 7 else None)
        return {"fields": p.fields, "forward_ms": p.forward_ms, "wall_velocity_max": p.wall_velocity_max,
                "device": self.s.device, "n_params": self.s.n_params, "model": FIELD_MODEL,
                "inference": f"matched surface pass {SURFACE_PASS}" if SURFACE_PASS else "full mesh"}


# --------------------------------------------------------------------------- screening
@app.function(image=cfd_image, cpu=2.0, memory=8192, timeout=1800)
def screen_design(design: dict, check_mesh: bool = True) -> dict:
    """Surrogate evaluation of one design under the validated protocol."""
    import numpy as np
    _src()
    from neuraflow.aero.coefficients import predicted_coefficients
    from neuraflow.cfd.export import simulation_features
    from neuraflow.cfd.pipeline import mesh_and_export
    from neuraflow.geometry.design_space import Design, design_in_distribution

    t0 = time.perf_counter()
    case = _case_from(design)
    flags = {"in_distribution": design_in_distribution(Design(case.section, case.flow))}
    out_root = Path("/tmp/export")
    meshed = mesh_and_export(case, Path("/tmp/work"), out_root, check_mesh=check_mesh)

    t = time.perf_counter()
    sim, table = simulation_features(out_root, case.name)
    meshed["timings"]["features"] = time.perf_counter() - t

    inputs = table[:, [0, 1, 2, 3, 4, 5, 6, 11]].astype(np.float32)
    t = time.perf_counter()
    pred = Surrogate().predict.remote(inputs)
    meshed["timings"]["inference_call"] = time.perf_counter() - t

    t = time.perf_counter()
    co = predicted_coefficients(sim, pred["fields"])
    meshed["timings"]["coefficients"] = time.perf_counter() - t
    flags["wall_velocity_zero"] = pred["wall_velocity_max"] == 0.0
    if meshed.get("mesh"):
        from neuraflow.cfd.foam import MeshReport, mesh_quality
        q = mesh_quality(MeshReport(**meshed["mesh"]))
        flags["mesh_quality"] = q
        flags["mesh_ok"] = q != "bad"          # usable for verification
        flags["mesh_failed_checks"] = meshed["mesh"]["failed_checks"]
    return {
        "name": case.name, "design": case.to_dict(), "coefficients": co.to_dict(),
        "cl": co.cl, "cd": co.cd, "ld": co.ld, "flags": flags,
        "n_points": int(len(table)), "n_surface": int(table[:, 11].sum()),
        "forward_ms": pred["forward_ms"], "model": pred["model"],
        "timings": meshed["timings"], "seconds": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------- verification
@app.function(image=cfd_image, cpu=16.0, memory=16384, timeout=4 * 3600, volumes={DATA: data})
def solve_design(design: dict, n_proc: int = 16, subdir: str = "verifications",
                 reference: dict | None = None, mesh_policy: str = "benchmark") -> dict:
    _src()
    from neuraflow.aero.coefficients import reference_coefficients
    from neuraflow.cfd.checkpoint import Checkpointer
    from neuraflow.cfd.export import simulation_features
    from neuraflow.cfd.pipeline import converged, solve_and_export

    t0 = time.perf_counter()
    case = _case_from(design, n_proc=n_proc)
    out_root = Path(DATA) / subdir
    done = out_root / case.name / "result.json"
    if done.exists():          # idempotent: a restart after the result was saved returns it
        return json.loads(done.read_text())
    ckpt = Checkpointer(root=Path(DATA) / "checkpoints", case_name=case.name, commit=data.commit, every=2500)
    res = solve_and_export(case, Path("/tmp/work"), out_root, timeout=4 * 3600 - 900, mesh_policy=mesh_policy,
                           checkpointer=ckpt)
    sim, table = simulation_features(out_root, case.name)
    co = reference_coefficients(sim)
    res.update({"design": case.to_dict(), "coefficients": co.to_dict(), "cl": co.cl, "cd": co.cd,
                "ld": co.ld, "converged": converged(res["openfoam_coefficients"]),
                "n_points": int(len(table)), "wall_seconds": time.perf_counter() - t0,
                "container_cpus": os.cpu_count()})
    if reference:
        res["reference"] = reference
        res["agreement"] = {k: abs(res[k] - reference[k]) / abs(reference[k]) for k in ("cl", "cd")
                            if k in reference}
    done.write_text(json.dumps(res, indent=1, default=float))
    data.commit()
    ckpt.clear()               # only after the result is safe on the volume
    return res


@app.function(image=cfd_image, cpu=8.0, memory=8192, timeout=3600, volumes={DATA: data})
def checkpoint_smoke(name: str = "airFoil2D_SST_46.494_7.72_5.972_5.618_13.797", n_iter: int = 1500,
                     every: int = 500, n_proc: int = 8) -> dict:
    """End to end test of pre emption tolerance on a shortened solve: (a) uninterrupted,
    (b) killed right after its first checkpoint, (c) a fresh container style restart that
    resumes from that checkpoint. (c) must finish where (a) does. (a) uses the same write
    settings as (b) and (c), so the restart is the only difference between them."""
    import shutil
    _src()
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import AirfoilCase, build_case
    from neuraflow.cfd.checkpoint import Checkpointer, enable_periodic_writes

    base = AirfoilCase.from_name(name)
    case = AirfoilCase(section=base.section, flow=base.flow, turbulence=base.turbulence,
                       n_iter=n_iter, n_proc=n_proc)
    out = {"name": name, "n_iter": n_iter, "every": every, "n_proc": n_proc}

    def fresh(tag):
        d = Path("/tmp/smoke") / tag / case.name
        shutil.rmtree(d.parent, ignore_errors=True)
        build_case(case, d)
        foam.mesh(d)
        return d

    t = time.perf_counter()
    d = fresh("a")
    enable_periodic_writes(d, every)
    rep = foam.solve(d, n_proc=n_proc)
    out["a"] = {"coefficients": foam.read_force_coefficients(d), "seconds": time.perf_counter() - t,
                "iterations": rep.iterations}

    ckpt = Checkpointer(root=Path(DATA) / "checkpoints_smoke", case_name=case.name, commit=data.commit, every=every)
    ckpt.clear()
    t = time.perf_counter()
    d = fresh("b")
    try:
        foam.solve_resumable(d, n_proc=n_proc, ckpt=ckpt, poll=5.0, crash_after=every)
        out["b"] = {"error": "fault was not injected"}
    except foam.SimulatedPreemption as e:
        out["b"] = {"killed": str(e), "checkpoint": ckpt.meta(), "seconds": time.perf_counter() - t}

    t = time.perf_counter()
    d = fresh("c")
    rep = foam.solve_resumable(d, n_proc=n_proc, ckpt=ckpt, poll=5.0)
    out["c"] = {"coefficients": foam.read_force_coefficients(d), "seconds": time.perf_counter() - t,
                "resumed_from": rep.resumed_from, "iterations": rep.iterations,
                "yplus": foam.read_yplus(d)}
    ckpt.clear()
    a, c = out["a"]["coefficients"], out["c"]["coefficients"]
    out["rel_diff"] = {k: abs(c[k] - a[k]) / abs(a[k]) for k in ("Cl", "Cd")}
    # kept on the volume too, so a detached run survives the laptop going to sleep
    (Path(DATA) / "checkpoints_smoke" / "result.json").write_text(json.dumps(out, indent=1, default=str))
    data.commit()
    return out


@app.function(image=cfd_image, cpu=16.0, memory=16384, timeout=4 * 3600, volumes={DATA: data})
def checkpoint_converged_check(name: str = "airFoil2D_SST_46.494_7.72_5.972_5.618_13.797",
                               reference: str = "studies/maxLD_Re3e6_t12_cl05/cfd", crash_at: int = 2500) -> dict:
    """The same check at convergence: a full solve killed at its first checkpoint and resumed
    in a fresh case, against the uninterrupted solve of the same case already on the volume."""
    import shutil
    _src()
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import AirfoilCase, build_case
    from neuraflow.cfd.checkpoint import Checkpointer

    case = AirfoilCase.from_name(name, n_proc=16)
    ref = json.loads((Path(DATA) / reference / name / "result.json").read_text())["openfoam_coefficients"]
    ckpt = Checkpointer(root=Path(DATA) / "checkpoints_smoke", case_name=case.name, commit=data.commit, every=2500)
    ckpt.clear()
    out = {"name": name, "crash_at": crash_at, "reference": ref}
    for tag in ("killed", "resumed"):
        d = Path("/tmp/conv") / tag / case.name
        shutil.rmtree(d.parent, ignore_errors=True)
        build_case(case, d)
        foam.mesh(d)
        t = time.perf_counter()
        try:
            rep = foam.solve_resumable(d, n_proc=16, ckpt=ckpt, crash_after=crash_at if tag == "killed" else None)
            out[tag] = {"coefficients": foam.read_force_coefficients(d), "resumed_from": rep.resumed_from,
                        "iterations": rep.iterations, "seconds": time.perf_counter() - t}
        except foam.SimulatedPreemption as e:
            out[tag] = {"killed": str(e), "seconds": time.perf_counter() - t}
    ckpt.clear()
    c = out["resumed"]["coefficients"]
    out["rel_diff"] = {k: abs(c[k] - ref[k]) / abs(ref[k]) for k in ("Cl", "Cd")}
    (Path(DATA) / "checkpoints_smoke" / "converged_check.json").write_text(json.dumps(out, indent=1, default=str))
    data.commit()
    return out


@app.local_entrypoint()
def converged_check():
    r = checkpoint_converged_check.remote()
    Path(".runlogs/checkpoint_converged_check.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({"rel_diff": r["rel_diff"], "resumed_from": r["resumed"]["resumed_from"]}, indent=1))


@app.local_entrypoint()
def smoke_checkpoint(n_iter: int = 1500, every: int = 500):
    r = checkpoint_smoke.remote(n_iter=n_iter, every=every)
    Path(".runlogs").mkdir(exist_ok=True)
    Path(".runlogs/checkpoint_smoke.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in ("rel_diff",)}, indent=1), "resumed_from", r["c"]["resumed_from"],
          "| b:", r["b"].get("killed") or r["b"])


@app.local_entrypoint()
def fit_calibrator(extra: str = "", version: int = 1, repeats: int = 30, features: str = "shape",
                   clip_cd: float = 0.7, groups: bool = True, name: str = "",
                   rows: str = "../5_Figures/Phase3_Figures/airfrans_noslip_eval_rows.json",
                   model: str = "transolver-noslip-v1"):
    """Fit a calibrator in the cloud and store it in src/neuraflow/surrogate/artifacts. For a
    model other than v1, make the rows and the verified designs with scripts/calibration_inputs.py."""
    studies = [json.loads(Path(f).read_text()) for f in extra.split(",") if f]
    name = name or f"{model}.cal-v{version}"
    r = fit_calibrator_job.remote(json.loads(Path(rows).read_text()), studies,
                                  {"name": name, "model": model, "repeats": repeats, "features": features,
                                   "clip_cd": clip_cd or None, "groups": groups, "rows_label": Path(rows).name})
    out = SRC / "neuraflow" / "surrogate" / "artifacts" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r["artefact"], indent=1))
    print(r["summary"])
    print(f"wrote {out} ({r['seconds']:.0f} s in the cloud)")


@app.local_entrypoint()
def active_calibration(studies: str, out: str = ".runlogs/active_calibration.json",
                       rows: str = "../5_Figures/Phase3_Figures/airfrans_noslip_eval_rows.json"):
    """modal run studio_app.py::active_calibration --studies .runlogs/a.json,.runlogs/b.json"""
    r = active_calibration_job.remote(json.loads(Path(rows).read_text()),
                                      [json.loads(Path(f).read_text()) for f in studies.split(",") if f])
    Path(out).write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: r[k] for k in ("n", "mean_abs_ld_error", "ld_lower_bound_held", "mean_abs_cd_error",
                                        "cd_upper_bound_held") if k in r}, indent=1))
    for x in r["rows"]:
        print(f"{x['name']}: L/D CFD {x['ld_true']:.1f} raw {x['ld_raw']:.1f} v1 {x['ld_v1']:.1f} "
              f"with feedback {x['ld_loo']:.1f} (bounds {x['ld_v1_lo']:.1f} / {x['ld_loo_lo']:.1f})")


@app.local_entrypoint()
def fetch(path: str, out: str):
    """Copy one file from the data volume: modal run studio_app.py::fetch --path x --out y"""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(b"".join(data.read_file(path)))
    print("wrote", out)


# --------------------------------------------------------------------------- studies
@app.function(image=cfd_image, cpu=1.0, memory=4096, timeout=8 * 3600, volumes={DATA: data})
def run_study_job(payload: dict) -> dict:
    """The design loop: Optuna proposes, screen_design evaluates in parallel batches, and the
    diversity filtered shortlist is optionally verified with OpenFOAM."""
    _src()
    from neuraflow.optimize.study import StudyRunner, StudySpec
    from neuraflow.platform.costs import SCREEN, VERIFY
    from neuraflow.verification.report import recommendation, study_report_md, verification_row

    study_id = payload.get("study_id") or f"cli-{int(time.time())}"
    spec = StudySpec.from_dict(payload["spec"])
    out_dir = Path(DATA) / "studies" / study_id
    out_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(designs):
        return list(screen_design.map(designs, return_exceptions=True))

    def progress(r):
        (out_dir / "progress.json").write_text(json.dumps(
            {"evaluated": len(r.trials), "history": r.history[-1:]}, default=float))
        data.commit()

    calibrator = None
    if payload.get("screening") == "emulator":     # coefficients from the design parameters, no mesh
        from neuraflow.surrogate.emulator import EmulatorBounds, EmulatorScreening, load
        emu = load(payload.get("emulator", "airfrans-emulator-v3"))
        evaluate, calibrator = EmulatorScreening(emu), EmulatorBounds(emu)
    field_cal = None
    if calibrator is None and spec.calibrator:     # the field model screens: its calibrator must be its own
        from neuraflow.surrogate.calibration import load_for
        field_cal = load_for(spec.calibrator, FIELD_MODEL)
    res = StudyRunner(spec, evaluate, on_progress=progress, calibrator=calibrator or field_cal).run()
    d = res.to_dict()
    d["screening_model"] = calibrator.name if calibrator else FIELD_MODEL
    n_screened = sum(1 for t in res.trials if t.status in ("complete", "failed"))
    cost = 0.0 if calibrator else n_screened * SCREEN.cost()

    if payload.get("verify_shortlist") and res.shortlist:
        by_num = {t["number"]: t for t in d["trials"]}
        calls = [(by_num[n], solve_design.spawn(by_num[n]["design"], n_proc=16, subdir=f"studies/{study_id}/cfd"))
                 for n in res.shortlist]
        rows = []
        for trial, call in calls:
            try:
                rows.append(verification_row(trial, call.get()))
            except Exception as e:
                rows.append({"trial": trial["number"], "error_kind": type(e).__name__, "error": str(e)[:500]})
            cost += VERIFY.cost()
        d["verifications"] = rows
        d["recommendation"] = recommendation(rows, d["spec"])
    d["cost_usd"] = round(cost, 4)
    (out_dir / "result.json").write_text(json.dumps(d, indent=1, default=float))
    data.commit()
    try:
        (out_dir / "report.md").write_text(study_report_md(d))
    except Exception as e:          # a report bug must never cost a finished study
        (out_dir / "report_error.txt").write_text(repr(e))
    data.commit()
    return d


@app.function(image=cfd_image, cpu=0.25, memory=512, timeout=8 * 3600)
def solve_many(designs: list, subdir: str, n_proc: int = 16) -> list:
    """Fan out several verifications from inside the cloud. A detached run keeps only the
    function the client triggered last, so the fan out must not live in the client."""
    calls = [solve_design.spawn(d, n_proc=n_proc, subdir=subdir) for d in designs]
    out = []
    for c in calls:
        try:
            out.append(c.get())
        except Exception as e:
            out.append({"error_kind": type(e).__name__, "error": str(e)[:500]})
    return out


# --------------------------------------------------------------------------- calibration
@app.function(image=tab_image, cpu=8.0, memory=4096, timeout=3600)
def fit_calibrator_job(rows: list, studies: list, opts: dict) -> dict:
    """Fit and validate a surrogate calibrator (neuraflow.surrogate.calibration_fit) and
    return the artefact; the caller stores it next to the surrogate it belongs to."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"        # one thread per worker: the parallelism is across fits
    _src()
    from neuraflow.surrogate.calibration_fit import build, summary
    t0 = time.perf_counter()
    cal = build(rows, studies, n_jobs=os.cpu_count() or 1, **opts)
    return {"artefact": cal.to_dict(), "summary": summary(cal), "seconds": time.perf_counter() - t0}


@app.function(image=tab_image, cpu=8.0, memory=4096, timeout=3600)
def active_calibration_job(rows: list, studies: list) -> dict:
    """Leave one out check of feeding verified designs back into the calibrator."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    _src()
    from neuraflow.surrogate.calibration_fit import active_calibration
    return active_calibration(rows, studies, n_jobs=os.cpu_count() or 1)


# --------------------------------------------------------------------------- 3D cars (DrivAerNet++)
DRIVAER_REPO = "MoElrefaie/DrivAerNet"


@app.function(image=tab_image, cpu=2.0, memory=4096, timeout=1800, volumes={DATA: data})
def drivaer_fetch() -> dict:
    """Fetch the DrivAerNet++ parametric table and the official splits into the data volume
    (CC BY-NC 4.0: research and teaching only) and describe them."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files

    dst = Path(DATA) / "drivaernet"
    dst.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(DRIVAER_REPO, repo_type="dataset")
    wanted = [f for f in files if f.startswith("ParametricModels/") and f.endswith(".csv")]
    wanted += [f for f in files if f.startswith("train_val_test_splits/")]
    got = {}
    for f in wanted:
        p = hf_hub_download(DRIVAER_REPO, f, repo_type="dataset", local_dir=str(dst))
        got[f] = Path(p).stat().st_size
    df = pd.read_csv(dst / "ParametricModels" / "combined_data.csv")
    info = {"files": got, "shape": list(df.shape), "columns": list(df.columns),
            "head": df.head(3).to_dict(orient="records"),
            "describe_target_like": {c: df[c].describe().to_dict() for c in df.columns
                                     if "cd" in c.lower() or "drag" in c.lower()}}
    data.commit()
    print(json.dumps(info, indent=1, default=str)[:6000])
    return info


# --------------------------------------------------------------------------- diagnostics
@app.function(image=cfd_image, cpu=2.0, memory=8192, timeout=1800)
def mesh_check(design: dict) -> dict:
    """blockMesh plus checkMesh for one design: the quality report and the failed checks."""
    _src()
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import build_case
    case = _case_from(design)
    cd = Path("/tmp/w") / case.name
    info = build_case(case, cd)
    rep = foam.report_dict(foam.mesh(cd))
    rep["expected_cells"] = info["expected_cells"]
    rep["name"] = case.name
    rep["log_tail"] = (cd / "log.checkMesh").read_text(errors="replace").splitlines()[-60:]
    return rep

@app.function(image=cfd_image, cpu=2.0, memory=8192, timeout=1800)
def profile_export(name: str = "airFoil2D_SST_46.494_4.0_2.0_4.0_12.0") -> dict:
    """Where does the AirfRANS style export spend its time, and is slicing before
    clipping equivalent to the benchmark's clip then slice?"""
    import numpy as np
    import pyvista as pv
    _src()
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import AirfoilCase, build_case
    from neuraflow.cfd.export import CLIP_BOUNDS

    case = AirfoilCase.from_name(name, n_proc=1)
    cd = Path("/tmp/w") / name
    build_case(case, cd)
    foam.run(cd, ["blockMesh"], "blockMesh")
    vdir = foam.foam_to_vtk(cd, "0")
    T = {}

    def tick(k, t0):
        T[k] = round(time.perf_counter() - t0, 3)

    t = time.perf_counter(); internal = pv.read(vdir / "internal.vtu"); tick("read", t)  # noqa: E702
    aero = pv.read(vdir / "boundary" / "aerofoil.vtp")
    t = time.perf_counter(); a = internal.clip_box(CLIP_BOUNDS, invert=False, crinkle=True); tick("clip3d", t)  # noqa: E702
    t = time.perf_counter(); a = a.slice(normal="z", origin=(0, 0, 0.5), generate_triangles=False); tick("slice_clipped", t)  # noqa: E702,E501
    t = time.perf_counter(); s = internal.slice(normal="z", origin=(0, 0, 0.5), generate_triangles=False); tick("slice_full", t)  # noqa: E702,E501
    t = time.perf_counter(); b = s.clip_box(CLIP_BOUNDS, invert=False, crinkle=True); tick("clip2d", t)  # noqa: E702
    surf = aero.extract_surface().triangulate()
    t = time.perf_counter(); a.compute_implicit_distance(surf); tick("implicit_distance", t)  # noqa: E702
    pa, pb = np.asarray(a.points)[:, :2], np.asarray(b.points)[:, :2]
    sa = {tuple(np.round(p, 9)) for p in pa}
    sb = {tuple(np.round(p, 9)) for p in pb}
    out = {"timings": T, "n_clip_then_slice": len(pa), "n_slice_then_clip": len(pb),
           "same_point_set": sa == sb, "only_a": len(sa - sb), "only_b": len(sb - sa),
           "cells": int(internal.n_cells), "n_cells_a": int(a.n_cells), "n_cells_b": int(b.n_cells)}
    print(json.dumps(out, indent=1))
    return out


@app.function(image=cfd_image, cpu=2.0, memory=8192, timeout=1800)
def verify_fast_export(name: str) -> dict:
    """The fast mid plane export must give the same 2D mesh, the same inputs and the same
    force integration as the benchmark's clip then slice path."""
    import numpy as np
    from scipy.spatial import cKDTree
    _src()
    import pyvista as pv

    from neuraflow.aero.coefficients import predicted_coefficients
    from neuraflow.cfd import foam
    from neuraflow.cfd.case import AirfoilCase, build_case
    from neuraflow.cfd.export import export_airfrans, simulation_features

    case = AirfoilCase.from_name(name, n_proc=1)
    cd = Path("/tmp/w") / name
    build_case(case, cd)
    foam.run(cd, ["blockMesh"], "blockMesh")
    vdir = foam.foam_to_vtk(cd, "0")
    out = {"name": name}
    t = time.perf_counter(); export_airfrans(vdir, Path("/tmp/slow"), name, fast=False); out["slow_s"] = time.perf_counter() - t  # noqa: E702,E501
    t = time.perf_counter(); export_airfrans(vdir, Path("/tmp/fast"), name, fast=True); out["fast_s"] = time.perf_counter() - t  # noqa: E702,E501

    A = pv.read(f"/tmp/slow/{name}/{name}_internal.vtu")
    B = pv.read(f"/tmp/fast/{name}/{name}_internal.vtu")
    pa, pb = np.asarray(A.points)[:, :2], np.asarray(B.points)[:, :2]
    out["n_points"] = [len(pa), len(pb)]
    out["n_cells"] = [int(A.n_cells), int(B.n_cells)]
    out["cell_types"] = [sorted({int(c) for c in A.celltypes}), sorted({int(c) for c in B.celltypes})]

    def cellset(g):
        p = np.round(np.asarray(g.points)[:, :2], 10)
        cells = []
        for _ct, conn in g.cells_dict.items():
            for row in conn:
                cells.append(frozenset(map(tuple, p[row].tolist())))
        return set(cells)
    sa, sb = cellset(A), cellset(B)
    out["same_cells"] = sa == sb
    out["cells_only_slow"], out["cells_only_fast"] = len(sa - sb), len(sb - sa)

    tree = cKDTree(pb)
    dist, idx = tree.query(pa)
    out["max_point_distance"] = float(dist.max())
    for k in ("U", "p", "nut", "implicit_distance"):
        va, vb = np.asarray(A.point_data[k]), np.asarray(B.point_data[k])[idx]
        out[f"max_abs_diff_{k}"] = float(np.abs(va - vb).max())

    sim_a, ta = simulation_features(Path("/tmp/slow"), name)
    sim_b, tb = simulation_features(Path("/tmp/fast"), name)
    tb = tb[idx]
    out["max_abs_diff_inputs"] = float(np.abs(ta[:, :7] - tb[:, :7]).max())
    out["surface_mismatch"] = int((ta[:, 11] != tb[:, 11]).sum())

    # a smooth synthetic field with a boundary layer, integrated by the benchmark routine on both
    def synth(t):
        u_inf = sim_a.inlet_velocity
        f = np.tanh(t[:, 4] / 0.005)
        vel = np.stack([u_inf * np.cos(sim_a.angle_of_attack) * f, u_inf * np.sin(sim_a.angle_of_attack) * f], 1)
        p = (0.5 * u_inf ** 2) * np.sin(2 * t[:, 0]) * np.exp(-t[:, 4])
        return np.concatenate([vel, p[:, None], np.zeros((len(t), 1))], 1)
    ca = predicted_coefficients(sim_a, synth(ta))
    cb = predicted_coefficients(sim_b, synth(simulation_features(Path("/tmp/fast"), name)[1]))
    out["synthetic_cl"] = [ca.cl, cb.cl]
    out["synthetic_cd"] = [ca.cd, cb.cd]
    print(json.dumps(out, indent=1, default=float))
    return out


# --------------------------------------------------------------------------- entrypoints
@app.local_entrypoint()
def profile():
    profile_export.remote()


@app.local_entrypoint()
def study(spec_json: str, verify: bool = False, out: str = "", screening: str = "field"):
    """Run a study from a JSON spec file and save the result locally. --screening emulator screens
    with the coefficient emulator instead of the field surrogate (seconds instead of minutes)."""
    spec = json.loads(Path(spec_json).read_text())
    sid = spec.get("name", "study").replace(" ", "_")
    r = run_study_job.remote({"study_id": sid, "spec": spec, "verify_shortlist": verify, "screening": screening})
    dst = Path(out or f".runlogs/study_{sid}.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(r, indent=1, default=float))
    best = [t for t in r["trials"] if t["number"] in r["best"]]
    print("stopped:", r["stopped_because"], "| trials:", len(r["trials"]), "| cost $", r["cost_usd"])
    for t in best:
        print("best:", t["design"]["label"], "aoa", t["design"]["aoa_deg"], "Cl %.4f Cd %.5f L/D %.2f"
              % (t["cl"], t["cd"], t["ld"]))
    if r.get("recommendation"):
        print("recommendation (verified):", r["recommendation"])
    print("wrote", dst)


@app.local_entrypoint()
def verify_trials(study_json: str, trials: str = "", n_proc: int = 16, calibrator: str = ""):
    """Solve chosen trials of a saved study (default: its shortlist), merge them into the
    study's verification table, and rewrite the result and the report next to it.
    With --calibrator, trials screened before calibration existed get calibrated numbers
    and a bound check too."""
    _src_local()
    from neuraflow.verification.report import recommendation, study_report_md, verification_row
    cal = None
    if calibrator:
        from neuraflow.surrogate.calibration import load
        cal = load(calibrator)
    path = Path(study_json)
    d = json.loads(path.read_text())
    by = {t["number"]: t for t in d["trials"]}
    nums = [int(x) for x in trials.split(",")] if trials else list(d["shortlist"])
    sid = d["spec"]["name"].replace(" ", "_")
    from neuraflow.cfd.case import AirfoilCase
    from neuraflow.geometry.design_space import Design
    rows = {r["trial"]: r for r in d.get("verifications", []) if "verified" in r}
    nums = sorted(set(nums) | set(rows))     # earlier rows are re-read, so they get the same treatment
    pending = []
    for n in nums:
        des = Design.from_dict(by[n]["design"])
        name = AirfoilCase(des.section, des.flow).name
        try:      # a solve already on the volume (for example started by solve_names) is reused
            saved = b"".join(data.read_file(f"studies/{sid}/cfd/{name}/result.json"))
            rows[n] = verification_row(by[n], json.loads(saved), calibrator=cal)
            print("reused", name)
        except Exception:
            pending.append(by[n])
    if pending:
        print("solving", [t["number"] for t in pending])
        results = solve_many.remote([t["design"] for t in pending], f"studies/{sid}/cfd", n_proc)
        for trial, res in zip(pending, results):
            if "error_kind" in res:
                rows[trial["number"]] = {"trial": trial["number"], **res}
            else:
                rows[trial["number"]] = verification_row(trial, res, calibrator=cal)
    d["verifications"] = [rows[k] for k in sorted(rows)]
    d["recommendation"] = recommendation(d["verifications"], d["spec"])
    path.write_text(json.dumps(d, indent=1, default=float))
    path.with_suffix(".md").write_text(study_report_md(d))
    print(study_report_md(d))


def _src_local():
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


@app.local_entrypoint()
def solve_names(names: str, subdir: str = "verifications", n_proc: int = 16):
    """Solve benchmark style cases by name, in parallel; results land in <subdir>/<name>/result.json."""
    for r in solve_many.remote([{"name": n} for n in names.split(",")], subdir, n_proc):
        if "error_kind" in r:
            print("failed:", r["error_kind"], r["error"][:300])
            continue
        print(r["name"], "converged", r["converged"], "Cl %.4f Cd %.5f L/D %.2f" % (r["cl"], r["cd"], r["ld"]),
              "mesh_ok", r["mesh"]["mesh_ok"], "minutes %.1f" % (r.get("wall_seconds", 0) / 60))


@app.local_entrypoint()
def check_meshes(names: str):
    """modal run services/workers/studio_app.py::check_meshes --names "n1,n2" """
    for r in mesh_check.map([{"name": n} for n in names.split(",")]):
        print(r["name"], "mesh_ok", r["mesh_ok"], "cells", r["cells"], "expected", r["expected_cells"])
        for line in r["failed_checks"]:
            print("   ", line)
        print("\n".join("      " + l for l in r["log_tail"] if l.strip()))


@app.local_entrypoint()
def drivaer_probe():
    info = drivaer_fetch.remote()
    Path(".runlogs").mkdir(exist_ok=True)
    Path(".runlogs/drivaer_probe.json").write_text(json.dumps(info, indent=1, default=str))


@app.local_entrypoint()
def check_fast_export():
    names = ["airFoil2D_SST_85.752_6.341_0.382_6.715_8.448",
             "airFoil2D_SST_39.741_14.642_3.175_3.316_1.0_10.583",
             "airFoil2D_SST_65.202_-3.411_1.499_5.063_12.467"]
    for r in verify_fast_export.map(names):
        print(r["name"], "same_cells", r["same_cells"], "slow", round(r["slow_s"], 1), "fast", round(r["fast_s"], 1))


@app.local_entrypoint()
def screen_one(digits: str = "2 4 12", reynolds: float = 3.0e6, aoa: float = 4.0):
    r = screen_design.remote({"digits": [float(v) for v in digits.split()], "reynolds": reynolds,
                              "aoa_deg": aoa})
    print(json.dumps({k: r[k] for k in ("name", "cl", "cd", "ld", "flags", "forward_ms", "timings", "seconds")},
                     indent=1, default=float))


@app.local_entrypoint()
def screen_validation(rows_json: str, n: int = 12, out: str = ".runlogs/screen_validation.json"):
    """Run the Studio screening pipeline on AirfRANS test cases and compare with the Phase 3
    evaluation, which ran the same model on the benchmark's own files."""
    rows = json.loads(Path(rows_json).read_text())
    rows = sorted(rows, key=lambda r: r["name"])[:: max(1, len(rows) // n)][:n]
    results = list(screen_design.map([{"name": r["name"]} for r in rows], return_exceptions=True))
    table = []
    for r, s in zip(rows, results):
        if isinstance(s, Exception):
            table.append({"name": r["name"], "error": repr(s)})
            continue
        table.append({"name": r["name"], "cl_true": r["cl_true"], "cd_true": r["cd_true"],
                      "cl_pred_phase3": r["cl_pred"], "cd_pred_phase3": r["cd_pred"],
                      "cl_pred_studio": s["cl"], "cd_pred_studio": s["cd"],
                      "n_points": s["n_points"], "n_surface": s["n_surface"],
                      "seconds": s["seconds"], "timings": s["timings"], "flags": s["flags"]})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(table, indent=1, default=float))
    ok = [t for t in table if "error" not in t]
    if ok:
        import statistics as st
        dcl = [abs(t["cl_pred_studio"] - t["cl_pred_phase3"]) for t in ok]
        dcd = [abs(t["cd_pred_studio"] - t["cd_pred_phase3"]) / abs(t["cd_pred_phase3"]) for t in ok]
        print(f"{len(ok)} of {len(table)} cases; Studio vs Phase 3 predictions: "
              f"max |dCl| {max(dcl):.2e}, max rel dCd {max(dcd):.2e}; "
              f"median seconds per design {st.median(t['seconds'] for t in ok):.1f}")
    print("wrote", out)
