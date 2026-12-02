"""Run OpenFOAM utilities and the solver inside a container, and read what they report.

Designed for the opencfd/openfoam-run images (OpenFOAM v2112 for AirfRANS parity).
The OpenFOAM environment is sourced once and cached. MPI runs as root in
containers, so the Open MPI safety switches for that are set here, together with
the shared memory setting that avoids cross memory attach errors in containers.
"""
from __future__ import annotations

import glob
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path


class FoamError(RuntimeError):
    def __init__(self, step: str, log: Path | None, tail: str = ""):
        super().__init__(f"OpenFOAM step '{step}' failed. Log: {log}\n{tail}")
        self.step, self.log, self.tail = step, log, tail


@lru_cache(maxsize=1)
def openfoam_env() -> dict:
    """Environment of a shell that has sourced OpenFOAM's bashrc."""
    candidates = sorted(glob.glob("/usr/lib/openfoam/openfoam*/etc/bashrc")) + \
        sorted(glob.glob("/opt/openfoam*/etc/bashrc"))
    if not candidates:
        raise FoamError("environment", None, "no OpenFOAM bashrc found")
    bashrc = candidates[-1]
    out = subprocess.run(["bash", "-c", f"source {bashrc} >/dev/null 2>&1; env -0"],
                         capture_output=True, check=True).stdout
    env = dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item)
    env.update({
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        "OMPI_MCA_btl_vader_single_copy_mechanism": "none",
        "OMPI_MCA_rmaps_base_oversubscribe": "1",
    })
    return env


def _tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def run(case_dir: Path, args: list[str], log_name: str, timeout: float | None = None) -> float:
    """Run one OpenFOAM command in the case directory, logging to log.<name>. Returns seconds."""
    log = Path(case_dir) / f"log.{log_name}"
    t0 = time.perf_counter()
    with open(log, "w") as fh:
        proc = subprocess.run(args, cwd=case_dir, env=openfoam_env(), stdout=fh,
                              stderr=subprocess.STDOUT, timeout=timeout)
    if proc.returncode != 0:
        raise FoamError(log_name, log, _tail(log))
    return time.perf_counter() - t0


# --------------------------------------------------------------------------- mesh
@dataclass
class MeshReport:
    cells: int
    points: int
    faces: int
    mesh_ok: bool
    max_non_orthogonality: float | None
    max_skewness: float | None
    max_aspect_ratio: float | None
    seconds: float
    failed_checks: list = field(default_factory=list)    # checkMesh lines starting with ***


BENIGN_CHECKS = ("High aspect ratio cells",)


def mesh_quality(report: "MeshReport") -> str:
    """'ok' when checkMesh passes; 'acceptable' when the only failed check is cell aspect
    ratio, which wall resolved meshes with a 2 micrometre first cell routinely exceed
    (checkMesh flags anything above 1000, and benchmark meshes reach about 1250); 'bad'
    for anything else (volumes, orientation, pyramids, skewness, non orthogonality)."""
    if report.mesh_ok:
        return "ok"
    failed = [c for c in report.failed_checks if not c.startswith("***Writing")]
    if failed and all(any(b in c for b in BENIGN_CHECKS) for c in failed):
        return "acceptable"
    return "bad"


def check_mesh_report(log: Path, seconds: float) -> MeshReport:
    text = log.read_text(errors="replace")

    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    failed = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("***")]
    return MeshReport(
        cells=grab(r"cells:\s+(\d+)", int) or 0,
        points=grab(r"points:\s+(\d+)", int) or 0,
        faces=grab(r"faces:\s+(\d+)", int) or 0,
        mesh_ok="Mesh OK." in text,
        max_non_orthogonality=grab(r"Mesh non-orthogonality Max:\s+([0-9.eE+-]+)"),
        max_skewness=grab(r"Max skewness = ([0-9.eE+-]+)"),
        max_aspect_ratio=grab(r"Max aspect ratio = ([0-9.eE+-]+)"),
        seconds=seconds,
        failed_checks=failed,
    )


def mesh(case_dir: Path) -> MeshReport:
    t = run(case_dir, ["blockMesh"], "blockMesh", timeout=1800)
    t += run(case_dir, ["checkMesh"], "checkMesh", timeout=1800)
    return check_mesh_report(Path(case_dir) / "log.checkMesh", t)


# --------------------------------------------------------------------------- solve
@dataclass
class SolveReport:
    iterations: int
    seconds: float
    n_proc: int
    final_residuals: dict = field(default_factory=dict)
    execution_time_s: float | None = None
    resumed_from: int = 0                  # iteration a pre empted run resumed from, 0 if none


def parse_solver_log(log: Path) -> tuple[int, dict, float | None]:
    """Last iteration number, the initial residuals of the last iteration, and
    OpenFOAM's own ExecutionTime."""
    last_time, residuals, exec_time = 0, {}, None
    current: dict = {}
    rx_time = re.compile(r"^Time = (\d+)")
    rx_res = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")
    rx_exec = re.compile(r"ExecutionTime = ([0-9.eE+-]+) s")
    with open(log, errors="replace") as fh:
        for line in fh:
            m = rx_time.match(line)
            if m:
                if current:
                    residuals = current
                current = {}
                last_time = int(m.group(1))
                continue
            m = rx_res.search(line)
            if m:
                current.setdefault(m.group(1), float(m.group(2)))   # first solve of the iteration
                continue
            m = rx_exec.search(line)
            if m:
                exec_time = float(m.group(1))
    if current:
        residuals = current
    return last_time, residuals, exec_time


def solve(case_dir: Path, n_proc: int, timeout: float | None = None) -> SolveReport:
    case_dir = Path(case_dir)
    t0 = time.perf_counter()
    if n_proc > 1:
        run(case_dir, ["decomposePar", "-force"], "decomposePar", timeout=1800)
        run(case_dir, ["mpirun", "-np", str(n_proc), "--bind-to", "none",
                       "simpleFoam", "-parallel"], "simpleFoam", timeout=timeout)
        run(case_dir, ["reconstructPar", "-latestTime"], "reconstructPar", timeout=1800)
        for d in case_dir.glob("processor*"):
            shutil.rmtree(d, ignore_errors=True)
    else:
        run(case_dir, ["simpleFoam"], "simpleFoam", timeout=timeout)
    it, res, ex = parse_solver_log(case_dir / "log.simpleFoam")
    return SolveReport(iterations=it, seconds=time.perf_counter() - t0, n_proc=n_proc,
                       final_residuals=res, execution_time_s=ex)


class SimulatedPreemption(RuntimeError):
    """Raised by solve_resumable's fault injection hook (tests and smoke runs only)."""


def solve_resumable(case_dir: Path, n_proc: int, ckpt, timeout: float | None = None,
                    poll: float = 20.0, crash_after: int | None = None) -> SolveReport:
    """Parallel simpleFoam that survives pre emption: periodic binary writes are copied
    to persistent storage by `ckpt` (neuraflow.cfd.checkpoint.Checkpointer), and a fresh
    case built from the same design resumes from the latest checkpoint.

    crash_after injects a fault: once a checkpoint at or past that iteration is saved,
    the solver is killed and SimulatedPreemption raised, as a pre emption would."""
    from neuraflow.cfd.checkpoint import (
        enable_periodic_writes,
        last_logged_iteration,
        numeric_dirs,
        set_start_from_latest,
    )
    case_dir = Path(case_dir)
    t0 = time.perf_counter()
    enable_periodic_writes(case_dir, ckpt.every)
    resumed = ckpt.restore(case_dir, n_proc)
    if resumed is None:
        run(case_dir, ["decomposePar", "-force"], "decomposePar", timeout=1800)
    else:
        set_start_from_latest(case_dir)
    log = case_dir / "log.simpleFoam"
    with open(log, "w") as fh:
        proc = subprocess.Popen(["mpirun", "-np", str(n_proc), "--bind-to", "none", "simpleFoam", "-parallel"],
                                cwd=case_dir, env=openfoam_env(), stdout=fh, stderr=subprocess.STDOUT)
        saved = resumed or 0
        while proc.poll() is None:
            time.sleep(poll)
            if timeout and time.perf_counter() - t0 > timeout:
                proc.kill()
                raise FoamError("simpleFoam", log, "timeout")
            current = last_logged_iteration(log)
            ready = [t for t in numeric_dirs(case_dir / "processor0") if saved < t < current]
            if ready:
                t = max(ready)
                if all((case_dir / f"processor{i}" / str(t)).exists() for i in range(n_proc)):
                    ckpt.save(case_dir, t, n_proc)
                    saved = t
                    if crash_after is not None and saved >= crash_after:
                        proc.kill()
                        proc.wait()
                        raise SimulatedPreemption(f"killed after the checkpoint at {saved}")
    if proc.returncode != 0:
        raise FoamError("simpleFoam", log, _tail(log))
    run(case_dir, ["reconstructPar", "-latestTime"], "reconstructPar", timeout=1800)
    for d in case_dir.glob("processor*"):
        shutil.rmtree(d, ignore_errors=True)
    it, res, ex = parse_solver_log(log)
    return SolveReport(iterations=it, seconds=time.perf_counter() - t0, n_proc=n_proc,
                       final_residuals=res, execution_time_s=ex, resumed_from=resumed or 0)


# --------------------------------------------------------------------------- results
def read_force_coefficients(case_dir: Path) -> dict:
    """Read OpenFOAM's forceCoeffs history (postProcessing/forceCoeffs1/0/coefficient.dat).
    Returns the final Cd and Cl and how much they moved over the last 1000 iterations,
    which is the convergence criterion the benchmark used."""
    import numpy as np

    files = _by_start_time(Path(case_dir).glob("postProcessing/forceCoeffs1/*/coefficient*.dat"))
    if not files:
        raise FoamError("forceCoeffs", None, "no coefficient.dat written")
    names: list[str] = []
    by_time: dict[float, list[float]] = {}
    for f in files:                       # a resumed run starts a new folder; its rows win
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("#"):
                parts = line[1:].split()
                if parts and parts[0] == "Time":
                    names = parts
                continue
            if line.strip() and names:
                row = [float(v) for v in line.split()]
                by_time[row[names.index("Time")]] = row
    col = {n: i for i, n in enumerate(names)}
    data = np.array([by_time[t] for t in sorted(by_time)])
    out = {"iterations": int(data[-1, col["Time"]])}
    for key in ("Cd", "Cl", "CmPitch"):
        if key in col:
            series = data[:, col[key]]
            out[key] = float(series[-1])
            window = series[-1000:] if len(series) >= 1000 else series
            ref = abs(series[-1]) if abs(series[-1]) > 1e-12 else 1.0
            out[key + "_range_last_1000_rel"] = float((window.max() - window.min()) / ref)
    return out


def read_yplus(case_dir: Path) -> dict | None:
    """Aerofoil y+ written by the yPlus function object at the last write time."""
    last = None
    for f in _by_start_time(Path(case_dir).glob("postProcessing/yplus/*/yPlus*.dat")):
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 5 and parts[1] == "aerofoil":
                last = {"min": float(parts[2]), "max": float(parts[3]), "mean": float(parts[4])}
    return last


def _by_start_time(files) -> list[Path]:
    """postProcessing/<object>/<start time>/<file>, ordered by start time as a number
    (a plain sort puts 10000 before 2500)."""
    def key(p: Path):
        try:
            return (float(p.parent.name), p.name)
        except ValueError:
            return (float("inf"), p.name)
    return sorted(files, key=key)


def foam_to_vtk(case_dir: Path, time_arg: str = "latest", fields: tuple[str, ...] = ("p", "U", "nut")) -> Path:
    """Write VTK for one time. time_arg 'latest' or a time such as '0'. Returns the VTK
    folder of that time, which holds internal.vtu and boundary/*.vtp."""
    args = ["foamToVTK", "-fields", "(" + " ".join(fields) + ")"]
    args += ["-latestTime"] if time_arg == "latest" else ["-time", time_arg]
    run(case_dir, args, "foamToVTK", timeout=1800)
    internals = sorted(Path(case_dir).glob("VTK/*/internal.vtu"), key=lambda p: p.stat().st_mtime)
    if not internals:
        raise FoamError("foamToVTK", Path(case_dir) / "log.foamToVTK", "no internal.vtu written")
    return internals[-1].parent


def report_dict(obj) -> dict:
    return asdict(obj)
