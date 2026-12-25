"""Status of a running or finished 3D wing case on Modal (services/workers/wing3d_app.py).

    python scripts/wing3d_status.py winner_coarse [--fetch]
    python scripts/wing3d_status.py --local .runlogs/wing3d_winner_coarse

Prints the elapsed time, the last solver iteration with its residuals and force coefficients, and the mesh
summary, from the progress copies the worker writes to the volume every two minutes. --fetch also downloads
result.json (when the case has finished), the wing surface and the solver log to .runlogs/wing3d_<label>;
--local then recomputes the surface numbers and the pressure and viscous parts of the forces with the current
neuraflow.wing3d.cfd3d (19 December 2026: the shear sampled next to wall functions has a spurious normal part, so
the loading comes from the pressure and the totals from forceCoeffs1) and saves
docs/results/wings3d/cfd_<label>.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOL = "neuraflow-studio-data"


def get(remote: str, local: Path) -> bool:
    r = subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", VOL, remote, str(local)],
                       capture_output=True, text=True)
    return r.returncode == 0


def download(res: dict, base: str) -> Path:
    """result.json's companions on the volume: the solver log and the wing surface, into .runlogs/wing3d_<label>.
    Each download is its own small process (on 19 December the laptop ran short of memory when a parent process
    that had loaded numpy and pyvista started the Modal client)."""
    local = ROOT / ".runlogs" / f"wing3d_{res['label']}"
    local.mkdir(parents=True, exist_ok=True)
    (local / "result.json").write_text(json.dumps(res))
    get(f"{base}/progress/log.simpleFoam", local / "log.simpleFoam")
    if res.get("iterations"):
        get(f"{base}/wingSurface/{res['iterations']}/wing.vtp", local / "wing.vtp")
    return local


def recompute_local(folder: Path) -> dict:
    """The surface integral and the force split from result.json, log.simpleFoam and wing.vtp in one folder."""
    sys.path.insert(0, str(ROOT / "src"))
    import datetime as dt

    from neuraflow.wing3d.cfd3d import Wing3DCase, integrate_surface, read_force_split
    from neuraflow.wing3d.geometry import Wing
    folder = Path(folder)
    res = json.loads((folder / "result.json").read_text())
    if (folder / "log.simpleFoam").exists():
        res["force_split"] = read_force_split(folder / "log.simpleFoam")
    if (folder / "wing.vtp").exists():
        import pyvista as pv
        c = res["case"]
        case = Wing3DCase(Wing.from_dict(c["wing"]), alpha_deg=c["alpha_deg"], speed=c["speed"], nu=c["nu"],
                          n_bins=c.get("n_bins", 40))
        res["surface"] = integrate_surface(pv.read(folder / "wing.vtp"), case)
        res["surface_recomputed"] = dt.date.today().isoformat()
    out = ROOT / "docs" / "results" / "wings3d" / f"cfd_{res['label']}.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label", nargs="?")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--local", help="recompute from a downloaded folder (result.json, log.simpleFoam, wing.vtp)")
    a = ap.parse_args()
    if a.local:
        recompute_local(Path(a.local))
        return
    if not a.label:
        ap.error("give a label, or --local <folder>")
    tmp = Path(tempfile.mkdtemp())
    base = f"wing3d/{a.label}"
    if get(f"{base}/result.json", tmp / "result.json"):
        res = json.loads((tmp / "result.json").read_text())
        print("finished:", json.dumps({k: res.get(k) for k in ("wall_seconds", "iterations", "error")}))
        print("forces:", json.dumps(res.get("force_coeffs")))
        s = res.get("surface", {})
        print("surface:", json.dumps({k: v for k, v in s.items() if k != "span"}))
        print("mesh:", json.dumps(res.get("mesh")), "layers:", json.dumps(res.get("layers")))
        if a.fetch:
            folder = download(res, base)
            print(f"downloaded to {folder}; now run: python scripts/wing3d_status.py --local {folder}")
        return
    if get(f"{base}/result_failed.json", tmp / "failed.json"):
        print("FAILED:", json.loads((tmp / "failed.json").read_text()).get("error", "")[-1500:])
        return
    for name in ("elapsed.txt", "log.simpleFoam", "log.snappyHexMesh", "log.checkMesh", "log.potentialFoam"):
        get(f"{base}/progress/{name}", tmp / name)
    el = tmp / "elapsed.txt"
    print("elapsed:", el.read_text().strip() if el.exists() else "no progress copy yet")
    sf = tmp / "log.simpleFoam"
    if sf.exists():
        t = sf.read_text(errors="replace")
        its = re.findall(r"^Time = (\d+)", t, re.M)
        res = dict(re.findall(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)", t.split("Time = ")[-1]))
        cd = re.findall(r"^\s+Cd\s*:\s*([0-9.eE+-]+)", t, re.M)
        cl = re.findall(r"^\s+Cl\s*:\s*([0-9.eE+-]+)", t, re.M)
        ex = re.findall(r"ExecutionTime = ([0-9.]+) s", t)
        print("iteration:", its[-1] if its else "-", "residuals:", res)
        print("Cd, Cl:", cd[-1] if cd else "-", cl[-1] if cl else "-", "execution time:", ex[-1] if ex else "-")
    else:
        for name in ("log.snappyHexMesh", "log.potentialFoam"):
            fp = tmp / name
            if fp.exists():
                print(f"--- {name} (tail)")
                print("\n".join(fp.read_text(errors="replace").splitlines()[-6:]))
    cm = tmp / "log.checkMesh"
    if cm.exists():
        t = cm.read_text(errors="replace")
        print("mesh:", re.findall(r"^\s*cells:\s+(\d+)", t, re.M)[-1:] or "-", "Mesh OK" if "Mesh OK" in t else
              " ".join(re.findall(r"Failed \d+ mesh checks", t)))


if __name__ == "__main__":
    main()
