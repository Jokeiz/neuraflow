"""How long does OpenFOAM need to reach a given drag accuracy? Reads the force histories and solver
logs of every CFD verification on the Modal volume (studies/*/cfd/<case>/openfoam) and writes, per
case, the wall time after which the drag stays within X percent of its converged value.

    python -m modal run 7_Code/speed/modal_cfd_histories.py

Writes NeuraFlow_Studio/docs/results/evals/cfd_convergence.json. Costs a few cents of CPU.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
app = modal.App("neuraflow-cfd-histories", image=modal.Image.debian_slim(python_version="3.11").pip_install("numpy<2.2"))
data = modal.Volume.from_name("neuraflow-studio-data")
LEVELS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.033, 0.05, 0.1, 0.2]


@app.function(volumes={"/data": data}, timeout=1800, cpu=2.0)
def histories():
    import glob
    import json
    import re

    import numpy as np
    out = []
    for d in sorted(glob.glob("/data/studies/*/cfd/*/openfoam")):
        case = os.path.basename(os.path.dirname(d))
        study = d.split("/")[3]
        coef = sorted(glob.glob(d + "/coefficient*.dat"))
        if not coef:
            continue
        rows = []
        head = None
        for f in coef:
            for line in open(f):
                if line.startswith("#"):
                    if "Cd" in line and "Time" in line:
                        head = line[1:].split()
                    continue
                parts = line.split()
                if len(parts) > 3:
                    try:
                        rows.append([float(v) for v in parts])
                    except ValueError:
                        pass
        if not rows or head is None:
            continue
        A = np.array(rows)
        A = A[np.argsort(A[:, 0], kind="stable")]
        _, keep = np.unique(A[:, 0], return_index=True)
        A = A[keep]
        it, cd, cl = A[:, 0], A[:, head.index("Cd")], A[:, head.index("Cl")]
        # wall time per iteration from the solver log (ExecutionTime after each Time = n)
        exec_t = {}
        log = d + "/log.simpleFoam"
        if os.path.exists(log):
            cur = None
            for line in open(log, errors="ignore"):
                if line.startswith("Time = "):
                    try:
                        cur = float(line.split("=")[1])
                    except ValueError:
                        cur = None
                elif line.startswith("ExecutionTime") and cur is not None:
                    m = re.search(r"ExecutionTime = ([0-9.eE+-]+)", line)
                    if m:
                        exec_t[cur] = float(m.group(1))
        res = json.load(open(os.path.dirname(d) + "/result.json")) if os.path.exists(os.path.dirname(d) + "/result.json") else {}
        wall = res.get("wall_seconds")
        if exec_t:
            ts = np.array(sorted(exec_t))
            te = np.array([exec_t[t] for t in ts])
            t_of_it = np.interp(it, ts, te)
        else:
            t_of_it = it / it[-1] * (wall or 0)
        cd_f, cl_f = float(np.mean(cd[-1000:])), float(np.mean(cl[-1000:]))
        rel = np.abs(cd / cd_f - 1)
        stay = {}
        for lv in LEVELS:
            bad = np.nonzero(rel > lv)[0]
            k = 0 if len(bad) == 0 else min(bad[-1] + 1, len(it) - 1)
            stay[str(lv)] = dict(iteration=int(it[k]), seconds=float(t_of_it[k]))
        sub = np.unique(np.concatenate([np.arange(0, len(it), max(1, len(it) // 400)), [len(it) - 1]]))
        out.append(dict(study=study, case=case, iterations=int(it[-1]), solver_seconds=float(t_of_it[-1]),
                        wall_seconds=wall, cd_final=cd_f, cl_final=cl_f, within=stay,
                        curve=dict(it=it[sub].astype(int).tolist(), t=t_of_it[sub].round(2).tolist(),
                                   cd=cd[sub].round(6).tolist(), cl=cl[sub].round(5).tolist()),
                        log_found=bool(exec_t)))
        print(study, case, int(it[-1]), "iterations", f"{t_of_it[-1] / 60:.1f} min", {k: round(v['seconds'] / 60, 2) for k, v in stay.items()})
    return out


@app.local_entrypoint()
def main():
    import json
    res = histories.remote()
    path = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals", "cfd_convergence.json")
    with open(path, "w") as f:
        json.dump(dict(levels=LEVELS, cases=res), f, indent=1)
    print("wrote", path, len(res), "cases")
