"""Run the whole Kaggle training notebook on one T4 against a small synthetic fixture (27 fake cars made
by the prep notebook's own code), with a five minute budget, before spending a Kaggle GPU session on it.

    python -m modal run 7_Code/cars3d/modal_nbtest.py

Every code cell runs unchanged, except that /kaggle is mapped to a folder in the container. Then the
notebook runs a second time with the first run's output attached, to check that it resumes.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libxrender1")
         .pip_install("torch==2.5.1", "numpy<2.2", "scipy", "vtk")
         .add_local_dir(os.path.join(HERE, "fixture"), "/fixture")
         .add_local_file(os.path.join(ROOT, "4_Notebooks", "DrivAerNet_Transolver.ipynb"), "/nb/train.ipynb"))
app = modal.App("neuraflow-cars3d-nbtest", image=image)


def run_notebook(path, env, mapping):
    import __main__
    import json
    import traceback
    nb = json.load(open(path))
    os.environ.update(env)
    ns = __main__.__dict__
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        for a, b in mapping.items():
            src = src.replace(a, b)
        print(f"----- cell {i}", flush=True)
        try:
            exec(compile(src, f"cell{i}", "exec"), ns)
        except Exception:
            traceback.print_exc()
            return False
    return True


@app.function(gpu="T4", timeout=1800)
def nbtest():
    import glob
    import json
    import shutil
    import __main__
    keep = set(__main__.__dict__)
    env = dict(NF_BUDGET_H="0.07", NF_TAIL_H="0.02", NF_NPTS="2000", NF_VAL="4", NF_FULLRES="5",
               NF_D="64", NF_L="2")
    base = "/k1"
    shutil.copytree("/fixture/input/prep", f"{base}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{base}/input/raw")
    os.makedirs(f"{base}/working", exist_ok=True)
    ok1 = run_notebook("/nb/train.ipynb", env, {"/kaggle/": f"{base}/"})
    out1 = sorted(glob.glob(f"{base}/working/**", recursive=True))
    m1 = json.load(open(f"{base}/working/metrics.json")) if os.path.exists(f"{base}/working/metrics.json") else None
    # second session: attach the first session's output, as on Kaggle, and resume
    base2 = "/k2"
    shutil.copytree("/fixture/input/prep", f"{base2}/input/prep")
    shutil.copytree(f"{base}/working", f"{base2}/input/previous")
    os.makedirs(f"{base2}/working", exist_ok=True)
    for k in list(__main__.__dict__):
        if k not in keep:
            del __main__.__dict__[k]
    ok2 = run_notebook("/nb/train.ipynb", dict(env, NF_BUDGET_H="0.05"), {"/kaggle/": f"{base2}/"})
    m2 = json.load(open(f"{base2}/working/metrics.json")) if os.path.exists(f"{base2}/working/metrics.json") else None
    return dict(ok1=ok1, ok2=ok2, files1=[f.replace(base, "") for f in out1],
                m1={k: m1[k] for k in ("params", "epochs", "best_val_rel_l2", "test", "full_res", "speed")} if m1 else None,
                m2={k: m2[k] for k in ("epochs", "best_val_rel_l2")} if m2 else None)


@app.local_entrypoint()
def main():
    import json
    res = nbtest.remote()
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, "logs", "nbtest.json"), "w") as f:
        json.dump(res, f, indent=1)
