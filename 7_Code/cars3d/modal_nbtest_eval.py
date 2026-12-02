"""Test the evaluation notebook and the resume fix on one T4 against the synthetic fixture, before spending a
Kaggle GPU session.

    python -m modal run 7_Code/cars3d/modal_nbtest_eval.py

1. The training notebook runs once (tiny model, short budget) and writes ckpt/best.pt and ckpt/last.pt.
2. It runs again with the first output attached and a budget too short to beat the first best, which is how
   the third run failed on Kaggle (no best.pt of its own at the test). With the fix it copies the best weights.
3. The evaluation notebook runs with the first output attached as the second run and the second session's
   last weights attached as the private dataset of the third run.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libxrender1")
         .pip_install("torch==2.5.1", "numpy<2.2", "scipy", "vtk")
         .add_local_dir(os.path.join(HERE, "fixture"), "/fixture")
         .add_local_file(os.path.join(ROOT, "4_Notebooks", "DrivAerNet_Transolver.ipynb"), "/nb/train.ipynb")
         .add_local_file(os.path.join(ROOT, "4_Notebooks", "DrivAerNet_Transolver_Eval.ipynb"), "/nb/eval.ipynb"))
app = modal.App("neuraflow-cars3d-nbtest-eval", image=image)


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


def clean(keep):
    import __main__
    for k in list(__main__.__dict__):
        if k not in keep:
            del __main__.__dict__[k]


@app.function(gpu="T4", timeout=2400)
def nbtest():
    import glob
    import json
    import shutil
    import __main__
    keep = set(__main__.__dict__)
    env = dict(NF_BUDGET_H="0.07", NF_TAIL_H="0.02", NF_NPTS="2000", NF_VAL="4", NF_FULLRES="5",
               NF_D="64", NF_L="2")
    # 1. first training session
    b1 = "/k1"
    shutil.copytree("/fixture/input/prep", f"{b1}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{b1}/input/raw")
    os.makedirs(f"{b1}/working", exist_ok=True)
    ok1 = run_notebook("/nb/train.ipynb", env, {"/kaggle/": f"{b1}/"})
    # 2. resumed session too short to beat the first best (one tiny epoch at a low learning rate)
    clean(keep)
    b2 = "/k2"
    shutil.copytree("/fixture/input/prep", f"{b2}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{b2}/input/raw")
    shutil.copytree(f"{b1}/working", f"{b2}/input/previous")
    os.makedirs(f"{b2}/working", exist_ok=True)
    ok2 = run_notebook("/nb/train.ipynb", dict(env, NF_BUDGET_H="0.03", NF_TAIL_H="0.025", NF_LR="1e-9"),
                       {"/kaggle/": f"{b2}/"})
    best2 = os.path.exists(f"{b2}/working/ckpt/best.pt")
    m2 = json.load(open(f"{b2}/working/metrics.json")) if os.path.exists(f"{b2}/working/metrics.json") else None
    # 3. evaluation notebook: first output as the second run, second session's last weights as the third run
    clean(keep)
    b3 = "/k3"
    shutil.copytree("/fixture/input/prep", f"{b3}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{b3}/input/raw")
    shutil.copytree(f"{b1}/working", f"{b3}/input/neuraflow-drivaernet-transolver")
    os.makedirs(f"{b3}/input/neuraflow-transolver-v3-ckpt/ckpt", exist_ok=True)
    shutil.copyfile(f"{b2}/working/ckpt/last.pt", f"{b3}/input/neuraflow-transolver-v3-ckpt/ckpt/last.pt")
    os.makedirs(f"{b3}/working", exist_ok=True)
    ok3 = run_notebook("/nb/eval.ipynb", env, {"/kaggle/": f"{b3}/"})
    m3 = json.load(open(f"{b3}/working/metrics.json")) if os.path.exists(f"{b3}/working/metrics.json") else None
    files3 = sorted(f.replace(b3, "") for f in glob.glob(f"{b3}/working/**", recursive=True))
    return dict(ok1=ok1, ok2=ok2, best_written_on_resume=best2, ok3=ok3, files3=files3,
                m2={k: m2[k] for k in ("epochs", "best_val_rel_l2", "test")} if m2 else None,
                m3={k: m3.get(k) for k in ("chosen", "validation", "test", "test_baseline", "full_res", "speed",
                                           "epochs", "best_val_rel_l2", "val_chosen")} if m3 else None)


@app.local_entrypoint()
def main():
    import json
    res = nbtest.remote()
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, "logs", "nbtest_eval.json"), "w") as f:
        json.dump(res, f, indent=1)
