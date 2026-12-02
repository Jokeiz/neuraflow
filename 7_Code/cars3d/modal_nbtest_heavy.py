"""Test the heavy model notebook (DrivAerNet_Transolver_L.ipynb) on one T4 against the synthetic fixture
before spending two Kaggle sessions on it.

    python -m modal run 7_Code/cars3d/modal_nbtest_heavy.py

1. Session one runs with a tiny model and a short budget, with one schedule planned over two sessions.
2. Session two runs with session one's output attached as an input: it must resume, continue the same learning
   rate curve (no restart at the peak) and still find best weights for the test.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libxrender1")
         .pip_install("torch==2.5.1", "numpy<2.2", "scipy", "vtk")
         .add_local_dir(os.path.join(HERE, "fixture"), "/fixture")
         .add_local_file(os.path.join(ROOT, "4_Notebooks", "DrivAerNet_Transolver_L.ipynb"), "/nb/heavy.ipynb"))
app = modal.App("neuraflow-cars3d-nbtest-heavy", image=image)


def run_notebook(path, env, mapping, log):
    import __main__
    import contextlib
    import io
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
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"cell{i}", "exec"), ns)
        except Exception:
            log.append(buf.getvalue()[-3000:])
            log.append(traceback.format_exc()[-3000:])
            return False
        out = buf.getvalue()      # the head holds the schedule line of the training cell, the tail its last epochs
        log.append(out if len(out) <= 3000 else out[:1500] + "\n...\n" + out[-1500:])
    return True


def clean(keep):
    import __main__
    for k in list(__main__.__dict__):
        if k not in keep:
            del __main__.__dict__[k]


@app.function(gpu="T4", timeout=2400)
def nbtest():
    import json
    import re
    import shutil
    import __main__
    keep = set(__main__.__dict__)
    env = dict(NF_D="64", NF_L="2", NF_NPTS="2000", NF_VAL="4", NF_FULLRES="5", NF_BUDGET_H="0.06",
               NF_TAIL_H="0.02", NF_TOTAL_H="0.08", NF_LR="3e-4")
    logs1, logs2 = [], []
    b1 = "/k1"
    shutil.copytree("/fixture/input/prep", f"{b1}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{b1}/input/raw")
    os.makedirs(f"{b1}/working", exist_ok=True)
    ok1 = run_notebook("/nb/heavy.ipynb", env, {"/kaggle/": f"{b1}/"}, logs1)
    m1 = json.load(open(f"{b1}/working/metrics.json")) if os.path.exists(f"{b1}/working/metrics.json") else None
    clean(keep)
    # make session one look like the heavier model's first full session (12 November 2026), which halved its
    # peak rate and whose checkpoint does not store the factor: session two must find it and go on at half
    import torch
    p = f"{b1}/working/ckpt/last.pt"
    halved = os.path.exists(p)
    if halved:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["state"].pop("lr_scale", None)
        ck["state"]["history"][-1]["lr"] *= 0.5
        torch.save(ck, p)
    b2 = "/k2"
    shutil.copytree("/fixture/input/prep", f"{b2}/input/prep")
    shutil.copytree("/fixture/input/raw", f"{b2}/input/raw")
    shutil.copytree(f"{b1}/working", f"{b2}/input/previous")
    os.makedirs(f"{b2}/working", exist_ok=True)
    ok2 = run_notebook("/nb/heavy.ipynb", env, {"/kaggle/": f"{b2}/"}, logs2)
    m2 = json.load(open(f"{b2}/working/metrics.json")) if os.path.exists(f"{b2}/working/metrics.json") else None
    text1, text2 = "\n".join(logs1), "\n".join(logs2)
    lrs1 = [float(x) for x in re.findall(r'"lr": ([0-9.e-]+)', text1)]
    lrs2 = [float(x) for x in re.findall(r'"lr": ([0-9.e-]+)', text2)]
    sched = [l for l in text2.split("\n") if "one schedule over" in l][:1]
    return dict(ok1=ok1, ok2=ok2, resumed="resumed from" in text2, schedule_line=sched, lrs1=lrs1, lrs2=lrs2,
                halved_peak_carried=bool(halved and sched and "peak learning rate 1.5e-04" in sched[0]),
                # the schedule never goes below 0.02 of its peak, so a rate under 0.02 * NF_LR shows a lower peak
                below_full_floor=bool(lrs2 and min(lrs2) < 0.02 * float(env["NF_LR"])),
                best_in_session2=os.path.exists(f"{b2}/working/ckpt/best.pt"),
                m1={k: m1.get(k) for k in ("params", "epochs", "best_val_rel_l2", "cfg")} if m1 else None,
                m2={k: m2.get(k) for k in ("params", "epochs", "best_val_rel_l2", "test")} if m2 else None,
                tail1=text1[-2500:], tail2=text2[-2500:])


@app.local_entrypoint()
def main():
    import json
    res = nbtest.remote()
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("tail")}, indent=1))
    if not (res["ok1"] and res["ok2"]):
        print(res["tail1"][-1500:])
        print(res["tail2"][-1500:])
    with open(os.path.join(HERE, "logs", "nbtest_heavy.json"), "w") as f:
        json.dump(res, f, indent=1)
