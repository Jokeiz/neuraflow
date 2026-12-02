"""Why did the heavy car model run out of memory on Kaggle, and does the fix hold?

The first Kaggle session of the heavier model (width 512, 16 layers) stopped after 39 minutes with a CUDA
out of memory error on GPU 0, in the forward pass of an ordinary training step, with 14.0 GB allocated; the
sizing run had measured 9.7 GB for a step. This runs the same training step on Modal with Kaggle's torch
version, one car of 32,000 points a GPU (one T4 by default; NF_MEMTEST_GPU=T4:2 adds DataParallel over two,
as on Kaggle), and measures the memory of every step, with one target made not finite on purpose:

    old    the training loop as it was: a step whose loss is not finite is skipped, but its loss tensor,
           and with it the graph of that forward pass, lives on through the next forward pass
    fixed  cars3d_core.train_step: nothing of the graph outlives the step

    python -m modal run 7_Code/cars3d/modal_memtest.py

A few cents (two T4 for a few minutes). Writes logs/memtest_heavy.json.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy")
         .add_local_file(os.path.join(HERE, "cars3d_core.py"), "/root/cars3d_core.py"))
app = modal.App("neuraflow-cars3d-memtest", image=image)


GPU = os.environ.get("NF_MEMTEST_GPU", "T4")       # "T4:2" reproduces Kaggle's two GPUs when Modal has a pair free


@app.function(gpu=GPU, timeout=1500)
def memtest(variant: str, d: int = 512, layers: int = 16, npts: int = 32000, steps: int = 10, inject_at: int = 5):
    import sys

    import numpy as np
    import torch
    import torch.nn as nn
    sys.path.insert(0, "/root")
    import cars3d_core as C

    dev = torch.device("cuda")
    ngpu = torch.cuda.device_count()
    torch.manual_seed(0)
    model = C.build_model(torch, nn, d=d, layers=layers).to(dev)
    net = nn.DataParallel(model) if ngpu > 1 else model
    B = max(1, ngpu)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(0)
    gb = 2 ** 30
    out = {"variant": variant, "torch": str(torch.__version__), "cfg": dict(d=d, layers=layers, npts=npts),
           "gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)],
           "total_gb": [round(torch.cuda.get_device_properties(i).total_memory / gb, 2) for i in range(ngpu)],
           "params": sum(p.numel() for p in model.parameters()), "steps": []}
    loss = None
    for step in range(steps):
        X = rng.normal(size=(B, npts, 6)).astype(np.float32)
        Y = rng.normal(size=(B, npts)).astype(np.float32)
        if step == inject_at:
            Y[0, 0] = np.nan                       # one bad target: the loss of this step is not finite
        xb, yb = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
        for i in range(ngpu):
            torch.cuda.reset_peak_memory_stats(i)
        before = [torch.cuda.memory_allocated(i) / gb for i in range(ngpu)]
        try:
            if variant == "fixed":
                val = C.train_step(torch, net, model, opt, scaler, xb, yb)
            else:                                  # the loop as it was on 11 November
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = ((net(xb).float() - yb) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    val = None                     # skipped; `loss` stays bound until the next step replaces it
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    val = float(loss.item())
        except torch.OutOfMemoryError as e:
            out["steps"].append(dict(step=step, oom=True, error=str(e)[:400],
                                     held_before_gb=[round(v, 2) for v in before]))
            break
        out["steps"].append(dict(step=step, loss=val, skipped=val is None,
                                 held_before_gb=[round(v, 2) for v in before],
                                 peak_gb=[round(torch.cuda.max_memory_allocated(i) / gb, 2) for i in range(ngpu)],
                                 held_after_gb=[round(torch.cuda.memory_allocated(i) / gb, 2) for i in range(ngpu)]))
    out["finished"] = len(out["steps"]) == steps and not out["steps"][-1].get("oom", False)
    return out


@app.local_entrypoint()
def main():
    import json
    res = list(memtest.map(["old", "fixed"]))
    for r in res:
        print(r["variant"], r["torch"], r["gpus"], r["total_gb"], "finished", r["finished"])
        for s in r["steps"]:
            print("  ", json.dumps(s))
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "memtest_heavy.json"), "w") as f:
        json.dump(res, f, indent=1)
