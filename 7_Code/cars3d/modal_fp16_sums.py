"""Why did the heavier car model skip so many steps and see NaN on most validations, and does the fix hold?

The second Kaggle attempt of the heavier model (width 512, 16 layers, 12 November 2026) ran its full session
of 11.1 hours without running out of memory, but from step 4,962 on it skipped steps whose loss was not
finite: up to two thirds of the steps of an epoch. The validation came out NaN in 13 of its 22 evaluations,
the test on the stored samples was NaN, and one of the six render cars (F_D_WM_WW_1877) was predicted as NaN.

The suspect is the sum over the points in physics attention. Under fp16 autocast, torch.einsum and @ run in
half precision whatever the dtype of their inputs, so the .float() calls in the model did not keep that sum
in float32, and a slice that gathers a few thousand of a car's 32,000 points can sum past 65,504, the
largest number fp16 holds. This loads the weights the session saved, predicts the six render cars at full
resolution with the old arithmetic (sums32=False) and with the fix (sums32=True, the default now), and
records for every layer the largest value of the sum, computed in float32. It also times a training step
both ways on the same T4.

    python -m modal run 7_Code/cars3d/modal_fp16_sums.py

A few cents (one T4 for a few minutes). Writes logs/fp16_sums.json.
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
CARS = ["E_S_WWC_WM_550", "E_S_WW_WM_615", "F_D_WM_WW_1877", "F_S_WWC_WM_541", "N_S_WWC_WM_444", "N_S_WW_WM_256"]
WEIGHTS = os.path.join(HERE, "results", "heavy", "car_transolver_fp16_session1.pt")

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy")
         .add_local_file(os.path.join(HERE, "cars3d_core.py"), "/root/cars3d_core.py")
         .add_local_file(WEIGHTS, "/root/weights.pt"))
for _c in CARS:
    image = image.add_local_file(os.path.join(HERE, "results", "prep_render", f"{_c}.npz"), f"/root/cars/{_c}.npz")
app = modal.App("neuraflow-cars3d-fp16-sums", image=image)


@app.function(gpu="T4", timeout=1800)
def run(steps: int = 12) -> dict:
    import math
    import sys
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    sys.path.insert(0, "/root")
    import cars3d_core as C

    dev = torch.device("cuda")
    ck = torch.load("/root/weights.pt", map_location="cpu", weights_only=True)
    cfg, nd = ck["cfg"], ck["norm"]
    norm = C.Norm(nd["xyz_mu"], nd["xyz_sd"], nd["p_mu"], nd["p_sd"])
    state = {k: v.float() for k, v in ck["model"].items()}

    def make(sums32):
        m = C.build_model(torch, nn, d=cfg["d"], heads=cfg["heads"], slices=cfg["slices"], layers=cfg["layers"],
                          mlp_ratio=cfg["mlp_ratio"], sums32=sums32).to(dev)
        m.load_state_dict(state)
        return m.eval()

    out = {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
           "cfg": {k: cfg[k] for k in ("d", "layers", "heads", "slices", "npts")}, "fp16_max": 65504.0, "cars": {}}

    # 1. the largest value of the sum over the points in every layer, in float32, on each car
    probe = make(True)
    captured = {}

    def hook(i):
        def f(mod, args):
            captured[i] = args[0].detach()
        return f

    for i, b in enumerate(probe.blocks):
        b.att.register_forward_pre_hook(hook(i))

    def sums_of(att, x):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            B, N, _ = x.shape
            z = att.inp(x.float()).view(B, N, att.h, att.dh).transpose(1, 2)
            w = torch.softmax(att.slice(z) / att.temp.clamp(min=0.1), -1)
            s = torch.einsum("bhnm,bhnd->bhmd", w, z)
            return float(s.abs().max()), float(w.sum(2).max())

    # 2. full resolution prediction, both ways, as the notebook's test and renders do it
    for name in CARS:
        d = np.load(f"/root/cars/{name}.npz")
        X = norm.inputs(d["points"], d["normals"])
        p_true = d["p"].astype(np.float32)
        rec = {"vertices": int(len(X))}
        for tag, sums32 in (("old", False), ("fixed", True)):
            m = probe if sums32 else make(False)
            rng = np.random.default_rng(0)
            y, secs = C.predict_points(torch, m, X, cfg["npts"], dev, rng)
            bad = int((~np.isfinite(y)).sum())
            p = norm.pressure(y)
            ok = np.isfinite(p)
            rec[tag] = {"nonfinite_vertices": bad, "rel_l2": C.rel_l2(p[ok], p_true[ok]) if ok.any() else None,
                        "gpu_seconds": round(secs, 3)}
            if not sums32:
                del m
        # one chunk of 32,000 points, the size the model trains on, for the per layer sums
        rng = np.random.default_rng(1)
        idx = rng.choice(len(X), cfg["npts"], replace=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            probe(torch.from_numpy(X[idx][None]).to(dev))
        layer = [sums_of(probe.blocks[i].att, captured[i]) for i in range(len(probe.blocks))]
        rec["layer_max_abs_sum"] = [round(v[0], 1) for v in layer]
        rec["layer_max_points_in_a_slice"] = [round(v[1], 1) for v in layer]
        rec["layers_over_fp16"] = sum(v[0] > 65504.0 for v in layer)
        out["cars"][name] = rec
        print(name, {k: rec[k] for k in ("old", "fixed", "layers_over_fp16")}, flush=True)

    # 3. a training step both ways: time and memory (one car of 32,000 points on one T4, as on each Kaggle GPU)
    out["train_step"] = {}
    for tag, sums32 in (("old", False), ("fixed", True)):
        torch.manual_seed(0)
        m = C.build_model(torch, nn, d=cfg["d"], heads=cfg["heads"], slices=cfg["slices"], layers=cfg["layers"],
                          mlp_ratio=cfg["mlp_ratio"], sums32=sums32).to(dev)
        m.load_state_dict(state)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-5, weight_decay=0.05, betas=(0.9, 0.99))
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(2)
        times, losses = [], []
        for k in range(steps):
            name = CARS[k % len(CARS)]
            d = np.load(f"/root/cars/{name}.npz")
            idx = rng.choice(len(d["points"]), cfg["npts"], replace=False)
            xb = torch.from_numpy(norm.inputs(d["points"][idx], d["normals"][idx])[None]).to(dev)
            yb = torch.from_numpy(norm.target(d["p"][idx])[None]).to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss = C.train_step(torch, m, m, opt, scaler, xb, yb)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            losses.append(loss)
        out["train_step"][tag] = {
            "seconds_median": round(float(np.median(times[2:])), 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "losses_not_finite": sum(v is None for v in losses),
            "losses": [None if v is None else round(v, 4) for v in losses]}
        print(tag, out["train_step"][tag], flush=True)
        del m, opt
        torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main(steps: int = 12):
    res = run.remote(steps)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    path = os.path.join(HERE, "logs", "fp16_sums.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", path)
