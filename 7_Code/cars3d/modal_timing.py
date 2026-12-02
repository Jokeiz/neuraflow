"""Time the car Transolver on one T4 before committing a Kaggle session to it, and smoke test the
training code on synthetic cars (batching, schedule, mixed precision, checkpoint round trip, full
resolution prediction).

    python -m modal run 7_Code/cars3d/modal_timing.py

Costs a few cents (one T4 for a few minutes, inside the monthly credit).
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy<2.2")
         .add_local_file(os.path.join(HERE, "cars3d_core.py"), "/root/cars3d_core.py"))
app = modal.App("neuraflow-cars3d-timing", image=image)


@app.function(gpu="T4", timeout=1800)
def timing(configs, npts=32000, steps=12, smoke=True):
    import json
    import sys
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    sys.path.insert(0, "/root")
    import cars3d_core as C

    dev = torch.device("cuda")
    out = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "npts": npts, "configs": []}
    for cfg in configs:
        try:
            rec = _time_one(torch, nn, C, np, time, json, dev, cfg, npts, steps)
        except torch.cuda.OutOfMemoryError as e:
            rec = dict(cfg=cfg, oom=True, error=str(e)[:200])
            print(json.dumps(rec))
        out["configs"].append(rec)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if not smoke:
        return out
    _smoke(torch, nn, C, np, json, dev, out)
    return out


def _time_one(torch, nn, C, np, time, json, dev, cfg, npts, steps):
    if True:
        torch.manual_seed(0)
        model = C.build_model(torch, nn, **cfg).to(dev)
        n_par = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
        scaler = torch.cuda.amp.GradScaler()
        x = torch.randn(1, npts, 6, device=dev)
        y = torch.randn(1, npts, device=dev)
        times = []
        for i in range(steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ((model(x) - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        mem = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        model.eval()
        X = np.random.randn(500_000, 6).astype(np.float32)
        rng = np.random.default_rng(0)
        C.predict_points(torch, model, X[:npts * 2], npts, dev, rng)          # warm up
        _, gpu_s = C.predict_points(torch, model, X, npts, dev, rng)
        t0 = time.perf_counter()
        C.predict_points(torch, model, X, npts, dev, rng)
        wall_s = time.perf_counter() - t0
        rec = dict(cfg=cfg, params=n_par, train_step_s=float(np.median(times[3:])), peak_mem_gb=round(mem, 2),
                   predict_500k_gpu_s=round(gpu_s, 3), predict_500k_wall_s=round(wall_s, 3),
                   finite=bool(torch.isfinite(loss).item()))
        print(json.dumps(rec))
        del model, opt
        return rec


def _smoke(torch, nn, C, np, json, dev, out):
    if True:
        pass
    # smoke test of the training pieces on synthetic cars
    n_cars, n_keep = 6, 40000
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(n_cars, n_keep, 3)).astype(np.float32) * [1.5, 0.8, 0.6] + [1.8, 0, 0.6]
    nrm = rng.normal(size=(n_cars, n_keep, 3))
    nrm = (nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)).astype(np.float16)
    pp = (100 * np.sin(xyz[..., 0]) + 50 * nrm[..., 0]).astype(np.float16)
    norm = C.Norm(xyz.reshape(-1, 3).mean(0), xyz.reshape(-1, 3).std(0), float(pp.mean()), float(pp.std()))
    model = C.build_model(torch, nn, d=128, layers=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler()
    losses = []
    for step in range(60):
        X, Y = C.make_batch([step % n_cars, (step + 1) % n_cars], xyz, nrm, pp, norm, 8000, rng)
        for g in opt.param_groups:
            g["lr"] = C.lr_at(step / 60, 1e-3)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = ((model(torch.from_numpy(X).to(dev)) - torch.from_numpy(Y).to(dev)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss))
    torch.save({"model": model.state_dict(), "norm": norm.to_dict()}, "/tmp/ck.pt")
    ck = torch.load("/tmp/ck.pt", map_location=dev, weights_only=False)
    m2 = C.build_model(torch, nn, d=128, layers=4).to(dev)
    m2.load_state_dict(ck["model"])
    m2.eval()
    Xv, Yv = C.make_batch([0], xyz, nrm, pp, norm, 8000, rng, train=False)
    pred, _ = C.predict_points(torch, m2, Xv[0], 8000, dev, rng)
    out["smoke"] = dict(loss_first=losses[0], loss_last=float(np.mean(losses[-5:])),
                        rel_l2_car0=C.rel_l2(norm.pressure(pred), norm.pressure(Yv[0])))
    print(json.dumps(out["smoke"]))
    return out


@app.local_entrypoint()
def main(heavy: bool = False):
    import json
    if heavy:      # candidates for the heavier model of November 2026
        configs = [dict(d=384, layers=12), dict(d=512, layers=12), dict(d=512, layers=12, ckpt=True),
                   dict(d=512, layers=16), dict(d=512, layers=16, ckpt=True), dict(d=640, layers=12, ckpt=True),
                   dict(d=512, layers=12, slices=96)]
        res = timing.remote(configs, smoke=False)
        path = os.path.join(HERE, "timing_t4_heavy.json")
    else:
        configs = [dict(d=256, layers=8), dict(d=256, layers=10), dict(d=320, layers=10), dict(d=384, layers=12)]
        res = timing.remote(configs)
        path = os.path.join(HERE, "timing_t4.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", path)
