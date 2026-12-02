"""Train the browser fluid surrogate on Modal.

Stages (run one at a time):
  python -m modal run 7_Code/modal/train_fluid.py::verify
      runs the PyTorch port of the lab solver on the same initial state as the
      in browser check and prints the statistics to compare
  python -m modal run --detach 7_Code/modal/train_fluid.py::train
      generates data with the ported solver, trains the plain FNO, evaluates it on
      held out trajectories against two baselines, exports ONNX, writes everything
      to the neuraflow-fluid volume with the prefix plain_
  python -m modal run --detach 7_Code/modal/train_fluid.py::train_hybrid
      the same for the hybrid model (prefix hybrid_, volume neuraflow-fluid-h);
      this is the one the page runs
  python -m modal volume get neuraflow-fluid-h /hybrid_fno_fluid_64.onnx <local file>
      fetches a result (7_Code/modal/fetch_fluid_results.ps1 fetches them all)

The model forecasts the lab's fluid state HORIZON solver steps ahead on the
64 x 64 grid the browser surrogate uses:
  input  [1, 5, 64, 64]  u, v, dye, wall, lid        (raw lab units)
         [1, 6, 64, 64]  hybrid: plus the dye carried along the frozen velocity
  output [1, 3, 64, 64]  u, v, dye after HORIZON steps
Normalisation and the residual connection are inside the exported graph, so
the page feeds raw fields and receives raw fields.
"""
import json
import math
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
FLUID = os.path.normpath(os.path.join(HERE, "..", "fluid"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy<2.2", "onnx==1.17.0", "onnxruntime==1.20.1")
    .add_local_dir(FLUID, remote_path="/root/fluid")
)
app = modal.App("neuraflow-fluid", image=image)
vol = modal.Volume.from_name("neuraflow-fluid", create_if_missing=True)
vol_h = modal.Volume.from_name("neuraflow-fluid-h", create_if_missing=True)

HORIZON = 16          # solver steps the network jumps in one pass
EVERY = 8             # frames stored every EVERY steps, so pairs are two frames apart
N, M = 256, 64        # solver grid, network grid


# ======================================================================= verify
@app.function(cpu=4, memory=8192, timeout=900)
def verify():
    import sys
    sys.path.insert(0, "/root/fluid")
    import torch
    from lab_ns_torch import LabFluid

    torch.set_num_threads(4)
    W = H = 256
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                          torch.arange(W, dtype=torch.float32), indexing="ij")
    wall = torch.zeros(H, W)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = 1.0
    wall[((i - 0.65 * W) ** 2 + (j - 0.6 * H) ** 2) < (0.07 * W) ** 2] = 1.0
    x, y = 2 * math.pi * i / W, 2 * math.pi * j / H
    u = 0.8 * torch.sin(3 * x) * torch.cos(3 * y)
    v = -0.8 * torch.cos(3 * x) * torch.sin(3 * y)
    dye = 1.2 * torch.exp(-((i - 0.4 * W) ** 2 + (j - 0.55 * H) ** 2) / (2 * (0.1 * W) ** 2))
    dye = dye + torch.where((i > 0.6 * W) & (j < 0.3 * H), 0.3, 0.0)

    sim = LabFluid(1, N=W, device="cpu")
    sim.set_walls(wall[None])
    sim.u, sim.v, sim.dye = u[None].clone(), v[None].clone(), dye[None].clone()
    sim.lid[:] = 0.6
    for _ in range(60):
        sim.frame()
    d, uu, vv = sim.dye[0], sim.u[0], sim.v[0]
    probes = [[10, 20], [128, 128], [200, 60], [37, 190], [250, 250], [5, 3], [166, 154], [90, 40]]
    out = dict(dyeSum=float(d.double().sum()), dyeSq=float((d.double() ** 2).sum()),
               absU=float(uu.double().abs().sum()), absV=float(vv.double().abs().sum()),
               probes=[[px, py, float(d[py, px]), float(uu[py, px]), float(vv[py, px])]
                       for px, py in probes])
    print(json.dumps(out, indent=1))
    return out


# ======================================================================= train
def _train_body(epochs, n_train, n_val, n_test, steps, width, modes, smoke, hybrid, volume):
    import sys
    sys.path.insert(0, "/root/fluid")
    import numpy as np
    import torch
    import fluid_train_lib as L

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tag = ("smoke_" if smoke else "") + ("hybrid_" if hybrid else "plain_")
    if smoke:
        epochs, n_train, n_val, n_test, steps = 1, 32, 16, 16, 160

    def log(*a):
        print(*a, flush=True)

    def dump(name, obj):
        with open("/out/" + tag + name, "w") as f:
            json.dump(obj, f, indent=1)
        volume.commit()

    t0 = time.time()
    log("simulating {} train+val and {} test trajectories, {} steps each".format(
        n_train + n_val, n_test, steps))
    fr, wa, li, ki = L.simulate(n_train + n_val, seed=1, dev=dev, steps=steps, log=log)
    ft, wt, lt, kt = L.simulate(n_test, seed=777, dev=dev, steps=steps, log=log)
    T = fr.shape[1]
    gen_min = (time.time() - t0) / 60

    # normalisation from training frames, chunked to spare memory
    s1 = torch.zeros(3, device=dev, dtype=torch.float64)
    s2 = torch.zeros(3, device=dev, dtype=torch.float64)
    d2 = torch.zeros(3, device=dev, dtype=torch.float64)
    h2 = torch.zeros(1, device=dev, dtype=torch.float64)
    cnt = 0
    for c in range(0, n_train, 64):
        x = fr[c:min(c + 64, n_train)].double()
        s1 += x.sum(dim=(0, 1, 3, 4))
        s2 += (x * x).sum(dim=(0, 1, 3, 4))
        d = x[:, L.GAP:] - x[:, :-L.GAP]
        d2 += (d * d).sum(dim=(0, 1, 3, 4))
        cnt += x.shape[0]
    nper = cnt * T * L.M * L.M
    mu = s1 / nper
    sd = (s2 / nper - mu * mu).clamp(min=1e-12).sqrt()
    dsd = (d2 / (cnt * (T - L.GAP) * L.M * L.M)).sqrt()
    if hybrid:
        # correction the network must add to the advected dye, on a sample of pairs
        gs = torch.Generator(device=dev)
        gs.manual_seed(5)
        acc, m = 0.0, 0
        for _ in range(40):
            s = torch.randint(0, n_train, (256,), device=dev, generator=gs)
            t = torch.randint(0, T - L.GAP, (256,), device=dev, generator=gs)
            x, y = L.make_xy(fr, wa, li, s, t, hybrid=True)
            acc += float(((y[:, 2] - x[:, 5]) ** 2).mean())
            m += 1
        dsd[2] = (acc / m) ** 0.5
        in_mu = torch.tensor([0.0, 0.0, float(mu[2]), 0.0, 0.0, float(mu[2])])
        in_sd = torch.tensor([float(sd[0]), float(sd[1]), float(sd[2]), 1.0, 1.0, float(sd[2])])
    else:
        in_mu = torch.tensor([0.0, 0.0, float(mu[2]), 0.0, 0.0])
        in_sd = torch.tensor([float(sd[0]), float(sd[1]), float(sd[2]), 1.0, 1.0])
    out_sd = dsd.float().cpu()
    log("stats: mean", [round(float(a), 4) for a in mu], "std", [round(float(a), 4) for a in sd],
        "delta std", [round(float(a), 5) for a in dsd])

    net = L.FluidNet(in_mu, in_sd, out_sd, hybrid=hybrid, modes=modes, width=width).to(dev)
    nparams = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
    log("model: width {}, modes {}, {:,} real parameters".format(width, modes, nparams))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 64
    spe = max(1, n_train * (T - L.GAP) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * spe, pct_start=0.1)
    g = torch.Generator(device=dev)
    g.manual_seed(0)

    vs = torch.arange(n_train, n_train + n_val, device=dev).repeat_interleave(T - L.GAP)
    vt = torch.arange(T - L.GAP, device=dev).repeat(n_val)

    def val_error():
        net.eval()
        errs = []
        with torch.no_grad():
            for c in range(0, len(vs), 512):
                x, y = L.make_xy(fr, wa, li, vs[c:c + 512], vt[c:c + 512], hybrid=hybrid)
                errs.append(L.rel_l2(net(x), y))
        net.train()
        return torch.cat(errs)

    hist, best = [], float("inf")
    for ep in range(epochs):
        tl, te = 0.0, time.time()
        for it in range(spe):
            s = torch.randint(0, n_train, (bs,), device=dev, generator=g)
            t = torch.randint(0, T - L.GAP, (bs,), device=dev, generator=g)
            x, y = L.make_xy(fr, wa, li, s, t, hybrid=hybrid)
            if torch.rand(1, device=dev, generator=g).item() < 0.5:
                x, y = L.flip_x(x, y)
            p = net(x)
            loss = (((p - y) / net.out_sd) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += float(loss)
        E = val_error()
        v = float(E.mean())
        rec = dict(epoch=ep + 1, train_loss=tl / spe, val=v, val_u=float(E[:, 0].mean()),
                   val_v=float(E[:, 1].mean()), val_dye=float(E[:, 2].mean()),
                   epoch_s=time.time() - te, minutes=(time.time() - t0) / 60)
        hist.append(rec)
        log("epoch {:3d}  loss {:.5f}  val {:.4f} (u {:.4f} v {:.4f} dye {:.4f})  {:.0f} s".format(
            ep + 1, rec["train_loss"], v, rec["val_u"], rec["val_v"], rec["val_dye"], rec["epoch_s"]))
        if v < best:
            best = v
            torch.save(net.state_dict(), "/out/" + tag + "fluid_best.pt")
        dump("fluid_history.json", hist)

    # ---------------------------------------------------------------- test
    net.load_state_dict(torch.load("/out/" + tag + "fluid_best.pt"))
    net.eval()
    test = L.evaluate(net, ft, wt, lt, kt, dev)
    roll = L.rollout_error(net, ft, wt, lt, passes=3)
    x1, _ = L.make_xy(ft, wt, lt, torch.tensor([0], device=dev), torch.tensor([5], device=dev), hybrid=hybrid)
    with torch.no_grad():
        for _ in range(10):
            net(x1)
        torch.cuda.synchronize()
        tt = time.time()
        for _ in range(100):
            net(x1)
        torch.cuda.synchronize()
        ms = (time.time() - tt) * 10
    log("test:", json.dumps(test, indent=1))
    log("rollout rel L2 after 1, 2, 3 passes:", roll)

    # ---------------------------------------------------------------- samples for figures
    picks = []
    for k in range(3):
        idx = (kt == k).nonzero().flatten()[:2].tolist()
        picks += idx
    si = torch.tensor(picks, device=dev)
    ti = torch.full((len(picks),), T // 2, device=dev, dtype=torch.long)
    xs, ys = L.make_xy(ft, wt, lt, si, ti, hybrid=hybrid)
    with torch.no_grad():
        ps = net(xs)
        adv = L.advect_standin(xs[:, :5])
    np.savez_compressed("/out/" + tag + "fluid_samples.npz", x=xs.cpu().numpy(), y=ys.cpu().numpy(),
                        p=ps.cpu().numpy(), adv=adv.cpu().numpy(), kinds=kt[si].cpu().numpy())

    # ---------------------------------------------------------------- export
    cpu_net = L.FluidNet(in_mu, in_sd, out_sd, hybrid=hybrid, modes=modes, width=width)
    cpu_net.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
    cpu_net.eval()
    xe = xs[:1].cpu()
    with torch.no_grad():
        ref = cpu_net(xe)
        for i, b in enumerate(cpu_net.fno.sp):
            cpu_net.fno.sp[i] = L.SpectralConvMatmul(b, L.M)
        got = cpu_net(xe)
    eq_err = float((got - ref).norm() / ref.norm())
    log("FFT against matmul rewrite: rel error {:.2e}".format(eq_err))
    onnx_path = "/out/" + tag + "fno_fluid_64.onnx"
    try:
        torch.onnx.export(cpu_net, xe, onnx_path, input_names=["x"], output_names=["y"],
                          opset_version=17, dynamic_axes=None, dynamo=False)
    except TypeError:
        torch.onnx.export(cpu_net, xe, onnx_path, input_names=["x"], output_names=["y"],
                          opset_version=17, dynamic_axes=None)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    xo = xs[:4].cpu()
    o = np.stack([sess.run(None, {"x": xo[i:i + 1].numpy()})[0][0] for i in range(4)])
    with torch.no_grad():
        r = cpu_net(xo).numpy()
    ort_err = float(np.linalg.norm(o - r) / np.linalg.norm(r))
    log("ONNX Runtime against PyTorch: rel error {:.2e}, file {:.1f} MB".format(
        ort_err, os.path.getsize(onnx_path) / 1e6))

    metrics = dict(
        horizon_steps=L.HORIZON, grid=L.M, solver_grid=L.N, dt=0.004,
        n_train=n_train, n_val=n_val, n_test=n_test, frames_per_traj=T, steps_per_traj=steps,
        pairs_train=n_train * (T - L.GAP), pairs_test=n_test * (T - L.GAP),
        width=width, modes=modes, blocks=4, params=nparams, epochs=epochs, hybrid=hybrid,
        best_val=best, test=test, rollout_rel_l2=roll, gpu_ms_per_forecast=ms,
        fft_vs_matmul_rel_err=eq_err, onnx_vs_torch_rel_err=ort_err,
        onnx_mb=os.path.getsize(onnx_path) / 1e6, data_minutes=gen_min,
        total_minutes=(time.time() - t0) / 60,
        in_mu=in_mu.tolist(), in_sd=in_sd.tolist(), out_sd=out_sd.tolist(),
        scenario_counts_test=[int((kt == k).sum()) for k in range(3)],
    )
    dump("fluid_metrics.json", metrics)
    log("done in {:.1f} min".format(metrics["total_minutes"]))
    return metrics


# Two functions so the plain and hybrid runs can go at the same time, each with
# its own volume.
@app.function(gpu="A10G", timeout=4 * 3600, memory=32768, volumes={"/out": vol})
def train(epochs: int = 40, n_train: int = 1536, n_val: int = 128, n_test: int = 256,
          steps: int = 800, width: int = 32, modes: int = 12, smoke: bool = False):
    return _train_body(epochs, n_train, n_val, n_test, steps, width, modes, smoke, False, vol)


@app.function(gpu="A10G", timeout=4 * 3600, memory=32768, volumes={"/out": vol_h})
def train_hybrid(epochs: int = 40, n_train: int = 1536, n_val: int = 128, n_test: int = 256,
                 steps: int = 800, width: int = 32, modes: int = 12, smoke: bool = False):
    return _train_body(epochs, n_train, n_val, n_test, steps, width, modes, smoke, True, vol_h)


@app.local_entrypoint()
def main():
    print(verify.remote())
