"""Lab check 2A: train one network on the public Navier Stokes benchmark of the FNO paper and test it the way the paper
does (Li et al., Fourier neural operator for parametric partial differential equations, ICLR 2021; their script
fourier_2d_time.py). Data: vorticity on 64 x 64, viscosity 1e-3, 50 time steps; the first 1,000 trajectories train,
the last 200 test; the network sees 10 steps and rolls out the next 40, one step at a time.

Models
  fno2d   the paper's FNO 2D (12 Fourier modes, width 20, 4 Fourier layers, the grid as two extra inputs)
  labnet  the design of the live lab's fluid network (7_Code/fluid/fluid_train_lib.py): Fourier layers with both
          corners, group norm and residual blocks, 12 modes, width 32, 4 blocks; inputs normalised and the network
          adds a correction to the latest field, as FluidNet does

Training follows the paper's script: Adam (learning rate 1e-3, weight decay 1e-4), batch 20, the loss summed over the
40 rollout steps with gradients through the rollout, cosine schedule; the number of epochs (paper: 500) is set by the
time budget from the first epoch's duration.

    python train_ns_benchmark.py --model fno2d --hours 9 --out /kaggle/working/labcheck2a [--data /tmp/ns]

Expects DATA/train_u.npy [1000, 64, 64, 50] and DATA/test_u.npy [200, 64, 64, 50] (float32).
Writes OUT/<model>_results.json (updated during training), OUT/<model>.pt and OUT/<model>_sample.npz.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["fno2d", "labnet"], required=True)
ap.add_argument("--hours", type=float, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/tmp/ns")
ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--max-epochs", type=int, default=500)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_IN, T_OUT, BATCH = 10, 40, 20


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{args.model}]", *a, flush=True)


tr = np.load(os.path.join(args.data, "train_u.npy"), mmap_mode="r")
te = np.load(os.path.join(args.data, "test_u.npy"), mmap_mode="r")
if args.smoke:
    tr, te = tr[:40], te[:20]
train_a = torch.from_numpy(np.ascontiguousarray(tr[..., :T_IN]))
train_y = torch.from_numpy(np.ascontiguousarray(tr[..., T_IN:T_IN + T_OUT]))
test_a = torch.from_numpy(np.ascontiguousarray(te[..., :T_IN]))
test_y = torch.from_numpy(np.ascontiguousarray(te[..., T_IN:T_IN + T_OUT]))
NTR, NTE = len(train_a), len(test_a)
log("train", tuple(train_a.shape), tuple(train_y.shape), "test", tuple(test_a.shape), tuple(test_y.shape), "on", dev)


# ============================================================================ models
class SpectralConv2d(nn.Module):
    """Fourier layer with both corners of the spectrum (Li et al. 2021; also the lab's fluid network)."""

    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        s = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(s * torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.m1, self.m2
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w1)
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))


class PaperFNO2d(nn.Module):
    """FNO 2D of fourier_2d_time.py: the last 10 steps and the grid in, the next step out."""

    def __init__(self, modes=12, width=20):
        super().__init__()
        self.fc0 = nn.Linear(T_IN + 2, width)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(4)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(4)])
        self.fc1, self.fc2 = nn.Linear(width, 128), nn.Linear(128, 1)

    def forward(self, x):                                           # [B, X, Y, 10] -> [B, X, Y, 1]
        B, X, Y, _ = x.shape
        gx = torch.linspace(0, 1, X, device=x.device).view(1, X, 1, 1).expand(B, X, Y, 1)
        gy = torch.linspace(0, 1, Y, device=x.device).view(1, 1, Y, 1).expand(B, X, Y, 1)
        x = self.fc0(torch.cat([x, gx, gy], -1)).permute(0, 3, 1, 2)
        for i in range(4):
            x = self.convs[i](x) + self.ws[i](x)
            if i < 3:
                x = F.gelu(x)
        x = x.permute(0, 2, 3, 1)
        return self.fc2(F.gelu(self.fc1(x)))


class LabFNO2d(nn.Module):
    """FNO2d of 7_Code/fluid/fluid_train_lib.py, the network inside the lab's fno_fluid_64.onnx."""

    def __init__(self, in_ch, out_ch, modes=12, width=32, blocks=4, M=64):
        super().__init__()
        self.blocks = blocks
        self.lift = nn.Conv2d(in_ch + 2, width, 1)
        self.sp = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(blocks)])
        self.wc = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(blocks)])
        self.nm = nn.ModuleList([nn.GroupNorm(8, width) for _ in range(blocks)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_ch, 1))
        gx = torch.linspace(0, 1, M).view(1, 1, M, 1).expand(1, 1, M, M)
        gy = torch.linspace(0, 1, M).view(1, 1, 1, M).expand(1, 1, M, M)
        self.register_buffer("grid", torch.cat([gx, gy], 1).clone())

    def forward(self, x):
        x = torch.cat([x, self.grid.expand(x.shape[0], -1, -1, -1)], 1)
        x = self.lift(x)
        for i in range(self.blocks):
            x = x + F.gelu(self.nm[i](self.sp[i](x) + self.wc[i](x)))
        return self.proj(x)


class LabNet(nn.Module):
    """As the lab's FluidNet: inputs normalised, the network adds a scaled correction to the latest field."""

    def __init__(self, mu, sd, dsd):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("sd", torch.tensor(float(sd)))
        self.register_buffer("dsd", torch.tensor(float(dsd)))
        self.fno = LabFNO2d(T_IN, 1)

    def forward(self, x):                                           # [B, X, Y, 10] -> [B, X, Y, 1]
        z = ((x - self.mu) / self.sd).permute(0, 3, 1, 2)
        return x[..., -1:] + self.fno(z).permute(0, 2, 3, 1) * self.dsd


def rel_l2_sum(p, y):
    """The paper's LpLoss(size_average=False): relative L2 per sample, summed over the batch."""
    p, y = p.reshape(p.shape[0], -1), y.reshape(y.shape[0], -1)
    return (torch.norm(p - y, dim=1) / torch.norm(y, dim=1)).sum()


if args.model == "fno2d":
    net = PaperFNO2d().to(dev)
    use_ckpt = False
else:
    mu, sd = float(train_a.mean()), float(train_a.std())
    full = torch.cat([train_a, train_y], -1)
    dsd = float((full[..., 1:] - full[..., :-1]).std())
    del full
    net = LabNet(mu, sd, dsd).to(dev)
    use_ckpt = True                                                 # its 40 step rollout does not fit a T4 otherwise
nparams = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
log(f"{nparams:,} parameters (complex counted twice, as the paper's count_params)")
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)


def one_step(xx):
    if use_ckpt and torch.is_grad_enabled():
        return checkpoint(net, xx, use_reentrant=False)
    return net(xx)


def rollout_loss(xx, yy):
    loss = 0.0
    for t in range(T_OUT):
        im = one_step(xx)
        loss = loss + rel_l2_sum(im, yy[..., t:t + 1])
        xx = torch.cat([xx[..., 1:], im], -1)
    return loss


@torch.no_grad()
def evaluate():
    net.eval()
    full, step_sum = 0.0, 0.0
    per = np.zeros(T_OUT)
    for i in range(0, NTE, BATCH):
        xx, yy = test_a[i:i + BATCH].to(dev), test_y[i:i + BATCH].to(dev)
        preds = []
        for _ in range(T_OUT):
            im = net(xx)
            preds.append(im)
            xx = torch.cat([xx[..., 1:], im], -1)
        pred = torch.cat(preds, -1)
        full += rel_l2_sum(pred, yy).item()
        for t in range(T_OUT):
            e = rel_l2_sum(pred[..., t], yy[..., t]).item()
            per[t] += e
            step_sum += e
    net.train()
    return full / NTE, step_sum / NTE / T_OUT, (per / NTE).tolist()


ipe = math.ceil(NTR / BATCH)
budget = args.hours * 3600.0
planned = 2 if args.smoke else args.max_epochs
sched, hist = None, []
res = {"model": args.model, "parameters": int(nparams), "device": torch.cuda.get_device_name(0) if dev.type == "cuda"
       else "cpu", "torch": torch.__version__, "budget_hours": args.hours, "batch": BATCH, "t_in": T_IN,
       "t_out": T_OUT, "train": NTR, "test": NTE, "recompute_in_backward": use_ckpt}
out_json = os.path.join(args.out, f"{args.model}_results.json")


def save():
    res["history"] = hist
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)


g = torch.Generator().manual_seed(0)
t_start = time.time()
ep = 0
while ep < planned:
    t_ep = time.time()
    perm = torch.randperm(NTR, generator=g)
    tl = 0.0
    for b in range(ipe):
        idx = perm[b * BATCH:(b + 1) * BATCH]
        xx, yy = train_a[idx].to(dev), train_y[idx].to(dev)
        while True:
            try:
                loss = rollout_loss(xx, yy)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                break
            except RuntimeError as e:
                if "out of memory" not in str(e) or use_ckpt:
                    raise
                loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                use_ckpt = res["recompute_in_backward"] = True
                log("out of memory: each step is now recomputed in the backward pass")
        opt.step()
        if sched is not None:
            sched.step()
        tl += loss.item()
    ep += 1
    if ep == 1:
        sec = time.time() - t_ep
        planned = int(max(1, min(planned, budget // sec)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, (planned - 1) * ipe))
        res.update({"first_epoch_seconds": sec, "planned_epochs": planned})
        log(f"first epoch {sec:.1f} s: {planned} epochs fit the {args.hours} h budget (paper: 500)")
    if ep == 1 or ep % 10 == 0 or ep == planned:
        full, step, _ = evaluate()
        hist.append({"epoch": ep, "train_step_rel_l2": tl / NTR / T_OUT, "test_full_rel_l2": full,
                     "test_step_rel_l2": step, "minutes": round((time.time() - t_start) / 60, 1)})
        log(hist[-1])
        save()
        torch.save(net.state_dict(), os.path.join(args.out, f"{args.model}.pt"))

full, step, per = evaluate()
res.update({"epochs": ep, "test_full_rel_l2": full, "test_step_rel_l2": step, "test_rel_l2_per_step": per,
            "train_minutes": round((time.time() - t_start) / 60, 1), "seconds_per_epoch":
            (time.time() - t_start) / max(1, ep), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
save()
torch.save(net.state_dict(), os.path.join(args.out, f"{args.model}.pt"))
with torch.no_grad():
    net.eval()
    xx = test_a[:1].to(dev)
    preds = []
    for _ in range(T_OUT):
        im = net(xx)
        preds.append(im)
        xx = torch.cat([xx[..., 1:], im], -1)
    np.savez_compressed(os.path.join(args.out, f"{args.model}_sample.npz"),
                        pred=torch.cat(preds, -1)[0].cpu().numpy(), truth=test_y[0].numpy(), inp=test_a[0].numpy())
log(f"done: test relative L2 over the 40 step rollout {full:.4f} (mean of the per step errors {step:.4f}) after {ep}"
    " epochs")
