"""Lab check 3 (December 2026): a wave network that is given the previous field as well as the current one.

The lab's wave network of Lab check 2B sees one field, so its forecast treats that field as released from rest; for
a wave already in motion that is the wrong continuation. The page's leapfrog solver holds its state in two fields,
u(n) and u(n-1), so a network given both can forecast the solver's own continuation exactly. This trains that
network with the design of Lab check 2B (FieldNet: lift, four spectral and local blocks, the input centred and
scaled, the change added to the input), scores it against the solver on waves at rest and in motion beside the
deployed single field network, and exports it in the page's format (spectral layers as matrix products, input "u"
of shape 1 x 2 x 64 x 64, output "u_next").

    python -m modal run 7_Code/lab_validation/lab_wave2_modal.py [--epochs 60] [--smoke]

Writes NeuraFlow_Studio/docs/results/evals/lab_check3_wave2.json and 6_Models/lab_wave2/ (fno_wave2.onnx, the
weights and the training history). Costs well under a dollar on one T4.
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# the single field wave network of Lab check 2B (deployed from 1 to 14 December 2026), kept in 6_Models/lab_check2b
DEPLOYED_WAVE = os.path.join(ROOT, "6_Models", "lab_check2b", "fno_wave.onnx")

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy<2.3", "onnx==1.17.0", "onnxruntime==1.20.1")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .add_local_file(os.path.join(HERE, "lab_check2_fields.py"), "/root/lab_check2_fields.py")
         .add_local_file(DEPLOYED_WAVE, "/root/fno_wave_deployed.onnx"))
app = modal.App("neuraflow-lab-wave2", image=image)


@app.function(gpu="T4", cpu=4, memory=16384, timeout=3 * 3600)
def train(epochs: int = 60, smoke: bool = False, vel: bool = False) -> dict:
    import io
    import math
    import sys
    import time

    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import lab_check2_fields as L

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "torch": str(torch.__version__),
           "K": L.K, "N": L.N, "CDT": L.CDT, "DAMP": L.DAMP,
           "inputs": "current field and velocity (u - u_prev) / (c dt), formed inside the network" if vel
           else "current field and previous field"}

    # ------------------------------------------------------------------ the scheme from any state
    def wave_steps(u, up, n=L.K):
        for _ in range(n):
            un = (2 * u - up + L.CDT ** 2 * L.lap(u)) * (1 - L.DAMP)
            up, u = u, un
        return u, up

    def moving_states(fields, m):
        """Release fields from rest and let them run m solver steps: the states the page actually holds."""
        u, up = wave_steps(fields, fields.copy(), m) if m else (fields, fields.copy())
        return u, up

    def kicked_states(rng, fields):
        """A random initial velocity: u(n-1) = u(n) - c dt a w, with w another random field of unit peak."""
        w = np.stack([L.random_field(rng, offset_p=0.0) for _ in range(len(fields))])
        w /= np.maximum(1e-9, np.abs(w).max(axis=(1, 2), keepdims=True))
        a = rng.uniform(0.0, 2.0, (len(fields), 1, 1)) * np.abs(fields).max(axis=(1, 2), keepdims=True)
        return fields, fields - L.CDT * a * w

    def make_pairs(n, seed):
        rng = np.random.default_rng(seed)
        X, Y = [], []
        b = 500
        for s in range(0, n, b):
            m_ = min(b, n - s)
            u0 = np.stack([L.random_field(rng) for _ in range(m_)])
            kind = rng.random()
            if kind < 0.15:                      # at rest, as the single field network assumes
                u, up = u0, u0.copy()
            elif kind < 0.75:                    # released from rest and running
                u, up = moving_states(u0, int(rng.integers(1, 65)))
            else:                                # an arbitrary velocity
                u, up = kicked_states(rng, u0)
            y, _ = wave_steps(u, up)
            X.append(np.stack([u, up], 1).astype(np.float32))
            Y.append(y[:, None].astype(np.float32))
        return np.concatenate(X), np.concatenate(Y)

    t = time.time()
    NT, NV = (600, 200) if smoke else (24000, 2000)
    (X, Y), (Xv, Yv) = make_pairs(NT, 31), make_pairs(NV, 32)
    res["data"] = {"train_pairs": int(len(X)), "val_pairs": int(len(Xv)), "seconds": round(time.time() - t, 1)}

    # ------------------------------------------------------------------ the network (Lab check 2B design, two inputs)
    class SpectralConv2dBoth(nn.Module):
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

    class SpectralConvMatmul(nn.Module):
        """The same layer with the transforms written as matrix products, which ONNX Runtime Web runs."""
        def __init__(self, src, H, W=None):
            super().__init__()
            W = W or H
            self.m1, self.m2, self.H, self.W = src.m1, src.m2, H, W
            p = torch.arange(H).float(); h = torch.arange(H).float()
            q = torch.arange(W).float(); w = torch.arange(W // 2 + 1).float()
            ang = -2 * math.pi * torch.outer(h, p) / H
            self.register_buffer("Fr", torch.cos(ang)); self.register_buffer("Fi", torch.sin(ang))
            ang2 = -2 * math.pi * torch.outer(q, w) / W
            self.register_buffer("Gr", torch.cos(ang2)); self.register_buffer("Gi", torch.sin(ang2))
            ang3 = 2 * math.pi * torch.outer(p, h) / H
            self.register_buffer("Ir", torch.cos(ang3) / H); self.register_buffer("Ii", torch.sin(ang3) / H)
            c = torch.full((W // 2 + 1,), 2.0); c[0] = 1.0
            if W % 2 == 0:
                c[-1] = 1.0
            ang4 = 2 * math.pi * torch.outer(w, q) / W
            self.register_buffer("A", (c[:, None] * torch.cos(ang4)) / W)
            self.register_buffer("B", (-c[:, None] * torch.sin(ang4)) / W)
            self.register_buffer("w1r", src.w1.real.detach().clone()); self.register_buffer("w1i", src.w1.imag.detach().clone())
            self.register_buffer("w2r", src.w2.real.detach().clone()); self.register_buffer("w2i", src.w2.imag.detach().clone())

        def forward(self, x):
            a = torch.einsum("bcpq,qw->bcpw", x, self.Gr)
            b = torch.einsum("bcpq,qw->bcpw", x, self.Gi)
            Xr = torch.einsum("hp,bcpw->bchw", self.Fr, a) - torch.einsum("hp,bcpw->bchw", self.Fi, b)
            Xi = torch.einsum("hp,bcpw->bchw", self.Fr, b) + torch.einsum("hp,bcpw->bchw", self.Fi, a)
            m1, m2 = self.m1, self.m2
            Co = self.w1r.shape[1]

            def cmul(ar, ai, wr, wi):
                return (torch.einsum("bixy,ioxy->boxy", ar, wr) - torch.einsum("bixy,ioxy->boxy", ai, wi),
                        torch.einsum("bixy,ioxy->boxy", ar, wi) + torch.einsum("bixy,ioxy->boxy", ai, wr))
            r1, i1 = cmul(Xr[:, :, :m1, :m2], Xi[:, :, :m1, :m2], self.w1r, self.w1i)
            r2, i2 = cmul(Xr[:, :, -m1:, :m2], Xi[:, :, -m1:, :m2], self.w2r, self.w2i)
            mid = self.H - 2 * m1
            padw = (self.W // 2 + 1) - m2
            Yr = torch.cat([r1, torch.zeros(x.shape[0], Co, mid, m2, device=x.device, dtype=x.dtype), r2], 2)
            Yi = torch.cat([i1, torch.zeros(x.shape[0], Co, mid, m2, device=x.device, dtype=x.dtype), i2], 2)
            Yr = F.pad(Yr, (0, padw)); Yi = F.pad(Yi, (0, padw))
            Zr = torch.einsum("ph,bchw->bcpw", self.Ir, Yr) - torch.einsum("ph,bchw->bcpw", self.Ii, Yi)
            Zi = torch.einsum("ph,bchw->bcpw", self.Ir, Yi) + torch.einsum("ph,bchw->bcpw", self.Ii, Yr)
            return torch.einsum("bcpw,wq->bcpq", Zr, self.A) + torch.einsum("bcpw,wq->bcpq", Zi, self.B)

    def wrap1(x):
        x = torch.cat([x[:, :, -1:, :], x, x[:, :, :1, :]], 2)
        return torch.cat([x[:, :, :, -1:], x, x[:, :, :, :1]], 3)

    class Local3(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3)

        def forward(self, x):
            return self.conv(wrap1(x))

    def field2_forward(m, x):
        """x: the current field and the previous one, [B, 2, N, N]. Both are centred on the current field's mean and
        scaled by their joint spread, so the forecast scales with the input as the linear scheme does. With vel the
        second channel becomes the velocity (u - u_prev) / (c dt), of the same order as the field itself."""
        u = x[:, :1]
        mu = u.mean(dim=(2, 3), keepdim=True)
        if vel:
            z = torch.cat([u - mu, (u - x[:, 1:2]) / L.CDT], 1)
        else:
            z = x - mu
        sd = torch.sqrt((z ** 2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        h = m.lift(z / sd)
        for sp, lc in zip(m.sp, m.lc):
            h = F.gelu(sp(h) + lc(h))
        return u + sd * m.s_out * m.proj(h) + m.gamma * mu

    class FieldNet2(nn.Module):
        def __init__(self, s_out, modes=12, width=24, blocks=4):
            super().__init__()
            self.lift = nn.Conv2d(2, width, 1)
            self.sp = nn.ModuleList([SpectralConv2dBoth(width, width, modes, modes) for _ in range(blocks)])
            self.lc = nn.ModuleList([Local3(width) for _ in range(blocks)])
            self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
            self.register_buffer("s_out", torch.tensor(float(s_out)))
            self.gamma = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return field2_forward(self, x)

    class FieldNet2Export(nn.Module):
        def __init__(self, src, H=64):
            super().__init__()
            self.lift, self.lc, self.proj = src.lift, src.lc, src.proj
            self.sp = nn.ModuleList([SpectralConvMatmul(s, H) for s in src.sp])
            self.register_buffer("s_out", src.s_out.detach().clone())
            self.gamma = nn.Parameter(src.gamma.detach().clone())

        def forward(self, x):
            return field2_forward(self, x)

    # ------------------------------------------------------------------ training (as Lab check 2B)
    mu = X[:, :1].mean(axis=(2, 3), keepdims=True)
    Z = (np.concatenate([X[:, :1] - mu, (X[:, :1] - X[:, 1:2]) / L.CDT], 1) if vel else X - mu)
    sd = np.sqrt((Z ** 2).mean(axis=(1, 2, 3), keepdims=True) + 1e-12)
    del Z
    s_out = float(np.sqrt((((Y - X[:, :1] - (Y.mean(axis=(2, 3), keepdims=True) - mu)) / sd) ** 2).mean()))
    torch.manual_seed(0)
    net = FieldNet2(s_out).to(device)
    res["parameters"] = int(sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters()))

    def d4(x, y):
        if torch.rand(()) < 0.5: x, y = x.flip(-1), y.flip(-1)
        if torch.rand(()) < 0.5: x, y = x.flip(-2), y.flip(-2)
        if torch.rand(()) < 0.5: x, y = x.transpose(-1, -2), y.transpose(-1, -2)
        return x, y

    def change_loss(p, x, y):
        num = torch.linalg.norm((p - y).flatten(1), dim=1)
        den = torch.linalg.norm((y - x[:, :1]).flatten(1), dim=1) + 2e-3 * torch.linalg.norm(y.flatten(1), dim=1)
        return (num / den).mean()

    Xt, Yt = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    Xvt, Yvt = torch.from_numpy(Xv).to(device), torch.from_numpy(Yv).to(device)
    epochs = 2 if smoke else epochs
    bs, lr = 64, 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ipe = math.ceil(len(Xt) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ipe,
                                              pct_start=max(0.05, 3.0 / (epochs * ipe)))
    best, hist, best_state, t0 = float("inf"), [], None, time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=device)
        tl = 0.0
        for i in range(ipe):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = d4(Xt[idx], Yt[idx])
            loss = change_loss(net(xb), xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sch.step()
            tl += loss.item()
        net.eval()
        with torch.no_grad():
            va = float(np.mean([change_loss(net(Xvt[i:i + 256]), Xvt[i:i + 256], Yvt[i:i + 256]).item()
                                for i in range(0, len(Xvt), 256)]))
        hist.append({"epoch": ep + 1, "train": tl / ipe, "val": va})
        if va < best:
            best = va
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep + 1}/{epochs}: train {tl / ipe:.5f}, validation {va:.5f} (error over the change), "
                  f"{time.time() - t0:.0f} s", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    res["training"] = {"epochs": epochs, "best_val_error_over_change": best, "seconds": round(time.time() - t0, 1),
                       "history": hist}

    # ------------------------------------------------------------------ scores against the solver
    old = ort.InferenceSession("/root/fno_wave_deployed.onnx", providers=["CPUExecutionProvider"])
    old_in = old.get_inputs()[0].name

    def pred_new(u, up):
        out = []
        with torch.no_grad():
            for i in range(0, len(u), 64):
                xb = torch.from_numpy(np.stack([u[i:i + 64], up[i:i + 64]], 1).astype(np.float32)).to(device)
                out.append(net(xb)[:, 0].cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def pred_old(u):
        return np.concatenate([old.run(None, {old_in: f[None, None].astype(np.float32)})[0][0]
                               for f in u]).reshape(u.shape).astype(np.float64)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))

    SETS, _ = L.test_sets(n=6 if smoke else 24)
    rng = np.random.default_rng(20261214)
    scores = {"at rest": {}, "running 16 steps": {}, "running 48 steps": {}, "kicked": {}}
    for fam, fields in SETS.items():
        fields = fields.astype(np.float64)
        for state, (u, up) in (("at rest", (fields, fields.copy())),
                               ("running 16 steps", moving_states(fields, 16)),
                               ("running 48 steps", moving_states(fields, 48)),
                               ("kicked", kicked_states(rng, fields))):
            target, _ = wave_steps(u, up)
            pn, po = pred_new(u, up), pred_old(u)
            rows = [{"new": rel(a, t), "old": rel(b, t), "change": rel(x, t)} for a, b, x, t in zip(pn, po, u, target)]
            scores[state][fam] = {k: float(np.mean([r[k] for r in rows])) for k in ("new", "old", "change")}
            scores[state][fam].update({f"{k}_max": float(np.max([r[k] for r in rows])) for k in ("new", "old")})
    res["scores"] = scores
    res["worst_new_over_change"] = max(v["new"] / max(1e-12, v["change"]) for s in scores.values() for v in s.values())

    # ------------------------------------------------------------------ export in the page's format and check it
    em = FieldNet2Export(net.cpu(), 64).eval()
    xs = torch.from_numpy(np.stack([SETS["page presets"], SETS["page presets"]], 1).astype(np.float32))
    with torch.no_grad():
        res_mat = float((em(xs) - net(xs)).abs().max())
    buf = io.BytesIO()
    torch.onnx.export(em, torch.zeros(1, 2, 64, 64), buf, input_names=["u"], output_names=["u_next"], opset_version=17,
                      dynamo=False)
    onnx_bytes = buf.getvalue()
    with open("/tmp/w2.onnx", "wb") as f:
        f.write(onnx_bytes)
    sess = ort.InferenceSession("/tmp/w2.onnx", providers=["CPUExecutionProvider"])
    worst = 0.0
    for fields in list(SETS.values())[:6]:
        u, up = moving_states(fields[:3].astype(np.float64), 16)
        xin = np.stack([u, up], 1).astype(np.float32)
        for k in range(len(xin)):
            yo = sess.run(None, {"u": xin[k:k + 1]})[0]
            with torch.no_grad():
                yt = net(torch.from_numpy(xin[k:k + 1])).numpy()
            worst = max(worst, float(np.abs(yo - yt).max()))
    probe = {}
    for n_ in (64, 128):
        try:
            y = sess.run(None, {"u": np.zeros((1, 2, n_, n_), np.float32)})[0]
            probe[str(n_)] = "accepted" if y.size == n_ * n_ and np.isfinite(y).all() else "wrong output"
        except Exception:
            probe[str(n_)] = "refused"
    tm = time.time()
    for _ in range(20):
        sess.run(None, {"u": xin[:1]})
    res["export"] = {"bytes": len(onnx_bytes), "matrix_vs_fft_max_diff": res_mat, "onnx_vs_torch_max_diff": worst,
                     "page_probe": probe, "cpu_ms_per_call": (time.time() - tm) / 20 * 1000, "opset": 17,
                     "input": "u, 1 x 2 x 64 x 64 (current field, previous field)", "output": "u_next, 1 x 1 x 64 x 64"}
    wbuf = io.BytesIO()
    torch.save(net.state_dict(), wbuf)
    res["seconds_total"] = round(time.time() - t_all, 1)
    return {"results": res, "onnx": onnx_bytes, "weights": wbuf.getvalue()}


@app.local_entrypoint()
def main(epochs: int = 60, smoke: bool = False, vel: bool = False):
    out = train.remote(epochs, smoke, vel)
    res = out["results"]
    tag = ("_vel" if vel else "") + ("_smoke" if smoke else "")
    mdir = os.path.join(ROOT, "6_Models", "lab_wave2" + tag)
    os.makedirs(mdir, exist_ok=True)
    with open(os.path.join(mdir, "fno_wave2.onnx"), "wb") as f:
        f.write(out["onnx"])
    with open(os.path.join(mdir, "fno_wave2.pt"), "wb") as f:
        f.write(out["weights"])
    ev = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals", f"lab_check3_wave2{tag}.json")
    with open(ev, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("training:", {k: v for k, v in res["training"].items() if k != "history"})
    for state, fams in res["scores"].items():
        new = sum(v["new"] for v in fams.values()) / len(fams)
        old = sum(v["old"] for v in fams.values()) / len(fams)
        ch = sum(v["change"] for v in fams.values()) / len(fams)
        print(f"{state:18s} new {100 * new:8.4f} %   single field network {100 * old:8.3f} %   true change {100 * ch:6.2f} %")
    print("export:", res["export"])
    print("wrote", ev, "and", mdir)
