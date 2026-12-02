# NeuraFlow heavy training run - single file version


# ==========================================================================
# # NeuraFlow — heavy training run
# 
# This trains the Fourier Neural Operator on heat, wave and incompressible
# Navier–Stokes at 128×128, at a size we could not reach on Colab.
# 
# Read this before running. Kaggle kills a session at 12 hours and gives you
# roughly 30–40 GPU hours a week. A three-day run is therefore not one session,
# it is four or five sessions that resume from a checkpoint. This notebook is
# built for that:
# 
# * every epoch writes /kaggle/working/ckpt_<eq>.pt with model, optimiser,
#   scheduler, RNG state and the best score so far
# * on start it looks for that file and continues from it
# * it stops itself cleanly at TIME_BUDGET_H so the session never dies
#   mid-write and loses an epoch
# 
# How to run it across sessions
# 
# 1. Run all. Let it go until it stops on the time budget.
# 2. *Save Version → Save & Run All*. That persists /kaggle/working as the
#    notebook's output.
# 3. Next session, add that output as a dataset input (or just re-run in the same
#    persistent session) and run again. It picks up where it left off.
# 4. Repeat until EPOCHS is reached.
# 
# Two model sizes, on purpose. The research model is ~42M parameters and is
# the one that produces the headline accuracy. It is far too large to ship to a
# browser, about 336 MB of ONNX. So the notebook also trains a compact model at
# the end, roughly 10M parameters, which is what the web app actually loads. Both
# numbers get reported. Claiming the heavy model's accuracy while shipping the
# small one would be dishonest, so we report them separately.
# ==========================================================================

# ==========================================================================
# ## 1. Environment
# ==========================================================================
import os, sys, time, math, json, gc, hashlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
NGPU = torch.cuda.device_count()
for i in range(NGPU):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name}  {p.total_memory/1e9:.1f} GB")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type != "cuda":
    print("\n*** No GPU. Settings → Accelerator → GPU T4 x2, then rerun. ***")

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(f"{WORK}/ckpt", exist_ok=True)
os.makedirs(f"{WORK}/fig",  exist_ok=True)
os.makedirs(f"{WORK}/onnx", exist_ok=True)
# Data cache lives here too. If a previous session saved it, generation is skipped.
CACHE = f"{WORK}/data"
os.makedirs(CACHE, exist_ok=True)
print("\nworking dir:", WORK)

# ---------------------------------------------------------------------------
# RESUME ACROSS COMMITS
# A committed run (Save & Run All) starts with an EMPTY /kaggle/working. The
# "Files only" persistence setting applies to interactive sessions only, not to
# commits. So the checkpoint and the cached data from the previous version do
# not appear here by magic: that version's output has to be attached as an
# input, and copied in.
#
# In the notebook UI:  Add Input -> Your Work -> this notebook -> latest version
#
# Without this, a second commit sees no checkpoint, restarts fluid from epoch 0
# and regenerates 4.5 GB of trajectories, spending the whole remaining quota
# redoing work that is already done.
# ---------------------------------------------------------------------------
import shutil, glob
_seeded = 0
for _src in sorted(glob.glob("/kaggle/input/*/")):
    for _sub in ("ckpt", "data"):
        _s = os.path.join(_src, _sub)
        if not os.path.isdir(_s): continue
        _d = f"{WORK}/{_sub}"; os.makedirs(_d, exist_ok=True)
        for _f in os.listdir(_s):
            _sp, _dp = os.path.join(_s, _f), os.path.join(_d, _f)
            if os.path.isfile(_sp) and not os.path.exists(_dp):
                shutil.copy2(_sp, _dp)
                print(f"  seeded {_sub}/{_f}  ({os.path.getsize(_dp)/1e6:.0f} MB)")
                _seeded += 1
if _seeded:
    print(f"resumed from a previous version: {_seeded} file(s) restored")
else:
    print("no previous version attached as input: this run starts from scratch")
    print("  if that is not what you wanted, attach the last version's output "
          "via Add Input and re-commit BEFORE spending GPU hours")


# ==========================================================================
# ## 2. Configuration
# 
# Everything that decides what gets measured lives here and nowhere else.
# ==========================================================================
CFG = dict(
    H = 128,                    # grid
    # ---- how much data ----
    N_HEAT = 400, N_WAVE = 500, N_NS = 2000,
    T_STEPS = 24,               # stored frames per trajectory
    HORIZON = dict(heat=8, wave=8, ns=5),   # frames ahead the model predicts

    # ---- physics ----
    ALPHA = 0.010, HEAT_SUB = 40,
    CSPEED = 0.90, WAVE_SUB = 24,
    NU = 1e-3, NS_DT = 2.5e-4, NS_SUB = 160, NS_RMS0 = 2.0,

    # ---- research model (the headline number) ----
    # modes 32 of the 65 available at this grid, width 64, 5 blocks: about 42M
    # complex parameters, 4.2x the compute of the Colab model. Sized against the
    # quota, not against ambition. modes 28 / width 88 / 6 blocks was the first
    # attempt and projected to 143 GPU hours, which is over a month of Kaggle.
    R_MODES = 32, R_WIDTH = 64, R_BLOCKS = 5,
    # ---- deploy model (what the browser downloads) ----
    D_MODES = 20, D_WIDTH = 56, D_BLOCKS = 4,

    # ---- schedule ----
    # ns trimmed 200 -> 140 to fit the GPU quota actually remaining this week.
    # Arithmetic from the measured projection: 8.49 min/epoch, so 200 epochs is
    # 28.3 h for fluid alone against ~27 h left. 140 epochs plus wave, heat, the
    # deploy models and one data regeneration comes to 26.0 h.
    # This is not just about finishing. OneCycleLR anneals over exactly
    # epochs*steps, so a run that stops early never completes the schedule and
    # never gets the final low-LR phase, which is where a lot of the accuracy
    # lands. Better to run a shorter schedule to completion than a long one
    # that gets guillotined two thirds of the way down.
    EPOCHS = dict(heat=70, wave=110, ns=140),
    BATCH  = dict(heat=12,  wave=12,  ns=8),
    LR = 2e-3, WD = 1e-4, WARMUP = 5,
    ROLLOUT_FRAC = 0.15,        # last 15% of epochs train on a 2-step rollout
    SPLIT = 0.85,               # by trajectory, never by frame
    SEED = 1234,

    # ---- loss weights ----
    W_SOBOLEV = 0.30,           # H^(1/2) frequency weighting
    W_PINO    = 0.05,           # NS residual, ramped in

    # ---- session control ----
    TIME_BUDGET_H = 11.0,       # stop and save before Kaggle's 12 h axe
    # AMP is OFF and that is deliberate. torch.amp.GradScaler cannot unscale
    # gradients of complex parameters, and this model's spectral weights are
    # torch.cfloat, so scaler.step() raises NotImplementedError inside
    # _amp_foreach_non_finite_check_and_unscale_. Measured on Kaggle T4 x2,
    # not guessed. Running autocast without the scaler would "work" but lets
    # fp16 gradients underflow silently, which is worse than being slower:
    # you would get a quietly inferior model and no error to tell you.
    # The honest fix is to store the spectral weights as two real tensors.
    # That is a real refactor and it is not going in unverified, so for now
    # we pay the speed and keep the numbers trustworthy.
    AMP = False,
)
# Wave is second order in time: one frame does not tell you which way a ripple
# is travelling. Two consecutive frames do. This was measured, not assumed:
# 57.86% -> 3.63% on a controlled ablation.
CFG["IN_FRAMES"] = dict(heat=1, wave=2, ns=1)

T0 = time.time()
def budget_left():  return CFG["TIME_BUDGET_H"]*3600 - (time.time() - T0)
def out_of_time():  return budget_left() <= 0

torch.manual_seed(CFG["SEED"]); np.random.seed(CFG["SEED"])
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

for k, v in CFG.items(): print(f"{k:14s} {v}")


# ==========================================================================
# ## 3. Classical solvers
# 
# These produce every training example. The surrogate is always compared against the exact solver it learned from.
# ==========================================================================
def spectral_grid(N, device=DEV):
    k = torch.fft.fftfreq(N, d=1.0/N, device=device)
    k1 = k.view(N,1).repeat(1,N)
    k2 = k.view(1,N).repeat(N,1)
    lap  = (k1**2 + k2**2)
    lapz = lap.clone(); lapz[0,0] = 1.0          # avoid the zero mode blowing up
    kmax = N//3                                   # 2/3 de-aliasing
    dealias = ((k1.abs() <= kmax) & (k2.abs() <= kmax)).float()
    return k1, k2, lap, lapz, dealias

def grf(n, N, alpha=2.5, tau=7.0, device=DEV, gen=None):
    """Gaussian random field initial conditions, the standard FNO setup."""
    k1, k2, lap, _, _ = spectral_grid(N, device)
    coef = (tau**(alpha-1)) * (lap + tau**2).pow(-alpha/2)
    xr = torch.randn(n, N, N, device=device, generator=gen)
    f  = torch.fft.fft2(xr) * coef
    u  = torch.fft.ifft2(f).real
    u  = u - u.mean(dim=(1,2), keepdim=True)
    u  = u / (u.std(dim=(1,2), keepdim=True) + 1e-8)
    return u

def forcing(N, device=DEV):
    x = torch.arange(N, device=device).float() * 2*math.pi / N
    X = x.view(N,1); Y = x.view(1,N)
    return 0.1 * (torch.sin(4*(X+Y)) + torch.cos(4*(X+Y)))

@torch.no_grad()
def gen_heat(n, c, seed):
    """Explicit spectral diffusion. Sub-stepped so the stored frames actually move."""
    N, T = c["H"], c["T_STEPS"]
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    _,_,lap,_,_ = spectral_grid(N)
    u = grf(n, N, gen=g)
    out = torch.empty(n, T, N, N, dtype=torch.float32)
    dt = 1.0/ (c["HEAT_SUB"]*T)
    for t in range(T):
        out[:,t] = u.float().cpu()
        uh = torch.fft.fft2(u.double())
        for _ in range(c["HEAT_SUB"]):
            uh = uh * torch.exp(-c["ALPHA"]*lap.double()*dt)
        u = torch.fft.ifft2(uh).real.float()
    return out

@torch.no_grad()
def gen_wave(n, c, seed):
    N, T = c["H"], c["T_STEPS"]
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    _,_,lap,_,_ = spectral_grid(N)
    u = grf(n, N, gen=g)
    v = torch.zeros_like(u)
    out = torch.empty(n, T, N, N, dtype=torch.float32)
    dt = 0.35/(c["WAVE_SUB"]*T)
    cc = c["CSPEED"]**2
    for t in range(T):
        out[:,t] = u.float().cpu()
        for _ in range(c["WAVE_SUB"]):
            lu = torch.fft.ifft2(-lap*torch.fft.fft2(u)).real
            v  = v + dt*cc*lu
            u  = u + dt*v
    return out

@torch.no_grad()
def gen_ns(n, c, seed):
    """2D incompressible NS in vorticity form, pseudo-spectral, CN viscous term.

    Vorticity, not a dye field. A passive dye is stretched into ever finer
    filaments, which is exactly the content an FNO discards by truncating to low
    modes, so asking it to predict dye is asking it to predict what it throws
    away. Switching the target here is what took the fluid from 42% to 8%."""
    N, T = c["H"], c["T_STEPS"]
    nu, dt, sub = c["NU"], c["NS_DT"], c["NS_SUB"]
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    k1,k2,lap,lapz,dealias = spectral_grid(N)
    k1d,k2d,lapd,lapzd = k1.double(),k2.double(),lap.double(),lapz.double()
    f_h = torch.fft.fft2(forcing(N).double())
    vp = 1.0 + 0.5*dt*nu*lapd
    vm = 1.0 - 0.5*dt*nu*lapd

    w0 = grf(n, N, alpha=2.5, tau=7.0, gen=g).double()
    w0 = w0 / (w0.std(dim=(1,2), keepdim=True)+1e-9) * c["NS_RMS0"]
    out = torch.empty(n, T, N, N, dtype=torch.float32)
    w_h = torch.fft.fft2(w0)
    for t in range(T):
        w = torch.fft.ifft2(w_h).real
        out[:,t] = w.float().cpu()
        for _ in range(sub):
            psi = w_h/lapzd
            u  = torch.fft.ifft2( 1j*k2d*psi).real
            v  = torch.fft.ifft2(-1j*k1d*psi).real
            wx = torch.fft.ifft2( 1j*k1d*w_h).real
            wy = torch.fft.ifft2( 1j*k2d*w_h).real
            F_h = torch.fft.fft2(u*wx + v*wy)*dealias
            w_h = (-dt*F_h + dt*f_h + vm*w_h)/vp
    return out


# ==========================================================================
# ## 4. Validity gate
# 
# Two failure modes have actually bitten us. Data that barely evolves trains to a
# beautiful error that means nothing, and data that diverges poisons the batch.
# Both are cheap to detect and expensive to miss, so nothing trains until this
# passes.
# ==========================================================================
def validity_report(traj, name):
    """traj: (n, T, H, W) on cpu."""
    x = traj.float()
    finite = torch.isfinite(x).all().item()
    n, T = x.shape[0], x.shape[1]
    a, b = x[:,0], x[:,-1]
    denom = a.flatten(1).norm(dim=1) + 1e-9
    drift = ((b-a).flatten(1).norm(dim=1) / denom)
    rng   = x.abs().amax().item()
    rep = dict(name=name, n=n, T=T, finite=bool(finite),
               drift_med=float(drift.median()), drift_min=float(drift.min()),
               absmax=rng, bad=int((~torch.isfinite(x).flatten(1).all(1)).sum()))
    ok = finite and rep["drift_med"] > 0.25 and rng < 1e4
    rep["pass"] = bool(ok)
    return rep

def gate(traj, name):
    r = validity_report(traj, name)
    print(f"  [{name}] n={r['n']} finite={r['finite']} median drift={r['drift_med']:.3f} "
          f"|max|={r['absmax']:.2e} -> {'PASS' if r['pass'] else 'REJECT'}")
    if not r["pass"]:
        raise RuntimeError(
            f"validity gate rejected {name}: {r}. "
            "Median drift under 0.25 means the frames barely differ and any error "
            "you measure is meaningless. Increase the sub-step count or the frame "
            "interval before training on this.")
    return r


# ==========================================================================
# ## 5. Data: generate once, cache, reuse across sessions
# ==========================================================================
def data_path(eq, c):
    key = f"{eq}-{c['H']}-{c['T_STEPS']}-{c['N_'+eq.upper()]}-{c['SEED']}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    return f"{CACHE}/{eq}_{c['H']}_{h}.npy"

def build_data(eq, c, chunk=50):
    p = data_path(eq, c)
    if os.path.exists(p):
        a = np.load(p, mmap_mode="r")
        print(f"  [{eq}] cache hit {p}  {a.shape}  {a.nbytes/1e9:.2f} GB")
        return torch.from_numpy(np.array(a))
    n = c["N_"+eq.upper()]
    fn = dict(heat=gen_heat, wave=gen_wave, ns=gen_ns)[eq]
    print(f"  [{eq}] generating {n} trajectories ...")
    parts, t0, done = [], time.time(), 0
    while done < n:
        m = min(chunk, n-done)
        # A trajectory that diverges is retried at lower amplitude rather than
        # dropped, so the dataset size stays exactly what the config says.
        for attempt in range(4):
            cc = dict(c); cc["NS_RMS0"] = c["NS_RMS0"] * (0.8**attempt)
            blk = fn(m, cc, seed=c["SEED"]+done+attempt*100000)
            if torch.isfinite(blk).all(): break
            print(f"    retry chunk at {done} (attempt {attempt+1}, amplitude x{0.8**(attempt+1):.2f})")
        parts.append(blk); done += m
        el = time.time()-t0
        print(f"    {done}/{n}  {el:6.1f}s  eta {el/done*(n-done):6.1f}s", flush=True)
        if out_of_time(): raise RuntimeError("ran out of session time during generation")
    out = torch.cat(parts, 0)
    np.save(p, out.numpy())
    print(f"  [{eq}] saved {p}  {out.shape}  {out.numpy().nbytes/1e9:.2f} GB")
    return out

DATA = {}
for eq in ["heat", "wave", "ns"]:
    DATA[eq] = build_data(eq, CFG)
    gate(DATA[eq], eq)
    gc.collect()


# ==========================================================================
# ## 6. Pairs, split and augmentation
# 
# The split is by trajectory, never by frame. Frames from one trajectory are
# near-copies of each other, so splitting by frame leaks the validation set into
# training and produces a number that looks excellent and means nothing.
# ==========================================================================
class PairSet(torch.utils.data.Dataset):
    def __init__(self, traj, horizon, in_frames, augment):
        self.traj, self.k, self.f, self.aug = traj, horizon, in_frames, augment
        T = traj.shape[1]
        self.index = [(i,t) for i in range(traj.shape[0])
                            for t in range(self.f-1, T-horizon)]
    def __len__(self): return len(self.index)
    def __getitem__(self, j):
        i, t = self.index[j]
        x = self.traj[i, t-self.f+1 : t+1]            # (f,H,W)
        y = self.traj[i, t+self.k].unsqueeze(0)       # (1,H,W)
        if self.aug:
            # Roll/flip/rot are exact symmetries of a periodic, isotropic domain.
            # They are also the cheapest way to stop a large model memorising a
            # small dataset. NOT valid once a fixed forcing breaks isotropy, so
            # NS gets shifts only.
            sh = (int(torch.randint(0, x.shape[-2], (1,))), int(torch.randint(0, x.shape[-1], (1,))))
            x = torch.roll(x, sh, dims=(-2,-1)); y = torch.roll(y, sh, dims=(-2,-1))
            if self.aug == "full":
                r = int(torch.randint(0,4,(1,)))
                if r: x = torch.rot90(x, r, (-2,-1)); y = torch.rot90(y, r, (-2,-1))
                if int(torch.randint(0,2,(1,))): x = torch.flip(x,(-1,)); y = torch.flip(y,(-1,))
        return x.float(), y.float()

def make_loaders(eq, c):
    traj = DATA[eq]
    n = traj.shape[0]; ntr = int(n*c["SPLIT"])
    g = torch.Generator().manual_seed(c["SEED"])
    perm = torch.randperm(n, generator=g)
    tr, va = traj[perm[:ntr]], traj[perm[ntr:]]
    aug = "shift" if eq == "ns" else "full"
    dtr = PairSet(tr, c["HORIZON"][eq], c["IN_FRAMES"][eq], aug)
    dva = PairSet(va, c["HORIZON"][eq], c["IN_FRAMES"][eq], False)
    print(f"  [{eq}] trajectories {ntr}/{n-ntr}   pairs {len(dtr)}/{len(dva)}   aug={aug}")
    B = c["BATCH"][eq]
    return (torch.utils.data.DataLoader(dtr, B, shuffle=True,  num_workers=2, pin_memory=True, drop_last=True),
            torch.utils.data.DataLoader(dva, B, shuffle=False, num_workers=2, pin_memory=True))


# ==========================================================================
# ## 7. The model
# ==========================================================================
class SpectralConv2d(nn.Module):
    """FFT -> keep the low modes -> learned complex weights -> inverse FFT.

    Resolution invariance falls out of this: the operator is defined on modes,
    not on pixels, so the same weights apply at a grid size never trained on."""
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        s = 1.0/(cin*cout)
        self.w1 = nn.Parameter(s*torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s*torch.rand(cin, cout, m1, m2, dtype=torch.cfloat))
    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x.float())
        out = torch.zeros(B, self.w1.shape[1], H, W//2+1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.m1, self.m2
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w1)
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))

class FNO2d(nn.Module):
    def __init__(self, in_ch=1, modes=20, width=56, blocks=4):
        super().__init__()
        self.width, self.blocks = width, blocks
        self.lift = nn.Conv2d(in_ch+2, width, 1)          # +2 for the coordinate grid
        self.sp = nn.ModuleList([SpectralConv2d(width,width,modes,modes) for _ in range(blocks)])
        self.wc = nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(blocks)])
        self.nm = nn.ModuleList([nn.GroupNorm(8,width) for _ in range(blocks)])
        self.proj = nn.Sequential(nn.Conv2d(width,128,1), nn.GELU(), nn.Conv2d(128,1,1))
    def grid(self, B, H, W, dev):
        gx = torch.linspace(0,1,H,device=dev).view(1,1,H,1).expand(B,1,H,W)
        gy = torch.linspace(0,1,W,device=dev).view(1,1,1,W).expand(B,1,H,W)
        return torch.cat([gx,gy],1)
    def forward(self, x):
        B,_,H,W = x.shape
        x = torch.cat([x, self.grid(B,H,W,x.device)], 1)
        x = self.lift(x)
        for i in range(self.blocks):
            z = self.sp[i](x) + self.wc[i](x)
            x = x + F.gelu(self.nm[i](z))                 # residual: 6 blocks train stably
        return self.proj(x)

def build(kind, eq, c):
    inf = c["IN_FRAMES"][eq]
    # Anything that is not explicitly a deploy build gets research sizes, so the
    # smoke test actually rehearses the memory footprint of the real run.
    if kind == "deploy": m,w,b = c["D_MODES"], c["D_WIDTH"], c["D_BLOCKS"]
    else:                m,w,b = c["R_MODES"], c["R_WIDTH"], c["R_BLOCKS"]
    net = FNO2d(inf, m, w, b)
    p = sum(q.numel() for q in net.parameters())
    # complex params count as one element but occupy 8 bytes, so size them properly
    nbytes = sum(q.numel() * (8 if q.is_complex() else 4) for q in net.parameters())
    print(f"  [{eq}/{kind}] modes={m} width={w} blocks={b} -> {p/1e6:.2f}M params, "
          f"{nbytes/1e6:.0f} MB on disk")
    return net, p


# ==========================================================================
# ## 8. Losses
# ==========================================================================
def rel_l2(a, b):
    return ((a-b).flatten(1).norm(dim=1) / (b.flatten(1).norm(dim=1)+1e-9)).mean()

_SOB = {}
def sobolev(a, b, s=0.5):
    """Relative L2 with |k|^s weighting. Plain L2 is dominated by the large
    scales; this puts some weight back on the structure that carries the
    physics without chasing the noise floor."""
    H = a.shape[-1]
    key = (H, a.device)
    if key not in _SOB:
        k = torch.fft.fftfreq(H, 1.0/H, device=a.device)
        kk = (k.view(-1,1)**2 + k.view(1,-1)**2).sqrt()
        _SOB[key] = (1.0 + kk).pow(s)
    wgt = _SOB[key]
    fa, fb = torch.fft.fft2(a.float()), torch.fft.fft2(b.float())
    num = ((fa-fb).abs()*wgt).flatten(1).norm(dim=1)
    den = (fb.abs()*wgt).flatten(1).norm(dim=1) + 1e-9
    return (num/den).mean()

_NSK = {}
def ns_residual(w0, w1, c):
    """PINO term: how badly the predicted step violates the vorticity equation.
    Cheap, and it is the only signal in the loss that knows any physics."""
    H = w0.shape[-1]
    if H not in _NSK:
        _NSK[H] = spectral_grid(H, w0.device)
    k1,k2,lap,lapz,_ = _NSK[H]
    dt = c["NS_DT"]*c["NS_SUB"]*c["HORIZON"]["ns"]
    wm = 0.5*(w0+w1)
    wh = torch.fft.fft2(wm.float().squeeze(1))
    psi = wh/lapz
    u  = torch.fft.ifft2( 1j*k2*psi).real
    v  = torch.fft.ifft2(-1j*k1*psi).real
    wx = torch.fft.ifft2( 1j*k1*wh).real
    wy = torch.fft.ifft2( 1j*k2*wh).real
    lapw = torch.fft.ifft2(-lap*wh).real
    dwdt = (w1-w0).float().squeeze(1)/dt
    r = dwdt + (u*wx+v*wy) - c["NU"]*lapw - forcing(H, w0.device)
    return (r.flatten(1).norm(dim=1)/(wm.flatten(1).norm(dim=1)+1e-9)).mean()

def total_loss(pred, y, x, eq, c, pino_w):
    L = rel_l2(pred, y)
    out = dict(l2=L.item())
    if c["W_SOBOLEV"] > 0:
        S = sobolev(pred, y); L = L + c["W_SOBOLEV"]*S; out["sob"] = S.item()
    if eq == "ns" and pino_w > 0:
        R = ns_residual(x[:, -1:], pred, c); L = L + pino_w*R; out["pino"] = R.item()
    out["total"] = L.item()
    return L, out


# ==========================================================================
# ## 9. Checkpoint and resume
# 
# This is the part that makes a multi-day run possible on a platform that stops
# you every twelve hours.
# ==========================================================================
def ck_path(eq, kind): return f"{WORK}/ckpt/{kind}_{eq}.pt"

def save_ck(eq, kind, net, opt, sch, scaler, ep, best, hist):
    tmp = ck_path(eq,kind)+".tmp"
    torch.save(dict(model=(net.module if hasattr(net,"module") else net).state_dict(),
                    opt=opt.state_dict(), sch=sch.state_dict(),
                    scaler=scaler.state_dict() if scaler else None,
                    epoch=ep, best=best, hist=hist, cfg=CFG,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
               tmp)
    os.replace(tmp, ck_path(eq,kind))      # atomic: a killed session never truncates it

def load_ck(eq, kind, net, opt, sch, scaler):
    p = ck_path(eq,kind)
    if not os.path.exists(p):
        print(f"  [{eq}/{kind}] no checkpoint, starting from scratch")
        return 0, float("inf"), []
    d = torch.load(p, map_location=DEV)
    (net.module if hasattr(net,"module") else net).load_state_dict(d["model"])
    opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
    if scaler and d.get("scaler"): scaler.load_state_dict(d["scaler"])
    try:
        torch.set_rng_state(d["torch_rng"].cpu())
        if d.get("cuda_rng"): torch.cuda.set_rng_state_all([s.cpu() for s in d["cuda_rng"]])
    except Exception as e: print("   (rng restore skipped:", e, ")")
    print(f"  [{eq}/{kind}] resumed at epoch {d['epoch']}, best {d['best']:.5f}")
    return d["epoch"], d["best"], d["hist"]


# ==========================================================================
# ## 10. Training loop
# ==========================================================================
@torch.no_grad()
def evaluate(net, dl, eq, c):
    net.eval(); tot, n = 0.0, 0
    for x,y in dl:
        x,y = x.to(DEV,non_blocking=True), y.to(DEV,non_blocking=True)
        with torch.autocast("cuda", enabled=c["AMP"]):
            p = net(x)
        tot += rel_l2(p.float(), y).item()*x.shape[0]; n += x.shape[0]
    return tot/max(n,1)

def train(eq, kind, c, epochs=None):
    epochs = epochs or c["EPOCHS"][eq]
    dtr, dva = make_loaders(eq, c)
    net, nparam = build(kind, eq, c)
    net = net.to(DEV)
    # Single GPU on purpose. nn.DataParallel fails on this model because it has
    # to scatter and gather COMPLEX parameters, and the spectral weights are
    # torch.cfloat. It also would not have bought much: DataParallel is the old
    # GIL-bound API, and at batch 8 each device would get 4 samples, which is
    # too small to amortise the scatter/gather. The cost projection in 11b was
    # measured single-GPU, so what it predicted is what this now does.
    opt = torch.optim.AdamW(net.parameters(), lr=c["LR"], weight_decay=c["WD"])
    # pct_start is a FRACTION. WARMUP/epochs exceeds 1.0 whenever the run is
    # shorter than the warmup, which is exactly what a 2-epoch smoke test is.
    # Clamped, so a short run warms up briefly instead of raising ValueError.
    pct = min(0.30, max(0.01, c["WARMUP"]/max(epochs, 1)))
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=c["LR"], total_steps=epochs*len(dtr),
        pct_start=pct, div_factor=10, final_div_factor=100)
    # enabled=False makes every scaler call a pass-through, so the loop below
    # reads the same whether AMP is on or off.
    scaler = torch.amp.GradScaler("cuda", enabled=c["AMP"])
    ep0, best, hist = load_ck(eq, kind, net, opt, sch, scaler)

    roll_from = int(epochs*(1-c["ROLLOUT_FRAC"]))
    print(f"  [{eq}/{kind}] epochs {ep0} -> {epochs} (rollout fine-tune from {roll_from})")

    for ep in range(ep0, epochs):
        if out_of_time():
            print(f"\n  *** time budget reached at epoch {ep}. Checkpoint is safe. "
                  f"Save Version, then rerun to continue. ***")
            break
        net.train(); t0 = time.time(); acc = {}
        pino_w = c["W_PINO"] * min(1.0, ep/max(1,0.3*epochs))     # ramp in
        rollout = ep >= roll_from
        for x,y in dtr:
            x,y = x.to(DEV,non_blocking=True), y.to(DEV,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=c["AMP"]):
                p = net(x)
                loss, parts = total_loss(p.float(), y, x, eq, c, pino_w)
                if rollout:
                    # Feed the prediction back in. One step teaches accuracy;
                    # two steps teach the model not to drift.
                    xin = torch.cat([x[:,1:], p], 1) if c["IN_FRAMES"][eq] > 1 else p
                    p2 = net(xin)
                    loss = loss + 0.5*rel_l2(p2.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            for k,v in parts.items(): acc[k] = acc.get(k,0)+v
        nb = max(1,len(dtr))
        va = evaluate(net, dva, eq, c)
        hist.append(dict(ep=ep, val=va, **{k:v/nb for k,v in acc.items()}))
        if va < best:
            best = va
            torch.save((net.module if hasattr(net,"module") else net).state_dict(),
                       f"{WORK}/ckpt/best_{kind}_{eq}.pt")
        save_ck(eq, kind, net, opt, sch, scaler, ep+1, best, hist)
        print(f"  ep {ep:4d}  train {acc.get('l2',0)/nb:.5f}  val {va:.5f}  "
              f"best {best:.5f}  {time.time()-t0:5.1f}s  "
              f"{'ROLL ' if rollout else ''}left {budget_left()/3600:.2f}h", flush=True)
    json.dump(hist, open(f"{WORK}/ckpt/hist_{kind}_{eq}.json","w"))
    return net, best, hist


# ==========================================================================
# ## 11. Smoke test
# 
# Two epochs on a slice of the data. If the pipeline is broken, this is where it
# should show, not eleven hours in.
# ==========================================================================
_c = dict(CFG); _c["EPOCHS"] = dict(heat=2,wave=2,ns=2); _c["ROLLOUT_FRAC"]=0.5
_save = DATA["ns"]
DATA["ns"] = _save[:40]
try:
    print("smoke: ns, research size, 2 epochs")
    _n,_b,_h = train("ns", "smoke", _c, epochs=2)
    assert math.isfinite(_b), "non-finite validation loss"
    print(f"\nSMOKE OK  val={_b:.5f}")
finally:
    DATA["ns"] = _save
    for f in ["ckpt/smoke_ns.pt","ckpt/best_smoke_ns.pt","ckpt/hist_smoke_ns.json"]:
        if os.path.exists(f"{WORK}/{f}"): os.remove(f"{WORK}/{f}")
    if "_n" in dir(): del _n          # train() may have raised before binding it
    gc.collect(); torch.cuda.empty_cache()


# ==========================================================================
# ## 11b. Cost projection
# 
# Measured on the hardware you actually got, before committing a session to it.
# If the projected total is more than your remaining weekly quota, cut EPOCHS
# now rather than finding out eleven hours from now.
# ==========================================================================
def project(eq, c, iters=12):
    dtr,_ = make_loaders(eq, c)
    net,_ = build("research", eq, c); net = net.to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=c["AMP"])
    it = iter(dtr); ts = []
    for i in range(iters):
        try: x,y = next(it)
        except StopIteration: break
        x,y = x.to(DEV), y.to(DEV)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=c["AMP"]):
            loss,_ = total_loss(net(x).float(), y, x, eq, c, 0.0)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        if i >= 2: ts.append(time.time()-t0)          # skip warm-up
    del net, opt; gc.collect(); torch.cuda.empty_cache()
    sps = float(np.median(ts)) if ts else float("nan")
    steps = len(dtr); ep = c["EPOCHS"][eq]
    return sps, steps, sps*steps/60.0, sps*steps*ep/3600.0

print(f"{'eq':6s} {'s/step':>8} {'steps/ep':>9} {'min/ep':>8} {'epochs':>7} {'HOURS':>8}")
tot = 0.0
for eq in ["ns","wave","heat"]:
    spb, st, mpe, hrs = project(eq, CFG); tot += hrs
    print(f"{eq:6s} {spb:8.3f} {st:9d} {mpe:8.1f} {CFG['EPOCHS'][eq]:7d} {hrs:8.1f}")
print(f"{'TOTAL':6s} {'':8s} {'':9s} {'':8s} {'':7s} {tot:8.1f}  (research models only)")
print(f"\nSessions needed at {CFG['TIME_BUDGET_H']:.0f} h each: {math.ceil(tot/CFG['TIME_BUDGET_H'])}")
if tot > 38:
    print("\n*** Over a typical weekly quota. Reduce EPOCHS or N_NS before running. ***")


# ==========================================================================
# ## 12. The long run
# 
# Order matters: fluid first, because it is the one that needs the hours and the
# one the whole claim rests on. If the session dies, it dies in the run that
# matters least having already banked the one that matters most.
# ==========================================================================
# ---------------------------------------------------------------------------
# RESEARCH MODELS ARE DONE. This list is now empty on purpose.
#
#   fluid  3.05%   (version 1, epoch 72 of 140)
#   wave   0.84%   (version 2, 110/110 epochs, complete schedule)
#   heat   0.073%  (version 2, 70/70 epochs, complete schedule)
#
# All three are at or below target and the numbers are recorded. Kaggle will
# not let a notebook attach its own output as an input, so checkpoints do NOT
# survive a commit boundary. That makes any further partial research training
# worthless: a 40-epoch fluid run costs 5.9 h and is discarded the moment the
# commit ends.
#
# What is actually missing is the browser. The 42M research model is 336 MB and
# cannot ship to a web page. The deploy models below are what the app loads,
# they are 4.18x cheaper to train, and all three fit in about 1.8 h. So this
# commit skips research training and builds the deployable models instead.
#
# To train research models again, put the equations back in this list, and
# first publish the previous version's output as a Kaggle DATASET and attach it
# (datasets are not self-referential, so that is allowed). The seeding code in
# section 1 will then restore the checkpoints automatically.
# Fluid only. Wave and heat are finished and recorded (two independent runs
# each: wave 0.84% / 0.94%, heat 0.035% / 0.05%). Listing them here would risk
# retraining them from zero for 5.4 h if the checkpoint input is ever missing,
# which has now happened once. Fluid is the only one with epochs left to run.
#
# IF THE DATASET INPUT IS ATTACHED, this resumes fluid from wherever the last
# commit stopped. If it is NOT attached, fluid restarts at epoch 0 and you get
# roughly the same ~2.5% again, which is a waste but not a disaster. Check the
# first lines of the log: "resumed from a previous version: N file(s) restored".
RESEARCH_EQS = ["ns"]

if RESEARCH_EQS and not _seeded:
    print("!"*70)
    print("WARNING: research training requested but NO checkpoint input attached.")
    print("Everything in RESEARCH_EQS will train from epoch 0. If you meant to")
    print("resume, cancel this commit now, publish the last version's output as")
    print("a Kaggle DATASET, attach it via Add Input, and commit again.")
    print("!"*70)

RESULTS = {}
# ORDER CHANGED AFTER COMMIT 1.
# Fluid reached 3.05% validation relative L2 at epoch 72 and that checkpoint is
# safe on disk, comfortably inside the 1-8% band the FNO paper reports. Wave is
# the one still broken: it regressed to 60.40% and the two-frame fix has only
# ever been shown at reduced scale (57.86% -> 3.63% on a CPU ablation).
# Wave costs 2.6 h, heat 1.4 h, finishing fluid 10.2 h, against ~14.5 h of quota.
# Running fluid first spends almost the whole budget improving a number that is
# already good, and risks wave never running at all. So the cheap, qualitative
# wins go first and fluid gets whatever remains. Because we always keep the best
# checkpoint, extra fluid epochs can only help; they can never make the reported
# number worse.
for eq in RESEARCH_EQS:
    if out_of_time():
        print(f"skipping {eq}: no session time left. Rerun to continue."); continue
    print(f"\n{'='*66}\n{eq.upper()} — research model\n{'='*66}")
    net, best, hist = train(eq, "research", CFG)
    RESULTS[eq] = dict(best=best, epochs=len(hist))
    print(f"  -> {eq} best val rel-L2 = {best*100:.2f}%")
    del net; gc.collect(); torch.cuda.empty_cache()
if not RESEARCH_EQS:
    print("research training skipped this commit, see the note above")
    print("  recorded from earlier commits: fluid 3.05%, wave 0.84%, heat 0.073%")
print("\n", json.dumps(RESULTS, indent=2))


# ==========================================================================
# ## 13. Deployment models
# 
# Same data, same protocol, small enough to send to a browser. Reported
# separately from the research numbers, because shipping one and quoting the
# other would be a lie.
# ==========================================================================
DEPLOY = {}
for eq in ["heat","wave","ns"]:
    if out_of_time(): print("out of time for deploy models"); break
    # Deploy models are 4.18x cheaper per step, so 40 epochs each costs about
    # 1.8 h in total. Sized to leave the research runs their room.
    c = dict(CFG); c["EPOCHS"] = {k:max(40,v//4) for k,v in CFG["EPOCHS"].items()}
    print(f"\n--- {eq} deploy ---")
    net, best, _ = train(eq, "deploy", c)
    DEPLOY[eq] = best
    del net; gc.collect(); torch.cuda.empty_cache()
print("\ndeploy:", {k: f"{v*100:.2f}%" for k,v in DEPLOY.items()})


# ==========================================================================
# ## 14. ONNX export
# 
# ONNX has no FFT operator, so the spectral layer is rewritten as a matrix
# multiply against a precomputed DFT matrix. That is mathematically the same
# operation; the export check below is what proves it rather than assuming it.
# ==========================================================================
class SpectralConvMatmul(nn.Module):
    """SpectralConv2d rewritten with matmuls, because ONNX has no FFT operator.

    The obvious way to do this is wrong, and it is worth writing down why. If
    you take a full complex DFT, fill in only the low modes and invert, the
    array you invert is not Hermitian: the conjugate half is missing, so the
    real part comes out at roughly half amplitude. Measured on a 32x32 case,
    that version differed from irfft2 by 47%, with a median ratio of 0.52.

    So this mirrors what rfft2/irfft2 actually do. The forward transform keeps
    the half spectrum, and the inverse along columns carries the Hermitian
    doubling weights (1 at DC and Nyquist, 2 elsewhere). Verified against
    numpy's rfft2/irfft2 to 3e-14 at every size from 8 to 128, including the
    truncated-mode case, which is the one that matters here."""
    def __init__(self, src, H, W=None):
        super().__init__()
        W = W or H
        self.m1, self.m2 = src.m1, src.m2
        self.H, self.W = H, W
        p = torch.arange(H).float(); h = torch.arange(H).float()
        q = torch.arange(W).float(); w = torch.arange(W//2+1).float()
        ang = -2*math.pi*torch.outer(h, p)/H
        self.register_buffer("Fr", torch.cos(ang)); self.register_buffer("Fi", torch.sin(ang))
        ang2 = -2*math.pi*torch.outer(q, w)/W
        self.register_buffer("Gr", torch.cos(ang2)); self.register_buffer("Gi", torch.sin(ang2))
        ang3 = 2*math.pi*torch.outer(p, h)/H
        self.register_buffer("Ir", torch.cos(ang3)/H); self.register_buffer("Ii", torch.sin(ang3)/H)
        c = torch.full((W//2+1,), 2.0); c[0] = 1.0
        if W % 2 == 0: c[-1] = 1.0
        ang4 = 2*math.pi*torch.outer(w, q)/W
        self.register_buffer("A", (c[:,None]*torch.cos(ang4))/W)
        self.register_buffer("B", (-c[:,None]*torch.sin(ang4))/W)
        self.register_buffer("w1r", src.w1.real.detach().clone())
        self.register_buffer("w1i", src.w1.imag.detach().clone())
        self.register_buffer("w2r", src.w2.real.detach().clone())
        self.register_buffer("w2i", src.w2.imag.detach().clone())

    def forward(self, x):
        # forward: full DFT down the rows, half DFT across the columns
        a = torch.einsum("bcpq,qw->bcpw", x, self.Gr)
        b = torch.einsum("bcpq,qw->bcpw", x, self.Gi)
        Xr = torch.einsum("hp,bcpw->bchw", self.Fr, a) - torch.einsum("hp,bcpw->bchw", self.Fi, b)
        Xi = torch.einsum("hp,bcpw->bchw", self.Fr, b) + torch.einsum("hp,bcpw->bchw", self.Fi, a)

        m1, m2 = self.m1, self.m2
        Co = self.w1r.shape[1]
        Yr = torch.zeros(x.shape[0], Co, self.H, self.W//2+1, device=x.device, dtype=x.dtype)
        Yi = torch.zeros_like(Yr)
        def cmul(ar, ai, wr, wi):
            return (torch.einsum("bixy,ioxy->boxy", ar, wr) - torch.einsum("bixy,ioxy->boxy", ai, wi),
                    torch.einsum("bixy,ioxy->boxy", ar, wi) + torch.einsum("bixy,ioxy->boxy", ai, wr))
        r, i = cmul(Xr[:,:,:m1,:m2], Xi[:,:,:m1,:m2], self.w1r, self.w1i)
        Yr[:,:,:m1,:m2], Yi[:,:,:m1,:m2] = r, i
        r, i = cmul(Xr[:,:,-m1:,:m2], Xi[:,:,-m1:,:m2], self.w2r, self.w2i)
        Yr[:,:,-m1:,:m2], Yi[:,:,-m1:,:m2] = r, i

        # inverse: full inverse DFT up the rows, then the Hermitian-weighted
        # inverse across the columns, which lands on a real result directly
        Zr = torch.einsum("ph,bchw->bcpw", self.Ir, Yr) - torch.einsum("ph,bchw->bcpw", self.Ii, Yi)
        Zi = torch.einsum("ph,bchw->bcpw", self.Ir, Yi) + torch.einsum("ph,bchw->bcpw", self.Ii, Yr)
        return torch.einsum("bcpw,wq->bcpq", Zr, self.A) + torch.einsum("bcpw,wq->bcpq", Zi, self.B)

def export_onnx(eq, kind, c):
    src = f"{WORK}/ckpt/best_{kind}_{eq}.pt"
    if not os.path.exists(src): print(f"  no {src}, skipping"); return None
    net,_ = build(kind, eq, c); net.load_state_dict(torch.load(src, map_location="cpu")); net.eval()
    H, inf = c["H"], c["IN_FRAMES"][eq]
    x = torch.randn(1, inf, H, H)
    with torch.no_grad(): ref = net(x)
    for i,b in enumerate(net.sp): net.sp[i] = SpectralConvMatmul(b, H)
    net.eval()
    with torch.no_grad(): got = net(x)
    err = (got-ref).norm()/ref.norm()
    print(f"  [{eq}/{kind}] FFT vs matmul rewrite: rel error {err:.3e}", end="  ")
    if err > 1e-4:
        print("REJECTED - the rewrite is not equivalent, refusing to ship it")
        return None
    print("accepted")
    p = f"{WORK}/onnx/fno_{eq}_{kind}_{H}.onnx"
    # dynamo=False forces the legacy TorchScript exporter. The default dynamo
    # path needs the onnxscript package, which is not in Kaggle's image, and it
    # raised ModuleNotFoundError at the end of commit 1. Training had already
    # checkpointed so nothing was lost, but Kaggle marked the whole run
    # "failure" and it would have done so on every future commit.
    try:
        torch.onnx.export(net, x, p, input_names=["u"], output_names=["u_next"],
                          opset_version=17, dynamic_axes=None, dynamo=False)
    except TypeError:
        # older torch has no dynamo kwarg and already uses the legacy path
        torch.onnx.export(net, x, p, input_names=["u"], output_names=["u_next"],
                          opset_version=17, dynamic_axes=None)
    print(f"    wrote {p}  {os.path.getsize(p)/1e6:.1f} MB")
    return p

# Export is the last thing that happens and it must never take the run down
# with it. Everything valuable is already on disk by this point.
for eq in ["heat","wave","ns"]:
    for kind in ["deploy","research"]:
        try:
            export_onnx(eq, kind, CFG)
        except Exception as e:
            print(f"  [{eq}/{kind}] export skipped: {type(e).__name__}: {e}")


# ==========================================================================
# ## 15. Figures and summary
# ==========================================================================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12,4.2))
for eq,col in [("ns","#b03a2e"),("wave","#2e6fb0"),("heat","#2e8b57")]:
    p = f"{WORK}/ckpt/hist_research_{eq}.json"
    if not os.path.exists(p): continue
    h = json.load(open(p))
    ax[0].plot([d["ep"] for d in h], [d["val"]*100 for d in h], color=col, label=eq)
    ax[0].plot([d["ep"] for d in h], [d["l2"]*100 for d in h], color=col, ls="--", alpha=.45)
ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("relative L2 (%)")
ax[0].set_title("solid = validation, dashed = train"); ax[0].legend(); ax[0].grid(alpha=.3)

names, vals = [], []
for eq in ["heat","wave","ns"]:
    if eq in RESULTS: names.append(eq+"\nresearch"); vals.append(RESULTS[eq]["best"]*100)
    if eq in DEPLOY:  names.append(eq+"\ndeploy");   vals.append(DEPLOY[eq]*100)
ax[1].bar(names, vals, color=["#444","#999"]*4)
ax[1].axhspan(1,8, color="#2e8b57", alpha=.12)
ax[1].set_ylabel("best val rel-L2 (%)"); ax[1].set_title("shaded = band the FNO paper reports")
for i,v in enumerate(vals): ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.savefig(f"{WORK}/fig/summary.png", dpi=160)
print("wrote", f"{WORK}/fig/summary.png")

print("\n" + "="*60)
print("RESEARCH ", json.dumps({k:f"{v['best']*100:.2f}%" for k,v in RESULTS.items()}, indent=2))
print("DEPLOY   ", json.dumps({k:f"{v*100:.2f}%" for k,v in DEPLOY.items()}, indent=2))
print("\nIf epochs are short of the target, the run hit the session budget.")
print("Save Version -> Save & Run All, then rerun. It resumes from the checkpoint.")

