"""Write the two Kaggle notebooks of Lab check 2.

  4_Notebooks/NeuraFlow_Lab_Check2A_NS_Benchmark.ipynb
      The public Navier Stokes benchmark of the FNO paper (Li et al., ICLR 2021, Table 1: viscosity 1e-3, T = 50,
      N = 1000). Downloads NavierStokes_V1e-3_N5000_T50 from the authors' public Google Drive folder, then trains the
      paper's FNO 2D and the lab's fluid network design with the paper's protocol (train_ns_benchmark.py), one per
      GPU on "GPU T4 x2" or one after the other on a single GPU. About 10 hours. Settings: GPU T4 x2, Internet on.

  4_Notebooks/NeuraFlow_Lab_Check2B_Heat_Wave.ipynb
      Retrains the lab's heat and wave networks on a broad set of fields (lab_check2_fields.py), scores them against
      the solver and the exact solutions, and exports fno_heat.onnx and fno_wave.onnx in the page's format. About
      half an hour. Settings: any GPU, Internet on (for onnxruntime).

    python 7_Code/lab_validation/make_lab_check2_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB_A = ROOT / "4_Notebooks" / "NeuraFlow_Lab_Check2A_NS_Benchmark.ipynb"
NB_B = ROOT / "4_Notebooks" / "NeuraFlow_Lab_Check2B_Heat_Wave.ipynb"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


# ================================================================================================ notebook A
A_INTRO = r"""
# NeuraFlow Lab check 2A: the lab's fluid network design on a public benchmark

The lab's fluid network learned from the lab's own fast solver, so until now it had only ever been scored against
data we made. This notebook scores the same kind of network on data we did not make: the Navier Stokes benchmark of
the FNO paper (Li et al., *Fourier neural operator for parametric partial differential equations*, ICLR 2021,
Table 1: vorticity on 64 x 64, viscosity 1e-3, 50 time steps, 1,000 training trajectories). The protocol is the
paper's: the first 1,000 trajectories train, the last 200 test, the network sees 10 steps and rolls out the next 40.

Two networks are trained, one per GPU: the paper's FNO 2D (the published number to reproduce is 0.0128) and the
design inside the lab's fno_fluid_64.onnx. Settings: GPU T4 x2, Internet on.
"""

A_SETUP = r"""
import os, sys, time, json, re, glob, zipfile, subprocess
T0 = time.time()
SMOKE = False          # True: tiny subsets and minutes of training, to check the code path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown", "h5py"], check=False)
import numpy as np, torch
OUT = "/kaggle/working/labcheck2a"
DATA = "/tmp/ns"                     # the 4 GB download stays out of the saved output
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)
NGPU = torch.cuda.device_count()
print("torch", torch.__version__, "|", NGPU, "GPU:", [torch.cuda.get_device_name(i) for i in range(NGPU)])
RESULTS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpus": [torch.cuda.get_device_name(i) for i in range(NGPU)],
           "smoke": SMOKE}
def save_results():
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
"""

A_DOWNLOAD = r"""
# The authors' public folder, linked from the README of the FNO code (github.com/neuraloperator)
FOLDER = "1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-"
PAT = re.compile(r"(navierstokes|ns)_v1e-3_n5000_t50", re.I)

def drive_listing():
    files = {}
    try:
        import gdown
        for f in gdown.download_folder(id=FOLDER, skip_download=True, quiet=True) or []:
            files[os.path.basename(f.path)] = f.id
    except Exception as e:
        print("gdown folder listing failed:", repr(e)[:300])
    if not files:
        import urllib.request
        try:
            req = urllib.request.Request(f"https://drive.google.com/embeddedfolderview?id={FOLDER}",
                                         headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
            for fid, name in re.findall(r'id="entry-([\w-]+)".*?flip-entry-title">([^<]+)<', html, flags=re.S):
                files[name.strip()] = fid
        except Exception as e:
            print("embedded folder view failed:", repr(e)[:300])
    return files

files = drive_listing()
print(len(files), "files in the authors' folder:", sorted(files))
RESULTS["drive_folder_listing"] = sorted(files)
path, src = None, None
match = sorted([n for n in files if PAT.search(n)], key=lambda n: (not n.lower().endswith(".mat"), n))
if match:
    name = match[0]
    dst = os.path.join(DATA, name)
    try:
        import gdown
        gdown.download(id=files[name], output=dst, quiet=False)
        if os.path.exists(dst) and os.path.getsize(dst) > 1e8:
            path, src = dst, f"FNO authors' Google Drive folder {FOLDER}, file {name} (id {files[name]})"
    except Exception as e:
        print("download from the authors' folder failed:", repr(e)[:500])
if path is None:                     # a copy attached as a Kaggle input, used only if the authors' link fails
    local = sorted(p for p in glob.glob("/kaggle/input/**/*", recursive=True)
                   if os.path.isfile(p) and PAT.search(os.path.basename(p)) and p.lower().endswith((".mat", ".zip")))
    if local:
        path = local[0]
        src = (f"Kaggle input {path}: the Kaggle dataset bestofbests9/operator, a copy of the authors' folder (the "
               "authors' Google Drive link refused the download because of too many recent downloads)")
assert path, "the Navier Stokes file could not be obtained"
if path.lower().endswith(".zip"):
    with zipfile.ZipFile(path) as z:
        inner = [n for n in z.namelist() if n.lower().endswith(".mat")]
        z.extract(inner[0], DATA)
        path = os.path.join(DATA, inner[0])
size = os.path.getsize(path)
print(f"source: {src}\nfile: {path}\nsize: {size:,} bytes ({size / 1e9:.3f} GB)")
RESULTS["dataset"] = {"source": src, "file": os.path.basename(path), "bytes": size}
save_results()
"""

A_CONVERT = r"""
# Keep the first 1,000 trajectories for training and the last 200 for testing, as fourier_2d_time.py does
def load_u(path):
    try:
        import scipy.io
        u = scipy.io.loadmat(path, variable_names=["u"])["u"]
        shape = u.shape
        tr = np.ascontiguousarray(u[:1000], dtype=np.float32)
        te = np.ascontiguousarray(u[-200:], dtype=np.float32)
        del u
        fmt = "MATLAB 5 (scipy)"
    except (NotImplementedError, ValueError):
        import h5py                  # MATLAB 7.3 is HDF5 with the axes reversed
        with h5py.File(path, "r") as f:
            d = f["u"]
            shape = tuple(reversed(d.shape))
            tr = np.ascontiguousarray(np.transpose(d[:, :, :, :1000], (3, 2, 1, 0)), dtype=np.float32)
            te = np.ascontiguousarray(np.transpose(d[:, :, :, d.shape[3] - 200:], (3, 2, 1, 0)), dtype=np.float32)
        fmt = "MATLAB 7.3 (h5py)"
    return tr, te, tuple(int(s) for s in shape), fmt

t = time.time()
tr, te, shape, fmt = load_u(path)
print(fmt, "u", shape, "train", tr.shape, "test", te.shape, f"{time.time() - t:.0f} s")
assert shape == (5000, 64, 64, 50), shape
np.save(f"{DATA}/train_u.npy", tr); np.save(f"{DATA}/test_u.npy", te)
RESULTS["dataset"].update({"format": fmt, "shape": list(shape), "train_mean": float(tr.mean()),
                           "train_std": float(tr.std()), "test_std": float(te.std())})
save_results()
del tr, te
if path.startswith(DATA):
    os.remove(path)                  # free the disk, the two arrays are all we need
"""

A_LAUNCH = r"""
# One process per model: in parallel on two GPUs, one after the other on a single GPU
HOURS = 0.05 if SMOKE else 9.0
def launch(model, gpu, hours):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    logf = open(f"{OUT}/{model}.log", "w")
    p = subprocess.Popen([sys.executable, "/tmp/ns/train_ns_benchmark.py", "--model", model, "--hours", str(hours),
                          "--out", OUT, "--data", DATA, "--smoke", str(int(SMOKE))], env=env, stdout=logf,
                         stderr=subprocess.STDOUT)
    return p, logf

def tail(model, n=3):
    try:
        return "".join(open(f"{OUT}/{model}.log").readlines()[-n:])
    except Exception:
        return ""

def wait(jobs, every=600):
    while any(p.poll() is None for p, _ in jobs.values()):
        time.sleep(30 if SMOKE else every)
        for m in jobs:
            print(f"--- {m} ({(time.time() - T0) / 3600:.2f} h)\n{tail(m)}", flush=True)
    for m, (p, f) in jobs.items():
        f.close()
        RESULTS.setdefault("exit_codes", {})[m] = p.returncode
    save_results()

if NGPU >= 2:
    wait({m: launch(m, g, HOURS) for m, g in (("fno2d", 0), ("labnet", 1))})
else:
    for m in ("fno2d", "labnet"):
        wait({m: launch(m, 0, HOURS / 2)})
for m in ("fno2d", "labnet"):
    print(f"===== {m} log, last lines\n{tail(m, 6)}")
"""

A_SUMMARY = r"""
PUBLISHED = {"FNO 3D": 0.0086, "FNO 2D": 0.0128, "U-Net": 0.0245, "TF-Net": 0.0225, "ResNet": 0.0701}
RESULTS["published"] = {"errors": PUBLISHED, "source": "Li et al., ICLR 2021, Table 1, nu = 1e-3, T = 50, N = 1000"}
RESULTS["models"] = {}
for m in ("fno2d", "labnet"):
    p = f"{OUT}/{m}_results.json"
    if os.path.exists(p):
        RESULTS["models"][m] = json.load(open(p))
RESULTS["hours"] = round((time.time() - T0) / 3600, 2)
RESULTS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save_results()
names = {"fno2d": "our FNO 2D (the paper's script)", "labnet": "the lab's fluid network design"}
for m, r in RESULTS["models"].items():
    print(f"{names[m]:36s} test error over the 40 step rollout {r.get('test_full_rel_l2', float('nan')):.4f}"
          f"  (mean per step {r.get('test_step_rel_l2', float('nan')):.4f}), {r.get('epochs')} epochs,"
          f" {r.get('parameters'):,} parameters, {r.get('seconds_per_epoch', 0):.0f} s per epoch")
for k, v in PUBLISHED.items():
    print(f"{'published ' + k:36s} {v:.4f}")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m, r in RESULTS["models"].items():
        if "test_rel_l2_per_step" in r:
            ax[0].semilogy(range(11, 51), r["test_rel_l2_per_step"], label=names[m])
    ax[0].set_xlabel("time step"); ax[0].set_ylabel("test relative L2 at the step"); ax[0].legend(); ax[0].grid(alpha=.3)
    labels = [names[m] for m in RESULTS["models"]] + ["published " + k for k in PUBLISHED]
    vals = [r.get("test_full_rel_l2", np.nan) for r in RESULTS["models"].values()] + list(PUBLISHED.values())
    ax[1].barh(labels, vals, color=["C0"] * len(RESULTS["models"]) + ["0.6"] * len(PUBLISHED))
    ax[1].set_xscale("log"); ax[1].set_xlabel("test relative L2 over the 40 step rollout"); ax[1].invert_yaxis()
    plt.tight_layout(); plt.savefig(f"{OUT}/ns_benchmark.png", dpi=130); plt.close()
    s = np.load(f"{OUT}/fno2d_sample.npz") if os.path.exists(f"{OUT}/fno2d_sample.npz") else None
    if s is not None:
        fig, ax = plt.subplots(2, 3, figsize=(10, 6.4))
        for j, t in enumerate((0, 19, 39)):
            v = np.abs(s["truth"][..., t]).max()
            ax[0, j].imshow(s["truth"][..., t], cmap="RdBu_r", vmin=-v, vmax=v); ax[0, j].set_title(f"public data, step {11 + t}")
            ax[1, j].imshow(s["pred"][..., t], cmap="RdBu_r", vmin=-v, vmax=v); ax[1, j].set_title(f"FNO 2D, step {11 + t}")
        for a in ax.ravel():
            a.axis("off")
        plt.tight_layout(); plt.savefig(f"{OUT}/ns_sample.png", dpi=130); plt.close()
except Exception as e:
    print("figure failed:", e)
print(f"total {RESULTS['hours']} h")
"""


def notebook_a():
    script = (HERE / "train_ns_benchmark.py").read_text()
    return notebook([md(A_INTRO), code(A_SETUP), md("## Data from the authors"), code(A_DOWNLOAD), code(A_CONVERT),
                     md("## Training script (also in 7_Code/lab_validation/train_ns_benchmark.py)"),
                     code("%%writefile /tmp/ns/train_ns_benchmark.py\n" + script), code(A_LAUNCH),
                     md("## Results against the paper"), code(A_SUMMARY)])


# ================================================================================================ notebook B
B_INTRO = r"""
# NeuraFlow Lab check 2B: the lab's heat and wave networks, retrained and checked against exact solutions

The deployed networks only work on the kind of field they were trained on. Scored on the lab page's own starting
fields, the heat network is 32 percent off where the field itself changes by 6 percent, and the wave network is worse
than simply repeating its input on every family tested (lab_check2_old_networks.py). Here both are retrained on a
broad set of fields: Gaussian bumps, sharp hot spots, brush strokes and boxes of either sign, Fourier modes, smooth
random fields and constant offsets. Two designs are compared, the deployed one and a new one (both corners of the
spectrum, a 3 x 3 local path, an output that adds the predicted change to the input). Every network is scored on the
same held out fields against the lab's solver and against the exact solution, and exported in the page's format.

The schemes are exactly those the deployed networks were trained on: 64 x 64 periodic grid, 8 steps ahead; heat
alpha dt = 0.025; wave c dt = 0.036 with damping 0.001, released from rest (the page's analytic stand in makes the
same assumption).
"""

B_SETUP = r"""
import os, sys, time, json, math, re, subprocess
T0 = time.time()
SMOKE = False          # True: tiny data and two epochs, to check the code path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=False)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = "/kaggle/working/labcheck2b" if os.path.isdir("/kaggle/working") else os.path.abspath("labcheck2b")
os.makedirs(OUT, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
DEV = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
print("torch", torch.__version__, "|", DEV)
RESULTS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__, "device": DEV, "smoke": SMOKE}
def save_results():
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
"""

B_DATA = r"""
sys.path.insert(0, os.getcwd())
import importlib, lab_check2_fields as L
importlib.reload(L)
NT_HEAT, NV_HEAT = (40, 10) if SMOKE else (3000, 250)       # heat trajectories of 16 frames, 8 pairs each
NT_WAVE, NV_WAVE = (320, 80) if SMOKE else (24000, 2000)    # wave fields released from rest, one pair each

def heat_pairs(n, seed):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for s in range(0, n, 500):
        fr = [np.stack([L.random_field(rng) for _ in range(min(500, n - s))])]
        for _ in range(2 * L.K - 1):
            fr.append(fr[-1] + L.AH * L.lap(fr[-1]))
        fr = np.stack(fr, 1)                                    # [m, 16, 64, 64]
        X.append(fr[:, :L.K].reshape(-1, L.N, L.N).astype(np.float32))
        Y.append(fr[:, L.K:].reshape(-1, L.N, L.N).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)

def wave_pairs(n, seed):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for s in range(0, n, 2000):
        u = np.stack([L.random_field(rng) for _ in range(min(2000, n - s))])
        X.append(u.astype(np.float32)); Y.append(L.wave_from_rest(u).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)

t = time.time()
DATA = {"heat": (heat_pairs(NT_HEAT, 1), heat_pairs(NV_HEAT, 2)), "wave": (wave_pairs(NT_WAVE, 3), wave_pairs(NV_WAVE, 4))}
SETS, PRESETS = L.test_sets(n=6 if SMOKE else 24)
RESULTS["data"] = {eq: {"train_pairs": int(len(d[0][0])), "val_pairs": int(len(d[1][0]))} for eq, d in DATA.items()}
RESULTS["test_checksum"] = L.checksum(SETS)
print(RESULTS["data"], f"{time.time() - t:.0f} s, test checksum {RESULTS['test_checksum']:.6f}")
"""

B_MODELS = r"""
# ---- the deployed design, copied unchanged from train_fno_colab.ipynb (one corner of the spectrum, 1 x 1 skips)
class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        scale = 1 / (in_ch * out_ch)
        self.w_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
    def compl_mul(self, x_re, x_im):
        out_re = torch.einsum('bixy,ioxy->boxy', x_re, self.w_re) - torch.einsum('bixy,ioxy->boxy', x_im, self.w_im)
        out_im = torch.einsum('bixy,ioxy->boxy', x_re, self.w_im) + torch.einsum('bixy,ioxy->boxy', x_im, self.w_re)
        return out_re, out_im
    def forward(self, x):
        B, C, H, W = x.shape
        xh = torch.fft.rfft2(x, norm='ortho')
        out = torch.zeros(B, self.out_ch, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, H); m2 = min(self.modes2, W // 2 + 1)
        sub = xh[:, :, :m1, :m2]
        re, im = self.compl_mul(sub.real, sub.imag)
        out[:, :, :m1, :m2] = torch.complex(re, im)
        return torch.fft.irfft2(out, s=(H, W), norm='ortho')

class FNO2d(nn.Module):
    def __init__(self, modes1=12, modes2=12, width=32, n_blocks=4, in_ch=1, out_ch=1):
        super().__init__()
        self.lift = nn.Conv2d(in_ch + 2, width, 1)
        self.specs = nn.ModuleList([SpectralConv2d(width, width, modes1, modes2) for _ in range(n_blocks)])
        self.skips = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_blocks)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_ch, 1))
    def forward(self, x):
        B, _, H, W = x.shape
        ys = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        x = torch.cat([x, xs, ys], dim=1)
        x = self.lift(x)
        for sp, sk in zip(self.specs, self.skips):
            x = F.gelu(sp(x) + sk(x))
        return self.proj(x)

class SpectralConv2dExport(nn.Module):
    def __init__(self, in_ch, out_ch, modes1, modes2, H, W):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        self.H, self.W = H, W
        self.Wk = W // 2 + 1
        scale = 1.0 / (in_ch * out_ch)
        self.w_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        invSqW = 1.0 / math.sqrt(W); invSqH = 1.0 / math.sqrt(H)
        kW = torch.arange(self.Wk).float().unsqueeze(1); nW = torch.arange(W).float().unsqueeze(0)
        angW = 2 * math.pi * kW * nW / W
        self.register_buffer('fW_cos', torch.cos(angW) * invSqW); self.register_buffer('fW_msin', -torch.sin(angW) * invSqW)
        kH = torch.arange(H).float().unsqueeze(1); nH = torch.arange(H).float().unsqueeze(0)
        angH = 2 * math.pi * kH * nH / H
        self.register_buffer('fH_cos', torch.cos(angH) * invSqH); self.register_buffer('fH_msin', -torch.sin(angH) * invSqH)
        self.register_buffer('iH_cos', torch.cos(angH) * invSqH); self.register_buffer('iH_sin', torch.sin(angH) * invSqH)
        alpha = torch.ones(self.Wk)
        if W % 2 == 0: alpha[1:-1] = 2.0
        else: alpha[1:] = 2.0
        kWf = torch.arange(self.Wk).float().unsqueeze(0); nWf = torch.arange(W).float().unsqueeze(1)
        angWf = 2 * math.pi * kWf * nWf / W
        self.register_buffer('iW_cos', torch.cos(angWf) * alpha.unsqueeze(0) * invSqW)
        self.register_buffer('iW_sin', torch.sin(angWf) * alpha.unsqueeze(0) * invSqW)
    def forward(self, x):
        Xre = torch.einsum('bchw,kw->bchk', x, self.fW_cos); Xim = torch.einsum('bchw,kw->bchk', x, self.fW_msin)
        Yre = torch.einsum('bchk,jh->bcjk', Xre, self.fH_cos) - torch.einsum('bchk,jh->bcjk', Xim, self.fH_msin)
        Yim = torch.einsum('bchk,jh->bcjk', Xre, self.fH_msin) + torch.einsum('bchk,jh->bcjk', Xim, self.fH_cos)
        m1, m2 = self.modes1, self.modes2
        sr = Yre[:, :, :m1, :m2]; si = Yim[:, :, :m1, :m2]
        oR = torch.einsum('bixy,ioxy->boxy', sr, self.w_re) - torch.einsum('bixy,ioxy->boxy', si, self.w_im)
        oI = torch.einsum('bixy,ioxy->boxy', sr, self.w_im) + torch.einsum('bixy,ioxy->boxy', si, self.w_re)
        pR = F.pad(oR, (0, self.Wk - m2, 0, self.H - m1)); pI = F.pad(oI, (0, self.Wk - m2, 0, self.H - m1))
        Zre = torch.einsum('bchk,jh->bcjk', pR, self.iH_cos) - torch.einsum('bchk,jh->bcjk', pI, self.iH_sin)
        Zim = torch.einsum('bchk,jh->bcjk', pR, self.iH_sin) + torch.einsum('bchk,jh->bcjk', pI, self.iH_cos)
        return torch.einsum('bchk,wk->bchw', Zre, self.iW_cos) - torch.einsum('bchk,wk->bchw', Zim, self.iW_sin)

class FNO2dExport(nn.Module):
    def __init__(self, src, H, W):
        super().__init__()
        self.lift = src.lift; self.skips = src.skips; self.proj = src.proj
        self.H, self.W = H, W
        self.specs = nn.ModuleList()
        for s in src.specs:
            e = SpectralConv2dExport(s.in_ch, s.out_ch, s.modes1, s.modes2, H, W)
            e.w_re.data.copy_(s.w_re.data); e.w_im.data.copy_(s.w_im.data)
            self.specs.append(e)
        ys = torch.linspace(0, 1, H).view(1, 1, H, 1).expand(1, 1, H, W).contiguous()
        xs = torch.linspace(0, 1, W).view(1, 1, 1, W).expand(1, 1, H, W).contiguous()
        self.register_buffer('coord_y', ys); self.register_buffer('coord_x', xs)
    def forward(self, x):
        B = x.shape[0]
        x = torch.cat([x, self.coord_x.expand(B, 1, self.H, self.W), self.coord_y.expand(B, 1, self.H, self.W)], 1)
        x = self.lift(x)
        for sp, sk in zip(self.specs, self.skips):
            x = F.gelu(sp(x) + sk(x))
        return self.proj(x)


# ---- the new design: both corners (Li et al. 2021, as the lab's fluid network), a 3 x 3 periodic local path,
#      the input centred and scaled by its own spread, and an output that adds the predicted change to the input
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
    # copied from 7_Code/fluid/fluid_train_lib.py, the exporter of the deployed fno_fluid_64.onnx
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
    # one cell of periodic padding on each side (exports to ONNX as Slice and Concat)
    x = torch.cat([x[:, :, -1:, :], x, x[:, :, :1, :]], 2)
    return torch.cat([x[:, :, :, -1:], x, x[:, :, :, :1]], 3)

class Local3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3)
    def forward(self, x):
        return self.conv(wrap1(x))

def field_forward(m, u):
    mu = u.mean(dim=(2, 3), keepdim=True)
    sd = torch.sqrt(((u - mu) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-12)
    x = m.lift((u - mu) / sd)
    for sp, lc in zip(m.sp, m.lc):
        x = F.gelu(sp(x) + lc(x))
    d = m.proj(x)
    if m.conserve:                    # heat keeps the mean exactly
        return u + sd * m.s_out * (d - d.mean(dim=(2, 3), keepdim=True))
    return u + sd * m.s_out * d + m.gamma * mu

class FieldNet(nn.Module):
    def __init__(self, s_out, conserve, modes=12, width=24, blocks=4):
        super().__init__()
        self.lift = nn.Conv2d(1, width, 1)
        self.sp = nn.ModuleList([SpectralConv2dBoth(width, width, modes, modes) for _ in range(blocks)])
        self.lc = nn.ModuleList([Local3(width) for _ in range(blocks)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
        self.conserve = conserve
        self.register_buffer("s_out", torch.tensor(float(s_out)))
        self.gamma = nn.Parameter(torch.zeros(1))      # change of the mean over the horizon (wave damping)
    def forward(self, u):
        return field_forward(self, u)

class FieldNetExport(nn.Module):
    def __init__(self, src, H=64):
        super().__init__()
        self.lift, self.lc, self.proj = src.lift, src.lc, src.proj
        self.sp = nn.ModuleList([SpectralConvMatmul(s, H) for s in src.sp])
        self.conserve = src.conserve
        self.register_buffer("s_out", src.s_out.detach().clone())
        self.gamma = nn.Parameter(src.gamma.detach().clone())
    def forward(self, u):
        return field_forward(self, u)
"""

B_TRAIN = r"""
def d4(x, y):
    # a random symmetry of the square, applied to input and target alike (both schemes are symmetric under it)
    if torch.rand(()) < 0.5: x, y = x.flip(-1), y.flip(-1)
    if torch.rand(()) < 0.5: x, y = x.flip(-2), y.flip(-2)
    if torch.rand(()) < 0.5: x, y = x.transpose(-1, -2), y.transpose(-1, -2)
    return x, y

def change_loss(p, x, y):
    # error relative to the true change over the horizon, so near identity steps are not trivially "accurate"
    num = torch.linalg.norm((p - y).flatten(1), dim=1)
    den = torch.linalg.norm((y - x).flatten(1), dim=1) + 2e-3 * torch.linalg.norm(y.flatten(1), dim=1)
    return (num / den).mean()

def fit(net, eq, epochs, tag, bs=64, lr=1e-3):
    (X, Y), (Xv, Yv) = DATA[eq]
    X, Y = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    Xv, Yv = torch.from_numpy(Xv).to(device)[:, None], torch.from_numpy(Yv).to(device)[:, None]
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ipe = math.ceil(len(X) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ipe, pct_start=0.05)
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), device=device)
        tl = 0.0
        for i in range(ipe):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = d4(X[idx][:, None], Y[idx][:, None])
            loss = change_loss(net(xb), xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sch.step()
            tl += loss.item()
        net.eval()
        with torch.no_grad():
            va = float(np.mean([change_loss(net(Xv[i:i + 256]), Xv[i:i + 256], Yv[i:i + 256]).item()
                                for i in range(0, len(Xv), 256)]))
        hist.append({"epoch": ep + 1, "train": tl / ipe, "val": va})
        if va < best:
            best = va
            torch.save(net.state_dict(), f"{OUT}/{tag}.pt")
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  {tag} epoch {ep + 1}/{epochs}: train {tl / ipe:.4f}, validation {va:.4f}"
                  f" (error over the change), {time.time() - t0:.0f} s", flush=True)
    net.load_state_dict(torch.load(f"{OUT}/{tag}.pt", map_location=device))
    return net, {"best_val_error_over_change": best, "history": hist, "seconds": time.time() - t0, "epochs": epochs}

def predictor(net):
    def predict(fields):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(fields), 64):
                xb = torch.from_numpy(np.ascontiguousarray(fields[i:i + 64], dtype=np.float32))[:, None].to(device)
                out.append(net(xb)[:, 0].cpu().numpy())
        return np.concatenate(out)
    return predict
"""

B_RUN = r"""
EPOCHS = 2 if SMOKE else 60
RESULTS["networks"], NETS = {}, {}
for eq in ("heat", "wave"):
    (X, Y), _ = DATA[eq]
    mu = X.mean(axis=(1, 2), keepdims=True)
    sd = np.sqrt(((X - mu) ** 2).mean(axis=(1, 2), keepdims=True) + 1e-12)
    s_out = float(np.sqrt((((Y - X - (Y.mean(axis=(1, 2), keepdims=True) - mu)) / sd) ** 2).mean()))
    for tag, make in ((f"{eq}_deployed_design", lambda: FNO2d()),
                      (f"{eq}_new_design", lambda: FieldNet(s_out, conserve=(eq == "heat")))):
        torch.manual_seed(0)
        net = make()
        nparams = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
        print(f"{tag}: {nparams:,} parameters", flush=True)
        net, info = fit(net, eq, EPOCHS, tag)
        info["parameters"] = int(nparams)
        info["scores"] = L.score_all(eq, predictor(net), SETS, PRESETS)
        info["passes"] = all(r["net_vs_solver_mean"] < r["change_mean"] / 5 for r in info["scores"].values())
        RESULTS["networks"][tag] = info
        NETS[tag] = net
        save_results()
        for fam, r in info["scores"].items():
            print(f"    {fam:38s} net {r['net_vs_solver_mean'] * 100:7.3f} %  against exact {r['net_vs_exact_mean'] * 100:7.3f} %"
                  f"  change {r['change_mean'] * 100:6.2f} %  skill {r['skill']:+.3f}")
        print(f"  {tag}: error below a fifth of the change on every family: {info['passes']}", flush=True)
"""

B_EXPORT = r"""
import onnxruntime as ort

def export(net, path, kind):
    net = net.cpu().eval()
    em = (FNO2dExport(net, 64, 64) if kind == "deployed" else FieldNetExport(net, 64)).eval()
    x = torch.from_numpy(SETS["page presets"].astype(np.float32))[:, None]
    with torch.no_grad():
        d_mat = float((em(x) - net(x)).abs().max())
    kw = dict(input_names=["u"], output_names=["u_next"], opset_version=17)
    try:                             # the exporter the deployed files were made with
        torch.onnx.export(em, torch.zeros(1, 1, 64, 64), path, dynamo=False, **kw)
        exporter = "torchscript, opset 17"
    except TypeError:                # older torch without the dynamo switch
        torch.onnx.export(em, torch.zeros(1, 1, 64, 64), path, **kw)
        exporter = "torchscript, opset 17"
    except Exception as e:           # newer torch without the old exporter
        print("torchscript export failed, using the dynamo exporter:", repr(e)[:200])
        torch.onnx.export(em, (torch.zeros(1, 1, 64, 64),), path, dynamo=True, input_names=["u"], output_names=["u_next"])
        exporter = "dynamo"
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    for fields in SETS.values():
        for f in fields[:4]:
            xin = f[None, None].astype(np.float32)
            y_o = sess.run(None, {"u": xin})[0]
            with torch.no_grad():
                y_t = net(torch.from_numpy(xin)).numpy()
            worst = max(worst, float(np.abs(y_o - y_t).max()))
    probe = {}                       # the page tries 128, then 64, then 256, with zeros, and keeps the first that fits
    for n_ in (128, 64, 256):
        try:
            y = sess.run(None, {"u": np.zeros((1, 1, n_, n_), np.float32)})[0]
            probe[str(n_)] = "accepted" if y.size == n_ * n_ and np.isfinite(y).all() else "wrong output"
        except Exception:
            probe[str(n_)] = "refused"
    xin = SETS["page presets"][:1, None].astype(np.float32)
    t = time.time()
    for _ in range(20):
        sess.run(None, {"u": xin})
    import onnx
    m = onnx.load(path)
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path), "exporter": exporter,
            "opset": int(max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))),
            "ops": sorted({n.op_type for n in m.graph.node}), "matrix_vs_fft_max_diff": d_mat,
            "onnx_vs_torch_max_diff": worst, "page_probe": probe, "cpu_ms_per_call": (time.time() - t) / 20 * 1000}

RESULTS["export"] = {}
for eq in ("heat", "wave"):
    RESULTS["export"][f"{eq}_new_design"] = export(NETS[f"{eq}_new_design"], f"{OUT}/fno_{eq}.onnx", "new")
    RESULTS["export"][f"{eq}_deployed_design"] = export(NETS[f"{eq}_deployed_design"],
                                                         f"{OUT}/fno_{eq}_deployed_design.onnx", "deployed")
    for k in (f"{eq}_new_design", f"{eq}_deployed_design"):
        print(k, RESULTS["export"][k])
save_results()
"""

B_SUMMARY = r"""
np.savez_compressed(f"{OUT}/test_fields.npz", **{re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_"): v.astype(np.float32)
                                                  for k, v in SETS.items()})
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = list(next(iter(RESULTS["networks"].values()))["scores"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for a, eq in zip(ax, ("heat", "wave")):
        y = np.arange(len(fams))
        ch = [RESULTS["networks"][f"{eq}_new_design"]["scores"][f]["change_mean"] for f in fams]
        dd = [RESULTS["networks"][f"{eq}_deployed_design"]["scores"][f]["net_vs_solver_mean"] for f in fams]
        nd = [RESULTS["networks"][f"{eq}_new_design"]["scores"][f]["net_vs_solver_mean"] for f in fams]
        a.barh(y - 0.27, ch, 0.27, color="0.75", label="true change over the horizon (repeating the input)")
        a.barh(y, dd, 0.27, color="C1", label="deployed design, retrained")
        a.barh(y + 0.27, nd, 0.27, color="C0", label="new design")
        a.set_xscale("log"); a.set_yticks(y); a.set_yticklabels(fams); a.invert_yaxis()
        a.set_title(f"{eq}: mean error against the solver"); a.grid(alpha=.3, axis="x")
    ax[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/heat_wave_errors.png", dpi=130); plt.close()
    pp = SETS["page presets"]
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    for j, eq in enumerate(("heat", "wave")):
        f = pp[1] if eq == "heat" else pp[2]          # the hot spot and the page's wave pulse
        sol = L.SOLVER[eq](f.astype(np.float64))
        net = predictor(NETS[f"{eq}_new_design"].to(device))(f[None])[0]
        old = predictor(NETS[f"{eq}_deployed_design"].to(device))(f[None])[0]
        for i, (img, title) in enumerate(((f, "input"), (sol - f, "change, solver"), (net - f, "change, new design"),
                                          (old - f, "change, deployed design retrained"))):
            v = np.abs(sol - f).max() if i else np.abs(f).max()
            ax[j, i].imshow(img, cmap="RdBu_r", vmin=-v, vmax=v); ax[j, i].set_title(f"{eq}: {title}", fontsize=9)
            ax[j, i].axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/heat_wave_presets.png", dpi=130); plt.close()
except Exception as e:
    print("figure failed:", e)
RESULTS["hours"] = round((time.time() - T0) / 3600, 2)
RESULTS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save_results()
for tag, info in RESULTS["networks"].items():
    print(f"{tag:22s} passes {info['passes']}, best validation error over change {info['best_val_error_over_change']:.4f}")
print(f"total {RESULTS['hours']} h; outputs in {OUT}:", sorted(os.listdir(OUT)))
"""


def notebook_b():
    fields = (HERE / "lab_check2_fields.py").read_text()
    return notebook([md(B_INTRO), code(B_SETUP),
                     md("## The schemes, exact solutions, field families and scores (7_Code/lab_validation/"
                        "lab_check2_fields.py, unchanged)"),
                     code("%%writefile lab_check2_fields.py\n" + fields), code(B_DATA),
                     md("## The two designs"), code(B_MODELS), code(B_TRAIN),
                     md("## Train and score"), code(B_RUN),
                     md("## Export in the page's format and check the files"), code(B_EXPORT), code(B_SUMMARY)])


def main():
    for path, nb in ((NB_A, notebook_a()), (NB_B, notebook_b())):
        path.write_text(json.dumps(nb, indent=1))
        print("wrote", path)


if __name__ == "__main__":
    main()
