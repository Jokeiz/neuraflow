"""Build the two Kaggle notebooks for the 3D car model from the tested core files.

    python 7_Code/cars3d/make_notebooks.py

  4_Notebooks/DrivAerNet_Prep.ipynb        CPU, internet on. Input: the dataset
                                           ahmedahmed18035/drivaernet-pressure-raw (PressureVTK, 8,129
                                           cars). Writes a compact sample of every car, the per car
                                           CFD numbers, the official splits and six render cars.
  4_Notebooks/DrivAerNet_Transolver.ipynb  GPU T4 x2, internet on. Inputs: the output of the prep
                                           notebook, and the raw dataset again for the full resolution
                                           test. Trains the car Transolver inside a time budget, then
                                           tests it and writes the weights, the metrics and the render
                                           cars with the model's pressure.

prep_core.py and cars3d_core.py are pasted in as cells, so the notebooks run the same code that
test_prep_core and modal_timing check.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(ROOT, "4_Notebooks")


def source(name):
    txt = open(os.path.join(HERE, name), encoding="utf-8").read()
    return re.sub(r"^from __future__ import annotations\n", "", txt, flags=re.M)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


# ====================================================================== preprocessing notebook
PREP_SETUP = r'''
import os, sys, time, json, glob, subprocess, zlib, re, io, csv, urllib.request
T0 = time.time()
try:
    import vtk
except ImportError:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vtk"], capture_output=True, text=True)
    print(r.stdout[-300:], r.stderr[-300:])
    import vtk
import numpy as np
print("python", sys.version.split()[0], "numpy", np.__version__, "vtk", vtk.vtkVersion.GetVTKVersion(),
      "cpus", os.cpu_count())
OUT = "/kaggle/working/cars3d"
os.makedirs(OUT + "/render", exist_ok=True)
N_KEEP = int(os.environ.get("NF_KEEP", "40000"))
LIMIT = int(os.environ.get("NF_LIMIT", "0"))        # 0 means every car
WORKERS = int(os.environ.get("NF_WORKERS", str((os.cpu_count() or 4) + 2)))   # reading is partly I/O
'''

PREP_FIND = r'''
files = {}
for root in sorted(glob.glob("/kaggle/input/*")):
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(".vtk"):
                files.setdefault(canon(os.path.splitext(f)[0]), os.path.join(dp, f))
print(len(files), "pressure files")
print(sorted(files)[:3], [files[k] for k in sorted(files)[:2]])
assert files, "attach the dataset ahmedahmed18035/drivaernet-pressure-raw"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


BASE = "https://raw.githubusercontent.com/Mohamedelrefaie/DrivAerNet/main/train_val_test_splits/"
splits = {}
for s in ("train", "val", "test"):
    try:
        splits[s] = [canon(l.strip()) for l in get(BASE + s + "_design_ids.txt").decode().splitlines() if l.strip()]
    except Exception as e:
        print("could not fetch the", s, "split:", e)
        splits[s] = []
print({k: len(v) for k, v in splits.items()})


def table(url, want, name):
    try:
        raw = get(url)
    except Exception as e:
        print("could not fetch", name, e)
        return {}, []
    open(os.path.join(OUT, name), "wb").write(raw)
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8", "ignore"))))
    head = rows[0] if rows else []
    low = [h.strip().lower() for h in head]
    col = next((i for i, h in enumerate(low) if want in h), len(low) - 1)
    out = {}
    for row in rows[1:]:
        if len(row) > col:
            try:
                out[canon(row[0].strip())] = float(row[col])
            except ValueError:
                pass
    print(name, head, len(out), "rows, column", col)
    return out, head


CD, CD_HEAD = table("https://www.dropbox.com/scl/fi/2rtchqnpmzy90uwa9wwny/DrivAerNetPlusPlus_Cd_8k_Updated.csv"
                    "?rlkey=vjnjurtxfuqr40zqgupnks8sn&dl=1", "cd", "drag_coefficients.csv")
AREA, AREA_HEAD = table("https://www.dropbox.com/scl/fi/b7fenj0wmhzqx64bj82t1/DrivAerNetPlusPlus_CarDesign_Areas.csv"
                        "?rlkey=usbunuupxwmx6g49r9r7dh8zk&dl=1", "area", "frontal_areas.csv")
'''

PREP_INSPECT = r'''
# one file of each kind found by the probe: mirrored half cars (binary) and sampleSurface files (ASCII)
probe_ids = [sorted(files)[0]] + [c for c in sorted(files) if c.startswith("F_D_WM_WW_")][:1]
for cid in probe_ids:
    print(inspect(files[cid]))
    t = time.time()
    rec, arrs, err = process((cid, files[cid]), N_KEEP)
    print(err, json.dumps(rec)[:900], f"{time.time() - t:.2f} s")
    assert err is None, "could not process " + cid + ": " + str(err)
    assert rec["volume"] > 0 and rec["F"][0] > 0, "orientation check failed for " + cid
'''

PREP_RUN = r'''
from multiprocessing import Pool

ids = sorted(files)
if LIMIT:
    ids = ids[:LIMIT]
n = len(ids)
pos = {c: i for i, c in enumerate(ids)}
xyz_m = np.lib.format.open_memmap(OUT + "/xyz.npy", "w+", np.float32, (n, N_KEEP, 3))
nrm_m = np.lib.format.open_memmap(OUT + "/nrm.npy", "w+", np.float16, (n, N_KEEP, 3))
p_m = np.lib.format.open_memmap(OUT + "/p.npy", "w+", np.float16, (n, N_KEEP))
a_m = np.lib.format.open_memmap(OUT + "/area.npy", "w+", np.float32, (n, N_KEEP))
recs, errs = [None] * n, {}


def work(item):
    return process(item, N_KEEP)


t = time.time()
done = 0
with Pool(WORKERS) as pool:
    for rec, arrs, err in pool.imap_unordered(work, [(c, files[c]) for c in ids], chunksize=2):
        i = pos[rec["cid"]]
        recs[i] = rec
        if err:
            errs[rec["cid"]] = err
        else:
            xyz_m[i], nrm_m[i], p_m[i], a_m[i] = arrs
        done += 1
        if done == 40 and len(errs) == done:
            raise RuntimeError("the first 40 cars all failed: " + str(list(errs.items())[:3]))
        if done % 250 == 0 or done == n:
            el = time.time() - t
            print(f"{done}/{n}  {el / 60:.1f} min  eta {el / done * (n - done) / 60:.1f} min  errors {len(errs)}",
                  flush=True)
for a in (xyz_m, nrm_m, p_m, a_m):
    a.flush()
print("errors:", list(errs.items())[:5])
'''

PREP_META = r'''
ok = [r is not None and "n_points" in r for r in recs]
if not all(len(v) for v in splits.values()):
    print("official splits unavailable: using a seeded 70/15/15 split")
    g = np.random.default_rng(0).permutation([c for c, k in zip(ids, ok) if k])
    a, b = int(0.7 * len(g)), int(0.85 * len(g))
    splits = {"train": list(g[:a]), "val": list(g[a:b]), "test": list(g[b:])}
split_rows = {s: [pos[c] for c in v if c in pos and ok[pos[c]]] for s, v in splits.items()}
missing = {s: [c for c in v if c not in pos] for s, v in splits.items()}
print({s: len(v) for s, v in split_rows.items()}, "missing files per split:", {s: len(v) for s, v in missing.items()})

tr = np.array(split_rows["train"])
sub = tr[np.random.default_rng(0).choice(len(tr), min(400, len(tr)), replace=False)]
xs = np.concatenate([np.asarray(xyz_m[i])[::8] for i in sub])
ps = np.concatenate([np.asarray(p_m[i])[::8].astype(np.float32) for i in sub])
norm = dict(xyz_mu=xs.mean(0).tolist(), xyz_sd=xs.std(0).tolist(), p_mu=float(ps.mean()), p_sd=float(ps.std()))
print("normalisation", norm)

render = []
for prefix in ("F_D_WM_WW", "F_S_WWC_WM", "N_S_WWC_WM", "E_S_WWC_WM", "N_S_WW_WM", "E_S_WW_WM"):
    c = next((c for c in splits["test"] if c.startswith(prefix + "_") and c in pos and ok[pos[c]]), None)
    if c is None:
        continue
    fr = full_resolution(files[c])
    np.savez_compressed(f"{OUT}/render/{c}.npz", **{k: v for k, v in fr.items() if k != "frac_out"})
    render.append(c)
    print("render car", c, fr["points"].shape[0], "points", fr["faces"].shape[0], "triangles")

meta = dict(rows=ids, records=recs, errors=errs, ok=ok, splits=splits, split_rows=split_rows,
            missing=missing, norm=norm, cd=CD, frontal_area=AREA, cd_header=CD_HEAD, area_header=AREA_HEAD,
            n_keep=N_KEEP, render=render, u_inf=30.0, minutes=round((time.time() - T0) / 60, 1),
            note="pressure is kinematic (p / rho, m^2/s^2); F = - sum over triangles of p_face n A")
json.dump(meta, open(OUT + "/meta.json", "w"))
good = [r for r in recs if r and "n_points" in r]
print(len(good), "cars;", f"{np.mean([r['n_points'] for r in good]):,.0f} vertices on average;",
      f"{np.mean([r['secs'] for r in good]):.2f} s a car;", f"{(time.time() - T0) / 60:.1f} min in all")

# checks of the orientation fix and of the pressure force against the dataset's drag coefficients
vol = np.array([r["volume"] for r in good])
fx = np.array([r["F"][0] for r in good])
fy = np.array([abs(r["F"][1]) for r in good])
gf = np.array([r["groups_flipped"] for r in good])
print("volume m^3 min/median/max", np.round([vol.min(), np.median(vol), vol.max()], 3),
      "| cars with drag force <= 0:", int((fx <= 0).sum()), "| side force / drag median", round(float(np.median(fy / fx)), 4))
print("parts flipped per car:", {int(k): int(v) for k, v in zip(*np.unique(gf, return_counts=True))})
qa = [(CD[r["cid"]], r["F"][0] / (450.0 * AREA[r["cid"]])) for r in good if r["cid"] in CD and r["cid"] in AREA]
if len(qa) > 10:
    a = np.array(qa)
    rho = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
    print(f"pressure drag coefficient from the surface pressure vs the dataset's total Cd: {len(a)} cars, "
          f"correlation {rho:.3f}, mean ratio {float(np.mean(a[:, 1] / a[:, 0])):.3f}")
os.system(f"du -sh {OUT} {OUT}/*")
'''

# ====================================================================== training notebook
TRAIN_SETUP = r'''
import os, sys, time, json, glob, math, threading, queue, subprocess
T0 = time.time()
CFG = dict(
    d=int(os.environ.get("NF_D", "384")), layers=int(os.environ.get("NF_L", "12")),
    heads=int(os.environ.get("NF_HEADS", "8")), slices=int(os.environ.get("NF_SLICES", "64")), mlp_ratio=2,
    ckpt=int(os.environ.get("NF_CKPT", "0")),             # activation checkpointing (memory for compute)
    total_h=float(os.environ.get("NF_TOTAL_H", "0")),     # > 0: one cosine schedule over this many training hours,
                                                          # spread over several resumed sessions
    npts=int(os.environ.get("NF_NPTS", "32000")), lr=float(os.environ.get("NF_LR", "4e-4")), wd=0.05,
    budget_h=float(os.environ.get("NF_BUDGET_H", "11.2")),    # the whole session
    tail_h=float(os.environ.get("NF_TAIL_H", "0.6")),         # kept for the test, full resolution and renders
    val_cars=int(os.environ.get("NF_VAL", "300")),
    full_res_cars=int(os.environ.get("NF_FULLRES", "150")),
    seed=2026)
print(CFG)
try:
    import vtk
except ImportError:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vtk"], capture_output=True, text=True)
    print(r.stderr[-300:])
import numpy as np
import torch
import torch.nn as nn
print("torch", torch.__version__, "gpus", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
OUT = "/kaggle/working"
os.makedirs(OUT + "/ckpt", exist_ok=True)
os.makedirs(OUT + "/render", exist_ok=True)
'''

TRAIN_DATA = r'''
def find(patterns):
    """First match; inputs are mounted at /kaggle/input/<slug>/ or, in the newer layout,
    /kaggle/input/datasets|notebooks/<owner>/<slug>/, so each pattern is tried at several depths."""
    for pat in patterns:
        for depth in range(0, 4):
            hits = sorted(glob.glob("/kaggle/input/" + "*/" * depth + pat))
            if hits:
                return hits[0]
    return None


meta_path = find(["cars3d/meta.json"]) or (glob.glob("/kaggle/working/cars3d/meta.json") or [None])[0]
assert meta_path, "attach the output of the DrivAerNet prep notebook"
DATA = os.path.dirname(meta_path)
meta = json.load(open(meta_path))
okv = [r for r in meta["records"] if r and "volume" in r]
assert okv and np.mean([r["volume"] > 0 for r in okv]) > 0.99, "prep output without the orientation fix"
xyz = np.load(DATA + "/xyz.npy", mmap_mode="r")
nrm = np.load(DATA + "/nrm.npy", mmap_mode="r")
pp = np.load(DATA + "/p.npy", mmap_mode="r")
area = np.load(DATA + "/area.npy", mmap_mode="r")
rows, recs = meta["rows"], meta["records"]
sr = meta["split_rows"]
train_rows, val_rows, test_rows = (np.array(sr[k], dtype=np.int64) for k in ("train", "val", "test"))
norm = Norm(**meta["norm"])
print(DATA, xyz.shape, "train/val/test", len(train_rows), len(val_rows), len(test_rows))

raw_files = {}
for dp, dn, fn in os.walk("/kaggle/input"):
    for f in fn:
        if f.lower().endswith(".vtk"):
            raw_files.setdefault(canon(os.path.splitext(f)[0]), os.path.join(dp, f))
print(len(raw_files), "full resolution files attached")
'''

TRAIN_MODEL = r'''
torch.manual_seed(CFG["seed"])
rng = np.random.default_rng(CFG["seed"])
prng = np.random.default_rng(CFG["seed"] + 1)          # used by the loader thread only
dev = torch.device("cuda")
model = build_model(torch, nn, d=CFG["d"], heads=CFG["heads"], slices=CFG["slices"], layers=CFG["layers"],
                    mlp_ratio=CFG["mlp_ratio"], ckpt=bool(CFG.get("ckpt", 0))).to(dev)
n_params = sum(p.numel() for p in model.parameters())
ngpu = torch.cuda.device_count()
net = nn.DataParallel(model) if ngpu > 1 else model
B = max(1, ngpu)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], betas=(0.9, 0.99))
scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
state = dict(epoch=0, step=0, train_secs=0.0, best=1e9, history=[], sessions=0)
resumed = False
last = find(["ckpt/last.pt"])
if last and os.environ.get("NF_RESUME", "1") == "1":
    ck = torch.load(last, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    state.update(ck["state"])
    resumed = True
    print("resumed from", last, {k: state[k] for k in ("epoch", "step", "best")})
    # keep the best weights so far: if this session never beats them, the test still has them
    # (the third run, 2 November, failed at the test because it never wrote a best.pt of its own)
    best_in = find(["ckpt/best.pt"])
    if best_in and not os.path.exists(OUT + "/ckpt/best.pt"):
        import shutil
        shutil.copyfile(best_in, OUT + "/ckpt/best.pt")
        print("copied the previous best weights from", best_in)
state["sessions"] += 1
print(f"{n_params / 1e6:.2f} M parameters on {ngpu} GPU(s), {B} car(s) a step, {CFG['npts']} points a car")


def save(path):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), state=state,
                    cfg=CFG, norm=norm.to_dict()), path)


def evaluate(rows_eval):
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(rows_eval), B):
            rr = rows_eval[i:i + B]
            X, Y = make_batch(rr, xyz, nrm, pp, norm, CFG["npts"], rng, train=False)
            with torch.autocast("cuda", dtype=torch.float16):
                Yh = net(torch.from_numpy(X).to(dev)).float().cpu().numpy()
            errs += [rel_l2(norm.pressure(Yh[k]), norm.pressure(Y[k])) for k in range(len(rr))]
    model.train()
    bad = sum(1 for e in errs if not math.isfinite(e))
    if bad:      # say how many, so a NaN mean can be told apart from a model that has diverged
        print(f"  validation: {bad} of {len(errs)} cars not finite", flush=True)
    return float(np.mean(errs))
'''

TRAIN_LOOP = r'''
train_end = T0 + 3600 * (CFG["budget_h"] - CFG["tail_h"])
sess_start = time.time()
sess_budget = max(train_end - sess_start, 60.0)
total_s = 3600 * CFG.get("total_h", 0.0)
done0 = state["train_secs"]                      # training time of earlier sessions
lr_max = CFG["lr"] if total_s > 0 else CFG["lr"] * (0.3 if resumed else 1.0)
if total_s > 0 and resumed:
    # a halving of the peak rate in an earlier session carries over, so the schedule goes on from where that
    # session left it. Sessions before 13 November 2026 did not store the factor; it is read off the rate of
    # their last epoch against the schedule at the same point, as a power of two
    if "lr_scale" not in state and state["history"] and state["history"][-1].get("lr"):
        ratio = state["history"][-1]["lr"] / lr_at(done0 / total_s, CFG["lr"], warm=0.03)
        state["lr_scale"] = min(1.0, 2.0 ** round(math.log2(max(ratio, 1e-6))))
    lr_max = CFG["lr"] * state.get("lr_scale", 1.0)
val_sub = val_rows[:CFG["val_cars"]]
print(f"training for {sess_budget / 3600:.2f} h, peak learning rate {lr_max:.1e}"
      + (f", one schedule over {CFG['total_h']:.1f} h, {done0 / 3600:.2f} h done before" if total_s > 0 else ""), flush=True)
model.train()
stop = False
bad_run = 0
while not stop:
    order = rng.permutation(train_rows)
    q = queue.Queue(maxsize=6)

    def producer(order=order, q=q):
        for i in range(0, len(order) - B + 1, B):
            q.put(make_batch(order[i:i + B], xyz, nrm, pp, norm, CFG["npts"], prng))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    t_ep, losses, skipped = time.time(), [], 0
    while True:
        item = q.get()
        if item is None:
            break
        X, Y = item
        if total_s > 0:      # one schedule across sessions: a resumed session continues the same curve
            lr = lr_at((done0 + time.time() - sess_start) / total_s, lr_max, warm=0.03)
        else:
            lr = lr_at((time.time() - sess_start) / sess_budget, lr_max, warm=0.01 if resumed else 0.03)
        for g in opt.param_groups:
            g["lr"] = lr
        xb = torch.from_numpy(X).to(dev, non_blocking=True)
        yb = torch.from_numpy(Y).to(dev, non_blocking=True)
        # train_step keeps nothing of the graph: a skipped step that held on to its loss ran the heavy
        # model out of memory in the next forward pass (first session of 11 November 2026)
        loss_value = train_step(torch, net, model, opt, scaler, xb, yb)
        if loss_value is None:
            # never step on a non finite loss; if it keeps happening, go back to the best weights
            skipped += 1
            bad_run += 1
            if skipped <= 5 or skipped % 50 == 0:
                print(f"  step {state['step'] + 1}: loss not finite, step skipped ({skipped} this epoch)", flush=True)
            if bad_run >= 25:
                good = OUT + "/ckpt/best.pt" if os.path.exists(OUT + "/ckpt/best.pt") else last
                if good:
                    ck = torch.load(good, map_location=dev, weights_only=False)
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["opt"])
                lr_max *= 0.5
                state["lr_scale"] = state.get("lr_scale", 1.0) * 0.5
                bad_run = 0
                print(f"  non finite loss 25 times in a row: reloaded {good}, peak learning rate now {lr_max:.1e}", flush=True)
            continue
        bad_run = 0
        losses.append(loss_value)
        state["step"] += 1
        if state["step"] % 250 == 0:
            mem = " ".join(f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f}" for i in range(ngpu))
            print(f"  step {state['step']}  loss {np.mean(losses[-250:]):.4f}  lr {lr:.2e}  "
                  f"{(time.time() - t_ep) / len(losses):.3f} s a step  peak GB a GPU {mem}", flush=True)
        if time.time() > train_end:
            stop = True
            break
    state["epoch"] += 0 if stop and len(losses) < len(order) // B // 2 else 1
    state["train_secs"] += time.time() - t_ep
    v = evaluate(val_sub)
    rec = dict(epoch=state["epoch"], train_loss=float(np.mean(losses)) if losses else None, val_rel_l2=v,
               lr=lr, minutes=round((time.time() - T0) / 60, 1), steps=len(losses), skipped=skipped)
    state["history"].append(rec)
    print(json.dumps(rec), flush=True)
    if math.isfinite(v) and v < state["best"]:
        state["best"] = v
        save(OUT + "/ckpt/best.pt")
    if math.isfinite(v):
        save(OUT + "/ckpt/last.pt")
json.dump(state["history"], open(OUT + "/history.json", "w"), indent=1)
print("best validation relative L2", state["best"])
'''

TEST_LOAD = r'''
best_path = OUT + "/ckpt/best.pt"
if not os.path.exists(best_path):
    best_path = find(["ckpt/best.pt"]) or OUT + "/ckpt/last.pt"
print("testing", best_path)
ck = torch.load(best_path, map_location=dev, weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
'''

TRAIN_TEST = r'''
BASELINE = globals().get("BASELINE")      # the evaluation notebook compares a second predictor on the same cars
U = 30.0
q_inf = 0.5 * U * U

# 1. every test car, on its stored sample (the first NPTS vertices, a uniform sample: prep stores them
#    in random order). Forces from the sample are scaled by the ratio of the car's area to the sample's.
per = []
with torch.no_grad():
    for i in range(0, len(test_rows), B):
        rr = test_rows[i:i + B]
        X, Y = make_batch(rr, xyz, nrm, pp, norm, CFG["npts"], rng, train=False)
        with torch.autocast("cuda", dtype=torch.float16):
            Yh = net(torch.from_numpy(X).to(dev)).float().cpu().numpy()
        for k, r in enumerate(rr):
            pt, ph = norm.pressure(Y[k]), norm.pressure(Yh[k])
            idx = np.arange(CFG["npts"])
            a_s = np.asarray(area[r])[idx].astype(np.float64)
            scale = recs[r]["area"] / a_s.sum()
            Ft = force_from_vertices(pt, np.asarray(nrm[r])[idx], a_s) * scale
            Fh = force_from_vertices(ph, np.asarray(nrm[r])[idx], a_s) * scale
            cid = rows[r]
            A_f = meta["frontal_area"].get(cid)
            per.append(dict(cid=cid, rel_l2=rel_l2(ph, pt), mae_cp=float(np.abs(ph - pt).mean() / q_inf),
                            fx_true=float(Ft[0]), fx_pred=float(Fh[0]), fx_full=float(recs[r]["F"][0]),
                            cd=meta["cd"].get(cid), frontal_area=A_f,
                            cdp_full=float(recs[r]["F"][0] / (q_inf * A_f)) if A_f else None,
                            cdp_pred=float(Fh[0] / (q_inf * A_f)) if A_f else None))
rels = np.array([d["rel_l2"] for d in per])
fxt, fxp = np.array([d["fx_true"] for d in per]), np.array([d["fx_pred"] for d in per])
fxf = np.array([d["fx_full"] for d in per])
test_summary = dict(n=len(per), rel_l2_mean=float(rels.mean()), rel_l2_median=float(np.median(rels)),
                    mae_cp_mean=float(np.mean([d["mae_cp"] for d in per])),
                    fx_r2=r2(fxp, fxt), fx_mean_abs_rel=float(np.mean(np.abs(fxp / fxt - 1))),
                    fx_sample_vs_full_mean_abs_rel=float(np.mean(np.abs(fxt / fxf - 1))),
                    fx_pred_vs_full_r2=r2(fxp, fxf), fx_pred_vs_full_mean_abs_rel=float(np.mean(np.abs(fxp / fxf - 1))))
cdq = [(d["cd"], d["cdp_pred"], d["cdp_full"]) for d in per if d["cd"] is not None and d["cdp_pred"] is not None]
if len(cdq) > 10:
    c = np.array(cdq, float)
    test_summary.update(cd_total_vs_cdp_pred_corr=float(np.corrcoef(c[:, 0], c[:, 1])[0, 1]),
                        cd_total_vs_cdp_cfd_corr=float(np.corrcoef(c[:, 0], c[:, 2])[0, 1]))
print("test, stored sample:", json.dumps(test_summary))

# 2. full resolution, every vertex, for the first test cars whose files are attached
full = []
deadline = T0 + 3600 * CFG["budget_h"] - min(600.0, 360.0 * CFG["budget_h"])
for r in test_rows:
    if len(full) >= CFG["full_res_cars"] or time.time() > deadline:
        break
    cid = rows[r]
    if cid not in raw_files:
        continue
    t = time.time()
    fr = full_resolution(raw_files[cid])
    read_s = time.time() - t
    y, gpu_s = predict_points(torch, model, norm.inputs(fr["points"], fr["normals"]), CFG["npts"], dev, rng)
    ph = norm.pressure(y)
    Ft = force_from_vertices(fr["p"], fr["normals"], fr["area_v"])
    Fh = force_from_vertices(ph, fr["normals"], fr["area_v"])
    A_f = meta["frontal_area"].get(cid)
    row = dict(cid=cid, n_points=int(len(ph)), rel_l2=rel_l2(ph, fr["p"]), gpu_s=gpu_s, read_s=read_s,
               fx_true=float(Ft[0]), fx_pred=float(Fh[0]), fx_faces=float(fr["F"][0]),
               fz_true=float(Ft[2]), fz_pred=float(Fh[2]), frontal_area=A_f, cd=meta["cd"].get(cid),
               cdp_true=float(Ft[0] / (q_inf * A_f)) if A_f else None,
               cdp_pred=float(Fh[0] / (q_inf * A_f)) if A_f else None)
    if BASELINE is not None:
        yb, gb = predict_points(torch, BASELINE, norm.inputs(fr["points"], fr["normals"]), CFG["npts"], dev, rng)
        pb = norm.pressure(yb)
        Fb = force_from_vertices(pb, fr["normals"], fr["area_v"])
        row.update(rel_l2_base=rel_l2(pb, fr["p"]), gpu_s_base=gb, fx_pred_base=float(Fb[0]),
                   cdp_pred_base=float(Fb[0] / (q_inf * A_f)) if A_f else None)
    full.append(row)
if full:
    fr_rel = np.array([d["rel_l2"] for d in full])
    a, b = np.array([d["fx_pred"] for d in full]), np.array([d["fx_true"] for d in full])
    full_summary = dict(n=len(full), rel_l2_mean=float(fr_rel.mean()), rel_l2_median=float(np.median(fr_rel)),
                        fx_r2=r2(a, b), fx_mean_abs_rel=float(np.mean(np.abs(a / b - 1))),
                        fx_median_abs_rel=float(np.median(np.abs(a / b - 1))),
                        fz_mae_over_fx=float(np.mean([abs(d["fz_pred"] - d["fz_true"]) for d in full]) / np.mean(np.abs(b))),
                        points_mean=float(np.mean([d["n_points"] for d in full])),
                        gpu_s_mean=float(np.mean([d["gpu_s"] for d in full])),
                        gpu_s_median=float(np.median([d["gpu_s"] for d in full])),
                        read_s_median=float(np.median([d["read_s"] for d in full])))
    cc = [(d["cdp_pred"], d["cdp_true"]) for d in full if d["cdp_true"] is not None]
    if len(cc) > 5:
        c = np.array(cc)
        full_summary.update(cdp_r2=r2(c[:, 0], c[:, 1]), cdp_mean_abs=float(np.mean(np.abs(c[:, 0] - c[:, 1]))),
                            cdp_true_mean=float(c[:, 1].mean()))
    if BASELINE is not None:
        rb = np.array([d["rel_l2_base"] for d in full])
        ab = np.array([d["fx_pred_base"] for d in full])
        full_summary["baseline"] = dict(rel_l2_mean=float(rb.mean()), rel_l2_median=float(np.median(rb)),
                                        fx_r2=r2(ab, b), fx_mean_abs_rel=float(np.mean(np.abs(ab / b - 1))),
                                        gpu_s_mean=float(np.mean([d["gpu_s_base"] for d in full])))
        cb = [(d["cdp_pred_base"], d["cdp_true"]) for d in full if d["cdp_true"] is not None]
        if len(cb) > 5:
            c = np.array(cb)
            full_summary["baseline"].update(cdp_r2=r2(c[:, 0], c[:, 1]),
                                            cdp_mean_abs=float(np.mean(np.abs(c[:, 0] - c[:, 1]))))
else:
    full_summary = None
print("test, full resolution:", json.dumps(full_summary))

# 3. render cars: the model's pressure on every vertex
for f in sorted(glob.glob(DATA + "/render/*.npz")):
    d = np.load(f)
    y, gpu_s = predict_points(torch, model, norm.inputs(d["points"], d["normals"]), CFG["npts"], dev, rng)
    ph = norm.pressure(y).astype(np.float32)
    np.savez_compressed(OUT + "/render/" + os.path.basename(f), points=d["points"], faces=d["faces"],
                        p_cfd=d["p"], p_ai=ph, normals=d["normals"])
    print("render", os.path.basename(f), "relative L2", round(rel_l2(ph, d["p"]), 4), f"GPU {gpu_s:.3f} s")
'''

TRAIN_WRITE = r'''
import csv as _csv
cpu_h = 3.0e6 / 8000          # DrivAerNet++ paper (arXiv 2406.09624): 3,000,000 CPU hours for 8,000 designs
speed = None
if full_summary:
    speed = dict(cfd_cpu_hours_per_car=cpu_h, ai_gpu_seconds_per_car=full_summary["gpu_s_mean"],
                 ai_read_seconds_per_car=full_summary["read_s_median"],
                 ratio_cpu_seconds_to_gpu_seconds=cpu_h * 3600 / full_summary["gpu_s_mean"],
                 note="CFD cost: DrivAerNet++ paper, 3,000,000 CPU hours for 8,000 designs; AI: one T4, "
                      "every vertex of the car, fp16, measured here")
metrics = dict(cfg=CFG, params=n_params, gpus=[torch.cuda.get_device_name(i) for i in range(ngpu)],
               epochs=state["epoch"], steps=state["step"], train_hours=state["train_secs"] / 3600,
               best_val_rel_l2=state["best"], history=state["history"], test=test_summary, full_res=full_summary,
               speed=speed, norm=norm.to_dict(), session_minutes=round((time.time() - T0) / 60, 1),
               data=dict(path=DATA, n_train=len(train_rows), n_val=len(val_rows), n_test=len(test_rows)))
json.dump(metrics, open(OUT + "/metrics.json", "w"), indent=1)
for name, tab in (("test_per_car.csv", per), ("test_full_resolution.csv", full)):
    if tab:
        with open(OUT + "/" + name, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)
torch.save(dict(model={k: v.half() for k, v in model.state_dict().items()}, cfg=CFG, norm=norm.to_dict()),
           OUT + "/car_transolver_fp16.pt")
print(json.dumps({k: metrics[k] for k in ("params", "epochs", "train_hours", "best_val_rel_l2", "test", "full_res",
                                          "speed")}, indent=1))
os.system(f"du -sh {OUT}/*")
'''


# ====================================================================== evaluation notebook (no training)
HEAVY_SETUP = r'''
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation near the limit
# The heavier model of November 2026 (timing_t4_heavy.json). Peak learning rate 2.5e-4: the first session
# (3e-4) met a loss that was not finite about two minutes after the rate reached its peak (logs/memtest_heavy.json).
for k, v in dict(NF_D="512", NF_L="16", NF_LR="2.5e-4", NF_TOTAL_H="20.6", NF_BUDGET_H="11.4", NF_TAIL_H="0.7").items():
    os.environ.setdefault(k, v)
'''

EVAL_SETUP = r'''
import os
os.environ.setdefault("NF_BUDGET_H", "4.0")     # an evaluation session: the test, full resolution and renders only
'''

EVAL_PICK = r'''
# Members: the second run's best weights (attached notebook output) and, when attached, the third run's
# last weights (the private dataset neuraflow-transolver-v3-ckpt). Predictors compared on the same 300
# validation cars as in training: each member, their average, and the same with mirror test time
# augmentation (the cars and the flow are symmetric about y = 0, and training mirrored half the cars).
# The predictor with the lowest validation error is then put through the full test protocol.
def find_all(pat):
    hits = set()
    for depth in range(0, 5):
        hits.update(glob.glob("/kaggle/input/" + "*/" * depth + pat))
    return sorted(hits)


dev = torch.device("cuda")
rng = np.random.default_rng(CFG["seed"])
torch.manual_seed(CFG["seed"])


def load_member(path):
    m = build_model(torch, nn, d=CFG["d"], heads=CFG["heads"], slices=CFG["slices"], layers=CFG["layers"],
                    mlp_ratio=CFG["mlp_ratio"]).to(dev)
    ck = torch.load(path, map_location=dev, weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck.get("state", {})


p2 = [p for p in find_all("ckpt/best.pt") if "v3-ckpt" not in p]
p3 = [p for p in find_all("ckpt/last.pt") if "v3-ckpt" in p]
assert p2, "attach the second run's output (ckpt/best.pt)"
m2, s2 = load_member(p2[0])
print("second run, best weights:", p2[0], {k: s2.get(k) for k in ("epoch", "step", "best")})
m3, s3 = (load_member(p3[0]) if p3 else (None, {}))
if m3 is not None:
    print("third run, last weights:", p3[0], {k: s3.get(k) for k in ("epoch", "step", "best")})
n_params = sum(p.numel() for p in m2.parameters())
MU1, SD1 = float(norm.xyz_mu[1]), float(norm.xyz_sd[1])


class Predictor(nn.Module):
    """Mean of the members' standardised predictions, optionally also on the car mirrored in y."""

    def __init__(s, ms, mirror):
        super().__init__()
        s.ms, s.mirror = nn.ModuleList(ms), mirror

    def forward(s, x):
        if s.mirror:
            xm = x.clone()
            xm[..., 1] = -x[..., 1] - 2.0 * MU1 / SD1
            xm[..., 4] = -x[..., 4]
        out, n = 0.0, 0
        for m in s.ms:
            out = out + m(x).float()
            n += 1
            if s.mirror:
                out = out + m(xm).float()
                n += 1
        return out / n


cands = {"run2_best": Predictor([m2], False), "run2_best_mirror": Predictor([m2], True)}
if m3 is not None:
    cands.update(run3_last=Predictor([m3], False), average=Predictor([m2, m3], False),
                 average_mirror=Predictor([m2, m3], True))


def rel_on(rows_eval, pred, bs=2):
    errs = []
    with torch.no_grad():
        for i in range(0, len(rows_eval), bs):
            rr = rows_eval[i:i + bs]
            X, Y = make_batch(rr, xyz, nrm, pp, norm, CFG["npts"], rng, train=False)
            with torch.autocast("cuda", dtype=torch.float16):
                Yh = pred(torch.from_numpy(X).to(dev)).float().cpu().numpy()
            errs += [rel_l2(norm.pressure(Yh[k]), norm.pressure(Y[k])) for k in range(len(rr))]
    return np.array(errs)


val_sub = val_rows[:CFG["val_cars"]]
val_table = {}
for name, pr in cands.items():
    t = time.time()
    e = rel_on(val_sub, pr)
    val_table[name] = dict(mean=float(e.mean()), median=float(np.median(e)), seconds=round(time.time() - t, 1))
    print("validation", name, json.dumps(val_table[name]), flush=True)
chosen_name = min(val_table, key=lambda k: val_table[k]["mean"])
print("chosen on the validation cars:", chosen_name, flush=True)
model = cands[chosen_name]
BASELINE = cands["run2_best"] if chosen_name != "run2_best" else None
ngpu = torch.cuda.device_count()
net = nn.DataParallel(model) if ngpu > 1 else model
B = max(1, ngpu)
base_test = rel_on(test_rows, cands["run2_best"]) if BASELINE is not None else None
if base_test is not None:
    print("test, stored sample, second run alone:", float(base_test.mean()), float(np.median(base_test)), flush=True)
'''

EVAL_WRITE = r'''
import csv as _csv
cpu_h = 3.0e6 / 8000          # DrivAerNet++ paper (arXiv 2406.09624): 3,000,000 CPU hours for 8,000 designs
speed = None
if full_summary:
    speed = dict(cfd_cpu_hours_per_car=cpu_h, ai_gpu_seconds_per_car=full_summary["gpu_s_mean"],
                 ai_read_seconds_per_car=full_summary["read_s_median"],
                 ratio_cpu_seconds_to_gpu_seconds=cpu_h * 3600 / full_summary["gpu_s_mean"],
                 note="CFD cost: DrivAerNet++ paper, 3,000,000 CPU hours for 8,000 designs; AI: one T4, "
                      "every vertex of the car, fp16, measured here, predictor " + chosen_name)
    if full_summary.get("baseline"):
        speed["single_model_gpu_seconds_per_car"] = full_summary["baseline"]["gpu_s_mean"]
hist = (s3 or s2).get("history", [])
st = s3 or s2
metrics = dict(mode="evaluation", chosen=chosen_name, validation=val_table, members=dict(run2_best=p2[0], run3_last=p3[0] if p3 else None),
               cfg=CFG, params=n_params, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               epochs=st.get("epoch"), steps=st.get("step"), train_hours=st.get("train_secs", 0.0) / 3600,
               best_val_rel_l2=s2.get("best"), val_chosen=val_table[chosen_name]["mean"], history=hist,
               test=test_summary, test_baseline=(dict(rel_l2_mean=float(base_test.mean()), rel_l2_median=float(np.median(base_test)))
                                                 if base_test is not None else None),
               full_res=full_summary, speed=speed, norm=norm.to_dict(), session_minutes=round((time.time() - T0) / 60, 1),
               data=dict(path=DATA, n_train=len(train_rows), n_val=len(val_rows), n_test=len(test_rows)))
json.dump(metrics, open(OUT + "/metrics.json", "w"), indent=1)
json.dump(hist, open(OUT + "/history.json", "w"), indent=1)
for name, tab in (("test_per_car.csv", per), ("test_full_resolution.csv", full)):
    if tab:
        with open(OUT + "/" + name, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)
print(json.dumps({k: metrics[k] for k in ("chosen", "validation", "test", "test_baseline", "full_res", "speed")}, indent=1))
os.system(f"du -sh {OUT}/*")
'''


def main():
    prep = notebook([
        md("# NeuraFlow: DrivAerNet++ surface pressure, preprocessing\n\nReads every PressureVTK file "
           "(OpenFOAM, k omega SST, U = 30 m/s) and keeps a 40,000 vertex sample of each car with its "
           "normal, pressure and vertex area, the full resolution pressure force, the official splits and "
           "six render cars. Licence of the data: CC BY NC 4.0, research and teaching only."),
        code(PREP_SETUP), code(source("prep_core.py")), code(PREP_FIND), code(PREP_INSPECT),
        code(PREP_RUN), code(PREP_META)])
    train = notebook([
        md("# NeuraFlow: car Transolver on DrivAerNet++ surface pressure\n\nInputs: the output of the "
           "preprocessing notebook, and the raw PressureVTK dataset for the full resolution test. Trains "
           "inside a time budget on the GPUs, then tests on the official test split and writes the "
           "weights, metrics and render cars."),
        code(TRAIN_SETUP), code(source("prep_core.py")), code(source("cars3d_core.py")), code(TRAIN_DATA),
        code(TRAIN_MODEL), code(TRAIN_LOOP), code(TEST_LOAD), code(TRAIN_TEST), code(TRAIN_WRITE)])
    evaln = notebook([
        md("# NeuraFlow: car Transolver, evaluation of the trained runs\n\nNo training. Inputs: the output of "
           "the preprocessing notebook, the raw PressureVTK dataset, the second run's output (best weights) and "
           "the third run's last weights. Compares each run, their average and mirror test time augmentation on "
           "the validation cars, then tests the chosen predictor on the official test split and writes the "
           "metrics and render cars."),
        code(EVAL_SETUP + TRAIN_SETUP), code(source("prep_core.py")), code(source("cars3d_core.py")),
        code(TRAIN_DATA), code(EVAL_PICK), code(TRAIN_TEST), code(EVAL_WRITE)])
    heavy = notebook([
        md("# NeuraFlow: car Transolver L (heavier model) on DrivAerNet++ surface pressure\n\nThe same pipeline as "
           "the deployed model with a model 2.3 times larger (width 512, 16 layers, 26.3 M parameters; measured on a "
           "T4: 9.7 GB, 0.65 s a step) and one cosine schedule planned over two sessions of about 10.3 training hours "
           "each. Save a version once, then save again with this notebook's own output attached as an input: the "
           "second session resumes and finishes the schedule. Inputs: the preprocessing notebook's output and the "
           "raw PressureVTK dataset."),
        code(HEAVY_SETUP + TRAIN_SETUP), code(source("prep_core.py")), code(source("cars3d_core.py")),
        code(TRAIN_DATA), code(TRAIN_MODEL), code(TRAIN_LOOP), code(TEST_LOAD), code(TRAIN_TEST), code(TRAIN_WRITE)])
    os.makedirs(NB, exist_ok=True)
    for name, nb in (("DrivAerNet_Prep.ipynb", prep), ("DrivAerNet_Transolver.ipynb", train),
                     ("DrivAerNet_Transolver_Eval.ipynb", evaln), ("DrivAerNet_Transolver_L.ipynb", heavy)):
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), name, "exec")
        with open(os.path.join(NB, name), "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print("wrote", os.path.join(NB, name))


if __name__ == "__main__":
    main()
