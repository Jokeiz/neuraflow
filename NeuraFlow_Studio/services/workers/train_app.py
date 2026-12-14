"""NeuraFlow Studio: data preparation, training and evaluation of the surrogate on Modal.

Everything the study project did on Kaggle, moved next to the rest of the Studio so a training
run can be launched, resumed and evaluated from one place.

Volume neuraflow-airfrans (mounted at /af)
    raw/Dataset/        the official AirfRANS release (ODbL), 1000 simulations
    cache/              the training cache, built exactly as the Kaggle cache was
    cache_v5/           the same plus our own CFD of v4's weak corner (extend_cache, for field model v5)
    truth/              the benchmark's own lift and drag for every simulation
    runs/<name>/        checkpoints, history, evaluation of each training run

Entrypoints (from NeuraFlow_Studio, with PYTHONIOENCODING=utf-8)
    python -m modal run --detach services/workers/train_app.py::prepare
    python -m modal run services/workers/train_app.py::selftest
    python -m modal run services/workers/train_app.py::evaluate --run v1
    python -m modal run services/workers/train_app.py::smoke --config examples/train_v2_wall.json
    python -m modal run --detach services/workers/train_app.py::train --config examples/train_v2_wall.json
    python -m modal run services/workers/train_app.py::fetch --path runs/<name>/eval_last.json --out <file>
    python -m modal run services/workers/train_app.py::extend_cache --splits v5_corner_train=v5_corner_train
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" if len(HERE.parents) > 1 else Path("/root/src")
TESTS = HERE.parents[1] / "tests" if len(HERE.parents) > 1 else Path("/root/tests")

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
NU = 1.56e-5            # kinematic viscosity the benchmark uses (air, 298.15 K), chord 1 m
NSUB = 32_000           # points per simulation in the training cache

VTK_ENV = {"PYVISTA_OFF_SCREEN": "true", "PYTHONPATH": "/root/src", "OMP_NUM_THREADS": "1",
           "VTK_SMP_BACKEND_IN_USE": "Sequential"}

data_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2", "airfrans==0.1.5.1")
    .env(VTK_ENV)
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("torch==2.4.0", "numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2", "airfrans==0.1.5.1",
                 "pytest")
    .env(VTK_ENV)
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
    .add_local_dir(str(TESTS), remote_path="/root/tests", ignore=["__pycache__", "*.pyc"])
)

app = modal.App("neuraflow-train")
vol = modal.Volume.from_name("neuraflow-airfrans", create_if_missing=True)
weights = modal.Volume.from_name("neuraflow-weights")
AF, WEIGHTS = "/af", "/weights"
studio_data = modal.Volume.from_name("neuraflow-studio-data")    # our own CFD (verifications, v5 corner cases)
SD = "/sd"


def _src():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")


def _data_root() -> str:
    import glob
    hits = glob.glob(f"{AF}/raw/**/manifest.json", recursive=True)
    if not hits:
        raise FileNotFoundError("AirfRANS is not on the volume yet; run prepare first")
    return os.path.dirname(hits[0])


# --------------------------------------------------------------------------- download
def _download(url: str, dest: str, tries: int = 30, chunk: int = 8 << 20) -> int:
    """Resumable download: an interrupted transfer continues with an HTTP Range request."""
    import urllib.request

    total, t0, last = None, time.time(), 0
    for attempt in range(tries):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total is not None and have >= total:
            return total
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
                if have and r.status != 206:          # the server ignored the range: start again
                    have = 0
                if total is None:
                    cr = r.headers.get("Content-Range")
                    total = int(cr.split("/")[-1]) if cr else int(r.headers.get("Content-Length", 0)) + have
                    print(f"size {total / 1e9:.2f} GB", flush=True)
                with open(dest, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        done = f.tell()
                        if done - last >= 500 << 20:
                            last = done
                            rate = done / max(time.time() - t0, 1e-9) / 1e6
                            print(f"  {done / 1e9:6.2f} / {total / 1e9:.2f} GB  {rate:5.1f} MB/s", flush=True)
            if total and os.path.getsize(dest) >= total:
                return total
        except Exception as e:  # noqa: BLE001  (network errors of every kind lead to a retry)
            print(f"interrupted at {os.path.getsize(dest) / 1e9 if os.path.exists(dest) else 0:.2f} GB "
                  f"({e!r}); retry {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError("download did not complete")


@app.function(image=data_image, cpu=1.0, memory=2048, timeout=6 * 3600, volumes={AF: vol})
def download_job() -> dict:
    import glob
    import shutil
    import zipfile

    vol.reload()
    if glob.glob(f"{AF}/raw/**/manifest.json", recursive=True):
        n = len(glob.glob(f"{AF}/raw/*/airFoil2D_*"))
        print(f"already on the volume ({n} simulations)")
        return {"skipped": True, "simulations": n}
    free_tmp = shutil.disk_usage("/tmp").free
    zdir = "/tmp" if free_tmp > 25e9 else f"{AF}/tmp"
    os.makedirs(zdir, exist_ok=True)
    z = os.path.join(zdir, "Dataset.zip")
    print(f"/tmp free {free_tmp / 1e9:.1f} GB, downloading to {zdir}", flush=True)
    t0 = time.time()
    size = _download(URL, z)
    t_dl = time.time() - t0
    print(f"downloaded {size / 1e9:.2f} GB in {t_dl / 60:.1f} min", flush=True)
    t1 = time.time()
    os.makedirs(f"{AF}/raw", exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"corrupt member in the archive: {bad}")
        zf.extractall(f"{AF}/raw")
    os.remove(z)
    vol.commit()
    n = len(glob.glob(f"{AF}/raw/*/airFoil2D_*"))
    print(f"extracted {n} simulations in {(time.time() - t1) / 60:.1f} min", flush=True)
    return {"skipped": False, "bytes": size, "download_min": t_dl / 60,
            "extract_min": (time.time() - t1) / 60, "simulations": n}


# --------------------------------------------------------------------------- cache and truth
def _sim_array(s):
    import numpy as np
    inlet = (np.array([np.cos(s.angle_of_attack), np.sin(s.angle_of_attack)]) * s.inlet_velocity
             ).reshape(1, 2) * np.ones_like(s.sdf)
    return np.concatenate([s.position, inlet, s.sdf, s.normals, s.velocity, s.pressure, s.nu_t,
                           s.surface.reshape(-1, 1)], axis=-1).astype(np.float32)


def _truth_one(root: str, name: str) -> dict:
    """The benchmark's own coefficients for one simulation, and where its first nodes sit."""
    import airfrans as af
    import numpy as np

    s = af.Simulation(root=root, name=name)
    (cd, cdp, cdv), (cl, clp, clv) = s.force_coefficient(reference=True)
    sdf = np.asarray(s.sdf).reshape(-1)
    surf = np.asarray(s.surface).astype(bool)
    off = sdf[~surf]
    parts = name.split("_")
    return {
        "name": name, "inlet_velocity": float(s.inlet_velocity),
        "aoa_deg": float(np.degrees(s.angle_of_attack)), "reynolds": float(s.inlet_velocity / NU),
        "naca": [float(p) for p in parts[4:]],
        "cd": float(cd), "cd_pressure": float(cdp), "cd_viscous": float(cdv),
        "cl": float(cl), "cl_pressure": float(clp), "cl_viscous": float(clv),
        "n_points": int(sdf.size), "n_surface": int(surf.sum()),
        "first_layer": float(off[off > 0].min()),
        "n_sdf_lt": {k: int((off < float(k)).sum()) for k in ("1e-4", "1e-3", "1e-2", "2e-2")},
    }


@app.function(image=data_image, cpu=8.0, memory=16384, timeout=4 * 3600, volumes={AF: vol})
def build_job(cache: bool = True, truth: bool = True) -> dict:
    """Training cache (identical recipe to the Kaggle cache) and the truth table."""
    import concurrent.futures as cf

    import airfrans as af
    import numpy as np

    vol.reload()
    root = _data_root()
    man = json.load(open(os.path.join(root, "manifest.json")))
    names = sorted({n for v in man.values() for n in v})
    print(f"{len(names)} simulations; splits " + ", ".join(f"{k} {len(v)}" for k, v in man.items()), flush=True)
    out = {"simulations": len(names)}
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_truth_one, root, n) for n in names] if truth else []
        if cache:
            os.makedirs(f"{AF}/cache", exist_ok=True)
            sub = np.zeros((len(names), NSUB, 12), np.float32)
            meta = np.zeros((len(names), 4), np.float64)
            rng = np.random.default_rng(0)
            for i, nm in enumerate(names):
                s = af.Simulation(root=root, name=nm)
                a = _sim_array(s)
                surf = a[:, 11] > 0.5
                si, vi = np.flatnonzero(surf), np.flatnonzero(~surf)
                need = max(NSUB - si.size, 0)
                take = rng.choice(vi, need, replace=vi.size < need)
                idx = np.concatenate([si, take])[:NSUB]
                if idx.size < NSUB:
                    idx = np.concatenate([idx, rng.choice(idx, NSUB - idx.size)])
                sub[i] = a[idx]
                meta[i] = (float(s.inlet_velocity), float(s.angle_of_attack), float(s.inlet_velocity) / NU,
                           a.shape[0])
                if (i + 1) % 100 == 0:
                    print(f"  cache {i + 1:>4}/{len(names)}  {(time.time() - t0) / 60:.1f} min", flush=True)
            np.save(f"{AF}/cache/train_sub32k.npy", sub)
            np.save(f"{AF}/cache/meta.npy", meta)
            json.dump({"names": names,
                       "cols": ["pos_x", "pos_y", "u_in_x", "u_in_y", "sdf", "n_x", "n_y",
                                "vel_x", "vel_y", "p_over_rho", "nu_t", "on_surface"],
                       "meta_cols": ["inlet_velocity", "aoa_rad", "reynolds", "n_points"],
                       "nsub": NSUB, "nu": NU, "seed": 0,
                       "source": "official AirfRANS release, same recipe as the Kaggle cache of 23 Aug 2026"},
                      open(f"{AF}/cache/index.json", "w"), indent=1)
            json.dump(man, open(f"{AF}/cache/manifest.json", "w"))
            re_lo, re_hi = meta[:, 2].min(), meta[:, 2].max()
            ao_lo, ao_hi = np.degrees(meta[:, 1].min()), np.degrees(meta[:, 1].max())
            ok = (1.9e6 < re_lo < 2.2e6) and (5.8e6 < re_hi < 6.2e6) and (-5.1 < ao_lo < -4.5) \
                and (14.5 < ao_hi < 15.1) and len(names) == 1000
            out["cache"] = {"reynolds": [float(re_lo), float(re_hi)], "aoa_deg": [float(ao_lo), float(ao_hi)],
                            "mean_points": float(meta[:, 3].mean()),
                            "mean_surface": float((sub[:, :, 11] > 0.5).sum(1).mean()), "check": bool(ok),
                            "minutes": (time.time() - t0) / 60}
            print("cache check:", "PASS" if ok else "FAIL", out["cache"], flush=True)
            del sub
        if truth:
            rows = []
            for k, f in enumerate(cf.as_completed(futs)):
                rows.append(f.result())
                if (k + 1) % 200 == 0:
                    print(f"  truth {k + 1:>4}/{len(names)}  {(time.time() - t0) / 60:.1f} min", flush=True)
            split_of = {}
            for split, members in man.items():
                for n in members:
                    split_of.setdefault(n, []).append(split)
            for r in rows:
                r["splits"] = sorted(split_of.get(r["name"], []))
            rows.sort(key=lambda r: r["name"])
            os.makedirs(f"{AF}/truth", exist_ok=True)
            json.dump({"source": "airfrans Simulation.force_coefficient(reference=True), the routine that "
                                 "defines the benchmark's lift and drag", "nu": NU, "rows": rows},
                      open(f"{AF}/truth/coefficients.json", "w"))
            cdv_share = np.array([r["cd_viscous"] / r["cd"] for r in rows])
            out["truth"] = {"rows": len(rows), "cd_range": [min(r["cd"] for r in rows), max(r["cd"] for r in rows)],
                            "viscous_share_of_drag_median": float(np.median(cdv_share)),
                            "first_layer_median": float(np.median([r["first_layer"] for r in rows]))}
            print("truth:", out["truth"], flush=True)
    vol.commit()
    out["minutes"] = (time.time() - t0) / 60
    json.dump(out, open(f"{AF}/cache/build_report.json", "w"), indent=1)
    vol.commit()
    return out


def _force_weights_one(root: str, name: str) -> dict:
    """Per surface node weights of one simulation for the pressure force (training.py), in the
    order of the simulation's surface nodes, which is the order the cache stores them in."""
    import airfrans as af
    import numpy as np
    from airfrans.reorganize import reorganize

    from neuraflow.surrogate import training as T

    s = af.Simulation(root=root, name=name)
    a = s.airfoil.copy()
    a.point_data["p"] = np.zeros(a.n_points)
    a = a.ptc(pass_point_data=False)                     # the same step Simulation.force takes
    lines = np.array(a.lines).reshape(-1, 3)
    assert (lines[:, 0] == 2).all(), "the section is not made of two point lines"
    W_af = T.surface_node_weights(np, lines[:, 1:], a.cell_data["Length"], a.cell_data["Normals"], a.n_points)
    surf_pos = np.asarray(s.position[s.surface], dtype=np.float64)
    W = reorganize(np.asarray(s.airfoil_position, dtype=np.float64), surf_pos, W_af)
    wd, wl = T.coefficient_weights(np, W, float(s.angle_of_attack), float(s.inlet_velocity))
    p = np.asarray(s.pressure, dtype=np.float64).reshape(-1)[np.asarray(s.surface, bool)]
    (cd, cdp, cdv), (cl, clp, clv) = s.force_coefficient(reference=True)
    return {"name": name, "ns": int(surf_pos.shape[0]), "wd": wd, "wl": wl, "pos": surf_pos.astype(np.float32),
            "cdp_w": float(p @ wd), "clp_w": float(p @ wl), "cdp": float(cdp), "clp": float(clp), "cd": float(cd),
            "cl": float(cl)}


@app.function(image=data_image, cpu=8.0, memory=16384, timeout=2 * 3600, volumes={AF: vol})
def force_weights_job() -> dict:
    """Weights for the pressure force loss, checked three ways: the weighted sum of the true
    surface pressure must give the benchmark's own pressure drag and lift, the surface rows of
    the cache must sit where the simulation's surface nodes are, and the cache's own pressure
    must give the same coefficients."""
    import concurrent.futures as cf

    import numpy as np

    vol.reload()
    root = _data_root()
    idx = json.load(open(f"{AF}/cache/index.json"))
    names = idx["names"]
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(_force_weights_one, [root] * len(names), names, chunksize=8))
    smax = max(r["ns"] for r in res)
    wd = np.zeros((len(names), smax), np.float32)
    wl = np.zeros((len(names), smax), np.float32)
    ns = np.zeros(len(names), np.int32)
    sub = np.load(f"{AF}/cache/train_sub32k.npy", mmap_mode="r")
    err_w, err_cache, pos_off, surf_rows = [], [], [], []
    for i, r in enumerate(res):
        assert r["name"] == names[i]
        n = r["ns"]
        ns[i], wd[i, :n], wl[i, :n] = n, r["wd"], r["wl"]
        err_w.append(max(abs(r["cdp_w"] - r["cdp"]) / (abs(r["cdp"]) + 1e-6),
                         abs(r["clp_w"] - r["clp"]) / (abs(r["clp"]) + 1e-3)))
        a = np.asarray(sub[i, :n])
        surf_rows.append(int((np.asarray(sub[i, :, 11]) > 0.5).sum()) == n and bool((a[:, 11] > 0.5).all()))
        pos_off.append(float(np.abs(a[:, :2] - r["pos"]).max()))
        pc = a[:, 9].astype(np.float64)
        err_cache.append(abs(float(pc @ r["wd"]) - r["cdp"]) / (abs(r["cdp"]) + 1e-6))
    np.savez(f"{AF}/cache/force_w.npz", wd=wd, wl=wl, ns=ns)
    rep = {"simulations": len(names), "surface_nodes_max": int(smax), "surface_nodes_mean": float(ns.mean()),
           "weights_vs_benchmark_max_rel": float(max(err_w)), "cache_surface_rows_first": bool(all(surf_rows)),
           "cache_position_max_offset": float(max(pos_off)), "cache_pressure_cdp_max_rel": float(max(err_cache)),
           "cache_pressure_cdp_median_rel": float(np.median(err_cache)), "minutes": (time.time() - t0) / 60}
    rep["check"] = bool(rep["weights_vs_benchmark_max_rel"] < 1e-6 and rep["cache_surface_rows_first"]
                        and rep["cache_position_max_offset"] < 1e-5 and rep["cache_pressure_cdp_max_rel"] < 1e-3)
    json.dump(rep, open(f"{AF}/cache/force_w_report.json", "w"), indent=1)
    vol.commit()
    print(json.dumps(rep, indent=1), flush=True)
    return rep


@app.function(image=data_image, cpu=0.25, memory=512, timeout=8 * 3600)
def prepare_pipeline() -> dict:
    """Runs in the cloud so the chain survives the laptop going to sleep."""
    d = download_job.remote()
    b = build_job.remote()
    return {"download": d, "build": b}


@app.local_entrypoint()
def prepare():
    r = prepare_pipeline.remote()
    print(json.dumps(r, indent=1))


@app.local_entrypoint()
def force_weights():
    r = force_weights_job.remote()
    print("CHECK", "PASS" if r["check"] else "FAIL")


# --------------------------------------------------------------------------- training
def _train(cfg: dict, smoke_steps: int | None = None) -> dict:
    """One training run, resumable from runs/<name>/ck.pt. With smoke_steps it measures the
    starting point and the speed instead and writes nothing."""
    import numpy as np
    import torch
    import torch.nn as nn

    _src()
    from neuraflow.surrogate import training as T
    from neuraflow.surrogate.transolver import OUT_COLS, build_model

    vol.reload()
    cfg = T.config(**{k: v for k, v in cfg.items() if k not in ("extra_mu", "extra_sd")})
    name = cfg["name"]
    rd = f"{AF}/runs/{name}"
    dev = "cuda"
    torch.manual_seed(T.train_seed(cfg))
    t0 = time.time()
    cdir = f"{AF}/{cfg['cache']}"
    sub = np.load(f"{cdir}/train_sub32k.npy")
    idx = json.load(open(f"{cdir}/index.json"))
    man = json.load(open(f"{cdir}/manifest.json"))
    tr, va, _ = T.split_ids(idx["names"], man, cfg["n_val"], cfg["seed"])
    n_extra = 0
    if cfg["extra_train"]:
        # our own CFD joins the training set after the benchmark ids, so the first 200 ids (input statistics)
        # and the validation split are exactly those of a run without it
        extra = T.extra_training_ids(idx["names"], man, cfg["extra_train"], cfg["extra_repeat"])
        n_extra = len(set(extra))
        tr = list(tr) + extra
    v1 = None
    init = str(cfg["init"])
    if init == "v1" or init.startswith("run:"):
        # start from production (v1) or from a run's checkpoint, for example run:ft-wall-e100/last
        if init == "v1":
            wpath, npath = f"{WEIGHTS}/best.pt", f"{WEIGHTS}/norm.npy"
        else:
            wpath, npath = f"{AF}/runs/{init[4:]}.pt", f"{AF}/runs/{init[4:].split('/')[0]}/norm.npy"
        mu, sd = np.load(npath)
        v1 = torch.load(wpath, map_location="cpu", weights_only=False)
        arch = ("dim", "heads", "slices", "layers", "mlp_ratio", "wall_eps", "mask_nut")
        if init != "v1":
            arch += ("extra_inputs", "wall_eps_small")    # the starting run's architecture, so its weights fit
        for k in arch:
            if k in v1["cfg"]:
                cfg[k] = v1["cfg"][k]
        cfg["layers"] += int(cfg.get("add_layers", 0))    # deeper than the starting model (blocks start at zero)
    else:
        acc = np.concatenate([np.asarray(sub[i][::16]) for i in tr[:200]], 0)
        mu, sd = acc.mean(0), acc.std(0) + 1e-8
    cfg["extra_mu"], cfg["extra_sd"] = T.extra_stats(np, sub, tr, cfg["extra_inputs"])
    fw = None
    if cfg["w_force"] > 0 or cfg["all_surface"]:
        z = np.load(f"{cdir}/force_w.npz")
        fw = {"wd": z["wd"], "wl": z["wl"], "ns": z["ns"]}
        assert len(fw["ns"]) == len(idx["names"])
    own = f", of which {n_extra} of our own cases, each drawn {cfg['extra_repeat']} times" if n_extra else ""
    print(f"data in RAM in {time.time() - t0:.0f} s: train {len(tr)}, val {len(va)}{own}"
          f"{', every surface node in each batch' if fw is not None else ''}", flush=True)

    model = build_model(torch, nn, cfg, mu, sd)
    init_diff = None
    if v1 is not None:
        model.load_state_dict(T.expand_state(v1["model"], model))
        ref = build_model(torch, nn, v1["cfg"], mu, sd)
        ref.load_state_dict(v1["model"], strict=False)
        x, _, d, _ = T.make_batch(np, torch, sub, va[:2], cfg, mu, sd, train=False)
        with torch.no_grad():
            xr = x if v1["cfg"].get("extra_inputs") else x[..., :7]
            init_diff = float((model(x, d) - ref(xr, d)).abs().max())
        print(f"started from {init}; largest output change at the start {init_diff:.2e}", flush=True)
        del ref
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    mu_o = torch.tensor(mu[OUT_COLS], dtype=torch.float32, device=dev)
    sd_o = torch.tensor(sd[OUT_COLS], dtype=torch.float32, device=dev)
    # Precision. v1 was trained under float16 autocast; "fp16" repeats that with a gradient
    # scaler, "tf32" keeps float32 storage with TF32 matrix products, "bf16" is bfloat16 autocast,
    # "none" is plain float32.
    torch.backends.cuda.matmul.allow_tf32 = cfg["amp"] == "tf32"
    torch.backends.cudnn.allow_tf32 = cfg["amp"] == "tf32"
    ac_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] == "fp16")
    B = cfg["batch"]

    def step(loss):
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()

    def batch(ids, train=True, rng=None):
        out = [t.to(dev, non_blocking=True)
               for t in T.make_batch(np, torch, sub, ids, cfg, mu, sd, rng, train=train, fw=fw)]
        return out if fw is not None else out + [None, None]

    def force_terms(P, Y, wd, wl):
        return T.force_error(torch, P[..., 2], Y[..., 2], wd, wl, cfg["force_floor_cd"], cfg["force_floor_cl"],
                             cfg["force_cap"], cfg["force_power"])

    def losses(x, y, d, u, wd=None, wl=None, dtype="config"):
        dt = ac_dtype if dtype == "config" else dtype
        with torch.autocast("cuda", dtype=dt or torch.float16, enabled=dt is not None):
            p = model(x, d)
        p = p.float()
        lf = T.field_loss(torch, p, y)
        P, Y = p * sd_o + mu_o, y * sd_o + mu_o
        lb = T.band_error(torch, P[..., :2], Y[..., :2], d, u, cfg["band_delta"], cfg["band_floor"],
                          cfg["band_cap"])
        ls = T.surface_error(torch, P[..., 2], Y[..., 2], d)
        lp = force_terms(P, Y, wd, wl).mean() if wd is not None else torch.zeros((), device=P.device)
        return lf, lb.mean(), ls.mean(), lp, P, Y

    def objective(lf, lb, ls, lp):
        return lf + cfg["w_band"] * lb + cfg["w_surf_p"] * ls + cfg["w_force"] * lp

    @torch.no_grad()
    def validate(dtype="config"):
        """Field errors, near wall and surface pressure errors, and with the force weights the
        pressure force loss and the median relative error of the pressure drag and lift."""
        model.eval()
        per, band, surf, frc, cde, cle = [], [], [], [], [], []
        for i in range(0, len(va), B):
            x, y, d, u, wd, wl = batch(va[i:i + B], train=False)
            _, _, _, _, P, Y = losses(x, y, d, u, wd, wl, dtype)
            per.append((torch.linalg.norm(P - Y, dim=1) / (torch.linalg.norm(Y, dim=1) + 1e-8)).cpu().numpy())
            band.append(T.band_error(torch, P[..., :2], Y[..., :2], d, u, cfg["band_delta"], cfg["band_floor"],
                                     cfg["band_cap"]).cpu().numpy())
            surf.append(T.surface_error(torch, P[..., 2], Y[..., 2], d).cpu().numpy())
            if wd is not None:
                frc.append(force_terms(P, Y, wd, wl).cpu().numpy())
                cdp, clp = T.pressure_coefficients(torch, P[..., 2], wd, wl)
                cdt, clt = T.pressure_coefficients(torch, Y[..., 2], wd, wl)
                cde.append(((cdp - cdt).abs() / (cdt.abs() + 1e-9)).cpu().numpy())
                cle.append(((clp - clt).abs() / (clt.abs() + 1e-9)).cpu().numpy())
        model.train()
        v = np.concatenate(per, 0).mean(0)
        f = {}
        if frc:
            f = {"force": float(np.concatenate(frc).mean()), "cdp_rel_median": float(np.median(np.concatenate(cde))),
                 "clp_rel_median": float(np.median(np.concatenate(cle)))}
        return v, float(np.concatenate(band).mean()), float(np.concatenate(surf).mean()), f

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    spe = len(tr) // B
    total = cfg["epochs"] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: T.lr_factor(s, total, cfg["warmup_frac"], cfg["lr_floor"]))

    if smoke_steps:
        v0, b0, s0, f0 = validate()
        v32, b32, s32, f32 = validate(dtype=None)
        print(f"start: val fields {v0.mean():.4f} ({cfg['amp']}), {v32.mean():.4f} (float32); force {f0}", flush=True)
        rng = np.random.default_rng(T.train_seed(cfg))
        times, lfs, lbs, lss, lps = [], [], [], [], []
        model.train()
        for _ in range(smoke_steps):
            ids = rng.choice(tr, B, replace=False)
            x, y, d, u, wd, wl = batch(ids, True, rng)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            lf, lb, ls, lp, _, _ = losses(x, y, d, u, wd, wl)
            step(objective(lf, lb, ls, lp))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - ts)
            lfs.append(lf.item())
            lbs.append(lb.item())
            lss.append(ls.item())
            lps.append(lp.item())
        step_s = float(np.median(times[3:])) if len(times) > 4 else float(np.mean(times))
        v1_, b1_, s1_, f1_ = validate()
        return {"name": name, "amp": cfg["amp"], "params": n_params, "init_diff_vs_v1": init_diff,
                "val_fields_start": [float(t) for t in v0], "val_field_mean_start": float(v0.mean()),
                "val_band_start": b0, "val_surf_p_start": s0, "val_force_start": f0,
                "val_fields_start_float32": [float(t) for t in v32],
                "val_field_mean_start_float32": float(v32.mean()), "val_band_start_float32": b32,
                "val_surf_p_start_float32": s32, "val_force_start_float32": f32,
                "train_field_loss_first": lfs[:5], "train_band_first": lbs[:5], "train_surf_p_first": lss[:5],
                "train_force_first": lps[:5], "train_field_loss_last": lfs[-5:], "train_band_last": lbs[-5:],
                "train_surf_p_last": lss[-5:], "train_force_last": lps[-5:],
                "val_after_steps": {"fields": float(v1_.mean()), "band": b1_, "surf_p": s1_, "force": f1_},
                "step_seconds": step_s, "epoch_minutes": step_s * spe / 60,
                "run_minutes_for_epochs": step_s * total / 60, "gpu": torch.cuda.get_device_name(0)}

    os.makedirs(rd, exist_ok=True)
    np.save(f"{rd}/norm.npy", np.stack([mu, sd]))
    json.dump(cfg, open(f"{rd}/cfg.json", "w"), indent=1)
    start, hist, best = 0, [], float("inf")
    ck = f"{rd}/ck.pt"
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        if "scaler" in s:
            scaler.load_state_dict(s["scaler"])
        start, hist, best = s["epoch"] + 1, s["hist"], s["best"]
        print(f"resumed after epoch {start - 1}", flush=True)
    else:
        v0, b0, s0, f0 = validate()
        hist.append({"ep": -1, "val": float(v0.mean()), "val_fields": [float(t) for t in v0], "val_band": b0,
                     "val_surf_p": s0, "init_diff_vs_v1": init_diff, **{f"val_{k}": x for k, x in f0.items()}})
        print(f"start: val fields {v0.mean():.4f}  near wall {b0:.4f}  surface p {s0:.4f}  {f0}", flush=True)

    t_start = time.time()
    ep = start - 1
    for ep in range(start, cfg["epochs"]):
        rng = np.random.default_rng([T.train_seed(cfg), ep])
        order = rng.permutation(tr)
        run_f = run_b = run_s = run_p = 0.0
        nb = skipped = 0
        t_ep = time.time()
        for i in range(0, len(order) - B + 1, B):
            x, y, d, u, wd, wl = batch(order[i:i + B], True, rng)
            lf, lb, ls, lp, _, _ = losses(x, y, d, u, wd, wl)
            loss = objective(lf, lb, ls, lp)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                sched.step()
                skipped += 1
                continue
            step(loss)
            run_f += lf.item()
            run_b += lb.item()
            run_s += ls.item()
            run_p += lp.item()
            nb += 1
        if nb == 0:
            raise RuntimeError(f"epoch {ep}: every step was non finite")
        v, vb, vs, vf = validate()
        vm = float(v.mean())
        score = vm + cfg["w_band"] * vb + cfg["w_surf_p"] * vs + cfg["w_force"] * vf.get("force", 0.0)
        hist.append({"ep": ep, "train_field": run_f / nb, "train_band": run_b / nb, "train_surf_p": run_s / nb,
                     "train_force": run_p / nb, "val": vm, "val_fields": [float(t) for t in v], "val_band": vb,
                     "val_surf_p": vs, **{f"val_{k}": x for k, x in vf.items()},
                     "lr": sched.get_last_lr()[0], "skipped": skipped, "seconds": time.time() - t_ep})
        improved = score < best - 1e-7
        if improved:
            best = score
            torch.save({"model": model.state_dict(), "epoch": ep, "val": vm, "val_band": vb, "cfg": cfg},
                       f"{rd}/best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "hist": hist, "cfg": cfg}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        json.dump(hist, open(f"{rd}/hist.json", "w"))
        vol.commit()
        el = (time.time() - t_start) / 3600
        fs = (f"  force {vf['force']:.4f} cdp {vf['cdp_rel_median']:.3f} clp {vf['clp_rel_median']:.3f}"
              if vf else "")
        print(f"ep {ep:>3}  train {run_f / nb:.4f} / {run_b / nb:.4f} / {run_s / nb:.4f} / {run_p / nb:.4f}  "
              f"val {vm:.4f} / {vb:.4f} / {vs:.4f}{fs}{'  *' if improved else ''}  lr {sched.get_last_lr()[0]:.1e}"
              f"  [{el:.2f} h]", flush=True)
        if el > cfg["time_budget_h"]:
            print("time budget reached; run again with the same name to resume", flush=True)
            break
    torch.save({"model": model.state_dict(), "epoch": ep, "val": hist[-1]["val"],
                "val_band": hist[-1]["val_band"], "cfg": cfg}, f"{rd}/last.pt")
    vol.commit()
    return {"name": name, "epochs_done": ep + 1, "best_score": best, "last": hist[-1], "params": n_params,
            "hours": (time.time() - t_start) / 3600}


@app.function(image=gpu_image, gpu="A10G", cpu=2.0, memory=16384, timeout=24 * 3600,
              volumes={AF: vol, WEIGHTS: weights}, retries=modal.Retries(max_retries=3, initial_delay=10.0))
def train_job(cfg: dict) -> dict:
    return _train(cfg)


@app.function(image=gpu_image, gpu="A10G", cpu=4.0, memory=32768, timeout=1800, volumes={AF: vol, WEIGHTS: weights})
def smoke_job(cfg: dict, steps: int = 40) -> dict:
    return _train(cfg, smoke_steps=steps)


# --------------------------------------------------------------------------- evaluation
def _weights_for(run: str, ckpt: str):
    if run == "v1":
        return f"{WEIGHTS}/best.pt", f"{WEIGHTS}/norm.npy"
    return f"{AF}/runs/{run}/{ckpt}.pt", f"{AF}/runs/{run}/norm.npy"


@app.function(image=gpu_image, gpu="T4", cpu=4.0, memory=16384, timeout=2 * 3600, volumes={AF: vol, WEIGHTS: weights})
def eval_chunk(run: str, ckpt: str, names: list, surf_points: int = 0, surf_tta: int = 1) -> list:
    """Score each test simulation at every mesh node. With surf_points, the surface pressure that
    the forces integrate comes from extra passes on point sets made like the training batches (every
    surface node plus random volume nodes, surf_points in all, so surface nodes are about 3 percent
    of the set as in training, not the 0.6 percent of a full mesh), averaged over surf_tta random
    sets. Transolver pools over the whole point set, so the mix of points changes its surface
    pressure; everything else still comes from the full mesh pass."""
    import airfrans as af
    import numpy as np

    _src()
    from neuraflow.surrogate.evaluation import row_for, sim_array
    from neuraflow.surrogate.transolver import TransolverSurrogate

    vol.reload()
    w, nrm = _weights_for(run, ckpt)
    sur = TransolverSurrogate(w, nrm, device="cuda")
    root = _data_root()
    truth = {r["name"]: r for r in json.load(open(f"{AF}/truth/coefficients.json"))["rows"]}
    for _ in range(3):
        sur.predict(np.zeros((8192, 7), np.float32))
    rows = []
    for nm in names:
        s = af.Simulation(root=root, name=nm)
        arr = sim_array(s)
        pr = (sur.predict_matched(arr[:, :7], arr[:, 11], surf_points, surf_tta) if surf_points
              else sur.predict(arr[:, :7], arr[:, 11]))
        f = pr.fields.astype(np.float64)
        s.velocity, s.pressure, s.nu_t = f[:, 0:2], f[:, 2:3], f[:, 3:4]
        (cd, cdp, cdv), (cl, clp, clv) = s.force_coefficient()
        pc = {"cd": cd, "cd_pressure": cdp, "cd_viscous": cdv, "cl": cl, "cl_pressure": clp, "cl_viscous": clv}
        rows.append(row_for(nm, arr, pr.fields, truth[nm], pc, pr.forward_ms))
    return rows


@app.function(image=gpu_image, cpu=1.0, memory=4096, timeout=3 * 3600, volumes={AF: vol})
def evaluate_job(run: str, ckpt: str = "best", chunks: int = 4, surf_points: int = 0, surf_tta: int = 1) -> dict:
    _src()
    from neuraflow.surrogate.evaluation import summarize

    vol.reload()
    test = json.load(open(f"{AF}/cache/manifest.json"))["full_test"]
    parts = [test[i::chunks] for i in range(chunks)]
    t0 = time.time()
    rows = [r for part in eval_chunk.map([run] * chunks, [ckpt] * chunks, parts, [surf_points] * chunks,
                                         [surf_tta] * chunks) for r in part]
    order = {n: i for i, n in enumerate(test)}
    rows.sort(key=lambda r: order[r["name"]])
    summ = summarize(rows)
    summ.update({"run": run, "checkpoint": ckpt, "minutes": (time.time() - t0) / 60,
                 "surface_pass": {"points": surf_points, "sets": surf_tta} if surf_points else None})
    out = f"{AF}/runs/{run}"
    os.makedirs(out, exist_ok=True)
    tag = f"{ckpt}_sp{surf_points // 1000}k" if surf_points else ckpt
    json.dump(summ, open(f"{out}/eval_{tag}.json", "w"), indent=1)
    json.dump(rows, open(f"{out}/eval_{tag}_rows.json", "w"))
    vol.commit()
    return summ


@app.function(image=gpu_image, gpu="T4", cpu=4.0, memory=16384, timeout=2 * 3600,
              volumes={AF: vol, WEIGHTS: weights, SD: studio_data})
def eval_verified_job(run: str, ckpt: str = "last", surf_points: int = 0, surf_tta: int = 1,
                      pattern: str = "studies/*/cfd/airFoil2D_*", label: str = "") -> dict:
    """The fourth promotion gate: the model against our own converged CFD of the designs the
    optimiser picked (AirfRANS formatted exports on the Studio volume), never trained on. With another
    pattern (for example v5_corner_test/airFoil2D_*) it scores any other set of our CFD the same way;
    label keeps that result in its own file."""
    import glob

    import airfrans as af
    import numpy as np

    _src()
    from neuraflow.surrogate.evaluation import rel_l2, sim_array
    from neuraflow.surrogate.transolver import TransolverSurrogate

    vol.reload()
    studio_data.reload()
    w, nrm = _weights_for(run, ckpt)
    sur = TransolverSurrogate(w, nrm, device="cuda")
    rows = []
    for d in sorted(glob.glob(f"{SD}/{pattern}")):
        if not os.path.exists(f"{d}/result.json"):
            continue
        name, root = os.path.basename(d), os.path.dirname(d)
        group = d.split("/")[-3] if pattern.startswith("studies/") else os.path.relpath(root, SD)
        s = af.Simulation(root=root, name=name)
        arr = sim_array(s)
        (cd_t, cdp_t, cdv_t), (cl_t, _, _) = s.force_coefficient(reference=True)
        pr = (sur.predict_matched(arr[:, :7], arr[:, 11], surf_points, surf_tta) if surf_points
              else sur.predict(arr[:, :7], arr[:, 11]))
        f = pr.fields.astype(np.float64)
        s.velocity, s.pressure, s.nu_t = f[:, 0:2], f[:, 2:3], f[:, 3:4]
        (cd, cdp, cdv), (cl, _, _) = s.force_coefficient()
        rows.append({"study": group, "name": name, "cd_cfd": float(cd_t), "cd": float(cd),
                     "cd_pressure_cfd": float(cdp_t), "cd_pressure": float(cdp), "cd_viscous_cfd": float(cdv_t),
                     "cd_viscous": float(cdv), "cl_cfd": float(cl_t), "cl": float(cl),
                     "field_rel_l2": [float(v) for v in rel_l2(f, arr[:, 7:11].astype(np.float64))],
                     "wall_velocity_max": pr.wall_velocity_max})
    if not rows:
        raise FileNotFoundError(f"no converged cases match {SD}/{pattern}")
    rel = lambda a, b: abs(a - b) / abs(b)
    summ = {"run": run, "checkpoint": ckpt, "n": len(rows), "pattern": pattern,
            "surface_pass": {"points": surf_points, "sets": surf_tta} if surf_points else None,
            "cd_mean_abs_rel": float(np.mean([rel(r["cd"], r["cd_cfd"]) for r in rows])),
            "cd_median_signed_rel": float(np.median([(r["cd"] - r["cd_cfd"]) / r["cd_cfd"] for r in rows])),
            "cl_mean_abs": float(np.mean([abs(r["cl"] - r["cl_cfd"]) for r in rows])),
            "ld_mean_abs_rel": float(np.mean([rel(r["cl"] / r["cd"], r["cl_cfd"] / r["cd_cfd"]) for r in rows])),
            "field_mean": float(np.mean([np.mean(r["field_rel_l2"]) for r in rows])), "rows": rows}
    out = f"{AF}/runs/{run}"
    os.makedirs(out, exist_ok=True)
    tag = f"{ckpt}_sp{surf_points // 1000}k" if surf_points else ckpt
    json.dump(summ, open(f"{out}/verified_{label + '_' if label else ''}{tag}.json", "w"), indent=1)
    vol.commit()
    return summ


# --------------------------------------------------------------------------- our own CFD in the training cache
@app.function(image=data_image, cpu=8.0, memory=16384, timeout=2 * 3600, volumes={AF: vol, SD: studio_data})
def extend_cache_job(splits: dict, out: str = "cache_v5", force_weights: bool = False) -> dict:
    """A training cache with our own CFD added (field model v5, written 27 Nov 2026).

    splits maps a new manifest split to the folder of the Studio volume that holds its cases, for example
    {"v5_corner_train": "v5_corner_train", "v5_corner_test": "v5_corner_test"}. Every case there whose
    result.json says it converged is added with the cache's own recipe (every surface node first, then random
    volume nodes, 32,000 rows). The benchmark's 1,000 rows, its names and its splits are copied unchanged, so
    a run on the new cache with no extra_train trains exactly as on the old one. The cases of a test split are
    stored too but never trained on (training uses only the splits named in extra_train)."""
    import glob

    import airfrans as af
    import numpy as np

    vol.reload()
    studio_data.reload()
    src, dst = f"{AF}/cache", f"{AF}/{out}"
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("write the extended cache to a new folder")
    idx = json.load(open(f"{src}/index.json"))
    man = json.load(open(f"{src}/manifest.json"))
    names = list(idx["names"])
    n0 = len(names)
    new, skipped = [], []
    for split, folder in splits.items():
        if split in man:
            raise ValueError(f"split {split} already exists in the cache")
        man[split] = []
        for d in sorted(glob.glob(f"{SD}/{folder}/airFoil2D_*")):
            nm = os.path.basename(d)
            if not os.path.exists(f"{d}/result.json"):
                skipped.append({"name": nm, "why": "no result.json"})
                continue
            if not json.load(open(f"{d}/result.json")).get("converged", False):
                skipped.append({"name": nm, "why": "not converged"})
                continue
            if nm in names or any(nm == n for n, _ in new):
                raise ValueError(f"{nm} is already in the cache")
            man[split].append(nm)
            new.append((nm, os.path.dirname(d)))
    if not new:
        raise FileNotFoundError(f"no converged cases in {[f'{SD}/{f}' for f in splits.values()]}")
    os.makedirs(dst, exist_ok=True)
    old = np.load(f"{src}/train_sub32k.npy", mmap_mode="r")
    allsub = np.lib.format.open_memmap(f"{dst}/train_sub32k.npy", mode="w+", dtype=np.float32,
                                       shape=(n0 + len(new), NSUB, 12))
    for i in range(0, n0, 50):
        allsub[i:i + 50] = old[i:i + 50]
    meta = np.zeros((n0 + len(new), 4), np.float64)
    meta[:n0] = np.load(f"{src}/meta.npy")
    added = []
    for k, (nm, root) in enumerate(new):
        s = af.Simulation(root=root, name=nm)
        a = _sim_array(s)
        if not np.isfinite(a).all():
            raise ValueError(f"{nm}: non finite values in the export")
        rng = np.random.default_rng([1, k])
        surf = a[:, 11] > 0.5
        si, vi = np.flatnonzero(surf), np.flatnonzero(~surf)
        need = max(NSUB - si.size, 0)
        take = rng.choice(vi, need, replace=vi.size < need)
        sel = np.concatenate([si, take])[:NSUB]
        if sel.size < NSUB:
            sel = np.concatenate([sel, rng.choice(sel, NSUB - sel.size)])
        allsub[n0 + k] = a[sel]
        meta[n0 + k] = (float(s.inlet_velocity), float(s.angle_of_attack), float(s.inlet_velocity) / NU, a.shape[0])
        t = _truth_one(root, nm)
        t["split"] = next(sp for sp, members in man.items() if nm in members and sp in splits)
        added.append(t)
    allsub.flush()
    del allsub
    names += [nm for nm, _ in new]
    np.save(f"{dst}/meta.npy", meta)
    idx2 = dict(idx)
    idx2.update({"names": names, "added": {"splits": splits, "n": len(new), "skipped": skipped,
                                           "recipe": "as build_job, volume nodes drawn with default_rng([1, k])"}})
    json.dump(idx2, open(f"{dst}/index.json", "w"), indent=1)
    json.dump(man, open(f"{dst}/manifest.json", "w"))
    json.dump({"rows": added}, open(f"{dst}/truth_added.json", "w"), indent=1)
    rep = {"out": out, "benchmark_rows": n0, "added": len(new), "skipped": skipped,
           "splits": {sp: len(man[sp]) for sp in splits}}
    if force_weights:
        z = np.load(f"{src}/force_w.npz")
        res = [_force_weights_one(root, nm) for nm, root in new]
        smax = max(z["wd"].shape[1], max(r["ns"] for r in res))
        wd = np.zeros((len(names), smax), np.float32)
        wl = np.zeros((len(names), smax), np.float32)
        ns = np.zeros(len(names), np.int32)
        wd[:n0, :z["wd"].shape[1]], wl[:n0, :z["wl"].shape[1]], ns[:n0] = z["wd"], z["wl"], z["ns"]
        for k, r in enumerate(res):
            wd[n0 + k, :r["ns"]], wl[n0 + k, :r["ns"]], ns[n0 + k] = r["wd"], r["wl"], r["ns"]
        np.savez(f"{dst}/force_w.npz", wd=wd, wl=wl, ns=ns)
        rep["force_weights_max_rel_error"] = float(max(abs(r["cdp_w"] - r["cdp"]) / (abs(r["cdp"]) + 1e-6)
                                                       for r in res))
    json.dump(rep, open(f"{dst}/extend_report.json", "w"), indent=1)
    vol.commit()
    print(json.dumps(rep, indent=1), flush=True)
    return rep


# --------------------------------------------------------------------------- sensitivity to the point mix
@app.function(image=gpu_image, gpu="T4", cpu=4.0, memory=16384, timeout=2 * 3600, volumes={AF: vol, WEIGHTS: weights})
def mix_sweep_chunk(run: str, ckpt: str, names: list, shares: list, seed: int = 0) -> list:
    """How much a model's surface pressure, and the pressure drag integrated from it, depend on the mix of
    points it is given. Each test simulation is predicted on point sets made of every surface node plus random
    volume nodes, sized so that surface nodes are the given share of the set; share 0 is the full mesh (about
    0.6 percent). The pressure drag comes from the benchmark's own force rule written as weights on the
    surface pressure (_force_weights_one), so only the surface pressure enters."""
    import zlib

    import airfrans as af
    import numpy as np

    _src()
    from neuraflow.surrogate.evaluation import sim_array
    from neuraflow.surrogate.transolver import TransolverSurrogate

    vol.reload()
    w, nrm = _weights_for(run, ckpt)
    sur = TransolverSurrogate(w, nrm, device="cuda")
    root = _data_root()
    for _ in range(3):
        sur.predict(np.zeros((8192, 7), np.float32))
    rows = []
    for nm in names:
        fw = _force_weights_one(root, nm)
        arr = sim_array(af.Simulation(root=root, name=nm))
        surf = arr[:, 11] > 0.5
        si, vi = np.flatnonzero(surf), np.flatnonzero(~surf)
        p_true = arr[si, 9].astype(np.float64)
        rng = np.random.default_rng([seed, zlib.crc32(nm.encode())])
        row = {"name": nm, "ns": int(si.size), "n": int(arr.shape[0]), "cdp": fw["cdp"], "cd": fw["cd"],
               "cdp_from_weights": float(p_true @ fw["wd"]), "by_share": {}}
        for sh in shares:
            nv = vi.size if not sh else int(min(vi.size, max(0, round(si.size / sh) - si.size)))
            sel = np.concatenate([si, vi if nv == vi.size else rng.choice(vi, nv, replace=False)])
            pr = sur.predict(arr[sel, :7], surf[sel])
            p = pr.fields[: si.size, 2].astype(np.float64)
            row["by_share"][str(sh)] = {
                "share": si.size / sel.size, "points": int(sel.size), "cdp": float(p @ fw["wd"]),
                "clp": float(p @ fw["wl"]), "forward_ms": float(pr.forward_ms),
                "surf_p_rel": float(np.linalg.norm(p - p_true) / (np.linalg.norm(p_true) + 1e-12))}
        rows.append(row)
    return rows


def _mix_summary(rows: list, shares: list) -> dict:
    import numpy as np
    cdp = np.array([r["cdp"] for r in rows])
    cd = np.array([r["cd"] for r in rows])
    out = {"n": len(rows), "weights_vs_benchmark_max_rel": float(max(
        abs(r["cdp_from_weights"] - r["cdp"]) / (abs(r["cdp"]) + 1e-6) for r in rows)), "by_share": {}}
    for sh in shares:
        k = str(sh)
        p = np.array([r["by_share"][k]["cdp"] for r in rows])
        e = (p - cdp) / np.abs(cdp)
        out["by_share"][k] = {
            "share_median": float(np.median([r["by_share"][k]["share"] for r in rows])),
            "points_median": float(np.median([r["by_share"][k]["points"] for r in rows])),
            "cdp_median_abs_rel": float(np.median(np.abs(e))), "cdp_median_signed_rel": float(np.median(e)),
            "cdp_mean_abs_rel": float(np.mean(np.abs(e))),
            "drag_median_abs_rel": float(np.median(np.abs(p - cdp) / np.abs(cd))),
            "surf_p_rel_mean": float(np.mean([r["by_share"][k]["surf_p_rel"] for r in rows])),
            "forward_ms_mean": float(np.mean([r["by_share"][k]["forward_ms"] for r in rows]))}
    return out


@app.function(image=gpu_image, cpu=1.0, memory=4096, timeout=3 * 3600, volumes={AF: vol})
def mix_sweep_job(runs: list, shares: list, chunks: int = 4, limit: int = 0, name: str = "mix_sweep") -> dict:
    vol.reload()
    test = json.load(open(f"{AF}/cache/manifest.json"))["full_test"]
    test = test[:limit] if limit else test
    parts = [test[i::chunks] for i in range(chunks)]
    t0 = time.time()
    out = {"shares": shares, "n": len(test), "models": {}, "rows": {}}
    for run, ckpt in runs:
        rows = [r for part in mix_sweep_chunk.map([run] * chunks, [ckpt] * chunks, parts, [shares] * chunks)
                for r in part]
        out["models"][f"{run}:{ckpt}"] = _mix_summary(rows, shares)
        out["rows"][f"{run}:{ckpt}"] = rows
        print(run, ckpt, json.dumps(out["models"][f"{run}:{ckpt}"]["by_share"], indent=1), flush=True)
    out["minutes"] = (time.time() - t0) / 60
    os.makedirs(f"{AF}/runs/_sweeps", exist_ok=True)
    json.dump(out, open(f"{AF}/runs/_sweeps/{name}.json", "w"))
    vol.commit()
    return out


@app.local_entrypoint()
def mix_sweep(runs: str = "ft-wall-e100:last,ft-deep-mix-e100:last", shares: str = "0,0.01,0.02,0.032,0.063",
              out: str = ".runlogs/mix_sweep.json", limit: int = 0):
    """modal run train_app.py::mix_sweep --runs v1:best,ft-wall-e100:last --shares 0,0.01,0.032
    The result is also kept on the volume (runs/_sweeps/<name of the out file>.json), so a run started with
    --detach can be fetched later with `modal volume get`."""
    rs = [tuple(r.split(":")) for r in runs.split(",") if r]
    r = mix_sweep_job.remote(rs, [float(s) for s in shares.split(",")], 4, limit, Path(out).stem)
    Path(out).write_text(json.dumps(r))
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))


RANGES = {"u": (-0.8, 2.0), "v": (-1.2, 1.2), "cp": (-4.0, 1.2)}


def _quantise(a, lo, hi) -> str:
    """Bytes 1..255 over [lo, hi], base64; 0 is never used, so the app can treat it as empty."""
    import base64

    import numpy as np
    b = np.clip(np.round((a - lo) / (hi - lo) * 254) + 1, 1, 255).astype(np.uint8)
    return base64.b64encode(b.tobytes()).decode()


def _pack_fields(fields, interp, inside, u_inf, surf) -> dict:
    """fields (N, 4): u, v, p/rho, nu_t at the mesh nodes -> gridded u/U, v/U, Cp and surface Cp."""
    import numpy as np
    g = interp(fields[:, :3])
    g[inside] = np.nan
    u, v, cp = g[..., 0] / u_inf, g[..., 1] / u_inf, g[..., 2] / (0.5 * u_inf ** 2)
    out = {k: _quantise(np.nan_to_num(a, nan=0.0), *RANGES[k]) for k, a in (("u", u), ("v", v), ("cp", cp))}
    out["surface_cp"] = [round(float(x), 4) for x in fields[surf, 2] / (0.5 * u_inf ** 2)]
    return out


@app.function(image=gpu_image, gpu="T4", cpu=4.0, memory=16384, timeout=3600,
              volumes={AF: vol, WEIGHTS: weights, SD: studio_data})
def export_fields_job(cases: list, models: list, size: tuple = (480, 240),
                      window: tuple = (-0.35, 1.45, -0.45, 0.45), surf_points: int = 32000, surf_tta: int = 4) -> list:
    """Flow fields around verified designs for the web app: our CFD and each model's prediction,
    interpolated onto a regular grid around the section and quantised to bytes, plus the surface
    pressure distribution. cases: [{"study": ..., "name": ...}]; models: [[run, ckpt], ...]."""
    import base64

    import airfrans as af
    import numpy as np
    from matplotlib.path import Path as MPath
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    _src()
    from neuraflow.geometry.naca import NacaSection
    from neuraflow.surrogate.evaluation import sim_array
    from neuraflow.surrogate.transolver import TransolverSurrogate

    vol.reload()
    studio_data.reload()
    surs = {f"{r}:{c}": TransolverSurrogate(*_weights_for(r, c), device="cuda") for r, c in models}
    W, H = size
    x0, x1, y0, y1 = window
    gx, gy = np.meshgrid(np.linspace(x0, x1, W), np.linspace(y1, y0, H))
    out = []
    for c in cases:
        s = af.Simulation(root=f"{SD}/studies/{c['study']}/cfd", name=c["name"])
        arr = sim_array(s)
        u_inf = float(np.hypot(arr[0, 2], arr[0, 3]))
        pos = arr[:, :2]
        near = (pos[:, 0] > x0 - 0.1) & (pos[:, 0] < x1 + 0.1) & (pos[:, 1] > y0 - 0.1) & (pos[:, 1] < y1 + 0.1)
        tri = Delaunay(pos[near])
        surf = arr[:, 11] > 0.5
        digits = [float(v) for v in c["name"].split("_")[4:]]     # the section sits at zero incidence
        loop = NacaSection(tuple(digits)).coordinates(400)
        inside = MPath(loop).contains_points(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape)

        def interp(fields, tri=tri, near=near):
            return LinearNDInterpolator(tri, fields[near])(gx, gy)

        item = {"study": c["study"], "name": c["name"], "digits": digits, "u_inf": u_inf,
                "aoa": float(np.degrees(s.angle_of_attack)),
                "grid": {"w": W, "h": H, "x0": x0, "x1": x1, "y0": y0, "y1": y1},
                "ranges": {k: list(v) for k, v in RANGES.items()},
                "mask": base64.b64encode(np.packbits(inside.ravel()).tobytes()).decode(),
                "surface_x": [round(float(v), 5) for v in pos[surf, 0]],
                "surface_y": [round(float(v), 5) for v in pos[surf, 1]],
                "fields": {"cfd": _pack_fields(arr[:, 7:11], interp, inside, u_inf, surf)}}
        for key, sur in surs.items():
            pr = (sur.predict_matched(arr[:, :7], arr[:, 11], surf_points, surf_tta) if surf_points
                  else sur.predict(arr[:, :7], arr[:, 11]))
            item["fields"][key] = _pack_fields(pr.fields, interp, inside, u_inf, surf)
        out.append(item)
    return out


@app.local_entrypoint()
def export_fields(cases: str, models: str = "v1:best", out: str = "web/studio/data/fields.js",
                  surf_points: int = 32000):
    """cases: study/name,study/name; models: run:ckpt,run:ckpt. surf_points 0 predicts in one pass over the whole
    mesh, the inference v4 and v5 screen with (the default 32000 is the matched surface pass of v2 and v3)."""
    cs = [{"study": c.split("/")[0], "name": c.split("/")[1]} for c in cases.split(",")]
    ms = [m.split(":") for m in models.split(",")]
    res = export_fields_job.remote(cs, ms, surf_points=surf_points)
    Path(out).write_text("window.NF_FIELDS = " + json.dumps(res, separators=(",", ":")) + ";\n")
    print("wrote", out, f"{Path(out).stat().st_size / 1e6:.2f} MB")


@app.function(image=gpu_image, cpu=0.25, memory=512, timeout=24 * 3600)
def train_pipeline(cfg: dict) -> dict:
    """Train, then evaluate the final weights on the test split, all in the cloud."""
    t = train_job.remote(cfg)
    e = evaluate_job.remote(cfg["name"], "last")
    return {"train": t, "eval": e}


@app.function(image=gpu_image, cpu=2.0, memory=4096, timeout=900)
def selftest_job() -> str:
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "/root/tests/test_training.py"],
                       capture_output=True, text=True, cwd="/root", env=dict(os.environ, PYTHONPATH="/root/src:/root"))
    return r.stdout[-6000:] + r.stderr[-3000:]


@app.function(image=data_image, volumes={AF: vol}, timeout=600)
def read_file(path: str) -> bytes:
    vol.reload()
    return open(f"{AF}/{path}", "rb").read()


def _load_cfg(path: str) -> dict:
    cfg = json.load(open(path))
    cfg.setdefault("name", Path(path).stem)
    return cfg


@app.local_entrypoint()
def selftest():
    print(selftest_job.remote())


@app.local_entrypoint()
def evaluate(run: str = "v1", ckpt: str = "best", out: str = "", surf_points: int = 0, surf_tta: int = 4):
    s = evaluate_job.remote(run, ckpt, 4, surf_points, surf_tta if surf_points else 1)
    txt = json.dumps(s, indent=1)
    print(txt)
    tag = f"{ckpt}_sp{surf_points // 1000}k" if surf_points else ckpt
    Path(out or f".runlogs/eval_{run}_{tag}.json").write_text(txt)


@app.local_entrypoint()
def evaluate_verified(run: str = "v1", ckpt: str = "last", out: str = "", surf_points: int = 0, surf_tta: int = 4,
                      pattern: str = "studies/*/cfd/airFoil2D_*", label: str = ""):
    s = eval_verified_job.remote(run, ckpt, surf_points, surf_tta if surf_points else 1, pattern, label)
    txt = json.dumps(s, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))
    tag = f"{ckpt}_sp{surf_points // 1000}k" if surf_points else ckpt
    Path(out or f".runlogs/verified_{label + '_' if label else ''}{run}_{tag}.json").write_text(txt)


@app.local_entrypoint()
def extend_cache(splits: str = "v5_corner_train=v5_corner_train,v5_corner_test=v5_corner_test",
                 out: str = "cache_v5", force_weights: bool = False):
    """Add our own converged CFD (folders of the Studio volume) to a copy of the training cache."""
    sp = dict(kv.split("=", 1) for kv in splits.split(","))
    rep = extend_cache_job.remote(sp, out, force_weights)
    Path(f".runlogs/extend_cache_{out}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


@app.local_entrypoint()
def smoke(config: str, steps: int = 40):
    r = smoke_job.remote(_load_cfg(config), steps)
    txt = json.dumps(r, indent=1)
    print(txt)
    Path(f".runlogs/smoke_{_load_cfg(config)['name']}.json").write_text(txt)


@app.local_entrypoint()
def train(config: str):
    r = train_pipeline.remote(_load_cfg(config))
    print(json.dumps(r, indent=1))


@app.local_entrypoint()
def fetch(path: str, out: str):
    Path(out).write_bytes(read_file.remote(path))
    print("wrote", out)
