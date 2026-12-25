"""Lab check 4 (26 December 2026): the heat and wave views at the pace the page now runs them.

Until 26 December a frame of the lab moved heat and waves by one step of dt = 0.004 in grid units, a few thousandths of
a cell: heat kept its shape on screen, and with the default damping a wave only rose and sank where it was. The page now
covers alpha dt = 0.2 (heat) or c dt = 0.5 (waves, no damping) a frame on its 256 grid, the settings of Lab check 1.
This script repeats the page in NumPy at that pace and asks two things:

1. does the picture move as the equations say: the spread of a Gaussian and the speed of a wave front;
2. are the networks' forecasts right for the moment they stand for: 8 of their own steps, 16 frames of heat or 2.3
   frames of a wave. For waves the page scales the change between two frames to the network's step before it asks, and
   puts back what the damping of the training scheme (0.001 a step) took off; the forecast without either is given for
   comparison. Waves are taken while they run free and again after they met the walls, where the network, trained on
   periodic fields, knows less.

    python 7_Code/lab_validation/lab_check4_page_clock.py        (about a minute on a laptop CPU)

Writes NeuraFlow_Studio/docs/results/evals/lab_check4_page.json.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "evals" / "lab_check4_page.json"
W, N, FPS = 256, 64, 60
A_DT, C_DT = 0.2, 0.9 * 0.004 * 139                      # what one frame covers, in cells of the page's grid
H_NET, W_NET = 8 * 0.025 * (W / N) ** 2, 8 * 0.036 * W / N   # what one pass of each network covers, in the same cells


def lap(u):
    p = np.pad(u, 1, mode="edge")
    return p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * u


def heat(u, frames):
    for _ in range(frames):
        u = u + A_DT * lap(u)
    return u


def wave(cur, prev, frames):
    for _ in range(frames):
        cur, prev = 2 * cur - prev + C_DT ** 2 * lap(cur), cur
    return cur, prev


def resample(src, m):
    """biResample of the page: bilinear, cell centres, clamped at the border."""
    n = src.shape[0]
    s = (np.arange(m) + 0.5) * n / m - 0.5
    i0 = np.maximum(0, np.floor(s)).astype(int)
    i1, f = np.minimum(n - 1, i0 + 1), s - i0
    a = src[:, i0] * (1 - f) + src[:, i1] * f
    return a[i0] * (1 - f)[:, None] + a[i1] * f[:, None]


def err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def starts():
    y, x = np.mgrid[0:W, 0:W].astype(float)
    g = np.exp(-((x - 128) ** 2 + (y - 128) ** 2) / (2 * (0.04 * W) ** 2))
    rng, out = np.random.default_rng(26), {"the page's pulse": g}
    for k in range(3):
        c = rng.uniform(50, 206, (4, 2))
        amp, sig = rng.uniform(0.4, 1.2, 4) * rng.choice([-1, 1], 4), rng.uniform(8, 16, 4)
        out[f"four bumps, {k + 1}"] = sum(a * np.exp(-((x - p) ** 2 + (y - q) ** 2) / (2 * s * s)) for a, s, (p, q) in zip(amp, sig, c, strict=True))
    stroke = np.zeros((W, W))
    for t in np.linspace(0, 1, 40):
        r2 = (x - (60 + 130 * t)) ** 2 + (y - (110 + 22 * np.sin(6 * t))) ** 2
        stroke = np.maximum(stroke, np.where(r2 < 144, 1 - r2 / 144, 0))
    out["a brush stroke"] = stroke
    return out


def main():
    res = {"date": "2026-12-26", "grid": W, "frame": {"alpha_dt": A_DT, "c_dt": round(C_DT, 4), "damping": 0.0},
           "network_covers_frames": {"heat": H_NET / A_DT, "wave": round(W_NET / C_DT, 3)}}
    # 1. the picture against the equations
    y, x = np.mgrid[0:W, 0:W].astype(float)
    r2 = (x - 127.5) ** 2 + (y - 127.5) ** 2
    s0 = 0.06 * W
    u, t = np.exp(-r2 / (2 * s0 ** 2)), 10 * FPS
    exact = s0 ** 2 / (s0 ** 2 + 2 * A_DT * t) * np.exp(-r2 / (2 * (s0 ** 2 + 2 * A_DT * t)))
    v = heat(u, t)
    res["heat_gaussian_10_s"] = {"width_before": s0, "width_after": float(np.sqrt((v * r2).sum() / v.sum() / 2)),
                                 "width_exact": float(np.sqrt(s0 ** 2 + 2 * A_DT * t)), "error": err(v, exact)}
    p = np.exp(-r2 / (2 * (0.04 * W) ** 2))
    cur, prev, pos = p, p, {}
    for f in range(1, 201):
        cur, prev = wave(cur, prev, 1)
        if f in (100, 200):
            line = cur[127, 128:]
            pos[f] = float(np.argmax(line) + (0.5 if f else 0))
    res["wave_front"] = {"cells_a_frame": (pos[200] - pos[100]) / 100, "exact": round(C_DT, 4), "cells_a_second_at_60_fps": 60 * C_DT}
    # the old pace, for the record: ten seconds of one step of dt a frame
    a, b = p, p
    for _ in range(600):
        a, b = (2 * a - b + (0.9 * 0.004) ** 2 * lap(a)) * 0.999, a
    res["old_wave_after_10_s"] = {"furthest_cell_above_1_percent": int(np.max(np.where(np.abs(a[127, 128:]) > 0.01 * np.abs(a).max())[0])),
                                  "front_would_be_at": 600 * 0.9 * 0.004}
    # 2. the networks at the moment they forecast
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    nh = ort.InferenceSession(str(ROOT / "NeuraFlow_App" / "fno_heat.onnx"), opt, providers=["CPUExecutionProvider"])
    nw = ort.InferenceSession(str(ROOT / "NeuraFlow_App" / "fno_wave.onnx"), opt, providers=["CPUExecutionProvider"])
    ih, iw = nh.get_inputs()[0].name, nw.get_inputs()[0].name
    k = W_NET / C_DT - 2
    rows = {"heat": {}, "wave_free": {}, "wave_at_walls": {}}
    for name, u0 in starts().items():
        u = heat(u0, 60)
        then, x64 = resample(heat(u, round(H_NET / A_DT)), N), resample(u, N)
        out = nh.run(None, {ih: x64[None, None].astype(np.float32)})[0].reshape(N, N)
        rows["heat"][name] = {"change": err(x64, then), "forecast": err(out, then)}
        for key, frames in (("wave_free", 60), ("wave_at_walls", 220)):
            cur, prev = wave(u0, u0, frames)
            c2, _ = wave(cur, prev, 2)
            c3, _ = wave(cur, prev, 3)
            then = resample(c2 * (1 - k) + c3 * k, N)             # the solver 2.3 frames later
            a, b = resample(cur, N), resample(prev, N)
            p1 = a + (b - a) * 0.036 * (W / N) / C_DT
            raw = nw.run(None, {iw: np.stack([a, b])[None].astype(np.float32)})[0].reshape(N, N)
            good = nw.run(None, {iw: np.stack([a, p1])[None].astype(np.float32)})[0].reshape(N, N) + 0.036 * a + 0.12 * (a - p1)
            rows[key][name] = {"change": err(a, then), "forecast": err(good, then), "forecast_uncorrected": err(raw, then)}
    res["networks"] = rows
    res["means"] = {eq: {c: float(np.mean([r[c] for r in rows[eq].values()])) for c in next(iter(rows[eq].values()))} for eq in rows}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps({k2: v2 for k2, v2 in res.items() if k2 != "networks"}, indent=1))
    for eq, table in rows.items():
        for name, r in table.items():
            print(eq, name, {c: f"{100 * v3:.2f} %" for c, v3 in r.items()})


if __name__ == "__main__":
    main()
