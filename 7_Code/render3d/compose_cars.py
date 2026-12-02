"""Labelled panels and turntable videos from the Blender car renders (run_cars.py).

    python 7_Code/render3d/compose_cars.py panels [npz folder]    # 5_Figures/Renders3D/cars/panels/<car>_panel.png
    python 7_Code/render3d/compose_cars.py frames <car id>        # side by side turntable frames (run on Windows)
    python 7_Code/render3d/compose_cars.py encode <car id>        # 5_Figures/Renders3D/cars/videos/<car>.mp4

Each panel shows CFD, the car Transolver and their difference for one test car, with the car's
configuration, the pressure error and the pressure drag from both, computed here from the render file
(every vertex of the car).
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compose_wings import BG, ERR_STOPS, INK, MUTED, TEAL, AMBER, colorbar, font  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
REN = os.environ.get("NF_CAR_OUT", os.path.join(ROOT, "5_Figures", "Renders3D", "cars"))
NPZ = os.path.join(ROOT, "7_Code", "cars3d", "results", "render")
Q_INF = 450.0
CAR_STOPS = [(-1.6, "#e8fbff"), (-1.0, "#6fdcff"), (-0.6, "#2a8fd0"), (-0.3, "#2a5f9a"), (-0.1, "#4b5a6e"),
             (0.0, "#6b717c"), (0.2, "#9a6a55"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
BODY = {"E": "estate back", "F": "fastback", "N": "notchback"}
UNDER = {"S": "smooth underbody", "D": "detailed underbody"}


def describe(cid):
    parts = cid.split("_")
    words = [BODY.get(parts[0], parts[0]), UNDER.get(parts[1], parts[1])]
    words.append("closed wheels" if "WWC" in parts else "open wheels")
    if "WM" in parts:
        words.append("with mirrors")
    return ", ".join(words)


def drag(points, faces, p):
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    cr = np.cross(b - a, c - a)
    return -(p[faces].mean(1)[:, None] * 0.5 * cr).sum(0)


def frontal_area(cid):
    """Frontal area from the dataset's table (copied next to the results), or None."""
    path = os.path.join(ROOT, "7_Code", "cars3d", "results", "frontal_areas.csv")
    if not os.path.exists(path):
        return None
    import csv
    for row in csv.reader(open(path, encoding="utf-8", errors="ignore")):
        if row and row[0].strip().endswith(cid):
            try:
                return float(row[-1])
            except ValueError:
                return None
    return None


def model_seconds():
    """The car Transolver's measured GPU time per car (plot_car_results.py summary), or None."""
    import json
    path = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals", "cars3d_transolver.json")
    try:
        return float(json.load(open(path))["speed"]["ai_gpu_seconds_per_car"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def stats(npz):
    d = np.load(npz)
    P, Fc = d["points"].astype(np.float64), d["faces"].astype(np.int64)
    pc = (d["p_cfd"] if "p_cfd" in d.files else d["p"]).astype(np.float64)
    pa = (d["p_ai"] if "p_ai" in d.files else pc).astype(np.float64)
    fc, fa = drag(P, Fc, pc), drag(P, Fc, pa)
    rel = float(np.linalg.norm(pa - pc) / np.linalg.norm(pc))
    return dict(rel_l2=rel, fx_cfd=float(fc[0]), fx_ai=float(fa[0]), n=len(P), n_tri=len(Fc),
                cp_mae=float(np.mean(np.abs(pa - pc)) / Q_INF))


def panels(folder=NPZ):
    out = os.path.join(REN, "panels")
    os.makedirs(out, exist_ok=True)
    W, H = 960, 540
    for npz in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        cid = os.path.splitext(os.path.basename(npz))[0]
        imgs = [os.path.join(REN, f"{cid}_{s}_hero.png") for s in ("cfd", "ai", "err")]
        if not all(os.path.exists(p) for p in imgs):
            print("renders missing for", cid)
            continue
        s = stats(npz)
        canvas = Image.new("RGB", (3 * W + 40, 92 + H + 150), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((20, 16), f"DrivAerNet++ test car {cid.replace('_', ' ')}", font=font(28, True), fill=INK)
        dr.text((20, 54), describe(cid) + f", {s['n']:,} surface points, never seen in training", font=font(18), fill=MUTED)
        gpu_s = model_seconds()
        ai_title = (f"Car Transolver, every point in {gpu_s:.2g} s on a T4" if gpu_s else
                    "Car Transolver, every point of the car on a T4")
        titles = [("CFD, OpenFOAM (about 375 CPU hours a car)", INK), (ai_title, TEAL),
                  ("Difference between the two", AMBER)]
        for j, (p, (title, colr)) in enumerate(zip(imgs, titles)):
            im = Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
            x = 10 + j * (W + 10)
            canvas.paste(im, (x, 92))
            dr.text((x + 14, 92 + 12), title, font=font(19, True), fill=colr)
        y = 92 + H + 46
        colorbar(dr, 30, y, 520, 16, CAR_STOPS, [-1.5, -1, -0.5, 0, 0.5, 1], "pressure coefficient on the car")
        colorbar(dr, 620, y, 360, 16, ERR_STOPS, [0, 0.05, 0.1, 0.15, 0.2], "pressure coefficient difference")
        e = 100 * (s["fx_ai"] / s["fx_cfd"] - 1)
        area = frontal_area(cid)
        drag_txt = (f"pressure drag coefficient: CFD {s['fx_cfd'] / (Q_INF * area):.3f}, model {s['fx_ai'] / (Q_INF * area):.3f} "
                    f"({e:+.1f} percent)") if area else f"pressure drag from the model's pressure: {e:+.1f} percent against CFD"
        line = (f"pressure error, relative L2 {100 * s['rel_l2']:.1f} percent      mean difference of the pressure coefficient "
                f"{s['cp_mae']:.3f}      {drag_txt}")
        dr.text((30, y + 52), line.replace("-", "−"), font=font(17), fill=INK)
        path = os.path.join(out, f"{cid}_panel.png")
        canvas.save(path)
        print("wrote", path)


def gallery(folder=NPZ, source="cfd"):
    """All test cars from the hero view in one image, labelled, with the colour bar."""
    cars = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(folder, "*.npz")))
    cars = [c for c in cars if os.path.exists(os.path.join(REN, f"{c}_{source}_hero.png"))]
    if not cars:
        print("no hero renders")
        return
    W, H, cols = 960, 540, 3
    rows = (len(cars) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * W + (cols + 1) * 10, 96 + rows * (H + 10) + 110), BG)
    dr = ImageDraw.Draw(canvas)
    who = {"cfd": "CFD (OpenFOAM)", "ai": "car Transolver", "err": "difference, model minus CFD"}[source]
    dr.text((20, 18), f"DrivAerNet++ test cars, surface pressure from {who}", font=font(30, True), fill=INK)
    dr.text((20, 58), "every triangle of the CFD surface, rendered in the NeuraFlow studio", font=font(18), fill=MUTED)
    for i, c in enumerate(cars):
        im = Image.open(os.path.join(REN, f"{c}_{source}_hero.png")).convert("RGB").resize((W, H), Image.LANCZOS)
        x, y = 10 + (i % cols) * (W + 10), 96 + (i // cols) * (H + 10)
        canvas.paste(im, (x, y))
        dr.text((x + 14, y + 12), c.replace("_", " "), font=font(20, True), fill=INK)
        dr.text((x + 14, y + 40), describe(c), font=font(15), fill=MUTED)
    y = 96 + rows * (H + 10) + 44
    if source == "err":
        colorbar(dr, 30, y, 520, 16, ERR_STOPS, [0, 0.05, 0.1, 0.15, 0.2], "pressure coefficient difference")
    else:
        colorbar(dr, 30, y, 620, 16, CAR_STOPS, [-1.5, -1, -0.5, 0, 0.5, 1], "pressure coefficient")
    out = os.path.join(REN, f"gallery_{source}.png")
    canvas.save(out)
    print("wrote", out, canvas.size)


def frames(cid):
    W, H = 960, 540
    a_dir, b_dir = (os.path.join(REN, "frames", f"{cid}_{s}_turntable") for s in ("cfd", "ai"))
    fa, fb = sorted(os.listdir(a_dir)), sorted(os.listdir(b_dir))
    tmp = os.path.join(REN, "videos", f"_frames_{cid}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i in range(min(len(fa), len(fb))):
        a = Image.open(os.path.join(a_dir, fa[i])).convert("RGB").resize((W, H), Image.LANCZOS)
        b = Image.open(os.path.join(b_dir, fb[i])).convert("RGB").resize((W, H), Image.LANCZOS)
        c = Image.new("RGB", (2 * W, H + 60), BG)
        c.paste(a, (0, 60))
        c.paste(b, (W, 60))
        d = ImageDraw.Draw(c)
        d.text((16, 16), f"DrivAerNet++ test car {cid.replace('_', ' ')}, {describe(cid)}", font=font(22, True), fill=INK)
        d.text((16, 60 + 12), "CFD, OpenFOAM", font=font(20, True), fill=INK)
        d.text((W + 16, 60 + 12), "Car Transolver", font=font(20, True), fill=TEAL)
        c.save(os.path.join(tmp, f"{i:04d}.jpg"), quality=95)
    print("frames", tmp)


def encode(cid, fps=30):
    tmp = os.path.join(REN, "videos", f"_frames_{cid}")
    local = os.path.join(tempfile.mkdtemp(), "out.mp4")
    subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", local], check=True)
    dst = os.path.join(REN, "videos", f"{cid}_cfd_vs_model.mp4")
    shutil.copyfile(local, dst)
    print("wrote", dst, f"{os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "panels"
    if mode == "panels":
        panels(sys.argv[2] if len(sys.argv) > 2 else NPZ)
    elif mode == "gallery":
        gallery(sys.argv[2] if len(sys.argv) > 2 else NPZ, sys.argv[3] if len(sys.argv) > 3 else "cfd")
    elif mode == "frames":
        frames(sys.argv[2])
    elif mode == "encode":
        encode(sys.argv[2])
