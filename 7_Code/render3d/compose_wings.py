"""Labelled panels and videos from the Blender wing renders (run_wings.py).

    python 7_Code/render3d/compose_wings.py panels     # 5_Figures/Renders3D/wings/panels/wing_<k>_panel.png
    python 7_Code/render3d/compose_wings.py speed      # studio/panels/wing_<k>_speed_panel.png (speed stills)
    python 7_Code/render3d/compose_wings.py frames 0 4 # side by side frames, best run on Windows (local disk)
    python 7_Code/render3d/compose_wings.py encode 0 4 # 5_Figures/Renders3D/wings/videos/*.mp4 (needs ffmpeg)

Each panel puts CFD, the field model and their difference side by side for one verified design, with
the design, the lift and drag from both, and the colour scales. Each video is the camera swing of CFD
and of the model side by side, played forwards and back so it loops.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REN = os.path.join(ROOT, "5_Figures", "Renders3D", "wings")
WORK = os.path.join(HERE, "work")
V24 = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals", "verified24_ft-wall-e100_last_sp32k.json")
FONT = next(p for p in ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", r"C:\Windows\Fonts\arial.ttf")
            if os.path.exists(p))
FONT_B = next(p for p in ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", r"C:\Windows\Fonts\arialbd.ttf")
              if os.path.exists(p))
BG, INK, MUTED, TEAL, AMBER = (8, 11, 17), (232, 238, 245), (150, 160, 175), (64, 200, 185), (230, 150, 70)
sys.path.insert(0, HERE)

WING_STOPS = [(-3.0, "#e8fbff"), (-2.0, "#6fdcff"), (-1.2, "#2a8fd0"), (-0.6, "#2a5f9a"), (-0.2, "#5a6b80"),
              (0.0, "#7a7f88"), (0.2, "#a0705a"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
LINE_STOPS = [(0.0, "#10284a"), (0.7, "#1f4e8c"), (0.95, "#1fa39a"), (1.15, "#5fe0c8"), (1.35, "#d8fff4"), (1.7, "#fff1b8")]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]
STUDY = {"maxLD_Re3e6_t12_cl05_emulator": "study A, best lift to drag", "minCd_Re3e6_t12_cl09_emulator": "study B, least drag at lift 0.9",
         "minCd_Re3e6_t12_cl12_emulator": "study C, least drag at lift 1.2",
         "minCd_Re3e6_t12_cl09_5digit_emulator": "study D, five digit family", "maxLD_Re5e6_t12_cl05_emulator": "study E, Reynolds 5 million"}


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def colorbar(draw, x, y, w, h, stops, ticks, label, fmt="{:g}"):
    xs = np.array([s[0] for s in stops])
    cs = np.array([hexrgb(s[1]) for s in stops], float)
    for i in range(w):
        v = xs[0] + (xs[-1] - xs[0]) * i / (w - 1)
        c = tuple(int(np.interp(v, xs, cs[:, k])) for k in range(3))
        draw.line([(x + i, y), (x + i, y + h)], fill=c)
    draw.rectangle([x, y, x + w, y + h], outline=(70, 80, 95))
    f = font(15)
    for t in ticks:
        px = x + (t - xs[0]) / (xs[-1] - xs[0]) * w
        draw.line([(px, y + h), (px, y + h + 5)], fill=MUTED)
        s = fmt.format(t)
        tw = draw.textlength(s, font=f)
        draw.text((px - tw / 2, y + h + 7), s, font=f, fill=MUTED)
    draw.text((x, y - 24), label, font=font(16), fill=INK)


def design_label(D):
    d = D["digits"]
    fam = "NACA " + " ".join(f"{v:g}" for v in d)
    re = "3 million" if D["u_inf"] < 60 else "5 million"
    return f"{fam} at {D['aoa']:.2f}°, Reynolds number {re}"


def numbers(D, rows):
    r = rows.get((D["study"], D["name"]))
    if not r:
        return ""
    e = 100 * (r["cd"] / r["cd_cfd"] - 1)
    return (f"CFD: lift {r['cl_cfd']:.3f}, drag {r['cd_cfd']:.5f}      field model v2: lift {r['cl']:.3f}, drag {r['cd']:.5f} "
            f"({e:+.1f} percent)      surface pressure difference, mean {D['surface_cp_mae']:.4f}").replace("-", "\u2212")


def panels(src=None):
    """Panels from the renders in src (default: the first wing renders; "studio" for the studio set)."""
    src = os.path.join(REN, src) if src else REN
    rows = {(r["study"], r["name"]): r for r in json.load(open(V24))["rows"]}
    out = os.path.join(src, "panels")
    os.makedirs(out, exist_ok=True)
    W, H = 960, 540
    for k in range(5):
        D = json.load(open(os.path.join(WORK, f"wing_{k}.json")))
        D["surface_cp_mae"] = float(np.mean(np.abs(np.array(D["surface"]["cp_ai"]) - np.array(D["surface"]["cp_cfd"]))))
        srcs = [("cfd", "CFD, OpenFOAM on 16 cores, about 25 minutes"), ("ai", "Field model v2, about 30 s with meshing"),
                ("err", "Difference between the two")]
        canvas = Image.new("RGB", (3 * W + 40, 92 + H + 150), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((20, 16), design_label(D), font=font(28, True), fill=INK)
        dr.text((20, 54), STUDY.get(D["study"], D["study"]) + ", verified with CFD", font=font(18), fill=MUTED)
        for j, (s, title) in enumerate(srcs):
            im = Image.open(os.path.join(src, f"wing_{k}_{s}_cp_hero.png")).convert("RGB").resize((W, H), Image.LANCZOS)
            x = 10 + j * (W + 10)
            canvas.paste(im, (x, 92))
            dr.text((x + 14, 92 + 12), title, font=font(19, True), fill=(TEAL if s == "ai" else AMBER if s == "err" else INK))
        y = 92 + H + 46
        colorbar(dr, 30, y, 520, 16, WING_STOPS, [-3, -2, -1, 0, 1], "pressure coefficient on the wing and the plane")
        colorbar(dr, 620, y, 420, 16, LINE_STOPS, [0, 0.5, 1, 1.5], "streamline speed over the free stream")
        colorbar(dr, 1110, y, 360, 16, ERR_STOPS, [0, 0.05, 0.1, 0.15, 0.2], "pressure coefficient difference")
        dr.text((30, y + 52), numbers(D, rows), font=font(17), fill=INK)
        p = os.path.join(out, f"wing_{k}_panel.png")
        canvas.save(p)
        print("wrote", p, canvas.size)


SPEED_STOPS = [(0.0, "#05070b"), (0.35, "#0f2a36"), (0.7, "#156b6f"), (0.95, "#2fc5b0"), (1.15, "#8ff5e4"),
               (1.5, "#ffffff")]   # as in prepare_wings.py


def speed_panels(src="studio"):
    """CFD and the field model side by side with the speed field on the light sheet (run_wing_studio.py speed):
    the wake, the suction peak and the stagnation point are easier to compare by eye in speed than in pressure."""
    src = os.path.join(REN, src)
    rows = {(r["study"], r["name"]): r for r in json.load(open(V24))["rows"]}
    out = os.path.join(src, "panels")
    os.makedirs(out, exist_ok=True)
    W, H = 1200, 675
    for k in range(5):
        paths = [os.path.join(src, f"wing_{k}_{s}_speed_hero.png") for s in ("cfd", "ai")]
        if not all(os.path.exists(p) for p in paths):
            print("skipped wing", k, "(speed stills not rendered)")
            continue
        D = json.load(open(os.path.join(WORK, f"wing_{k}.json")))
        D["surface_cp_mae"] = float(np.mean(np.abs(np.array(D["surface"]["cp_ai"]) - np.array(D["surface"]["cp_cfd"]))))
        canvas = Image.new("RGB", (2 * W + 30, 92 + H + 130), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((20, 16), design_label(D), font=font(28, True), fill=INK)
        dr.text((20, 54), STUDY.get(D["study"], D["study"]) + ", verified with CFD; speed on the light sheet",
                font=font(18), fill=MUTED)
        for j, (p, title) in enumerate(zip(paths, ("CFD, OpenFOAM", "Field model v2"))):
            im = Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
            x = 10 + j * (W + 10)
            canvas.paste(im, (x, 92))
            dr.text((x + 14, 92 + 12), title, font=font(20, True), fill=TEAL if j else INK)
        y = 92 + H + 46
        colorbar(dr, 30, y, 560, 16, SPEED_STOPS, [0, 0.5, 1, 1.5], "speed over the free stream on the plane")
        colorbar(dr, 680, y, 460, 16, LINE_STOPS, [0, 0.5, 1, 1.5], "streamline speed over the free stream")
        dr.text((1230, y - 4), numbers(D, rows).split("      surface")[0], font=font(17), fill=INK)
        p = os.path.join(out, f"wing_{k}_speed_panel.png")
        canvas.save(p)
        print("wrote", p, canvas.size)


def frames(ks=(0, 4)):
    """Compose the side by side frames (JPEG) into videos/_frames_wing_<k>. Run where the renders are
    on a local disk (Windows); encode() turns them into MP4 wherever ffmpeg is."""
    rows = {(r["study"], r["name"]): r for r in json.load(open(V24))["rows"]}
    for k in ks:
        D = json.load(open(os.path.join(WORK, f"wing_{k}.json")))
        D["surface_cp_mae"] = float(np.mean(np.abs(np.array(D["surface"]["cp_ai"]) - np.array(D["surface"]["cp_cfd"]))))
        fa = sorted(os.listdir(os.path.join(REN, "frames", f"wing_{k}_cfd_cp_swing")))
        fb = sorted(os.listdir(os.path.join(REN, "frames", f"wing_{k}_ai_cp_swing")))
        n = min(len(fa), len(fb))
        tmp = os.path.join(REN, "videos", f"_frames_wing_{k}")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        W, H = 960, 540
        for f in range(n):
            a = Image.open(os.path.join(REN, "frames", f"wing_{k}_cfd_cp_swing", fa[f])).convert("RGB").resize((W, H), Image.LANCZOS)
            b = Image.open(os.path.join(REN, "frames", f"wing_{k}_ai_cp_swing", fb[f])).convert("RGB").resize((W, H), Image.LANCZOS)
            c = Image.new("RGB", (2 * W, H + 96), BG)
            c.paste(a, (0, 60))
            c.paste(b, (W, 60))
            d = ImageDraw.Draw(c)
            d.text((16, 14), design_label(D), font=font(24, True), fill=INK)
            d.text((16, 60 + 12), "CFD, OpenFOAM", font=font(20, True), fill=INK)
            d.text((W + 16, 60 + 12), "Field model v2", font=font(20, True), fill=TEAL)
            d.text((16, 60 + H + 8), numbers(D, rows), font=font(15), fill=MUTED)
            c.save(os.path.join(tmp, f"{f:04d}.jpg"), quality=95)
        # played forwards and back so the video loops
        for i, f in enumerate(range(n - 2, 0, -1)):
            shutil.copyfile(os.path.join(tmp, f"{f:04d}.jpg"), os.path.join(tmp, f"{n + i:04d}.jpg"))
        print("frames", tmp, 2 * n - 2)


def encode(ks=(0, 4), fps=30):
    ff = shutil.which("ffmpeg") or "ffmpeg"
    for k in ks:
        tmp = os.path.join(REN, "videos", f"_frames_wing_{k}")
        dst = os.path.join(REN, "videos", f"wing_{k}_cfd_vs_model.mp4")
        local = os.path.join(tempfile.mkdtemp(), "out.mp4")
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "%04d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", local], check=True)
        shutil.copyfile(local, dst)
        print("wrote", dst, f"{os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "panels"
    ks = [int(v) for v in sys.argv[2:]] or (0, 4)
    if mode == "studio":
        panels("studio")
    elif mode == "speed":
        speed_panels("studio")
    else:
        {"frames": frames, "encode": encode}.get(mode, lambda ks: panels())(ks)
