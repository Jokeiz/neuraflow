"""A short showreel of the studio renders for talks: a title, the turntable videos, the stills with a slow
push in, and the key numbers at the end. Every segment is optional, so it can be made before the car
model's renders exist (the CFD turntables stand in) and made again after.

    python 7_Code/render3d/showreel.py                 # frames into 5_Figures/Renders3D/showreel/_frames_showreel
    python 7_Code/render3d/showreel.py --v2            # the second showreel, into _frames_showreel_v2
    blender -b --factory-startup -P 7_Code/render3d/blender_encode.py -- <that folder> <out.mp4> 30

Best run with the Windows Python (local disk). Frames are 1920 by 1080, each segment fades in and out.
"""
import json
import os
import shutil
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compose_wings import BG, INK, MUTED, TEAL, font  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
REN = os.path.join(ROOT, "5_Figures", "Renders3D")
EV = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals")
OUT = os.path.join(REN, "showreel", "_frames_showreel")
W, H, FPS, FADE = 1920, 1080, 30, 10
CARS, WINGS = os.path.join(REN, "cars", "studio"), os.path.join(REN, "wings", "studio")


def first(*paths):
    return next((p for p in paths if p and os.path.exists(p)), None)


def segments(v2=False):
    """(kind, source, seconds, caption); the first existing source of each alternative is used."""
    cv, wv = os.path.join(CARS, "videos"), os.path.join(WINGS, "videos")
    if v2:
        return segments_v2(cv, wv)
    return [
        ("title", None, 3.5, None),
        ("clip", first(os.path.join(cv, "_frames_F_D_WM_WW_1877_cfd_vs_model_turntable"),
                       os.path.join(cv, "_frames_F_D_WM_WW_1877_cfd_turntable")), 6.0, None),
        ("clip", first(os.path.join(cv, "_frames_N_S_WW_WM_256_cfd_vs_model_turntable"),
                       os.path.join(cv, "_frames_N_S_WW_WM_256_cfd_turntable")), 6.0, None),
        ("clip", first(os.path.join(cv, "_frames_E_S_WW_WM_615_cfd_vs_model_turntable"),
                       os.path.join(cv, "_frames_E_S_WW_WM_615_cfd_turntable")), 4.0, None),
        ("still", first(os.path.join(CARS, "gallery_ai.png")), 4.0, None),
        ("still", first(os.path.join(CARS, "gallery_cfd.png")), 4.0, None),
        ("still", first(os.path.join(CARS, "panels", "F_D_WM_WW_1877_panel.png")), 4.0, None),
        ("still", first(os.path.join(CARS, "F_D_WM_WW_1877_cfd_hero.png")), 3.5,
         "Every triangle of the CFD surface, about a million a car, in a photo studio (Blender Cycles)"),
        ("clip", first(os.path.join(wv, "_frames_wing_0_cfd_vs_model_turntable")), 4.0, None),
        ("still", first(os.path.join(WINGS, "panels", "wing_0_panel.png")), 4.0, None),
        ("end", None, 5.0, None),
    ]


def segments_v2(cv, wv):
    """The second showreel (11 November 2026): all six test cars that have a side by side turntable, all five
    verified wings turning, and the wings again with the speed field on the light sheet."""
    pair = "_cfd_vs_model_turntable"
    cars = [("F_D_WM_WW_1877", 5.0), ("N_S_WW_WM_256", 4.0), ("E_S_WW_WM_615", 4.0),
            ("E_S_WWC_WM_550", 4.0), ("F_S_WWC_WM_541", 4.0), ("N_S_WWC_WM_444", 4.0)]
    out = [("title", None, 3.5, None)]
    out += [("clip", first(os.path.join(cv, f"_frames_{c}{pair}")), s, None) for c, s in cars]
    out += [("still", first(os.path.join(CARS, "gallery_ai.png")), 3.5, None),
            ("still", first(os.path.join(CARS, "panels", "F_D_WM_WW_1877_panel.png")), 3.5, None)]
    out += [("clip", first(os.path.join(wv, f"_frames_wing_{k}{pair}")), 4.0, None) for k in range(5)]
    out += [("still", first(os.path.join(WINGS, "panels", f"wing_{k}_speed_panel.png")), 3.0, None) for k in (2, 4)]
    out += [("still", first(os.path.join(WINGS, "panels", "wing_0_panel.png")), 3.5, None),
            ("end", None, 5.0, None)]
    return out


def fit(im, scale=1.0):
    """The image fitted inside the frame (letterboxed on the studio background), optionally pushed in."""
    k = min(W / im.width, H / im.height) * scale
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    c = Image.new("RGB", (W, H), BG)
    c.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return c


def caption(c, text):
    d = ImageDraw.Draw(c)
    f = font(26)
    tw = d.textlength(text, font=f)
    d.rectangle([0, H - 70, W, H], fill=BG)
    d.text(((W - tw) / 2, H - 52), text, font=f, fill=INK)
    return c


def card(lines):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    y = H / 2 - 40 * len(lines)
    for text, size, bold, colour in lines:
        f = font(size, bold)
        tw = d.textlength(text, font=f)
        d.text(((W - tw) / 2, y), text, font=f, fill=colour)
        y += size * 1.7
    return c


def key_numbers():
    lines = [("What the AI buys", 54, True, INK)]
    try:
        S = json.load(open(os.path.join(EV, "speed_matched_accuracy.json")))
        em = (S.get("emulator") or {}).get("speedup") or {}
        if em.get("median"):
            x = round(em["median"], -4)
            lines.append((f"Drag of a wing section: about {x:,.0f} times faster than CFD at the same accuracy",
                          30, False, INK))
        fm = (S.get("field_model_v2") or {}).get("speedup") or {}
        if fm.get("median"):
            lines.append((f"Full flow field: about {fm['median']:.0f} times faster than CFD at its accuracy, "
                          "its time mostly meshing", 30, False, INK))
    except (OSError, ValueError):
        pass
    try:
        C = json.load(open(os.path.join(EV, "cars3d_transolver.json")))
        sp = C.get("speed") or {}
        if sp.get("ai_gpu_seconds_per_car"):
            lines.append((f"Pressure on every point of a car: {sp['ai_gpu_seconds_per_car']:.2g} s on one T4, "
                          f"against about {sp['cfd_cpu_hours_per_car']:.0f} CPU hours of CFD", 30, False, TEAL))
    except (OSError, ValueError):
        pass
    lines.append(("NeuraFlow Studio, Shlok Pathak", 24, False, MUTED))
    return lines


def faded(c, i, n):
    a = min(1.0, (i + 1) / FADE, (n - i) / FADE)
    if a >= 1.0:
        return c
    return Image.blend(Image.new("RGB", (W, H), BG), c, a)


def main(v2=False):
    out = OUT + "_v2" if v2 else OUT
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    k = 0
    for kind, src, secs, cap in segments(v2):
        n = int(secs * FPS)
        if kind == "title":
            base = card([("NeuraFlow Studio", 72, True, INK),
                         ("AI aerodynamics, rendered in the studio", 34, False, TEAL),
                         ("cars from DrivAerNet++, wings verified with OpenFOAM", 26, False, MUTED)])
            frames = [base] * n
        elif kind == "end":
            frames = [card(key_numbers())] * n
        elif src is None:
            print("skipped a", kind, "(not rendered yet)")
            continue
        elif kind == "clip":
            files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg", ".png")))
            n = min(n, len(files))
            frames = (fit(Image.open(os.path.join(src, f)).convert("RGB")) for f in files[:n])
        else:
            im = Image.open(src).convert("RGB")
            frames = (fit(im, 1.0 + 0.05 * i / max(1, n - 1)) for i in range(n))
        for i, c in enumerate(frames):
            if cap:
                c = caption(c.copy(), cap)
            faded(c, i, n).save(os.path.join(out, f"{k:05d}.jpg"), quality=92)
            k += 1
        print(kind, os.path.basename(src) if src else "", n, "frames", flush=True)
    print("frames", k, f"({k / FPS:.1f} s) in", out)


if __name__ == "__main__":
    main(v2="--v2" in sys.argv)
