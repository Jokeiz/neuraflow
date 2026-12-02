"""Turn a folder of studio turntable frames into an MP4 with a title and a colour bar, or put two folders
side by side (CFD and the model).

    python 7_Code/render3d/encode_turntable.py <frames folder> <out.mp4> "<title>" [cp|cpcar|err]
    python 7_Code/render3d/encode_turntable.py --pair <cfd frames> <model frames> <out.mp4> "<title>" [cpcar|cp]
           ["<model name>"]

Frames are composed with PIL (title strip, labels, colour bar) into a temporary folder and encoded with
ffmpeg (H.264, 30 frames a second, yuv420p so every player opens it).
"""
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compose_wings import BG, INK, MUTED, TEAL, colorbar, font  # noqa: E402

# NF_COMPOSE_ONLY=1: compose the frames next to the video and stop (fast on Windows, local disk);
# NF_ENCODE_ONLY=1: encode frames composed earlier (in the Linux shell, which has ffmpeg).

CAR_STOPS = [(-1.6, "#e8fbff"), (-1.0, "#6fdcff"), (-0.6, "#2a8fd0"), (-0.3, "#2a5f9a"), (-0.1, "#4b5a6e"),
             (0.0, "#6b717c"), (0.2, "#9a6a55"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
WING_STOPS = [(-3.0, "#e8fbff"), (-2.0, "#6fdcff"), (-1.2, "#2a8fd0"), (-0.6, "#2a5f9a"), (-0.2, "#5a6b80"),
              (0.0, "#7a7f88"), (0.2, "#a0705a"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]
SCALES = {"cpcar": (CAR_STOPS, [-1.5, -1, -0.5, 0, 0.5, 1]), "cp": (WING_STOPS, [-3, -2, -1, 0, 1]),
          "err": (ERR_STOPS, [0, 0.05, 0.1, 0.15, 0.2])}


def frames_of(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".png")]


def encode(tmp, out, fps=30):
    local = os.path.join(tempfile.mkdtemp(), "out.mp4")
    subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", local], check=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(local, out)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


def workdir(out):
    """Where the composed frames go: next to the video in _frames_<name> when NF_COMPOSE_ONLY is set (so a
    Windows Python can compose and the Linux ffmpeg can encode), else a temporary folder."""
    if os.environ.get("NF_COMPOSE_ONLY") or os.environ.get("NF_ENCODE_ONLY"):
        d = os.path.join(os.path.dirname(out), "_frames_" + os.path.splitext(os.path.basename(out))[0])
        os.makedirs(d, exist_ok=True)
        return d
    return tempfile.mkdtemp()


def finish(tmp, out):
    if os.environ.get("NF_COMPOSE_ONLY"):
        print("frames composed in", tmp)
        return
    encode(tmp, out)
    if not os.environ.get("NF_ENCODE_ONLY"):
        shutil.rmtree(tmp)


def single(folder, out, title, scale="cpcar"):
    stops, ticks = SCALES[scale]
    fs = frames_of(folder)
    tmp = workdir(out)
    if os.environ.get("NF_ENCODE_ONLY"):
        return finish(tmp, out)
    for i, f in enumerate(fs):
        im = Image.open(f).convert("RGB")
        W, H = im.size
        c = Image.new("RGB", (W, H + 90), BG)
        c.paste(im, (0, 0))
        d = ImageDraw.Draw(c)
        d.text((20, H + 14), title, font=font(22, True), fill=INK)
        d.text((20, H + 50), "NeuraFlow Studio", font=font(15), fill=MUTED)
        label = "pressure coefficient" if scale != "err" else "pressure coefficient difference"
        colorbar(d, W - 470, H + 44, 440, 14, stops, ticks, label)
        c.save(os.path.join(tmp, f"{i:04d}.jpg"), quality=93)
    finish(tmp, out)


def pair(fa, fb, out, title, scale="cpcar", model="Car Transolver"):
    stops, ticks = SCALES[scale]
    A, Bf = frames_of(fa), frames_of(fb)
    n = min(len(A), len(Bf))
    tmp = workdir(out)
    if os.environ.get("NF_ENCODE_ONLY"):
        return finish(tmp, out)
    for i in range(n):
        a = Image.open(A[i]).convert("RGB")
        b = Image.open(Bf[i]).convert("RGB")
        W, H = a.size
        if b.size != (W, H):
            b = b.resize((W, H), Image.LANCZOS)
        top, bottom = 64, 100                       # both renders at full size, side by side
        c = Image.new("RGB", (2 * W, top + H + bottom), BG)
        c.paste(a, (0, top))
        c.paste(b, (W, top))
        d = ImageDraw.Draw(c)
        d.text((20, 16), title, font=font(28, True), fill=INK)
        d.text((20, top + 16), "CFD, OpenFOAM", font=font(24, True), fill=INK)
        d.text((W + 20, top + 16), model, font=font(24, True), fill=TEAL)
        d.text((20, top + H + 40), "NeuraFlow Studio", font=font(18), fill=MUTED)
        colorbar(d, 2 * W - 660, top + H + 40, 620, 16, stops, ticks, "pressure coefficient")
        c.save(os.path.join(tmp, f"{i:04d}.jpg"), quality=93)
    finish(tmp, out)


if __name__ == "__main__":
    if sys.argv[1] == "--pair":
        pair(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else "cpcar",
             sys.argv[7] if len(sys.argv) > 7 else "Car Transolver")
    else:
        single(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "cpcar")
