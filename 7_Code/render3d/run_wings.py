"""Render every wing scene with Blender in the background (Windows), one Blender process per image.

    python 7_Code/render3d/run_wings.py stills            # 5 designs x CFD and model, cp field, hero view
    python 7_Code/render3d/run_wings.py swing 0 4 120     # camera swing frames for designs 0 and 4
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
OUT = os.path.join(ROOT, "5_Figures", "Renders3D", "wings")
LOG = os.path.join(HERE, "logs")


def render(case, source, field="cp", view="hero", frames=0, res="1600x900", samples=48):
    args = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "blender_wing.py"), "--",
            "--case", os.path.join(HERE, "work", f"wing_{case}.json"), "--source", source, "--field", field,
            "--out", OUT if frames == 0 else os.path.join(OUT, "frames"), "--res", res, "--samples", str(samples),
            "--view", view, "--frames", str(frames)]
    t = time.time()
    with open(os.path.join(LOG, f"wing_{case}_{source}_{field}_{view}_{frames}.log"), "w") as f:
        rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT)
    print(f"wing {case} {source} {field} {view} frames={frames}: rc {rc}, {time.time() - t:.0f} s", flush=True)


def main():
    os.makedirs(LOG, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "stills"
    if mode == "stills":
        only = [int(v) for v in sys.argv[2:]] or list(range(5))
        for k in only:
            for src in ("cfd", "ai", "err"):
                render(k, src)
        if not sys.argv[2:]:
            for src in ("cfd", "ai"):
                render(0, src, field="speed")
                render(0, src, view="top")
    elif mode == "swing":
        cases = [int(v) for v in sys.argv[2:-1]] or [0]
        frames = int(sys.argv[-1]) if len(sys.argv) > 3 else 120
        for k in cases:
            for src in ("cfd", "ai"):
                render(k, src, frames=frames, res="1280x720", samples=32)
    print("done")


if __name__ == "__main__":
    main()
