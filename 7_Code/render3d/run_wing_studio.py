"""Studio renders of the five CFD verified wings (blender_wing_studio.py), one Blender process per image (Windows).

    python 7_Code/render3d/run_wing_studio.py stills [cases]           # CFD, model and difference, hero view
    python 7_Code/render3d/run_wing_studio.py views 0                  # side, front, rear, top and low of one wing
    python 7_Code/render3d/run_wing_studio.py turntable 0 120          # CFD and model turning (resumable)
    python 7_Code/render3d/run_wing_studio.py speed [cases]            # the light sheet shows the speed, hero view

Images go to 5_Figures/Renders3D/wings/studio (frames in its frames folder).
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
OUT = os.path.join(ROOT, "5_Figures", "Renders3D", "wings", "studio")
LOG = os.path.join(HERE, "logs")


def render(case, source, view="hero", frames=0, res="1920x1080", samples=128, field="cp"):
    if frames == 0 and os.path.exists(os.path.join(OUT, f"wing_{case}_{source}_{field}_{view}.png")):
        print(f"wing {case} {source} {view}: already rendered", flush=True)
        return
    args = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "blender_wing_studio.py"), "--",
            "--case", os.path.join(HERE, "work", f"wing_{case}.json"), "--source", source, "--out", OUT,
            "--view", view, "--frames", str(frames), "--res", res, "--samples", str(samples), "--field", field]
    t = time.time()
    with open(os.path.join(LOG, f"wing_studio_{case}_{source}_{field}_{view}_{frames}.log"), "w") as f:
        rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT)
    print(f"wing {case} {source} {view} frames={frames}: rc {rc}, {time.time() - t:.0f} s", flush=True)


def main():
    os.makedirs(LOG, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "stills"
    if mode == "stills":
        for k in [int(v) for v in sys.argv[2:]] or range(5):
            for src in ("cfd", "ai", "err"):
                render(k, src)
    elif mode == "views":
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        for view in ("side", "front", "rear", "top", "low"):
            render(k, "cfd", view=view)
    elif mode == "speed":
        for k in [int(v) for v in sys.argv[2:]] or range(5):
            for src in ("cfd", "ai"):
                render(k, src, field="speed")
    elif mode == "turntable":
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        frames = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        for src in ("cfd", "ai"):
            render(k, src, frames=frames, res="1280x720", samples=40)
    print("done", flush=True)


if __name__ == "__main__":
    main()
