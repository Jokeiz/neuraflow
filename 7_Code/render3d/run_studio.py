"""Studio renders of the DrivAerNet++ cars (blender_car_studio.py), one Blender process per image (Windows).

    python 7_Code/render3d/run_studio.py stills <npz folder> cfd[,ai,err]        # hero view of every car
    python 7_Code/render3d/run_studio.py views <npz file> cfd[,ai]               # side, front, rear, top, low
    python 7_Code/render3d/run_studio.py turntable <npz file> cfd 180            # the car turns once (resumable)
    python 7_Code/render3d/run_studio.py poster <npz file> cfd                   # 2560 by 1440, 256 samples

Images go to 5_Figures/Renders3D/cars/studio (frames in its frames folder).
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
OUT = os.environ.get("NF_STUDIO_OUT", os.path.join(ROOT, "5_Figures", "Renders3D", "cars", "studio"))
LOG = os.path.join(HERE, "logs")


def render(npz, source, view="hero", frames=0, res="1920x1080", samples=128):
    args = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "blender_car_studio.py"), "--",
            "--npz", npz, "--source", source, "--out", OUT, "--view", view, "--frames", str(frames),
            "--res", res, "--samples", str(samples)]
    name = os.path.splitext(os.path.basename(npz))[0]
    t = time.time()
    with open(os.path.join(LOG, f"studio_{name}_{source}_{view}_{frames}.log"), "w") as f:
        rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT)
    print(f"{name} {source} {view} frames={frames}: rc {rc}, {time.time() - t:.0f} s", flush=True)


def main():
    os.makedirs(LOG, exist_ok=True)
    mode, target = sys.argv[1], sys.argv[2]
    sources = (sys.argv[3] if len(sys.argv) > 3 else "cfd").split(",")
    if mode == "stills":
        for npz in sorted(glob.glob(os.path.join(target, "*.npz"))):
            for src in sources:
                render(npz, src)
    elif mode == "views":
        for view in ("side", "front", "rear", "top", "low"):
            for src in sources:
                render(target, src, view=view)
    elif mode == "turntable":
        frames = int(sys.argv[4]) if len(sys.argv) > 4 else 180
        for src in sources:
            render(target, src, frames=frames, res="1280x720", samples=48)
    elif mode == "poster":
        for src in sources:
            render(target, src, res="2560x1440", samples=256)
    print("done", flush=True)


if __name__ == "__main__":
    main()
