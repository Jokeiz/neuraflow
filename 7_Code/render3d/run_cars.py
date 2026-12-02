"""Render the DrivAerNet++ test cars with Blender in the background (Windows), one Blender process per image.

    python 7_Code/render3d/run_cars.py stills [npz folder]          # every car: CFD, model, difference (hero)
                                                                    # plus side, top and rear views of the first
    python 7_Code/render3d/run_cars.py turntable [npz folder] 180   # turntable frames, CFD and model, first car

The npz folder defaults to 7_Code/cars3d/results/render (the render cars of the Kaggle training run).
Images go to 5_Figures/Renders3D/cars.
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
OUT = os.path.join(ROOT, "5_Figures", "Renders3D", "cars")
LOG = os.path.join(HERE, "logs")


def render(npz, source, view="hero", frames=0, res="1600x900", samples=48, out=OUT):
    args = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "blender_car.py"), "--",
            "--npz", npz, "--source", source, "--out", out if frames == 0 else os.path.join(out, "frames"),
            "--res", res, "--samples", str(samples), "--view", view, "--frames", str(frames)]
    t = time.time()
    name = os.path.splitext(os.path.basename(npz))[0]
    with open(os.path.join(LOG, f"car_{name}_{source}_{view}_{frames}.log"), "w") as f:
        rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT)
    print(f"car {name} {source} {view} frames={frames}: rc {rc}, {time.time() - t:.0f} s", flush=True)


def main():
    os.makedirs(LOG, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "stills"
    folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "7_Code", "cars3d", "results", "render")
    cars = sorted(glob.glob(os.path.join(folder, "*.npz")))
    out = os.environ.get("NF_CAR_OUT", OUT)
    if not cars:
        print("no npz files in", folder)
        return
    if mode == "stills":
        for i, npz in enumerate(cars):
            for src in ("cfd", "ai", "err"):
                render(npz, src, out=out)
            if i == 0:
                for view in ("side", "top", "rear"):
                    for src in ("cfd", "ai"):
                        render(npz, src, view=view, out=out)
    elif mode == "turntable":
        frames = int(sys.argv[3]) if len(sys.argv) > 3 else 180
        for src in ("cfd", "ai"):
            render(cars[0], src, frames=frames, res="1280x720", samples=32, out=out)
    print("done")


if __name__ == "__main__":
    main()
