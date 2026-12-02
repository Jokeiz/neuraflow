"""DrivAerNet++ parametric drag model, version 2, fitted on Modal CPUs.

The data (CC BY-NC 4.0, research and teaching only) is read from a local copy of the public
GitHub repository files and sent with the call; nothing is stored in the cloud.

    python -m modal run services/workers/cars_app.py::parametric_v2 --data .runlogs/drivaernet
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" if len(HERE.parents) > 1 else Path("/root/src")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy<2", "pandas<2.3", "scikit-learn==1.5.2", "scipy<1.14")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir(str(SRC / "neuraflow"), remote_path="/root/src/neuraflow")
)
app = modal.App("neuraflow-cars")
FILES = ("ParametricModels/DrivAerNet_ParametricData.csv", "train_val_test_splits/train_design_ids.txt",
         "train_val_test_splits/val_design_ids.txt", "train_val_test_splits/test_design_ids.txt")


@app.function(image=image, cpu=8.0, memory=8192, timeout=2 * 3600)
def parametric_v2_job(files: dict) -> dict:
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    from neuraflow.cars import parametric, parametric_v2

    root = Path("/tmp/drivaernet")
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    t0 = time.time()
    df, features = parametric.load(root)
    res, _ = parametric_v2.run(df, features, log=lambda s: print(f"[{time.time() - t0:6.0f} s] {s}", flush=True))
    res["minutes"] = (time.time() - t0) / 60
    res["features"] = features
    return res


@app.local_entrypoint()
def parametric_v2(data: str = ".runlogs/drivaernet", out: str = "docs/results/drivaer_parametric_v2.json"):
    files = {rel: (Path(data) / rel).read_bytes() for rel in FILES}
    res = parametric_v2_job.remote(files)
    Path(out).write_text(json.dumps(res, indent=1))
    t = res["test"]
    print(json.dumps({"val": res["val"], "weights": res["blend_weights"], "test_blend": t["blend"],
                      "test_stage_a": t["stage_a_reference"]}, indent=1))
