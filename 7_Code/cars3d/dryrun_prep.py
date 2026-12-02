"""Run the Kaggle preprocessing notebook locally on the synthetic fixture, unchanged except that /kaggle is
mapped to a temporary folder, and refresh fixture/input/prep with its output (used by modal_nbtest.py).

    python 7_Code/cars3d/dryrun_prep.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(ROOT, "4_Notebooks", "DrivAerNet_Prep.ipynb")
FIX = os.path.join(HERE, "fixture", "input")


def main():
    base = tempfile.mkdtemp(prefix="kaggle_")
    shutil.copytree(os.path.join(FIX, "raw"), os.path.join(base, "input", "raw"))
    os.makedirs(os.path.join(base, "working"), exist_ok=True)
    os.environ.setdefault("NF_KEEP", "2000")
    os.environ.setdefault("NF_WORKERS", "2")
    nb = json.load(open(NB, encoding="utf-8"))
    g = {"__name__": "__main__"}
    import __main__
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]).replace("/kaggle/", base + "/")
        print(f"--- cell {i}", flush=True)
        exec(compile(src, f"cell{i}", "exec"), __main__.__dict__)   # Pool workers find the functions here
    out = os.path.join(base, "working", "cars3d")
    meta = json.load(open(os.path.join(out, "meta.json")))
    print("records", len(meta["records"]), "render", meta["render"])
    dst = os.path.join(FIX, "prep", "cars3d")
    if "--keep" not in sys.argv:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(out, dst)
        print("refreshed", dst)
    shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
