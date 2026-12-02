"""Score the deployed heat and wave networks on the Lab check 2 test fields, the same fields the retrained networks
are scored on in the Kaggle notebook. "Deployed" means the June 2026 files the page used until the retrained ones
replaced them; they are kept in 6_Models/lab_networks_old_2026-06 (fno_heat.onnx, fno_wave.onnx).

    python 7_Code/lab_validation/lab_check2_old_networks.py [heat.onnx wave.onnx] [--tag name]

Writes NeuraFlow_Studio/docs/results/evals/lab_check2_<tag>.json (tag "deployed" by default).
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab_check2_fields as L  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))


def onnx_predict(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def predict(fields):
        return np.stack([sess.run(None, {name: f[None, None].astype(np.float32)})[0][0, 0] for f in fields])
    return predict


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag = "deployed"
    if "--tag" in sys.argv:
        tag = sys.argv[sys.argv.index("--tag") + 1]
        args = [a for a in args if a != tag]
    old = os.path.join(ROOT, "6_Models", "lab_networks_old_2026-06")
    paths = {"heat": args[0] if len(args) > 0 else os.path.join(old, "fno_heat.onnx"),
             "wave": args[1] if len(args) > 1 else os.path.join(old, "fno_wave.onnx")}
    sets, names = L.test_sets()
    out = {"networks": paths, "test_checksum": L.checksum(sets), "n_per_family": int(len(next(iter(sets.values()))))}
    for eq, p in paths.items():
        out[eq] = L.score_all(eq, onnx_predict(p), sets, names)
    dst = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals", f"lab_check2_{tag}.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("test checksum", out["test_checksum"])
    for eq in ("heat", "wave"):
        print(f"\n{eq}: mean error against the solver, the true change over the horizon, skill")
        for fam, r in out[eq].items():
            print(f"  {fam:38s} net {r['net_vs_solver_mean'] * 100:8.2f} %   change {r['change_mean'] * 100:6.2f} %"
                  f"   skill {r['skill']:+.2f}")
    print("wrote", dst)


if __name__ == "__main__":
    main()
