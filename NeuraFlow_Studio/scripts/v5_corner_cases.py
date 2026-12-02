"""Field model v5: the new CFD cases for the corner where v4 is weak (study G: high camber placed far forward,
at the highest speed tested).

In AirfRANS, four digit sections with camber 5 to 7 percent at 15 to 30 percent of the chord, 12 to 16 percent
thick, at Reynolds 5 to 6 million and 0 to 10 degrees are one training case and one test case out of 1,000. This
script places 32 training cases and 8 held out test cases there with Latin hypercube designs (scipy.stats.qmc,
fixed seeds): a core box around G's four verified designs and a wider box around it. G's four verified designs
(already solved) are a further test set. Names follow AirfRANS (airFoil2D_SST_<speed>_<aoa>_<m>_<p>_<xx>), speed
from the Reynolds number with the benchmark's viscosity at 298.15 K, everything rounded to 3 decimals as the
benchmark does.

    python scripts/v5_corner_cases.py            # writes docs/results/v5_corner_cases.json and prints the commands

Nothing here runs on Modal. The CFD is started on or after 1 December (scripts/v5_run.ps1).
"""
import json
import os
import sys

import numpy as np
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from neuraflow.physics import kinematic_viscosity  # noqa: E402

KEYS = ("m", "p", "xx", "aoa", "re")
CORE = {"m": (5.2, 6.4), "p": (1.8, 2.7), "xx": (12.5, 15.0), "aoa": (2.5, 7.5), "re": (5.5e6, 6.0e6)}
WIDE = {"m": (4.5, 7.0), "p": (1.5, 3.2), "xx": (11.0, 16.0), "aoa": (-1.0, 10.0), "re": (4.5e6, 6.0e6)}
G_VERIFIED = ["airFoil2D_SST_92.989_4.412_5.948_2.379_13.853", "airFoil2D_SST_92.989_4.684_5.429_2.089_14.908",
              "airFoil2D_SST_92.989_5.504_5.969_2.171_13.011", "airFoil2D_SST_92.989_5.626_5.844_2.424_13.692"]
NU = kinematic_viscosity(298.15)


def draw(box, n, seed):
    s = qmc.LatinHypercube(d=len(KEYS), optimization="random-cd", seed=seed).random(n)
    lo = np.array([box[k][0] for k in KEYS])
    hi = np.array([box[k][1] for k in KEYS])
    return lo + s * (hi - lo)


def name_of(row):
    m, p, xx, aoa, re = row
    speed = round(re * NU, 3)
    return f"airFoil2D_SST_{speed}_{round(aoa, 3)}_{round(m, 3)}_{round(p, 3)}_{round(xx, 3)}"


def params_of(name):
    parts = name.split("_")
    speed, aoa, m, p, xx = (float(v) for v in parts[2:7])
    return np.array([m, p, xx, aoa, speed / NU])


def scaled(x):
    lo = np.array([WIDE[k][0] for k in KEYS])
    hi = np.array([WIDE[k][1] for k in KEYS])
    return (x - lo) / (hi - lo)


def nearest(a, b):
    """Distance of each row of a to its nearest row of b, in the wide box scaled to the unit cube."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    d = np.linalg.norm(scaled(a)[:, None, :] - scaled(b)[None, :, :], axis=2)
    return d.min(1)


def main():
    train = np.concatenate([draw(CORE, 18, 501), draw(WIDE, 14, 502)])
    test = np.concatenate([draw(CORE, 4, 601), draw(WIDE, 4, 602)])
    tr_names, te_names = [name_of(r) for r in train], [name_of(r) for r in test]
    assert len(set(tr_names + te_names)) == 40

    truth = json.load(open(os.path.join(ROOT, "docs", "results", "evals", "airfrans_truth.json")))["rows"]
    af4 = [r for r in truth if len(r["naca"]) == 3]
    af_train = np.array([[*r["naca"], r["aoa_deg"], r["inlet_velocity"] / NU] for r in af4
                         if "full_train" in r["splits"]])
    g = np.array([params_of(n) for n in G_VERIFIED])
    tr_p = np.array([params_of(n) for n in tr_names])
    te_p = np.array([params_of(n) for n in te_names])

    def in_box(x, box):
        return np.all([(x[:, i] >= box[k][0] - 1e-9) & (x[:, i] <= box[k][1] + 1e-9) for i, k in enumerate(KEYS)], 0)

    cover = {
        "airfrans_train_cases_in_wide_box": int(in_box(af_train, WIDE).sum()),
        "airfrans_train_cases_in_core_box": int(in_box(af_train, CORE).sum()),
        "g_verified_nearest_airfrans_train": [round(float(v), 3) for v in nearest(g, af_train)],
        "g_verified_nearest_after_v5": [round(float(v), 3) for v in nearest(g, np.concatenate([af_train, tr_p]))],
        "test_nearest_airfrans_train": [round(float(v), 3) for v in nearest(te_p, af_train)],
        "test_nearest_after_v5": [round(float(v), 3) for v in nearest(te_p, np.concatenate([af_train, tr_p]))],
    }
    out = {"note": "Field model v5 corner cases (written 27 Nov 2026; CFD not before 1 Dec 2026)",
           "boxes": {"core": CORE, "wide": WIDE}, "viscosity_298K": NU,
           "design": "scipy.stats.qmc.LatinHypercube(optimization='random-cd'); train core 18 (seed 501), "
                     "train wide 14 (502); test core 4 (601), test wide 4 (602)",
           "train": tr_names, "test": te_names, "test_g_verified": G_VERIFIED, "coverage": cover,
           "cost_estimate_usd": {"cfd_per_case": [0.40, 0.45], "cfd_40_cases": [16.0, 18.0],
                                 "training_and_evaluation": [2.0, 4.0], "budget": 25.0}}
    dst = os.path.join(ROOT, "docs", "results", "v5_corner_cases.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(cover, indent=1))
    print("train:", ",".join(tr_names))
    print("test:", ",".join(te_names))
    print("wrote", dst)


if __name__ == "__main__":
    main()
