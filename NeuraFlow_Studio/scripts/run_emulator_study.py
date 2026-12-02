"""Run a design study with the coefficient emulator as the screening model.

The study runner is the same one the Studio uses on Modal; only the evaluator changes, so a
study of a thousand designs runs on a laptop in about a minute and costs nothing. The shortlist
then goes to CFD exactly as before:

    python scripts/run_emulator_study.py --spec examples/study_min_cd_cl09_chance.json --evaluations 1000
    python -m modal run services/workers/studio_app.py::verify_trials \
        --study-json .runlogs/study_<name>.json --trials 12,40
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.optimize.study import StudyRunner, StudySpec  # noqa: E402
from neuraflow.surrogate.emulator import EmulatorBounds, EmulatorScreening, load  # noqa: E402


def random_search(emu, spec: StudySpec, n: int, seed: int = 0):
    """Brute force check of how close the optimiser got: the emulator's best of n random designs."""
    from neuraflow.optimize.study import parameter_ranges, params_to_design
    rng = np.random.default_rng(seed)
    ranges = parameter_ranges(spec.space)
    best = None
    for _ in range(n):
        params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in ranges.items()}
        d = params_to_design(spec.space, params)
        if d.section.max_thickness() < next((c.bound for c in spec.space.constraints
                                             if c.quantity == "thickness" and c.kind == "min"), 0.0):
            continue
        p = emu.predict(list(d.section.digits), d.flow.aoa_deg, d.flow.reynolds)
        ok = all(p[f"{c.quantity}_lo"] >= c.bound if c.kind == "min" else p[f"{c.quantity}_hi"] <= c.bound
                 for c in spec.space.constraints if c.quantity != "thickness")
        if not ok or not p["in_range"]:
            continue
        key = {"max_ld": p["ld"], "max_cl": p["cl"], "min_cd": -p["cd"]}[spec.objective]
        if best is None or key > best[0]:
            best = (key, d.section.label(), d.flow.aoa_deg, p)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--emulator", default="airfrans-emulator-v3")
    ap.add_argument("--evaluations", type=int, default=1000)
    ap.add_argument("--shortlist", type=int, default=5)
    ap.add_argument("--random-check", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    emu = load(a.emulator)
    s = json.loads(Path(a.spec).read_text())
    s["name"] = s["name"].replace("_chance", "").replace("_calibrated", "") + "_emulator"
    s.update(robust="calibrated", calibrator=emu.name, max_evaluations=a.evaluations, n_initial=64, batch_size=16,
             patience_batches=a.evaluations, shortlist_size=a.shortlist, diversity=0.05, require_mesh_ok=False)
    spec = StudySpec.from_dict(s)
    t0 = time.perf_counter()
    res = StudyRunner(spec, EmulatorScreening(emu), calibrator=EmulatorBounds(emu)).run()
    d = res.to_dict()
    d["screening_model"] = emu.name
    d["cost_usd"] = 0.0
    out = Path(a.out or f".runlogs/study_{spec.name}.json")
    out.write_text(json.dumps(d, indent=1, default=float))
    by = {t["number"]: t for t in d["trials"]}
    print(f"{spec.name}: {len(d['trials'])} designs in {time.perf_counter() - t0:.0f} s; {d['stopped_because']}")
    for n in d["shortlist"]:
        t, u = by[n], by[n]["uq"]
        print(f"  trial {n:>4}  {t['design']['label']:<26} aoa {t['design']['aoa_deg']:6.3f}  Cl {u['cl']:.4f} "
              f"(>= {u['cl_lo']:.4f})  Cd {u['cd']:.5f} (<= {u['cd_hi']:.5f})  L/D {u['ld']:.2f} (>= {u['ld_lo']:.2f})")
    if a.random_check:
        b = random_search(emu, spec, a.random_check)
        if b:
            p = b[3]
            print(f"  random search best of {a.random_check}: {b[1]} aoa {b[2]:.3f}  Cl {p['cl']:.4f}  "
                  f"Cd {p['cd']:.5f}  L/D {p['ld']:.2f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
