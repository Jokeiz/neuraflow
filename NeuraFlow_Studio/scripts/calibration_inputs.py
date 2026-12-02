"""Calibrator inputs for any field model version, from its two evaluation files.

A calibrator belongs to one model version: it learns how that model's lift and drag differ from
CFD. The fit (neuraflow.surrogate.calibration_fit) takes the benchmark test rows in the Phase 3
format and studies whose verifications carry the model's predictions. This script writes both
from the evaluator's outputs:

    rows    train_app.py::evaluate rows (every node of the 200 test meshes), for example
            docs/results/evals/eval_ft-wall-e100_last_rows.json
    designs train_app.py::evaluate_verified output (the model on our CFD verified designs), for
            example docs/results/evals/verified_ft-wall-e100_last.json

    python scripts/calibration_inputs.py --rows docs/results/evals/eval_ft-wall-e100_last_rows.json \
        --verified docs/results/evals/verified_ft-wall-e100_last.json --tag v2
    python -m modal run services/workers/studio_app.py::fit_calibrator --rows .runlogs/cal_rows_v2.json \
        --extra .runlogs/cal_verified_v2.json --model transolver-noslip-v2 --version 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NU = 1.56e-5      # the benchmark's kinematic viscosity, chord 1 m


def design_of(name: str) -> dict:
    """airFoil2D_SST_<U>_<aoa>_<digits...>: the design a benchmark style case name encodes."""
    parts = name.split("_")
    u, aoa = float(parts[2]), float(parts[3])
    return {"aoa_deg": aoa, "digits": [float(v) for v in parts[4:]], "reynolds": u / NU, "inlet_velocity": u}


def phase3_rows(eval_rows: list[dict]) -> list[dict]:
    return [{"name": r["name"], "reynolds": r["reynolds"], "cl_pred": r["pred"]["cl"], "cd_pred": r["pred"]["cd"],
             "cl_true": r["true"]["cl"], "cd_true": r["true"]["cd"]} for r in eval_rows]


def verified_study(verified: dict, tag: str) -> dict:
    ver = []
    for r in verified["rows"]:
        if r.get("cd_cfd") is None or r.get("cd") is None:
            continue
        ver.append({"name": r["name"], "design": design_of(r["name"]), "converged": True,
                    "predicted": {"cl": r["cl"], "cd": r["cd"]}, "verified": {"cl": r["cl_cfd"], "cd": r["cd_cfd"]},
                    "study": r.get("study")})
    return {"spec": {"name": f"verified_designs_{tag}"}, "verifications": ver}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--verified", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default=".runlogs")
    a = ap.parse_args()
    rows = phase3_rows(json.loads(Path(a.rows).read_text()))
    study = verified_study(json.loads(Path(a.verified).read_text()), a.tag)
    out = Path(a.outdir)
    out.mkdir(exist_ok=True)
    (out / f"cal_rows_{a.tag}.json").write_text(json.dumps(rows))
    (out / f"cal_verified_{a.tag}.json").write_text(json.dumps(study, indent=1))
    print(f"{len(rows)} benchmark rows, {len(study['verifications'])} verified designs -> {out}")


if __name__ == "__main__":
    main()
