"""Fit the coefficient emulator and write it as a versioned artefact.

    python scripts/fit_emulator.py --truth docs/results/evals/airfrans_truth.json --name airfrans-emulator-v1 \
        --studies docs/results/studies/maxLD_Re3e6_t12_cl05.json,<more study results, comma separated>

The truth table comes from the Modal volume:
    python -m modal run services/workers/train_app.py::fetch --path truth/coefficients.json \
        --out docs/results/evals/airfrans_truth.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.emulator import ARTEFACTS  # noqa: E402
from neuraflow.surrogate.emulator_fit import build, load_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="docs/results/evals/airfrans_truth.json")
    ap.add_argument("--studies", default="")
    ap.add_argument("--name", default="airfrans-emulator-v3")
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args()
    truth, studies = load_inputs(Path(a.truth), [Path(p) for p in a.studies.split(",") if p])
    emu = build(truth, studies, a.name, a.alpha, a.restarts)
    out = ARTEFACTS / f"{a.name}.json"
    emu.save(out)
    print(json.dumps(emu.validation, indent=1))
    print("conformal multipliers:", emu.q)
    print("wrote", out)


if __name__ == "__main__":
    main()
