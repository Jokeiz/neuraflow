"""Fit the surrogate calibrator on this machine (needs scikit-learn).

    python scripts/fit_calibrator.py
    python scripts/fit_calibrator.py --extra .runlogs/study_a.json,.runlogs/study_b.json --version 2

The same fit runs as a cloud job without a local scikit-learn:

    modal run services/workers/studio_app.py::fit_calibrator --extra ... --version 2

See neuraflow.surrogate.calibration_fit for what is fitted and validated.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.calibration import ARTEFACTS  # noqa: E402
from neuraflow.surrogate.calibration_fit import CLIP_CD, build, load_inputs, summary  # noqa: E402

DEFAULT_ROWS = ROOT.parent / "5_Figures/Phase3_Figures/airfrans_noslip_eval_rows.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(DEFAULT_ROWS))
    ap.add_argument("--extra", default="", help="comma separated study JSON files whose verifications join")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--model", default="transolver-noslip-v1")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--no-groups", action="store_true", help="one conformal quantile pair for all designs")
    ap.add_argument("--features", choices=("basic", "shape"), default="shape")
    ap.add_argument("--clip-cd", type=float, default=CLIP_CD, help="0 fits the drag mean to raw residuals")
    ap.add_argument("--name", default="", help="artefact name, default <model>.cal-v<version>")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows, studies = load_inputs(Path(args.rows), [Path(f) for f in args.extra.split(",") if f])
    name = args.name or f"{args.model}.cal-v{args.version}"
    cal = build(rows, studies, name=name, model=args.model, alpha=args.alpha, repeats=args.repeats,
                groups=not args.no_groups, features=args.features, clip_cd=args.clip_cd or None,
                n_jobs=args.jobs, rows_label=Path(args.rows).name)
    ARTEFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTEFACTS / f"{name}.json"
    cal.save(out)
    print(summary(cal))
    print(f"wrote {out} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
