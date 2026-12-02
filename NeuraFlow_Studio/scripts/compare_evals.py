"""Side by side table of surrogate evaluations (train_app.py::evaluate outputs) and the gates.

    python scripts/compare_evals.py docs/results/evals/eval_v1_best.json \
        docs/results/evals/eval_ft-control-e100_last.json docs/results/evals/eval_ft-wall-e100_last.json
The first file is production; every other file is checked against it with the promotion gates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.evaluation import gates  # noqa: E402

ROWS = [
    ("field mean rel L2 (%)", lambda s: 100 * s["field_mean"]),
    ("velocity x / y (%)", lambda s: f"{100 * s['field_rel_l2']['velocity x']:.2f} / "
                                     f"{100 * s['field_rel_l2']['velocity y']:.2f}"),
    ("pressure / nu_t (%)", lambda s: f"{100 * s['field_rel_l2']['pressure']:.2f} / "
                                      f"{100 * s['field_rel_l2']['turbulent viscosity']:.2f}"),
    ("surface pressure rel L2 (%)", lambda s: 100 * s["surf_p_rel"]),
    ("wall velocity / free stream", lambda s: f"{s['surf_vel_over_freestream']:.1e}"),
    ("Cd R2", lambda s: s["cd"]["r2"]),
    ("Cd median abs error (%)", lambda s: 100 * s["cd"]["median_abs_rel"]),
    ("Cd median signed error (%)", lambda s: 100 * s["cd"]["median_signed_rel"]),
    ("Cd Spearman", lambda s: s["cd"]["spearman"]),
    ("Cd pressure part R2", lambda s: s["cd_pressure"]["r2"]),
    ("Cd viscous part R2", lambda s: s["cd_viscous"]["r2"]),
    ("Cd viscous part median signed error (%)", lambda s: 100 * s["cd_viscous"]["median_signed_rel"]),
    ("Cl R2", lambda s: s["cl"]["r2"]),
    ("Cl Spearman", lambda s: s["cl"]["spearman"]),
    ("L/D Spearman", lambda s: s["ld_spearman"]),
    ("top 5 / 10 / 20 / 50 found", lambda s: " / ".join(f"{100 * s['top_k'][k]:.0f}" for k in ("5", "10", "20", "50"))),
    ("near wall velocity error, d < 1e-4 (%)", lambda s: 100 * (s["near_wall_rel_error_median"]["0-0.0001"] or 0)),
    ("near wall velocity error, 1e-4 to 1e-3 (%)", lambda s: 100 * (s["near_wall_rel_error_median"]["0.0001-0.001"]
                                                                     or 0)),
]


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) and abs(v) < 10 else (f"{v:.2f}" if isinstance(v, float) else str(v))


def main(paths):
    evals = [json.loads(Path(p).read_text()) for p in paths]
    names = [e.get("run", Path(p).stem) + ("" if e.get("run") == "v1" else f" ({e.get('checkpoint')})")
             for e, p in zip(evals, paths)]
    print("| | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for label, f in ROWS:
        print(f"| {label} | " + " | ".join(fmt(f(e)) for e in evals) + " |")
    for n, e in zip(names[1:], evals[1:]):
        g = gates(e, evals[0])
        print(f"\n{n}: {'PASSES' if g['passed'] else 'FAILS'} the benchmark gates against {names[0]}")
        for k, v in g["checks"].items():
            print(f"  {'yes' if v else 'NO '}  {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
