"""Speed at matched accuracy for field model version 5 (in production since 1 December 2026), by the rule of
speed_v3.py: how long OpenFOAM must run before its drag stays as close to its converged value as the model's
answer is, design by design, over the CFD verifications that kept their convergence history.

Version 5 is scored on the same designs as version 4 in speed_matched_accuracy_v4.json, so the two compare
design for design; the designs verified after 16 November are reported separately when they have a history.

    python scripts/speed_v5.py

Writes docs/results/evals/speed_matched_accuracy_v5.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_speed_accuracy import FIELD_GPU_S, FIELD_MESH_S, RES, envelope, stats  # noqa: E402
from speed_v3 import rows_for  # noqa: E402


def _summary(rows, source, t_field):
    return dict(source=source, seconds_per_design=t_field, error=stats([r["error"] for r in rows]),
                cfd_seconds_to_match=stats([r["cfd_seconds"] for r in rows]),
                speedup=stats([r["speedup"] for r in rows]), rows=rows)


def main():
    conv = json.loads((RES / "evals" / "cfd_convergence.json").read_text())
    cases = {(c["study"], c["case"]): c for c in conv["cases"] if c["curve"]["it"][0] <= 1}
    env = {k: envelope(c["curve"], c["cd_final"]) for k, c in cases.items()}
    t_field = FIELD_MESH_S + FIELD_GPU_S
    v4 = json.loads((RES / "evals" / "speed_matched_accuracy_v4.json").read_text())["field_model_v4"]
    same = {(r["study"], r["name"]) for r in v4["rows"]}
    src = "verified_ft-v5-corner-e40_last.json"
    rows = rows_for(RES / "evals" / src, env, t_field)
    out = {"field_model_v5": _summary([r for r in rows if (r["study"], r["name"]) in same], src, t_field),
           "field_model_v4": {k: v4[k] for k in ("source", "seconds_per_design", "error", "cfd_seconds_to_match",
                                                 "speedup")}}
    later = [r for r in rows if (r["study"], r["name"]) not in same]
    if later:
        out["field_model_v5_later_designs"] = _summary(later, src, t_field)
    for key, o in out.items():
        print(key, "| error mean", f"{100 * o['error']['mean']:.2f}%", "| CFD to match, median",
              f"{o['cfd_seconds_to_match']['median'] / 60:.1f} min", "| speed up median",
              f"{o['speedup']['median']:,.1f}", "range", f"{o['speedup']['min']:,.1f} to {o['speedup']['max']:,.1f}",
              "| n", o["error"]["n"])
    (RES / "evals" / "speed_matched_accuracy_v5.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
