"""Speed at matched accuracy for field model version 4 (16 November 2026), by the same rule as speed_v3.py:
how long OpenFOAM must run before its drag stays as close to its converged value as the model's answer is,
design by design, over the CFD verifications that kept their convergence history. v4 screens in one pass over
the whole mesh, so its answer is the one pass evaluation; v2 and v3 are repeated from their matched pass
evaluations for comparison.

    python scripts/speed_v4.py

Writes docs/results/evals/speed_matched_accuracy_v4.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_speed_accuracy import FIELD_GPU_S, FIELD_MESH_S, RES, envelope, stats  # noqa: E402
from speed_v3 import rows_for  # noqa: E402


def main():
    conv = json.loads((RES / "evals" / "cfd_convergence.json").read_text())
    cases = {(c["study"], c["case"]): c for c in conv["cases"] if c["curve"]["it"][0] <= 1}
    env = {k: envelope(c["curve"], c["cd_final"]) for k, c in cases.items()}
    t_field = FIELD_MESH_S + FIELD_GPU_S
    out = {}
    for key, f in (("field_model_v2", "verified24_ft-wall-e100_last_sp32k.json"),
                   ("field_model_v3", "verified_ft-mix-e100_last_sp32k.json"),
                   ("field_model_v4", "verified_ft-mix-e200_last.json")):
        rows = rows_for(RES / "evals" / f, env, t_field)
        out[key] = dict(source=f, seconds_per_design=t_field, error=stats([r["error"] for r in rows]),
                        cfd_seconds_to_match=stats([r["cfd_seconds"] for r in rows]),
                        speedup=stats([r["speedup"] for r in rows]), rows=rows)
        o = out[key]
        print(key, "| error mean", f"{100 * o['error']['mean']:.2f}%", "| CFD to match, median",
              f"{o['cfd_seconds_to_match']['median'] / 60:.1f} min", "| speed up median",
              f"{o['speedup']['median']:,.1f}", "range", f"{o['speedup']['min']:,.1f} to {o['speedup']['max']:,.1f}",
              "| n", o["error"]["n"])
    (RES / "evals" / "speed_matched_accuracy_v4.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
