"""Speed at matched accuracy for field model version 3 (14 November 2026), by the rule of
plot_speed_accuracy.py: how long OpenFOAM must run before its drag stays as close to its converged value as
the model's answer is, design by design, over the same CFD verifications. The emulator is not timed again,
so its numbers in speed_matched_accuracy.json stay as they were.

    python scripts/speed_v3.py

Writes docs/results/evals/speed_matched_accuracy_v3.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_speed_accuracy import FIELD_GPU_S, FIELD_MESH_S, RES, envelope, stats, time_to  # noqa: E402


def rows_for(path, env, t_field):
    out = []
    for r in json.loads(path.read_text())["rows"]:
        k = (r["study"], r["name"])
        if k in env:
            e = abs(r["cd"] / r["cd_cfd"] - 1)
            tc = time_to(*env[k], e)
            out.append(dict(study=r["study"], name=r["name"], error=e, cfd_seconds=tc, speedup=tc / t_field))
    return out


def main():
    conv = json.loads((RES / "evals" / "cfd_convergence.json").read_text())
    cases = {(c["study"], c["case"]): c for c in conv["cases"] if c["curve"]["it"][0] <= 1}
    env = {k: envelope(c["curve"], c["cd_final"]) for k, c in cases.items()}
    t_field = FIELD_MESH_S + FIELD_GPU_S
    out = {}
    for key, f in (("field_model_v2", "verified24_ft-wall-e100_last_sp32k.json"),
                   ("field_model_v3", "verified_ft-mix-e100_last_sp32k.json")):
        rows = rows_for(RES / "evals" / f, env, t_field)
        out[key] = dict(source=f, seconds_per_design=t_field, error=stats([r["error"] for r in rows]),
                        cfd_seconds_to_match=stats([r["cfd_seconds"] for r in rows]),
                        speedup=stats([r["speedup"] for r in rows]), rows=rows)
        o = out[key]
        print(key, "| error mean", f"{100 * o['error']['mean']:.2f}%", "| CFD to match, median",
              f"{o['cfd_seconds_to_match']['median'] / 60:.1f} min", "| speed up median",
              f"{o['speedup']['median']:,.1f}", "range", f"{o['speedup']['min']:,.1f} to {o['speedup']['max']:,.1f}",
              "| n", o["error"]["n"])
    (RES / "evals" / "speed_matched_accuracy_v3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
