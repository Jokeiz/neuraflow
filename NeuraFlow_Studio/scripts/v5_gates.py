"""Field model v5 against v4: the promotion rule of docs/results/2026-11-27_field_model_v5_plan.md.

    python scripts/v5_gates.py

v5 replaces v4 only if (1) it passes the benchmark gates against v4 on the 200 test meshes (fields within 0.2
points, lift and drag rank no worse, wall velocity zero), (2) its drag error on the verified designs is no worse,
on the same designs, and (3) its drag error on the 8 held out corner cases is lower. Study G's four verified
designs are reported as well. Writes docs/results/evals/v5_gates.json and prints a table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuraflow.surrogate.evaluation import gates  # noqa: E402

E = ROOT / "docs" / "results" / "evals"
V4, V5 = "ft-mix-e200", "ft-v5-corner-e40"


def load(name):
    return json.loads((E / name).read_text())


def drag_errors(rows, names=None):
    out = {}
    for r in rows:
        if names is None or r["name"] in names:
            out[r["name"]] = r["cd"] / r["cd_cfd"] - 1.0
    return out


def summary(err: dict) -> dict:
    v = list(err.values())
    if not v:
        return {"n": 0}
    a = sorted(abs(x) for x in v)
    return {"n": len(v), "mean_abs": sum(a) / len(a), "median_abs": a[len(a) // 2] if len(a) % 2 else
            (a[len(a) // 2 - 1] + a[len(a) // 2]) / 2, "mean_signed": sum(v) / len(v), "max_abs": a[-1]}


def main():
    ev4, ev5 = load(f"eval_{V4}_last.json"), load(f"eval_{V5}_last.json")
    bench = gates(ev5, ev4)

    ver4, ver5 = load(f"verified_{V4}_last.json"), load(f"verified_{V5}_last.json")
    common = sorted(set(r["name"] for r in ver4["rows"]) & set(r["name"] for r in ver5["rows"]))
    d4, d5 = summary(drag_errors(ver4["rows"], set(common))), summary(drag_errors(ver5["rows"], set(common)))

    cor4, cor5 = load(f"verified_corner_{V4}_last.json"), load(f"verified_corner_{V5}_last.json")
    c4, c5 = drag_errors(cor4["rows"]), drag_errors(cor5["rows"])
    cn = sorted(set(c4) & set(c5))
    s4, s5 = summary({k: c4[k] for k in cn}), summary({k: c5[k] for k in cn})

    g_names = set(json.loads((ROOT / "docs" / "results" / "v5_corner_cases.json").read_text())["test_g_verified"])
    g4, g5 = drag_errors(ver4["rows"], g_names), drag_errors(ver5["rows"], g_names)

    checks = {
        "benchmark gates against v4 (fields, lift rank, drag rank, wall velocity)": bench["passed"],
        "drag on the verified designs no worse (same designs)": d5.get("mean_abs", 9) <= d4.get("mean_abs", 0),
        "lower drag error on the held out corner cases": s5.get("mean_abs", 9) < s4.get("mean_abs", 0),
    }
    out = {
        "v4": V4, "v5": V5, "benchmark_checks": bench["checks"],
        "benchmark": {k: {"v4": ev4.get(k) if not isinstance(ev4.get(k), dict) else ev4[k],
                          "v5": ev5.get(k) if not isinstance(ev5.get(k), dict) else ev5[k]}
                      for k in ("field_mean", "surf_vel_over_freestream", "cd", "cl")},
        "verified": {"n_common": len(common), "v4": d4, "v5": d5},
        "corner": {"names": cn, "v4": s4, "v5": s5, "per_case": {k: {"v4": c4[k], "v5": c5[k]} for k in cn}},
        "study_G": {"v4": summary(g4), "v5": summary(g5), "per_case": {k: {"v4": g4.get(k), "v5": g5.get(k)}
                                                                        for k in sorted(g_names)}},
        "checks": checks, "promote": all(checks.values()),
    }
    (E / "v5_gates.json").write_text(json.dumps(out, indent=1))

    pct = lambda x: f"{100 * x:6.2f} %"  # noqa: E731
    print(f"benchmark (200 test meshes): field mean {pct(ev4['field_mean'])} -> {pct(ev5['field_mean'])}, "
          f"drag rank {ev4['cd']['spearman']:.4f} -> {ev5['cd']['spearman']:.4f}, "
          f"lift rank {ev4['cl']['spearman']:.4f} -> {ev5['cl']['spearman']:.4f}, "
          f"wall velocity {ev5['surf_vel_over_freestream']:.1e}")
    for k, v in bench["checks"].items():
        print(f"   {'pass' if v else 'FAIL'}  {k}")
    print(f"verified designs ({len(common)} in common): drag mean abs error "
          f"{pct(d4['mean_abs'])} -> {pct(d5['mean_abs'])}")
    print(f"held out corner cases ({len(cn)}): drag mean abs error {pct(s4['mean_abs'])} -> {pct(s5['mean_abs'])}, "
          f"mean signed {pct(s4['mean_signed'])} -> {pct(s5['mean_signed'])}")
    gs4, gs5 = summary(g4), summary(g5)
    if gs4.get("n"):
        print(f"study G ({gs4['n']}): drag mean signed error {pct(gs4['mean_signed'])} -> {pct(gs5['mean_signed'])}, "
              f"mean abs {pct(gs4['mean_abs'])} -> {pct(gs5['mean_abs'])}")
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print("decision:", "promote v5" if out["promote"] else "keep v4")


if __name__ == "__main__":
    main()
