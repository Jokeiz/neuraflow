"""Compare two field model runs from their evaluation files in .runlogs (train_app.py evaluate and
evaluate_verified) as a markdown table, the way the promotion gates read them.

    python scripts/compare_runs.py ft-wall-e100 ft-deep-mix-e100 [--ckpt-a last] [--ckpt-b last]
"""
import argparse
import json
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / ".runlogs"


def load(kind, run, tag):
    p = LOGS / f"{kind}_{run}_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(v):
    return "" if v is None else f"{100 * v:.1f} %"


def num(v, f="{:.4f}"):
    return "" if v is None else f.format(v)


def rows(run, ckpt):
    t = load("eval", run, ckpt) or {}
    m = load("eval", run, f"{ckpt}_sp32k") or {}
    v = load("verified", run, ckpt) or {}
    vm = load("verified", run, f"{ckpt}_sp32k") or {}

    def g(d, *ks):
        for k in ks:
            d = (d or {}).get(k)
        return d
    return [
        ("Field error, mean relative L2 (200 test meshes)", num(t.get("field_mean"))),
        ("Drag, median error, full mesh", pct(g(t, "cd", "median_abs_rel"))),
        ("Drag, median error, matched surface pass", pct(g(m, "cd", "median_abs_rel"))),
        ("Pressure drag, median error, full mesh", pct(g(t, "cd_pressure", "median_abs_rel"))),
        ("Pressure drag, median error, matched surface pass", pct(g(m, "cd_pressure", "median_abs_rel"))),
        ("Drag R², full mesh", num(g(t, "cd", "r2"), "{:.3f}")),
        ("Drag R², matched surface pass", num(g(m, "cd", "r2"), "{:.3f}")),
        ("Lift, median error, full mesh", pct(g(t, "cl", "median_abs_rel"))),
        ("Lift to drag rank correlation, full mesh", num(t.get("ld_spearman"), "{:.3f}")),
        ("Top 10 overlap, full mesh", num(g(t, "top_k", "10"), "{:.1f}")),
        ("24 verified designs, drag mean error, full mesh", pct(v.get("cd_mean_abs_rel"))),
        ("24 verified designs, drag mean error, matched surface pass", pct(vm.get("cd_mean_abs_rel"))),
        ("24 verified designs, field error", num(v.get("field_mean"))),
        ("Forward pass on a full mesh (ms, T4)", num(t.get("forward_ms_mean"), "{:.0f}")),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ckpt-a", default="last")
    ap.add_argument("--ckpt-b", default="last")
    args = ap.parse_args()
    ra, rb = rows(args.a, args.ckpt_a), rows(args.b, args.ckpt_b)
    print(f"| | {args.a} ({args.ckpt_a}) | {args.b} ({args.ckpt_b}) |")
    print("|---|---|---|")
    for (name, va), (_, vb) in zip(ra, rb):
        print(f"| {name} | {va} | {vb} |")


if __name__ == "__main__":
    main()
