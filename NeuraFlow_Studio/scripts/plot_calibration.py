"""Calibration figure for the results note.

    python scripts/plot_calibration.py --calibrator transolver-noslip-v1.cal-v2 \
        --studies .runlogs/study_a.json,.runlogs/study_b.json --loo .runlogs/active_calibration.json \
        --out docs/results/figures/calibration.png

Left: out of fold drag on the 200 benchmark cases, raw and corrected against CFD. Right: every
verified study design (studies lettered A, B, C in the order given): L/D as screened, as
corrected by the benchmark only calibrator with its 80 percent lower bound, as corrected with
the other verified designs fed back (leave one out), and from CFD.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.calibration import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrator", required=True)
    ap.add_argument("--studies", default="")
    ap.add_argument("--loo", default="")
    ap.add_argument("--out", default=str(ROOT / "docs/results/figures/calibration.png"))
    ap.add_argument("--title", default="Surrogate calibration, 2 October 2026", help="empty for none")
    ap.add_argument("--figsize", default="13,5.4", help="width,height in inches")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every font size")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()
    k = args.scale

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = load(args.calibrator)
    cases = cal.validation["ranking"]["cases"]
    loo = {}
    if args.loo:
        loo = {r["name"]: r for r in json.loads(Path(args.loo).read_text())["rows"]}
    rows = []
    for letter, f in zip("ABCDEFGH", [f for f in args.studies.split(",") if f]):
        d = json.loads(Path(f).read_text())
        for r in sorted(d.get("verifications") or [], key=lambda r: r["trial"]):
            if r.get("verified") and r.get("converged") and r.get("calibrated"):
                rows.append((f"{letter}{r['trial']}", r))

    fig, (a, b) = plt.subplots(1, 2, figsize=tuple(float(v) for v in args.figsize.split(",")),
                           gridspec_kw={"width_ratios": [1, 1.25]})
    plt.rcParams["font.size"] = 10 * k
    t = [c["cd_true"] for c in cases]
    a.scatter(t, [c["cd_pred"] for c in cases], s=14 * k, c="#C9CBD6", label="surrogate")
    a.scatter(t, [c["cd"] for c in cases], s=14 * k, c="#21918C", label="calibrated (out of fold)")
    hi_ok = sum(c["cd_true"] <= c["cd_hi"] for c in cases)
    lo, top = min(t) * 0.8, max(t) * 1.1
    a.plot([lo, top], [lo, top], c="#14123A", lw=1)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("drag coefficient, CFD (200 AirfRANS test cases)", fontsize=10 * k)
    a.set_ylabel("drag coefficient, predicted", fontsize=10 * k)
    a.set_title(f"Benchmark: drag upper bound held, {hi_ok} of {len(cases)}", fontsize=11 * k)
    a.legend(frameon=False, fontsize=9 * k, loc="upper left")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.04, 0.08]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    a.tick_params(which="both", labelsize=9 * k)

    for i, (_, r) in enumerate(rows):
        c, v, p = r["calibrated"], r["verified"], r["predicted"]
        b.plot([i, i], [c["ld_lo"], c["ld"]], c="#21918C", lw=7 * k, alpha=0.22, solid_capstyle="butt",
               label="80% lower bound" if i == 0 else None)
        b.scatter([i], [p["ld"]], marker="x", c="#8A8FA3", s=40 * k, label="surrogate" if i == 0 else None)
        b.scatter([i], [c["ld"]], c="#21918C", s=36 * k, label="calibrated, benchmark only" if i == 0 else None)
        if r.get("name") in loo:
            b.scatter([i], [loo[r["name"]]["ld_loo"]], marker="D", c="#14123A", s=30 * k,
                      label="calibrated with feedback" if i == 0 else None)
        b.scatter([i], [v["ld"]], c="#E0A12B", s=50 * k, edgecolors="#14123A", linewidths=0.6,
                  label="CFD" if i == 0 else None, zorder=3)
    b.set_xticks(range(len(rows)), [x[0] for x in rows], fontsize=9 * k)
    b.tick_params(labelsize=9 * k)
    b.set_xlabel("verified design (study letter and trial number)", fontsize=10 * k)
    b.set_ylabel("lift to drag ratio", fontsize=10 * k)
    held = sum(r["bounds_hold"]["ld_lo"] for _, r in rows if "bounds_hold" in r)
    b.set_title(f"Verified designs: L/D lower bound held, {held} of {len(rows)}", fontsize=11 * k)
    b.legend(frameon=False, fontsize=8.5 * k, loc="lower left", ncol=2)
    b.set_ylim(min(r["calibrated"]["ld_lo"] for _, r in rows) - 18, None)
    if args.title:
        fig.suptitle(args.title, fontsize=12 * k)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
