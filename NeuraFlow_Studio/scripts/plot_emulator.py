"""Figure: drag from the field surrogate against drag from the coefficient emulator.

Left: the 200 AirfRANS test cases (emulator fitted on the 800 training cases only).
Right: our 14 CFD verified designs, studies lettered in the order given (emulator fitted on the
1000 benchmark cases only), drag error
of the field surrogate as screened, of the calibrated surrogate, and of the emulator.

    python scripts/plot_emulator.py --truth docs/results/evals/airfrans_truth.json \
        --rows docs/results/evals/eval_v1_best_rows.json --studies a.json,b.json,c.json \
        --out docs/results/figures/emulator.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.emulator_fit import fit, truth_cases, verified_cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="docs/results/evals/airfrans_truth.json")
    ap.add_argument("--rows", default="docs/results/evals/eval_v1_best_rows.json")
    ap.add_argument("--studies", default="")
    ap.add_argument("--cache", default="docs/results/evals/emulator_plot_cache.json")
    ap.add_argument("--out", default="docs/results/figures/emulator.png")
    ap.add_argument("--figsize", default="7.4,3.4")
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    k = a.scale
    truth = json.loads(Path(a.truth).read_text())
    rows = {r["name"]: r for r in json.loads(Path(a.rows).read_text())}
    studies = [json.loads(Path(p).read_text()) for p in a.studies.split(",") if p]
    cache = Path(a.cache)
    if cache.exists():
        c = json.loads(cache.read_text())
    else:
        te = truth_cases(truth, "full_test")
        emu = fit(truth_cases(truth, "full_train"), "split", restarts=0)
        test = [{"name": t["name"], "cd": t["cd"],
                 "cd_emu": emu.predict(t["digits"], t["aoa_deg"], t["reynolds"])["cd"],
                 "cd_field": rows[t["name"]]["pred"]["cd"]} for t in te]
        bench = fit(truth_cases(truth), "benchmark", restarts=0)
        ver = []
        for letter, s in zip("ABCDEFGH", studies):
            by = {v["trial"]: v for v in s.get("verifications") or []}
            for vc in verified_cases(s):
                trial = int(vc["source"].split()[-1])
                v = by[trial]
                ver.append({"label": f"study {letter}, trial {trial}", "cd": vc["cd"],
                            "cd_emu": bench.predict(vc["digits"], vc["aoa_deg"], vc["reynolds"])["cd"],
                            "cd_field": v["predicted"]["cd"], "cd_cal": (v.get("calibrated") or {}).get("cd")})
        c = {"test": test, "verified": ver}
        cache.write_text(json.dumps(c, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=tuple(float(v) for v in a.figsize.split(",")),
                               gridspec_kw={"width_ratios": [1, 1.15]})
    t = np.array([x["cd"] for x in c["test"]])
    f = np.array([x["cd_field"] for x in c["test"]])
    e = np.array([x["cd_emu"] for x in c["test"]])
    r2 = lambda p: 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    ax_l.scatter(t, f, s=10 * k, c="#C9CBD6", label=f"field surrogate, R² {r2(f):.2f}")
    ax_l.scatter(t, e, s=10 * k, c="#21918C", label=f"emulator, R² {r2(e):.2f}")
    lo, hi = t.min() * 0.8, max(t.max(), f.max()) * 1.15
    ax_l.plot([lo, hi], [lo, hi], c="#14123A", lw=0.8)
    ax_l.set_xscale("log")
    ax_l.set_yscale("log")
    for axis in (ax_l.xaxis, ax_l.yaxis):
        axis.set_major_locator(FixedLocator([0.01, 0.02, 0.04]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax_l.tick_params(which="both", labelsize=8 * k)
    ax_l.set_xlabel("drag coefficient, CFD", fontsize=9 * k)
    ax_l.set_ylabel("drag coefficient, predicted", fontsize=9 * k)
    ax_l.set_title("200 benchmark test cases", fontsize=10 * k)
    ax_l.legend(frameon=False, fontsize=8 * k, loc="upper left")

    v = c["verified"]
    y = np.arange(len(v))
    pct = lambda key: [100 * (x[key] - x["cd"]) / x["cd"] if x.get(key) is not None else np.nan for x in v]
    ax_r.axvline(0, c="#14123A", lw=0.8)
    ax_r.scatter(pct("cd_field"), y, marker="x", c="#8A8FA3", s=22 * k, label="field surrogate, screened")
    ax_r.scatter(pct("cd_cal"), y, c="#E0A12B", s=18 * k, label="field surrogate, calibrated")
    ax_r.scatter(pct("cd_emu"), y, c="#21918C", s=22 * k, label="emulator")
    ax_r.set_yticks(y, [x["label"] for x in v], fontsize=7 * k)
    ax_r.invert_yaxis()
    ax_r.tick_params(axis="x", labelsize=8 * k)
    ax_r.set_xlabel("drag error against our CFD (percent)", fontsize=9 * k)
    ax_r.set_title("14 designs verified with CFD", fontsize=10 * k)
    ax_r.legend(frameon=False, fontsize=7.5 * k, loc="lower left")
    for ax in (ax_l, ax_r):
        ax.grid(color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
