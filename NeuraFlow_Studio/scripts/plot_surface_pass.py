"""Figure: field model v2's drag with the full mesh pass and with the matched surface pass.

Left: the 200 AirfRANS test cases, predicted drag against the benchmark's drag.
Right: our 24 CFD verified designs, drag error of each design with and without the pass.

    python scripts/plot_surface_pass.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EV = Path("docs/results/evals")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=str(EV / "eval_ft-wall-e100_last_rows.json"))
    ap.add_argument("--matched", default=str(EV / "eval_ft-wall-e100_last_sp32k_rows.json"))
    ap.add_argument("--vfull", default=str(EV / "verified24_ft-wall-e100_last.json"))
    ap.add_argument("--vmatched", default=str(EV / "verified24_ft-wall-e100_last_sp32k.json"))
    ap.add_argument("--out", default="docs/results/figures/surface_pass.png")
    a = ap.parse_args()
    full = {r["name"]: r for r in json.loads(Path(a.full).read_text())}
    matched = {r["name"]: r for r in json.loads(Path(a.matched).read_text())}
    names = sorted(full)
    t = np.array([full[n]["true"]["cd"] for n in names])
    pf = np.array([full[n]["pred"]["cd"] for n in names])
    pm = np.array([matched[n]["pred"]["cd"] for n in names])
    r2 = lambda p: 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()  # noqa: E731
    med = lambda p: float(np.median(np.abs(p / t - 1)))  # noqa: E731

    vf = {r["name"]: r for r in json.loads(Path(a.vfull).read_text())["rows"]}
    vm = {r["name"]: r for r in json.loads(Path(a.vmatched).read_text())["rows"]}
    vnames = sorted(vf, key=lambda n: (vf[n]["study"], n))
    ef = np.array([100 * (vf[n]["cd"] / vf[n]["cd_cfd"] - 1) for n in vnames])
    em = np.array([100 * (vm[n]["cd"] / vm[n]["cd_cfd"] - 1) for n in vnames])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1, 1.15]})
    lo, hi = t.min() * 0.85, max(t.max(), pf.max()) * 1.1
    ax.scatter(t, pf, s=8, c="#C9CBD6", label=f"full mesh pass, R² {r2(pf):.2f}, median {100 * med(pf):.1f}%")
    ax.scatter(t, pm, s=8, c="#21918C", label=f"matched surface pass, R² {r2(pm):.2f}, median {100 * med(pm):.1f}%")
    ax.plot([lo, hi], [lo, hi], c="#14123A", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ticks = [v for v in (0.008, 0.01, 0.015, 0.02, 0.03, 0.04) if lo <= v <= hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("drag coefficient, benchmark", fontsize=8)
    ax.set_ylabel("drag coefficient, field model v2", fontsize=8)
    ax.set_title("200 benchmark test meshes", fontsize=9)
    ax.legend(fontsize=6.4, loc="upper left", frameon=False)
    ax.tick_params(labelsize=7)
    y = np.arange(len(vnames))
    bx.axvline(0, c="#14123A", lw=0.8)
    bx.scatter(ef, y, s=14, marker="x", c="#8A8FA3", label=f"full mesh pass, mean |error| {np.abs(ef).mean():.1f}%")
    bx.scatter(em, y, s=14, c="#21918C", label=f"matched surface pass, mean |error| {np.abs(em).mean():.1f}%")
    bx.set_yticks([])
    bx.set_xlabel("drag error against our CFD (percent)", fontsize=8)
    bx.set_title(f"{len(vnames)} designs verified with CFD", fontsize=9)
    bx.legend(fontsize=6.4, loc="lower left", frameon=False)
    bx.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
        bx.spines[s].set_visible(False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out, f"R2 {r2(pf):.3f} -> {r2(pm):.3f}; verified mean |error| {np.abs(ef).mean():.2f} -> "
          f"{np.abs(em).mean():.2f}")


if __name__ == "__main__":
    main()
