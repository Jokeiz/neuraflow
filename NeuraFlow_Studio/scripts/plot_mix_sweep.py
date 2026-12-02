"""How much each field model depends on the mix of points it is given (train_app.py::mix_sweep).

    python scripts/plot_mix_sweep.py [.runlogs/mix_sweep.json] [--out docs/results/figures/mix_sweep.png]

Every test simulation is predicted on point sets made of all its surface nodes plus random volume nodes,
sized so that surface nodes are a given share of the set; the pressure drag is integrated from the
predicted surface pressure with the benchmark's own force rule. The figure shows the median error of
the pressure drag against the share, one line a model, with the shares each model was trained on shaded.
Prints the table as markdown and writes a compact JSON next to the figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LABELS = {"v1:best": "v1 (trained at 3.2 percent)", "ft-wall-e100:last": "v2 (trained at 3.2 percent)",
          "ft-deep-e100:last": "deeper only (12 blocks, trained at 3.2 percent)",
          "ft-mix-e100:last": "v3 (8 blocks, trained at 0.4 to 4 percent)",
          "ft-deep-mix-e100:last": "deeper and random mix (12 blocks, 0.4 to 4 percent)"}
COLOURS = {"v1:best": "#8a93a3", "ft-wall-e100:last": "#e6964a", "ft-deep-e100:last": "#b565c9",
           "ft-mix-e100:last": "#1fa39a", "ft-deep-mix-e100:last": "#4a7bd0"}


def boot_median(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.median(v[rng.integers(0, len(v), size=(n, len(v)))], axis=1)
    return np.percentile(m, [5, 95])


def per_share(rows, shares):
    cdp = np.array([r["cdp"] for r in rows])
    out = []
    for sh in shares:
        k = str(sh)
        p = np.array([r["by_share"][k]["cdp"] for r in rows])
        e = np.abs(p - cdp) / np.abs(cdp)
        lo, hi = boot_median(e)
        out.append({"share": float(np.median([r["by_share"][k]["share"] for r in rows])),
                    "points": float(np.median([r["by_share"][k]["points"] for r in rows])),
                    "median_abs": float(np.median(e)), "lo": float(lo), "hi": float(hi),
                    "median_signed": float(np.median((p - cdp) / np.abs(cdp))),
                    "surf_p": float(np.mean([r["by_share"][k]["surf_p_rel"] for r in rows]))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", nargs="*", default=[".runlogs/mix_sweep.json"],
                    help="one or more sweep files with the same shares and test cases; their models are merged")
    ap.add_argument("--out", default="docs/results/figures/mix_sweep.png")
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    d = json.loads(Path(a.sweep[0]).read_text())
    for extra in a.sweep[1:]:
        e = json.loads(Path(extra).read_text())
        if e["shares"] != d["shares"] or e["n"] != d["n"]:
            raise SystemExit(f"{extra} was run with other shares or cases")
        d["rows"].update(e["rows"])
    keys = [k for k in (a.models.split(",") if a.models else d["rows"]) if k in d["rows"]]
    res = {k: per_share(d["rows"][k], d["shares"]) for k in keys}

    print(f"Median error of the pressure drag on the {d['n']} test meshes, by the share of surface nodes in the "
          "point set\n")
    shares = [x["share"] for x in res[keys[0]]]
    print("| Share of surface nodes (points in the set) | " + " | ".join(LABELS.get(k, k) for k in keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for i, s in enumerate(shares):
        tag = " full mesh" if i == 0 else ""
        cells = [f"{100 * res[k][i]['median_abs']:.1f} % ({100 * res[k][i]['median_signed']:+.1f})" for k in keys]
        print(f"| {100 * s:.2f} % ({res[keys[0]][i]['points']:,.0f}){tag} | " + " | ".join(cells) + " |")
    print("\n(in brackets: median signed error)")
    for k in keys:
        v = [x["median_abs"] for x in res[k]]
        print(f"{LABELS.get(k, k)}: best {100 * min(v):.1f} %, worst {100 * max(v):.1f} %, "
              f"worst over best {max(v) / min(v):.1f}")

    # Would averaging several passes help? The same case predicted at the five lowest shares (independent
    # random draws of the volume nodes) and its pressure drag averaged, against one pass on the full mesh.
    low = [str(s) for s in d["shares"][:5]]
    averaging = {}
    print("\nPressure drag from the mean of the passes at the five lowest shares, against the full mesh pass alone:")
    for k in keys:
        rows = d["rows"][k]
        cdp = np.array([r["cdp"] for r in rows])
        one = np.array([r["by_share"][low[0]]["cdp"] for r in rows])
        avg = np.mean([[r["by_share"][s]["cdp"] for s in low] for r in rows], axis=1)
        spread = np.std([[r["by_share"][s]["cdp"] for s in low] for r in rows], axis=1) / np.abs(cdp)
        averaging[k] = {"alone": float(np.median(np.abs(one - cdp) / np.abs(cdp))),
                        "averaged": float(np.median(np.abs(avg - cdp) / np.abs(cdp))),
                        "spread": float(np.median(spread))}
        print(f"  {LABELS.get(k, k)}: {100 * averaging[k]['alone']:.1f} % alone, "
              f"{100 * averaging[k]['averaged']:.1f} % averaged; "
              f"median spread between the five passes {100 * averaging[k]['spread']:.1f} % of the pressure drag")
    weights_check = max(max(abs(r["cdp_from_weights"] - r["cdp"]) / (abs(r["cdp"]) + 1e-6) for r in d["rows"][k])
                        for k in keys)
    print(f"force weights against the benchmark's own pressure drag: largest relative difference {weights_check:.1e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=170)
    for k in keys:
        x = np.array([100 * r["share"] for r in res[k]])
        y = np.array([100 * r["median_abs"] for r in res[k]])
        lo = np.array([100 * r["lo"] for r in res[k]])
        hi = np.array([100 * r["hi"] for r in res[k]])
        c = COLOURS.get(k, None)
        ax.plot(x, y, "-o", color=c, lw=1.8, ms=4.5, label=LABELS.get(k, k))
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax2.plot(x, [100 * r["surf_p"] for r in res[k]], "-o", color=c, lw=1.8, ms=4.5, label=LABELS.get(k, k))
    for axis, title, yl in ((ax, "Pressure drag", "median error (percent)"),
                            (ax2, "Surface pressure", "mean relative L2 error (percent)")):
        axis.set_xscale("log")
        axis.set_xticks([0.56, 1, 2, 3.2, 6.3, 10])
        axis.set_xticklabels(["0.56\nfull mesh", "1", "2", "3.2", "6.3", "10"])
        axis.minorticks_off()
        axis.axvspan(0.4, 4.0, color="#1fa39a", alpha=0.05, lw=0)
        axis.axvline(3.2, color="#e6964a", lw=0.8, ls=":")
        axis.set_xlabel("surface nodes in the point set (percent)")
        axis.set_ylabel(yl)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            axis.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    out.with_suffix(".json").write_text(json.dumps({"n": d["n"], "models": res, "averaging": averaging,
                                                    "weights_vs_benchmark_max_rel": weights_check}, indent=1))
    print("wrote", out, "and", out.with_suffix(".json"))


if __name__ == "__main__":
    main()
