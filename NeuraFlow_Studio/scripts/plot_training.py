"""Validation curves of training runs (hist.json from train_app.py runs).

    python scripts/plot_training.py \
        --runs docs/results/evals/hist_ft-control-e100.json,docs/results/evals/hist_ft-wall-e100.json \
        --labels "control (Phase 3 loss),wall run" --out docs/results/figures/training_v2.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="docs/results/figures/training_v2.png")
    ap.add_argument("--figsize", default="7.4,2.7")
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    k = a.scale
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    hists = [json.loads(Path(p).read_text()) for p in a.runs.split(",")]
    labels = a.labels.split(",")
    colours = ["#8A8FA3", "#21918C", "#E0A12B", "#14123A"]
    keys = [("val", "field error (relative L2)"), ("val_band", "near wall velocity error"),
            ("val_surf_p", "surface pressure error")]
    fig, axes = plt.subplots(1, 3, figsize=tuple(float(v) for v in a.figsize.split(",")))
    for ax, (key, title) in zip(axes, keys):
        for h, lab, c in zip(hists, labels, colours):
            pts = [(r["ep"] + 1, r[key]) for r in h if key in r]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], c=c, lw=1.1, label=lab)
        start = next((r[key] for r in hists[0] if r["ep"] == -1 and key in r), None)
        if start is not None:
            ax.axhline(start, c="#14123A", lw=0.7, ls="--", label="v1 (start)")
        ax.set_title(title, fontsize=9 * k)
        ax.set_xlabel("epoch", fontsize=8.5 * k)
        ax.tick_params(labelsize=7.5 * k)
        ax.grid(color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5 * k)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
