"""Figures and a summary of the car Transolver run, from the files the Kaggle training notebook writes.

    python 7_Code/cars3d/plot_car_results.py [results folder]

The folder (default 7_Code/cars3d/results) holds metrics.json, history.json, test_per_car.csv and
test_full_resolution.csv. Writes:
  NeuraFlow_Studio/docs/results/figures/cars3d_training.png   validation error against epoch
  NeuraFlow_Studio/docs/results/figures/cars3d_test.png       error per test car, pressure drag
  NeuraFlow_Studio/docs/results/evals/cars3d_transolver.json  the numbers for the docs and the Studio
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results")
Q_INF = 450.0


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        out = []
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v) if v not in ("", "None") else None
                except ValueError:
                    d[k] = v
            out.append(d)
        return out


def r2(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
    M = json.load(open(os.path.join(src, "metrics.json")))
    hist = M.get("history") or json.load(open(os.path.join(src, "history.json")))
    per = rows(os.path.join(src, "test_per_car.csv"))
    full = rows(os.path.join(src, "test_full_resolution.csv"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    TEAL, GREY, NAVY, AMBER = "#21918C", "#C9CBD6", "#14123A", "#C8781E"

    # training
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ep = [h["epoch"] for h in hist]
    ax.plot(ep, [100 * h["val_rel_l2"] for h in hist], c=TEAL, lw=1.6, label="validation, 300 cars")
    ax.set_xlabel("epoch")
    ax.set_ylabel("pressure error, relative L2 (percent)")
    best = min(h["val_rel_l2"] for h in hist)
    ax.axhline(100 * best, c=GREY, lw=0.8, ls="--")
    ax.text(ep[-1], 100 * best, f"best {100 * best:.2f}%", ha="right", va="bottom", fontsize=8, color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "figures", "cars3d_training.png"), dpi=200)

    # test
    n_pan = 3 if full else 2
    fig, axs = plt.subplots(1, n_pan, figsize=(3.2 * n_pan + 0.6, 3.2))
    rel = 100 * np.array([r["rel_l2"] for r in per])
    axs[0].hist(rel, bins=40, color=TEAL, alpha=0.9)
    axs[0].axvline(np.median(rel), c=NAVY, lw=1)
    axs[0].set_xlabel("pressure error per car, relative L2 (%)")
    axs[0].set_ylabel("test cars")
    axs[0].set_title(f"{len(rel)} test cars, median {np.median(rel):.2f}%", fontsize=9)
    sel = [r for r in per if r.get("cdp_full") is not None and r.get("cdp_pred") is not None]
    if sel:
        t = np.array([r["cdp_full"] for r in sel])
        p = np.array([r["cdp_pred"] for r in sel])
        lo, hi = min(t.min(), p.min()) * 0.97, max(t.max(), p.max()) * 1.03
        axs[1].scatter(t, p, s=5, c=TEAL, alpha=0.6, lw=0)
        axs[1].plot([lo, hi], [lo, hi], c=NAVY, lw=0.8)
        axs[1].set_xlim(lo, hi)
        axs[1].set_ylim(lo, hi)
        axs[1].set_xlabel("pressure drag coefficient, CFD")
        axs[1].set_ylabel("from the model's pressure")
        axs[1].set_title(f"every test car (sample), R² {r2(p, t):.3f}", fontsize=9)
    if full:
        t = np.array([r["cdp_true"] for r in full if r.get("cdp_true") is not None])
        p = np.array([r["cdp_pred"] for r in full if r.get("cdp_true") is not None])
        if len(t) > 2:
            lo, hi = min(t.min(), p.min()) * 0.97, max(t.max(), p.max()) * 1.03
            axs[2].scatter(t, p, s=10, c=AMBER, alpha=0.8, lw=0)
            axs[2].plot([lo, hi], [lo, hi], c=NAVY, lw=0.8)
            axs[2].set_xlim(lo, hi)
            axs[2].set_ylim(lo, hi)
            axs[2].set_xlabel("pressure drag coefficient, CFD")
            axs[2].set_title(f"{len(t)} cars at full resolution, R² {r2(p, t):.3f}", fontsize=9)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "figures", "cars3d_test.png"), dpi=200)

    speed = dict(M.get("speed") or {})
    if speed.get("ai_gpu_seconds_per_car"):
        # CFD cost per car from the DrivAerNet++ paper's own pairing (arXiv 2406.09624): 3,000,000 CPU hours
        # for 8,000 designs. The first training run stored 3e6 / 8150 (the later release's count).
        speed["cfd_cpu_hours_per_car"] = 3.0e6 / 8000
        speed["ratio_cpu_seconds_to_gpu_seconds"] = speed["cfd_cpu_hours_per_car"] * 3600 / speed["ai_gpu_seconds_per_car"]
        speed["note"] = ("CFD cost: DrivAerNet++ paper, 3,000,000 CPU hours for 8,000 designs; AI: one T4, every "
                         "vertex of the car, fp16, measured in the training notebook")
    summary = dict(params=M.get("params"), cfg=M.get("cfg"), gpus=M.get("gpus"), epochs=M.get("epochs"),
                   train_hours=M.get("train_hours"), best_val_rel_l2=M.get("best_val_rel_l2"), test=M.get("test"),
                   full_res=M.get("full_res"), speed=speed or None, data=M.get("data"),
                   test_rel_l2_percentiles={str(q): float(np.percentile(rel, q)) for q in (10, 25, 50, 75, 90)})
    if sel:
        t = np.array([r["cdp_full"] for r in sel])
        p = np.array([r["cdp_pred"] for r in sel])
        summary["cdp_sample"] = dict(n=len(t), r2=r2(p, t), mean_abs=float(np.mean(np.abs(p - t))),
                                     mean_abs_rel=float(np.mean(np.abs(p / t - 1))))
    json.dump(summary, open(os.path.join(RES, "evals", "cars3d_transolver.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("params", "epochs", "best_val_rel_l2", "test_rel_l2_percentiles")}, indent=1))
    print("figures in", os.path.join(RES, "figures"))


if __name__ == "__main__":
    main()
