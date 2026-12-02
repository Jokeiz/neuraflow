"""Speed for the 3D cars: the CFD cost of one DrivAerNet++ car against the car Transolver's time for the
pressure on every surface point of the same car, with the model's accuracy alongside.

    python scripts/plot_speed_cars.py [--metrics docs/results/evals/cars3d_transolver.json] [--out docs/results]

The CFD cost is from the DrivAerNet++ paper (Elrefaie et al., arXiv 2406.09624: 3,000,000 CPU hours for the
dataset of 8,000 designs, so about 375 CPU hours a car). The model's time is measured in the training notebook
on one T4 (fp16), every vertex of the car, in chunks of the training point count. Writes
figures/speed_cars.png and adds a "cars" entry to evals/speed_matched_accuracy.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(ROOT / "docs" / "results" / "evals" / "cars3d_transolver.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    a = ap.parse_args()
    M = json.loads(Path(a.metrics).read_text())
    sp, fr = M.get("speed") or {}, M.get("full_res") or {}
    cpu_h = 3.0e6 / 8000      # the paper's own pairing; the first training run stored 3e6 / 8150 (368 h)
    gpu_s = sp.get("ai_gpu_seconds_per_car")
    read_s = sp.get("ai_read_seconds_per_car") or 0.0
    if not gpu_s:
        raise SystemExit("no measured GPU time in the metrics")
    out = Path(a.out)
    entry = dict(cfd_cpu_hours_per_car=cpu_h,
                 cfd_source="DrivAerNet++ paper (arXiv 2406.09624): 3,000,000 CPU hours for the 8,000 designs",
                 ai_gpu_seconds_per_car=gpu_s, ai_read_seconds_per_car=read_s,
                 points_per_car=fr.get("points_mean"), cpu_core_seconds_over_gpu_seconds=cpu_h * 3600 / gpu_s,
                 pressure_rel_l2_median_test=(M.get("test_rel_l2_percentiles") or {}).get("50"),
                 pressure_drag_r2_full_res=fr.get("cdp_r2"), n_full_res=fr.get("n"))
    sm = out / "evals" / "speed_matched_accuracy.json"
    if sm.exists():
        S = json.loads(sm.read_text())
        S["cars"] = entry
        sm.write_text(json.dumps(S, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    TEAL, NAVY = "#21918C", "#14123A"
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    vals = [cpu_h * 3600, gpu_s]
    labels = [f"CFD, one car\n(about {cpu_h:.0f} CPU hours)",
              f"car Transolver, one T4\n({gpu_s:.3g} s, every surface point)"]
    bars = ax.barh([1, 0], vals, color=[NAVY, TEAL], height=0.55)
    ax.set_xscale("log")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("compute per car (CPU core seconds for CFD, GPU seconds for the model)")
    ax.set_xlim(min(0.05, gpu_s / 4), 1e7)
    for b, v in zip(bars, vals):
        ax.text(v * 1.3, b.get_y() + b.get_height() / 2, f"{v:,.0f} s" if v > 10 else f"{v:.3g} s",
                va="center", fontsize=9)
    ratio = cpu_h * 3600 / gpu_s
    ax.set_title(f"About {ratio / 1e6:,.1f} million CPU core seconds of CFD for each GPU second of the model",
                 fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "speed_cars.png", dpi=200)
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
