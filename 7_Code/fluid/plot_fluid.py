"""Figure for the fluid network: held out cases, solver against network against
the analytic stand in, sixteen solver steps ahead, on the 64 x 64 grid.

Columns: dye now, the solver's dye 16 steps later, the network's forecast, and
the size of the error for the network and for the stand in on a shared scale, so
it is easy to see where each one goes wrong.

Reads 5_Figures/Lab_Figures/fluid_samples.npz (written by the training run) and
writes 5_Figures/Lab_Figures/fluid_forecast.png.

Run:  python 7_Code/fluid/plot_fluid.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
D = os.path.join(ROOT, "5_Figures", "Lab_Figures")

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

z = np.load(os.path.join(D, "fluid_samples.npz"))
x, y, p, adv, kinds = z["x"], z["y"], z["p"], z["adv"], z["kinds"]
names = {0: "Lid driven cavity", 1: "Taylor Green", 2: "Random vortices"}

rows = []
for k in (0, 1, 2):
    idx = np.where(kinds == k)[0]
    if len(idx):
        rows.append(int(idx[0]))


def rel(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9)


cols = ["Dye now", "Solver, 16 steps later", "Network forecast", "Network error", "Stand in error"]
fig, ax = plt.subplots(len(rows), 5, figsize=(10.5, 2.35 * len(rows) + 0.5))
for r, i in enumerate(rows):
    vmax = max(float(np.percentile(y[i, 2], 99.5)), 0.05)
    en = np.abs(p[i, 2] - y[i, 2])
    ea = np.abs(adv[i, 2] - y[i, 2])
    emax = max(float(np.percentile(np.concatenate([en.ravel(), ea.ravel()]), 99.8)), 1e-6)
    panels = [(x[i, 2], "viridis", vmax), (y[i, 2], "viridis", vmax), (p[i, 2], "viridis", vmax),
              (en, "magma", emax), (ea, "magma", emax)]
    wall = x[i, 3] > 0.5
    for c, (img, cmap, top) in enumerate(panels):
        a = ax[r, c]
        a.imshow(img, cmap=cmap, vmin=0, vmax=top, origin="upper", interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        if wall.any():
            a.contour(wall, levels=[0.5], colors="white", linewidths=0.6)
        if r == 0:
            a.set_title(cols[c], fontsize=10)
    ax[r, 3].set_xlabel("{:.1f} percent".format(100 * rel(p[i, 2], y[i, 2])), fontsize=9)
    ax[r, 4].set_xlabel("{:.1f} percent".format(100 * rel(adv[i, 2], y[i, 2])), fontsize=9)
    ax[r, 0].set_ylabel(names[int(kinds[i])], fontsize=9.5)
fig.tight_layout()
out = os.path.join(D, "fluid_forecast.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out)
