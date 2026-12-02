"""Draw the NeuraFlow system architecture, version 5.

The diagram is drawn from code, not generated, so every label in it can be
checked against this file. It prints in greyscale: status is carried by outline
style (solid = built and tested, dashed = external or annotation), never by
colour.

Layers, top to bottom: browser client, serving, training and evaluation, data.
Track A (centre column) feeds the browser surrogates. Track B (right columns) is
the external benchmark validation on AirfRANS.

Output: 5_Figures/architecture_v5.png and .svg
Run:    python 7_Code/app/draw_architecture.py   (needs matplotlib)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))


def project_root(start):
    d = start
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "5_Figures")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(start))


ROOT = project_root(HERE)
OUT = os.path.join(ROOT, "5_Figures", "architecture_v5")

import json
_fp = os.path.join(ROOT, "5_Figures", "Lab_Figures", "fluid_metrics.json")
FL = json.load(open(_fp, encoding="utf-8-sig")) if os.path.exists(_fp) else None

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
BLACK, DARK, BAND = "#000000", "#333333", "#eeeeee"

W, H = 100.0, 88.0
fig = plt.figure(figsize=(9.2, 7.36))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(8.0, H)
ax.axis("off")

# column x ranges
C2, C3, C4, C5 = (21.0, 39.0), (41.0, 59.0), (61.0, 79.0), (81.0, 99.0)
# rows: band extent (y0, y1) and box extent (by0, by1)
ROWS = {
    "browser": (66.0, 86.5, 67.5, 81.5),
    "serving": (50.0, 63.6, 51.0, 62.8),
    "training": (31.0, 48.0, 32.5, 46.5),
    "data": (12.5, 28.5, 14.0, 27.0),
}
FS_TITLE, FS_LINE, FS_LABEL = 9.3, 8.0, 7.4


def band(key, titles, subs=()):
    y0, y1, by0, by1 = ROWS[key]
    ax.add_patch(FancyBboxPatch((1.0, y0), 98.5, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=BAND, ec="none", zorder=0))
    y = by1 - 2.2
    for t in titles:
        ax.text(2.2, y, t, fontsize=9.6, weight="bold", color=BLACK, va="center", ha="left")
        y -= 2.5
    y -= 0.6
    for s in subs:
        ax.text(2.2, y, s, fontsize=8.2, color=DARK, va="center", ha="left")
        y -= 2.3


def box(cols, key, title, lines, dashed=False, y=None, titles=None):
    x0, x1 = cols
    _, _, by0, by1 = ROWS[key]
    if y is not None:
        by0, by1 = y
    ax.add_patch(FancyBboxPatch((x0, by0), x1 - x0, by1 - by0,
                                boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=BLACK, lw=1.1,
                                ls=(0, (4, 2.5)) if dashed else "solid", zorder=2))
    cx = (x0 + x1) / 2
    yy = by1 - 2.2
    for t in (titles or [title]):
        ax.text(cx, yy, t, fontsize=FS_TITLE, weight="bold", ha="center", va="center",
                color=BLACK, zorder=3)
        yy -= 2.5
    yy -= 0.3
    for s in lines:
        bold = s.startswith("**")
        s = s.strip("*")
        ax.text(cx, yy, s, fontsize=FS_LINE, ha="center", va="center",
                color=BLACK if bold else DARK, weight="bold" if bold else "normal", zorder=3)
        yy -= 2.35
    return (x0, by0, x1, by1)


def arrow(p, q, both=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=9, lw=1.0, color=BLACK, zorder=4,
                                 shrinkA=0, shrinkB=0))


def label(x, y, s, ha="left"):
    ax.text(x, y, s, fontsize=FS_LABEL, style="italic", color=DARK, ha=ha, va="center", zorder=5)


def route(points):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=BLACK, lw=1.0, zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1])


# ------------------------------------------------------------------ bands
band("browser", ["BROWSER CLIENT"], ["WebGPU on the user's", "own graphics card,", "one URL, no install"])
band("serving", ["SERVING"])
band("training", ["TRAINING AND", "EVALUATION"], ["GPU notebooks,", "run once"])
band("data", ["DATA"])

# ------------------------------------------------------------------ browser row
b2 = box(C2, "browser", "Classical solver",
         ["WGSL compute shaders", "heat, wave and", "Navier Stokes", "256 × 256, real time"])
b3 = box(C3, "browser", "Neural surrogate",
         ["ONNX Runtime Web", "trained FNO for", "heat, wave and fluid", "16 steps ahead, fluid"]
         if FL else
         ["ONNX Runtime Web", "trained FNO for", "heat and wave", "fluid: analytic stand in"])
b4 = box(C4, "browser", "Comparison view",
         ["A | B split view", "live L2 difference", "fenced timing", "benchmark"])
b5 = box(C5, "browser", "Benchmark explorer",
         ["aerofoil flow fields", "200 design screen", "live query to the", "hosted GPU tier"])

# ------------------------------------------------------------------ serving row
s3 = box(C3, "serving", "Model files",
         ["ONNX, 64 × 64 grid", "4.9 to {:.1f} MB,".format(FL["onnx_mb"]) if FL else "4.9 MB each,",
          "fetched by the page"])
s5 = box(C5, "serving", "Hosted GPU endpoint",
         ["Transolver, 3.28 M parameters", "NVIDIA T4, about 250 ms", "scales to zero when idle"])

# ------------------------------------------------------------------ training row
t3 = box(C3, "training", "FNO training",
         ["held out test error", "heat 0.10 percent", "wave 4.10 percent",
          "fluid {:.1f} percent".format(100 * FL["test"]["network"]["mean"])]
         if FL else
         ["PyTorch, spectral layers", "held out test error", "heat 0.10 percent", "wave 4.10 percent"])
t4 = box(C4, "training", "Evaluation",
         ["every node of 200", "unseen test meshes", "lift and drag from the", "benchmark's own routine"])
t5 = box(C5, "training", "Transolver training",
         ["no slip by construction", "400 epochs, one GPU", "field error 5.01 percent", "lift R² 0.998"])

# ------------------------------------------------------------------ data row
d3 = box(C3, "data", "Solver trajectories",
         ["same schemes as the", "browser solver; fluid", "from a verified port"]
         if FL else
         ["same schemes as the", "browser solver; test", "seeds never trained on"])
d4 = box(C4, "data", "OpenFOAM",
         ["external reference solver", "produced the benchmark", "verifies the shortlist"],
         dashed=True)
d5 = box(C5, "data", "AirfRANS benchmark",
         ["1,000 RANS solutions", "third party, NeurIPS 2022", "800 train, 200 test"])

# ------------------------------------------------------------------ note spanning serving and training
ny0 = ROWS["training"][2]
ny1 = ROWS["serving"][3]
box(C2, "serving", None,
    ["**Browser, 256 × 256 grid", "solver step 0.2 to 1.4 ms" if FL else "solver step 0.2 ms",
     "surrogate pass about 130 ms",
     "the GPU solver is faster", "", "**Aerofoil, 180,000 nodes",
     "OpenFOAM 25 min, 16 cores", "surrogate 0.72 s, one T4", "2,076 times faster"],
    dashed=True, y=(ny0, ny1), titles=["Where a surrogate", "pays off"])

# ------------------------------------------------------------------ legend
lt = ROWS["data"][3]
lx = C2[0] + 0.8
ax.add_patch(FancyBboxPatch((lx, lt - 3.6), 3.2, 2.0, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="white", ec=BLACK, lw=1.0, zorder=3))
ax.text(lx + 4.2, lt - 2.6, "built and tested", fontsize=FS_LINE, va="center", color=DARK)
ax.add_patch(FancyBboxPatch((lx, lt - 7.2), 3.2, 2.0, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="white", ec=BLACK, lw=1.0, ls=(0, (3, 2)), zorder=3))
ax.text(lx + 4.2, lt - 6.2, "external, or a note", fontsize=FS_LINE, va="center", color=DARK)
ax.text(lx, lt - 9.6, "Track A: browser surrogates", fontsize=FS_LINE, va="center", color=DARK)
ax.text(lx, lt - 11.8, "Track B: benchmark validation", fontsize=FS_LINE, va="center", color=DARK)

ax.text((C3[0] + C3[1]) / 2, 10.3, "TRACK A", fontsize=8.6, weight="bold", ha="center", va="center")
ax.text((C4[0] + C5[1]) / 2, 10.3, "TRACK B", fontsize=8.6, weight="bold", ha="center", va="center")

# ------------------------------------------------------------------ arrows, browser row
ym = (b2[1] + b2[3]) / 2
arrow((b2[2], ym), (b3[0], ym))
arrow((b3[2], ym), (b4[0], ym))
top = ROWS["browser"][3] + 2.2
route([(30.0, b2[3]), (30.0, top), (70.0, top), (70.0, b4[3])])
label(50.0, top + 1.1, "solver field", ha="center")

# ------------------------------------------------------------------ Track A
cx3 = (C3[0] + C3[1]) / 2
arrow((cx3, d3[3]), (cx3, t3[1])); label(cx3 + 0.8, (d3[3] + t3[1]) / 2, "trajectories")
arrow((cx3, t3[3]), (cx3, s3[1])); label(cx3 + 0.8, (t3[3] + s3[1]) / 2, "ONNX export")
arrow((cx3, s3[3]), (cx3, b3[1])); label(cx3 + 0.8, (s3[3] + b3[1]) / 2, "model files")

# ------------------------------------------------------------------ Track B
cx5 = (C5[0] + C5[1]) / 2
arrow((d4[2], (d4[1] + d4[3]) / 2), (d5[0], (d5[1] + d5[3]) / 2))
arrow((cx5, d5[3]), (cx5, t5[1])); label(cx5 + 0.8, (d5[3] + t5[1]) / 2, "verified cases")
arrow((t5[0], (t5[1] + t5[3]) / 2), (t4[2], (t4[1] + t4[3]) / 2))
arrow((cx5, t5[3]), (cx5, s5[1])); label(cx5 + 0.8, (t5[3] + s5[1]) / 2, "weights")
arrow((cx5, s5[3]), (cx5, b5[1]), both=True); label(cx5 + 0.8, (s5[3] + b5[1]) / 2, "query and field")
cx4 = (C4[0] + C4[1]) / 2
ymid = (ROWS["serving"][1] + ROWS["browser"][2]) / 2
route([(cx4, t4[3]), (cx4, ymid), (84.0, ymid), (84.0, b5[1])])
label(cx4 + 0.8, (ROWS["serving"][2] + ROWS["serving"][3]) / 2, "results")

for ext in ("png", "svg"):
    fig.savefig(OUT + "." + ext, dpi=300, facecolor="white")
print("wrote", OUT + ".png and .svg")
