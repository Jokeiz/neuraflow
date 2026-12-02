"""Draw the NeuraFlow Studio architecture (the capstone build), in the same style as
architecture_v5: greyscale, layered bands, solid outlines for what is built and
tested, dashed outlines for what is planned or still to be decided.

Output: 5_Figures/Progress_Figures/studio_architecture.png
Run:    python 7_Code/app/draw_studio_architecture.py   (needs matplotlib)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def project_root(start):
    d = start
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "5_Figures")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(start))


ROOT = project_root(HERE)
OUTDIR = os.path.join(ROOT, "5_Figures", "Progress_Figures")
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "studio_architecture")

plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
BLACK, DARK, BAND = "#000000", "#333333", "#eeeeee"

W, H = 100.0, 90.0
fig = plt.figure(figsize=(9.2, 7.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(9.0, H)
ax.axis("off")

C2, C3, C4, C5 = (21.0, 39.0), (41.0, 59.0), (61.0, 79.0), (81.0, 99.0)
ROWS = {
    "clients": (70.0, 88.5, 71.5, 84.0),
    "platform": (52.0, 67.5, 53.5, 65.0),
    "workers": (31.0, 49.0, 32.5, 46.5),
    "data": (12.0, 28.0, 13.5, 26.0),
}
FS_TITLE, FS_LINE, FS_LABEL = 9.1, 7.9, 7.3


def band(key, titles, subs=()):
    y0, y1, by0, by1 = ROWS[key]
    ax.add_patch(FancyBboxPatch((1.0, y0), 98.5, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=BAND, ec="none", zorder=0))
    y = by1 - 2.2
    for t in titles:
        ax.text(2.2, y, t, fontsize=9.4, weight="bold", color=BLACK, va="center", ha="left")
        y -= 2.5
    y -= 0.6
    for s in subs:
        ax.text(2.2, y, s, fontsize=8.0, color=DARK, va="center", ha="left")
        y -= 2.3


def box(cols, key, title, lines, dashed=False, titles=None):
    x0, x1 = cols
    _, _, by0, by1 = ROWS[key]
    ax.add_patch(FancyBboxPatch((x0, by0), x1 - x0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=BLACK, lw=1.1, ls=(0, (4, 2.5)) if dashed else "solid",
                                zorder=2))
    cx = (x0 + x1) / 2
    yy = by1 - 2.2
    for t in (titles or [title]):
        ax.text(cx, yy, t, fontsize=FS_TITLE, weight="bold", ha="center", va="center", color=BLACK, zorder=3)
        yy -= 2.5
    yy -= 0.3
    for s in lines:
        ax.text(cx, yy, s, fontsize=FS_LINE, ha="center", va="center", color=DARK, zorder=3)
        yy -= 2.3
    return (x0, by0, x1, by1)


def arrow(p, q, both=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=9, lw=1.0,
                                 color=BLACK, zorder=4, shrinkA=0, shrinkB=0))


def label(x, y, s, ha="left"):
    ax.text(x, y, s, fontsize=FS_LABEL, style="italic", color=DARK, ha=ha, va="center", zorder=5,
            bbox=dict(fc=BAND, ec="none", pad=0.4))


def route(points):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=BLACK, lw=1.0, zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1])


# ------------------------------------------------------------------ bands
band("clients", ["CLIENTS"], ["browser or script,", "an API key each"])
band("platform", ["PLATFORM"], ["the core library", "behind a REST API"])
band("workers", ["WORKERS ON", "MODAL"], ["serverless, billed", "per second"])
band("data", ["DATA AND", "MODELS"])

# ------------------------------------------------------------------ clients
k2 = box(C2, "clients", "Study reports", ["one HTML page a study", "screened, calibrated", "and CFD side by side"])
k3 = box(C3, "clients", "API clients", ["scripts and notebooks", "create a study, follow", "its job, read results"])
k4 = box(C4, "clients", "Studio web app", ["study setup, live", "progress and results", "planned for M3"], dashed=True)
k5 = box(C5, "clients", "Live lab", ["the Phase 3 browser", "application, kept as", "the interactive front"])

# ------------------------------------------------------------------ platform
p2 = box(C2, "platform", "Deployment", ["runs locally and in", "tests; going public", "is an open decision"],
         dashed=True)
p3 = box(C3, "platform", "API service", ["accounts and API keys", "projects, studies, jobs", "usage and budgets"])
p4 = box(C4, "platform", "Database", ["SQLAlchemy models", "SQLite in development", "Postgres when deployed"])
p5 = box(C5, "platform", "Model registry", ["surrogate and calibrator", "versions with promotion", "gates before use"])

# ------------------------------------------------------------------ workers
w2 = box(C2, "workers", "Study orchestrator", ["Optuna, batches of 8", "constraints, robust mode", "diverse shortlist"])
w3 = box(C3, "workers", "Screening", ["benchmark mesh, 2 cores", "Transolver on a T4", "about 28 s a design"])
w4 = box(C4, "workers", "Calibrator", ["Gaussian process residuals", "conformal bounds", "refitted as a job"])
w5 = box(C5, "workers", "CFD verifier", ["OpenFOAM v2112, 16 cores", "k omega SST, checkpoints", "20 to 31 min a design"])

# ------------------------------------------------------------------ data
d3 = box(C3, "data", "DrivAerNet++", ["4,165 car designs", "parametric drag model", "3D pillar, stage A"])
d4 = box(C4, "data", "AirfRANS benchmark", ["200 test cases with the", "surrogate's predictions", "first calibration data"])
d5 = box(C5, "data", "Modal volumes", ["cases in AirfRANS format", "study results", "solver checkpoints"])

# legend
lt = ROWS["data"][3]
lx = C2[0] + 0.8
ax.add_patch(FancyBboxPatch((lx, lt - 3.6), 3.2, 2.0, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="white", ec=BLACK, lw=1.0, zorder=3))
ax.text(lx + 4.2, lt - 2.6, "built and tested", fontsize=FS_LINE, va="center", color=DARK)
ax.add_patch(FancyBboxPatch((lx, lt - 7.2), 3.2, 2.0, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="white", ec=BLACK, lw=1.0, ls=(0, (3, 2)), zorder=3))
ax.text(lx + 4.2, lt - 6.2, "planned or undecided", fontsize=FS_LINE, va="center", color=DARK)

# ------------------------------------------------------------------ arrows
cx3, cx4, cx5 = sum(C3) / 2, sum(C4) / 2, sum(C5) / 2
arrow((cx3, p3[3]), (cx3, k3[1]), both=True)
label(cx3 + 0.8, (p3[3] + k3[1]) / 2, "requests")
ym2 = (p3[1] + p3[3]) / 2
arrow((p3[2], ym2), (p4[0], ym2), both=True)
# results to the reports
route([(p3[0] + 3.0, p3[3]), (p3[0] + 3.0, (p3[3] + k2[1]) / 2), (sum(C2) / 2, (p3[3] + k2[1]) / 2),
       (sum(C2) / 2, k2[1])])
label(sum(C2) / 2 + 0.8, (p3[3] + k2[1]) / 2 - 0.0, "results", ha="left")
# study job down to the orchestrator
cx2 = sum(C2) / 2
gap_pw = (ROWS["platform"][0] + ROWS["workers"][1]) / 2
route([(cx3 - 4.0, p3[1]), (cx3 - 4.0, gap_pw), (cx2 + 2.0, gap_pw), (cx2 + 2.0, w2[3])])
label(cx3 - 3.2, gap_pw + 1.1, "study job")
# the loop
ymw = (w2[1] + w2[3]) / 2
arrow((w2[2], ymw + 2.0), (w3[0], ymw + 2.0))
arrow((w3[2], ymw + 2.0), (w4[0], ymw + 2.0))
arrow((w5[0], ymw - 2.0), (w4[2], ymw - 2.0))
# calibrated values back to the orchestrator, under the boxes
gap_wd = (ROWS["workers"][0] + ROWS["data"][1]) / 2
route([(cx4 - 4.0, w4[1]), (cx4 - 4.0, gap_wd), (cx2 - 2.0, gap_wd), (cx2 - 2.0, w2[1])])
label(cx3 - 6.0, gap_wd + 1.0, "calibrated values and bounds", ha="center")
# shortlist to the verifier, above the boxes
gap_top = ROWS["workers"][3] + 1.2
route([(cx2 - 2.0, w2[3]), (cx2 - 2.0, gap_top), (cx5, gap_top), (cx5, w5[3])])
label((cx2 + cx5) / 2 + 6.0, gap_top + 1.0, "shortlist", ha="center")
# data
arrow((cx4, d4[3]), (cx4, w4[1]))
arrow((cx5, w5[1]), (cx5, d5[3]))
label(cx5 + 0.8, (w5[1] + d5[3]) / 2, "results")

for ext in ("png", "svg"):
    fig.savefig(OUT + "." + ext, dpi=300, facecolor="white")
print("wrote", OUT + ".png and .svg")
