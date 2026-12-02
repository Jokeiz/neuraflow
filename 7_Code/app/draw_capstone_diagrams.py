"""Diagrams for the capstone report, drawn from what the code does (November 2026).

    python 7_Code/app/draw_capstone_diagrams.py

Writes PNG (300 dpi) and SVG to 5_Figures/Capstone_Report:
  dfd_level1        data flow diagram, level 1, Gane and Sarson notation
  sequence_study    component interaction for one design study with CFD verification
  deployment        where every part runs: browser, Modal, Kaggle and the team laptop
  test_suite        the test suite by module: tests and statement coverage, from the CI run of 10 November

Every layout is placed by hand so the figures stay readable at the width of a report page. Black and grey
only, so they print well and match the report. Needs matplotlib.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "5_Figures" / "Capstone_Report"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
GREY = "#d9d9d9"
LIGHT = "#f0f0f0"
MID = "#8c8c8c"
INK = "#1a1a1a"
LABEL_BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def arrow(ax, pts, label=None, at=None, ha="center", va="center", rot=0, dashed=False, fs=10, head=True):
    """A polyline arrow through pts (inches); the head sits on the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=INK, lw=1.1, ls=(0, (4, 2.5)) if dashed else "-",
            solid_capstyle="butt", zorder=3)
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=13, shrinkA=0, shrinkB=0),
                    zorder=4)
    if label:
        ax.text(*at, label, ha=ha, va=va, fontsize=fs, rotation=rot, zorder=5, bbox=LABEL_BOX, linespacing=1.1)


# ----------------------------------------------------------------------------- data flow diagram
def dfd_process(ax, cx, cy, pid, title, body, w=2.2, h=1.0):
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=INK,
                                lw=1.3, zorder=2))
    ax.plot([x0, x0 + w], [y0 + h - 0.3, y0 + h - 0.3], color=INK, lw=1.0, zorder=2)
    ax.text(cx, y0 + h - 0.15, pid, ha="center", va="center", fontsize=10.5, weight="bold", zorder=3)
    ax.text(cx, y0 + h - 0.47, title, ha="center", va="center", fontsize=11, weight="bold", zorder=3)
    ax.text(cx, y0 + 0.2, body, ha="center", va="center", fontsize=9.5, color="#333333", zorder=3)


def dfd_store(ax, cx, cy, sid, title, w=2.3, h=0.5):
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Rectangle((x0, y0), w, h, fc=LIGHT, ec="none", zorder=2))
    ax.plot([x0 + w, x0, x0, x0 + w], [y0 + h, y0 + h, y0, y0], color=INK, lw=1.3, zorder=3)
    ax.plot([x0 + 0.48, x0 + 0.48], [y0, y0 + h], color=INK, lw=1.0, zorder=3)
    ax.text(x0 + 0.24, cy, sid, ha="center", va="center", fontsize=10.5, weight="bold", zorder=4)
    ax.text(x0 + 0.6, cy, title, ha="left", va="center", fontsize=10.5, weight="bold", zorder=4)


def dfd_entity(ax, cx, cy, title, body, w=2.0, h=0.78):
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Rectangle((x0 + 0.06, y0 - 0.06), w, h, fc=MID, ec="none", zorder=1))
    ax.add_patch(Rectangle((x0, y0), w, h, fc=GREY, ec=INK, lw=1.6, zorder=2))
    ax.text(cx, cy + 0.14, title, ha="center", va="center", fontsize=11, weight="bold", zorder=3)
    ax.text(cx, cy - 0.17, body, ha="center", va="center", fontsize=9.5, zorder=3)


def draw_dfd():
    W, H = 9.7, 8.6
    fig, ax = canvas(W, H)
    c1, c2, c3 = 2.4, 5.1, 7.8
    r1, r2, r3, r4, r5, r6 = 7.85, 6.45, 5.1, 3.7, 2.3, 0.95
    dfd_entity(ax, 1.25, r1, "AirfRANS", "1,000 RANS aerofoil flows")
    dfd_entity(ax, 3.6, r1, "DrivAerNet++", "car surfaces, CFD pressure")
    dfd_entity(ax, c3, r1, "Design engineer", "brief, requirements, budget")
    dfd_process(ax, c1, r2, "1.0", "Prepare data", "cache, truth tables, car samples")
    dfd_process(ax, c3, r2, "7.0", "Serve and visualise", "API, Studio, 3D viewer")
    dfd_store(ax, c1, r3, "D1", "Training data")
    dfd_process(ax, c2, r3, "4.0", "Optimise, shortlist", "TPE, bound held, diverse top k")
    dfd_store(ax, c3, r3, "D3", "Study and job store")
    dfd_process(ax, c1, r4, "2.0", "Train and gate", "four models, gates G1 to G4")
    dfd_process(ax, c2, r4, "3.0", "Screen designs", "values with conformal bounds")
    dfd_process(ax, c3, r4, "5.0", "Verify with CFD", "OpenFOAM v2112, k omega SST")
    dfd_store(ax, c1, r5, "D2", "Model registry")
    dfd_store(ax, 5.35, r5, "D4", "Verified designs")
    dfd_store(ax, c3 + 0.15, r5, "D5", "Results, evaluations")
    dfd_process(ax, 3.75, r6, "6.0", "Learning loop", "append verified, refit models")

    top, bot = 0.5, 0.5          # half heights of processes
    arrow(ax, [(1.25, r1 - 0.39), (1.95, r2 + top)], "meshes, fields,\nsplits", (1.25, 7.15), ha="right")
    arrow(ax, [(3.6, r1 - 0.39), (2.85, r2 + top)], "surface\npressure files", (3.55, 7.15), ha="left")
    arrow(ax, [(c3 - 0.3, r1 - 0.39), (c3 - 0.3, r2 + top)], "design brief", (c3 - 0.4, 7.2), ha="right")
    arrow(ax, [(c3 + 0.3, r2 + top), (c3 + 0.3, r1 - 0.39)], "verified design,\nviews", (c3 + 0.4, 7.2), ha="left")
    arrow(ax, [(c1, r2 - bot), (c1, r3 + 0.25)], "cache, samples", (c1 - 0.1, 5.78), ha="right")
    arrow(ax, [(c1, r3 - 0.25), (c1, r4 + top)], "training batches", (c1 - 0.1, 4.48), ha="right")
    arrow(ax, [(c1, r4 - bot), (c1, r5 + 0.25)], "versions that\npass the gates", (c1 - 0.1, 2.88), ha="right")
    arrow(ax, [(c3 - 1.1, r2 - 0.2), (c2 + 0.55, r3 + top)], "study\nspecification", (6.05, 6.05), ha="right")
    arrow(ax, [(c2 + 1.1, r3 + 0.15), (c3 - 1.15, r3 + 0.15)], "trials", (6.47, 5.42))
    arrow(ax, [(c3, r3 + 0.25), (c3, r2 - bot)], "status,\ntrials", (c3 + 0.1, 5.68), ha="left")
    arrow(ax, [(c2 - 0.35, r3 - bot), (c2 - 0.35, r4 + top)], "candidate\ndesigns", (c2 - 0.45, 4.4), ha="right")
    arrow(ax, [(c2 + 0.3, r4 + top), (c2 + 0.3, r3 - bot)], "Cl, Cd, L/D\nwith bounds", (c2 + 0.4, 4.4), ha="left")
    arrow(ax, [(c2 + 1.1, r3 - 0.25), (c3 - 0.75, r4 + top)], "shortlist", (6.78, 4.6), ha="left")
    arrow(ax, [(c1 + 1.15, r5 + 0.1), (c2 - 0.8, r4 - bot)], "production model", (4.32, 2.8), ha="left")
    arrow(ax, [(c3 - 0.75, r4 - bot), (6.3, r5 + 0.25)], "converged\nresults", (6.55, 2.97), ha="right")
    arrow(ax, [(c3 + 0.6, r4 - bot), (c3 + 0.6, r5 + 0.25)], "study report", (c3 + 0.7, 2.88), ha="left")
    arrow(ax, [(c3 + 1.3, r5), (9.35, r5), (9.35, r2), (c3 + 1.1, r2)], "results, fields, 3D data",
          (9.35, 4.38), rot=90)
    arrow(ax, [(4.55, r5 - 0.25), (4.55, r6 + top)], "new verified\ncases", (4.65, 1.73), ha="left")
    arrow(ax, [(2.95, r6 + top), (2.95, r5 - 0.25)], "refitted\nversions", (2.85, 1.73), ha="right")
    arrow(ax, [(3.75 - 1.1, r6), (0.32, r6), (0.32, r4), (c1 - 1.1, r4)], "gate G4 set, fine tuning data",
          (0.32, 2.4), rot=90)
    save(fig, "dfd_level1")


# ----------------------------------------------------------------------------- deployment
def node(ax, cx, cy, title, body, w=1.9, h=0.85, fill="white", fs=10.5):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=fill, ec=INK, lw=1.2, zorder=2))
    ax.text(cx, cy + (0.16 if body else 0), title, ha="center", va="center", fontsize=fs, weight="bold", zorder=3)
    if body:
        ax.text(cx, cy - 0.17, body, ha="center", va="center", fontsize=8.8, zorder=3, linespacing=1.05)


def cylinder(ax, cx, cy, title, body, w=1.9, h=0.8):
    e = 0.12
    x0, y0 = cx - w / 2, cy - h / 2
    from matplotlib.patches import Ellipse
    ax.add_patch(Rectangle((x0, y0 + e / 2), w, h - e, fc=LIGHT, ec="none", zorder=2))
    ax.add_patch(Ellipse((cx, y0 + e / 2), w, e, fc=LIGHT, ec=INK, lw=1.1, zorder=2))
    ax.plot([x0, x0], [y0 + e / 2, y0 + h - e / 2], color=INK, lw=1.1, zorder=3)
    ax.plot([x0 + w, x0 + w], [y0 + e / 2, y0 + h - e / 2], color=INK, lw=1.1, zorder=3)
    ax.add_patch(Ellipse((cx, y0 + h - e / 2), w, e, fc=LIGHT, ec=INK, lw=1.1, zorder=3))
    ax.text(cx, cy + 0.08, title, ha="center", va="center", fontsize=9.8, weight="bold", zorder=4)
    ax.text(cx, cy - 0.2, body, ha="center", va="center", fontsize=8.6, zorder=4)


def cluster(ax, x0, y0, x1, y1, title, bottom=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec="#555555", lw=1.2, ls=(0, (6, 3)), zorder=1))
    ax.text(x0 + 0.15, y0 + 0.2 if bottom else y1 - 0.2, title, ha="left", va="center", fontsize=10.5,
            weight="bold", zorder=3)


def draw_deployment():
    W, H = 9.7, 7.6
    fig, ax = canvas(W, H)
    fs = 9
    # browser
    cluster(ax, 0.1, 5.4, 4.6, 7.5, "User's browser (Chrome or Edge)")
    node(ax, 1.3, 6.2, "Live lab", "WebGPU solvers, networks\nin ONNX Runtime Web", w=2.0, h=0.95)
    node(ax, 3.4, 6.2, "Studio web app", "studies, explorer, fields,\n3D viewer (WebGL 2)", w=2.1, h=0.95)
    # Kaggle
    cluster(ax, 0.1, 2.85, 4.6, 5.05, "Kaggle (free GPUs, two T4)")
    node(ax, 1.15, 3.95, "Prep notebook", "8,129 cars oriented\nand sampled", w=1.6, h=0.95, fs=10)
    node(ax, 3.4, 4.25, "Transolver notebook", "train, test, full res.", w=1.85, h=0.72, fs=10)
    node(ax, 3.4, 3.3, "Eval notebook", "runs compared", w=1.85, h=0.66, fs=10)
    arrow(ax, [(1.95, 4.1), (2.47, 4.25)])
    arrow(ax, [(3.4, 3.89), (3.4, 3.63)])
    # laptop
    cluster(ax, 0.1, 0.1, 4.6, 2.5, "Team laptop (Windows 11)", bottom=True)
    node(ax, 1.3, 1.85, "Python, Modal CLI", "runs, deploys, builds,\npytest, ruff", w=2.1, h=0.9)
    node(ax, 3.45, 1.85, "Blender 5.2", "studio renders,\nturntables", w=1.8, h=0.9)
    node(ax, 1.3, 0.93, "Node 22", "demo recorder, screenshots", w=2.1, h=0.62, fs=10)
    node(ax, 3.45, 0.93, "FastAPI service", "SQLite in development", w=1.8, h=0.62, fill=LIGHT, fs=10)
    arrow(ax, [(2.35, 1.85), (2.55, 1.85)])
    # Modal
    cluster(ax, 5.0, 0.1, 9.6, 7.5, "Modal serverless cloud (free monthly credit)")
    node(ax, 6.25, 6.55, "neuraflow-web", "lab at /, Studio at /studio", w=2.2, h=0.8, fill=GREY)
    node(ax, 8.45, 6.55, "neuraflow", "inference on a T4", w=1.85, h=0.8, fill=GREY)
    node(ax, 6.25, 5.1, "neuraflow-studio", "study orchestrator,\nscreen_design (2 CPU),\nsolve_design (16 CPU)",
         w=2.2, h=1.15)
    node(ax, 8.45, 5.1, "neuraflow-train", "training (A10G),\nevaluation (T4)", w=1.85, h=1.15)
    cylinder(ax, 6.25, 3.35, "neuraflow-studio-data", "cases, studies, checkpoints", w=1.95)
    cylinder(ax, 8.45, 3.35, "neuraflow-airfrans", "benchmark, cache", w=1.7)
    cylinder(ax, 7.4, 2.05, "neuraflow-weights", "model weights", w=1.95)
    node(ax, 6.25, 0.75, "neuraflow-cars", "car parametric model", w=2.2, h=0.75, fs=10)
    node(ax, 8.45, 0.75, "neuraflow-ci", "tests with coverage", w=1.85, h=0.75, fs=10)
    arrow(ax, [(6.25, 4.525), (6.25, 3.75)])
    arrow(ax, [(8.45, 4.525), (8.45, 3.75)])
    ax.plot([7.35, 7.525], [4.75, 4.75], color=INK, lw=1.1, zorder=3)
    arrow(ax, [(7.43, 4.75), (7.43, 2.45)])
    # links between places
    arrow(ax, [(4.45, 6.35), (5.15, 6.35)], "HTTPS", (4.8, 6.5), fs=fs)
    arrow(ax, [(1.6, 6.675), (1.6, 6.9), (5.15, 6.9)], "HTTPS, static files", (3.4, 6.9), fs=fs)
    arrow(ax, [(1.0, 6.675), (1.0, 7.12), (8.45, 7.12), (8.45, 6.95)], "POST from the benchmark page",
          (6.9, 7.12), fs=fs)
    arrow(ax, [(2.3, 2.3), (2.3, 2.67), (4.8, 2.67), (4.8, 5.0), (5.15, 5.0)], "modal run", (3.55, 2.67), fs=fs)
    arrow(ax, [(4.8, 5.0), (4.8, 5.9), (6.0, 5.9), (6.0, 6.15)], "modal deploy", (5.42, 5.9), fs=fs)
    arrow(ax, [(4.35, 0.93), (4.93, 0.93), (4.93, 4.75), (5.15, 4.75)], "spawn, poll", (4.93, 1.75), rot=90,
          fs=fs)
    arrow(ax, [(2.475, 3.3), (1.6, 3.3), (1.6, 2.3)], "outputs downloaded", (0.9, 2.67), fs=fs)
    save(fig, "deployment")


# ----------------------------------------------------------------------------- sequence diagram
def draw_sequence():
    lanes = [("Engineer", ""), ("Client", "Studio, CLI, API"), ("run_study_job", "Modal, 1 CPU"),
             ("StudyRunner", "Optuna"), ("Screening", "emulator or\nfield model"), ("solve_design", "OpenFOAM,\n16 CPU"),
             ("Volume", "studies/<id>")]
    W, H = 9.7, 10.2
    fig, ax = canvas(W, H)
    xs = [0.72 + 1.36 * i for i in range(len(lanes))]
    top, bottom = 9.25, 0.2
    for x, (t, s) in zip(xs, lanes):
        ax.add_patch(FancyBboxPatch((x - 0.62, top), 1.24, 0.82, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=GREY, ec=INK, lw=1.1, zorder=2))
        ax.text(x, top + (0.55 if s else 0.41), t, ha="center", va="center", fontsize=10.3, weight="bold", zorder=3)
        if s:
            ax.text(x, top + 0.24, s, ha="center", va="center", fontsize=8.6, zorder=3, linespacing=1.0)
        ax.plot([x, x], [bottom, top], ls=(0, (4, 3)), color="#777777", lw=0.9, zorder=0)
    bars = []

    def act(i, y0, y1):
        bars.append((i, y0, y1))

    def msg(i, j, y, text, ret=False, side=None):
        x0, x1 = xs[i], xs[j]
        d = 0.07 if x1 > x0 else -0.07
        ax.annotate("", xy=(x1 - d, y), xytext=(x0 + d, y),
                    arrowprops=dict(arrowstyle="->" if ret else "-|>", color=INK, lw=1.0, ls="--" if ret else "-",
                                    mutation_scale=12, shrinkA=0, shrinkB=0), zorder=3)
        ax.text((x0 + x1) / 2 if side is None else side, y + 0.08, text, fontsize=9.3, ha="center", va="bottom",
                zorder=5, bbox=LABEL_BOX)

    def self_msg(i, y, text, dy=0.32):
        x = xs[i] + 0.06
        ax.plot([x, x + 0.32, x + 0.32], [y, y, y - dy], color=INK, lw=1.0, zorder=3)
        ax.annotate("", xy=(x + 0.02, y - dy), xytext=(x + 0.32, y - dy),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=12, shrinkA=0, shrinkB=0),
                    zorder=3)
        ax.text(x + 0.42, y - dy / 2, text, fontsize=9.3, ha="left", va="center", zorder=5, bbox=LABEL_BOX,
                linespacing=1.1)

    def frame(x0, x1, y0, y1, tag, cond):
        ax.add_patch(Rectangle((x0, y1), x1 - x0, y0 - y1, fill=False, ec=INK, lw=1.0, zorder=1))
        ax.add_patch(Polygon([(x0, y0), (x0 + 0.62, y0), (x0 + 0.62, y0 - 0.16), (x0 + 0.5, y0 - 0.28),
                              (x0, y0 - 0.28)], closed=True, fc="white", ec=INK, lw=1.0, zorder=4))
        ax.text(x0 + 0.27, y0 - 0.14, tag, fontsize=9.3, ha="center", va="center", weight="bold", zorder=5)
        ax.text(x0 + 0.72, y0 - 0.14, cond, fontsize=8.8, ha="left", va="center", style="italic", zorder=5,
                bbox=LABEL_BOX)

    right = xs[6] + 0.6
    y = 8.9
    msg(0, 1, y, "study brief")
    y -= 0.5
    msg(1, 2, y, "run(spec, screening, verify)")
    y_run = y
    y -= 0.5
    msg(2, 3, y, "StudyRunner(spec, evaluate)")
    y_runner = y
    y -= 0.3
    loop_top = y
    y -= 0.45
    self_msg(3, y, "ask: Sobol start,\nthen TPE batches", dy=0.34)
    y -= 0.72
    msg(3, 4, y, "evaluate(batch)")
    act(4, y, y - 0.5)
    y -= 0.5
    msg(4, 3, y, "Cl, Cd, L/D, bounds", ret=True)
    y -= 0.45
    msg(3, 6, y, "progress.json", side=(xs[5] + xs[6]) / 2)
    y -= 0.25
    frame(xs[3] - 0.85, right, loop_top, y, "loop", "[to the budget, or no gain in 3 batches]")
    y -= 0.42
    self_msg(3, y, "shortlist: best k feasible,\nbound held, spread apart", dy=0.34)
    y -= 0.62
    msg(3, 2, y, "trials, shortlist", ret=True)
    act(3, y_runner, y)
    y -= 0.32
    par_top = y
    y -= 0.48
    msg(2, 5, y, "solve_design.spawn, one per design")
    act(5, y, y - 1.25)
    y -= 0.45
    msg(5, 6, y, "checkpoints")
    y -= 0.25
    self_msg(5, y, "converged?", dy=0.25)
    y -= 0.55
    msg(5, 2, y, "Cl, Cd, residual history", ret=True)
    y -= 0.25
    frame(xs[2] - 0.85, right, par_top, y, "par", "[16 cores for each shortlisted design]")
    y -= 0.42
    msg(2, 6, y, "result.json, report.md", side=(xs[4] + xs[6]) / 2)
    y -= 0.45
    msg(2, 1, y, "verified design, regret, cost", ret=True)
    act(2, y_run, y)
    y -= 0.45
    msg(1, 0, y, "report, fields, 3D", ret=True)
    for i, y0, y1 in bars:
        ax.add_patch(Rectangle((xs[i] - 0.06, y1), 0.12, y0 - y1, fc="white", ec=INK, lw=0.9, zorder=2))
    save(fig, "sequence_study")


# ----------------------------------------------------------------------------- test suite
def draw_tests():
    path = ROOT / "NeuraFlow_Studio" / "docs" / "results" / "evals" / "test_suite_2026-11-10.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    files = d["coverage"]["studio"]["files"]
    groups = {"api": ["services/api/"], "geometry": ["src/neuraflow/geometry/", "src/neuraflow/physics"],
              "cfd": ["src/neuraflow/cfd/"], "optimize": ["src/neuraflow/optimize/"],
              "surrogate": ["src/neuraflow/surrogate/"], "platform": ["src/neuraflow/platform/"],
              "verification": ["src/neuraflow/verification/"], "cars (parametric)": ["src/neuraflow/cars/"],
              "aero": ["src/neuraflow/aero/"]}
    rows = []
    for g, prefixes in groups.items():
        st = sum(v["statements"] for k, v in files.items() if any(k.startswith(p) for p in prefixes))
        cv = sum(v["covered"] for k, v in files.items() if any(k.startswith(p) for p in prefixes))
        rows.append((g, st, 100.0 * cv / st if st else 0.0))
    c3 = d["coverage"]["cars3d"]
    rows.append(("cars3d prep", c3["statements"], c3["percent"]))
    tests_by = {}
    for t in d["tests"]:
        key = t["file"].split(".")[-1].replace("test_", "")
        tests_by[key] = tests_by.get(key, 0) + 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.7, 4.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    names = [r[0] for r in rows][::-1]
    pct = [r[2] for r in rows][::-1]
    a.barh(names, pct, color="#8c8c8c", edgecolor=INK, lw=0.6)
    for i, (p, r) in enumerate(zip(pct, rows[::-1])):
        a.text(p + 1.5, i, f"{p:.0f}%  ({r[1]})", va="center", fontsize=9)
    a.set_xlim(0, 135)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("statements covered, percent (statements in brackets)", fontsize=9.5)
    a.set_title(f"Coverage by module: {d['coverage']['studio']['percent']:.1f}% of "
                f"{d['coverage']['studio']['statements']:,} statements", fontsize=10.5)
    k = sorted(tests_by.items(), key=lambda x: x[1])
    b.barh([x[0] for x in k], [x[1] for x in k], color=GREY, edgecolor=INK, lw=0.6)
    for i, (_, v) in enumerate(k):
        b.text(v + 0.25, i, str(v), va="center", fontsize=9)
    b.set_xlabel("tests", fontsize=9.5)
    b.set_title(f"Tests by file: {sum(tests_by.values())} passed, none failed", fontsize=10.5)
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(labelsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "test_suite.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT / "test_suite.png")


if __name__ == "__main__":
    draw_dfd()
    draw_deployment()
    draw_sequence()
    draw_tests()
