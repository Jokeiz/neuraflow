"""Speed at matched accuracy: how long OpenFOAM has to run before its drag is as close to its own final
value as the AI's answer is, design by design, and the figure of drag error against time.

Inputs (all in docs/results):
  evals/cfd_convergence.json          drag history and solver time of every CFD verification (Modal,
                                      16 cores; 7_Code/speed/modal_cfd_histories.py). Runs resumed from a
                                      checkpoint are left out because their history starts part way.
  evals/verified24_ft-wall-e100_last_sp32k.json   field model v2 (matched surface pass) on the same designs
  studies/*_emulator.json             the emulator's prediction for the designs it picked itself (its
                                      hardest cases: the optimiser's curse)
Times of the AI: the emulator is timed here (one design at a time, Python, a laptop CPU); the field
model's time per design is the measured 28 s of meshing on 2 cores plus 0.6 s on a T4 (ARCHITECTURE.md).

    python scripts/plot_speed_accuracy.py

Writes docs/results/evals/speed_matched_accuracy.json and docs/results/figures/speed_accuracy.png.
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
FIELD_MESH_S, FIELD_GPU_S = 28.0, 0.6
CFD_CORES = 16


def envelope(curve, cd_final):
    """Largest drag error from each time on: CFD is 'within e' from the time this falls below e."""
    t, cd = np.asarray(curve["t"], float), np.asarray(curve["cd"], float)
    rel = np.abs(cd / cd_final - 1)
    return t, np.maximum.accumulate(rel[::-1])[::-1]


def time_to(t, env, e):
    k = np.nonzero(env <= e)[0]
    return float(t[k[0]]) if len(k) else float(t[-1])


def time_emulator(n=200, repeats=7):
    """Seconds per design, one design at a time; the median of several repeats (the laptop may be busy)."""
    sys.path.insert(0, str(ROOT / "src"))
    from neuraflow.surrogate import emulator as E
    emu = E.load("airfrans-emulator-v3")
    rng = np.random.default_rng(0)
    ds = [([float(rng.uniform(1, 6)), float(rng.uniform(2, 6)), float(rng.uniform(12, 15))],
           float(rng.uniform(0, 8)), 3e6)
          for _ in range(n)]
    for d in ds[:20]:
        emu.predict(*d)
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for d in ds:
            emu.predict(*d)
        runs.append((time.perf_counter() - t0) / n)
    return float(np.median(runs))


def stats(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def main():
    conv = json.loads((RES / "evals" / "cfd_convergence.json").read_text())
    cases = {(c["study"], c["case"]): c for c in conv["cases"] if c["curve"]["it"][0] <= 1}
    skipped = [c["case"] for c in conv["cases"] if c["curve"]["it"][0] > 1]
    env = {k: envelope(c["curve"], c["cd_final"]) for k, c in cases.items()}

    # field model v2, every verified design
    fm = json.loads((RES / "evals" / "verified24_ft-wall-e100_last_sp32k.json").read_text())["rows"]
    t_field = FIELD_MESH_S + FIELD_GPU_S
    rows_f = []
    for r in fm:
        k = (r["study"], r["name"])
        if k not in env:
            continue
        e = abs(r["cd"] / r["cd_cfd"] - 1)
        tc = time_to(*env[k], e)
        rows_f.append(dict(study=r["study"], name=r["name"], error=e, cfd_seconds=tc, speedup=tc / t_field))

    # emulator, at the designs it picked
    t_emu = time_emulator()
    rows_e = []
    for f in sorted(glob.glob(str(RES / "studies" / "*_emulator.json"))):
        study = Path(f).stem
        for v in json.loads(Path(f).read_text()).get("verifications", []):
            k = (study, v["name"])
            if k not in env or "error" not in v:
                continue
            e = abs(v["error"]["cd"])
            tc = time_to(*env[k], e)
            rows_e.append(dict(study=study, name=v["name"], error=e, cfd_seconds=tc, speedup=tc / t_emu))

    solver = [c["solver_seconds"] for c in cases.values()]
    wall = [c["wall_seconds"] for c in cases.values() if c.get("wall_seconds")]
    out = dict(
        cfd=dict(n_cases=len(cases), cores=CFD_CORES,
                 solver="OpenFOAM v2112 simpleFoam, k omega SST, 20,000 iterations",
                 left_out_resumed=skipped, solver_seconds=stats(solver), wall_seconds_with_meshing=stats(wall),
                 seconds_to_stay_within={str(lv): stats([time_to(*env[k], lv) for k in env]) for lv in conv["levels"]}),
        emulator=dict(model="airfrans-emulator (Gaussian process, ADR 0008)", seconds_per_design=t_emu,
                      timing="one design at a time, Python, laptop CPU (i7 1260P)",
                      error=stats([r["error"] for r in rows_e]),
                      cfd_seconds_to_match=stats([r["cfd_seconds"] for r in rows_e]),
                      speedup=stats([r["speedup"] for r in rows_e]), rows=rows_e),
        field_model_v2=dict(model="ft-wall-e100:last with the 32k matched surface pass", seconds_per_design=t_field,
                            timing=f"{FIELD_MESH_S:.0f} s meshing on 2 cores plus {FIELD_GPU_S} s on a T4 "
                                   "(measured October 2026)",
                            error=stats([r["error"] for r in rows_f]),
                            cfd_seconds_to_match=stats([r["cfd_seconds"] for r in rows_f]),
                            speedup=stats([r["speedup"] for r in rows_f]), rows=rows_f),
        note="CFD time to match = solver time after which the drag stays within the AI's error of the converged "
             "drag; CFD runs on 16 cores. Speed up = that time over the AI's time per design.")
    (RES / "evals" / "speed_matched_accuracy.json").write_text(json.dumps(out, indent=1))
    for key in ("emulator", "field_model_v2"):
        o = out[key]
        t_s = o["seconds_per_design"]
        print(key, f"{t_s * 1e3:.1f} ms" if t_s < 1 else f"{t_s:.1f} s",
              "| error mean", f"{100 * o['error']['mean']:.2f}%", "| CFD to match, median",
              f"{o['cfd_seconds_to_match']['median'] / 60:.1f} min",
              "| speed up median", f"{o['speedup']['median']:,.0f}",
              "range", f"{o['speedup']['min']:,.0f} to {o['speedup']['max']:,.0f}", "| n", o["error"]["n"])
    print("CFD full run: solver median", f"{np.median(solver) / 60:.1f} min,",
          "with meshing", f"{np.median(wall) / 60:.1f} min,",
          len(cases), "runs; left out", skipped)
    plot(out, env, t_emu, t_field)


def plot(out, env, t_emu, t_field):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    TEAL, GREY, NAVY, AMBER = "#21918C", "#C9CBD6", "#14123A", "#C8781E"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw={"width_ratios": [1.35, 1]})

    grid = np.logspace(-3, np.log10(3000), 400)
    E = []
    for t, e in env.values():
        E.append(np.interp(grid, t, e, left=e[0], right=e[-1]))
    E = 100 * np.array(E)
    q25, q50, q75 = np.percentile(E, [25, 50, 75], axis=0)
    ok = grid >= 0.5
    ax.fill_between(grid[ok], q25[ok], q75[ok], color=GREY, alpha=0.7, lw=0, label="OpenFOAM, middle half of 22 runs")
    ax.plot(grid[ok], q50[ok], c=NAVY, lw=1.3, label="OpenFOAM on 16 cores, median")
    em, fe = 100 * out["emulator"]["error"]["mean"], 100 * out["field_model_v2"]["error"]["mean"]
    ax.scatter([t_emu], [em], s=46, c=AMBER, zorder=5, label=f"emulator, {t_emu * 1e3:.0f} ms a design")
    ax.scatter([t_field], [fe], s=46, c=TEAL, zorder=5, label=f"field model v2, {t_field:.0f} s with meshing")
    ax.scatter([FIELD_GPU_S], [fe], s=46, facecolors="none", edgecolors=TEAL, zorder=5,
               label="field model v2, GPU pass only")
    for e, t_ai, col in ((em, t_emu, AMBER), (fe, t_field, TEAL)):
        k = np.nonzero(q50 <= e)[0]
        if len(k):
            tc = grid[k[0]]
            ax.plot([t_ai, tc], [e, e], ls=":", c=col, lw=1)
            ax.annotate(f"{tc / t_ai:,.0f}x", (np.sqrt(t_ai * tc), e), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8, color=col)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 3000)
    ax.set_ylim(0.1, 100)
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 0.1, 1, 10, 60, 600]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {60: "1 min", 600: "10 min"}.get(v, f"{v:g} s")))
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("time per design")
    ax.set_ylabel("drag error against converged CFD")
    ax.set_title("Drag error against time", fontsize=10)
    ax.legend(fontsize=6.6, frameon=False, loc="upper left")

    re_, rf = out["emulator"]["rows"], out["field_model_v2"]["rows"]
    rows = sorted(re_, key=lambda r: r["speedup"]) + sorted(rf, key=lambda r: r["speedup"])
    ys = np.arange(len(rows))
    cols = [AMBER] * len(re_) + [TEAL] * len(rf)
    bx.scatter([r["speedup"] for r in rows], ys, s=14, c=cols)
    bx.set_xscale("log")
    bx.set_xlim(1, 2e6)
    bx.set_yticks([])
    bx.axhline(len(re_) - 0.5, c=GREY, lw=0.8)
    bx.text(0.03, 0.22, f"emulator, the {len(re_)} designs\nit picked itself", transform=bx.transAxes, fontsize=7,
            color=AMBER, va="top")
    bx.text(0.42, 0.97, f"field model v2,\n{len(rf)} verified designs", transform=bx.transAxes, fontsize=7, color=TEAL,
            va="top")
    bx.set_xlabel("times faster, same drag accuracy")
    bx.set_title("Speed up, design by design", fontsize=10)
    bx.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1e3, 1e4, 1e5, 1e6]))
    ticks = {1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ticks.get(v, f"{v:g}")))
    bx.xaxis.set_minor_formatter(NullFormatter())
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = RES / "figures" / "speed_accuracy.png"
    fig.savefig(path, dpi=200)
    print("wrote", path)


if __name__ == "__main__":
    main()
