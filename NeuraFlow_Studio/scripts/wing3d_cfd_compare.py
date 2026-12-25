"""D1: the winning wing in 3D CFD against the strip method that chose it.

    python scripts/wing3d_status.py winner_coarse --fetch      (and winner_medium), then --local <folder>
    python scripts/wing3d_cfd_compare.py [--point climb]

Reads docs/results/wings3d/cfd_winner_<grid>[_climb].json (services/workers/wing3d_app.py) and the strip method's
solution of the same wing at the same incidence (design_study.json, detail.winner_cruise or winner_climb); writes
docs/results/wings3d/cfd_check[_climb].json and docs/results/figures/wing3d_cfd_check[_climb].png.

The grids differ by a factor of sqrt 2 in every cell size. With two of them the order of convergence cannot be
measured, so the trend is reported as it is, with the value a first order and a second order extrapolation would
give as a range, not as a result. With three (the fine grid finished on 19 December and was read on 25 December
2026) the order is measured, the value on a perfect grid is extrapolated with it, and the fine grid gets an
uncertainty: the grid convergence index of Roache with the safety factor 1.25 used for three grids (Celik et al.,
Journal of Fluids Engineering 130, 2008).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W3 = ROOT / "docs" / "results" / "wings3d"
FIGS = ROOT / "docs" / "results" / "figures"
GRIDS = ("coarse", "medium", "fine")
RATIO = math.sqrt(2.0)


def load_grid(name: str, point: str = "cruise") -> dict | None:
    p = W3 / (f"cfd_winner_{name}.json" if point == "cruise" else f"cfd_winner_{name}_{point}.json")
    return json.loads(p.read_text()) if p.exists() else None


def summary(res: dict) -> dict:
    """Totals from forceCoeffs1 (the mean of the last 200 iterations), their pressure and viscous parts from the
    solver log, the loading and y+ from the wall surface."""
    fc, s, split = res["force_coeffs"], res.get("surface", {}), res.get("force_split") or {}
    case = res["case"]
    cd, cl = split.get("Cd", {}), split.get("Cl", {})
    return {"cells": res.get("mesh", {}).get("cells"), "surface_cell_m": case["surface_cell"],
            "first_layer_m": case["first_layer"], "layers": res.get("layers"),
            "max_non_ortho": res.get("mesh", {}).get("max_non_ortho"),
            "max_skewness": res.get("mesh", {}).get("max_skewness"),
            "iterations": res.get("iterations"), "wall_seconds": res.get("wall_seconds"),
            "CL": fc["Cl"]["mean"], "CD": fc["Cd"]["mean"],
            "CL_band_rel": fc["Cl"]["band_rel"], "CD_band_rel": fc["Cd"]["band_rel"],
            "CD_pressure": cd.get("pressure"), "CD_viscous": cd.get("viscous"), "CL_viscous": cl.get("viscous"),
            "CL_pressure_surface": s.get("CL_pressure"), "CD_viscous_tangential_shear": s.get("CD_viscous_tangential"),
            "y_plus": s.get("y_plus")}


def extrapolate(fine: float, coarse: float) -> dict:
    """Richardson's estimate for orders one and two; with two grids neither order is known."""
    out = {}
    for p in (1, 2):
        out[f"order_{p}"] = fine + (fine - coarse) / (RATIO ** p - 1.0)
    return out


def grid_convergence(coarse: float, medium: float, fine: float, ratio: float = RATIO, safety: float = 1.25) -> dict:
    """The observed order of convergence of one quantity on three grids, its value extrapolated to a perfect grid
    and the grid convergence index of the fine and the medium grid (relative, so 0.03 reads as 3 percent).

    kind says how the three values behave: monotone (the only case where the rest means anything), oscillatory or
    diverging. asymptotic is true when the observed order lies between first and second order, the range of the
    schemes and wall functions used here (0.9 to 2.2 allows for the noise in three values). The usual ratio of the
    two indices is no check at all here: with the order taken from the same three grids it is always near one."""
    d_cm, d_mf = coarse - medium, medium - fine
    if d_mf == 0.0 or d_cm == 0.0:
        return {"kind": "flat"}
    s = d_cm / d_mf
    if s <= 0:
        return {"kind": "oscillatory", "change_ratio": s}
    if s <= 1:
        return {"kind": "diverging", "change_ratio": s}
    order = math.log(s) / math.log(ratio)
    gain = ratio ** order - 1.0
    return {"kind": "monotone", "change_ratio": s, "order": order, "asymptotic": 0.9 <= order <= 2.2,
            "extrapolated": fine + (fine - medium) / gain,
            "gci_fine": safety * abs(d_mf / fine) / gain, "gci_medium": safety * abs(d_cm / medium) / gain,
            "safety_factor": safety}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="cruise", choices=("cruise", "climb"))
    point = ap.parse_args(argv).point
    suffix = "" if point == "cruise" else f"_{point}"
    study = json.loads((W3 / "design_study.json").read_text())
    cruise = study["detail"][f"winner_{point}"]
    strip = {k: cruise[k] for k in ("alpha_deg", "CL", "CD", "CDi", "CDp", "e")}
    grids = {g: load_grid(g, point) for g in GRIDS}
    grids = {g: r for g, r in grids.items() if r}
    if not grids:
        raise SystemExit("no CFD result yet: fetch them with scripts/wing3d_status.py <label> --fetch")
    out = {"wing": cruise["wing"], "point": point,
           "flight": {"alpha_deg": strip["alpha_deg"], "speed": study["scenario"]["speed"],
                      "reynolds_mean_chord": study["scenario"]["reynolds_mean_chord"],
                      "cl_target": study["scenario"][f"cl_{point}"]},
           "strip_method": strip, "grids": {g: summary(r) for g, r in grids.items()},
           "solver": "OpenFOAM v2112 simpleFoam, k omega SST, Spalding wall function, half wing with a symmetry "
                     "plane, snappyHexMesh with prism layers (neuraflow.wing3d.cfd3d)",
           "grid_ratio": RATIO}
    for sm in out["grids"].values():
        sm["CL_vs_strip"] = sm["CL"] / strip["CL"] - 1.0
        sm["CD_vs_strip"] = sm["CD"] / strip["CD"] - 1.0
    if "coarse" in grids and "medium" in grids:
        c, m = out["grids"]["coarse"], out["grids"]["medium"]
        out["trend"] = {"CL_change": m["CL"] / c["CL"] - 1.0, "CD_change": m["CD"] / c["CD"] - 1.0,
                        "CL_extrapolated": extrapolate(m["CL"], c["CL"]),
                        "CD_extrapolated": extrapolate(m["CD"], c["CD"])}
        for k in ("CL", "CD"):
            ex = out["trend"][f"{k}_extrapolated"]
            out["trend"][f"{k}_extrapolated_vs_strip"] = {o: v / strip[k] - 1.0 for o, v in ex.items()}
    if all(g in grids for g in GRIDS):
        c, m, fg = (out["grids"][g] for g in GRIDS)
        out["convergence"] = {}
        for k in ("CL", "CD"):
            cv = grid_convergence(c[k], m[k], fg[k])
            if "extrapolated" in cv:
                cv["extrapolated_vs_strip"] = cv["extrapolated"] / strip[k] - 1.0
            cv["change_medium_to_fine"] = fg[k] / m[k] - 1.0
            out["convergence"][k] = cv
    # span loading: c cl over the half span, the strip method's strips and the CFD's bins
    s = cruise["strips"]
    y, c_cl = np.asarray(s["y"]), np.asarray(s["chord"]) * np.asarray(s["cl"])
    half = y > 0
    out["span_loading"] = {"strip": {"y": y[half].tolist(), "c_cl": c_cl[half].tolist()}}
    for g, r in grids.items():
        sp = r.get("surface", {}).get("span")
        if sp:
            out["span_loading"][g] = {"y": sp["y"], "c_cl": sp["c_cl"]}
            # the CFD loading at the strip method's stations, for one number: the mean difference over the span
            yc, lc = np.asarray(sp["y"]), np.asarray(sp["c_cl"])
            inner = y[half] < yc.max()
            ref = c_cl[half][inner]
            diff = np.interp(y[half][inner], yc, lc) - ref
            out["grids"][g]["span_loading_rms_vs_strip"] = float(np.sqrt(np.mean(diff ** 2)) / np.mean(ref))
    (W3 / f"cfd_check{suffix}.json").write_text(json.dumps(out, indent=1))
    figure(out, suffix)
    keys = ("cells", "CL", "CD", "CL_vs_strip", "CD_vs_strip", "CD_pressure", "CD_viscous")
    brief = {g: {k: sm.get(k) for k in keys} for g, sm in out["grids"].items()}
    print(json.dumps({"strip": strip, "grids": brief, "trend": out.get("trend"),
                      "convergence": out.get("convergence")}, indent=1))


def figure(out: dict, suffix: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sl = out["span_loading"]
    cm = out["wing"]["area"] / out["wing"]["span"]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].plot(sl["strip"]["y"], np.asarray(sl["strip"]["c_cl"]) / cm, color="black", lw=1.4,
               label="strip method (vortex lattice and section polars)")
    styles = {"coarse": dict(color="#9aa5b1", marker="o", ms=3, lw=0.8),
              "medium": dict(color="#5d8aa8", marker="s", ms=3, lw=0.8),
              "fine": dict(color="#1b4f72", marker="D", ms=2.6, lw=0.8)}
    if "fine" not in sl:
        styles["medium"]["color"] = "#1b4f72"          # with two grids the medium one is the result
    for g in GRIDS:
        if g in sl:
            ax[0].plot(sl[g]["y"], np.asarray(sl[g]["c_cl"]) / cm, label=f"3D CFD, {g} grid", **styles[g])
    ax[0].set_xlabel("distance from the root, m")
    ax[0].set_ylabel("span loading c cl / mean chord")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(f"Span loading at the {out['point']} incidence", fontsize=10)
    shown = [g for g in GRIDS if g in out["grids"]]
    labels = ["strip method"] + [f"CFD {g}" for g in shown]
    cl = [out["strip_method"]["CL"]] + [out["grids"][g]["CL"] for g in shown]
    cd = [out["strip_method"]["CD"]] + [out["grids"][g]["CD"] for g in shown]
    colours = ["black"] + [styles[g]["color"] for g in shown]
    cv = (out.get("convergence") or {}).get("CD", {})
    if cv.get("extrapolated"):                         # the value on a perfect grid, with the fine grid's uncertainty
        labels, colours = labels + ["perfect\ngrid"], colours + ["white"]
        cl, cd = cl + [out["convergence"]["CL"].get("extrapolated", float("nan"))], cd + [cv["extrapolated"]]
    x = np.arange(len(labels))
    ax[1].bar(x, np.asarray(cd) * 1e4, color=colours, edgecolor="black", lw=0.8)
    if cv.get("extrapolated"):
        err = cv["gci_fine"] * out["grids"]["fine"]["CD"] * 1e4
        ax[1].errorbar([x[-1]], [cd[-1] * 1e4], yerr=err, color="black", lw=1, capsize=4)
    for i, (a, b) in enumerate(zip(cl, cd)):
        last = cv.get("extrapolated") and i == len(cd) - 1
        ax[1].text(i, b * 1e4 + 3 + (err if last else 0), f"CL {a:.3f}", ha="center", fontsize=7)
    labels = [lab.replace("CFD ", "CFD\n").replace("strip method", "strip\nmethod") for lab in labels]
    ax[1].set_xticks(x, labels, fontsize=8)
    ax[1].set_ylim(0, 1.12e4 * max(cd))
    ax[1].set_ylabel("drag coefficient x 10^4")
    ax[1].set_title("Lift and drag", fontsize=10)
    for a in ax:
        a.grid(color="#eaecee", lw=0.5)
        a.set_axisbelow(True)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"wing3d_cfd_check{suffix}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
