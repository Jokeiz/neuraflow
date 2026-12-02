"""A wing design study with the sections our CFD verified (16 November 2026).

    python scripts/wing3d_design_study.py [--quick]

The wing: span 12 m, area 14.4 m^2 (aspect ratio 10), flying at 51 m/s in the benchmark's air, so that the
mean chord's Reynolds number is 3.9 million and every strip of every wing in the study stays inside the
benchmark's range of 2 to 6 million (which sets the lower limit of the taper ratio, 0.35).

Two flight conditions: cruise at CL 0.5 and climb at CL 1.0. The objective is the wing's drag at cruise,
induced plus profile; the climb condition is a constraint that a designer would impose: at CL 1.0 every strip
must stay inside the data (effective incidence below 13 degrees, two degrees short of the end of the benchmark's
range) and the largest effective incidence must sit on the inner 60 percent of the semi span, so that a stall
would begin inboard and not at the tips, where it costs roll control.

Design variables: the section (eight study winners verified by our CFD, and two classic sections as baselines),
the taper ratio (0.35 to 1) and a linear washout (0 to 6 degrees). The root incidence is solved for each lift.

Three rankings: cruise drag; climb drag; and a mission figure, the time weighted drag per unit weight
0.8 CD/CL at cruise + 0.2 CD/CL at climb (the inverse of a mission lift to drag ratio). Both lift coefficients
are flown at the same Reynolds number, as if at two weights, which keeps every strip inside the data.

Writes docs/results/wings3d/design_study.json and figures in ../5_Figures/Wings3D.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuraflow.wing3d import VLM, FiniteWing, SectionPolars, Wing, build_lattice  # noqa: E402

OUT = ROOT / "docs" / "results" / "wings3d"
FIG = ROOT.parent / "5_Figures" / "Wings3D"
SPAN, AREA, SPEED, NU = 12.0, 14.4, 51.0, 1.56e-5
CL_CRUISE, CL_CLIMB = 0.5, 1.0
AEFF_MAX, ETA_STALL_MAX = 13.0, 0.6

# the recommended design of each study, as verified by our CFD (docs/results/studies), and two baselines
SECTIONS = [
    ("A", (5.147, 3.066, 12.029), "max L/D at Cl 0.5, Re 3 M: CFD Cl 1.307, Cd 0.01475 at 7.70 deg"),
    ("B", (5.099, 3.294, 12.226), "min Cd at Cl 0.9, Re 3 M: CFD Cl 0.906, Cd 0.01146 at 3.64 deg"),
    ("C", (3.776, 3.235, 12.125), "min Cd at Cl 1.2, Re 3 M: CFD Cl 1.204, Cd 0.01382 at 7.88 deg"),
    ("D", (3.768, 7.274, 0.0, 12.078), "five digit, min Cd at Cl 0.9: CFD Cl 0.912, Cd 0.01156 at 4.80 deg"),
    ("E", (5.936, 3.442, 11.989), "max L/D at Cl 0.5, Re 5 M: CFD Cl 1.315, Cd 0.01325 at 6.73 deg"),
    ("F", (5.123, 2.03, 15.035), "max L/D, thickness 15 percent, Re 2 M: CFD Cl 1.211, Cd 0.01681 at 7.45 deg"),
    ("G", (5.948, 2.379, 13.853), "min Cd at Cl 1.0, Re 6 M: CFD Cl 1.052, Cd 0.01145 at 4.41 deg"),
    ("H", (0.354, 2.213, 12.284),
     "min Cd at Cl 1.0, Re 6 M, refitted calibrator: CFD Cl 1.057, Cd 0.01201 at 9.56 deg"),
    # 21 November: the study the wing asked for, least drag at the lift its sections work at in cruise
    ("I", (2.897, 3.246, 12.115), "min Cd at Cl 0.55, Re 4 M, for this wing's cruise: CFD Cl 0.555, Cd 0.00938 "
     "at 2.36 deg"),
    ("NACA 2412", (2.0, 4.0, 12.0), "baseline, not verified by our CFD"),
    ("NACA 4412", (4.0, 4.0, 12.0), "baseline, not verified by our CFD"),
]


def wing_for(taper, washout, digits, name=""):
    cr = 2 * AREA / (SPAN * (1 + taper))
    return Wing(span=SPAN, root_chord=cr, taper=taper, twist_tip_deg=-washout, root_section=digits, name=name)


def evaluate(fw):
    """Cruise and climb results of one wing, with the climb constraints."""
    cr = fw.at_lift(CL_CRUISE, alpha0=1.0)
    cl = fw.at_lift(CL_CLIMB, alpha0=6.0)
    a = np.asarray(cl.strips["alpha_eff"])
    y = np.asarray(cl.strips["y"])
    k = int(np.argmax(a))
    eta_max = abs(y[k]) / (SPAN / 2)
    ok = (cr.all_in_range and cl.all_in_range and float(a.max()) <= AEFF_MAX and eta_max <= ETA_STALL_MAX
          and cr.converged and cl.converged)
    mission = 0.8 * cr.CD / CL_CRUISE + 0.2 * cl.CD / CL_CLIMB
    return {"cruise": {"alpha": cr.alpha_deg, "CD": cr.CD, "CDi": cr.CDi, "CDp": cr.CDp, "LD": cr.LD, "e": cr.e,
                       "in_range": cr.all_in_range},
            "climb": {"alpha": cl.alpha_deg, "CD": cl.CD, "CDi": cl.CDi, "CDp": cl.CDp, "LD": cl.LD,
                      "aeff_max": float(a.max()), "eta_aeff_max": eta_max, "in_range": cl.all_in_range},
            "mission_D_over_W": mission, "mission_LD": 1.0 / mission, "feasible": bool(ok)}, cr, cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--post", action="store_true",
                    help="reuse the rows of the last run; redo rankings, details, figures")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if a.figures_only:
        figures(json.loads((OUT / "design_study.json").read_text()))
        return
    tapers = np.round(np.arange(0.35, 1.0001, 0.05 if not a.quick else 0.15), 3)
    washouts = np.round(np.arange(0.0, 6.0001, 0.5 if not a.quick else 2.0), 3)
    pol = SectionPolars()
    t0 = time.time()
    for _, d, _ in SECTIONS:
        pol.table(d)
    print(f"polars tabulated in {time.time() - t0:.1f} s")
    t0 = time.time()
    if a.post:
        prev = json.loads((OUT / "design_study.json").read_text())
        rows = prev["rows"]
        tapers, washouts = np.array(prev["scenario"]["tapers"]), np.array(prev["scenario"]["washouts"])
        t0 -= prev["scenario"]["seconds"]
    else:
        rows = []
        for lam in tapers:
            for wo in washouts:
                geom = wing_for(float(lam), float(wo), (0.0, 0.0, 12.0))
                vlm = VLM(build_lattice(geom, n_span=40, n_chord=4, camber=False))
                for label, digits, _ in SECTIONS:
                    fw = FiniteWing(wing_for(float(lam), float(wo), digits), polars=pol, speed=SPEED, nu=NU, vlm=vlm)
                    r, _, _ = evaluate(fw)
                    rows.append({"section": label, "taper": float(lam), "washout": float(wo), **r})
            print(f"taper {lam:.2f} done, {time.time() - t0:.0f} s", flush=True)
    best = {}
    for label, digits, note in SECTIONS:
        feas = [r for r in rows if r["section"] == label and r["feasible"]]
        allr = [r for r in rows if r["section"] == label]
        best[label] = {"digits": list(digits), "note": note, "n_feasible": len(feas), "n": len(allr),
                       "best": min(feas, key=lambda r: r["cruise"]["CD"]) if feas else None,
                       "best_climb": min(feas, key=lambda r: r["climb"]["CD"]) if feas else None,
                       "best_mission": min(feas, key=lambda r: r["mission_D_over_W"]) if feas else None}
    have = [k for k in best if best[k]["best"]]
    order = sorted(have, key=lambda k: best[k]["best"]["cruise"]["CD"])
    order_climb = sorted(have, key=lambda k: best[k]["best_climb"]["climb"]["CD"])
    order_mission = sorted(have, key=lambda k: best[k]["best_mission"]["mission_D_over_W"])
    # the wing shown in detail is the best one with a section our CFD verified (the baselines are for comparison)
    winner = next(k for k in order_mission if len(k) == 1)
    for k in best:                      # the detailed wing of each section is its best mission wing
        best[k]["best"] = best[k]["best_mission"] if best[k]["best_mission"] else best[k]["best"]
    # reference wings: rectangular and untwisted with the baseline section, and the winner's section on the
    # same plain planform, so the gains of section and planform can be told apart
    ref = {}
    for tag, lam, wo, lab in (("baseline_rect_2412", 1.0, 0.0, "NACA 2412"), ("winner_section_rect", 1.0, 0.0, winner)):
        digits = dict((s[0], s[1]) for s in SECTIONS)[lab]
        fw = FiniteWing(wing_for(lam, wo, digits), polars=pol, speed=SPEED, nu=NU, n_span=40, n_chord=4)
        r, cr, cl = evaluate(fw)
        ref[tag] = {"section": lab, "taper": lam, "washout": wo, **r}
    # the winning wing in detail, at a finer lattice, for figures, the web app and the renders
    bw = best[winner]["best"]
    digits = dict((s[0], s[1]) for s in SECTIONS)[winner]
    fine = FiniteWing(wing_for(bw["taper"], bw["washout"], digits, name=f"study winner, section {winner}"),
                      polars=pol, speed=SPEED, nu=NU, n_span=80, n_chord=6)
    _, cr, cl = evaluate(fine)
    base = FiniteWing(wing_for(1.0, 0.0, (2.0, 4.0, 12.0), name="rectangular NACA 2412"), polars=pol, speed=SPEED,
                      nu=NU, n_span=80, n_chord=6)
    _, bcr, bcl = evaluate(base)
    # tapered without washout: where the loading peaks and where a stall would start
    nowash = FiniteWing(wing_for(bw["taper"], 0.0, digits), polars=pol, speed=SPEED, nu=NU, n_span=80, n_chord=6)
    _, ncr, ncl = evaluate(nowash)
    out = {"scenario": {"span": SPAN, "area": AREA, "aspect_ratio": SPAN ** 2 / AREA, "speed": SPEED, "nu": NU,
                        "reynolds_mean_chord": SPEED * AREA / SPAN / NU, "cl_cruise": CL_CRUISE, "cl_climb": CL_CLIMB,
                        "aeff_max": AEFF_MAX, "eta_stall_max": ETA_STALL_MAX, "polars": pol.name,
                        "tapers": tapers.tolist(), "washouts": washouts.tolist(), "lattice": "40 strips x 4 panels",
                        "seconds": time.time() - t0},
           "sections": best, "ranking": order_mission, "ranking_cruise": order, "ranking_climb": order_climb,
           "winner": winner, "overall_best": order_mission[0], "references": ref, "rows": rows,
           "detail": {"winner_cruise": cr.to_dict(), "winner_climb": cl.to_dict(),
                      "baseline_cruise": bcr.to_dict(), "baseline_climb": bcl.to_dict(),
                      "winner_no_washout_cruise": ncr.to_dict(), "winner_no_washout_climb": ncl.to_dict()}}
    (OUT / "design_study.json").write_text(json.dumps(out, indent=1, default=float))
    print("cruise ranking", [(k, round(best[k]["best_mission"] and min(
        (r for r in rows if r["section"] == k and r["feasible"]), key=lambda r: r["cruise"]["CD"])["cruise"]["CD"], 5))
        for k in order])
    print("climb ranking", [(k, round(best[k]["best_climb"]["climb"]["CD"], 5)) for k in order_climb])
    print("mission ranking", [(k, round(best[k]["best_mission"]["mission_LD"], 2), best[k]["best_mission"]["taper"],
                               best[k]["best_mission"]["washout"]) for k in order_mission])
    print("references", {k: (round(v["cruise"]["CD"], 5), v["feasible"]) for k, v in ref.items()})
    figures(out)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    sc, rows, win = out["scenario"], out["rows"], out["winner"]
    T, W = sc["tapers"], sc["washouts"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
    # 1. map of the winner's section
    Z = np.full((len(W), len(T)), np.nan)
    F = np.zeros_like(Z, dtype=bool)
    for r in rows:
        if r["section"] == win:
            i, j = W.index(r["washout"]), T.index(r["taper"])
            Z[i, j] = 1e4 * r["cruise"]["CD"]
            F[i, j] = r["feasible"]
    a = ax[0]
    cs = a.contourf(T, W, Z, levels=14, cmap="viridis")
    a.contour(T, W, F.astype(float), levels=[0.5], colors="w", linewidths=1.6)
    a.contourf(T, W, (~F).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    b = out["sections"][win]["best"]
    a.plot(b["taper"], b["washout"], "*", c="#fde725", ms=14, mec="k")
    fig.colorbar(cs, ax=a, label="cruise drag, counts (CD x 10,000)")
    a.set_xlabel("taper ratio"); a.set_ylabel("washout, degrees")
    a.set_title(f"Section {win}: cruise drag at CL 0.5\n(hatched: fails the climb rules)", fontsize=9)
    # 2. best feasible cruise L/D for each section, with its profile and induced drag
    a = ax[1]
    order = out["ranking"]
    cdi = [1e4 * out["sections"][k]["best"]["cruise"]["CDi"] for k in order]
    cdp = [1e4 * out["sections"][k]["best"]["cruise"]["CDp"] for k in order]
    yy = np.arange(len(order))[::-1]
    a.barh(yy, cdp, color="#21918c", label="profile drag")
    a.barh(yy, cdi, left=cdp, color="#e0a12b", label="induced drag")
    for y_, k, p, i in zip(yy, order, cdp, cdi):
        a.text(p + i + 3, y_, f"{out['sections'][k]['best']['mission_LD']:.2f}", va="center", fontsize=7.5)
    a.set_yticks(yy); a.set_yticklabels(order)
    a.set_xlabel("cruise drag of that wing, counts")
    a.set_title("Best wing for each section, ranked by mission L/D\n(the number after each bar)", fontsize=9)
    a.set_xlim(0, max(p + i for p, i in zip(cdp, cdi)) * 1.9)
    a.legend(fontsize=7.5, frameon=False, loc="lower right")
    # 3. effective incidence along the span at climb: the winner, the same planform without washout, the baseline
    a = ax[2]
    det = out["detail"]
    for key, col, lab in (("baseline_climb", "#9095a3", "rectangular NACA 2412"),
                          ("winner_no_washout_climb", "#e0a12b", "winner's planform, no washout"),
                          ("winner_climb", "#21918c", "study winner")):
        st = det[key]["strips"]
        y = np.array(st["y"]); k = y >= 0
        a.plot(y[k] / (SPAN / 2), np.array(st["alpha_eff"])[k], c=col, label=lab)
    a.axhline(AEFF_MAX, c="k", ls=":", lw=0.8)
    a.axvline(ETA_STALL_MAX, c="k", ls="--", lw=0.6)
    a.text(0.02, AEFF_MAX + 0.25, f"climb limit, {AEFF_MAX:.0f} degrees", fontsize=7.5)
    a.text(ETA_STALL_MAX + 0.015, 10.6, f"peak must lie\ninboard of {ETA_STALL_MAX:.1f}", fontsize=7.5)
    a.set_xlabel("spanwise position, tip at 1"); a.set_ylabel("effective incidence, degrees")
    a.set_title("Climb at CL 1.0: where would a stall start?", fontsize=9)
    a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "wing_design_study.png", dpi=200)


if __name__ == "__main__":
    main()
