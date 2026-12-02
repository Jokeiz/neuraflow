"""Validation of the finite wing method (neuraflow.wing3d), 16 November 2026.

    python scripts/wing3d_validate.py            (AeroSandbox optional: pip install aerosandbox)

1. The textbook example of Bertin and Cummings: a 45 degree swept wing of aspect ratio 5 with four horseshoes
   per semi span gives CL_alpha = 3.443 per radian.
2. Convergence of lift slope and span efficiency with the number of strips, against the classic estimates:
   lifting line, Helmbold, Jones' edge corrected lifting surface value, DATCOM's swept wing formula.
3. An independent vortex lattice code, AeroSandbox (Sharpe, MIT), on five wings with camber, taper, sweep and
   twist, at three incidences.
4. The coupling with section polars: thin aerofoil polars must give back the lattice; the emulator's polars
   must give the lift slope of Prandtl's corrected formula a = a0 / (1 + a0 / (pi AR e)) for a straight wing.

Writes docs/results/wings3d/validation.json and ../5_Figures/Wings3D/wing_validation.png.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuraflow.wing3d import VLM, FiniteWing, SectionPolars, ThinPolars, Wing, build_lattice  # noqa: E402

OUT = ROOT / "docs" / "results" / "wings3d"
FIG = ROOT.parent / "5_Figures" / "Wings3D"


def helmbold(ar):
    return 2 * math.pi * ar / (2 + math.sqrt(ar ** 2 + 4))


def datcom(ar, sweep_half_chord_deg):
    t = math.tan(math.radians(sweep_half_chord_deg))
    return 2 * math.pi * ar / (2 + math.sqrt(ar ** 2 * (1 + t ** 2) + 4))


def jones_elliptic(ar, span, root_chord):
    a, b = span / 2, root_chord / 2              # semi axes; Ramanujan's perimeter of the ellipse
    per = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
    E = per / (2 * span)
    return 2 * math.pi * ar / (ar * E + 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    res = {}

    # 1. textbook
    sw = Wing(span=5.0, root_chord=1.0, sweep_deg=45.0)
    res["textbook_bertin_cummings"] = {"published": 3.443, "ours": VLM(build_lattice(sw, 8, 1, "uniform")).lift_slope()}
    print("textbook", res["textbook_bertin_cummings"])

    # 2. convergence
    ell = Wing(span=8.0, root_chord=4 / math.pi, planform="elliptic")
    rect = Wing(span=6.0, root_chord=1.0)
    conv = {"strips": [10, 20, 40, 80, 160], "swept45_AR5": [], "rect_AR6": [], "elliptic_AR8": [],
            "e_elliptic_glauert": [], "e_elliptic_trefftz_sum": [], "e_rect_AR6": []}
    for n in conv["strips"]:
        v = VLM(build_lattice(sw, n, 4)); conv["swept45_AR5"].append(v.lift_slope())
        v = VLM(build_lattice(rect, n, 4)); conv["rect_AR6"].append(v.lift_slope())
        s = v.solve(5.0); conv["e_rect_AR6"].append(v.efficiency(s))
        v = VLM(build_lattice(ell, n, 4)); conv["elliptic_AR8"].append(v.lift_slope())
        s = v.solve(5.0)
        conv["e_elliptic_glauert"].append(v.efficiency(s))
        conv["e_elliptic_trefftz_sum"].append(s.CL ** 2 / (math.pi * v.AR * s.CDi_trefftz))
    conv["references"] = {
        "elliptic_AR8": {"lifting_line": 2 * math.pi * 8 / 10, "helmbold": helmbold(8),
                         "jones_lifting_surface": jones_elliptic(8, 8.0, 4 / math.pi)},
        "rect_AR6": {"helmbold_datcom": helmbold(6)},
        "swept45_AR5": {"datcom": datcom(5, 45.0), "bertin_cummings_4_horseshoes": 3.443}}
    res["convergence"] = conv
    print(json.dumps({k: [round(x, 4) for x in v] for k, v in conv.items() if isinstance(v, list)}, indent=0))

    # 3. AeroSandbox
    cases = [("rectangular, AR 6, flat", dict(span=6, cr=1, ct=1, sweep=0, twist=0, digits=(0, 0, 12))),
             ("swept 45, AR 5, flat", dict(span=5, cr=1, ct=1, sweep=45, twist=0, digits=(0, 0, 12))),
             ("NACA 2412, taper 0.5, sweep 5, washout 3",
              dict(span=10, cr=1.333, ct=0.667, sweep=5, twist=-3, digits=(2, 4, 12))),
             ("NACA 4415, rectangular, AR 8", dict(span=8, cr=1, ct=1, sweep=0, twist=0, digits=(4, 4, 15))),
             ("NACA 6409, taper 0.3, sweep 20, washout 5",
              dict(span=12, cr=1.6, ct=0.48, sweep=20, twist=-5, digits=(6, 4, 9)))]
    asb_rows = []
    try:
        import aerosandbox as asb
        res["aerosandbox_version"] = asb.__version__
        for name, c in cases:
            s = c["span"] / 2
            xt = 0.25 * c["cr"] + s * math.tan(math.radians(c["sweep"])) - 0.25 * c["ct"]
            af = "naca%d%d%02d" % tuple(int(round(d)) for d in c["digits"])
            aw = asb.Wing(name="w", symmetric=True, xsecs=[
                asb.WingXSec(xyz_le=[0, 0, 0], chord=c["cr"], twist=0, airfoil=asb.Airfoil(af)),
                asb.WingXSec(xyz_le=[xt, s, 0], chord=c["ct"], twist=c["twist"], airfoil=asb.Airfoil(af))])
            ap = asb.Airplane(wings=[aw], s_ref=aw.area(), c_ref=aw.mean_aerodynamic_chord(), b_ref=aw.span())
            mw = Wing(span=c["span"], root_chord=c["cr"], taper=c["ct"] / c["cr"], sweep_deg=c["sweep"],
                      twist_tip_deg=c["twist"], root_section=c["digits"])
            v = VLM(build_lattice(mw, 80, 6))
            for a in (0.0, 4.0, 8.0):
                r = asb.VortexLatticeMethod(airplane=ap, op_point=asb.OperatingPoint(velocity=10, alpha=a),
                                            spanwise_resolution=40, chordwise_resolution=6).run()
                o = v.solve(a)
                asb_rows.append({"wing": name, "alpha": a, "CL_asb": float(r["CL"]), "CDi_asb": float(r["CD"]),
                                 "CL_ours": o.CL, "CDi_ours": o.CDi, "CDi_ours_near_field": o.CDi_near})
                print(name, a, round(float(r["CL"]), 4), round(o.CL, 4), round(float(r["CD"]), 5), round(o.CDi, 5))
    except ImportError:
        res["aerosandbox_version"] = None
    res["aerosandbox"] = asb_rows

    # 4. coupling
    w = Wing(span=12.0, root_chord=1.6, taper=0.5, twist_tip_deg=-2.0, root_section=(0, 0, 12))
    fw = FiniteWing(w, polars=ThinPolars(), speed=50.0)
    r, s = fw.solve(4.0), fw.vlm.solve(4.0)
    res["coupling_thin_consistency"] = {"CL_coupled": r.CL, "CL_lattice": s.CL,
                                        "CDi_coupled": r.CDi, "CDi_lattice": s.CDi}
    pol = SectionPolars()
    # lifting line: 1 / a = 1 / a0 + (1 + tau) / (pi AR), and the planform term is the same for any section, so
    # the coupled slope must satisfy 1 / a = 1 / a0 + (1 / a_lattice - 1 / (2 pi)) with the thin section lattice
    rows = []
    for span, digits in ((16.0, (0, 0, 12)), (10.0, (0, 0, 12)), (8.0, (2, 4, 12))):
        straight = Wing(span=span, root_chord=1.0, root_section=digits)
        fs = FiniteWing(straight, polars=pol, speed=50.0, n_span=60, n_chord=4)
        r0, r4 = fs.solve(0.0), fs.solve(4.0)
        slope3d = (r4.CL - r0.CL) / math.radians(4.0)
        c0 = pol([digits], [0.0], [50.0 / 1.56e-5])[0][0]
        c4 = pol([digits], [4.0], [50.0 / 1.56e-5])[0][0]
        a0 = (c4 - c0) / math.radians(4.0)
        a_lat = fs.vlm.lift_slope()
        rows.append({"aspect_ratio": straight.aspect_ratio, "section": list(digits), "section_slope": a0,
                     "lattice_slope_thin": a_lat, "coupled_slope": slope3d,
                     "lifting_line_relation": 1.0 / (1.0 / a0 + (1.0 / a_lat - 1.0 / (2.0 * math.pi)))})
    res["coupling_lifting_line"] = rows
    print("lifting line relation", [(round(r["coupled_slope"], 4), round(r["lifting_line_relation"], 4)) for r in rows])

    # loading of a tapered, twisted wing: lattice with thin polars against the emulator's polars
    wt = Wing(span=12.0, root_chord=1.6, taper=0.5, twist_tip_deg=-2.0, root_section=(2, 4, 12))
    ft = FiniteWing(wt, polars=pol, speed=50.0, n_span=60)
    rr = ft.at_lift(0.5)
    fthin = FiniteWing(wt, polars=ThinPolars(), speed=50.0, n_span=60, vlm=ft.vlm).at_lift(0.5)
    res["loading_example"] = {"wing": wt.to_dict(), "real": rr.to_dict(), "thin": fthin.to_dict()}
    (OUT / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    figure(res)
    print("wrote", OUT / "validation.json")


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4))
    c = res["convergence"]
    n = c["strips"]
    a = ax[0, 0]
    for key, col, lab in (("elliptic_AR8", "#21918c", "elliptic, AR 8"), ("rect_AR6", "#3b528b", "rectangular, AR 6"),
                          ("swept45_AR5", "#e0a12b", "45 degree swept, AR 5")):
        a.plot(n, c[key], "o-", c=col, label=lab, ms=4)
    r = c["references"]
    a.axhline(r["elliptic_AR8"]["jones_lifting_surface"], c="#21918c", ls="--", lw=0.9)
    a.axhline(r["rect_AR6"]["helmbold_datcom"], c="#3b528b", ls=":", lw=0.9)
    a.axhline(r["swept45_AR5"]["datcom"], c="#e0a12b", ls=":", lw=0.9)
    a.scatter([8], [res["textbook_bertin_cummings"]["ours"]], marker="*", s=90, c="k", zorder=5,
              label="Bertin and Cummings example (3.443)")
    a.set_xscale("log"); a.set_xlabel("strips across the span"); a.set_ylabel("lift slope, per radian")
    a.set_title("Lift slope against the lattice (dashed: Jones; dotted: DATCOM)", fontsize=9)
    a.legend(fontsize=7.5, frameon=False)
    a = ax[0, 1]
    a.plot(n, c["e_elliptic_trefftz_sum"], "o-", c="#9095a3", label="elliptic, discrete Trefftz sum", ms=4)
    a.plot(n, c["e_elliptic_glauert"], "o-", c="#21918c", label="elliptic, Glauert series (used)", ms=4)
    a.plot(n, c["e_rect_AR6"], "o-", c="#3b528b", label="rectangular AR 6, Glauert series", ms=4)
    a.axhline(1.0, c="k", lw=0.7)
    a.set_xscale("log"); a.set_xlabel("strips across the span"); a.set_ylabel("span efficiency e")
    a.set_title("Induced drag: span efficiency against the lattice", fontsize=9); a.legend(fontsize=7.5, frameon=False)
    a = ax[1, 0]
    rows = res["aerosandbox"]
    if rows:
        cl_a = [x["CL_asb"] for x in rows]; cl_o = [x["CL_ours"] for x in rows]
        cd_a = [x["CDi_asb"] for x in rows]; cd_o = [x["CDi_ours"] for x in rows]
        a.scatter(cl_a, cl_o, s=18, c="#21918c", label="lift coefficient")
        lim = [min(cl_a + cl_o) - 0.05, max(cl_a + cl_o) + 0.05]
        a.plot(lim, lim, c="k", lw=0.7)
        a.set_xlabel("AeroSandbox"); a.set_ylabel("this work")
        a.set_title("Against AeroSandbox's lattice: lift", fontsize=9)
        ins = a.inset_axes([0.58, 0.1, 0.38, 0.38])
        ins.scatter(cd_a, cd_o, s=10, c="#e0a12b"); m = max(cd_a + cd_o) * 1.05
        ins.plot([0, m], [0, m], c="k", lw=0.6); ins.set_title("induced drag", fontsize=7); ins.tick_params(labelsize=6)
    a = ax[1, 1]
    le = res["loading_example"]
    for key, col, lab, lw in (("thin", "#c3c7d1", "lattice, thin aerofoil sections", 4.0),
                              ("real", "#21918c", "with the emulator's sections", 1.4)):
        st = le[key]["strips"]
        y = np.array(st["y"]); ch = np.array(st["chord"]); cl = np.array(st["cl"])
        k = y >= 0
        cbar = le["wing"]["area"] / le["wing"]["span"]
        a.plot(y[k] / (le["wing"]["span"] / 2), (cl * ch / cbar)[k], c=col, label=lab, lw=lw)
        a.plot(y[k] / (le["wing"]["span"] / 2), cl[k], c=col, ls="--", lw=lw * 0.7)
    eta = np.linspace(0, 1, 100)
    CL = le["real"]["CL"]
    a.plot(eta, 4 / math.pi * CL * np.sqrt(1 - eta ** 2), c="k", lw=0.7, ls=":", label="elliptic loading, same lift")
    a.set_xlabel("spanwise position, tip at 1"); a.set_ylabel("c cl / mean chord (solid); local cl (dashed)")
    a.set_title("Span loading at CL 0.5: taper 0.5, 2 degrees washout, NACA 2412", fontsize=9)
    a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "wing_validation.png", dpi=200)


if __name__ == "__main__":
    main()
