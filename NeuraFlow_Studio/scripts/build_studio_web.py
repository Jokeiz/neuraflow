"""Bundle the Studio's real results for the web app (web/studio/data/data.js).

Everything the app shows comes from files in this repository: the emulator artefact, the study
results with their CFD verifications, the evaluations of the surrogates, training histories and
the car model results. The bundle is a script (window.NF_DATA = ...), so the app opens straight
from the folder without a server.

    python scripts/build_studio_web.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.surrogate.emulator import load  # noqa: E402

STUDIES = [
    ("A", "maxLD_Re3e6_t12_cl05", "field surrogate"),
    ("B", "minCd_Re3e6_t12_cl09_chance", "field surrogate"),
    ("C", "minCd_Re3e6_t12_cl12_chance", "field surrogate"),
    ("A", "maxLD_Re3e6_t12_cl05_emulator", "emulator"),
    ("B", "minCd_Re3e6_t12_cl09_emulator", "emulator"),
    ("C", "minCd_Re3e6_t12_cl12_emulator", "emulator"),
    ("D", "minCd_Re3e6_t12_cl09_5digit_emulator", "emulator"),
    ("E", "maxLD_Re5e6_t12_cl05_emulator", "emulator"),
    ("F", "max_ld_re2e6_t15_v3", "field model v3"),          # 14 November 2026, screened by field model v3
    ("G", "min_cd_re6e6_cl10_v3", "field model v3"),
    ("H", "min_cd_re6e6_cl10_v3_cal2", "field model v3"),     # study G's region with the refitted calibrator
    ("I", "minCd_Re4e6_t12_cl055_emulator", "emulator"),      # 21 November: a section for the finite wing's cruise
]
TITLES = {"A": "Maximum lift to drag", "B": "Minimum drag at lift 0.9", "C": "Minimum drag at lift 1.2",
          "D": "Minimum drag at lift 0.9, five digit sections", "E": "Maximum lift to drag at Re 5 million",
          "F": "Maximum lift to drag, thick sections at Re 2 million", "G": "Minimum drag at lift 1.0 at Re 6 million",
          "H": "Minimum drag at lift 1.0 at Re 6 million, refitted calibrator",
          "I": "Minimum drag at lift 0.55 at Re 4 million, for the finite wing's cruise"}
SPACE_KEYS = ("family", "m", "p4", "l", "p5", "xx", "reynolds", "aoa")
HIST_KEYS = ("ep", "val", "val_band", "val_surf_p", "val_cdp_rel_median")
EV = "docs/results/evals/"   # permanent copies of the evaluations and training histories (jobs write to .runlogs)


def gp_export(gp) -> dict:
    return {"X": gp.X, "x_mean": gp.x_mean, "x_scale": gp.x_scale,
            "length_scales": gp.length_scales, "signal_var": gp.signal_var, "noise_var": gp.noise_var,
            "y_mean": gp._ym, "y_std": gp._ys, "alpha": [float(v) for v in gp._a]}


def emulator_export(name: str) -> dict:
    e = load(name)
    v = e.validation
    return {"name": e.name, "features": list(e.features), "box": {k: list(b) for k, b in e.box.items()},
            "q": e.q, "alpha": e.alpha, "log_cd": gp_export(e.log_cd), "cl": gp_export(e.cl),
            "rows": e.data.get("rows"),
            "validation": {"split": {k: v["official_split"][k] for k in ("cd", "cl", "ld", "bounds_hold", "top_k")},
                           "verified": {k: v["verified_designs"][k] for k in ("n", "cd", "cl", "ld", "bounds_hold")}}}


def study_export(letter: str, key: str, screening: str) -> dict | None:
    p = ROOT / "docs" / "results" / "studies" / f"{key}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    sp = d["spec"]
    trials = []
    for t in d["trials"]:
        if t.get("status") != "complete" or t.get("cl") is None:
            continue
        g = t["design"]
        trials.append([t["number"], *[round(x, 3) for x in g["digits"]], round(g["aoa_deg"], 3), round(t["cl"], 5),
                       round(t["cd"], 6), round(t["ld"], 3), 1 if t.get("violation", 0) == 0 else 0])
    ver = []
    for v in d.get("verifications") or []:
        if not v.get("verified"):
            continue
        ver.append({"trial": v["trial"], "label": v["design"]["label"], "digits": v["design"]["digits"],
                    "aoa": v["design"]["aoa_deg"], "reynolds": v["design"]["reynolds"],
                    "predicted": v["predicted"], "verified": v["verified"],
                    "calibrated": v.get("calibrated"), "bounds_hold": v.get("bounds_hold"),
                    "converged": v.get("converged"), "mesh_ok": (v.get("mesh") or {}).get("mesh_ok"),
                    "wall_seconds": v.get("wall_seconds")})
    hist = d.get("history") or []
    return {"id": key, "letter": letter, "title": TITLES[letter], "screening": screening,
            "objective": sp["objective"], "constraints": sp["space"]["constraints"], "space": {
                k: sp["space"][k] for k in SPACE_KEYS if k in sp["space"]},
            "n_trials": len(d["trials"]), "trials": trials, "shortlist": d.get("shortlist", []),
            "best": d.get("best", []), "history": [round(h, 6) for h in hist[::max(1, len(hist) // 400)]],
            "verifications": ver, "recommendation": d.get("recommendation"), "cost_usd": d.get("cost_usd"),
            "seconds": d.get("seconds"), "stopped_because": d.get("stopped_because")}


def field_models() -> dict:
    """Which field model the Studio screens with, and its calibrator's validation."""
    # version 5 (ft-v5-corner-e40: v4 fine tuned with 32 CFD cases of our own in the corner where v4 was weak) passed
    # the gates against v4 and screens in the Studio since 1 December 2026 (services/workers/studio_app.py,
    # docs/results/2026-12-01_field_model_v5.md); version 4 (ft-mix-e200, the v3 recipe trained for 200 epochs)
    # screened in one pass over the whole mesh from 16 November
    out = {"production": "v5", "since": "2026-12-01", "inference": "one pass over the whole mesh", "eval_key": "v5",
           "calibrator": "transolver-noslip-v5.cal-v1",      # benchmark rows and all 39 verified designs
           "previous": {"version": "v4", "since": "2026-11-16", "eval_key": "v4",
                        "inference": "one pass over the whole mesh",
                        "calibrator": "transolver-noslip-v4.cal-v1"}}
    cal = read("src/neuraflow/surrogate/artifacts/transolver-noslip-v5.cal-v1.json")
    if cal:
        s = cal["validation"]["split"]["all"]
        keys = ("cover_cd_hi", "cover_cl_lo", "cover_ld_lo", "cd_err_raw", "cd_err_corrected", "ld_err_raw",
                "ld_err_corrected")
        out["calibrator_validation"] = {k: s[k]["mean"] for k in keys}
    sv = read("docs/results/evals/screen_validation_v5.json")
    if sv:
        ok = [r for r in sv if "error" not in r]
        out["pipeline_check"] = {"n": len(ok),
                                 "max_abs_dcl": max(abs(r["cl_pred_studio"] - r["cl_pred_phase3"]) for r in ok),
                                 "max_rel_dcd": max(abs(r["cd_pred_studio"] / r["cd_pred_phase3"] - 1) for r in ok)}
    gates = gates_export()
    if gates:
        out["gates"] = gates
    return out


def gates_export() -> dict | None:
    """The latest promotion as the Surrogates page shows it: the four gates recomputed from the committed
    evaluation files by the same function CI uses (neuraflow.surrogate.promotion), before and after."""
    from neuraflow.surrogate.promotion import Evidence, decide
    registry = read("docs/results/model_registry.json")
    if not registry:
        return None
    fm = registry["field_model"]
    d = fm["decisions"][-1]
    ev = {}
    for role in ("candidate", "against"):
        m = fm["models"][d[role]]
        ev[role] = Evidence.load(ROOT / EV, m["run"], m.get("checkpoint", "last"), d.get("edge_label"))
    dec = decide(ev["candidate"], ev["against"])
    c, a, num = ev["candidate"].evaluation, ev["against"].evaluation, dec["numbers"]
    rows = [{"gate": "Fields", "rule": "mean field error no more than 0.2 points worse; air at rest on the wall",
             "before": a["field_mean"], "after": c["field_mean"], "unit": "pct", "pass": dec["checks"]["fields"]},
            {"gate": "Ranking", "rule": "drag and lift ranked no worse on the 200 test meshes (drag shown)",
             "before": a["cd"]["spearman"], "after": c["cd"]["spearman"], "unit": "rho",
             "pass": dec["checks"]["ranking"]}]
    v = num["verified"]
    rows.append({"gate": "Verified designs",
                 "rule": f"drag error on the {v['n_common']} designs both were scored on no worse",
                 "before": v["production"]["mean_abs"], "after": v["candidate"]["mean_abs"], "unit": "pct",
                 "pass": dec["checks"]["verified designs"]})
    out = {"candidate": d["candidate"], "against": d["against"], "date": d["date"], "decision": dec["decision"],
           "rechecked": __import__("datetime").date.today().isoformat(), "rows": rows}
    if "edge" in num:
        e = num["edge"]
        rows.append({"gate": "Edge of the data",
                     "rule": f"drag error on the {len(e['names'])} held out cases where the old model was weakest "
                             "must fall",
                     "before": e["production"]["mean_abs"], "after": e["candidate"]["mean_abs"], "unit": "pct",
                     "pass": dec["checks"]["edge of the data"]})
        cases = read("docs/results/v5_corner_cases.json")
        if d["candidate"] == "v5" and cases:
            out["corner"] = {"train": len(cases["train"]), "held_out": len(cases["test"])}
    return out


def read(path: str):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def speed_export() -> dict | None:
    """Speed at matched accuracy (scripts/plot_speed_accuracy.py) and the CFD drag error against time:
    25th, 50th and 75th percentile of the 22 complete runs on a log time grid (x = log10 seconds)."""
    sp, conv = read(EV + "speed_matched_accuracy.json"), read(EV + "cfd_convergence.json")
    if not sp or not conv:
        return None
    import numpy as np
    grid = np.logspace(0, np.log10(3000), 64)
    E = []
    for c in conv["cases"]:
        if c["curve"]["it"][0] > 1:
            continue
        t, cd = np.asarray(c["curve"]["t"], float), np.asarray(c["curve"]["cd"], float)
        env = np.maximum.accumulate(np.abs(cd / c["cd_final"] - 1)[::-1])[::-1]
        E.append(np.interp(grid, t, env, left=env[0], right=env[-1]))
    q = np.percentile(100 * np.array(E), [25, 50, 75], axis=0)
    keep = ("seconds_per_design", "timing", "error", "cfd_seconds_to_match", "speedup")
    # the production field model by the same rule (scripts/speed_v4.py: v4 in one pass, 16 November 2026;
    # scripts/speed_v5.py: v5, in production since 1 December, on the same 22 designs, 11 December 2026)
    prod = None
    for name in ("v5", "v4"):
        spx = read(EV + f"speed_matched_accuracy_{name}.json")
        if spx and f"field_model_{name}" in spx:
            prod = {"name": name, **{k: spx[f"field_model_{name}"][k] for k in keep if k in spx[f"field_model_{name}"]}}
            break
    return {"emulator": {k: sp["emulator"][k] for k in keep},
            "field_model_v2": {k: sp["field_model_v2"][k] for k in keep},
            "field_model_prod": prod,
            "cfd": {k: sp["cfd"][k] for k in ("n_cases", "cores", "solver_seconds", "wall_seconds_with_meshing",
                                             "seconds_to_stay_within")},
            "curve": [[round(float(np.log10(g)), 4), *(round(float(v), 4) for v in col)] for g, col in zip(grid, q.T)]}


def cars_total_export() -> dict | None:
    """Total drag of the cars (27 November 2026, scripts in docs/results/2026-11-27_car_total_drag.md): the car
    Transolver's pressure drag plus a friction model, scored on the 150 test cars at full resolution."""
    t = read(EV + "cars3d_total_drag.json")
    if not t:
        return None
    full = t["test_150_full_resolution"]
    keep = ("n", "r2", "mean_abs_pct", "median_abs_pct", "mean_signed_pct")
    return {"friction_share": t["friction_share_of_total_mean"],
            "ai_total": {k: full["ai_total"][k] for k in keep},
            "pressure_only": {k: full["pressure_only_vs_total"][k] for k in keep}}


def cars_bounds_export() -> dict | None:
    """90 percent bounds on the cars' total drag (19 December 2026, 7_Code/cars3d/drag_bounds.py): split conformal,
    relative to the model's value, checked on held out halves of the test cars."""
    b = read(EV + "cars3d_drag_bounds.json")
    if not b:
        return None
    keep = ("q", "q_pct", "mean_abs_pct", "split_check", "full_resolution")
    return {"n_test_cars": b["n_test_cars"], "alpha": b["alpha"], "total": {k: b["total"][k] for k in keep},
            "pressure": {k: b["pressure"][k] for k in keep}}


def wings3d_export() -> dict | None:
    """The finite wing work of 16 November 2026 (neuraflow.wing3d): the sections the wing designer offers, the
    design study's best wing per section, and the checks of the method (scripts/wing3d_validate.py)."""
    ds, va = read("docs/results/wings3d/design_study.json"), read("docs/results/wings3d/validation.json")
    if not ds:
        return None
    secs = [{"label": k, "digits": v["digits"], "note": v["note"]} for k, v in ds["sections"].items()]
    rank = []
    for k in ds["ranking"]:
        b = ds["sections"][k]["best"]
        rank.append({"section": k, "taper": b["taper"], "washout": b["washout"], "cruise_ld": b["cruise"]["LD"],
                     "climb_ld": b["climb"]["LD"], "mission_ld": b["mission_LD"]})
    sc, w = ds["scenario"], ds["winner"]
    wb = ds["sections"][w]["best"]
    cruise_first = ds["ranking_cruise"][0]

    def called(k):
        return "study " + k if len(k) == 1 else k

    summary = (f"Wing of span {sc['span']:.0f} m and area {sc['area']:.1f} m2 at {sc['speed']:.0f} m/s (mean chord "
               f"Reynolds number {sc['reynolds_mean_chord'] / 1e6:.1f} million); every wing keeps its strips inside "
               f"the data and, at CL {sc['cl_climb']:.1f}, its peak effective incidence on the inner "
               f"{100 * sc['eta_stall_max']:.0f} percent of the span. Mission: 80 percent of the time at CL "
               f"{sc['cl_cruise']:.1f}, 20 percent at CL {sc['cl_climb']:.1f}. Best for the mission: {called(w)} "
               f"section, taper {wb['taper']:.2f}, washout {wb['washout']:.1f} degrees. Best at cruise alone: "
               f"{called(cruise_first)}. "
               + ("Study I's section was designed on 21 November for this wing's cruise lift; it ties with the best "
                  "classic sections, in the wing and in CFD at the cruise lift, so the gain is in the planform."
                  if "I" in ds["sections"] else
                  "The verified sections were designed for lift coefficients of 0.9 to 1.3, above this wing's "
                  "cruise."))
    checks = []
    if va:
        tb = va["textbook_bertin_cummings"]
        checks.append({"what": "Textbook example (Bertin and Cummings): 45 degree swept wing, aspect ratio 5",
                       "result": f"lift slope {tb['ours']:.3f} per radian against the published {tb['published']:.3f}"})
        c = va["convergence"]
        checks.append({"what": "Elliptic wing: the loading that gives the least induced drag",
                       "result": f"span efficiency {c['e_elliptic_glauert'][2]:.4f} at 40 strips (theory 1); the plain "
                                 f"Trefftz sum would give {c['e_elliptic_trefftz_sum'][2]:.3f}"})
        if va.get("aerosandbox"):
            rows = [r for r in va["aerosandbox"] if r["alpha"] > 0]
            dcl = max(abs(r["CL_ours"] / r["CL_asb"] - 1) for r in rows)
            dcd = max(abs(r["CDi_ours"] / r["CDi_asb"] - 1) for r in rows if "washout 5" not in r["wing"])
            asb = va.get("aerosandbox_version", "")
            checks.append({"what": f"An independent lattice code, AeroSandbox {asb}, five wings",
                           "result": f"lift within {100 * dcl:.1f} percent at 4 and 8 degrees; induced drag within "
                                     f"{100 * dcd:.1f} percent except for the most twisted wing"})
        if va.get("coupling_lifting_line"):
            d = max(abs(r["coupled_slope"] / r["lifting_line_relation"] - 1) for r in va["coupling_lifting_line"])
            checks.append({"what": "Coupling with the emulator's sections",
                           "result": f"lift slope within {100 * d:.1f} percent of the lifting line relation on three "
                                     f"wings; with thin aerofoil sections it gives back the lattice exactly"})
    cfd = cfd_check_export()
    if cfd and "cruise" in cfd:
        grids = cfd["cruise"]["grids"]
        name = next(n for n in ("fine", "medium", "coarse") if n in grids)
        g = grids[name]
        cv = (cfd["cruise"].get("convergence") or {}).get("CD") or {}
        text = (f"lift within {100 * abs(g['CL_vs_strip']):.1f} percent of the strip method at the cruise incidence; "
                f"drag {100 * g['CD_vs_strip']:.1f} percent higher on the {name} grid")
        if cv.get("asymptotic"):
            text += (f", {100 * cv['extrapolated_vs_strip']:.1f} percent on a perfect grid (observed order "
                     f"{cv['order']:.1f}, grid uncertainty {100 * cv['gci_fine']:.1f} percent)")
        n = {1: "one grid", 2: "two grids", 3: "three grids"}[len(grids)]
        checks.append({"what": f"3D CFD of the winning wing (OpenFOAM, k omega SST, {n})", "result": text})
    return {"sections": secs, "winner": {"section": w, "taper": wb["taper"], "washout": wb["washout"]},
            "study": {"n_wings": len(ds["rows"]), "ranking": rank, "summary": summary, "span": sc["span"],
                      "area": sc["area"], "speed": sc["speed"], "cl_cruise": sc["cl_cruise"]},
            "validation": checks, "cfd": cfd}


def cfd_check_export() -> dict | None:
    """D1, the winning wing in 3D CFD (19 December 2026, scripts/wing3d_cfd_compare.py): totals and span loading
    on each grid against the strip method, at the cruise lift and, when it ran, the climb lift."""
    out = None
    for point, name in (("cruise", "cfd_check.json"), ("climb", "cfd_check_climb.json")):
        c = read(f"docs/results/wings3d/{name}")
        if not c:
            continue
        keep = ("cells", "CL", "CD", "CD_pressure", "CD_viscous", "CL_vs_strip", "CD_vs_strip", "iterations",
                "CL_band_rel", "CD_band_rel", "y_plus", "layers", "wall_seconds")
        rnd = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
        rec = {"alpha_deg": c["flight"]["alpha_deg"], "strip": c["strip_method"],
               "grids": {g: {k: s.get(k) for k in keep} for g, s in c["grids"].items()},
               "trend": c.get("trend"), "convergence": c.get("convergence"),
               "loading": {g: {"y": rnd(v["y"]), "c_cl": rnd(v["c_cl"])} for g, v in c["span_loading"].items()}}
        out = out or {}
        out[point] = rec
    return out


def main():
    studies = [s for s in (study_export(*x) for x in STUDIES) if s]
    evals = {}
    for run, f in [("v1", EV + "eval_v1_best.json"), ("control", EV + "eval_ft-control-e100_last.json"),
                   ("v2", EV + "eval_ft-wall-e100_last.json")]:
        e = read(f)
        if e:
            evals[run] = {k: e[k] for k in ("field_mean", "field_rel_l2", "surf_p_rel", "surf_vel_over_freestream",
                                            "cd", "cl", "cd_pressure", "cd_viscous", "ld_spearman", "ld_pearson",
                                            "top_k", "near_wall_rel_error_median", "forward_ms_mean") if k in e}
    for run, f in [("v2sp", EV + "eval_ft-wall-e100_last_sp32k.json"), ("v1sp", EV + "eval_v1_best_sp32k.json"),
                   ("v3", EV + "eval_ft-mix-e100_last.json"), ("v3sp", EV + "eval_ft-mix-e100_last_sp32k.json"),
                   ("v4", EV + "eval_ft-mix-e200_last.json"), ("v4sp", EV + "eval_ft-mix-e200_last_sp32k.json"),
                   ("v5", EV + "eval_ft-v5-corner-e40_last.json")]:
        e = read(f)
        if e:
            evals[run] = {k: e[k] for k in ("field_mean", "field_rel_l2", "surf_p_rel", "surf_vel_over_freestream",
                                            "cd", "cl", "cd_pressure", "cd_viscous", "ld_spearman", "ld_pearson",
                                            "top_k", "near_wall_rel_error_median", "forward_ms_mean") if k in e}
    verified_eval = {}
    # the promotion gates compare drag on the same 24 verified designs; the 12 designs verified in studies F to H
    # (14 Nov) came later, so every summary also carries its mean over those 24
    gate24 = {r["name"] for r in (read(EV + "verified24_v1_best_sp32k.json") or {"rows": []})["rows"]}
    for run, f in [("v1", EV + "verified24_v1_best_sp32k.json"), ("v2", EV + "verified24_ft-wall-e100_last.json"),
                   ("v2sp", EV + "verified24_ft-wall-e100_last_sp32k.json"),
                   ("v3", EV + "verified36_ft-mix-e100_last.json"),           # all 36 since 16 Nov, else the 24
                   ("v3sp", EV + "verified36_ft-mix-e100_last_sp32k.json"),
                   ("v4", EV + "verified_ft-mix-e200_last.json"),
                   ("v4sp", EV + "verified_ft-mix-e200_last_sp32k.json"),
                   ("v5", EV + "verified_ft-v5-corner-e40_last.json")]:
        e = read(f) or read(f.replace("verified24_", "verified_").replace("verified36_", "verified_"))
        if e:
            keys = ("cl", "cd", "cd_pressure", "cd_viscous", "cl_cfd", "cd_cfd", "cd_pressure_cfd", "cd_viscous_cfd")
            rows = {r["name"]: {**{k: r[k] for k in keys}, "field": sum(r["field_rel_l2"]) / 4, "study": r.get("study")}
                    for r in e["rows"]}
            summary = {k: v for k, v in e.items() if k != "rows"}
            e24 = [abs(r["cd"] / r["cd_cfd"] - 1) for n, r in rows.items() if n in gate24]
            if len(e24) == len(gate24) > 0:
                summary["n24"], summary["cd_mean_abs_rel24"] = len(e24), sum(e24) / len(e24)
            verified_eval[run] = {"summary": summary, "rows": rows}
    hist = {}
    for run, f in [("control", EV + "hist_ft-control-e100.json"), ("v2", EV + "hist_ft-wall-e100.json")]:
        h = read(f)
        if h:
            hist[run] = [{k: r.get(k) for k in HIST_KEYS} for r in h]
    verified_all = [v for s in studies for v in s["verifications"]]
    best = {}
    for s in studies:
        rec = s.get("recommendation") or {}
        v = rec.get("verified") if isinstance(rec, dict) else None
        if v and v.get("cl") is not None:
            cur = best.get(s["letter"])
            key = v["ld"] if s["objective"] == "max_ld" else -v["cd"]
            if cur is None or key > cur[0]:
                best[s["letter"]] = (key, s["id"], {"label": rec["design"]["label"], "aoa": rec["design"]["aoa_deg"],
                                                    "digits": rec["design"]["digits"], **v})
    data = {
        "built": __import__("datetime").date.today().isoformat(),
        "emulator": emulator_export("airfrans-emulator-v3"),
        "studies": studies,
        "evals": evals,
        "verified_eval": verified_eval,
        "history": hist,
        "field_models": field_models(),
        "cars": read("docs/results/drivaer_parametric_v2.json"),
        "cars_stage_a": read("docs/results/drivaer_parametric_stageA.json"),
        "baseline": read("docs/results/airfoil_parametric_baseline.json"),
        "speed": speed_export(),
        "cars3d": read(EV + "cars3d_transolver.json"),
        "cars3d_total": cars_total_export(),
        "cars3d_bounds": cars_bounds_export(),
        "wings3d": wings3d_export(),
        "kpi": {"verified_designs": len(verified_all),
                "designs_screened": sum(s["n_trials"] for s in studies),
                "best": {k: {"study": v[1], **v[2]} for k, v in best.items()}},
    }
    write(data)


PARTS = {"cars3d_bounds": lambda: cars_bounds_export(), "cars3d_total": lambda: cars_total_export(),
         "wings3d": lambda: wings3d_export(), "speed": lambda: speed_export(), "field_models": lambda: field_models()}


def refresh(keys: list[str]) -> None:
    """Rebuild only some parts of the bundle and keep the rest as built (19 December 2026). A full build also
    recomputes the emulator export, whose coefficients come out with a last digit of floating point noise that
    differs between machines; a partial build leaves every untouched number as it was."""
    import re
    out = ROOT / "web" / "studio" / "data" / "data.js"
    text = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r"=\s*(\{.*\})\s*;?\s*$", text, re.S).group(1))
    for k in keys:
        if k not in PARTS:
            raise SystemExit(f"--only knows {sorted(PARTS)}, not {k}")
        data[k] = PARTS[k]()
    data["built"] = __import__("datetime").date.today().isoformat()
    write(data)


def write(data: dict) -> None:
    out = ROOT / "web" / "studio" / "data" / "data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d%H%M")
    data["stamp"] = stamp            # the lazily loaded data files (flow fields, 3D) are asked for by this stamp too
    txt = json.dumps(data, separators=(",", ":"), default=float)
    out.write_text("window.NF_DATA = " + txt + ";\n")
    print(f"wrote {out} ({len(txt) / 1e6:.2f} MB): {len(data.get('studies', []))} studies, "
          f"{data.get('kpi', {}).get('verified_designs')} verified designs, evals {list(data.get('evals', {}))}, "
          f"histories {list(data.get('history', {}))}")
    # browsers keep the scripts of an earlier visit, so the page asks for this build's data and scripts by a stamp
    # (on 13 November the deployed Studio kept showing version 2 from the cache until this was added; on
    # 16 November two builds of the same day shared a date stamp, so the stamp now carries the time as well)
    import re
    page = ROOT / "web" / "studio" / "index.html"
    html = page.read_text(encoding="utf-8")
    for name in ("data/data.js", "app.js", "lib/wing3d.js", "lib/viewer3d.js", "lib/charts.js", "lib/emulator.js",
                 "lib/naca.js", "lib/fields.js", "lib/study.js"):
        html = re.sub(rf'src="{re.escape(name)}(\?v=[\w-]+)?"', f'src="{name}?v={stamp}"', html)
    # the stylesheets too (14 December 2026: a browser could keep the old look after a change of the design)
    for name in ("../design/neuraflow.css", "studio.css"):
        html = re.sub(rf'href="{re.escape(name)}(\?v=[\w-]+)?"', f'href="{name}?v={stamp}"', html)
    page.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        refresh(sys.argv[2].split(","))
    else:
        main()
