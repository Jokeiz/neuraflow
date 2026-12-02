"""Surrogate against CFD: verification rows, the recommendation, and the study report.

The study's answer is the best verified design, never the best predicted one. The
report also states the optimiser's regret: how much better the verified best is than
what the best predicted design turned out to be once solved.
"""
from __future__ import annotations

import math


def verification_row(trial: dict, cfd: dict, calibrator=None) -> dict:
    """One shortlisted design against its CFD solution. With calibrated numbers (from the
    study, or computed here with `calibrator`) the row also says whether each conformal
    bound held."""
    row = {"trial": trial["number"], "name": cfd.get("name"), "converged": cfd.get("converged"),
           "design": trial["design"],
           "objective": (trial.get("values") or [None])[0],
           "predicted": {"cl": trial["cl"], "cd": trial["cd"], "ld": trial["ld"]},
           "verified": {"cl": cfd.get("cl"), "cd": cfd.get("cd"), "ld": cfd.get("ld")},
           "openfoam": {"cl": cfd.get("openfoam_coefficients", {}).get("Cl"),
                        "cd": cfd.get("openfoam_coefficients", {}).get("Cd")},
           "mesh": {k: cfd.get("mesh", {}).get(k) for k in ("cells", "mesh_ok", "failed_checks")},
           "yplus": cfd.get("yplus_aerofoil"),
           "resumed_from": (cfd.get("solve") or {}).get("resumed_from"),
           "wall_seconds": cfd.get("wall_seconds")}
    if cfd.get("cl") is not None:
        row["error"] = {k: (trial[k] - cfd[k]) / abs(cfd[k]) for k in ("cl", "cd", "ld") if cfd.get(k)}
    uq = trial.get("uq")
    if uq is None and calibrator is not None:
        d = trial["design"]
        from neuraflow.geometry.naca import NacaSection
        uq = calibrator.apply(trial["cl"], trial["cd"], d["aoa_deg"],
                              trial.get("thickness") or NacaSection(d["digits"]).max_thickness(), d["reynolds"],
                              digits=d["digits"])
    if uq is not None:
        row["calibrated"] = {k: uq.get(k) for k in ("cl", "cd", "ld", "cl_lo", "cd_hi", "ld_lo", "calibrator")}
        if cfd.get("cl") is not None:
            row["bounds_hold"] = {"cl_lo": cfd["cl"] >= uq["cl_lo"], "cd_hi": cfd["cd"] <= uq["cd_hi"],
                                  "ld_lo": cfd["ld"] >= uq["ld_lo"]}
            row["error_calibrated"] = {k: (uq[k] - cfd[k]) / abs(cfd[k]) for k in ("cl", "cd", "ld")}
    return row


OBJECTIVE_KEYS = {"max_ld": ("ld", "maximize"), "max_cl": ("cl", "maximize"), "min_cd": ("cd", "minimize"),
                  "max_ld_max_cl": ("ld", "maximize")}


def meets_requirements(verified: dict, constraints: list[dict]) -> bool:
    """Requirements on the CFD values (thickness is geometric and was checked before screening)."""
    for c in constraints or []:
        if c["quantity"] == "thickness":
            continue
        v = verified.get(c["quantity"])
        if v is None or (v < c["bound"] if c["kind"] == "min" else v > c["bound"]):
            return False
    return True


def recommendation(rows: list[dict], spec: dict | None = None) -> dict | None:
    """The best verified design that meets every requirement in CFD, by the study's own
    objective. Regret compares it with what the optimiser's own first choice among the
    verified designs (by the number it acted on) turned out to be."""
    key, direction = OBJECTIVE_KEYS.get((spec or {}).get("objective", "max_ld"), ("ld", "maximize"))
    cons = ((spec or {}).get("space") or {}).get("constraints", [])
    done = [r for r in rows if r.get("verified", {}).get(key) is not None and r.get("converged")]
    ok = [r for r in done if meets_requirements(r["verified"], cons)]
    if not ok:
        return None
    sign = 1 if direction == "maximize" else -1
    first = lambda r: r["objective"] if r.get("objective") is not None else r["predicted"][key]  # noqa: E731
    best_pred = max(done, key=lambda r: sign * first(r))
    best_ver = max(ok, key=lambda r: sign * r["verified"][key])
    regret = sign * (best_ver["verified"][key] - best_pred["verified"][key])
    out = {"trial": best_ver["trial"], "design": best_ver["design"], "verified": best_ver["verified"],
           "predicted": best_ver["predicted"], "optimiser_first_choice": best_pred["trial"],
           "first_choice_meets_requirements": meets_requirements(best_pred["verified"], cons),
           "regret": regret, "regret_quantity": key, "n_verified": len(done), "n_meeting_requirements": len(ok)}
    if key == "ld":
        out["regret_ld"] = regret
    return out


def _mesh_text(mesh: dict) -> str:
    if mesh.get("mesh_ok"):
        return "ok"
    failed = [c for c in mesh.get("failed_checks") or [] if not c.startswith("***Writing")]
    if failed and all("High aspect ratio" in c for c in failed):
        return "aspect ratio warning"
    return "failed checks" if failed else "n/a"


def _f(v, fmt="{:.4f}"):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)


def study_report_md(result: dict) -> str:
    spec = result["spec"]
    trials = result["trials"]
    by = {t["number"]: t for t in trials}
    lines = [f"# Study {spec['name']}", ""]
    sp = spec["space"]
    re0, re1 = sp["reynolds"]
    robust = spec.get("robust", "none")
    mode = {"none": "the surrogate's own predictions",
            "corrected": f"bias corrected predictions ({spec.get('calibrator')})",
            "lcb": f"conformal lower bounds on the objective, constraints held at their pessimistic bound "
                   f"({spec.get('calibrator')})",
            "chance": f"the surrogate's predictions, with every requirement held at its conformal bound "
                      f"({spec.get('calibrator')})"}.get(robust, robust)
    lines += ["## Question", "",
              f"Objective: {spec['objective']}, acting on {mode}. Family: NACA {sp['family']} digit. "
              f"Reynolds {re0:.3g} to {re1:.3g}; incidence {sp['aoa'][0]} to {sp['aoa'][1]} degrees.",
              "Constraints: " + (", ".join(f"{c['quantity']} {'>=' if c['kind'] == 'min' else '<='} {c['bound']}"
                                          for c in sp.get("constraints", [])) or "none") + ".", ""]
    n = len(trials)
    status = {}
    for t in trials:
        status[t["status"]] = status.get(t["status"], 0) + 1
    lines += ["## Search", "",
              f"{n} designs proposed: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(status.items()))
              + f". Stopped because: {result.get('stopped_because', 'n/a')}. "
              f"Wall time {(result.get('seconds') or 0) / 60:.1f} minutes. Cost ${result.get('cost_usd', 0):.2f}.", ""]
    if result.get("best"):
        b = by[result["best"][0]]
        lines += [f"Best predicted feasible design: {b['design']['label']} at {b['design']['aoa_deg']} degrees, "
                  f"Cl {_f(b['cl'])}, Cd {_f(b['cd'], '{:.5f}')}, L/D {_f(b['ld'], '{:.1f}')} (screening).", ""]
    rows = result.get("verifications") or []
    if rows:
        cal = any("calibrated" in r for r in rows)
        head = ("| Trial | Design | Cl predicted | Cl verified | Cd predicted | Cd verified "
                "| L/D predicted | L/D verified |")
        if cal:
            head += " L/D corrected | L/D lower bound |"
        head += " Converged | Mesh |"
        lines += ["## Verification with OpenFOAM v2112 (k omega SST, the benchmark's setup)", "",
                  head, "|" + "---|" * (head.count("|") - 1)]
        for r in rows:
            if "verified" not in r:
                lines.append(f"| {r['trial']} | failed: {r.get('error_kind', '')} |" + " |" * (head.count("|") - 3))
                continue
            d, p, v = r["design"], r["predicted"], r["verified"]
            cells = [f"| {r['trial']}", f"{d['label']}, {d['aoa_deg']} deg", _f(p["cl"]), _f(v["cl"]),
                     _f(p["cd"], "{:.5f}"), _f(v["cd"], "{:.5f}"), _f(p["ld"], "{:.1f}"), _f(v["ld"], "{:.1f}")]
            if cal:
                c = r.get("calibrated") or {}
                cells += [_f(c.get("ld"), "{:.1f}"), _f(c.get("ld_lo"), "{:.1f}")]
            cells += [str(r.get("converged")), _mesh_text(r.get("mesh") or {})]
            lines.append(" | ".join(cells) + " |")
        lines.append("")
        checked = [r for r in rows if "bounds_hold" in r and r.get("converged")]
        if checked:
            n = len(checked)
            held = {k: sum(r["bounds_hold"][k] for r in checked) for k in ("cl_lo", "cd_hi", "ld_lo")}
            e_raw = sum(abs(r["error"]["ld"]) for r in checked) / n
            e_cal = sum(abs(r["error_calibrated"]["ld"]) for r in checked) / n
            name = checked[0]["calibrated"]["calibrator"]
            lines += [f"Calibration check ({name}): of {n} verified designs, the Cl lower bound held for "
                      f"{held['cl_lo']}, the Cd upper bound for {held['cd_hi']} and the L/D lower bound for "
                      f"{held['ld_lo']}. Mean absolute L/D error: {100 * e_raw:.1f} percent raw, "
                      f"{100 * e_cal:.1f} percent corrected.", ""]
        rec = recommendation(rows, spec)
        if rec:
            d, v = rec["design"], rec["verified"]
            q = rec.get("regret_quantity", "ld")
            unit = {"ld": "L/D", "cd": "Cd", "cl": "Cl"}[q]
            fmt = "{:.5f}" if q == "cd" else "{:.2f}"
            lines += [f"Recommendation (verified, meets every requirement in CFD): {d['label']} at "
                      f"{d['aoa_deg']} degrees, Cl {_f(v['cl'])}, Cd {_f(v['cd'], '{:.5f}')}, "
                      f"L/D {_f(v['ld'], '{:.1f}')}. {rec['n_meeting_requirements']} of {rec['n_verified']} "
                      f"verified designs meet the requirements. Optimiser regret in {unit}: "
                      f"{_f(rec.get('regret', rec.get('regret_ld')), fmt)} (its first choice was trial "
                      f"{rec.get('optimiser_first_choice')}).", ""]
    lines += ["Numbers marked screening come from the surrogate under the validated protocol; only the "
              "verification table is CFD.", ""]
    return "\n".join(lines)
