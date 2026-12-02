from neuraflow.verification.report import recommendation, study_report_md, verification_row


def trial(n, cl, cd):
    return {"number": n, "cl": cl, "cd": cd, "ld": cl / cd, "status": "complete",
            "design": {"label": f"NACA {n}", "aoa_deg": 4.0, "digits": [2, 4, 12]}, "params": {}}


def cfd(cl, cd, converged=True):
    return {"name": "x", "cl": cl, "cd": cd, "ld": cl / cd, "converged": converged,
            "openfoam_coefficients": {"Cl": cl, "Cd": cd}, "mesh": {"cells": 1, "mesh_ok": True, "failed_checks": []}}


def test_recommendation_is_best_verified_and_regret_is_measured():
    rows = [verification_row(trial(1, 1.00, 0.0090), cfd(0.98, 0.0098)),   # best predicted, verified L/D 100
            verification_row(trial(2, 0.95, 0.0090), cfd(0.96, 0.0091)),   # verified L/D 105.5
            verification_row(trial(3, 0.90, 0.0095), cfd(0.91, 0.0099, converged=False))]
    rec = recommendation(rows)
    assert rec["trial"] == 2
    assert rec["regret_ld"] > 5            # the best predicted design was 5.5 L/D worse once solved
    assert rec["n_verified"] == 2          # the unconverged run does not count
    assert rows[0]["error"]["cd"] < 0       # surrogate under predicted drag


def test_min_drag_recommendation_needs_the_requirement_met_in_cfd():
    spec = {"objective": "min_cd", "space": {"constraints": [{"quantity": "thickness", "kind": "min", "bound": 0.12},
                                                               {"quantity": "cl", "kind": "min", "bound": 0.9}]}}
    a, b, c = trial(1, 1.00, 0.0102), trial(2, 0.95, 0.0117), trial(3, 0.91, 0.0110)
    a["values"], b["values"], c["values"] = [0.0102], [0.0117], [0.0110]
    rows = [verification_row(a, cfd(1.04, 0.0129)),      # the optimiser's first choice
            verification_row(b, cfd(0.93, 0.0118)),      # best that meets Cl >= 0.9
            verification_row(c, cfd(0.89, 0.0105))]      # lowest drag, but misses the requirement
    rec = recommendation(rows, spec)
    assert rec["trial"] == 2 and rec["optimiser_first_choice"] == 1
    assert rec["regret_quantity"] == "cd" and abs(rec["regret"] - 0.0011) < 1e-9
    assert rec["n_verified"] == 3 and rec["n_meeting_requirements"] == 2 and "regret_ld" not in rec


def test_calibrated_rows_check_their_bounds():
    t = trial(1, 1.42, 0.0133)
    t["uq"] = {"cl": 1.40, "cd": 0.0150, "ld": 93.3, "cl_lo": 1.36, "cd_hi": 0.0190, "ld_lo": 71.6,
               "calibrator": "c1"}
    t["values"] = [71.6]
    row = verification_row(t, cfd(1.408, 0.01836))
    assert row["bounds_hold"] == {"cl_lo": True, "cd_hi": True, "ld_lo": True}
    assert abs(row["error_calibrated"]["ld"]) < abs(row["error"]["ld"])
    assert row["objective"] == 71.6
    md = study_report_md({"spec": {"name": "c", "objective": "max_ld", "robust": "lcb", "calibrator": "c1",
                                   "space": {"family": 4, "reynolds": [3e6, 3e6], "aoa": [0, 8]}},
                          "trials": [t], "best": [1], "verifications": [row]})
    assert "L/D lower bound" in md and "Calibration check (c1)" in md and "conformal lower bounds" in md


def test_report_names_every_robust_mode():
    from neuraflow.optimize.study import ROBUST_MODES
    for mode in ROBUST_MODES:
        md = study_report_md({"spec": {"name": "m", "objective": "min_cd", "robust": mode, "calibrator": "c1",
                                       "space": {"family": 4, "reynolds": [3e6, 3e6], "aoa": [0, 8]}},
                              "trials": [], "best": []})
        assert "acting on" in md


def test_report_renders():
    trials = [trial(1, 1.0, 0.009), trial(2, 0.95, 0.009)]
    res = {"spec": {"name": "demo", "objective": "max_ld",
                    "space": {"family": 4, "reynolds": [3e6, 3e6], "aoa": [0, 8],
                              "constraints": [{"quantity": "thickness", "kind": "min", "bound": 0.12}]}},
           "trials": trials, "best": [1], "shortlist": [1, 2], "stopped_because": "evaluation budget reached",
           "seconds": 600, "cost_usd": 1.2,
           "verifications": [verification_row(trials[0], cfd(0.98, 0.0098)),
                             {"trial": 2, "error_kind": "MeshRejected", "error": "x"}]}
    md = study_report_md(res)
    assert "Recommendation (verified" in md and "failed: MeshRejected" in md and "thickness >= 0.12" in md
    assert "Optimiser regret in L/D" in md
