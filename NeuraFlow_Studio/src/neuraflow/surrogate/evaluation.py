"""Evaluation of a surrogate on the AirfRANS test split, the way Phase 3 did it.

Every node of every one of the 200 official full_test meshes; lift and drag from the AirfRANS
library's own force routine applied to the predicted fields, the routine that defines the
benchmark's values. The summary keeps the Phase 3 keys so the numbers line up, and adds the
split of drag into its pressure and viscous parts and the velocity error by distance from the
wall, which say where a drag error comes from.
"""
from __future__ import annotations

BANDS = ((0.0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1))
COEFFS = ("cd", "cd_pressure", "cd_viscous", "cl", "cl_pressure", "cl_viscous")


def sim_array(s):
    """The benchmark's 12 columns for one airfrans.Simulation."""
    import numpy as np
    inlet = (np.array([np.cos(s.angle_of_attack), np.sin(s.angle_of_attack)]) * s.inlet_velocity
             ).reshape(1, 2) * np.ones_like(s.sdf)
    return np.concatenate([s.position, inlet, s.sdf, s.normals, s.velocity, s.pressure, s.nu_t,
                           s.surface.reshape(-1, 1)], axis=-1).astype(np.float32)


def rel_l2(pred, true):
    import numpy as np
    return np.linalg.norm(pred - true, axis=0) / (np.linalg.norm(true, axis=0) + 1e-12)


def near_wall(pred, true, sdf, u_inf, floor=0.01):
    """Median relative velocity error in bands of wall distance (surface nodes excluded)."""
    import numpy as np
    du = np.linalg.norm(pred[:, :2] - true[:, :2], axis=1)
    den = np.maximum(np.linalg.norm(true[:, :2], axis=1), floor * u_inf)
    rel = du / den
    out = {}
    for lo, hi in BANDS:
        m = (sdf > lo) & (sdf < hi)
        out[f"{lo:g}-{hi:g}"] = float(np.median(rel[m])) if m.any() else None
    return out


def row_for(name, arr, pred, truth: dict, pred_coeffs: dict, forward_ms: float) -> dict:
    """One test simulation: field errors, surface checks, coefficients, near wall errors."""
    import numpy as np
    true = arr[:, 7:11]
    surf = arr[:, 11] > 0.5
    sdf = arr[:, 4]
    u_inf = float(np.hypot(arr[0, 2], arr[0, 3]))
    return {
        "name": name, "n": int(arr.shape[0]),
        "reynolds": truth.get("reynolds"), "aoa": truth.get("aoa_deg"),
        "rl2": [float(v) for v in rel_l2(pred, true)],
        "surf_vel_err": float(np.abs(pred[surf][:, :2]).max() / u_inf),
        "surf_p_err": float(rel_l2(pred[surf][:, 2:3], true[surf][:, 2:3])[0]),
        "true": {k: float(truth[k]) for k in COEFFS},
        "pred": {k: float(pred_coeffs[k]) for k in COEFFS},
        "near_wall": near_wall(pred, true, sdf, u_inf),
        "forward_ms": float(forward_ms),
    }


def _metrics(t, p):
    import numpy as np
    from scipy.stats import spearmanr
    t, p = np.asarray(t, float), np.asarray(p, float)
    mae = float(np.abs(p - t).mean())
    return {"mae": mae, "rel": mae / float(np.abs(t).mean()),
            "r2": float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()),
            "spearman": float(spearmanr(t, p).statistic),
            "median_signed_rel": float(np.median((p - t) / np.abs(t))),
            "median_abs_rel": float(np.median(np.abs(p - t) / np.abs(t)))}


def summarize(rows: list) -> dict:
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    R = np.array([r["rl2"] for r in rows])
    lbl = ["velocity x", "velocity y", "pressure", "turbulent viscosity"]
    t = {k: np.array([r["true"][k] for r in rows]) for k in COEFFS}
    p = {k: np.array([r["pred"][k] for r in rows]) for k in COEFFS}
    ld_t, ld_p = t["cl"] / np.abs(t["cd"]), p["cl"] / np.abs(p["cd"])
    top = {}
    for k in (5, 10, 20, 50):
        top[str(k)] = len(set(np.argsort(-ld_t)[:k]) & set(np.argsort(-ld_p)[:k])) / k
    bands = {}
    for key in rows[0]["near_wall"]:
        v = [r["near_wall"][key] for r in rows if r["near_wall"].get(key) is not None]
        bands[key] = float(np.median(v)) if v else None
    return {
        "n_test": len(rows), "mesh_nodes_mean": float(np.mean([r["n"] for r in rows])),
        "field_rel_l2": dict(zip(lbl, [float(v) for v in R.mean(0)])), "field_mean": float(R.mean()),
        "surf_vel_over_freestream": float(np.mean([r["surf_vel_err"] for r in rows])),
        "surf_p_rel": float(np.mean([r["surf_p_err"] for r in rows])),
        "cd": _metrics(t["cd"], p["cd"]), "cl": _metrics(t["cl"], p["cl"]),
        "cd_pressure": _metrics(t["cd_pressure"], p["cd_pressure"]),
        "cd_viscous": _metrics(t["cd_viscous"], p["cd_viscous"]),
        "viscous_share_of_drag_true": float(np.median(t["cd_viscous"] / t["cd"])),
        "ld_spearman": float(spearmanr(ld_t, ld_p).statistic), "ld_pearson": float(pearsonr(ld_t, ld_p).statistic),
        "top_k": top, "near_wall_rel_error_median": bands,
        "forward_ms_mean": float(np.mean([r["forward_ms"] for r in rows])),
    }


def gates(candidate: dict, production: dict) -> dict:
    """The promotion gates of ARCHITECTURE section 8 that the benchmark can decide.

    (The fourth gate, drag error on our own verified designs, is checked separately.)
    """
    checks = {
        "fields no worse than production by more than 0.2 points":
            candidate["field_mean"] <= production["field_mean"] + 0.002,
        "lift rank correlation no worse": candidate["cl"]["spearman"] >= production["cl"]["spearman"] - 1e-4,
        "drag rank correlation no worse": candidate["cd"]["spearman"] >= production["cd"]["spearman"] - 1e-4,
        "wall velocity exactly zero": candidate["surf_vel_over_freestream"] == 0.0,
    }
    return {"checks": checks, "passed": all(checks.values())}
