"""C grid block grading for an aerofoil, ported from the AirfRANS generator.

This is a faithful port of coef_grading, angle_to_origin and dict_grading from
Extrality/NACA_simulation simulation_generator.py (ODbL 1.0, see NOTICE.md).
The arithmetic is kept line for line so that blockMesh produces the same mesh
the benchmark was computed on; please do not "tidy" it.

Mesh parameters (params.yaml of the benchmark):
    L      200      domain size in chords
    y_h    2e-6     first cell height at the wall (gives y+ near 1)
    y_hd   1e-4     first cell height at the far end of the wake
    x_h    1e-5     smallest cell width at the leading edge
    y_exp  1.075    expansion ratio normal to the wall
    x_exp  1.025    expansion ratio along the section
    x_expd 1.075    expansion ratio along the wake
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshParameters:
    # an int, as in the benchmark's params.yaml: blockMeshDict gets "xMin -200;", not "-200.0"
    L: int = 200
    y_h: float = 2.0e-6
    y_hd: float = 1.0e-4
    x_h: float = 1.0e-5
    y_exp: float = 1.075
    x_exp: float = 1.025
    x_expd: float = 1.075


def angle_to_origin(a, b, alpha):
    c = b - a
    mid = (a + b) / 2
    d1 = np.linalg.norm(c)
    d = d1 / (2 * np.tan(alpha / 2))
    theta = np.arctan(c[1] / c[0])
    center = np.array([0, d])
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = rot @ center + mid
    return center


def coef_grading(a, b, c, type="L, h, e"):
    if type == "L, h, e":
        L, h, expansion = a, b, c
        N = int(np.log(1 - (1 - expansion) * L / h) / np.log(expansion))
        delta = expansion ** (N - 1)
        H = h * delta
        results = (N, H, delta)

    elif type == "L, h, delta":
        L, h, delta = a, b, c
        expansion = 1 + h * (delta - 1) / (L - h * delta)
        N = int(np.log(1 - (1 - expansion) * L / h) / np.log(expansion))
        H = h * delta
        results = (N, H, expansion)

    elif type == "L, N, e":
        L, N, expansion = a, b, c
        delta = expansion ** (N - 1)
        if expansion < 1:
            H = L * (1 - expansion) / (1 - expansion ** N)
            h = L * (1 - 1 / expansion) / (1 - (1 / expansion) ** N)
        else:
            H = L * (1 - 1 / expansion) / (1 - (1 / expansion) ** N)
            h = L * (1 - expansion) / (1 - expansion ** N)
        results = (H, h, delta)

    elif type == "L, N, h":
        L, N, h = a, b, c

        def f(x):
            return h * (x ** N) - L * x + L - h

        def df(x):
            return h * N * (x ** (N - 1)) - L

        old_expansion = 0.5 if (N * h > L) else 2
        cond = True
        while cond:
            new_expansion = old_expansion - f(old_expansion) / df(old_expansion)
            cond = np.abs(new_expansion - old_expansion) > 1e-15
            old_expansion = new_expansion
        expansion = old_expansion
        delta = expansion ** (N - 1)
        H = h * delta
        results = (H, expansion, delta)
    else:
        raise ValueError(type)
    return results


def dict_grading(L, y_h, y_hd, x_h, y_exp, x_exp, x_expd, aoa, geometry) -> dict:
    arg_upper = geometry[:, 1].argmax()
    arg_lead = geometry[:, 0].argmin()
    x_upper = geometry[arg_upper, 0]
    y_upper = geometry[arg_upper, 1]
    x_lead = geometry[arg_lead, 0]
    y_lead = geometry[arg_lead, 1]
    y_lower = geometry[np.abs(geometry[:, 0] - x_upper) < 1e-2, 1].min()
    arg_lower = np.where(geometry[:, 1] - y_lower == 0)[0][0]
    x_lower = geometry[arg_lower, 0]

    d_ULead = np.sqrt(((geometry[arg_upper:arg_lead] - geometry[arg_upper + 1: arg_lead + 1]) ** 2).sum(axis=1)).sum()
    d_DLead = np.sqrt(((geometry[arg_lead:arg_lower] - geometry[arg_lead + 1:arg_lower + 1]) ** 2).sum(axis=1)).sum()
    d_UTrail = np.sqrt(((geometry[:arg_upper] - geometry[1:arg_upper + 1]) ** 2).sum(axis=1)).sum()
    d_DTrail = np.sqrt(((geometry[arg_lower:-1] - geometry[arg_lower + 1:]) ** 2).sum(axis=1)).sum()

    alpha = np.pi * 20 / 180
    x_mid = L / 6
    a, b = np.array([1, 0]), np.array([x_mid, L])
    center = angle_to_origin(a, b, alpha)

    x_angle = (L - 1) * np.sin(aoa * np.pi / 180)

    # yGrading
    N_y, _, delta_y = coef_grading(L, y_h, y_exp)
    L_U, L_D = L - x_angle, L + x_angle
    _, _, delta_yu = coef_grading(L_U, N_y, y_hd, type="L, N, h")
    _, _, delta_yd = coef_grading(L_D, N_y, y_hd, type="L, N, h")

    # leadGrading
    N_Ulead, H_Ulead, delta_Ulead = coef_grading(d_ULead, x_h, x_exp)
    delta_Ulead = 1 / delta_Ulead
    N_Dlead, H_Dlead, delta_Dlead = coef_grading(d_DLead, x_h, x_exp)
    delta_Dlead = 1 / delta_Dlead

    # xMAeroGrading
    expansion = 1.001 * (1 - H_Ulead / d_UTrail)
    N_UM, h_UM_aero, delta_UM_aero = coef_grading(d_UTrail, H_Ulead, expansion)
    delta_UM_aero = 1 / delta_UM_aero

    delta_DM_aero = H_Dlead / h_UM_aero
    N_DM, _, _ = coef_grading(d_DTrail, h_UM_aero, delta_DM_aero, type="L, h, delta")

    # xUGrading
    L_U = np.pi / 2 * L
    h_UU = (x_mid - x_upper) / N_UM
    _, _, delta_UU = coef_grading(L_U, N_Ulead, h_UU, type="L, N, h")

    h_DU = (x_mid - x_upper) / N_DM
    _, _, delta_DU = coef_grading(L_U, N_Dlead, h_DU, type="L, N, h")

    # xMGrading
    delta_M = 1
    h_UM = delta_M * h_UU
    h_DM = delta_M * h_DU

    # xDTrailGrading
    N_D, _, delta_D_trail = coef_grading(L - 1, h_UM_aero, x_expd)
    delta_D_trail = 1 / delta_D_trail

    # xDGrading
    _, _, delta_UD = coef_grading(L - x_mid, N_D, h_UM, type="L, N, h")
    delta_UD = 1 / delta_UD
    _, _, delta_DD = coef_grading(L - x_mid, N_D, h_DM, type="L, N, h")
    delta_DD = 1 / delta_DD

    return {
        "xMin": -L, "xMid": x_mid, "xAngle": x_angle,
        "yCells": N_y, "xUUCells": N_Ulead, "xDUCells": N_Dlead,
        "xUMCells": N_UM, "xDMCells": N_DM, "xDCells": N_D,
        "yGrading": delta_y, "yUGrading": delta_yu, "yDGrading": delta_yd,
        "xUUGrading": delta_UU, "xDUGrading": delta_DU,
        "xUMAeroGrading": delta_UM_aero, "xDMAeroGrading": delta_DM_aero,
        "xMGrading": delta_M, "xDTrailGrading": delta_D_trail,
        "xUDGrading": delta_UD, "xDDGrading": delta_DD,
        "leadUGrading": delta_Ulead, "leadDGrading": delta_Dlead,
        "xOrigin": center[0], "yOrigin": center[1],
        "argUpper": arg_upper, "argLead": arg_lead, "argLower": arg_lower,
        "xLead": x_lead, "yLead": y_lead, "xUpper": x_upper, "yUpper": y_upper,
        "xLower": x_lower, "yLower": y_lower,
    }


def cell_count(g: dict) -> int:
    """Cells in the two dimensional mesh blockMesh will build from this grading."""
    x_cells = 2 * g["xDCells"] + g["xUMCells"] + g["xDMCells"] + g["xUUCells"] + g["xDUCells"]
    return int(x_cells * g["yCells"])
