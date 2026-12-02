"""Scene data of the design study's wings for the Blender studio (7_Code/render3d/blender_wing3d.py).

    python scripts/wing3d_export.py

For the study winner and the rectangular NACA 2412 baseline, at cruise: the wing's skin (NACA sections along the
span, twisted and tapered) coloured by the local loading c cl / mean chord, and streamlines of the lattice's
velocity field seeded around each tip, which wrap round the trailing vortices. Data axes as in the other wing
scenes: x along the free stream, y up, z along the span; lengths in metres.

Writes ../5_Figures/Wings3D/scenes/<name>.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuraflow.geometry.naca import coordinates  # noqa: E402
from neuraflow.wing3d import FiniteWing, SectionPolars, Wing  # noqa: E402

OUT = ROOT.parent / "5_Figures" / "Wings3D" / "scenes"


def cored_velocity(P, vlm, sol, core):
    """Lattice velocity per unit speed at points P (M, 3) with a smoothing core on every segment, so that a
    streamline can pass close to a trailing leg without meeting its singularity."""
    L = vlm.L
    a = math.radians(sol.alpha_deg)
    out = np.tile([math.cos(a), 0.0, math.sin(a)], (len(P), 1))
    off = np.array([vlm.far, 0.0, 0.0])
    for A, B in ((L.bound_a + off, L.bound_a), (L.bound_a, L.bound_b), (L.bound_b, L.bound_b + off)):
        r1 = P[:, None, :] - A[None]
        r2 = P[:, None, :] - B[None]
        r0 = (B - A)[None]
        cr = np.cross(r1, r2)
        den = (cr ** 2).sum(-1) + core ** 2 * (r0 ** 2).sum(-1)
        n1 = np.linalg.norm(r1, axis=-1)
        n2 = np.linalg.norm(r2, axis=-1)
        k = ((r0 * (r1 / n1[..., None] - r2 / n2[..., None])).sum(-1)) / (4 * math.pi * den)
        out += np.einsum("mnk,mn,n->mk", cr, k, sol.gamma)
    return out


def streamlines(vlm, sol, wing, n_seeds=8, steps=600):
    """Seeds on two small rings round each tip's trailing edge corner, so that the lines start inside the tip
    vortex and wrap round it as they run downstream."""
    s, ct = wing.semi_span, float(wing.chord(1.0))
    xte = float(wing.x_quarter(1.0)) + 0.75 * ct
    z0 = float(wing.z_dihedral(1.0))
    core, h = 0.03 * ct, 0.05 * ct
    seeds = []
    for side in (-1, 1):
        for k in range(n_seeds):
            ang = 2 * math.pi * k / n_seeds
            for r in (0.07 * ct, 0.16 * ct):
                seeds.append([xte - 0.6 * ct, side * (s - 0.05 * ct + r * math.cos(ang)), z0 + r * math.sin(ang)])
    P = np.array(seeds, float)
    paths = [P.copy()]
    for _ in range(steps):
        v1 = cored_velocity(P, vlm, sol, core)
        v2 = cored_velocity(P + 0.5 * h * v1, vlm, sol, core)
        P = P + h * v2
        paths.append(P.copy())
    paths = np.stack(paths, 1)                                   # (seeds, steps + 1, 3)
    speed = np.linalg.norm(np.diff(paths, axis=1), axis=-1) / h
    out = []
    for i in range(len(seeds)):
        keep = paths[i, :, 0] < xte + 14 * ct
        pts = paths[i][keep]
        sp = np.concatenate([[1.0], speed[i]])[keep]
        out.append({"pts": [[float(p[0]), float(p[2]), float(p[1])] for p in pts], "s": [float(v) for v in sp]})
    return out


def skin(wing, res, n_span=81):
    st = res.strips
    y = np.asarray(st["y"]); cl = np.asarray(st["cl"]); ch = np.asarray(st["chord"])
    cbar = wing.area / wing.span
    load = cl * ch / cbar
    xy = coordinates(wing.root_section, nb_samples=200)
    loop = np.vstack([xy, xy[:1]])
    etas = -np.cos(np.linspace(0.0, math.pi, n_span))
    verts, vals = [], []
    lmax = float(load.max())
    for e in etas:
        c = float(wing.chord(abs(e))); xq = float(wing.x_quarter(abs(e))); z0 = float(wing.z_dihedral(abs(e)))
        th = math.radians(float(wing.twist_deg(abs(e)))); yy = e * wing.semi_span
        v = float(np.interp(yy, y, load)) / lmax
        for qx, qy in loop:
            dx, dz = -0.25 * c + qx * c, qy * c
            X = xq + dx * math.cos(th) + dz * math.sin(th)
            Z = z0 - dx * math.sin(th) + dz * math.cos(th)
            verts.append([X, Z, yy])
            vals.append(v)
    n = len(loop)
    faces = [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j]
             for i in range(n_span - 1) for j in range(n - 1)]
    return {"verts": verts, "faces": faces, "vals": vals, "n_ring": n, "n_span": n_span}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = json.loads((ROOT / "docs" / "results" / "wings3d" / "design_study.json").read_text())
    sc, win = ds["scenario"], ds["winner"]
    b = ds["sections"][win]["best"]
    pol = SectionPolars()
    cases = [("wing3d_winner", win, ds["sections"][win]["digits"], b["taper"], b["washout"]),
             ("wing3d_baseline", "NACA 2412", [2.0, 4.0, 12.0], 1.0, 0.0)]
    for name, label, digits, taper, washout in cases:
        cr = 2 * sc["area"] / (sc["span"] * (1 + taper))
        w = Wing(span=sc["span"], root_chord=cr, taper=taper, twist_tip_deg=-washout, root_section=tuple(digits),
                 name=label)
        fw = FiniteWing(w, polars=pol, speed=sc["speed"], nu=sc["nu"], n_span=60, n_chord=4)
        res = fw.at_lift(sc["cl_cruise"])
        sol = fw.vlm.solve(res.alpha_deg, np.radians(res.strips["virtual_twist_deg"]))
        stats = {k: res.to_dict()[k] for k in ("alpha_deg", "CL", "CD", "CDi", "CDp", "LD", "e")}
        data = {"name": name, "label": label, "digits": list(digits), "taper": taper, "washout": washout,
                "span": sc["span"], "area": sc["area"], "stats": stats,
                "skin": skin(w, res), "streamlines": streamlines(fw.vlm, sol, w)}
        (OUT / f"{name}.json").write_text(json.dumps(data))
        print("wrote", name, f"CL {res.CL:.3f} L/D {res.LD:.1f}", len(data["streamlines"]), "streamlines")


if __name__ == "__main__":
    main()
