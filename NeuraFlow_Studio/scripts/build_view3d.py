"""Build web/studio/data/view3d.js, the data of the Studio's 3D page.

Wings: the five CFD verified designs (7_Code/render3d/work/wing_<k>.json from prepare_wings.py): the
section extruded into a wing with the surface pressure coefficient from CFD and from field model v2,
the root plane as a coloured grid of the pressure field, and streamlines at three spanwise stations.

Cars: DrivAerNet++ test cars with the CFD surface pressure and the car Transolver's prediction
(7_Code/cars3d/results/render/*.npz from the Kaggle training notebook), decimated for the browser.
Skipped until those files exist.

    python NeuraFlow_Studio/scripts/build_view3d.py
"""
import base64
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = os.path.dirname(HERE)
ROOT = os.path.dirname(STUDIO)
WORK = os.path.join(ROOT, "7_Code", "render3d", "work")
CARS = os.path.join(ROOT, "7_Code", "cars3d", "results", "render")
CARS_CFD = os.path.join(ROOT, "7_Code", "cars3d", "results", "prep_render")
OUT = os.path.join(STUDIO, "web", "studio", "data", "view3d.js")
sys.path.insert(0, os.path.join(ROOT, "7_Code", "render3d"))
SPAN = 1.6
CP_RANGE = (-3.2, 1.0)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def quant(vals, lo, hi):
    return np.clip(np.round((np.asarray(vals, float) - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)


def pack_mesh(name, P, tri, fields, ranges, kind="mesh", cmap="cp"):
    lo, hi = P.min(0), P.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    q = np.round((P - lo) / span * 65535).astype(np.uint16)
    out = dict(name=name, kind=kind, map=cmap, lo=lo.round(6).tolist(), hi=hi.round(6).tolist(), n=int(len(P)),
               pos=b64(q.ravel()), ranges={k: [float(a), float(b)] for k, (a, b) in ranges.items()},
               fields={k: b64(quant(v, *ranges[k])) for k, v in fields.items()})
    if tri is not None:
        out["idx"] = b64(np.asarray(tri, np.uint32).ravel())
        out["ntri"] = int(len(tri))
    return out


def ear_clip(xs, ys):
    """Triangulate a simple polygon (the section) by ear clipping. Returns index triples."""
    idx = list(range(len(xs)))
    area = sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))
    if area < 0:
        idx.reverse()
    tris, guard = [], 0

    def inside(px, py, a, b, c):
        d1 = (px - xs[b]) * (ys[a] - ys[b]) - (xs[a] - xs[b]) * (py - ys[b])
        d2 = (px - xs[c]) * (ys[b] - ys[c]) - (xs[b] - xs[c]) * (py - ys[c])
        d3 = (px - xs[a]) * (ys[c] - ys[a]) - (xs[c] - xs[a]) * (py - ys[a])
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    while len(idx) > 3 and guard < 20 * len(xs):
        guard += 1
        n = len(idx)
        for k in range(n):
            a, b, c = idx[(k - 1) % n], idx[k], idx[(k + 1) % n]
            cr = (xs[b] - xs[a]) * (ys[c] - ys[a]) - (ys[b] - ys[a]) * (xs[c] - xs[a])
            if cr <= 0:
                continue
            if any(inside(xs[j], ys[j], a, b, c) for j in idx if j not in (a, b, c)):
                continue
            tris.append((a, b, c))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def wing_item(k):
    import prepare_wings as PW
    D = json.load(open(os.path.join(WORK, f"wing_{k}.json")))
    sx, sy = np.array(D["surface"]["x"]), np.array(D["surface"]["y"])
    n = len(sx)
    # drop a closing point equal to the first, if any
    if math.hypot(sx[0] - sx[-1], sy[0] - sy[-1]) < 1e-9:
        sx, sy, n = sx[:-1], sy[:-1], n - 1
    cp = {s: np.array(D["surface"]["cp_" + s][:n]) for s in ("cfd", "ai")}
    P = np.concatenate([np.stack([sx, sy, np.full(n, z)], 1) for z in (0.0, SPAN)])
    tri = [(i, (i + 1) % n, n + i) for i in range(n)] + [((i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    cap = ear_clip(list(sx), list(sy))
    tri += cap + [(n + c, n + b, n + a) for a, b, c in cap]
    err = np.abs(cp["ai"] - cp["cfd"])
    emax = max(0.05, float(np.percentile(err, 99)))
    fields = {"cfd": np.tile(cp["cfd"], 2), "ai": np.tile(cp["ai"], 2), "err": np.tile(err, 2)}
    wing = pack_mesh("wing", P, tri, fields, {"cfd": CP_RANGE, "ai": CP_RANGE, "err": (0, emax)})

    # root plane: the gridded pressure field, every third node, the inside of the section left out
    cases = PW.load_cases()
    c = cases[k]
    g, r = c["grid"], c["ranges"]
    inside = PW.decode_mask(c["mask"], g["w"] * g["h"]).reshape(g["h"], g["w"])
    step = 3
    rows, cols = np.arange(0, g["h"], step), np.arange(0, g["w"], step)
    X = g["x0"] + cols / (g["w"] - 1) * (g["x1"] - g["x0"])
    Y = g["y1"] - rows / (g["h"] - 1) * (g["y1"] - g["y0"])          # grid rows run down from y1
    XX, YY = np.meshgrid(X, Y)
    rx, ry = PW.rotate(XX - 0.25, YY, -D["aoa"])
    Pp = np.stack([rx.ravel(), ry.ravel(), np.full(rx.size, -0.003)], 1)
    vals = {}
    for key, src in (("cfd", "cfd"), ("ai", "ft-wall-e100:last")):
        F = PW.decode_field(c["fields"][src]["cp"], *r["cp"]).reshape(g["h"], g["w"])
        vals[key] = np.nan_to_num(F[np.ix_(rows, cols)], nan=0.0).ravel()
    vals["err"] = np.abs(vals["ai"] - vals["cfd"])
    sub_in = inside[np.ix_(rows, cols)]
    h2, w2 = len(rows), len(cols)
    ptri = []
    for i in range(h2 - 1):
        for j in range(w2 - 1):
            a, b, cc, d = i * w2 + j, i * w2 + j + 1, (i + 1) * w2 + j + 1, (i + 1) * w2 + j
            if sub_in[i, j] or sub_in[i, j + 1] or sub_in[i + 1, j + 1] or sub_in[i + 1, j]:
                continue
            ptri += [(a, d, b), (b, d, cc)]
    plane = pack_mesh("field", Pp, ptri, vals, {"cfd": CP_RANGE, "ai": CP_RANGE, "err": (0, 0.3)})

    lines = []
    for key in ("cfd", "ai"):
        segs, spd = [], []
        for z in (0.4, 0.85, 1.3):
            for L in D["streamlines_" + key][1::3]:
                x, y, s = np.array(L["x"])[::2], np.array(L["y"])[::2], np.array(L["s"])[::2]
                for j in range(len(x) - 1):
                    segs += [(x[j], y[j], z), (x[j + 1], y[j + 1], z)]
                    spd += [s[j], s[j + 1]]
        Pl = np.array(segs)
        lines.append(pack_mesh("lines_" + key, Pl, None, {"speed": np.array(spd)}, {"speed": (0.0, 1.7)},
                               kind="lines", cmap="speed"))
    label = f"NACA {' '.join(str(v) for v in D['digits'])} at {D['aoa']:.2f}°"
    return dict(id=f"wing{k}", kind="wing", label=label, study=D["study"], up="y",
                stats=dict(surface_cp_mae=round(float(err.mean()), 4), aoa=D["aoa"], u_inf=D["u_inf"]),
                meshes=[wing, plane] + lines)


def car_materials(P, F):
    """Material code per vertex: 0 paint (the body), 1 tyre rubber, 2 wheel metal. The wheels are the small
    separate parts that touch the ground; their inner two thirds (radially) are the wheel face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(P)
    i = np.concatenate([F[:, 0], F[:, 1]])
    j = np.concatenate([F[:, 1], F[:, 2]])
    n_parts, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n)), directed=False)
    mat = np.zeros(n, np.uint8)
    counts = np.bincount(lab[F[:, 0]], minlength=n_parts)
    for c in range(n_parts):
        idx = np.nonzero(lab == c)[0]
        if len(idx) == 0:
            continue
        lo, hi = P[idx].min(0), P[idx].max(0)
        if counts[c] < 0.12 * len(F) and lo[2] < 0.03 and hi[2] < 0.8:
            xc, zc, R = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2, (hi[2] - lo[2]) / 2
            r = np.hypot(P[idx, 0] - xc, P[idx, 2] - zc) / max(R, 1e-6)
            mat[idx] = np.where(r < 0.66, 2, 1)
    return mat


def car_item(path, target=450000, out_dir=None):
    """A car for the studio viewer: decimated only lightly (about half the CFD triangles, every feature
    kept), the pressure fields carried across, and the material codes. The meshes go to their own file
    (loaded when the car is opened); the item keeps the description."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    d = np.load(path)
    P, F = d["points"].astype(np.float64), d["faces"].astype(np.int64)
    pc = (d["p_cfd"] if "p_cfd" in d.files else d["p"]).astype(np.float64)
    has_ai = "p_ai" in d.files
    pa = d["p_ai"].astype(np.float64) if has_ai else None
    mat_full = car_materials(P, F)
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(P, deep=True))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    conn = np.hstack([np.full((len(F), 1), 3), F]).ravel()
    cells.SetCells(len(F), numpy_to_vtkIdTypeArray(conn.astype(np.int64), deep=True))
    poly.SetPolys(cells)
    if target < len(F):
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(poly)
        dec.SetTargetReduction(max(0.0, 1 - target / len(F)))
        dec.AttributeErrorMetricOff()
        dec.SetVolumePreservation(True)
        dec.Update()
        out = dec.GetOutput()
        Q = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
        T = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    else:
        Q, T = P, F
    # values at the kept points: nearest full resolution vertex (decimation keeps a subset of positions)
    from scipy.spatial import cKDTree
    _, nn = cKDTree(P).query(Q)
    q = 0.5 * 30.0 ** 2
    fields, ranges = {"cfd": pc[nn] / q}, {"cfd": (-1.6, 1.0)}
    stats = dict(n_full=int(len(P)), n_tri_full=int(len(F)), n_tri=int(len(T)))
    if has_ai:
        fields["ai"] = pa[nn] / q
        fields["err"] = np.abs(fields["ai"] - fields["cfd"])
        ranges.update(ai=(-1.6, 1.0), err=(0, 0.2))
        stats["rel_l2"] = round(float(np.linalg.norm(pa - pc) / np.linalg.norm(pc)), 4)
    car = pack_mesh("car", Q, T, fields, ranges, cmap="cpcar")
    car["mat"] = b64(mat_full[nn])
    cid = os.path.splitext(os.path.basename(path))[0]
    out_dir = out_dir or os.path.join(os.path.dirname(OUT), "view3d")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, cid + ".js"), "w") as f:
        f.write("(window.NF_3D_PARTS = window.NF_3D_PARTS || {})[" + json.dumps(cid) + "] = ")
        json.dump(dict(meshes=[car]), f, separators=(",", ":"))
        f.write(";\n")
    item = dict(id=cid, kind="car", label=cid.replace("_", " "), up="z", fields=list(fields),
                lazy="data/view3d/" + cid + ".js", lo=car["lo"], hi=car["hi"], stats=stats,
                source=os.path.basename(os.path.dirname(path)), source_mtime=os.path.getmtime(path))
    json.dump(item, open(os.path.join(out_dir, cid + ".item.json"), "w"))
    return item


def frontal_areas():
    """Frontal area of each render car from the dataset's table (7_Code/cars3d/results/frontal_areas.csv)."""
    import csv
    path = os.path.join(ROOT, "7_Code", "cars3d", "results", "frontal_areas.csv")
    out = {}
    if os.path.exists(path):
        for row in csv.reader(open(path, encoding="utf-8", errors="ignore")):
            try:
                out[row[0].strip()] = float(row[-1])
            except (IndexError, ValueError):
                pass
    return out


def car_drag(path, areas):
    """Pressure drag coefficient of a car on its full CFD surface (every triangle, nothing decimated), from the
    CFD pressure and from the model's, with the same integral as the renders' panels (compose_cars.py):
    F = minus the sum over triangles of p n A, p kinematic, so Cd = Fx / (0.5 U^2 A) at U = 30 m/s."""
    cid = os.path.splitext(os.path.basename(path))[0]
    area = areas.get(cid)
    if not area:
        return {}
    d = np.load(path)
    P, F = d["points"].astype(np.float64), d["faces"].astype(np.int64)
    pc = (d["p_cfd"] if "p_cfd" in d.files else d["p"]).astype(np.float64)
    nx = 0.5 * np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])[:, 0]

    def cd(p):
        return round(float(-(p[F].mean(1) * nx).sum() / (0.5 * 30.0 ** 2 * area)), 4)

    out = dict(area=round(area, 3), cdp_cfd=cd(pc))
    if "p_ai" in d.files:
        out["cdp_ai"] = cd(d["p_ai"].astype(np.float64))
    out.update(total_drag(cid, out.get("cdp_ai")))
    return out


def total_drag(cid, cdp_ai):
    """Total drag for a render car: the dataset's CFD total drag coefficient, and the model's pressure drag plus the
    friction model's out of fold estimate for this car (7_Code/cars3d/total_drag.py, total_drag_per_car.csv)."""
    import csv
    path = os.path.join(ROOT, "7_Code", "cars3d", "results", "total_drag_per_car.csv")
    if not os.path.exists(path):
        return {}
    for row in csv.DictReader(open(path)):
        if row["cid"] == cid:
            out = dict(cd_cfd=round(float(row["cd_dataset"]), 4), friction=round(float(row["friction_oof"]), 4))
            if cdp_ai is not None:
                out["cd_ai"] = round(cdp_ai + float(row["friction_oof"]), 4)
            return out
    return {}


def cached_car_item(path):
    """The item of a car whose part file is already built from this same npz, else None."""
    cid = os.path.splitext(os.path.basename(path))[0]
    side = os.path.join(os.path.dirname(OUT), "view3d", cid + ".item.json")
    if not os.path.exists(side):
        return None
    item = json.load(open(side))
    ok = (item.get("source") == os.path.basename(os.path.dirname(path))
          and abs(item.get("source_mtime", 0) - os.path.getmtime(path)) < 1)
    return item if ok else None


def main():
    """python build_view3d.py [--car <id>]   (with --car, build only that car's part file and stop)"""
    cars = sorted(glob.glob(os.path.join(CARS, "*.npz"))) or sorted(glob.glob(os.path.join(CARS_CFD, "*.npz")))
    if "--car" in sys.argv:
        want = sys.argv[sys.argv.index("--car") + 1]
        for p in cars:
            if os.path.splitext(os.path.basename(p))[0] == want:
                it = car_item(p)
                print("car", it["id"], it["fields"], it["stats"], flush=True)
        return
    items = []
    for k in range(5):
        if os.path.exists(os.path.join(WORK, f"wing_{k}.json")):
            items.append(wing_item(k))
            print("wing", k, items[-1]["label"], items[-1]["stats"])
    # cars: the training run's render cars (CFD and the model), else the preprocessing's (CFD only);
    # part files already built from the same npz are reused; the drag is always taken from the full surface
    areas = frontal_areas()
    for p in cars:
        it = cached_car_item(p) or car_item(p)
        it["stats"].update(car_drag(p, areas))
        items.append(it)
        print("car", it["id"], it["fields"], it["stats"], flush=True)
    with open(OUT, "w") as f:
        f.write("window.NF_3D = ")
        json.dump(dict(items=items, built="build_view3d.py"), f, separators=(",", ":"))
        f.write(";\n")
    print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
