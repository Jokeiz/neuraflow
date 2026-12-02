"""Probe of DrivAerNet++ PressureVTK files: cell types, orientation, open edges, duplicates, components.
Pasted as the only cell of a scratch Kaggle notebook (4_Notebooks/DrivAerNet_Probe.ipynb)."""
import glob
import json
import os
import subprocess
import sys

try:
    import vtk
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vtk"], check=False)
    import vtk
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

files = []
for dp, dn, fn in os.walk("/kaggle/input"):
    files += [os.path.join(dp, f) for f in fn if f.endswith(".vtk")]
    if len(files) > 4000:
        break
files.sort()
picks = [files[0], files[len(files) // 2], files[-1]]
print(len(files), "files seen;", picks)

for path in picks:
    r = vtk.vtkGenericDataObjectReader()
    r.SetFileName(path)
    r.ReadAllScalarsOn()
    r.ReadAllFieldsOn()
    r.Update()
    d = r.GetOutput()
    info = dict(file=os.path.basename(path), cls=d.GetClassName(), n_points=d.GetNumberOfPoints(),
                n_cells=d.GetNumberOfCells())
    head = open(path, "rb").read(400)
    info["header"] = head.split(b"\n")[:5]
    if d.IsA("vtkPolyData"):
        info.update(polys=d.GetNumberOfPolys(), strips=d.GetNumberOfStrips(), lines=d.GetNumberOfLines(),
                    verts=d.GetNumberOfVerts())
        offs = vtk_to_numpy(d.GetPolys().GetOffsetsArray())
        sizes = np.diff(offs)
        info["poly_sizes"] = {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}
    else:
        types = [d.GetCellType(i) for i in range(min(d.GetNumberOfCells(), 200000))]
        info["cell_types"] = {int(k): int(v) for k, v in zip(*np.unique(types, return_counts=True))}
        f = vtk.vtkDataSetSurfaceFilter()
        f.SetInputData(d)
        f.Update()
        d = f.GetOutput()
        info["surface_polys"] = d.GetNumberOfPolys()
    t = vtk.vtkTriangleFilter()
    t.SetInputData(d)
    t.Update()
    m = t.GetOutput()
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(np.float64)
    F = vtk_to_numpy(m.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    p = vtk_to_numpy(m.GetPointData().GetArray("p")).astype(np.float64) if m.GetPointData().GetArray("p") else None
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    info["n_tri"] = len(F)
    info["zero_area_tris"] = int((area < 1e-14).sum())
    info["volume_div_theorem"] = float((a[:, 0] * cr[:, 0]).sum() / 2)          # = +V for outward winding
    key = np.sort(F, axis=1)
    _, cnt = np.unique(key, axis=0, return_counts=True)
    info["duplicate_tris"] = int((cnt > 1).sum())
    # directed edges: a consistently oriented closed surface has each edge once in each direction
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(E, axis=1)
    _, inv, ucnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    info["edges_used_once"] = int((ucnt == 1).sum())
    info["edges_used_twice"] = int((ucnt == 2).sum())
    info["edges_used_more"] = int((ucnt > 2).sum())
    same_dir = np.unique(E, axis=0, return_counts=True)[1]
    info["directed_edges_repeated"] = int((same_dir > 1).sum())     # >0 means flipped neighbours
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(m)
    conn.SetExtractionModeToAllRegions()
    conn.ColorRegionsOn()
    conn.Update()
    sizes = vtk_to_numpy(conn.GetRegionSizes())
    info["components"] = int(conn.GetNumberOfExtractedRegions())
    info["largest_components"] = sorted(sizes.tolist(), reverse=True)[:8]
    if p is not None:
        pc = p[F].mean(1)
        info["F_faces"] = (-(pc[:, None] * 0.5 * cr).sum(0)).round(3).tolist()
        info["p_stats"] = [float(p.min()), float(p.mean()), float(p.max())]
    nrm = vtk.vtkPolyDataNormals()
    nrm.SetInputData(m)
    nrm.ConsistencyOn()
    nrm.AutoOrientNormalsOn()
    nrm.SplittingOff()
    nrm.ComputeCellNormalsOn()
    nrm.Update()
    o = nrm.GetOutput()
    F2 = vtk_to_numpy(o.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    P2 = vtk_to_numpy(o.GetPoints().GetData()).astype(np.float64)
    a2, b2, c2 = P2[F2[:, 0]], P2[F2[:, 1]], P2[F2[:, 2]]
    cr2 = np.cross(b2 - a2, c2 - a2)
    info["volume_after_autoorient"] = float((a2[:, 0] * cr2[:, 0]).sum() / 2)
    if p is not None and o.GetPointData().GetArray("p") is not None:
        p2 = vtk_to_numpy(o.GetPointData().GetArray("p")).astype(np.float64)
        info["F_after_autoorient"] = (-(p2[F2].mean(1)[:, None] * 0.5 * cr2).sum(0)).round(3).tolist()
    print(json.dumps(info, default=str), flush=True)
