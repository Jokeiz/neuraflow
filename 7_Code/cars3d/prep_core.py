"""Read DrivAerNet++ surface pressure files (PressureVTK) and turn each car into a compact sample.

Used inside the Kaggle preprocessing notebook (the notebook inlines this file) and tested locally on
synthetic meshes (test_prep_core.py), including the two kinds of files found in the dataset: mirrored
half cars with one side wound inwards, and full cars wound inwards (see orient()).

For each car we keep:
  * N_KEEP vertices drawn at random (uniform over vertices, as in the DrivAerNet++ loaders), with
    their position, outward unit normal, pressure and vertex area (a third of the incident
    triangle areas), so that the pressure force can be estimated from the sample;
  * full resolution scalars: vertex and face counts, surface area, the pressure force integrated
    over every triangle, the bounding box and the pressure statistics.

Pressure is OpenFOAM's kinematic pressure p / rho in m^2/s^2 (simpleFoam), at U = 30 m/s.
"""
from __future__ import annotations

import re
import time
import zlib

import numpy as np

P_NAMES = ("p", "P", "pressure", "Pressure", "p_mean", "pMean")
ID_RE = re.compile(r"[EFN]_[SD]_[A-Z_]+_\d+$")


def canon(stem: str) -> str:
    """'DrivAer_F_D_WM_WW_0001' or 'F_D_WM_WW_0001' -> 'F_D_WM_WW_0001' (the split file id)."""
    m = ID_RE.search(stem)
    return m.group(0) if m else stem


def _read(path: str):
    """Any legacy or XML VTK file -> vtkPolyData of its surface (plain VTK, no pyvista)."""
    import vtk
    if path.lower().endswith((".vtp", ".vtu")):
        r = vtk.vtkXMLGenericDataObjectReader()
    else:
        r = vtk.vtkGenericDataObjectReader()
        r.ReadAllScalarsOn()
        r.ReadAllVectorsOn()
        r.ReadAllFieldsOn()
    r.SetFileName(path)
    r.Update()
    data = r.GetOutput()
    if not data.IsA("vtkPolyData"):
        f = vtk.vtkDataSetSurfaceFilter()
        f.SetInputData(data)
        f.Update()
        data = f.GetOutput()
    return data


def _arrays(attrs):
    return [attrs.GetArrayName(i) for i in range(attrs.GetNumberOfArrays())]


def inspect(path: str) -> dict:
    data = _read(path)
    b = data.GetBounds()
    return dict(cls=data.GetClassName(), n_points=data.GetNumberOfPoints(), n_cells=data.GetNumberOfCells(),
                point_arrays=_arrays(data.GetPointData()), cell_arrays=_arrays(data.GetCellData()),
                bounds=[round(v, 4) for v in b])


def load_mesh(path: str):
    """-> points (n,3) float64, triangles (m,3) int64, pressure (n,) float64, name of the array."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    data = _read(path)
    pd, cd = data.GetPointData(), data.GetCellData()
    pname = next((k for k in P_NAMES if pd.GetArray(k) is not None), None)
    if pname is None:
        cname = next((k for k in P_NAMES if cd.GetArray(k) is not None), None)
        if cname is None:
            raise KeyError(f"no pressure array; point arrays {_arrays(pd)}, cell arrays {_arrays(cd)}")
        c2p = vtk.vtkCellDataToPointData()
        c2p.SetInputData(data)
        c2p.Update()
        data = c2p.GetOutput()
        pname = cname
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(data)
    tri.PassVertsOff()
    tri.PassLinesOff()
    tri.Update()
    data = tri.GetOutput()
    pts = vtk_to_numpy(data.GetPoints().GetData()).astype(np.float64)
    p = vtk_to_numpy(data.GetPointData().GetArray(pname)).astype(np.float64).reshape(-1)
    polys = data.GetPolys()
    conn = vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64)
    offs = vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64)
    if not np.all(np.diff(offs) == 3):
        raise ValueError("triangulation left non triangular cells")
    faces = conn.reshape(-1, 3)
    return pts, faces, p, pname


def orient(pts, faces):
    """Reverse the winding of every part of the surface whose normals point into the body.

    The PressureVTK files come in two kinds (probe of 1 November 2026):
      * half cars mirrored into full cars, where the mirrored half kept the original vertex order, so
        the normals of one side point inwards (signed volume about zero, side force not zero, drag and
        lift exactly zero);
      * full cars written by OpenFOAM's sampleSurface, with every normal pointing into the body.
    The test runs per connected part (body, each wheel) and per side of the symmetry plane y = 0. By
    the divergence theorem the sum of x n_x dA over a part is its volume, positive for outward normals;
    an opening that lies in a plane of constant y or z (the cut at y = 0, a tyre's contact patch)
    adds nothing because n_x is zero there. Parts with a negative volume are reversed.
    Returns the corrected triangles and a report."""
    n = len(pts)
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        i = np.concatenate([faces[:, 0], faces[:, 1]])
        j = np.concatenate([faces[:, 1], faces[:, 2]])
        n_parts, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n)),
                                            directed=False)
    except ImportError:            # without scipy: one part, still split at y = 0 (handles both kinds)
        n_parts, lab = 1, np.zeros(n, np.int64)
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    cr_x = (b[:, 1] - a[:, 1]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 1] - a[:, 1])
    vol_t = (a[:, 0] + b[:, 0] + c[:, 0]) / 3.0 * cr_x / 2.0       # exact: x is linear on a triangle
    side = (a[:, 1] + b[:, 1] + c[:, 1]) > 0
    group = lab[faces[:, 0]] * 2 + side
    vol_g = np.bincount(group, weights=vol_t, minlength=2 * n_parts)
    flip = vol_g[group] < 0
    out = faces.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    report = dict(parts=int(n_parts), groups_flipped=int((vol_g < 0).sum()), faces_flipped=int(flip.sum()),
                  volume_before=float(vol_t.sum()), volume=float(np.abs(vol_g).sum()))
    return out, report


def geometry(pts, faces):
    """Triangle normals times twice the area, triangle areas, vertex normals, vertex areas, and the
    fraction of vertices whose normal points away from the centroid (a check, about 0.8 for a car).

    Call orient() first. Vertex normals are the area weighted sum of the incident triangle normals.
    """
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    cr = np.cross(b - a, c - a)
    area_c = 0.5 * np.linalg.norm(cr, axis=1)
    flat = faces.ravel()
    n_v = np.empty_like(pts)
    for k in range(3):
        n_v[:, k] = np.bincount(flat, weights=np.repeat(cr[:, k], 3), minlength=len(pts))
    n_v /= np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-30)
    area_v = np.bincount(flat, weights=np.repeat(area_c, 3), minlength=len(pts)) / 3.0
    centroid = (pts * area_v[:, None]).sum(0) / max(area_v.sum(), 1e-30)
    used = area_v > 0
    frac_out = float((((pts[used] - centroid) * n_v[used]).sum(1) > 0).mean())
    return cr, area_c, n_v, area_v, frac_out


def pressure_force(p, faces, cr):
    """Pressure force on the body, F = - sum over triangles of p_face n A (outward normals).
    p_face is the mean of the three vertex values. Units: m^4/s^2 for kinematic pressure."""
    p_c = p[faces].mean(1)
    return -(p_c[:, None] * (0.5 * cr)).sum(0)


def sample_rows(cid: str, n: int, n_keep: int, candidates=None):
    """n_keep vertex indices, the same for a car on every run, in random order (so that the first k
    rows of a stored sample are themselves a uniform sample; files list the mirrored half and the
    wheels last). With candidates, draw only from those (the vertices that belong to a triangle)."""
    rng = np.random.default_rng(zlib.crc32(cid.encode()))
    if candidates is None:
        return rng.choice(n, n_keep, replace=n < n_keep)
    m = len(candidates)
    return candidates[rng.choice(m, n_keep, replace=m < n_keep)]


def process(item, n_keep: int = 40000):
    """item = (car id, path). Returns (record, arrays or None, error or None)."""
    cid, path = item
    t0 = time.time()
    try:
        pts, faces, p, pname = load_mesh(path)
        faces, orep = orient(pts, faces)
        cr, area_c, n_v, area_v, frac_out = geometry(pts, faces)
        F = pressure_force(p, faces, cr)
        idx = sample_rows(cid, len(pts), n_keep, np.nonzero(area_v > 0)[0])
        rec = dict(cid=cid, n_points=int(len(pts)), n_faces=int(len(faces)), area=float(area_c.sum()),
                   F=[float(v) for v in F], frac_out=frac_out, p_name=pname, volume=orep["volume"],
                   volume_before=orep["volume_before"], parts=orep["parts"],
                   groups_flipped=orep["groups_flipped"], faces_flipped=orep["faces_flipped"],
                   bmin=[float(v) for v in pts.min(0)], bmax=[float(v) for v in pts.max(0)],
                   p_mean=float(p.mean()), p_std=float(p.std()), p_min=float(p.min()), p_max=float(p.max()),
                   secs=round(time.time() - t0, 3))
        arrs = (pts[idx].astype(np.float32), n_v[idx].astype(np.float16), p[idx].astype(np.float16),
                area_v[idx].astype(np.float32))
        return rec, arrs, None
    except Exception as e:  # a bad file must not stop the other 8,000
        return dict(cid=cid, secs=round(time.time() - t0, 3)), None, repr(e)


def full_resolution(path: str):
    """Everything a render or a full resolution evaluation needs, for one car."""
    pts, faces, p, _ = load_mesh(path)
    faces, _ = orient(pts, faces)
    cr, area_c, n_v, area_v, frac_out = geometry(pts, faces)
    return dict(points=pts.astype(np.float32), faces=faces.astype(np.int32), p=p.astype(np.float32),
                normals=n_v.astype(np.float32), area_v=area_v.astype(np.float32),
                F=pressure_force(p, faces, cr).astype(np.float64), frac_out=frac_out)
