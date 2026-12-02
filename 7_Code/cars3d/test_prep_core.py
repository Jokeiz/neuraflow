"""Tests of prep_core on synthetic surfaces shaped like the two kinds of DrivAerNet++ PressureVTK files.

    python 7_Code/cars3d/test_prep_core.py        (or pytest)

An ellipsoid stands in for the car. With p = x the pressure force is exactly F = -(V, 0, 0) on any
closed surface with outward normals (divergence theorem), and with p constant it is zero, so a wrongly
wound part shows up at once.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep_core as P  # noqa: E402


def ellipsoid(nt=48, nf=64, a=2.0, b=0.9, c=0.7, centre=(0.0, 0.0, 0.0)):
    """Closed triangulated ellipsoid, poles on the x axis, outward winding. nf is a multiple of 4 so
    two meridians lie exactly in the plane y = 0 (the seam of a mirrored half)."""
    th = np.linspace(0, np.pi, nt + 1)[1:-1]
    ph = np.arange(nf) * 2 * np.pi / nf
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    x, y, z = a * np.cos(T), b * np.sin(T) * np.cos(Ph), c * np.sin(T) * np.sin(Ph)
    y[np.abs(y) < 1e-12] = 0.0
    pts = np.concatenate([[[a, 0, 0]], np.stack([x, y, z], -1).reshape(-1, 3), [[-a, 0, 0]]])
    vid = lambda i, j: 1 + i * nf + (j % nf)  # noqa: E731
    faces = [(0, vid(0, j), vid(0, j + 1)) for j in range(nf)]
    for i in range(nt - 2):
        for j in range(nf):
            faces += [(vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)), (vid(i, j), vid(i + 1, j + 1), vid(i, j + 1))]
    last = len(pts) - 1
    faces += [(last, vid(nt - 2, j + 1), vid(nt - 2, j)) for j in range(nf)]
    faces = np.array(faces, np.int64)
    if signed_volume(pts, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    return pts + np.asarray(centre, float), faces


def signed_volume(pts, faces):
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    return float((np.cross(b - a, c - a)[:, 0] * (a[:, 0] + b[:, 0] + c[:, 0]) / 3).sum() / 2)


def mirrored_half(pts, faces):
    """Keep the side y <= 0 and mirror it to y > 0 without changing the vertex order, sharing the seam
    vertices: the mirrored side ends up wound inwards, as in the dataset's half car files."""
    keep = np.all(pts[faces][:, :, 1] <= 0, axis=1)
    fh = faces[keep]
    used = np.unique(fh)
    seam = used[pts[used, 1] == 0]
    off = used[pts[used, 1] < 0]
    new_id = {int(v): len(pts) + k for k, v in enumerate(off)}
    mp = np.arange(len(pts))
    for v, n in new_id.items():
        mp[v] = n
    mirror_pts = pts[off] * np.array([1, -1, 1])
    P2 = np.concatenate([pts, mirror_pts])
    F2 = np.concatenate([fh, mp[fh]])
    assert len(seam) > 0
    return P2, F2, len(fh)


def force(pts, faces, p):
    cr, *_ = P.geometry(pts, faces)
    return P.pressure_force(p, faces, cr)


def check_closed_forces(pts, faces, tag, tol=1e-9):
    V = signed_volume(pts, faces)
    assert V > 0, (tag, V)
    F_lin = force(pts, faces, pts[:, 0].copy())
    F_const = force(pts, faces, np.full(len(pts), 7.0))
    scale = abs(V)
    assert np.allclose(F_lin, [-V, 0, 0], atol=tol * 10 * scale), (tag, F_lin, V)
    assert np.allclose(F_const, 0, atol=tol * 100 * scale), (tag, F_const)
    return V


def test_outward_unchanged():
    pts, faces = ellipsoid()
    out, rep = P.orient(pts, faces)
    assert rep["faces_flipped"] == 0 and rep["parts"] == 1
    check_closed_forces(pts, out, "outward")


def test_inward_full_car():
    pts, faces = ellipsoid()
    out, rep = P.orient(pts, faces[:, [0, 2, 1]])
    assert rep["faces_flipped"] == len(faces) and rep["groups_flipped"] == 2
    assert np.array_equal(np.sort(out, 1), np.sort(faces, 1))
    check_closed_forces(pts, out, "inward")


def test_mirrored_half_car():
    pts, faces = ellipsoid()
    P2, F2, n_half = mirrored_half(pts, faces)
    v_before = signed_volume(P2, F2)
    assert abs(v_before) < 1e-9, v_before                  # what the probe saw: volume about zero
    Fx_before = force(P2, F2, P2[:, 0].copy())
    assert abs(Fx_before[0]) < 1e-9 and abs(Fx_before[2]) < 1e-9     # drag and lift cancel exactly
    out, rep = P.orient(P2, F2)
    assert rep["groups_flipped"] == 1 and rep["faces_flipped"] == n_half, rep
    V = check_closed_forces(P2, out, "mirrored")
    V_ref = signed_volume(pts, faces)
    assert abs(V - V_ref) / V_ref < 0.02, (V, V_ref)        # same shape up to the seam triangulation


def test_two_parts_wheel_inward():
    body, fb = ellipsoid()
    wheel, fw = ellipsoid(nt=16, nf=24, a=0.3, b=0.12, c=0.3, centre=(1.2, 0.95, -0.4))
    pts = np.concatenate([body, wheel])
    faces = np.concatenate([fb, fw[:, [0, 2, 1]] + len(body)])
    out, rep = P.orient(pts, faces)
    assert rep["parts"] == 2 and rep["groups_flipped"] == 1 and rep["faces_flipped"] == len(fw), rep
    check_closed_forces(pts, out, "two parts")


def test_vertex_normals_outward_after_orient():
    pts, faces = ellipsoid()
    P2, F2, _ = mirrored_half(pts, faces)
    out, _ = P.orient(P2, F2)
    _, _, n_v, area_v, frac_out = P.geometry(P2, out)
    radial = P2 / np.array([2.0, 0.9, 0.7]) ** 2           # gradient of the ellipsoid's implicit function
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    used = np.unique(out)
    assert (np.sum(n_v[used] * radial[used], 1) > 0.95).all()   # every vertex, the seam included
    assert frac_out > 0.99


def test_process_and_full_resolution_from_vtk_file():
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pts, faces = ellipsoid()
    P2, F2, _ = mirrored_half(pts, faces)
    p = P2[:, 0] * 100.0 - 50.0
    poly = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(P2.astype(np.float32), deep=True))
    poly.SetPoints(vp)
    cells = vtk.vtkCellArray()
    cells.SetCells(len(F2), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(F2), 1), 3), F2]).ravel(), deep=True))
    poly.SetPolys(cells)
    arr = numpy_to_vtk(p.astype(np.float32), deep=True)
    arr.SetName("p")
    poly.GetPointData().AddArray(arr)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "N_S_WW_WM_001.vtk")
        w = vtk.vtkPolyDataWriter()
        w.SetFileName(path)
        w.SetInputData(poly)
        w.SetFileTypeToBinary()
        w.Write()
        rec, arrs, err = P.process(("N_S_WW_WM_001", path), n_keep=500)
        assert err is None, err
        full = P.full_resolution(path)
    V = rec["volume"]
    assert rec["groups_flipped"] == 1 and V > 0 and abs(rec["volume_before"]) < 1e-3 * V, rec
    assert abs(rec["F"][0] + 100.0 * V) < 1e-3 * 100 * V and abs(rec["F"][1]) < 1e-3 * 100 * V, rec["F"]
    assert np.allclose(full["F"], rec["F"], rtol=1e-6, atol=1e-6)
    xyz, nrm, pp, area = arrs
    assert xyz.shape == (500, 3) and nrm.dtype == np.float16 and area.min() > 0
    # the pressure force estimated from the sample (vertex normals and areas, scaled by the area ratio
    # as in the training notebook) is close to the exact one
    Fs = -(pp.astype(np.float64)[:, None] * nrm.astype(np.float64) * area[:, None]).sum(0) * (rec["area"] / area.sum())
    assert abs(Fs[0] / rec["F"][0] - 1) < 0.15, (Fs, rec["F"])
    # the sample is in random order: its first half is spread over both sides of the car
    first = xyz[:250]
    assert 0.3 < (first[:, 1] > 0).mean() < 0.7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
