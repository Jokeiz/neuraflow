"""Write the synthetic raw dataset in fixture/input/raw: 27 small fake cars in the folder layout and with
the file names of the Kaggle copy of DrivAerNet++ PressureVTK, in both kinds of files the probe found
(mirrored half cars with one side wound inwards, and full cars wound inwards), with a pressure field that
behaves like a car's (stagnation at the nose, suction on the shoulders, a base pressure behind), so the
prep notebook, the training notebook and their checks can be run end to end before a Kaggle session.

    python 7_Code/cars3d/make_fixture.py
"""
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_prep_core import ellipsoid, mirrored_half  # noqa: E402

RAW = os.path.join(HERE, "fixture", "input", "raw")
SUB = "E_S_WWC_WM/PressureVTK"
CARS = (["E_S_WWC_WM/E_S_WWC_WM_550"] + [f"E_S_WW_WM/E_S_WW_WM_{k:03d}" for k in range(1, 11)] + ["E_S_WW_WM/E_S_WW_WM_615"]
        + [f"F_D_WM_WW_1/DrivAer_F_D_WM_WW_{k:04d}" for k in range(2, 8)] + ["F_D_WM_WW_1/DrivAer_F_D_WM_WW_1877"]
        + ["F_S_WWC_WM/F_S_WWC_WM_541"] + [f"N_S_WWC_WM/N_S_WWC_WM_{k:03d}" for k in range(1, 5)]
        + [f"N_S_WW_WM/N_S_WW_WM_{k:03d}" for k in range(1, 4)])


def car(k, rng):
    a, b, c = 2.3 + 0.2 * rng.random(), 0.85 + 0.1 * rng.random(), 0.65 + 0.1 * rng.random()
    pts, faces = ellipsoid(nt=64, nf=108, a=a, b=b, c=c)
    pts = pts + np.array([a - 0.45, 0.0, c])                  # nose near x = -0.45, floor at z = 0
    return pts, faces, (a, b, c)


def pressure(pts, abc, rng):
    """Kinematic pressure (m^2/s^2) at U = 30 m/s from the outward normal of the ellipsoid."""
    a, b, c = abc
    centre = np.array([a - 0.45, 0.0, c])
    n = (pts - centre) / np.array([a, b, c]) ** 2
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    base = -0.1 - 0.1 * rng.random()                           # pressure drag coefficient about 0.25 to 0.33
    cp = np.where(n[:, 0] < 0, -1.2 + 2.2 * np.sqrt(np.abs(n[:, 0])), base - 0.3 * (1 - n[:, 0]) ** 4)
    cp = cp - 0.2 * (pts[:, 2] < 0.15 * c) + 0.05 * np.sin(3 * pts[:, 0])
    return 450.0 * cp


def write_vtk(path, pts, faces, p):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    poly = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(pts.astype(np.float32), deep=True))
    poly.SetPoints(vp)
    cells = vtk.vtkCellArray()
    cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(faces), 1), 3), faces]).ravel().astype(np.int64), deep=True))
    poly.SetPolys(cells)
    arr = numpy_to_vtk(p.astype(np.float32), deep=True)
    arr.SetName("p")
    poly.GetPointData().AddArray(arr)
    w = vtk.vtkPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(poly)
    w.SetFileTypeToBinary()
    w.Write()


def main():
    shutil.rmtree(RAW, ignore_errors=True)
    rng = np.random.default_rng(7)
    for k, rel in enumerate(CARS):
        pts, faces, abc = car(k, rng)
        if "F_D_WM_WW" in rel:
            P2, F2 = pts, faces[:, [0, 2, 1]]                  # full car, every normal into the body
        else:
            P2, F2, _ = mirrored_half(pts, faces)              # mirrored half car, one side wound inwards
            used = np.unique(F2)                               # drop the unused vertices of the original side
            remap = -np.ones(len(P2), np.int64)
            remap[used] = np.arange(len(used))
            P2, F2 = P2[used], remap[F2]
        p = pressure(P2, abc, rng)
        path = os.path.join(RAW, SUB, rel + ".vtk")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_vtk(path, P2, F2, p)
    print(len(CARS), "fake cars in", RAW)


if __name__ == "__main__":
    main()
