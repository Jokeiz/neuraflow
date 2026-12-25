"""The 3D wing CFD case (neuraflow.wing3d.cfd3d): the surface it meshes, the case files, and the readers that
turn OpenFOAM's output into the numbers compared with the strip method."""
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from neuraflow.geometry.naca import coordinates
from neuraflow.wing3d.cfd3d import (
    Wing3DCase,
    converged_mean,
    half_wing_surface,
    read_check_mesh,
    read_force_history,
    read_layer_coverage,
    signed_volume,
    write_stl,
)
from neuraflow.wing3d.geometry import Wing


def winner():
    return Wing(span=12.0, root_chord=2 * 14.4 / (12 * 1.4), taper=0.4, twist_tip_deg=-0.5,
                root_section=(2.897, 3.246, 12.115))


def test_surface_is_closed_outward_and_has_the_right_volume():
    w = winner()
    V, F = half_wing_surface(w, n_chord=120, n_span=40, root_overlap=0.05)
    edges = Counter(tuple(sorted(e)) for e in np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]))
    assert set(edges.values()) == {2}                         # every edge shared by exactly two triangles
    directed = Counter(map(tuple, np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
    assert max(directed.values()) == 1                        # consistent winding
    loop = coordinates(w.root_section, nb_samples=2000)
    a = 0.5 * abs(np.dot(loop[:, 0], np.roll(loop[:, 1], 1)) - np.dot(loop[:, 1], np.roll(loop[:, 0], 1)))
    y = np.linspace(0, w.semi_span, 2001)
    expected = np.trapezoid(a * w.chord(y / w.semi_span) ** 2, y) + a * w.root_chord ** 2 * 0.05
    assert signed_volume(V, F) == pytest.approx(expected, rel=2e-3)   # positive: normals point outward
    assert V[:, 1].min() == pytest.approx(-0.05) and V[:, 1].max() == pytest.approx(w.semi_span)


def test_tip_is_washed_out_about_the_quarter_chord():
    w = winner()
    V, _ = half_wing_surface(w, n_chord=100, n_span=20)
    tip = V[np.isclose(V[:, 1], w.semi_span)]
    le, te = tip[np.argmin(tip[:, 0])], tip[np.argmax(tip[:, 0])]
    c = float(w.chord(1.0))
    assert te[0] - le[0] == pytest.approx(c, rel=1e-3)
    chord_angle = math.degrees(math.atan2(le[2] - te[2], te[0] - le[0]))     # nose up positive
    root = V[np.isclose(V[:, 1], 0.0, atol=1e-9)] if np.any(np.isclose(V[:, 1], 0.0, atol=1e-9)) else None
    assert root is not None
    rle, rte = root[np.argmin(root[:, 0])], root[np.argmax(root[:, 0])]
    root_angle = math.degrees(math.atan2(rle[2] - rte[2], rte[0] - rle[0]))
    assert chord_angle - root_angle == pytest.approx(-0.5, abs=0.02)


def test_binary_stl_header_does_not_start_with_solid(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    write_stl(tmp_path / "t.stl", V, np.array([[0, 1, 2]]))
    raw = (tmp_path / "t.stl").read_bytes()
    assert not raw.startswith(b"solid") and len(raw) == 80 + 4 + 50


def test_case_files_and_settings():
    case = Wing3DCase(winner(), alpha_deg=3.2148, base_cell=2.0)
    f = case.files(n_proc=16)
    assert "midplane { type symmetryPlane" in f["system/blockMeshDict"]     # not named symmetry (constraint clash)
    assert "numberOfSubdomains 16" in f["system/decomposeParDict"]
    assert "wing.stl { type triSurfaceMesh; name wing; }" in f["system/snappyHexMeshDict"]
    assert "kOmegaSST" in f["constant/turbulenceProperties"]
    assert "nutUSpaldingWallFunction" in f["0.orig/nut"]
    assert np.dot(case.lift_dir, case.drag_dir) == pytest.approx(0.0, abs=1e-12)
    assert np.dot(case.free_stream / case.speed, case.drag_dir) == pytest.approx(1.0)
    assert case.ref_area == pytest.approx(7.2) and case.blocks() == (30, 12, 20)
    assert 30 < case.y_plus_estimate() < 300                  # wall functions: the log layer
    medium = Wing3DCase(winner(), alpha_deg=3.2148, base_cell=2.0 / math.sqrt(2))
    assert medium.surface_cell() == pytest.approx(case.surface_cell() / math.sqrt(2))
    k, w = case.free_stream_turbulence()
    assert k > 0 and w == pytest.approx(5 * 51 / 60)
    hier = Wing3DCase(winner(), alpha_deg=3.0, decompose="hierarchical").files(n_proc=8)["system/decomposeParDict"]
    assert "n (4 2 1)" in hier


def test_force_history_readers(tmp_path):
    d = tmp_path / "postProcessing" / "forceCoeffs1" / "0"
    d.mkdir(parents=True)
    lines = ["# Force coefficients", "# Time Cd Cs Cl CmRoll CmPitch CmYaw Cd(f) Cd(r) Cs(f) Cs(r) Cl(f) Cl(r)"]
    for i in range(1, 301):
        cl = 0.5 + 0.1 * math.exp(-i / 30)
        lines.append(f"{i} 0.02 0 {cl} 0 0 0 0 0 0 0 0 0")
    (d / "coefficient.dat").write_text("\n".join(lines) + "\n")
    h = read_force_history(tmp_path)
    assert h["Time"][-1] == 300 and len(h["Cl"]) == 300
    m = converged_mean(h, "Cl", window=100)
    assert m["mean"] == pytest.approx(0.5, abs=1e-3) and m["band_rel"] < 1e-3


def test_mesh_log_readers(tmp_path):
    (tmp_path / "log.checkMesh").write_text("    points:           1374517\n    faces:            3779567\n"
                                            "    cells:            1204450\n    Mesh non-orthogonality Max: 64.9 "
                                            "average: 6.1\n ***Max skewness = 5.27, 2 highly skew faces\n"
                                            "Failed 1 mesh checks.\n")
    r = read_check_mesh(tmp_path / "log.checkMesh")
    assert r["cells"] == 1204450 and r["max_non_ortho"] == pytest.approx(64.9) and r["failed_checks"] == 1
    assert r["mesh_ok"] is False
    (tmp_path / "log.snappyHexMesh").write_text("patch faces    layers   overall thickness\n"
                                                "wing 96889    5.57     0.0124    96.1    \n")
    lay = read_layer_coverage(tmp_path / "log.snappyHexMesh")
    assert lay == {"faces": 96889, "mean_layers": 5.57, "thickness_m": 0.0124, "thickness_pct_of_desired": 96.1}


def test_surface_integration_obeys_the_divergence_theorem():
    """With p = x on a closed body, the pressure force is minus its volume along x."""
    pv = pytest.importorskip("pyvista")
    from neuraflow.wing3d.cfd3d import integrate_surface
    body = pv.ParametricEllipsoid(2.0, 0.6, 0.3, u_res=120, v_res=120, w_res=2).triangulate().clean()
    body = body.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)
    centres = body.cell_centers().points
    body.cell_data["p"] = centres[:, 0]
    case = Wing3DCase(winner(), alpha_deg=0.0, speed=1.0)
    r = integrate_surface(body, case, n_bins=10)
    vol = 4 / 3 * math.pi * 2.0 * 0.6 * 0.3
    q_a = 0.5 * case.ref_area
    assert r["CD_pressure"] * q_a == pytest.approx(-vol, rel=0.02)     # force along the drag direction is -V
    assert abs(r["CL_pressure"] * q_a) < 0.02 * vol
    # a shear field with a normal part: only the tangential part is integrated
    nrm = np.asarray(body.cell_data["Normals"])
    body.cell_data["wallShearStress"] = np.tile([1.0, 0.0, 0.0], (body.n_cells, 1)) + 5.0 * nrm
    r = integrate_surface(body, case, n_bins=10)
    assert 0.7 < r["shear_normal_share"] < 1.0
    assert r["CD_viscous_tangential"] < 0                     # a uniform +x stress on the fluid pulls the body back


def test_force_split_from_the_solver_log(tmp_path):
    from neuraflow.wing3d.cfd3d import read_force_split
    block = ("forceCoeffs forceCoeffs1 execute:\n    Coefficients\n"
             "        Cd       : 0.019846735\t(pressure: 0.013056609\tviscous: 0.0067901261)\n"
             "        Cl       : 0.50498855\t(pressure: 0.50496074\tviscous: 2.7808923e-05)\n"
             "        Cd(f)    : 1.0106332\n")
    older = block.replace("0.0198", "0.0197")
    (tmp_path / "log.simpleFoam").write_text("Time = 1999\n" + older + "Time = 2000\n" + block)
    r = read_force_split(tmp_path / "log.simpleFoam")
    assert r["Cd"] == {"total": 0.019846735, "pressure": 0.013056609, "viscous": 0.0067901261}
    assert r["Cl"]["viscous"] == pytest.approx(2.7808923e-05) and "Cd(f)" not in r


# ------------------------------------------------- three grids: order, extrapolation, uncertainty (December 2026)
ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "docs" / "results" / "wings3d" / "cfd_check.json"


def compare_script():
    spec = importlib.util.spec_from_file_location("wing3d_cfd_compare", ROOT / "scripts" / "wing3d_cfd_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("order", [1.0, 1.7, 2.0])
def test_grid_convergence_finds_the_order_and_the_exact_value(order):
    """Values made as f = exact + C h^order on three grids give back the order and the exact value."""
    r, exact, c = math.sqrt(2.0), 0.0184, 0.0011
    coarse, medium, fine = (exact + c * h ** order for h in (r * r, r, 1.0))
    cv = compare_script().grid_convergence(coarse, medium, fine)
    assert cv["kind"] == "monotone" and cv["asymptotic"]
    assert cv["order"] == pytest.approx(order) and cv["extrapolated"] == pytest.approx(exact)
    # the index of the fine grid is 1.25 times the distance to the extrapolated value
    assert cv["gci_fine"] == pytest.approx(1.25 * (fine - exact) / fine)
    assert cv["gci_medium"] > cv["gci_fine"]


def test_grid_convergence_refuses_values_that_do_not_settle():
    gc = compare_script().grid_convergence
    assert gc(1.0, 1.2, 1.1)["kind"] == "oscillatory"
    assert gc(1.0, 1.1, 1.3)["kind"] == "diverging"
    assert gc(1.0, 1.1, 1.1)["kind"] == "flat"
    assert "extrapolated" not in gc(1.0, 1.1, 1.3)
    slow = gc(1.30, 1.20, 1.105)                      # monotone, but far below first order: not to be trusted
    assert slow["kind"] == "monotone" and slow["asymptotic"] is False


@pytest.mark.skipif(not CHECK.exists(), reason="result files not present")
def test_studio_shows_the_three_grids_of_the_result_file():
    check = json.loads(CHECK.read_text())
    assert list(check["grids"]) == ["coarse", "medium", "fine"]
    cells = [g["cells"] for g in check["grids"].values()]
    assert cells == sorted(cells) and cells[-1] > 4e6
    for g in check["grids"].values():                 # every run settled, and its lift is within 1 percent
        assert g["CD_band_rel"] < 1e-3 and abs(g["CL_vs_strip"]) < 0.01
    cv = check["convergence"]["CD"]
    assert cv["asymptotic"] and 0.05 < cv["extrapolated_vs_strip"] < 0.09 and cv["gci_fine"] < 0.04
    data = ROOT / "web" / "studio" / "data" / "data.js"
    if not data.exists():
        pytest.skip("the Studio's data file is not here")
    text = data.read_text(encoding="utf-8")
    cfd = json.loads(text[text.index("{"):text.rindex("}") + 1])["wings3d"]["cfd"]["cruise"]
    assert cfd["convergence"]["CD"] == cv
    assert {k: g["CD"] for k, g in cfd["grids"].items()} == {k: g["CD"] for k, g in check["grids"].items()}
