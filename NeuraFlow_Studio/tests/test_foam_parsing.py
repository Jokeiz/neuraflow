from pathlib import Path

import pytest

from neuraflow.cfd import foam
from neuraflow.cfd.pipeline import converged

COEF_HEADER = """# Force coefficients
# dragDir           : (9.997290e-01 2.327961e-02 0.000000e+00)
# CofR              : (0.000000e+00 0.000000e+00 0.000000e+00)
# Time          \tCd\tCs\tCl\tCmRoll\tCmPitch\tCmYaw\tCd(f)\tCd(r)\tCs(f)\tCs(r)\tCl(f)\tCl(r)
"""


def write_coefficients(tmp: Path, n: int, cd_end: float, cl_end: float, wobble: float):
    d = tmp / "postProcessing" / "forceCoeffs1" / "0"
    d.mkdir(parents=True)
    rows = []
    for i in range(1, n + 1):
        f = 1 + wobble * (n - i) / n
        rows.append(f"{i}\t{cd_end * f:.6e}\t0\t{cl_end * f:.6e}\t0\t-0.03\t0\t0\t0\t0\t0\t0\t0")
    (d / "coefficient.dat").write_text(COEF_HEADER + "\n".join(rows) + "\n")


def test_force_coefficients_and_convergence(tmp_path):
    write_coefficients(tmp_path, 5000, 0.0115, 0.149, wobble=0.01)
    c = foam.read_force_coefficients(tmp_path)
    assert c["iterations"] == 5000
    assert c["Cd"] == pytest.approx(0.0115, rel=1e-5) and c["Cl"] == pytest.approx(0.149, rel=1e-5)
    # wobble of 1 percent over the whole run is 0.2 percent over the last 1000 iterations
    assert c["Cd_range_last_1000_rel"] == pytest.approx(0.002, rel=0.01)
    assert converged(c)


def test_not_converged(tmp_path):
    write_coefficients(tmp_path, 1200, 0.0115, 0.149, wobble=0.5)
    assert not converged(foam.read_force_coefficients(tmp_path))


def test_resumed_history_is_merged_in_time_order(tmp_path):
    # first run wrote 1..12000 before pre emption (rows past the 10000 checkpoint included);
    # the resumed run restarts at 10000 and writes its own folder, whose rows must win
    base = tmp_path / "postProcessing" / "forceCoeffs1"
    first = [f"{i}\t0.0200\t0\t1.00\t0\t0\t0\t0\t0\t0\t0\t0\t0" for i in range(1, 12001)]
    second = [f"{i}\t0.0100\t0\t1.20\t0\t0\t0\t0\t0\t0\t0\t0\t0" for i in range(10001, 20001)]
    (base / "0").mkdir(parents=True)
    (base / "10000").mkdir()
    (base / "0" / "coefficient.dat").write_text(COEF_HEADER + "\n".join(first) + "\n")
    (base / "10000" / "coefficient.dat").write_text(COEF_HEADER + "\n".join(second) + "\n")
    c = foam.read_force_coefficients(tmp_path)
    assert c["iterations"] == 20000 and c["Cd"] == pytest.approx(0.01) and c["Cl"] == pytest.approx(1.2)
    assert c["Cd_range_last_1000_rel"] == 0.0
    # y+ from the folder with the latest start time, compared as numbers (10000 after 2500)
    for start, mean in (("2500", 1.0), ("10000", 2.0)):
        d = tmp_path / "postProcessing" / "yplus" / start
        d.mkdir(parents=True)
        (d / "yPlus.dat").write_text(f"# Time patch min max average\n{start}\taerofoil\t0.1\t3.0\t{mean}\n")
    assert foam.read_yplus(tmp_path)["mean"] == 2.0


def test_low_lift_case_uses_absolute_floor():
    # the benchmark case airFoil2D_SST_31.812_1.334_...: lift band 0.54 percent of 0.149
    c = {"Cl": 0.149413, "Cl_range_last_1000_rel": 0.00543, "Cd": 0.0116, "Cd_range_last_1000_rel": 0.00166}
    assert converged(c)
    assert not converged({**c, "Cd_range_last_1000_rel": 0.02})
    assert not converged({**c, "Cl": 1.2, "Cl_range_last_1000_rel": 0.01})


def test_solver_log(tmp_path):
    log = tmp_path / "log.simpleFoam"
    log.write_text(
        "Time = 1\n\nsmoothSolver:  Solving for Ux, Initial residual = 1, Final residual = 0.01, No Iterations 3\n"
        "DICPCG:  Solving for p, Initial residual = 1, Final residual = 1e-3, No Iterations 10\n"
        "ExecutionTime = 0.5 s  ClockTime = 1 s\n\n"
        "Time = 2\n\nsmoothSolver:  Solving for Ux, Initial residual = 1e-3, Final residual = 1e-6, No Iterations 3\n"
        "DICPCG:  Solving for p, Initial residual = 2e-4, Final residual = 1e-6, No Iterations 10\n"
        "DICPCG:  Solving for p, Initial residual = 1e-5, Final residual = 1e-7, No Iterations 10\n"
        "ExecutionTime = 1.25 s  ClockTime = 2 s\n\nEnd\n")
    it, res, ex = foam.parse_solver_log(log)
    assert it == 2 and ex == 1.25
    assert res == {"Ux": 1e-3, "p": 2e-4}       # first solve of each field in the last iteration


def test_check_mesh_report(tmp_path):
    log = tmp_path / "log.checkMesh"
    log.write_text("Mesh stats\n    points:           564304\n    faces:            1124504\n"
                   "    cells:            280784\n    Mesh non-orthogonality Max: 87.1357 average: 12\n"
                   "    Max skewness = 0.865556 OK.\n    Max aspect ratio = 866.203 OK.\n\nMesh OK.\n")
    r = foam.check_mesh_report(log, 1.0)
    assert r.cells == 280784 and r.mesh_ok and r.max_non_orthogonality == pytest.approx(87.1357)


def test_mesh_quality_classification(tmp_path):
    base = "Mesh stats\n    points: 10\n    faces: 10\n    cells: 5\n"
    ok = tmp_path / "ok.log"
    ok.write_text(base + "Mesh OK.\n")
    assert foam.mesh_quality(foam.check_mesh_report(ok, 1)) == "ok"
    ar = tmp_path / "ar.log"
    ar.write_text(base + " ***High aspect ratio cells found, Max aspect ratio: 1238.49, number of cells 10\n"
                  "Failed 1 mesh checks.\n")
    assert foam.mesh_quality(foam.check_mesh_report(ar, 1)) == "acceptable"
    bad = tmp_path / "bad.log"
    bad.write_text(base + " ***High aspect ratio cells found, Max aspect ratio: 1238.49, number of cells 10\n"
                   " ***Zero or negative cell volume detected.  Minimum negative volume: -1e-12\n"
                   "Failed 2 mesh checks.\n")
    assert foam.mesh_quality(foam.check_mesh_report(bad, 1)) == "bad"
