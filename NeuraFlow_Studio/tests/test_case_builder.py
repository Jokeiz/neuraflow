"""The case builder must write exactly what the AirfRANS generator wrote.

The golden hashes were produced by scripts/parity_check_naca_simulation.py, which
runs the original Extrality/NACA_simulation functions side by side with ours.
Transcendental functions can differ in the last bit between C libraries, so the
byte comparison is enforced on Linux (where the benchmark and our workers run);
elsewhere the numeric checks still apply.

They can also differ between processors under the same library. On 12 November 2026 the
four byte tests failed in the clean CI container with unchanged code and library versions,
and passed again on the next run, on another machine: NumPy computes sin, cos and exp with
different vector code for different instruction sets, and blockMeshDict prints those values
in full. A later run on a machine with AVX512 confirmed it: the byte tests failed there,
passed on the same machine with NumPy's AVX512 code paths switched off
(NPY_DISABLE_CPU_FEATURES), and the numbers of the two versions of the file differed by
4.7e-12 to 7.7e-12 at most (relative; the largest ratios belong to values near zero).

Every other file is still required to be byte identical on any machine. For blockMeshDict
the hash is tried first; if it differs, the file must hold the same text as the golden
copy (tests/golden/blockMeshDict, written by scripts/ci_modal.py on a machine where the
hash matches) with every number equal to ten significant digits, a tolerance thirteen
times the largest difference measured.
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

from neuraflow.cfd.case import AirfoilCase, build_case, default_iterations
from neuraflow.cfd.grading import MeshParameters, cell_count, dict_grading

GOLDEN = json.loads((Path(__file__).parent / "golden" / "case_hashes.json").read_text())
GOLDEN_MESH = Path(__file__).parent / "golden" / "blockMeshDict"
NAMES = list(GOLDEN)
TOLERANCE = 1e-10          # relative, for blockMeshDict on a processor that takes another vector code path
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def numeric_difference(a: str, b: str):
    """Largest relative difference between the numbers of two texts that are otherwise identical;
    None when the texts differ in anything but the value of a number."""
    na, nb = _NUM.findall(a), _NUM.findall(b)
    if len(na) != len(nb) or _NUM.sub("#", a) != _NUM.sub("#", b):
        return None
    worst = 0.0
    for x, y in zip(na, nb):
        if x != y:
            fx, fy = float(x), float(y)
            worst = max(worst, abs(fx - fy) / max(abs(fx), abs(fy), 1e-300))
    return worst


def test_numeric_difference_sees_only_numbers():
    a = "vertices ( (0.1 2.5e-3 -7) (1 2 3) );"
    assert numeric_difference(a, a) == 0.0
    assert numeric_difference(a, a.replace("2.5e-3", "2.5000000000001e-3")) == pytest.approx(4e-14, rel=0.2)
    assert numeric_difference(a, a.replace("vertices", "edges")) is None        # other text changed
    assert numeric_difference(a, a.replace("(1 2 3)", "(1 2)")) is None           # a number is missing


@pytest.mark.parametrize("name", NAMES)
def test_name_round_trip(name):
    assert AirfoilCase.from_name(name).name == name


@pytest.mark.parametrize("name", NAMES)
def test_expected_cells(name, tmp_path):
    info = build_case(AirfoilCase.from_name(name), tmp_path / "case")
    assert info["expected_cells"] == GOLDEN[name]["expected_cells"]
    assert 250_000 <= info["expected_cells"] <= 310_000      # the paper: 250k to 300k cells


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="byte parity is checked on Linux")
@pytest.mark.parametrize("name", NAMES)
def test_files_byte_identical_to_benchmark_generator(name, tmp_path):
    root = tmp_path / "case"
    build_case(AirfoilCase.from_name(name), root)
    got = {str(p.relative_to(root)).replace(os.sep, "/"): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith(".foam")}
    want = GOLDEN[name]["files"]
    if got == want:
        return
    # same code on another processor: only blockMeshDict may differ, and only in the last digits
    assert set(got) == set(want)
    assert sorted(k for k in want if got[k] != want[k]) == ["system/blockMeshDict"]
    ref = GOLDEN_MESH / f"{name}.txt"
    assert ref.exists(), "blockMeshDict differs from its golden hash and there is no golden text to compare with"
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == want["system/blockMeshDict"], "the golden text is stale"
    d = numeric_difference((root / "system" / "blockMeshDict").read_text(), ref.read_text())
    assert d is not None and d < TOLERANCE, d


def test_sst_and_sa_initial_fields(tmp_path):
    name = NAMES[0]
    sst = tmp_path / "sst"
    build_case(AirfoilCase.from_name(name), sst)
    assert (sst / "0" / "k").exists() and (sst / "0" / "omega").exists()
    assert not (sst / "0" / "nuTilda").exists()
    assert "kOmegaSST" in (sst / "constant" / "turbulenceProperties").read_text()

    c = AirfoilCase.from_name(name)
    sa_case = AirfoilCase(c.section, c.flow, turbulence="SA")
    sa = tmp_path / "sa"
    build_case(sa_case, sa)
    assert (sa / "0" / "nuTilda").exists() and not (sa / "0" / "k").exists()
    assert "SpalartAllmaras" in (sa / "constant" / "turbulenceProperties").read_text()


def test_iterations_rule():
    assert default_iterations(10.0) == 20000
    assert default_iterations(-5.0) == 20000
    assert default_iterations(10.5) == 40000


def test_grading_cell_count_consistent():
    c = AirfoilCase.from_name(NAMES[1])
    m = MeshParameters()
    g = dict_grading(m.L, m.y_h, m.y_hd, m.x_h, m.y_exp, m.x_exp, m.x_expd, c.flow.aoa_deg,
                     c.section.coordinates(2000))
    assert cell_count(g) == GOLDEN[NAMES[1]]["expected_cells"]
    assert g["xMin"] == -200 and isinstance(g["xMin"], int)
