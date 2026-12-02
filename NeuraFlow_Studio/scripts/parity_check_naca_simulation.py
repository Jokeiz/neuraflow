"""Check that our case builder writes the same OpenFOAM dictionaries as the AirfRANS generator.

Usage:
    git clone https://github.com/Extrality/NACA_simulation /tmp/NACA_simulation
    python scripts/parity_check_naca_simulation.py /tmp/NACA_simulation [--write-golden]

For each test design it runs the original functions (dict_grading,
blockMeshDict_generator, system_generator, init_generator) and our
neuraflow.cfd.case.build_case, then compares every file byte for byte.
With --write-golden it also stores sha256 hashes of the files in
tests/golden/case_hashes.json, which the unit tests check without needing the
original repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from neuraflow.cfd.case import (
    AirfoilCase,  # noqa: E402
    build_case,  # noqa: E402
)

DESIGNS = [  # (name as AirfRANS writes it); turbulence from the name
    "airFoil2D_SST_85.752_6.341_0.382_6.715_8.448",
    "airFoil2D_SST_31.812_1.334_0.371_3.287_0.0_19.548",
    "airFoil2D_SST_39.741_14.642_3.175_3.316_1.0_10.583",
    "airFoil2D_SST_65.202_-3.411_1.499_5.063_12.467",
]


def original_case(repo: Path, name: str, out: Path) -> None:
    cwd = os.getcwd()
    os.chdir(repo)                       # the original module reads params.yaml at import
    try:
        sys.path.insert(0, str(repo))
        import simulation_generator as sg  # noqa
        from naca_generator import naca_generator  # noqa
        params = dict(sg.params)
        c = AirfoilCase.from_name(name)
        params["Uinf"] = np.round(c.flow.inlet_speed, 3)
        params["aoa"] = np.round(c.flow.aoa_deg, 3)
        params["digits"] = tuple(np.round(c.section.digits, 3))
        params["turbulence"] = c.turbulence
        params["n_iter"] = 20000 if abs(params["aoa"]) <= 10 else 40000
        geometry = naca_generator(params["digits"], nb_samples=2000, scale=1, origin=(0, 0),
                                  cosine_spacing=True, verbose=False, CTE=True)
        g = sg.dict_grading(params["L"], params["y_h"], params["y_hd"], params["x_h"], params["y_exp"],
                            params["x_exp"], params["x_expd"], params["aoa"], geometry)
        path = str(out) + "/"
        shutil.copytree(repo / "Simulations" / "airFoil2DInit", out)
        sg.blockMeshDict_generator(path, geometry, g)
        sg.system_generator(path, params["Uinf"], params["aoa"], params["n_proc"],
                            n_iter=params["n_iter"], compressible=False)
        sg.init_generator(path, params["Uinf"], params["aoa"], 2 * params["L"], params["turbulence"],
                          params["y_h"], False)
    finally:
        os.chdir(cwd)


def file_hashes(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.endswith(".foam"):
            out[str(p.relative_to(root)).replace(os.sep, "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    write_golden = "--write-golden" in sys.argv
    golden = {}
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in DESIGNS:
            a, b = tmp / ("orig_" + name), tmp / ("ours_" + name)
            original_case(repo, name, a)
            info = build_case(AirfoilCase.from_name(name), b)
            ha, hb = file_hashes(a), file_hashes(b)
            same = ha == hb
            ok &= same
            print(f"{'SAME' if same else 'DIFF'}  {name}  files={len(hb)}  expected_cells={info['expected_cells']}")
            if not same:
                for k in sorted(set(ha) | set(hb)):
                    if ha.get(k) != hb.get(k):
                        print("   differs:", k)
                        if k in ha and k in hb:
                            fa, fb = (a / k).read_text().splitlines(), (b / k).read_text().splitlines()
                            for i, (la, lb) in enumerate(zip(fa, fb)):
                                if la != lb:
                                    print(f"      line {i + 1}:\n        orig: {la!r}\n        ours: {lb!r}")
                                    break
            golden[name] = {"files": hb, "expected_cells": info["expected_cells"]}
    if write_golden:
        dst = HERE.parent / "tests" / "golden" / "case_hashes.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(golden, indent=1))
        print("wrote", dst)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
