"""Build an OpenFOAM case for one aerofoil design, the way AirfRANS built its 1000 cases.

The case template under templates/airfoil2d and the dictionary edits below
reproduce Extrality/NACA_simulation (simulation_generator.py: blockMeshDict_generator,
system_generator, init_generator), which generated the AirfRANS benchmark with
OpenFOAM v2112, simpleFoam (SIMPLEC) and the k omega SST model (Bonnet et al.
2022, arXiv v3, section 3). The original edits template lines by line number; here
each edit is matched by key and checked, so a changed template fails loudly
instead of silently writing a wrong dictionary. Values are formatted with the
same shortest round trip representation the original produced with str().
"""
from __future__ import annotations

import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from neuraflow.cfd.grading import MeshParameters, cell_count, dict_grading
from neuraflow.geometry.naca import NacaSection
from neuraflow.physics import FlowCondition, density, kinematic_viscosity

TEMPLATE = Path(__file__).parent / "templates" / "airfoil2d"
Turbulence = Literal["SST", "SA"]


def fmt(v) -> str:
    """str() of the value as the benchmark's generator wrote it."""
    if isinstance(v, (bool, np.bool_)):
        raise TypeError("bool is not a dictionary value")
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def default_iterations(aoa_deg: float) -> int:
    """The benchmark ran 20000 SIMPLE iterations, 40000 above 10 degrees of incidence."""
    return 20000 if abs(aoa_deg) <= 10 else 40000


@dataclass(frozen=True)
class AirfoilCase:
    section: NacaSection
    flow: FlowCondition
    turbulence: Turbulence = "SST"
    n_iter: int | None = None
    n_proc: int = 16
    mesh: MeshParameters = field(default_factory=MeshParameters)

    @property
    def iterations(self) -> int:
        return self.n_iter if self.n_iter is not None else default_iterations(self.flow.aoa_deg)

    @property
    def name(self) -> str:
        """AirfRANS naming, airFoil2D_<model>_<speed>_<aoa>_<digits...>. The airfrans
        reader takes the speed and the incidence from this name, so it must be exact."""
        digits = "".join("_" + str(float(d)) for d in self.section.digits)
        return f"airFoil2D_{self.turbulence}_{float(self.flow.inlet_speed)}_{float(self.flow.aoa_deg)}{digits}"

    @classmethod
    def from_name(cls, name: str, **kw) -> "AirfoilCase":
        parts = name.split("_")
        if parts[0] != "airFoil2D" or len(parts) not in (7, 8):
            raise ValueError(f"not an AirfRANS case name: {name}")
        turbulence = parts[1]
        flow = FlowCondition(float(parts[2]), float(parts[3]))
        section = NacaSection(tuple(float(p) for p in parts[4:]))
        return cls(section=section, flow=flow, turbulence=turbulence, **kw)

    def to_dict(self) -> dict:
        return {"name": self.name, "digits": list(self.section.digits),
                "inlet_speed": self.flow.inlet_speed, "aoa_deg": self.flow.aoa_deg,
                "reynolds": self.flow.reynolds, "turbulence": self.turbulence,
                "iterations": self.iterations, "n_proc": self.n_proc,
                "mesh": asdict(self.mesh)}


# --------------------------------------------------------------------------- helpers
def _replace(lines: list[str], pattern: str, new: str, expect: int = 1, start: int = 0) -> None:
    rx = re.compile(pattern)
    hits = [i for i in range(start, len(lines)) if rx.match(lines[i])]
    if len(hits) != expect:
        raise RuntimeError(f"template edit {pattern!r} matched {len(hits)} lines, expected {expect}")
    for i in hits:
        lines[i] = new


def _read(path: Path) -> list[str]:
    return path.read_text().splitlines()


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("".join(line + "\n" for line in lines))


# --------------------------------------------------------------------------- writers
def write_block_mesh(case_dir: Path, geometry: np.ndarray, g: dict) -> None:
    lines = _read(case_dir / "system" / "blockMeshDict.orig")
    for key in ("xMin", "xMid", "xAngle", "yCells", "xUUCells", "xDUCells", "xUMCells",
                "xDMCells", "xDCells", "yGrading", "yUGrading", "yDGrading", "xUUGrading",
                "xDUGrading", "xUMAeroGrading", "xDMAeroGrading", "xDTrailGrading",
                "xUDGrading", "xDDGrading", "leadUGrading", "leadDGrading", "xOrigin",
                "yOrigin", "xLead", "yLead", "xUpper", "yUpper", "xLower", "yLower"):
        _replace(lines, rf"^\s*{key}\s", f"\t{key}\t{fmt(g[key])};")

    # spline edges along the section, inserted before the closing bracket of edges
    i_edges = next(i for i, ln in enumerate(lines) if ln.strip() == "edges")
    i_close = next(i for i in range(i_edges, len(lines)) if lines[i].strip() == ");")
    au, al, alow = int(g["argUpper"]), int(g["argLead"]), int(g["argLower"])
    chunks = [("10 11", "22 23", geometry[:au + 1]),
              ("11 8", "23 20", geometry[au:al + 1]),
              ("8 9", "20 21", geometry[al:alow + 1]),
              ("9 10", "21 22", geometry[alow:])]
    add: list[str] = []
    for front, back, pts in chunks:
        for verts, z in ((front, 0), (back, 1)):
            add.extend(["", f"\tspline {verts}", "\t("])
            add.extend(f"\t\t({fmt(p[0])} {fmt(p[1])} {z})" for p in pts)
            add.append("\t)")
    lines[i_close:i_close] = add
    _write(case_dir / "system" / "blockMeshDict", lines)


def write_system(case_dir: Path, case: AirfoilCase) -> None:
    aoa = case.flow.aoa_deg
    a = np.array([np.cos(aoa * np.pi / 180), np.sin(aoa * np.pi / 180)])
    rho = density(case.flow.temperature)
    lines = _read(case_dir / "system" / "controlDict.orig")
    _replace(lines, r"^Uinf\s", f"Uinf\t{fmt(case.flow.inlet_speed)};")
    _replace(lines, r"^endTime\s", f"endTime\t{case.iterations};")
    _replace(lines, r"^\s*rhoInf\s+[0-9]", f"\t    rhoInf\t{fmt(rho)};", expect=2)
    _replace(lines, r"^\s*liftDir\s", f"\t    liftDir\t     ({fmt(-a[1])} {fmt(a[0])} 0);")
    _replace(lines, r"^\s*dragDir\s", f"\t    dragDir\t     ({fmt(a[0])} {fmt(a[1])} 0);")
    _write(case_dir / "system" / "controlDict", lines)
    (case_dir / "system" / "fvOptions").unlink()          # incompressible: no fvOptions

    dpd = _read(case_dir / "system" / "decomposeParDict")
    _replace(dpd, r"^numberOfSubdomains", f"numberOfSubdomains {case.n_proc};")
    _write(case_dir / "system" / "decomposeParDict", dpd)


def write_initial(case_dir: Path, case: AirfoilCase) -> None:
    u_inf, aoa = case.flow.inlet_speed, case.flow.aoa_deg
    nu = kinematic_viscosity(case.flow.temperature)
    zero = case_dir / "0"
    shutil.copytree(case_dir / "0.orig", zero)

    a = np.array([u_inf * np.cos(aoa * np.pi / 180), u_inf * np.sin(aoa * np.pi / 180)])
    u = _read(zero / "U")
    _replace(u, r"^field\s", f"field\t\t({fmt(a[0])} {fmt(a[1])} 0);")
    _write(zero / "U", u)

    tp = _read(case_dir / "constant" / "transportProperties")
    _replace(tp, r"^nu\s", f"nu\t\t{fmt(nu)};")
    _write(case_dir / "constant" / "transportProperties", tp)

    turb = _read(case_dir / "constant" / "turbulenceProperties")
    nut = _read(zero / "nut")
    _replace(nut, r"^field\s", f"field\t\t{fmt(nu)};")
    _write(zero / "nut", nut)

    if case.turbulence == "SA":
        _replace(turb, r"^\s*RASModel\s", "\tRASModel\tSpalartAllmaras;")
        nt = _read(zero / "nuTilda")
        _replace(nt, r"^field\s", f"field\t\t{fmt(4 * nu)};")
        _write(zero / "nuTilda", nt)
        (zero / "k").unlink()
        (zero / "omega").unlink()
    elif case.turbulence == "SST":
        L = 2 * case.mesh.L                     # the benchmark passes twice the domain size here
        y_1 = case.mesh.y_h
        re_l = u_inf * L / nu
        k = 1e-3 * u_inf ** 2 / re_l
        omega = 5 * u_inf / L
        omega_wall = 6 * nu / 0.075 / y_1 ** 2
        _replace(turb, r"^\s*RASModel\s", "\tRASModel\tkOmegaSST;")
        kk = _read(zero / "k")
        _replace(kk, r"^field\s", f"field\t\t{fmt(k)};")
        _write(zero / "k", kk)
        om = _read(zero / "omega")
        _replace(om, r"^field\s", f"field\t\t{fmt(omega)};")
        # the wall value sits in the aerofoil block: the first 'value' line after it
        i_aero = next(i for i, ln in enumerate(om) if ln.strip() == "aerofoil")
        i_val = next(i for i in range(i_aero, len(om)) if re.match(r"^\s*value\s", om[i]))
        om[i_val] = f"\t\tvalue\t\tuniform {fmt(omega_wall)};"
        _write(zero / "omega", om)
        (zero / "nuTilda").unlink()
    else:
        raise ValueError(f"unknown turbulence model {case.turbulence}")
    _write(case_dir / "constant" / "turbulenceProperties", turb)

    # incompressible case: drop the compressible files the template carries
    (case_dir / "constant" / "thermophysicalProperties").unlink()
    (zero / "alphat").unlink()
    (zero / "T").unlink()


def build_case(case: AirfoilCase, case_dir: Path) -> dict:
    """Write a complete, ready to mesh OpenFOAM case. Returns the block grading
    and the expected cell count, which the runner checks against checkMesh."""
    case_dir = Path(case_dir)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(TEMPLATE, case_dir)
    geometry = case.section.coordinates(nb_samples=2000)
    m = case.mesh
    g = dict_grading(m.L, m.y_h, m.y_hd, m.x_h, m.y_exp, m.x_exp, m.x_expd, case.flow.aoa_deg, geometry)
    write_block_mesh(case_dir, geometry, g)
    write_system(case_dir, case)
    write_initial(case_dir, case)
    (case_dir / f"{case.name}.foam").touch()
    return {"grading": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in g.items()},
            "expected_cells": cell_count(g)}
