"""A three dimensional RANS check of a finite wing with OpenFOAM: the half wing beside a symmetry plane, a
snappyHexMesh grid with prism layers, the k omega SST model with wall functions, and the forces and span
loading read back for comparison with the strip method (neuraflow.wing3d.coupled).

The case follows the plan of 21 November 2026 (D1): half the wing with a symmetry plane, snappyHexMesh with
layers on the wall, OpenFOAM v2112 and k omega SST on 16 cores, at the incidence the strip method gives for the
cruise lift. Two grids, coarse and medium, differ only in the size of the background cell (a factor of the
square root of two), so every refinement level, box and layer setting scales together.

Axes are those of geometry.Wing: x downstream at zero incidence, y spanwise (the half wing from y = 0 to the
tip), z up; the root quarter chord point is the origin. The free stream is turned by the incidence, the grid is
not. The far field takes the same free stream conditions as the AirfRANS cases the section polars were trained
on (freestreamVelocity and freestreamPressure, k = 0.001 U^2 / Re_L, omega = 5 U / L with L the domain size).
The benchmark's cases resolve the wall (y+ about 1); a 3D grid of that kind would need tens of millions of
cells, so these grids use wall functions (Spalding's law, valid at any y+) with the first cell at y+ of order
100. That is the main modelling difference from the section data, and it shows mostly in the friction drag.

    case = Wing3DCase(wing, alpha_deg=3.2148, base_cell=2.0)      # coarse
    case.write(Path("wing_coarse"), n_proc=16)
    then, in the case:  blockMesh; surfaceFeatureExtract; decomposePar; snappyHexMesh -overwrite -parallel;
    checkMesh -parallel; the 0 fields copied to each processor; potentialFoam -writephi -parallel;
    simpleFoam -parallel (services/workers/wing3d_app.py runs these and reads the results).
"""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from neuraflow.geometry.naca import coordinates
from neuraflow.wing3d.geometry import Wing

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def _foam(obj: str, body: str, cls: str = "dictionary") -> str:
    return HEADER.format(cls=cls, obj=obj) + "\n" + body.strip() + "\n"


def _vec(v) -> str:
    return "(" + " ".join(f"{float(x):.10g}" for x in v) + ")"


# --------------------------------------------------------------------------- surface
def half_wing_surface(wing: Wing, n_chord: int = 300, n_span: int = 96, root_overlap: float = 0.05):
    """Closed triangulated surface of the right half of the wing, from y = -root_overlap (just through the
    symmetry plane, so that the plane cuts the wing cleanly) to the tip, with flat caps at both ends.

    Sections are the AirfRANS coordinates (cosine spaced, closed trailing edge) placed as geometry.Wing places
    them: chord and twist from the planform, turned about the quarter chord, twist nose up positive. Returns
    (vertices (N, 3), triangles (M, 3)) with outward normals."""
    s = wing.semi_span
    loop = np.asarray(coordinates(wing.root_section, nb_samples=n_chord))[:-1]     # TE, upper, LE, lower
    two_n = len(loop)
    n = two_n // 2                                                                 # index of the leading edge
    # stations: uniform near the root, packed at the tip where the loading changes fastest
    t = np.linspace(0.0, 1.0, n_span + 1)
    ys = np.concatenate([[-root_overlap], s * np.sin(0.5 * math.pi * t)])
    sections = []
    for y in ys:
        eta = min(abs(y) / s, 1.0)
        digits = wing.section(eta)
        sec = (loop if digits == tuple(wing.root_section)
               else np.asarray(coordinates(digits, nb_samples=n_chord))[:-1])
        c = float(wing.chord(eta))
        xq = float(wing.x_quarter(eta))
        z0 = float(wing.z_dihedral(eta))
        th = math.radians(float(wing.twist_deg(eta)))
        dx = (sec[:, 0] - 0.25) * c
        dz = sec[:, 1] * c
        x = xq + dx * math.cos(th) + dz * math.sin(th)
        z = z0 - dx * math.sin(th) + dz * math.cos(th)
        sections.append(np.stack([x, np.full_like(x, y), z], axis=1))
    V = np.concatenate(sections)
    m = len(ys)
    idx = lambda j, i: j * two_n + (i % two_n)  # noqa: E731
    tris = []
    for j in range(m - 1):
        for i in range(two_n):
            a, b, c_, d = idx(j, i), idx(j, i + 1), idx(j + 1, i + 1), idx(j + 1, i)
            tris += [(a, b, c_), (a, c_, d)]
    side = np.array(tris, np.int64)
    # caps: pair the upper point i with the lower point 2n - i (the same chordwise sample)
    up = list(range(0, n + 1))
    lo = [(two_n - i) % two_n for i in range(0, n + 1)]
    caps = []
    for j, outward in ((0, -1.0), (m - 1, 1.0)):
        for i in range(n):
            for tri in ((up[i], up[i + 1], lo[i + 1]), (up[i], lo[i + 1], lo[i])):
                if len(set(tri)) < 3:
                    continue
                g = [idx(j, k) for k in tri]
                nrm = np.cross(V[g[1]] - V[g[0]], V[g[2]] - V[g[0]])
                caps.append(g if nrm[1] * outward > 0 else [g[0], g[2], g[1]])
    caps = np.array(caps, np.int64)
    # the side: outward means the normal at the middle of the upper surface points up
    probe = side[(m // 2) * 2 * two_n + 2 * (n // 2)]
    nrm = np.cross(V[probe[1]] - V[probe[0]], V[probe[2]] - V[probe[0]])
    if nrm[2] < 0:
        side = side[:, [0, 2, 1]]
    F = np.concatenate([side, caps])
    # drop triangles of zero area (the closed trailing edge meets itself at index 0)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return V, F[area > 1e-14]


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def write_stl(path: Path, V: np.ndarray, F: np.ndarray, name: str = "wing") -> None:
    """Binary STL. OpenFOAM names the region after the file. The 80 byte header must not start with "solid",
    or readers take the file for ASCII."""
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    with open(path, "wb") as fh:
        fh.write(f"NeuraFlow binary STL: {name}".encode().ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(F)))
        fh.write(rec.tobytes())


# --------------------------------------------------------------------------- case
@dataclass
class Wing3DCase:
    wing: Wing
    alpha_deg: float
    speed: float = 51.0
    nu: float = 1.56e-5
    base_cell: float = 2.0             # background cell, m: 2.0 coarse, 2.0 / sqrt(2) medium
    surface_levels: tuple = (7, 8)     # refinement of the wing surface (min, max by curvature)
    feature_level: int = 8             # trailing edge and tip edges
    box_level: int = 5                 # the box around the wing and the tip vortex box
    wake_level: int = 4
    n_layers: int = 6
    expansion: float = 1.25
    final_layer: float = 0.3           # thickness of the outermost layer, relative to the surface cell
    min_thickness: float = 0.1
    domain: tuple = ((-20.0, 0.0, -20.0), (40.0, 24.0, 20.0))
    n_iter: int = 2000
    n_chord_stl: int = 300
    n_span_stl: int = 96
    n_bins: int = 40                   # span loading bins (the surface integration in Python)
    decompose: str = "scotch"          # "hierarchical" where scotch is missing (some distribution packages)
    label: str = ""
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- derived
    @property
    def free_stream(self) -> np.ndarray:
        a = math.radians(self.alpha_deg)
        return self.speed * np.array([math.cos(a), 0.0, math.sin(a)])

    @property
    def lift_dir(self) -> np.ndarray:
        a = math.radians(self.alpha_deg)
        return np.array([-math.sin(a), 0.0, math.cos(a)])

    @property
    def drag_dir(self) -> np.ndarray:
        a = math.radians(self.alpha_deg)
        return np.array([math.cos(a), 0.0, math.sin(a)])

    @property
    def ref_area(self) -> float:          # the half wing
        return 0.5 * self.wing.area

    @property
    def ref_length(self) -> float:
        return self.wing.mean_aerodynamic_chord

    @property
    def domain_size(self) -> float:
        lo, hi = np.asarray(self.domain[0]), np.asarray(self.domain[1])
        return float(np.max(hi - lo))

    def blocks(self) -> tuple[int, int, int]:
        lo, hi = np.asarray(self.domain[0]), np.asarray(self.domain[1])
        return tuple(max(1, int(round(v))) for v in (hi - lo) / self.base_cell)

    def surface_cell(self) -> float:
        return self.base_cell / 2 ** self.surface_levels[0]

    def first_layer(self) -> float:
        """Thickness of the first prism layer, m, from the relative settings."""
        r = self.expansion
        final = self.final_layer * self.surface_cell()
        return final / r ** (self.n_layers - 1)

    def y_plus_estimate(self) -> float:
        """y+ of the first cell centre from a flat plate friction estimate at the mean chord."""
        re = self.speed * self.wing.mean_chord / self.nu
        cf = 0.0576 * re ** -0.2
        u_tau = self.speed * math.sqrt(0.5 * cf)
        return 0.5 * self.first_layer() * u_tau / self.nu

    def free_stream_turbulence(self) -> tuple[float, float]:
        L = self.domain_size
        re_l = self.speed * L / self.nu
        return 1e-3 * self.speed ** 2 / re_l, 5.0 * self.speed / L

    def to_dict(self) -> dict:
        d = asdict(self)
        d["wing"] = self.wing.to_dict()
        d.update(free_stream=self.free_stream.tolist(), lift_dir=self.lift_dir.tolist(),
                 drag_dir=self.drag_dir.tolist(), ref_area=self.ref_area, ref_length=self.ref_length,
                 blocks=list(self.blocks()), surface_cell=self.surface_cell(), first_layer=self.first_layer(),
                 y_plus_estimate=self.y_plus_estimate())
        return d

    # ---------------------------------------------------------------- refinement regions
    def regions(self) -> dict:
        s = self.wing.semi_span
        cr = self.wing.root_chord
        ct = float(self.wing.chord(1.0))
        x_le_root, x_te_root = -0.25 * cr, 0.75 * cr
        tip_y = s
        return {
            "nearWing": {"min": (x_le_root - 0.5 * cr, 0.0, -0.45 * cr),
                         "max": (x_te_root + 0.6 * cr, tip_y + 0.6 * ct, 0.45 * cr), "level": self.box_level},
            "wake": {"min": (x_te_root, 0.0, -0.35 * cr),
                     "max": (x_te_root + 4.0 * cr, tip_y + 0.5 * ct, 0.35 * cr), "level": self.wake_level},
            "tipVortex": {"min": (-0.25 * ct - 0.2 * ct, tip_y - 0.6 * ct, -0.4 * ct),
                          "max": (x_te_root + 5.0 * cr, tip_y + 0.6 * ct, 0.4 * ct), "level": self.box_level},
        }

    def location_in_mesh(self) -> tuple:
        lo, hi = np.asarray(self.domain[0]), np.asarray(self.domain[1])
        p = lo + np.array([0.137, 0.611, 0.773]) * (hi - lo)
        return tuple(float(v) for v in p)

    # ---------------------------------------------------------------- files
    def files(self, n_proc: int = 16) -> dict[str, str]:
        nx, ny, nz = self.blocks()
        (x0, y0, z0), (x1, y1, z1) = self.domain
        U = self.free_stream
        k_inf, w_inf = self.free_stream_turbulence()
        f: dict[str, str] = {}
        f["system/blockMeshDict"] = _foam("blockMeshDict", f"""
scale 1;
vertices
(
    ({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0}) ({x0} {y1} {z0})
    ({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    midplane {{ type symmetryPlane; faces ( (0 4 5 1) ); }}
    farfield {{ type patch; faces ( (0 3 7 4) (1 5 6 2) (3 2 6 7) (0 1 2 3) (4 7 6 5) ); }}
);
mergePatchPairs ();
""")
        f["system/surfaceFeatureExtractDict"] = _foam("surfaceFeatureExtractDict", """
wing.stl
{
    extractionMethod    extractFromSurface;
    extractFromSurfaceCoeffs { includedAngle 150; }
    subsetFeatures { nonManifoldEdges no; openEdges yes; }
    writeObj            no;
}
""")
        reg = self.regions()
        geo = "\n".join(f"    {k} {{ type searchableBox; min {_vec(v['min'])}; max {_vec(v['max'])}; }}"
                        for k, v in reg.items())
        ref = "\n".join(f"        {k} {{ mode inside; levels ((1e15 {v['level']})); }}" for k, v in reg.items())
        lmin, lmax = self.surface_levels
        f["system/snappyHexMeshDict"] = _foam("snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       true;
geometry
{{
    wing.stl {{ type triSurfaceMesh; name wing; }}
{geo}
}}
castellatedMeshControls
{{
    maxLocalCells 4000000;
    maxGlobalCells 30000000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "wing.eMesh"; level {self.feature_level}; }} );
    refinementSurfaces {{ wing {{ level ({lmin} {lmax}); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
{ref}
    }}
    locationInMesh {_vec(self.location_in_mesh())};
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 50;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes true;
    layers {{ wing {{ nSurfaceLayers {self.n_layers}; }} }}
    expansionRatio {self.expansion};
    finalLayerThickness {self.final_layer};
    minThickness {self.min_thickness};
    nGrow 0;
    featureAngle 130;
    slipFeatureAngle 30;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    minMedianAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}
mergeTolerance 1e-6;
""")
        if self.decompose == "scotch":
            dec = "method scotch;"
        else:
            a = 2 ** int(math.log2(n_proc) // 2 + math.log2(n_proc) % 2) if n_proc > 1 else 1
            dec = (f"method hierarchical;\nhierarchicalCoeffs {{ n ({a} {n_proc // a} 1); order xyz; }}\n"
                   f"coeffs {{ n ({a} {n_proc // a} 1); order xyz; }}")
        f["system/decomposeParDict"] = _foam("decomposeParDict", f"""
numberOfSubdomains {n_proc};
{dec}
""")
        f["system/fvSchemes"] = _foam("fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes
{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
    grad(k)         cellLimited Gauss linear 1;
    grad(omega)     cellLimited Gauss linear 1;
}
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwindV grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""")
        f["system/fvSolution"] = _foam("fvSolution", """
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
    }
    Phi { $p; }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        GaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent      yes;
}
potentialFlow { nNonOrthogonalCorrectors 10; }
relaxationFactors
{
    equations { U 0.9; ".*" 0.5; }
}
""")
        lift, drag = self.lift_dir, self.drag_dir
        f["system/controlDict"] = _foam("controlDict", f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {self.n_iter};
deltaT          1;
writeControl    timeStep;
writeInterval   {self.n_iter};
purgeWrite      1;
writeFormat     binary;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable true;
functions
{{
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            ("libforces.so");
        writeControl    timeStep;
        writeInterval   1;
        log             yes;
        patches         (wing);
        rho             rhoInf;
        rhoInf          1;
        liftDir         {_vec(lift)};
        dragDir         {_vec(drag)};
        CofR            (0 0 0);
        pitchAxis       (0 1 0);
        magUInf         {self.speed};
        lRef            {self.ref_length:.10g};
        Aref            {self.ref_area:.10g};
    }}
    wallShearStress1
    {{
        type            wallShearStress;
        libs            ("libfieldFunctionObjects.so");
        patches         (wing);
        executeControl  writeTime;
        writeControl    writeTime;
    }}
    yPlus1
    {{
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        executeControl  writeTime;
        writeControl    writeTime;
    }}
    wingSurface
    {{
        type            surfaces;
        libs            ("libsampling.so");
        writeControl    writeTime;
        surfaceFormat   vtk;
        interpolationScheme cell;
        fields          (p wallShearStress yPlus);
        surfaces
        {{
            wing {{ type patch; patches (wing); interpolate false; triangulate false; }}
        }}
    }}
}}
""")
        f["constant/transportProperties"] = _foam("transportProperties", f"""
transportModel  Newtonian;
nu              {self.nu:.10g};
""")
        f["constant/turbulenceProperties"] = _foam("turbulenceProperties", """
simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""")
        common = '#includeEtc "caseDicts/setConstraintTypes"\n'
        f["0.orig/U"] = _foam("U", f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform {_vec(U)};
boundaryField
{{
    {common}
    wing     {{ type noSlip; }}
    farfield {{ type freestreamVelocity; freestreamValue uniform {_vec(U)}; value uniform {_vec(U)}; }}
}}
""", cls="volVectorField")
        f["0.orig/p"] = _foam("p", f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    {common}
    wing     {{ type zeroGradient; }}
    farfield {{ type freestreamPressure; freestreamValue uniform 0; value uniform 0; }}
}}
""", cls="volScalarField")
        f["0.orig/k"] = _foam("k", f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_inf:.6g};
boundaryField
{{
    {common}
    wing     {{ type kqRWallFunction; value uniform {k_inf:.6g}; }}
    farfield {{ type freestream; freestreamValue uniform {k_inf:.6g}; value uniform {k_inf:.6g}; }}
}}
""", cls="volScalarField")
        f["0.orig/omega"] = _foam("omega", f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {w_inf:.6g};
boundaryField
{{
    {common}
    wing     {{ type omegaWallFunction; value uniform {w_inf:.6g}; }}
    farfield {{ type freestream; freestreamValue uniform {w_inf:.6g}; value uniform {w_inf:.6g}; }}
}}
""", cls="volScalarField")
        f["0.orig/nut"] = _foam("nut", """
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    #includeEtc "caseDicts/setConstraintTypes"
    wing     { type nutUSpaldingWallFunction; value uniform 0; }
    farfield { type calculated; value uniform 0; }
}
""", cls="volScalarField")
        f["case.json"] = json.dumps(self.to_dict(), indent=1, default=float)
        return f

    def write(self, case_dir: Path, n_proc: int = 16) -> Path:
        case_dir = Path(case_dir)
        for rel, text in self.files(n_proc).items():
            p = case_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        V, F = half_wing_surface(self.wing, n_chord=self.n_chord_stl, n_span=self.n_span_stl)
        tri = case_dir / "constant" / "triSurface"
        tri.mkdir(parents=True, exist_ok=True)
        write_stl(tri / "wing.stl", V, F)
        return case_dir


# --------------------------------------------------------------------------- results
def read_force_history(case_dir: Path) -> dict:
    """Cd, Cl (and their pressure and viscous parts when written) per iteration from forceCoeffs1, for the
    file layouts of OpenFOAM v1912 (forceCoeffs.dat) and v2112 (coefficient.dat)."""
    root = Path(case_dir) / "postProcessing" / "forceCoeffs1"
    files = sorted(root.glob("*/coefficient*.dat")) + sorted(root.glob("*/forceCoeffs*.dat"))
    if not files:
        raise FileNotFoundError(f"no force coefficient file under {root}")
    cols, rows = None, []
    for fp in files:
        for line in fp.read_text(errors="replace").splitlines():
            if line.startswith("#"):
                h = line.lstrip("#").split()
                if h and h[0] == "Time":
                    cols = h
                continue
            if line.strip():
                rows.append([float(v) for v in line.split()])
    if cols is None:
        cols = ["Time", "Cm", "Cd", "Cl", "Cl(f)", "Cl(r)"]
    a = np.array(rows)
    _, keep = np.unique(a[:, 0], return_index=True)             # a restart can repeat iterations
    a = a[np.sort(keep)]
    return {c: a[:, i].tolist() for i, c in enumerate(cols) if i < a.shape[1]}


def converged_mean(history: dict, key: str, window: int = 200) -> dict:
    """Mean of the last window iterations and the band it moved in: the convergence of a steady run."""
    v = np.asarray(history[key][-window:])
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "band_rel": float((v.max() - v.min()) / max(abs(v.mean()), 1e-12))}


def read_surface(case_dir: Path):
    """The wing patch as written by the surfaces function object at the last write, as a pyvista mesh with
    cell data p, wallShearStress and yPlus (v2112 writes one .vtp per surface; v1912 one legacy .vtk per
    field)."""
    import pyvista as pv

    root = Path(case_dir) / "postProcessing" / "wingSurface"
    times = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: float(d.name))
    last = times[-1]
    vtp = sorted(last.glob("wing*.vtp"))
    if vtp:
        return pv.read(vtp[0])
    mesh = None
    for fp in sorted(last.glob("*_wing.vtk")):
        m = pv.read(fp)
        if mesh is None:
            mesh = m
        else:
            for k in m.cell_data:
                mesh.cell_data[k] = m.cell_data[k]
            for k in m.point_data:
                mesh.point_data[k] = m.point_data[k]
    if mesh is None:
        raise FileNotFoundError(f"no wing surface under {last}")
    return mesh


def integrate_surface(mesh, case: Wing3DCase, n_bins: int | None = None) -> dict:
    """Pressure forces and the span loading c cl(y) from the wall pressure on the wing patch (kinematic, so
    rho = 1 as in forceCoeffs1), in uniform bins of y. The patch's face normals point out of the fluid, into the
    wing, so the pressure force on the wing is the sum of p S over its faces.

    The totals of the run are forceCoeffs1's (read_force_split): its pressure part is what this integral gives
    (the 19 December coarse grid: lift 0.504961 both ways), and its viscous part adds a lift coefficient of order
    1e-5 only, so the span loading of lift comes from the pressure. The shear sampled from the wallShearStress
    function object carries a spurious normal part next to wall functions (19 December: |tau . n| about three
    quarters of |tau| on average), so only its tangential part is integrated, as a cross check of the friction
    drag, never as the result."""
    n_bins = n_bins or case.n_bins
    m = mesh.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False) \
        if "Normals" not in mesh.cell_data else mesh
    areas = np.asarray(mesh.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"])
    cd = mesh.cell_data if "p" in mesh.cell_data else mesh.point_data_to_cell_data().cell_data
    p = np.asarray(cd["p"], float).reshape(-1)
    nrm = np.asarray(m.cell_data["Normals"], float)
    centres = np.asarray(mesh.cell_centers().points)
    # face normals out of the fluid point into the wing: below the upper surface, i.e. downwards there
    up = centres[:, 2] > np.median(centres[:, 2])
    if np.mean(nrm[up, 2]) > 0:          # normals came out pointing away from the wing: turn them round
        nrm = -nrm
    S = nrm * areas[:, None]
    f_p = p[:, None] * S
    q = 0.5 * case.speed ** 2
    lift, drag = case.lift_dir, case.drag_dir
    A = case.ref_area
    out = {"CL_pressure": float(f_p.sum(0) @ lift / (q * A)), "CD_pressure": float(f_p.sum(0) @ drag / (q * A)),
           "faces": int(len(p)), "area_m2": float(areas.sum())}
    if "wallShearStress" in cd:
        tau = np.asarray(cd["wallShearStress"], float).reshape(-1, 3)
        f_v = -tau * areas[:, None]
        f_t = f_v - np.einsum("ij,ij->i", f_v, nrm)[:, None] * nrm
        out["CD_viscous_tangential"] = float(f_t.sum(0) @ drag / (q * A))
        mag = np.linalg.norm(tau, axis=1)
        out["shear_normal_share"] = float(np.sum(np.abs(np.einsum("ij,ij->i", tau, nrm)) * areas)
                                          / max(np.sum(mag * areas), 1e-30))
    s = case.wing.semi_span
    edges = np.linspace(0.0, s, n_bins + 1)
    L, D = _span_bins(mesh, centres, edges, f_p @ lift, f_p @ drag)
    width = np.diff(edges)
    out["span"] = {"y_edges": edges.tolist(), "y": (0.5 * (edges[1:] + edges[:-1])).tolist(),
                   "c_cl": (L / width / q).tolist(), "c_cd_pressure": (D / width / q).tolist()}
    if "yPlus" in cd:
        yp = np.asarray(cd["yPlus"], float).reshape(-1)
        out["y_plus"] = {"area_weighted_mean": float((yp * areas).sum() / areas.sum()),
                         "p05": float(np.percentile(yp, 5)), "p50": float(np.percentile(yp, 50)),
                         "p95": float(np.percentile(yp, 95)), "max": float(yp.max())}
    return out


def _face_y_ranges(mesh) -> tuple[np.ndarray, np.ndarray] | None:
    """Spanwise extent of every face of a polygonal surface, from its points."""
    faces = np.asarray(getattr(mesh, "faces", []))
    if faces.size == 0:
        return None
    y = np.asarray(mesh.points)[:, 1]
    lo, hi = np.empty(mesh.n_cells), np.empty(mesh.n_cells)
    i = k = 0
    while i < len(faces):
        n = faces[i]
        yy = y[faces[i + 1:i + 1 + n]]
        lo[k], hi[k] = yy.min(), yy.max()
        i += n + 1
        k += 1
    return (lo, hi) if k == mesh.n_cells else None


def _span_bins(mesh, centres, edges, *weights):
    """Sums of per face values in spanwise bins, each face shared among the bins its extent overlaps. Putting a
    face whole into the bin of its centre aliases with the octree's rows of cells: bins of 0.15 m on cells of
    1.6 cm then hold nine or ten rows in turn, a ten percent sawtooth in the loading (19 December 2026)."""
    nb = len(edges) - 1
    rng = _face_y_ranges(mesh)
    if rng is None:
        b = np.clip(np.searchsorted(edges, centres[:, 1], side="right") - 1, 0, nb - 1)
        return tuple(np.bincount(b, weights=w, minlength=nb) for w in weights)
    lo, hi = np.clip(rng[0], edges[0], edges[-1]), np.clip(rng[1], edges[0], edges[-1])
    out = [np.zeros(nb) for _ in weights]
    flat = hi - lo <= 1e-12
    bc = np.clip(np.searchsorted(edges, centres[:, 1], side="right") - 1, 0, nb - 1)
    for o, w in zip(out, weights):
        np.add.at(o, bc[flat], w[flat])
    idx = np.flatnonzero(~flat)
    b0 = np.clip(np.searchsorted(edges, lo[idx], side="right") - 1, 0, nb - 1)
    b1 = np.clip(np.searchsorted(edges, hi[idx], side="left") - 1, 0, nb - 1)
    span = hi[idx] - lo[idx]
    for j in range(int((b1 - b0).max(initial=0)) + 1):           # a face crosses at most a few bins
        b = b0 + j
        ok = b <= b1
        frac = (np.minimum(hi[idx], edges[np.minimum(b + 1, nb)]) - np.maximum(lo[idx], edges[np.minimum(b, nb)]))
        frac = np.where(ok, np.clip(frac, 0.0, None) / span, 0.0)
        for o, w in zip(out, weights):
            np.add.at(o, np.minimum(b, nb - 1), w[idx] * frac)
    return tuple(out)


def read_force_split(log: Path) -> dict | None:
    """The last coefficient block forceCoeffs1 printed to the solver log, with its pressure and viscous parts:
    {"Cd": {"total", "pressure", "viscous"}, "Cl": {...}, ...} (OpenFOAM v2112 prints them with log yes)."""
    t = Path(log).read_text(errors="replace")
    blocks = t.split("forceCoeffs forceCoeffs1 execute:")
    if len(blocks) < 2:
        return None
    rx = re.compile(r"^\s+(\w+)\s*:\s*([0-9.eE+-]+)\s*\(pressure:\s*([0-9.eE+-]+)\s+viscous:\s*([0-9.eE+-]+)\)",
                    re.M)
    out = {k: {"total": float(a), "pressure": float(b), "viscous": float(c)} for k, a, b, c in rx.findall(blocks[-1])}
    return out or None


_RX = {
    "cells": re.compile(r"^\s*cells:\s+(\d+)", re.M),
    "faces": re.compile(r"^\s*faces:\s+(\d+)", re.M),
    "points": re.compile(r"^\s*points:\s+(\d+)", re.M),
    "max_non_ortho": re.compile(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)"),
    "max_skewness": re.compile(r"Max skewness = ([0-9.eE+-]+)"),
    "failed_checks": re.compile(r"Failed (\d+) mesh checks"),
}


def read_check_mesh(log: Path) -> dict:
    t = Path(log).read_text(errors="replace")
    out = {}
    for k, rx in _RX.items():
        m = rx.findall(t)
        if m:
            out[k] = float(m[-1]) if "." in m[-1] or "e" in m[-1].lower() else int(m[-1])
    out["mesh_ok"] = "Mesh OK" in t
    return out


def read_layer_coverage(log: Path) -> dict | None:
    """The layer summary snappyHexMesh prints at the end: faces, layers achieved and thickness on the wing."""
    t = Path(log).read_text(errors="replace")
    m = re.findall(r"^wing\s+(\d+)\s+([0-9.]+)\s+([0-9.eE+-]+)\s+([0-9.]+)", t, re.M)
    if not m:
        return None
    faces, layers, thick_m, thick_pct = m[-1]
    return {"faces": int(faces), "mean_layers": float(layers), "thickness_m": float(thick_m),
            "thickness_pct_of_desired": float(thick_pct)}


# --------------------------------------------------------------------------- running
def foam_env() -> dict:
    """OpenFOAM's environment: the Modal image's v2112 (neuraflow.cfd.foam), else a distribution package's
    bashrc (used for local checks with an older ESI version)."""
    import os
    import subprocess

    from neuraflow.cfd import foam
    try:
        return foam.openfoam_env()
    except foam.FoamError:
        pass
    for bashrc in ("/usr/share/openfoam/etc/bashrc", "/usr/lib/openfoam/etc/bashrc"):
        if Path(bashrc).exists():
            out = subprocess.run(["bash", "-c", f"source {bashrc} >/dev/null 2>&1; env -0"],
                                 capture_output=True, check=True).stdout
            env = dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item)
            env.update({"OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                        "OMPI_MCA_btl_vader_single_copy_mechanism": "none",
                        "OMPI_MCA_rmaps_base_oversubscribe": "1"})
            return env
    return dict(os.environ)


def _run(case_dir: Path, args: list[str], name: str, env: dict, timeout: float | None) -> float:
    import subprocess
    import time

    log = Path(case_dir) / f"log.{name}"
    t0 = time.perf_counter()
    with open(log, "w") as fh:
        proc = subprocess.run(args, cwd=case_dir, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    if proc.returncode != 0:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(f"{name} failed (exit {proc.returncode}); log.{name}:\n{tail}")
    return time.perf_counter() - t0


def mesh_case(case_dir: Path, n_proc: int, timeout: float | None = None, env: dict | None = None) -> dict:
    """blockMesh, feature edges, the background grid decomposed, snappyHexMesh in parallel, checkMesh, and the
    initial fields copied into every processor directory (they are uniform, so no mapping is needed)."""
    import shutil

    env = env or foam_env()
    case_dir = Path(case_dir)
    mpi = ["mpirun", "-np", str(n_proc), "--bind-to", "none"]
    t = {"blockMesh": _run(case_dir, ["blockMesh"], "blockMesh", env, timeout),
         "surfaceFeatureExtract": _run(case_dir, ["surfaceFeatureExtract"], "surfaceFeatureExtract", env, timeout)}
    if n_proc > 1:
        t["decomposePar"] = _run(case_dir, ["decomposePar", "-force"], "decomposePar", env, timeout)
        t["snappyHexMesh"] = _run(case_dir, mpi + ["snappyHexMesh", "-overwrite", "-parallel"], "snappyHexMesh",
                                  env, timeout)
        t["checkMesh"] = _run(case_dir, mpi + ["checkMesh", "-parallel"], "checkMesh", env, timeout)
        for proc in sorted(case_dir.glob("processor*")):
            zero = proc / "0"
            shutil.rmtree(zero, ignore_errors=True)
            shutil.copytree(case_dir / "0.orig", zero)
    else:
        t["snappyHexMesh"] = _run(case_dir, ["snappyHexMesh", "-overwrite"], "snappyHexMesh", env, timeout)
        t["checkMesh"] = _run(case_dir, ["checkMesh"], "checkMesh", env, timeout)
        shutil.rmtree(case_dir / "0", ignore_errors=True)
        shutil.copytree(case_dir / "0.orig", case_dir / "0")
    return t


def solve_case(case_dir: Path, n_proc: int, timeout: float | None = None, env: dict | None = None,
               potential: bool = True) -> dict:
    env = env or foam_env()
    case_dir = Path(case_dir)
    mpi = ["mpirun", "-np", str(n_proc), "--bind-to", "none"] if n_proc > 1 else []
    par = ["-parallel"] if n_proc > 1 else []
    t = {}
    if potential:
        t["potentialFoam"] = _run(case_dir, mpi + ["potentialFoam", "-writephi"] + par, "potentialFoam", env,
                                  timeout)
    t["simpleFoam"] = _run(case_dir, mpi + ["simpleFoam"] + par, "simpleFoam", env, timeout)
    return t


def collect(case_dir: Path, case: Wing3DCase) -> dict:
    """Everything the results note needs from a finished case."""
    case_dir = Path(case_dir)
    hist = read_force_history(case_dir)
    keys = [k for k in ("Cd", "Cl", "Cm") if k in hist]
    out = {"case": case.to_dict(), "iterations": int(hist["Time"][-1]) if "Time" in hist else None,
           "force_coeffs": {k: converged_mean(hist, k) for k in keys},
           "history_every_10": {k: hist[k][::10] for k in ["Time"] + keys}}
    if (case_dir / "log.checkMesh").exists():
        out["mesh"] = read_check_mesh(case_dir / "log.checkMesh")
    if (case_dir / "log.snappyHexMesh").exists():
        out["layers"] = read_layer_coverage(case_dir / "log.snappyHexMesh")
    if (case_dir / "log.simpleFoam").exists():
        out["force_split"] = read_force_split(case_dir / "log.simpleFoam")
    try:
        out["surface"] = integrate_surface(read_surface(case_dir), case)
    except Exception as e:  # noqa: BLE001   (the forces above still stand)
        out["surface_error"] = f"{type(e).__name__}: {e}"
    return out
