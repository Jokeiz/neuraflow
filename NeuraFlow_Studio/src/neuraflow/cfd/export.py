"""Turn an OpenFOAM result into an AirfRANS formatted simulation folder.

AirfRANS post processed every raw OpenFOAM case the same way (airfrans_lib docs,
notes/dataset.rst, "Raw versus pre-processed dataset"):

internal field
    clip to the box x in (-2, 4), y in (-1.5, 1.5), z in (0, 1), crinkle=True, keeping the inside
    slice at z = 0.5 without triangles, going from the 3D one cell thick mesh to 2D
    implicit distance to the aerofoil, kept as 'implicit_distance'
    keep p, U, nut
aerofoil patch
    normals with compute_normals(flip_normals=False), which point into the section
    slice at z = 0.5
freestream patch
    slice at z = 0.5

Once a case is in this format, airfrans.Simulation reads it exactly as it reads
the benchmark, so model inputs (position, inlet velocity, distance, normals) and
the force integration are the benchmark's own, for our new designs as well.
"""
from __future__ import annotations

from pathlib import Path

CLIP_BOUNDS = [-2.0, 4.0, -1.5, 1.5, 0.0, 1.0]
KEEP_INTERNAL = ("p", "U", "nut", "implicit_distance")
KEEP_PATCH = ("p", "U", "nut", "Normals")


def _keep(mesh, names):
    for n in list(mesh.point_data.keys()):
        if n not in names:
            del mesh.point_data[n]
    for n in list(mesh.cell_data.keys()):
        del mesh.cell_data[n]
    for n in list(mesh.field_data.keys()):
        del mesh.field_data[n]
    return mesh


def mid_plane_quads(internal, bounds=CLIP_BOUNDS):
    """Fast equivalent of clip_box(crinkle=True) followed by slice(z=0.5) for a one cell
    thick hexahedral mesh extruded along z, which is what blockMesh builds here.

    The slice of an extruded hexahedron at mid depth is its quadrilateral cross section,
    and a crinkle clip keeps every cell that overlaps the box, so we take each cell's four
    z = 0 vertices, order them around their centroid, keep the quads that overlap the
    rectangle (separating axis test on convex quads), and interpolate point data to mid
    depth. Equivalence with the pyvista path is checked by verify_fast_export (same
    points, same cells, same values); it is about twenty times faster."""
    import numpy as np
    import pyvista as pv

    pts = np.asarray(internal.points)
    cells = internal.cells_dict
    if set(cells) != {12}:
        raise ValueError(f"expected only hexahedra, got VTK cell types {sorted(cells)}")
    hexes = cells[12]
    z = pts[:, 2]
    low = z[hexes] < 0.5
    if not np.all(low.sum(axis=1) == 4):
        raise ValueError("cells are not one layer thick in z")
    quad = hexes[low].reshape(-1, 4)                              # z = 0 vertices of each cell
    xy = pts[quad][:, :, :2]
    c = xy.mean(axis=1, keepdims=True)
    ang = np.arctan2(xy[:, :, 1] - c[:, :, 1], xy[:, :, 0] - c[:, :, 0])
    order = np.argsort(ang, axis=1)
    quad = np.take_along_axis(quad, order, axis=1)
    xy = np.take_along_axis(xy, order[:, :, None], axis=1)

    # overlap of convex quads with the rectangle: separating axis theorem
    x0, x1, y0, y1 = bounds[0], bounds[1], bounds[2], bounds[3]
    keep = (xy[:, :, 0].max(1) > x0) & (xy[:, :, 0].min(1) < x1) & (xy[:, :, 1].max(1) > y0) & (xy[:, :, 1].min(1) < y1)
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    for i in range(4):
        e = xy[:, (i + 1) % 4] - xy[:, i]
        n = np.stack([-e[:, 1], e[:, 0]], axis=1)                 # edge normal
        pq = np.einsum("cik,ck->ci", xy, n)
        pr = rect @ n.T                                            # (4, cells)
        sep = (pr.max(0) <= pq.min(1)) | (pr.min(0) >= pq.max(1))
        keep &= ~sep
    quad = quad[keep]

    # partner of every z = 0 point at z = 1, to interpolate to mid depth
    used = np.unique(quad)
    # blockMesh extrudes by copying x and y exactly, so exact tuples pair almost every point of the layers
    hi_ids = np.where(z >= 0.5)[0]
    hi_xy = pts[hi_ids, :2]
    hi_map = {tuple(p): i for p, i in zip(hi_xy.tolist(), hi_ids.tolist())}
    lo_xy = pts[used, :2]
    partner = np.array([hi_map.get(tuple(p), -1) for p in lo_xy.tolist()], dtype=np.int64)
    miss = np.flatnonzero(partner < 0)
    if len(miss):
        # a point can differ in its last digits between the layers (a thick section at Re 2 million, screened
        # on 14 November 2026, had one at the leading edge); pair it with the nearest point of the other layer,
        # and refuse anything that is not a rounding difference
        for k in range(0, len(miss), 64):
            m = miss[k:k + 64]
            d2 = ((lo_xy[m, None, :] - hi_xy[None, :, :]) ** 2).sum(-1)
            j = d2.argmin(1)
            gap = float(np.sqrt(d2[np.arange(len(m)), j].max()))
            if gap > 1e-9:
                raise ValueError(f"no partner at z = 1 for a mesh point (nearest is {gap:.1e} away)")
            partner[m] = hi_ids[j]
    new_index = np.full(len(pts), -1, dtype=np.int64)
    new_index[used] = np.arange(len(used))
    conn = new_index[quad]
    points = pts[used].copy()
    points[:, 2] = 0.5
    cell_arr = np.hstack([np.full((len(conn), 1), 4, dtype=np.int64), conn]).ravel()
    grid = pv.UnstructuredGrid(cell_arr, np.full(len(conn), 9, dtype=np.uint8), points)   # 9 = VTK_QUAD
    for name in internal.point_data.keys():
        a = np.asarray(internal.point_data[name])
        grid.point_data[name] = 0.5 * (a[used] + a[partner])
    return grid


def export_airfrans(vtk_time_dir: Path, out_root: Path, name: str, fast: bool = True) -> Path:
    """Write <out_root>/<name>/<name>_internal.vtu, _aerofoil.vtp and _freestream.vtp."""
    import numpy as np
    import pyvista as pv

    vtk_time_dir = Path(vtk_time_dir)
    internal = pv.read(vtk_time_dir / "internal.vtu")
    aerofoil3d = pv.read(vtk_time_dir / "boundary" / "aerofoil.vtp")
    freestream3d = pv.read(vtk_time_dir / "boundary" / "freestream.vtp")

    # internal field: clip, slice, distance
    if fast:
        internal = mid_plane_quads(internal)
    else:
        internal = internal.clip_box(CLIP_BOUNDS, invert=False, crinkle=True)
        internal = internal.slice(normal="z", origin=(0.0, 0.0, 0.5), generate_triangles=False)
    internal = internal.compute_implicit_distance(aerofoil3d.extract_surface().triangulate())
    internal = _keep(internal, KEEP_INTERNAL)
    internal = internal.cast_to_unstructured_grid()

    # aerofoil: normals on the 3D patch, then the slice
    aerofoil = aerofoil3d.extract_surface().compute_normals(flip_normals=False)
    aerofoil = aerofoil.slice(normal="z", origin=(0.0, 0.0, 0.5), generate_triangles=False)
    aerofoil = _keep(aerofoil, KEEP_PATCH)

    freestream = freestream3d.extract_surface().slice(normal="z", origin=(0.0, 0.0, 0.5),
                                                       generate_triangles=False)
    freestream = _keep(freestream, ("p", "U", "nut"))

    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    internal.save(out / f"{name}_internal.vtu")
    aerofoil.save(out / f"{name}_aerofoil.vtp")
    freestream.save(out / f"{name}_freestream.vtp")

    # sanity: the reader detects wall nodes by U_x == 0 exactly, so there must be some
    n_wall = int(np.sum(np.asarray(internal.point_data["U"])[:, 0] == 0))
    if n_wall == 0:
        raise RuntimeError("export has no node with zero velocity; the wall would be invisible to the reader")
    return out


def simulation_features(root: Path, name: str):
    """Model inputs and targets in the benchmark's 12 column layout, via airfrans.Simulation."""
    import airfrans as af
    import numpy as np

    sim = af.Simulation(root=str(root), name=name)
    inlet = (np.array([np.cos(sim.angle_of_attack), np.sin(sim.angle_of_attack)]) * sim.inlet_velocity
             ).reshape(1, 2) * np.ones_like(sim.sdf)
    table = np.concatenate([sim.position, inlet, sim.sdf, sim.normals, sim.velocity, sim.pressure,
                            sim.nu_t, sim.surface.reshape(-1, 1)], axis=-1)
    return sim, table
