"""The fast mid plane export must equal pyvista's clip_box(crinkle) then slice on
one cell thick hexahedral meshes. Checked here on a warped synthetic mesh that
straddles the clip box; checked on real benchmark meshes by verify_fast_export
on Modal (docs/results/M0_reference.md)."""
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from neuraflow.cfd.export import CLIP_BOUNDS, mid_plane_quads  # noqa: E402


def extruded_mesh(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(-4, 6, n + 1)
    y = np.linspace(-3, 3, n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    # warp so cell edges are not aligned with the box
    X = X + 0.15 * np.sin(Y * 1.3)
    Y = Y + 0.12 * np.cos(X * 0.9)
    pts2 = np.stack([X.ravel(), Y.ravel()], 1)
    npts = len(pts2)
    pts = np.vstack([np.c_[pts2, np.zeros(npts)], np.c_[pts2, np.ones(npts)]])
    idx = np.arange(npts).reshape(n + 1, n + 1)
    cells = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            # vary the vertex order so the code cannot rely on 0 to 3 being the bottom face
            if rng.random() < 0.5:
                cells.append([8, a, b, c, d, a + npts, b + npts, c + npts, d + npts])
            else:
                cells.append([8, a + npts, b + npts, c + npts, d + npts, a, b, c, d])
    grid = pv.UnstructuredGrid(np.array(cells).ravel(), np.full(len(cells), 12, dtype=np.uint8), pts)
    grid.point_data["p"] = np.sin(grid.points[:, 0]) + grid.points[:, 1] ** 2
    grid.point_data["U"] = np.c_[np.cos(grid.points[:, 1]), np.sin(grid.points[:, 0]), np.zeros(grid.n_points)]
    return grid


def cell_keys(g):
    if not isinstance(g, pv.UnstructuredGrid):
        g = g.cast_to_unstructured_grid()
    p = np.round(np.asarray(g.points)[:, :2], 10)
    out = set()
    for _, conn in g.cells_dict.items():
        for row in conn:
            out.add(frozenset(map(tuple, p[row].tolist())))
    return out


def test_fast_equals_clip_then_slice():
    grid = extruded_mesh()
    slow = grid.clip_box(CLIP_BOUNDS, invert=False, crinkle=True)
    slow = slow.slice(normal="z", origin=(0, 0, 0.5), generate_triangles=False)
    fast = mid_plane_quads(grid)
    assert fast.n_cells == slow.n_cells
    assert cell_keys(fast) == cell_keys(slow)
    # values at matched points
    sp = {tuple(np.round(p[:2], 10)): i for i, p in enumerate(np.asarray(slow.points))}
    order = [sp[tuple(np.round(p[:2], 10))] for p in np.asarray(fast.points)]
    for name in ("p", "U"):
        assert np.allclose(np.asarray(fast.point_data[name]), np.asarray(slow.point_data[name])[order], atol=1e-12)


def test_layers_that_differ_in_the_last_digits_still_pair():
    grid = extruded_mesh(12)
    exact = mid_plane_quads(grid)
    pts = grid.points.copy()
    hi = np.flatnonzero(pts[:, 2] > 0.5)
    pts[hi[len(hi) // 2], 0] += 3e-15        # one point of the upper layer off by a rounding difference
    grid.points = pts
    fuzzy = mid_plane_quads(grid)
    assert fuzzy.n_cells == exact.n_cells
    assert np.allclose(np.asarray(fuzzy.point_data["p"]), np.asarray(exact.point_data["p"]), atol=1e-12)
    pts[hi[len(hi) // 2], 0] += 1e-3         # a real gap is refused
    grid.points = pts
    with pytest.raises(ValueError):
        mid_plane_quads(grid)


def test_rejects_multi_layer_meshes():
    grid = extruded_mesh(6)
    pts = grid.points.copy()
    pts[:, 2] = np.where(pts[:, 2] > 0.5, 0.4, 0.0)    # both layers below mid depth
    grid.points = pts
    with pytest.raises(ValueError):
        mid_plane_quads(grid)
