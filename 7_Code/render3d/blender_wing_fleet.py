"""The five CFD verified wings of the design studies together in the NeuraFlow photo studio (studio_rig.py):
each wing's clear coat carries its surface pressure coefficient (CFD or field model v2) and glowing
streamlines pass it at mid span. The wings stand in a staggered row on slim stands, like an exhibit. Made
as a cover image for the report and the review deck.

    blender -b --factory-startup -P 7_Code/render3d/blender_wing_fleet.py -- --work <abs>/work
            --source cfd|ai --out <abs folder> [--view hero|low|top] [--res 1920x1080] [--samples 128]

Data from prepare_wings.py (work/wing_<k>.json). Data axes: x along the free stream, y lift, z span; scene
axes: z up. Set NF_DEVICE=CPU for a quick test while another render has the GPU.
"""
import json
import math
import os
import sys
import time

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_rig as S  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
WORK = os.path.abspath(A["work"])
SOURCE = A.get("source", "ai")
OUT = os.path.abspath(A.get("out", WORK))
VIEW = A.get("view", "hero")
RES = [int(v) for v in A.get("res", "1920x1080").split("x")]
SAMPLES = int(A.get("samples", "128"))
T0 = time.time()
SPAN = 1.6
# where each wing stands: a stagger along the stream and across it, and a slightly different height, so
# the row reads in depth from the hero camera without one wing hiding the next
PLACES = [(-2.6, -2.0, 0.74), (-1.3, -1.0, 0.82), (0.0, 0.0, 0.74), (1.3, 1.0, 0.82), (2.6, 2.0, 0.74)]

WING_STOPS = [(-3.0, "#e8fbff"), (-2.0, "#6fdcff"), (-1.2, "#2a8fd0"), (-0.6, "#2a5f9a"), (-0.2, "#5a6b80"),
              (0.0, "#7a7f88"), (0.2, "#a0705a"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
LINE_STOPS = [(0.0, "#10284a"), (0.7, "#1f4e8c"), (0.95, "#1fa39a"), (1.15, "#5fe0c8"), (1.35, "#d8fff4"), (1.7, "#fff1b8")]


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def cmap(stops, v):
    v = max(stops[0][0], min(stops[-1][0], v))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            t = (v - a) / (b - a) if b > a else 0.0
            c0 = [int(ca[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            c1 = [int(cb[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            return [srgb_to_linear(c0[k] + t * (c1[k] - c0[k])) for k in range(3)] + [1.0]
    return [srgb_to_linear(int(stops[-1][1][i:i + 2], 16) / 255) for i in (1, 3, 5)] + [1.0]


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
root = S.link(bpy.data.objects.new("fleet_root", None))


def mesh_obj(name, verts, faces, colors=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if colors is not None:
        ca = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", [c for col in colors for c in col])
    for p in me.polygons:
        p.use_smooth = smooth
    o = S.link(bpy.data.objects.new(name, me))
    o.parent = root
    return o


def attr_material(name, emission=0.0, rough=0.4, coat=0.0):
    m, b = S.principled(name, rough=rough, coat=coat, coat_rough=0.04)
    nt = m.node_tree
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "col"
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    if emission > 0:
        nt.links.new(at.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = emission
    return m


paint = attr_material("wing_paint", emission=0.08, rough=0.36, coat=0.9)
glow = attr_material("line_glow", emission=1.3, rough=0.5)
steel, _ = S.principled("stand", base=(0.55, 0.57, 0.6), rough=0.25, metal=1.0)


def add_wing(k, ox, oy, lift):
    D = json.load(open(os.path.join(WORK, f"wing_{k}.json")))

    def B(x, y, z):
        return (x - 0.25 + ox, -(z - SPAN / 2) + oy, y + lift)

    sx, sy = D["surface"]["x"], D["surface"]["y"]
    cp = D["surface"]["cp_" + SOURCE]
    n = len(sx)
    verts, cols = [], []
    for z in (0.0, SPAN):
        for i in range(n):
            verts.append(B(sx[i], sy[i], z))
            cols.append(cmap(WING_STOPS, cp[i]))
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    wing = mesh_obj(f"wing_{k}", verts, faces, cols)
    bm = bmesh.new()
    bm.from_mesh(wing.data)
    bm.verts.ensure_lookup_table()
    for ring in (range(n), range(n, 2 * n)):
        try:
            cap = bm.faces.new([bm.verts[i] for i in ring])
            cap.smooth = False
            bmesh.ops.triangulate(bm, faces=[cap])
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(wing.data)
    bm.free()
    wing.data.update()
    wing.data.materials.append(paint)

    # streamlines at mid span only, so five wings do not turn into a tangle
    R, SIDES = 0.0026, 8
    lines = D["streamlines_" + SOURCE][1::3]
    tv, tf, tc = [], [], []
    z = SPAN / 2
    for L in lines:
        xs, ys, ss = L["x"], L["y"], L["s"]
        m = len(xs)
        base = len(tv)
        for j in range(m):
            j0, j1 = max(j - 1, 0), min(j + 1, m - 1)
            tx, ty = xs[j1] - xs[j0], ys[j1] - ys[j0]
            ln = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / ln, tx / ln
            col = cmap(LINE_STOPS, ss[j])
            for q in range(SIDES):
                a = 2 * math.pi * q / SIDES
                ca, sa = math.cos(a) * R, math.sin(a) * R
                tv.append(B(xs[j] + nx * ca, ys[j] + ny * ca, z + sa))
                tc.append(col)
        for j in range(m - 1):
            for q in range(SIDES):
                a0, a1 = base + j * SIDES + q, base + j * SIDES + (q + 1) % SIDES
                tf.append((a0, a1, a1 + SIDES, a0 + SIDES))
    tubes = mesh_obj(f"streamlines_{k}", tv, tf, tc)
    tubes.data.materials.append(glow)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.012, depth=lift - 0.06,
                                        location=(ox, oy, (lift - 0.06) / 2))
    stand = bpy.context.active_object
    stand.name = f"stand_{k}"
    stand.data.materials.append(steel)
    stand.parent = root
    return n, len(lines)


for k, (ox, oy, lift) in enumerate(PLACES):
    n, nl = add_wing(k, ox, oy, lift)
    print(f"wing {k}: {n} section points, {nl} streamlines", flush=True)

# ------------------------------------------------------------------ studio and render
length = 6.4                                   # the row's extent, with the streamlines
# the row runs at 37.6 degrees to the stream: "hero" looks into the oncoming flow with the row receding to
# the right, "wide" looks straight across it from the front quarter; --az --el --k (degrees, degrees,
# distance over length) try others. Framing chosen from 640 by 360 tests on 11 November.
FLEET_VIEWS = {"hero": (62, 13, 1.78), "wide": (-52, 20, 1.85), "low": (55, 5, 1.6), "top": (-60, 45, 2.3)}
if "az" in A:
    FLEET_VIEWS[VIEW] = (float(A["az"]), float(A.get("el", 14)), float(A.get("k", 1.8)))
S.build(length, 0.78, VIEW, ring_radius=4.6, views=FLEET_VIEWS, light_scale=0.75)
device = S.render_settings(RES, SAMPLES)
print("engine", scene.render.engine, "device", device, flush=True)
os.makedirs(OUT, exist_ok=True)
scene.render.filepath = os.path.join(OUT, f"wing_fleet_{SOURCE}_{VIEW}.png")
bpy.ops.render.render(write_still=True)
print("wrote", scene.render.filepath, f"{time.time() - T0:.0f} s", flush=True)
