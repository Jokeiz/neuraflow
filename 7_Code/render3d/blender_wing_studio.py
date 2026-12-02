"""A CFD verified wing in the NeuraFlow photo studio (studio_rig.py): the section extruded into a wing whose
clear coat carries the surface pressure coefficient (CFD, field model v2, or their difference), floating
over the turntable, with glowing streamlines at three stations along the span and the pressure field on
a light sheet at the root, like a wind tunnel exhibit.

    blender -b --factory-startup -P 7_Code/render3d/blender_wing_studio.py -- --case <abs>/work/wing_0.json
            --source cfd|ai|err --out <abs folder> [--view hero|side|front|rear|top|low] [--frames 0]
            [--res 1920x1080] [--samples 128] [--field cp|speed]

Data from prepare_wings.py. Data axes: x along the free stream, y lift, z span; scene axes: z up.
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
CASE = os.path.abspath(A["case"])
SOURCE = A.get("source", "cfd")
FIELD = A.get("field", "cp")
OUT = os.path.abspath(A.get("out", os.path.dirname(CASE)))
VIEW = A.get("view", "hero")
FRAMES = int(A.get("frames", "0"))
RES = [int(v) for v in A.get("res", "1920x1080").split("x")]
SAMPLES = int(A.get("samples", "128"))
T0 = time.time()
SPAN, LIFT = 1.6, 0.78           # wing span (chords) and the height it floats at

WING_STOPS = [(-3.0, "#e8fbff"), (-2.0, "#6fdcff"), (-1.2, "#2a8fd0"), (-0.6, "#2a5f9a"), (-0.2, "#5a6b80"),
              (0.0, "#7a7f88"), (0.2, "#a0705a"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
LINE_STOPS = [(0.0, "#10284a"), (0.7, "#1f4e8c"), (0.95, "#1fa39a"), (1.15, "#5fe0c8"), (1.35, "#d8fff4"), (1.7, "#fff1b8")]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]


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


D = json.load(open(CASE))
WORK = os.path.dirname(CASE)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
root = S.link(bpy.data.objects.new("wing_root", None))


def B(x, y, z):
    """Data axes (x stream, y lift, z span) -> scene axes, centred on the turntable and lifted."""
    return (x - 0.25, -(z - SPAN / 2), y + LIFT)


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


# ------------------------------------------------------------------ the wing
sx, sy = D["surface"]["x"], D["surface"]["y"]
if SOURCE == "err":
    cp = [abs(a - b) for a, b in zip(D["surface"]["cp_ai"], D["surface"]["cp_cfd"])]
else:
    cp = D["surface"]["cp_" + SOURCE]
n = len(sx)
verts, cols = [], []
for z in (0.0, SPAN):
    for i in range(n):
        verts.append(B(sx[i], sy[i], z))
        cols.append(cmap(ERR_STOPS if SOURCE == "err" else WING_STOPS, cp[i]))
faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
wing = mesh_obj("wing", verts, faces, cols)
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
wing.data.materials.append(attr_material("wing_paint", emission=0.08, rough=0.36, coat=0.9))

# ------------------------------------------------------------------ the light sheet at the root: the pressure (or speed) field
corners = D["plane_corners"]
plane = mesh_obj("field", [B(x, y, -0.004) for x, y in corners], [(0, 1, 2, 3)], smooth=False)
uv = plane.data.uv_layers.new(name="UVMap")
for li, (u, v) in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
    uv.data[li].uv = (u, v)
pm = bpy.data.materials.new("field_sheet")
pm.use_nodes = True
nt = pm.node_tree
for nd in list(nt.nodes):
    nt.nodes.remove(nd)
tex = nt.nodes.new("ShaderNodeTexImage")
key = "err" if SOURCE == "err" else SOURCE
tex.image = bpy.data.images.load(os.path.join(WORK, D[f"img_{key}_{FIELD}"] if f"img_{key}_{FIELD}" in D else D["img_err_cp"]))
tex.interpolation = "Cubic"
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = 1.6
tr = nt.nodes.new("ShaderNodeBsdfTransparent")
mul = nt.nodes.new("ShaderNodeMath")
mul.operation = "MULTIPLY"
mul.inputs[1].default_value = 0.92
mix = nt.nodes.new("ShaderNodeMixShader")
out = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tex.outputs["Color"], em.inputs["Color"])
nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
nt.links.new(mul.outputs[0], mix.inputs[0])
nt.links.new(tr.outputs[0], mix.inputs[1])
nt.links.new(em.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs["Surface"])
if hasattr(pm, "surface_render_method"):
    pm.surface_render_method = "BLENDED"
plane.data.materials.append(pm)

# ------------------------------------------------------------------ streamlines: thin glowing tubes coloured by speed
R, SIDES = 0.0024, 8
lines = D["streamlines_" + ("cfd" if SOURCE == "err" else SOURCE)][1::3]
tv, tf, tc = [], [], []
for z in (0.4, 0.85, 1.3):
    for L in lines:
        xs, ys, ss = L["x"], L["y"], L["s"]
        m = len(xs)
        base = len(tv)
        for j in range(m):
            j0, j1 = max(j - 1, 0), min(j + 1, m - 1)
            tx, ty = xs[j1] - xs[j0], ys[j1] - ys[j0]
            ln = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / ln, tx / ln
            col = cmap(LINE_STOPS, ss[j]) if SOURCE != "err" else [0.30, 0.33, 0.38, 1.0]
            for k in range(SIDES):
                a = 2 * math.pi * k / SIDES
                ca, sa = math.cos(a) * R, math.sin(a) * R
                tv.append(B(xs[j] + nx * ca, ys[j] + ny * ca, z + sa))
                tc.append(col)
        for j in range(m - 1):
            for k in range(SIDES):
                a0, a1 = base + j * SIDES + k, base + j * SIDES + (k + 1) % SIDES
                tf.append((a0, a1, a1 + SIDES, a0 + SIDES))
tubes = mesh_obj("streamlines", tv, tf, tc)
tubes.data.materials.append(attr_material("line_glow", emission=1.3, rough=0.5))

# a slim stand under the wing, so it reads as an exhibit rather than floating
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.012, depth=LIFT - 0.06, location=(0.0, 0.0, (LIFT - 0.06) / 2))
stand = bpy.context.active_object
stand.name = "stand"
sm, _ = S.principled("stand", base=(0.55, 0.57, 0.6), rough=0.25, metal=1.0)
stand.data.materials.append(sm)
stand.parent = root
print(f"wing: {n} section points, {len(lines)} streamlines a station, {time.time() - T0:.1f} s", flush=True)

# ------------------------------------------------------------------ studio and render
length = 2.2                                  # the scene's extent: the span with the light sheet
WING_VIEWS = {"hero": (52, 20, 2.0), "side": (90, 4, 2.0), "front": (14, 10, 2.0), "rear": (150, 18, 2.0),
              "top": (70, 55, 2.2), "low": (40, 3, 1.9)}
S.build(length, LIFT * 0.92, VIEW, ring_radius=1.05, views=WING_VIEWS, light_scale=0.7)
device = S.render_settings(RES, SAMPLES)
r = scene.render
print("engine", r.engine, "device", device, flush=True)
os.makedirs(OUT, exist_ok=True)
stem = os.path.splitext(os.path.basename(CASE))[0] + f"_{SOURCE}_{FIELD}"
if FRAMES <= 0:
    r.filepath = os.path.join(OUT, f"{stem}_{VIEW}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", r.filepath, f"{time.time() - T0:.0f} s", flush=True)
else:
    fdir = os.path.join(OUT, "frames", stem + "_turntable")
    os.makedirs(fdir, exist_ok=True)
    r.use_persistent_data = True          # only the turn changes between frames: keep the synced scene
    for f in range(FRAMES):
        path = os.path.join(fdir, f"{f:04d}.png")
        if os.path.exists(path):
            continue
        root.rotation_euler = (0.0, 0.0, -2 * math.pi * f / FRAMES)
        r.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} {time.time() - T0:.0f} s", flush=True)
    print("wrote", FRAMES, "frames to", fdir)
