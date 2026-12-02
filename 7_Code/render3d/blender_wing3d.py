"""A finite wing from the design study in the NeuraFlow photo studio (studio_rig.py): the tapered, twisted wing
with its skin coloured by the local loading c cl / mean chord, and glowing streamlines of the vortex lattice's
velocity field that wrap round the tip vortices, over the turntable.

    blender -b --factory-startup -P 7_Code/render3d/blender_wing3d.py -- --case <abs>/scenes/wing3d_winner.json
            --out <abs folder> [--view hero|side|front|rear|top|low] [--frames 0] [--res 1920x1080] [--samples 128]

Data from NeuraFlow_Studio/scripts/wing3d_export.py. Data axes: x along the free stream, y up, z span (metres);
scene axes: z up, the wing scaled to a span of 2.4 scene units.
"""
import json
import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_rig as S  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
CASE = os.path.abspath(A["case"])
OUT = os.path.abspath(A.get("out", os.path.dirname(CASE)))
VIEW = A.get("view", "hero")
FRAMES = int(A.get("frames", "0"))
RES = [int(v) for v in A.get("res", "1920x1080").split("x")]
SAMPLES = int(A.get("samples", "128"))
T0 = time.time()

LOAD_STOPS = [(0.0, "#10284a"), (0.35, "#1f4e8c"), (0.6, "#1fa39a"), (0.8, "#5fe0c8"), (0.92, "#d8fff4"), (1.0, "#fff1b8")]
LINE_STOPS = [(0.8, "#1f4e8c"), (0.95, "#1fa39a"), (1.05, "#5fe0c8"), (1.15, "#d8fff4"), (1.3, "#fff1b8")]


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
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
root = S.link(bpy.data.objects.new("wing_root", None))
K = 2.4 / D["span"]                      # metres to scene units
LIFT = 0.62
XC = 0.4 * max(v[0] for v in D["skin"]["verts"])        # roughly the middle of the planform, streamwise


def B(x, y, z):
    """Data axes (x stream, y up, z span) to scene axes, centred over the turntable and lifted."""
    return ((x - XC) * K, -z * K, y * K + LIFT)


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
sk = D["skin"]
verts = [B(*v) for v in sk["verts"]]
cols = [cmap(LOAD_STOPS, v) for v in sk["vals"]]
wing = mesh_obj("wing", verts, [tuple(f) for f in sk["faces"]], cols)
wing.data.materials.append(attr_material("wing_paint", emission=0.10, rough=0.34, coat=0.9))
# close the tips
n, ns = sk["n_ring"], sk["n_span"]
for ring in (range(0, n - 1), range((ns - 1) * n, (ns - 1) * n + n - 1)):
    me = wing.data
    me.polygons.foreach_get  # keep the mesh as is; tips are capped with a separate fan object
tipv, tipf, tipc = [], [], []
for start in (0, (ns - 1) * n):
    ring = [verts[start + j] for j in range(n - 1)]
    c = tuple(sum(p[k] for p in ring) / len(ring) for k in range(3))
    base = len(tipv)
    tipv.extend(ring + [c])
    tipc.extend([cols[start]] * (len(ring) + 1))
    for j in range(len(ring)):
        tipf.append((base + j, base + (j + 1) % len(ring), base + len(ring)))
tips = mesh_obj("tips", tipv, tipf, tipc, smooth=False)
tips.data.materials.append(wing.data.materials[0])

# ------------------------------------------------------------------ streamlines round the tip vortices
R, SIDES = 0.0035, 8
tv, tf, tc = [], [], []
for L in D["streamlines"]:
    pts, ss = L["pts"], L["s"]
    m = len(pts)
    if m < 3:
        continue
    base = len(tv)
    P = [B(*p) for p in pts]
    for j in range(m):
        j0, j1 = max(j - 1, 0), min(j + 1, m - 1)
        t = [P[j1][k] - P[j0][k] for k in range(3)]
        ln = math.sqrt(sum(x * x for x in t)) or 1.0
        t = [x / ln for x in t]
        a = [0.0, 0.0, 1.0] if abs(t[2]) < 0.9 else [0.0, 1.0, 0.0]
        u = [t[1] * a[2] - t[2] * a[1], t[2] * a[0] - t[0] * a[2], t[0] * a[1] - t[1] * a[0]]
        lu = math.sqrt(sum(x * x for x in u)) or 1.0
        u = [x / lu for x in u]
        v = [t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]]
        col = cmap(LINE_STOPS, ss[j])
        for k in range(SIDES):
            ang = 2 * math.pi * k / SIDES
            ca, sa = math.cos(ang) * R, math.sin(ang) * R
            tv.append(tuple(P[j][q] + u[q] * ca + v[q] * sa for q in range(3)))
            tc.append(col)
    for j in range(m - 1):
        for k in range(SIDES):
            a0, a1 = base + j * SIDES + k, base + j * SIDES + (k + 1) % SIDES
            tf.append((a0, a1, a1 + SIDES, a0 + SIDES))
tubes = mesh_obj("streamlines", tv, tf, tc)
tubes.data.materials.append(attr_material("line_glow", emission=1.4, rough=0.5))

# a slim stand under the wing
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.014, depth=LIFT - 0.05, location=(0.0, 0.0, (LIFT - 0.05) / 2))
stand = bpy.context.active_object
stand.name = "stand"
sm, _ = S.principled("stand", base=(0.55, 0.57, 0.6), rough=0.25, metal=1.0)
stand.data.materials.append(sm)
stand.parent = root
print(f"wing {D['label']}: {len(verts)} skin points, {len(D['streamlines'])} streamlines, {time.time() - T0:.1f} s", flush=True)

# ------------------------------------------------------------------ studio and render
length = 2.9
VIEWS = {"hero": (40, 24, 1.9), "side": (90, 6, 1.9), "front": (12, 12, 1.8), "rear": (150, 22, 1.9),
         "top": (70, 62, 2.0), "low": (35, 4, 1.8)}
S.build(length, LIFT * 0.95, VIEW, ring_radius=1.35, views=VIEWS, light_scale=0.75)
device = S.render_settings(RES, SAMPLES)
r = scene.render
print("engine", r.engine, "device", device, flush=True)
os.makedirs(OUT, exist_ok=True)
stem = D["name"]
if FRAMES <= 0:
    r.filepath = os.path.join(OUT, f"{stem}_{VIEW}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", r.filepath, f"{time.time() - T0:.0f} s", flush=True)
else:
    fdir = os.path.join(OUT, "frames", stem + "_turntable")
    os.makedirs(fdir, exist_ok=True)
    r.use_persistent_data = True
    for f in range(FRAMES):
        path = os.path.join(fdir, f"{f:04d}.png")
        if os.path.exists(path):
            continue
        root.rotation_euler = (0.0, 0.0, -2 * math.pi * f / FRAMES)
        r.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} {time.time() - T0:.0f} s", flush=True)
    print("wrote", FRAMES, "frames to", fdir)
