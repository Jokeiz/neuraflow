"""Blender scene of one verified wing: the section extruded into a wing coloured by its surface pressure,
the flow field as a backdrop on the root plane, and streamlines at three spanwise stations coloured by
speed. Renders a still, or a camera swing as numbered PNG frames.

    blender -b --factory-startup -P 7_Code/render3d/blender_wing.py -- --case <abs>/work/wing_0.json
            --source cfd|ai --field cp|speed --out <abs folder> [--frames 0] [--res 1600x900]
            [--samples 48] [--engine eevee|cycles] [--view hero|side|top]

Data comes from prepare_wings.py (CFD, or the field model v2 when --source ai). Scene axes: x along the
free stream, z up (lift), the span along -y from the root plane at y = 0.
"""
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
case_path = os.path.abspath(A["case"])
SOURCE = A.get("source", "cfd")
FIELD = A.get("field", "cp")
OUT = os.path.abspath(A.get("out", os.path.dirname(case_path)))
FRAMES = int(A.get("frames", "0"))
RES = [int(v) for v in A.get("res", "1600x900").split("x")]
SAMPLES = int(A.get("samples", "48"))
ENGINE = A.get("engine", "eevee")
VIEW = A.get("view", "hero")
SPAN = 1.6

CP_STOPS = [(-3.2, "#f2fdff"), (-2.2, "#7fe9ff"), (-1.3, "#2a9fd6"), (-0.6, "#16466e"), (-0.15, "#0f1b2a"),
            (0.0, "#0c121b"), (0.2, "#2b1a14"), (0.5, "#8a3b1c"), (0.8, "#e07b2e"), (1.0, "#ffd58a")]
# the wing needs a brighter version of the map, or the dark middle of the scale disappears on a dark scene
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
    c = [int(stops[-1][1][i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [srgb_to_linear(x) for x in c] + [1.0]


def B(x, y, z):
    """Data axes (x stream, y lift, z span) -> scene axes (x, -span, lift): a rotation, not a mirror."""
    return (x, -z, y)


D = json.load(open(case_path))
WORK = os.path.dirname(case_path)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def link(obj):
    scene.collection.objects.link(obj)
    return obj


def mesh_obj(name, verts, faces, colors=None, attr="col", smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if colors is not None:
        ca = me.color_attributes.new(attr, "FLOAT_COLOR", "POINT")
        flat = [c for col in colors for c in col]
        ca.data.foreach_set("color", flat)
    if smooth:
        me.shade_smooth() if hasattr(me, "shade_smooth") else [setattr(p, "use_smooth", True) for p in me.polygons]
    return link(bpy.data.objects.new(name, me))


def attr_material(name, attr="col", emission=0.0, rough=0.45, coat=0.15):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attr
    nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission > 0:
        nt.links.new(at.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission
    return m


# ------------------------------------------------------------------ wing
sx, sy = D["surface"]["x"], D["surface"]["y"]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]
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
wing.data.materials.append(attr_material("wing_mat", emission=0.45, rough=0.6, coat=0.08))

# ------------------------------------------------------------------ field backdrop on the root plane
corners = D["plane_corners"]
plane = mesh_obj("field", [B(x, y, -0.002) for x, y in corners], [(0, 1, 2, 3)], smooth=False)
uv = plane.data.uv_layers.new(name="UVMap")
for li, (u, v) in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
    uv.data[li].uv = (u, v)
pm = bpy.data.materials.new("field_mat")
pm.use_nodes = True
nt = pm.node_tree
for nd in list(nt.nodes):
    nt.nodes.remove(nd)
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(os.path.join(WORK, D[f"img_{SOURCE}_{FIELD}"]))
tex.interpolation = "Cubic"
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = 1.15
tr = nt.nodes.new("ShaderNodeBsdfTransparent")
mix = nt.nodes.new("ShaderNodeMixShader")
out = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tex.outputs["Color"], em.inputs["Color"])
nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
nt.links.new(tr.outputs[0], mix.inputs[1])
nt.links.new(em.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs["Surface"])
if hasattr(pm, "surface_render_method"):
    pm.surface_render_method = "BLENDED"
elif hasattr(pm, "blend_method"):
    pm.blend_method = "BLEND"
plane.data.materials.append(pm)

# ------------------------------------------------------------------ streamlines as thin tubes, coloured by speed
R, SIDES = 0.0019, 6
lines = D["streamlines_" + SOURCE][1::3]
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
            col = cmap(LINE_STOPS, ss[j]) if SOURCE != "err" else [0.18, 0.2, 0.24, 1.0]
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
tubes.data.materials.append(attr_material("line_mat", emission=1.1, rough=0.5, coat=0.0))

floor = mesh_obj("floor", [B(-3, -0.55, -2), B(5, -0.55, -2), B(5, -0.55, 4), B(-3, -0.55, 4)], [(0, 1, 2, 3)], smooth=False)
fm = bpy.data.materials.new("floor_mat")
fm.use_nodes = True
fb = fm.node_tree.nodes["Principled BSDF"]
fb.inputs["Base Color"].default_value = (0.006, 0.008, 0.012, 1)
fb.inputs["Roughness"].default_value = 0.32
floor.data.materials.append(fm)

# ------------------------------------------------------------------ world, lights, camera
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.0035, 0.005, 0.009, 1)
bg.inputs["Strength"].default_value = 1.0
target = Vector(B(0.40, -0.02, SPAN * 0.48))


def area_light(name, loc, energy, size, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size, ld.color = energy, size, color
    ob = link(bpy.data.objects.new(name, ld))
    ob.location = loc
    ob.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


area_light("key", (-1.0, -3.2, 3.0), 240, 3.0, (1.0, 0.96, 0.9))
area_light("rim", (2.8, -1.0, 1.6), 200, 2.2, (0.7, 0.85, 1.0))

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 40
cam = link(bpy.data.objects.new("cam", cam_data))
scene.camera = cam


def place(az_deg, el_deg, dist):
    """az 0: looking along +y from beyond the tip towards the root plane; positive az swings downstream."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    cam.location = target + Vector((dist * math.cos(el) * math.sin(az), -dist * math.cos(el) * math.cos(az),
                                    dist * math.sin(el)))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


VIEWS = {"hero": (-26, 19, 3.25), "side": (0, 4, 3.4), "top": (-15, 62, 3.4), "low": (-28, -12, 3.4)}
az0, el0, dist0 = VIEWS.get(VIEW, VIEWS["hero"])
place(az0, el0, dist0)

# ------------------------------------------------------------------ render settings
r = scene.render
r.resolution_x, r.resolution_y = RES
r.resolution_percentage = 100
r.image_settings.file_format = "PNG"
if ENGINE == "cycles":
    r.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            if any(d.type == dev_type for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == dev_type
                scene.cycles.device = "GPU"
                break
        except Exception:
            continue
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
else:
    ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in ids else "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = SAMPLES
    except Exception:
        pass
try:
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
except Exception:
    pass

os.makedirs(OUT, exist_ok=True)
stem = os.path.splitext(os.path.basename(case_path))[0] + f"_{SOURCE}_{FIELD}"
if FRAMES <= 0:
    r.filepath = os.path.join(OUT, f"{stem}_{VIEW}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", r.filepath)
else:
    fdir = os.path.join(OUT, stem + "_swing")
    os.makedirs(fdir, exist_ok=True)
    for f in range(FRAMES):
        t = f / FRAMES
        place(az0 + 30 * math.sin(2 * math.pi * t), el0 + 8 * math.sin(4 * math.pi * t), dist0)
        r.filepath = os.path.join(fdir, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("wrote", FRAMES, "frames to", fdir)
