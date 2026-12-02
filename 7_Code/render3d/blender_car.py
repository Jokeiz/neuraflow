"""Blender scene of one DrivAerNet++ test car coloured by its surface pressure coefficient, from CFD, from
the car Transolver, or the difference between them. Renders a still, or a turntable as numbered PNG frames.

    blender -b --factory-startup -P 7_Code/render3d/blender_car.py -- --npz <abs>/render/<car>.npz
            --source cfd|ai|err --out <abs folder> [--frames 0] [--res 1600x900] [--samples 48]
            [--view hero|side|top|rear|front]

The .npz files come from the Kaggle training notebook (points, faces, p_cfd, p_ai: kinematic pressure at
30 m/s, so Cp = p / 450). Car axes as in the dataset: x from the nose to the tail, z up, ground at z = 0.
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
NPZ = os.path.abspath(A["npz"])
SOURCE = A.get("source", "cfd")
OUT = os.path.abspath(A.get("out", os.path.dirname(NPZ)))
FRAMES = int(A.get("frames", "0"))
RES = [int(v) for v in A.get("res", "1600x900").split("x")]
SAMPLES = int(A.get("samples", "48"))
VIEW = A.get("view", "hero")
Q_INF = 0.5 * 30.0 ** 2

CAR_STOPS = [(-1.6, "#e8fbff"), (-1.0, "#6fdcff"), (-0.6, "#2a8fd0"), (-0.3, "#2a5f9a"), (-0.1, "#4b5a6e"),
             (0.0, "#6b717c"), (0.2, "#9a6a55"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]


def colours(stops, v):
    """Vectorised colour map -> (n, 4) linear RGBA."""
    xs = np.array([s[0] for s in stops])
    cs = np.array([[int(s[1][i:i + 2], 16) / 255 for i in (1, 3, 5)] for s in stops])
    v = np.clip(np.asarray(v, float), xs[0], xs[-1])
    rgb = np.stack([np.interp(v, xs, cs[:, k]) for k in range(3)], -1)
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.concatenate([rgb, np.ones((len(v), 1))], 1).astype(np.float32)


d = np.load(NPZ)
P = d["points"].astype(np.float64)
F = d["faces"].astype(np.int64)
p_cfd = d["p_cfd"] if "p_cfd" in d.files else d["p"]
p_ai = d["p_ai"] if "p_ai" in d.files else p_cfd
if SOURCE == "err":
    col = colours(ERR_STOPS, np.abs(p_ai - p_cfd) / Q_INF)
else:
    col = colours(CAR_STOPS, (p_cfd if SOURCE == "cfd" else p_ai) / Q_INF)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def link(obj):
    scene.collection.objects.link(obj)
    return obj


# ------------------------------------------------------------------ the car, one mesh with a colour per vertex
me = bpy.data.meshes.new("car")
try:
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.loops.add(3 * len(F))
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32))
    me.update(calc_edges=True)
except Exception as e:       # older or newer API: the slow path
    print("fast mesh path failed:", e)
    me = bpy.data.meshes.new("car")
    me.from_pydata(P.tolist(), [], F.tolist())
    me.update()
ca = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", col.ravel())
me.polygons.foreach_set("use_smooth", np.ones(len(F), dtype=bool))
car = link(bpy.data.objects.new("car", me))

m = bpy.data.materials.new("paint")
m.use_nodes = True
nt = m.node_tree
bsdf = nt.nodes["Principled BSDF"]
at = nt.nodes.new("ShaderNodeAttribute")
at.attribute_name = "col"
nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(at.outputs["Color"], bsdf.inputs["Emission Color"])
bsdf.inputs["Emission Strength"].default_value = 0.18
bsdf.inputs["Roughness"].default_value = 0.5
if "Coat Weight" in bsdf.inputs:
    bsdf.inputs["Coat Weight"].default_value = 0.25
    bsdf.inputs["Coat Roughness"].default_value = 0.12
me.materials.append(m)

lo, hi = P.min(0), P.max(0)
length = float(hi[0] - lo[0])
target = Vector((float(lo[0] + hi[0]) / 2, 0.0, float(hi[2]) * 0.42))

# ------------------------------------------------------------------ ground, world, lights
g = 60.0
ground = bpy.data.meshes.new("ground")
ground.from_pydata([(-g, -g, 0.0), (g, -g, 0.0), (g, g, 0.0), (-g, g, 0.0)], [], [(0, 1, 2, 3)])
gob = link(bpy.data.objects.new("ground", ground))
gm = bpy.data.materials.new("ground")
gm.use_nodes = True
gb = gm.node_tree.nodes["Principled BSDF"]
gb.inputs["Base Color"].default_value = (0.005, 0.006, 0.009, 1)
gb.inputs["Roughness"].default_value = 0.42
ground.materials.append(gm)

world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bgn = world.node_tree.nodes["Background"]
bgn.inputs["Color"].default_value = (0.004, 0.0055, 0.009, 1)
bgn.inputs["Strength"].default_value = 1.0


def area_light(name, loc, energy, size, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size, ld.color = energy, size, color
    ob = link(bpy.data.objects.new(name, ld))
    ob.location = loc
    ob.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


s = length / 4.7
area_light("key", (target.x - 3.5 * s, -4.5 * s, 4.8 * s), 520 * s * s, 5.0 * s, (1.0, 0.96, 0.9))
area_light("rim", (target.x + 5.0 * s, 3.5 * s, 2.6 * s), 380 * s * s, 4.0 * s, (0.7, 0.85, 1.0))
area_light("top", (target.x, 0.0, 6.0 * s), 260 * s * s, 6.0 * s, (0.92, 0.95, 1.0))

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 50
cam = link(bpy.data.objects.new("cam", cam_data))
scene.camera = cam


def place(az_deg, el_deg, dist):
    """az 0: in front of the nose (looking along +x); 90: the car's right side (-y); 180: behind."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    cam.location = target + Vector((-dist * math.cos(el) * math.cos(az), -dist * math.cos(el) * math.sin(az),
                                    dist * math.sin(el)))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


VIEWS = {"hero": (38, 13, 1.85), "side": (90, 3, 1.8), "top": (60, 62, 2.0), "rear": (148, 15, 1.85),
         "front": (8, 8, 1.9)}
az0, el0, k0 = VIEWS.get(VIEW, VIEWS["hero"])
dist0 = k0 * length
place(az0, el0, dist0)

# ------------------------------------------------------------------ render settings
r = scene.render
r.resolution_x, r.resolution_y = RES
r.resolution_percentage = 100
r.image_settings.file_format = "PNG"
ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in ids else "BLENDER_EEVEE"
for attr, val in (("taa_render_samples", SAMPLES), ("use_raytracing", False), ("use_shadows", True)):
    try:
        setattr(scene.eevee, attr, val)
    except Exception:
        pass
try:
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
except Exception:
    pass

os.makedirs(OUT, exist_ok=True)
stem = os.path.splitext(os.path.basename(NPZ))[0] + f"_{SOURCE}"
if FRAMES <= 0:
    r.filepath = os.path.join(OUT, f"{stem}_{VIEW}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", r.filepath)
else:
    fdir = os.path.join(OUT, stem + "_turntable")
    os.makedirs(fdir, exist_ok=True)
    for f in range(FRAMES):
        place(az0 + 360.0 * f / FRAMES, el0, dist0)
        r.filepath = os.path.join(fdir, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("wrote", FRAMES, "frames to", fdir)
