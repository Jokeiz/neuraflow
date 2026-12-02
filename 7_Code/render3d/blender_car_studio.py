"""A DrivAerNet++ car in a photographic car studio, its paint coloured by the surface pressure coefficient
(CFD, the car Transolver, or the difference between them). Every triangle of the CFD surface is kept.

    blender -b --factory-startup -P 7_Code/render3d/blender_car_studio.py -- --npz <abs>/<car>.npz
            --source cfd|ai|err --out <abs folder> [--view hero|side|front|rear|top|low] [--frames 0]
            [--res 1920x1080] [--samples 128] [--engine cycles|eevee]

The studio: a dark cyclorama with a gloss floor, a turntable with a lit rim, a long overhead softbox, a key
softbox, two rim strips and a fill. The paint is a clear coat over the pressure colours; the tyres are
rubber and the wheel faces metal (they are separate parts in the CFD surface). With --frames N the car
turns once on the turntable in front of a fixed camera (numbered PNGs).

Input: .npz with points, faces and p (CFD) or p_cfd and p_ai (the training notebook's render cars);
kinematic pressure at 30 m/s, so Cp = p / 450. Car axes as in the dataset: x nose to tail, z up.
"""
import math
import os
import sys
import time

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
NPZ = os.path.abspath(A["npz"])
SOURCE = A.get("source", "cfd")
OUT = os.path.abspath(A.get("out", os.path.dirname(NPZ)))
VIEW = A.get("view", "hero")
FRAMES = int(A.get("frames", "0"))
RES = [int(v) for v in A.get("res", "1920x1080").split("x")]
SAMPLES = int(A.get("samples", "128"))
ENGINE = A.get("engine", "cycles")
Q_INF = 0.5 * 30.0 ** 2
T0 = time.time()

CAR_STOPS = [(-1.6, "#e8fbff"), (-1.0, "#6fdcff"), (-0.6, "#2a8fd0"), (-0.3, "#2a5f9a"), (-0.1, "#4b5a6e"),
             (0.0, "#6b717c"), (0.2, "#9a6a55"), (0.5, "#d0602a"), (0.8, "#f0903a"), (1.0, "#ffd58a")]
ERR_STOPS = [(0.0, "#1a2433"), (0.05, "#3b1f5e"), (0.1, "#9d3c8c"), (0.15, "#f07a52"), (0.2, "#ffe08a")]


def colours(stops, v):
    xs = np.array([s[0] for s in stops])
    cs = np.array([[int(s[1][i:i + 2], 16) / 255 for i in (1, 3, 5)] for s in stops])
    v = np.clip(np.asarray(v, float), xs[0], xs[-1])
    rgb = np.stack([np.interp(v, xs, cs[:, k]) for k in range(3)], -1)
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.concatenate([rgb, np.ones((len(v), 1))], 1).astype(np.float32)


# ------------------------------------------------------------------ data
d = np.load(NPZ)
P = d["points"].astype(np.float64)
F = d["faces"].astype(np.int64)
p_cfd = (d["p_cfd"] if "p_cfd" in d.files else d["p"]).astype(np.float64)
p_ai = (d["p_ai"] if "p_ai" in d.files else p_cfd).astype(np.float64)
if SOURCE == "err":
    col = colours(ERR_STOPS, np.abs(p_ai - p_cfd) / Q_INF)
else:
    col = colours(CAR_STOPS, (p_cfd if SOURCE == "cfd" else p_ai) / Q_INF)
lo, hi = P.min(0), P.max(0)
centre = np.array([(lo[0] + hi[0]) / 2, 0.0, 0.0])
P = P - centre                                   # the turntable turns about the middle of the car
length = float(hi[0] - lo[0])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col_root = scene.collection


def link(obj, coll=None):
    (coll or col_root).objects.link(obj)
    return obj


def principled(name, base=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, coat=0.0, coat_rough=0.03, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = coat_rough
    if emit:
        b.inputs["Emission Color"].default_value = (*base, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m, b


# ------------------------------------------------------------------ the car: every triangle, split into its parts
me = bpy.data.meshes.new("car")
me.vertices.add(len(P))
me.vertices.foreach_set("co", P.astype(np.float32).ravel())
me.loops.add(3 * len(F))
me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
me.polygons.add(len(F))
me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32))
me.update(calc_edges=True)
ca = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", col.ravel())
me.polygons.foreach_set("use_smooth", np.ones(len(F), dtype=bool))
car = link(bpy.data.objects.new("car", me))
bpy.context.view_layer.objects.active = car
car.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.separate(type="LOOSE")
bpy.ops.object.mode_set(mode="OBJECT")
parts = [o for o in scene.objects if o.type == "MESH"]
n_total = sum(len(o.data.polygons) for o in parts)

paint, pb = principled("paint", rough=0.38, coat=0.8, coat_rough=0.045)
nt = paint.node_tree
at = nt.nodes.new("ShaderNodeAttribute")
at.attribute_name = "col"
nt.links.new(at.outputs["Color"], pb.inputs["Base Color"])
# a touch of the colour as emission keeps the pressure readable in the darker faces of the car
nt.links.new(at.outputs["Color"], pb.inputs["Emission Color"])
pb.inputs["Emission Strength"].default_value = 0.06

wheel_mat = bpy.data.materials.new("wheel")
wheel_mat.use_nodes = True
wn = wheel_mat.node_tree
for nd in list(wn.nodes):
    wn.nodes.remove(nd)
rubber = wn.nodes.new("ShaderNodeBsdfPrincipled")
rubber.inputs["Base Color"].default_value = (0.014, 0.014, 0.015, 1)
rubber.inputs["Roughness"].default_value = 0.78
metal = wn.nodes.new("ShaderNodeBsdfPrincipled")
metal.inputs["Base Color"].default_value = (0.62, 0.63, 0.65, 1)
metal.inputs["Metallic"].default_value = 1.0
metal.inputs["Roughness"].default_value = 0.22
rim_attr = wn.nodes.new("ShaderNodeAttribute")
rim_attr.attribute_name = "rim"
mix = wn.nodes.new("ShaderNodeMixShader")
outn = wn.nodes.new("ShaderNodeOutputMaterial")
wn.links.new(rim_attr.outputs["Fac"], mix.inputs[0])
wn.links.new(rubber.outputs[0], mix.inputs[1])
wn.links.new(metal.outputs[0], mix.inputs[2])
wn.links.new(mix.outputs[0], outn.inputs["Surface"])

n_wheels = 0
for o in parts:
    co = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    plo, phi = co.min(0), co.max(0)
    is_wheel = (len(o.data.polygons) < 0.12 * n_total and plo[2] + centre[2] < 0.03 and phi[2] < 0.8)
    if is_wheel:
        n_wheels += 1
        xc, zc = (plo[0] + phi[0]) / 2, (plo[2] + phi[2]) / 2
        R = (phi[2] - plo[2]) / 2
        r = np.hypot(co[:, 0] - xc, co[:, 2] - zc) / max(R, 1e-6)
        rim = np.clip((0.66 - r) / 0.04, 0.0, 1.0).astype(np.float32)   # inner two thirds: the wheel face
        a = o.data.attributes.new("rim", "FLOAT", "POINT")
        a.data.foreach_set("value", rim)
        o.data.materials.append(wheel_mat)
    else:
        o.data.materials.append(paint)
    o.name = "wheel" if is_wheel else "body"
    try:                                     # keep creases crisp while the panels shade smoothly
        o.data.set_sharp_from_angle(angle=math.radians(38))
    except (AttributeError, TypeError):
        pass
car_root = bpy.data.objects.new("car_root", None)
link(car_root)
for o in parts:
    o.parent = car_root
print(f"car: {len(P):,} points, {len(F):,} triangles, {len(parts)} parts, {n_wheels} wheels, "
      f"{time.time() - T0:.1f} s", flush=True)

# ------------------------------------------------------------------ the studio (studio_rig.py) and the render settings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_rig as S  # noqa: E402

s = length / 4.7
S.build(length, 0.62 * s, VIEW)
device = S.render_settings(RES, SAMPLES, ENGINE)
r = scene.render
print("engine", r.engine, "device", device, flush=True)

os.makedirs(OUT, exist_ok=True)
stem = os.path.splitext(os.path.basename(NPZ))[0] + f"_{SOURCE}"
if FRAMES <= 0:
    r.filepath = os.path.join(OUT, f"{stem}_{VIEW}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", r.filepath, f"{time.time() - T0:.0f} s", flush=True)
else:
    fdir = os.path.join(OUT, "frames", stem + "_turntable")
    os.makedirs(fdir, exist_ok=True)
    # keep the synced scene between frames: only the car's turn changes, so Cycles moves the instances
    # instead of uploading the million triangles and rebuilding their BVH every frame
    r.use_persistent_data = True
    start = int(A.get("start", "0"))
    for f in range(start, FRAMES):
        path = os.path.join(fdir, f"{f:04d}.png")
        if os.path.exists(path) and A.get("resume", "1") == "1":
            continue
        car_root.rotation_euler = (0.0, 0.0, -2 * math.pi * f / FRAMES)
        r.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} {time.time() - T0:.0f} s", flush=True)
    print("wrote", FRAMES, "frames to", fdir)
