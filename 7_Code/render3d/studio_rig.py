"""The NeuraFlow photo studio for Blender, shared by the car and the wing scenes.

A dark cyclorama (a gloss floor running into a curved back wall), a turntable with a lit rim, a long
overhead softbox, a key softbox, two rim strips, a fill and a glow on the back wall, and a camera. The
cyclorama, the lights and the camera hang from a rig that turns with the chosen view, so the back wall is
always behind the subject; the turntable stays put and the subject turns on it for turntable videos.
Everything is sized from the subject's length (the studio was tuned around a 4.7 m car).

    import studio_rig as S
    S.build(length, target_z, view)          # after the subject is in the scene
    S.render_settings(res, samples)          # Cycles on the GPU when there is one
"""
import math
import os

import bmesh
import bpy
from mathutils import Vector

VIEWS = {"hero": (35, 6.5, 2.18), "side": (90, 2.5, 2.0), "front": (6, 5, 2.0), "rear": (148, 9, 2.05),
         "top": (60, 48, 2.35), "low": (28, 1.5, 1.85)}


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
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


def emission(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _cyclorama(rig, s):
    bm = bmesh.new()
    prof = [(-40.0, 0.0), (9.0 * s, 0.0)]
    R = 5.0 * s
    for k in range(1, 17):
        a = k / 16 * math.pi / 2
        prof.append((9.0 * s + R * math.sin(a), R * (1 - math.cos(a))))
    prof.append((9.0 * s + R, 25.0))
    rows = [[bm.verts.new((x, y, z - 0.04 * s)) for x, z in prof] for y in (-40.0, 40.0)]
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
    m = bpy.data.meshes.new("cyc")
    bm.to_mesh(m)
    bm.free()
    for poly in m.polygons:
        poly.use_smooth = True
    o = link(bpy.data.objects.new("cyclorama", m))
    mat, b = principled("cyc", base=(0.020, 0.022, 0.026), rough=0.16)
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.55
    m.materials.append(mat)
    o.parent = rig
    return o


def build(length, target_z, view="hero", turntable=True, ring_radius=None, views=None, light_scale=1.0):
    scene = bpy.context.scene
    s = length / 4.7
    rig = link(bpy.data.objects.new("rig", None))
    _cyclorama(rig, s)
    if turntable:
        R = ring_radius or 0.66 * length
        bpy.ops.mesh.primitive_cylinder_add(vertices=256, radius=R, depth=0.04 * s, location=(0, 0, -0.02 * s))
        disc = bpy.context.active_object
        disc.name = "turntable"
        dm, _ = principled("turntable", base=(0.010, 0.011, 0.013), rough=0.5)
        disc.data.materials.append(dm)
        for poly in disc.data.polygons:
            poly.use_smooth = abs(poly.normal.z) < 0.5
        bpy.ops.mesh.primitive_torus_add(major_radius=R + 0.004 * s, minor_radius=0.012 * s, major_segments=256,
                                         minor_segments=12, location=(0, 0, -0.004 * s))
        ring = bpy.context.active_object
        ring.name = "turntable_rim"
        ring.data.materials.append(emission("rim_light", (0.25, 0.85, 0.95), 6.0))
    target = Vector((0.0, 0.0, target_z))

    def area_light(name, loc, power, size, size_y=None, color=(1, 1, 1), aim=None):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.color = power, color
        if size_y is None:
            ld.shape, ld.size = "SQUARE", size
        else:
            ld.shape, ld.size, ld.size_y = "RECTANGLE", size, size_y
        ob = link(bpy.data.objects.new(name, ld))
        ob.location = loc
        ob.rotation_euler = ((aim or target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        ob.parent = rig
        return ob

    # rig frame: the camera stands at -x looking at the subject
    k2 = s * s * light_scale
    area_light("overhead", (0.0, 0.0, 5.6 * s), 1000 * k2, 7.5 * s, 2.6 * s, (0.95, 0.97, 1.0), aim=Vector((0, 0, 0)))
    area_light("key", (-4.0 * s, -4.6 * s, 3.2 * s), 750 * k2, 3.8 * s, 2.2 * s, (1.0, 0.97, 0.92))
    area_light("rim_left", (4.5 * s, -4.2 * s, 1.4 * s), 650 * k2, 5.5 * s, 0.3 * s, (0.75, 0.88, 1.0))
    area_light("rim_right", (4.5 * s, 4.2 * s, 1.4 * s), 650 * k2, 5.5 * s, 0.3 * s, (0.75, 0.88, 1.0))
    area_light("backdrop", (6.0 * s, 0.0, 0.6 * s), 900 * k2, 6.0 * s, 1.5 * s, (0.55, 0.75, 1.0),
               aim=Vector((14.0 * s, 0.0, 3.2 * s)))
    area_light("fill", (-2.0 * s, 5.0 * s, 2.0 * s), 300 * k2, 3.0 * s, None, (0.85, 0.9, 1.0))

    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.0025, 0.003, 0.0045, 1)
    bg.inputs["Strength"].default_value = 1.0

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens, cam_data.sensor_width = 55, 36
    cam = link(bpy.data.objects.new("cam", cam_data))
    cam.parent = rig
    scene.camera = cam
    table = views or VIEWS
    az, el, k = table.get(view, table["hero"])
    dist = k * length
    cam.location = (-dist * math.cos(math.radians(el)), 0.0, target.z + dist * math.sin(math.radians(el)))
    cam.rotation_euler = (target - Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
    rig.rotation_euler = (0.0, 0.0, math.radians(az))
    return dict(rig=rig, cam=cam, target=target)


def render_settings(res, samples, engine="cycles"):
    """PNG output, Cycles on the GPU (OptiX, CUDA, HIP or oneAPI) when one is present, AgX colour."""
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    device = "CPU"
    if engine == "cycles":
        r.engine = "CYCLES"
        cp = bpy.context.preferences.addons["cycles"].preferences
        # NF_DEVICE=CPU keeps a quick test off the GPU while a long render is using it
        gpu_types = () if os.environ.get("NF_DEVICE", "").upper() == "CPU" else ("OPTIX", "CUDA", "HIP", "ONEAPI")
        for dev_type in gpu_types:
            try:
                cp.compute_device_type = dev_type
            except TypeError:
                continue
            try:
                cp.refresh_devices()
            except AttributeError:
                cp.get_devices()
            gpus = [dv for dv in cp.devices if dv.type == dev_type]
            if gpus:
                for dv in cp.devices:
                    dv.use = dv.type == dev_type
                scene.cycles.device = "GPU"
                device = f"{dev_type}: {', '.join(dv.name for dv in gpus)}"
                break
        c = scene.cycles
        c.samples = samples
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.use_denoising = True
        try:
            c.denoiser = "OPENIMAGEDENOISE"
        except TypeError:
            pass
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 3, 4
        c.transmission_bounces, c.transparent_max_bounces = 2, 8
        c.caustics_reflective = c.caustics_refractive = False
        c.sample_clamp_indirect = 8.0
        r.film_transparent = False
    else:
        ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
        r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in ids else "BLENDER_EEVEE"
        for attr, val in (("taa_render_samples", samples), ("use_raytracing", True), ("use_shadows", True)):
            try:
                setattr(scene.eevee, attr, val)
            except Exception:
                pass
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.view_transform = "Standard"
    return device
