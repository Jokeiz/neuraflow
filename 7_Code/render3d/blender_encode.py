"""Encode a folder of numbered frames (JPEG or PNG) into an H.264 MP4 with Blender's own FFmpeg, so videos
can be made on Windows where there is no ffmpeg on the path.

    blender -b --factory-startup -P 7_Code/render3d/blender_encode.py -- <frames folder> <out.mp4> [fps]
"""
import glob
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
FRAMES, OUT = os.path.abspath(argv[0]), os.path.abspath(argv[1])
FPS = int(argv[2]) if len(argv) > 2 else 30
files = sorted(f for f in os.listdir(FRAMES) if f.lower().endswith((".jpg", ".jpeg", ".png")))
if not files:
    raise SystemExit("no frames in " + FRAMES)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
img = bpy.data.images.load(os.path.join(FRAMES, files[0]))
w, h = img.size
r = scene.render
r.resolution_x, r.resolution_y = w - (w % 2), h - (h % 2)
r.resolution_percentage = 100
r.fps = FPS
ed = scene.sequence_editor_create()
coll = ed.strips if hasattr(ed, "strips") else ed.sequences      # Blender 4.4 renamed sequences to strips
strip = coll.new_image(name="frames", filepath=os.path.join(FRAMES, files[0]), channel=1, frame_start=1)
for f in files[1:]:
    strip.elements.append(f)
scene.frame_start, scene.frame_end = 1, len(files)
if hasattr(r.image_settings, "media_type"):                     # Blender 5: video is its own media type
    r.image_settings.media_type = "VIDEO"
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"
r.ffmpeg.codec = "H264"
r.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
r.ffmpeg.ffmpeg_preset = "GOOD"
try:
    scene.view_settings.view_transform = "Standard"
except TypeError:
    pass
stem = os.path.splitext(OUT)[0]
r.filepath = stem + "_"
r.use_file_extension = True
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(animation=True)
made = sorted(glob.glob(stem + "_*.mp4"), key=os.path.getmtime)
if made:
    if os.path.exists(OUT):
        os.replace(made[-1], OUT)
    else:
        os.rename(made[-1], OUT)
    print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB", len(files), "frames")
else:
    print("no video written; files:", os.listdir(os.path.dirname(OUT)))
