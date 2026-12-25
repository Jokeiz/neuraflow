"""The winning wing in 3D CFD, coloured by the pressure our finest grid gave on it (26 December 2026).

    python scripts/wing3d_status.py winner_fine --fetch      (in NeuraFlow_Studio, once: the wing's surface)
    python 7_Code/render3d/render_wing_cfd_surface.py        (needs pyvista)

The solver ran half the wing with a mirror plane at the root; the other half is drawn by reflection. Writes
5_Figures/Wings3D/cfd3d/winner_fine_pressure.png (_plain.png without the colour bar, and _light.png for the report and the slides).
"""
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "NeuraFlow_Studio" / ".runlogs" / "wing3d_winner_fine" / "wing.vtp"
OUT = ROOT / "5_Figures" / "Wings3D" / "cfd3d"
SPEED = 51.0
CP = LinearSegmentedColormap.from_list("cp", [(0.0, "#e8fbff"), (0.18, "#6fdcff"), (0.4, "#2a8fd0"), (0.58, "#2a5f9a"),
                                              (0.68, "#5b6472"), (0.76, "#9a6a55"), (0.88, "#d0602a"), (1.0, "#ffd58a")])


def wing():
    half = pv.read(SRC).cell_data_to_point_data()
    half["cp"] = np.asarray(half["p"]) / (0.5 * SPEED ** 2)
    other = half.reflect((0, 1, 0), point=(0, 0, 0))
    return half, other


def colour_bar(img, text, x=220, y=940, w=880, h=40):
    """The legend, drawn here because the one of VTK sets its title on top of the numbers."""
    def font(size):
        for f in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
            if Path(f).exists():
                return ImageFont.truetype(f, size)
        return ImageFont.load_default()
    d = ImageDraw.Draw(img)
    for i in range(w):
        d.line([(x + i, y), (x + i, y + h)], fill=tuple(round(255 * c) for c in CP(i / (w - 1))[:3]))
    d.rectangle([x, y, x + w, y + h], outline=text)
    d.text((x, y - 22), "Pressure coefficient", font=font(42), fill=text, anchor="ls")
    for k in range(5):
        v, px = -1.2 + 0.5 * k, x + w * k / 4
        d.line([(px, y + h), (px, y + h + 10)], fill=text, width=2)
        d.text((px, y + h + 18), f"{v:.1f}".replace("-", "\u2212"), font=font(38), fill=text, anchor="mt")


def shot(name: str, light: bool, bar: bool = True, size=(2400, 1100)):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("white" if light else "#14123a")
    text = "#1e2235" if light else "white"
    halves = wing()
    for m in halves:
        p.add_mesh(m, scalars="cp", cmap=CP, clim=(-1.2, 0.8), smooth_shading=True, specular=0.25, specular_power=18,
                   ambient=0.32, diffuse=0.75, show_scalar_bar=False)
    p.add_light(pv.Light(position=(-14, -8, 18), focal_point=(0, 0, 0), intensity=0.85))
    p.add_light(pv.Light(position=(-10, 14, 6), focal_point=(0, 0, 0), intensity=0.35))
    p.add_light(pv.Light(position=(16, 0, 10), focal_point=(0, 0, 0), intensity=0.25))
    p.camera_position = [(-9.4, -7.6, 6.6), (0.3, -0.3, -0.15), (0, 0, 1)]
    p.camera.view_angle = 24
    p.enable_anti_aliasing("ssaa")
    OUT.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.asarray(p.screenshot(None, return_img=True))[:, :, :3])
    p.close()
    if bar:
        colour_bar(img, text)
    img.save(OUT / name)
    print("wrote", OUT / name)


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    shot("winner_fine_pressure.png", light=False)
    shot("winner_fine_pressure_plain.png", light=False, bar=False)
    shot("winner_fine_pressure_light.png", light=True)
