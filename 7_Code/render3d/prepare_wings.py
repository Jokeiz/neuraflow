"""Prepare the 3D wing scenes from the Studio's flow fields (web/studio/data/fields.js): the five designs
verified with OpenFOAM, each with the CFD field and the field model's (v2) field.

For every design this writes 7_Code/render3d/work/wing_<k>.json and field images:
  * the section, rotated so that the free stream is along +x (the wing is pitched up by the incidence),
    with the surface pressure coefficient from CFD and from the model;
  * streamlines of the 2D velocity field from CFD and from the model (RK4 through the gridded field),
    with the speed along each line;
  * colour mapped images of the pressure coefficient and of the speed for CFD and the model, with the
    inside of the section transparent, to lay on the root plane of the wing.

    python 7_Code/render3d/prepare_wings.py
"""
import base64
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIELDS = os.path.join(ROOT, "NeuraFlow_Studio", "web", "studio", "data", "fields.js")
WORK = os.path.join(HERE, "work")
SOURCES = {"cfd": "cfd", "ai": "ft-wall-e100:last"}

# the Studio's pressure coefficient map, extended a little for print
CP_STOPS = [(-3.2, "#f2fdff"), (-2.2, "#7fe9ff"), (-1.3, "#2a9fd6"), (-0.6, "#16466e"), (-0.15, "#0f1b2a"),
            (0.0, "#0c121b"), (0.2, "#2b1a14"), (0.5, "#8a3b1c"), (0.8, "#e07b2e"), (1.0, "#ffd58a")]
SPEED_STOPS = [(0.0, "#05070b"), (0.35, "#0f2a36"), (0.7, "#156b6f"), (0.95, "#2fc5b0"), (1.15, "#8ff5e4"),
               (1.5, "#ffffff")]


def hexrgb(h):
    return [int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]


def colormap(stops):
    xs = np.array([s[0] for s in stops])
    cs = np.array([hexrgb(s[1]) for s in stops])

    def f(v):
        v = np.clip(np.asarray(v, float), xs[0], xs[-1])
        return np.stack([np.interp(v, xs, cs[:, k]) for k in range(3)], -1)
    return f


ERR_STOPS = [(0.0, "#121a26"), (0.075, "#3b1f5e"), (0.15, "#9d3c8c"), (0.225, "#f07a52"), (0.3, "#ffe08a")]
CP_MAP, SPEED_MAP, ERR_MAP = colormap(CP_STOPS), colormap(SPEED_STOPS), colormap(ERR_STOPS)


def decode_field(b64, lo, hi):
    b = np.frombuffer(base64.b64decode(b64), np.uint8).astype(np.float32)
    out = lo + (b - 1) / 254.0 * (hi - lo)
    out[b == 0] = np.nan
    return out


def decode_mask(b64, n):
    b = np.frombuffer(base64.b64decode(b64), np.uint8)
    return np.unpackbits(b)[:n].astype(bool)


def load_cases():
    s = open(FIELDS, encoding="utf-8").read()
    i = s.index("[")
    cases, _ = json.JSONDecoder().raw_decode(s[i:])
    return cases


def bilinear(F, gx, gy):
    """F (h, w); gx, gy fractional grid coordinates."""
    h, w = F.shape
    x0 = np.clip(np.floor(gx).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(gy).astype(int), 0, h - 2)
    tx, ty = gx - x0, gy - y0
    return (F[y0, x0] * (1 - tx) * (1 - ty) + F[y0, x0 + 1] * tx * (1 - ty)
            + F[y0 + 1, x0] * (1 - tx) * ty + F[y0 + 1, x0 + 1] * tx * ty)


def streamlines(U, V, inside, g, seeds, step=0.004, n_max=700):
    """RK4 through the gridded velocity (normalised by the free stream). Lines stop at the domain edge,
    inside the section, or where the field is undefined."""
    w, h = g["w"], g["h"]
    sx, sy = (w - 1) / (g["x1"] - g["x0"]), (h - 1) / (g["y1"] - g["y0"])
    U0, V0 = np.nan_to_num(U), np.nan_to_num(V)
    bad = inside | np.isnan(U) | np.isnan(V)

    def vel(P):
        """P (n, 2) physical points -> velocities (n, 2) and a validity mask.
        Grid rows run from the top (y1) down, as in an image."""
        gx, gy = (P[:, 0] - g["x0"]) * sx, (g["y1"] - P[:, 1]) * sy
        ok = (gx >= 0) & (gx < w - 1) & (gy >= 0) & (gy < h - 1)
        gxc, gyc = np.clip(gx, 0, w - 1.001), np.clip(gy, 0, h - 1.001)
        ok &= ~bad[np.rint(gyc).astype(int), np.rint(gxc).astype(int)]
        return np.stack([bilinear(U0, gxc, gyc), bilinear(V0, gxc, gyc)], -1), ok

    def unit(d):
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)

    P = np.array(seeds, float)
    n = len(P)
    alive = np.ones(n, bool)
    track = [P.copy()]
    speed = [np.full(n, np.nan)]
    for _ in range(n_max):
        k1, o1 = vel(P)
        k2, o2 = vel(P + 0.5 * step * unit(k1))
        k3, o3 = vel(P + 0.5 * step * unit(k2))
        k4, o4 = vel(P + step * unit(k3))
        d = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        sp = np.linalg.norm(d, axis=1)
        alive &= o1 & o2 & o3 & o4 & (sp > 1e-4)
        if not alive.any():
            break
        P = np.where(alive[:, None], P + step * unit(d), P)      # constant arc length steps
        track.append(np.where(alive[:, None], P, np.nan))
        speed.append(np.where(alive, sp, np.nan))
    T, S = np.stack(track, 1), np.stack(speed, 1)                # (n, steps, 2), (n, steps)
    lines = []
    for i in range(n):
        keep = ~np.isnan(T[i, :, 0])
        pts, spd = T[i, keep], S[i, keep]
        if len(pts) > 20:
            spd[0] = spd[1]
            lines.append((pts, spd))
    return lines


def rotate(x, y, ang_deg):
    a = math.radians(ang_deg)
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


def field_image(F, inside, cmap, scale=3):
    rgb = cmap(np.nan_to_num(F, nan=0.0))
    alpha = (~inside & ~np.isnan(F)).astype(float)
    img = np.concatenate([rgb, alpha[..., None]], -1)
    im = Image.fromarray((img * 255).astype(np.uint8), "RGBA")   # grid row 0 is already the top (y1)
    return im.resize((F.shape[1] * scale, F.shape[0] * scale), Image.BICUBIC)


def main():
    os.makedirs(WORK, exist_ok=True)
    cases = load_cases()
    index = []
    for k, c in enumerate(cases):
        g, r = c["grid"], c["ranges"]
        n = g["w"] * g["h"]
        inside = decode_mask(c["mask"], n).reshape(g["h"], g["w"])
        aoa = float(c["aoa"])
        out = dict(name=c["name"], study=c["study"], digits=c["digits"], aoa=aoa, u_inf=c["u_inf"], grid=g,
                   rotation_deg=-aoa)
        # the section, rotated so the free stream runs along +x (the field grid has the flow at the incidence)
        sx, sy = np.array(c["surface_x"]), np.array(c["surface_y"])
        rx, ry = rotate(sx - 0.25, sy, -aoa)
        out["surface"] = dict(x=rx.round(6).tolist(), y=ry.round(6).tolist())
        seeds = [(-0.33, y) for y in np.linspace(-0.40, 0.40, 46)]
        for key, src in SOURCES.items():
            f = c["fields"][src]
            U = decode_field(f["u"], *r["u"]).reshape(g["h"], g["w"])
            V = decode_field(f["v"], *r["v"]).reshape(g["h"], g["w"])
            CP = decode_field(f["cp"], *r["cp"]).reshape(g["h"], g["w"])
            out["surface"]["cp_" + key] = [round(float(v), 4) for v in f["surface_cp"]]
            # the free stream in the field grid is at the incidence; seed upstream along that direction
            lines = streamlines(U, V, inside, g, seeds)
            sl = []
            for pts, spd in lines:
                lx, ly = rotate(pts[:, 0] - 0.25, pts[:, 1], -aoa)
                sl.append(dict(x=lx.round(5).tolist(), y=ly.round(5).tolist(), s=spd.round(4).tolist()))
            out["streamlines_" + key] = sl
            speed = np.hypot(U, V)
            for name, F, cmap in (("cp", CP, CP_MAP), ("speed", speed, SPEED_MAP)):
                im = field_image(F, inside, cmap)
                path = os.path.join(WORK, f"wing_{k}_{key}_{name}.png")
                im.save(path)
                out[f"img_{key}_{name}"] = os.path.basename(path)
            out[f"cl_hint_{key}"] = None
        # difference of the model's pressure field from CFD, for the error scenes
        f_c, f_a = c["fields"][SOURCES["cfd"]], c["fields"][SOURCES["ai"]]
        dcp = np.abs(decode_field(f_a["cp"], *r["cp"]) - decode_field(f_c["cp"], *r["cp"])).reshape(g["h"], g["w"])
        im = field_image(dcp, inside, ERR_MAP)
        im.save(os.path.join(WORK, f"wing_{k}_err_cp.png"))
        out["img_err_cp"] = f"wing_{k}_err_cp.png"
        out["img_err_speed"] = f"wing_{k}_err_cp.png"
        out["streamlines_err"] = out["streamlines_cfd"]
        # the image covers the field grid; its corners after the rotation, for placing the plane in Blender
        corners = [(g["x0"], g["y0"]), (g["x1"], g["y0"]), (g["x1"], g["y1"]), (g["x0"], g["y1"])]
        out["plane_corners"] = [list(map(float, rotate(x - 0.25, y, -aoa))) for x, y in corners]
        diff = np.array(out["surface"]["cp_ai"]) - np.array(out["surface"]["cp_cfd"])
        out["surface_cp_mae"] = float(np.abs(diff).mean())
        path = os.path.join(WORK, f"wing_{k}.json")
        json.dump(out, open(path, "w"))
        index.append(dict(k=k, name=c["name"], study=c["study"], aoa=aoa, n_lines=len(out["streamlines_cfd"]),
                          surface_cp_mae=round(out["surface_cp_mae"], 4)))
        print(index[-1])
    json.dump(index, open(os.path.join(WORK, "wings_index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
