"""Turn the NeuraFlow architecture (draw_architecture_final.py) into Canva edit operations, so the
figure can be rebuilt in Canva as editable shapes and text.

Every block becomes its own shape; connectors of one style are merged into one shape each (one path
with many subpaths), arrowheads likewise; texts are added and then formatted. Canva has no dashed
strokes, so dashed lines and planned outlines are drawn as dash segments.

    python 7_Code/app/architecture_canva.py <page_id>

Writes canva_ops_shapes.json and canva_ops_texts.json (add_text) into 5_Figures/Architecture/canva/,
and canva_texts.json, the formatting to apply once Canva has returned the new text elements.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import draw_architecture_final as A  # noqa: E402

S = 1920 / A.W           # Canva presentation page, 1920 x 1080
TEXT_PX = {"title": 16, "body": 13, "math": 15, "note": 12}


def r1(v):
    return round(v, 1)


def fmt(points):
    return " ".join(f"{r1(x)},{r1(y)}" for x, y in points)


def dashes(points, dash=11.0, gap=7.0):
    """Polyline -> 'M a L b' dash segments."""
    out, on, left = [], True, dash
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while t < seg - 1e-6:
            step = min(left, seg - t)
            if on:
                a = (x0 + (x1 - x0) * t / seg, y0 + (y1 - y0) * t / seg)
                b = (x0 + (x1 - x0) * (t + step) / seg, y0 + (y1 - y0) * (t + step) / seg)
                out.append(f"M{round(a[0])},{round(a[1])} L{round(b[0])},{round(b[1])}")
            t += step
            left -= step
            if left <= 1e-6:
                on = not on
                left = dash if on else gap
    return " ".join(out)


def rrect_points(x, y, w, h, r, n=6):
    pts = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pts.append(pts[0])
    return pts


def rrect_path(w, h, r):
    return (f"M{r},0 H{r1(w - r)} A{r},{r} 0 0 1 {r1(w)},{r} V{r1(h - r)} A{r},{r} 0 0 1 {r1(w - r)},{r1(h)} "
            f"H{r} A{r},{r} 0 0 1 0,{r1(h - r)} V{r} A{r},{r} 0 0 1 {r},0 Z")


class CanvaFig(A.Fig):
    """Same drawing calls as Fig; records Canva primitives as well as the SVG."""

    def __init__(self, pal):
        super().__init__(pal)
        self.cv_stage, self.cv_blocks, self.cv_texts = [], [], []
        self.lines = {}        # style -> list of subpaths (absolute coordinates)
        self.heads = {}        # colour -> list of triangles
        self.label_bgs = []
        self._box_w = None

    # ------------------------------------------------------------------ recording helpers
    def shape(self, bucket, x, y, w, h, path, fill=None, stroke=None, sw=2.6):
        bucket.append({"x": x, "y": y, "w": max(w, 1), "h": max(h, 1), "path": path, "fill": fill,
                       "stroke": stroke, "sw": sw})

    def ctext(self, text, top, left, width, size, bold=False, italic=False, color="#1F2937", align="center",
              lh=1.25):
        self.cv_texts.append({"text": text, "top": top, "left": left, "width": width, "size": size, "bold": bold,
                              "italic": italic, "color": color, "align": align, "lh": lh})

    @staticmethod
    def plain(t):
        """Canva text has no sub or superscripts: x_i -> xi, f_θ -> fθ, q̂_{0.9} -> q̂(0.9)."""
        import re
        t = re.sub(r"_\{([^}]*)\}", lambda m: ("(" + m.group(1) + ")") if "." in m.group(1) else m.group(1), t)
        t = re.sub(r"\^\{([^}]*)\}", r"^\1", t)
        return re.sub(r"_(.)", r"\1", t)

    # ------------------------------------------------------------------ overrides
    def text(self, cx, cy, lines, layer="shapes", anchor="middle"):
        super().text(cx, cy, lines, layer, anchor)
        if not lines:
            return
        total = sum(A.LEAD[s] for s, _ in lines)
        top = cy - total / 2
        width = self._box_w or 300
        groups = []
        for style, t in lines:
            if groups and groups[-1][0] == style and style == "body":
                groups[-1][1].append(t)
            else:
                groups.append((style, [t]))
        for style, ts in groups:
            colour = {"title": self.p["ink"], "math": self.p["ink"], "note": self.p["faint"]}.get(style, self.p["body"])
            self.ctext("\n".join(self.plain(t) for t in ts), top, cx - width / 2, width, TEXT_PX[style],
                       bold=style == "title", italic=style in ("math", "note"), color=colour,
                       lh=A.LEAD[style] / A.SIZE[style])
            top += A.LEAD[style] * len(ts)

    def block(self, kind, x, y, w, h, lines, planned=False, ty=0):
        fill, stroke = self.p[{"proc": "process"}.get(kind, kind)]
        sw = 0 if planned else 2.6
        if kind in ("proc", "cfd"):
            self.shape(self.cv_blocks, x, y, w, h, rrect_path(w, h, 10), fill, stroke, sw)
            outline = rrect_points(x, y, w, h, 10)
            self._box_w = w - 24
        elif kind == "model":
            self.shape(self.cv_blocks, x, y, w, h, rrect_path(w, h, 24), fill, stroke, sw)
            if not planned:
                self.shape(self.cv_blocks, x + 6, y + 6, w - 12, h - 12, rrect_path(w - 12, h - 12, 19), None, stroke,
                           1.2)
            outline = rrect_points(x, y, w, h, 24)
            self._box_w = w - 24
        elif kind == "data":
            ry = 18
            self.shape(self.cv_blocks, x, y, w, h, f"M0,{ry} A{r1(w / 2)},{ry} 0 0 1 {r1(w)},{ry} V{r1(h - ry)} "
                       f"A{r1(w / 2)},{ry} 0 0 1 0,{r1(h - ry)} Z M0,{ry} A{r1(w / 2)},{ry} 0 0 0 {r1(w)},{ry}",
                       fill, stroke, sw)
            outline = [(x, y + ry), (x + w, y + ry), (x + w, y + h - ry), (x, y + h - ry), (x, y + ry)]
            self._box_w = w - 24
        elif kind == "decision":
            self.shape(self.cv_blocks, x, y, w, h, f"M{r1(w / 2)},0 L{r1(w)},{r1(h / 2)} L{r1(w / 2)},{r1(h)} "
                       f"L0,{r1(h / 2)} Z", fill, stroke, sw)
            outline = [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2), (x + w / 2, y)]
            self._box_w = w * 0.62
        elif kind == "io":
            k = 26
            self.shape(self.cv_blocks, x, y, w, h, f"M{k},0 L{r1(w)},0 L{r1(w - k)},{r1(h)} L0,{r1(h)} Z", fill,
                       stroke, sw)
            outline = [(x + k, y), (x + w, y), (x + w - k, y + h), (x, y + h), (x + k, y)]
            self._box_w = w - 2 * k - 12
        elif kind == "doc":
            wv = 16
            self.shape(self.cv_blocks, x, y, w, h + 8, f"M0,0 H{r1(w)} V{r1(h - wv)} C{r1(w * 0.72)},{r1(h - 2.6 * wv)} "
                       f"{r1(w * 0.28)},{r1(h + 0.6 * wv)} 0,{r1(h - wv)} Z", fill, stroke, sw)
            outline = [(x, y), (x + w, y), (x + w, y + h - wv), (x, y + h - wv), (x, y)]
            self._box_w = w - 24
        elif kind == "ui":
            r = h * 0.28
            self.shape(self.cv_blocks, x, y, w, h, f"M0,{r1(h / 2)} L{r1(r * 0.9)},0 H{r1(w - r)} A{r1(r)},{r1(h / 2)} "
                       f"0 0 1 {r1(w - r)},{r1(h)} H{r1(r * 0.9)} Z", fill, stroke, sw)
            pts = [(x, y + h / 2), (x + r * 0.9, y), (x + w - r, y)]
            for i in range(1, 13):
                a = math.radians(-90 + 180 * i / 12)
                pts.append((x + w - r + r * math.cos(a), y + h / 2 + h / 2 * math.sin(a)))
            pts += [(x + r * 0.9, y + h), (x, y + h / 2)]
            outline = pts
            self._box_w = w - 2 * r
        else:
            outline = None
        if planned and outline:
            self.lines.setdefault(("planned_outline", stroke), []).append(dashes(outline))
        out = super().block(kind, x, y, w, h, lines, planned, ty)
        self._box_w = None
        return out

    def actor(self, cx, top, label):
        c = self.p["ink"]
        self.shape(self.cv_blocks, cx - 28, top, 56, 118,
                   "M28,0 A16,16 0 1 1 27.9,0 Z M28,32 V80 M0,50 H56 M28,80 L6,116 M28,80 L50,116", None, c, 2.6)
        self._box_w = 160
        out = super().actor(cx, top, label)
        self._box_w = None
        return out

    def stage(self, n, title, x, y, w, h, note=None, note_x=None, note_anchor="middle", tag=None):
        super().stage(n, title, x, y, w, h, note, note_x, note_anchor, tag)
        p = self.p
        self.shape(self.cv_stage, x, y, w, h, rrect_path(w, h, 18), p["stage_fill"], p["stage_stroke"], 2)
        self.shape(self.cv_stage, x + 14, y + 16, 40, 40, "M20,0 A20,20 0 1 1 19.9,0 Z", p["badge"], None, 0)
        self.ctext(str(n), y + 21, x + 14, 40, 14, bold=True, color="#FFFFFF")
        self.ctext(title, y + 18, x + 66, w - 66 - 110, 17, bold=True, color=p["ink"], align="start")
        if tag:
            tw = 0.6 * 14 * len(tag) + 18
            self.shape(self.cv_stage, x + w - tw - 12, y + 21, tw, 27, rrect_path(tw, 27, 13.5), None, p["faint"], 1.6)
            self.ctext(tag.upper(), y + 24, x + w - tw - 12, tw, 9, bold=True, color=p["faint"])
        if note:
            nx = note_x if note_x is not None else (x + w / 2 if note_anchor == "middle" else x + 24)
            width = 0.55 * 19 * len(note) + 30
            left = nx - width / 2 if note_anchor == "middle" else nx
            self.ctext(note, y + h - 40, left, width, 12, italic=True, color=p["faint"],
                       align="center" if note_anchor == "middle" else "start")

    def path(self, pts, kind="flow", arrow=True, dashed=False, start_arrow=False, width=2.6):
        super().path(pts, kind, arrow, dashed, start_arrow, width)
        c = self.p[kind]
        key = (kind + ("_dash" if dashed else ""), c)
        self.lines.setdefault(key, []).append(dashes(pts, 18, 11) if dashed else "M" + " L".join(
            f"{r1(x)},{r1(y)}" for x, y in pts))
        for (a, b) in ([(pts[-2], pts[-1])] if arrow else []) + ([(pts[1], pts[0])] if start_arrow else []):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy) or 1
            ux, uy = dx / L, dy / L
            tip = (b[0], b[1])
            base = (b[0] - ux * 15, b[1] - uy * 15)
            p1 = (base[0] - uy * 6.5, base[1] + ux * 6.5)
            p2 = (base[0] + uy * 6.5, base[1] - ux * 6.5)
            self.heads.setdefault(c, []).append((tip, p1, p2))

    def label(self, x, y, txt, kind="flow", anchor="middle"):
        super().label(x, y, txt, kind, anchor)
        c = self.p[kind] if kind in ("loop", "verify") else self.p["body"]
        wpx = 0.52 * 19 * len(txt) + 16
        x0 = x - wpx / 2 if anchor == "middle" else (x - 8 if anchor == "start" else x - wpx + 8)
        self.label_bgs.append((x0, y - 17, wpx, 26))
        self.ctext(txt, y - 16, x0 - 6, wpx + 12, 12, italic=True, color=c, align="center")


def build_ops(page_id):
    original = A.Fig
    A.Fig = CanvaFig            # build() makes its figure with the module's Fig
    try:
        f = A.build(A.COLOUR)
    finally:
        A.Fig = original
    p = A.COLOUR

    # extra items drawn with raw() in build(): title lines, gate criteria box, legend frame and labels
    f.ctext("NeuraFlow: system architecture", 40, 48, 1300, 32, bold=True, color=p["ink"], align="start")
    f.ctext("AI accelerated aerodynamic design with CFD verification. Offline learning (stages 1 and 2), online "
            "design loop (3 to 5), learning loop (6) and delivery (7).", 104, 48, 1900, 15, color=p["body"],
            align="start")
    f.ctext("NeuraFlow Studio, November 2026", 66, 2252, 700, 15, bold=True, color=p["ink"], align="end")
    f.ctext("Measured values from our runs. Dashed outlines are planned for 20 November 2026.", 104, 1852, 1100, 13,
            italic=True, color=p["faint"], align="end")
    f.shape(f.cv_stage, 506, 1018, 300, 196, rrect_path(300, 196, 10), "#FFFFFF", None, 0)
    f.lines.setdefault(("gate_box", p["decision"][1]), []).append(dashes(rrect_points(506, 1018, 300, 196, 10), 4, 4))
    f.shape(f.cv_stage, 48, 1530, 2904, 120, rrect_path(2904, 120, 14), "#FFFFFF", p["stage_stroke"], 2)
    f.ctext("Legend", 1548, 72, 200, 14, bold=True, color=p["ink"], align="start")
    names = ["Process", "Learned model", "Data store", "Decision", "Input or output", "Report", "User interface",
             "Planned", "Data flow", "Learning loop", "Verification flow"]
    x = 72
    for name in names[:8]:
        f.ctext(name, 1530 + 66, x + 86, 0.6 * 20 * len(name) + 20, 13, color=p["body"], align="start")
        x += 86 + 0.53 * 20 * len(name) + 46
    for name in names[8:]:
        f.ctext(name, 1530 + 66, x + 84, 0.6 * 20 * len(name) + 20, 13, color=p["body"], align="start")
        x += 84 + 0.53 * 20 * len(name) + 46

    def op_shape(sh):
        o = {"type": "insert_shape", "page_id": page_id, "top": r1(sh["y"] * S), "left": r1(sh["x"] * S),
             "width": r1(sh["w"] * S), "height": r1(sh["h"] * S), "path": sh["path"], "view_box_width": r1(sh["w"]),
             "view_box_height": r1(sh["h"])}
        if sh["fill"]:
            o["color"] = sh["fill"].upper()
        if sh["stroke"] and sh["sw"]:
            o["stroke_color"] = sh["stroke"].upper()
            o["stroke_weight"] = r1(sh["sw"] * S)
        return o

    def bbox_shape(paths, stroke, sw, fill=None):
        import re
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", " ".join(paths))]
        xs, ys = nums[0::2], nums[1::2]
        x0, y0, x1, y1 = min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4

        def shift(m):
            return f"{r1(float(m.group(1)) - x0)},{r1(float(m.group(2)) - y0)}"
        d = re.sub(r"(-?\d+\.?\d*),(-?\d+\.?\d*)", shift, " ".join(paths))
        return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "path": d, "fill": fill, "stroke": stroke, "sw": sw}

    shapes = list(f.cv_stage)
    for (kind, colour), paths in f.lines.items():
        sw = 1.6 if kind in ("gate_box",) else 2.6
        shapes.append(bbox_shape(paths, colour, sw))
    shapes += f.cv_blocks
    if f.label_bgs:
        shapes.append(bbox_shape([f"M{r1(x)},{r1(y)} L{r1(x + w)},{r1(y)} L{r1(x + w)},{r1(y + h)} L{r1(x)},{r1(y + h)} Z"
                                  for x, y, w, h in f.label_bgs], None, 0, fill="#FFFFFF"))
    for colour, tris in f.heads.items():
        shapes.append(bbox_shape([f"M{fmt([a])} L{fmt([b])} L{fmt([c])} Z" for a, b, c in tris], None, 0, fill=colour))
    ops_shapes = [op_shape(s) for s in shapes]
    ops_texts = [{"type": "add_text", "page_id": page_id, "text": t["text"], "top": r1(t["top"] * S),
                  "left": r1(t["left"] * S), "width": r1(max(t["width"], 20) * S)} for t in f.cv_texts]
    return ops_shapes, ops_texts, f.cv_texts


def main():
    page = sys.argv[1] if len(sys.argv) > 1 else "PAGE"
    ops_shapes, ops_texts, texts = build_ops(page)
    out = os.path.join(A.OUT, "canva")
    os.makedirs(out, exist_ok=True)
    json.dump(ops_shapes, open(os.path.join(out, "canva_ops_shapes.json"), "w"), ensure_ascii=False)
    json.dump(ops_texts, open(os.path.join(out, "canva_ops_texts.json"), "w"), ensure_ascii=False)
    json.dump(texts, open(os.path.join(out, "canva_texts.json"), "w"), ensure_ascii=False)
    print(len(ops_shapes), "shapes,", len(ops_texts), "texts;",
          sum(len(json.dumps(o, ensure_ascii=False)) for o in ops_shapes) // 1000, "KB of shape ops")


if __name__ == "__main__":
    main()
