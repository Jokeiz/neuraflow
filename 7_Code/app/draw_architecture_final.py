"""NeuraFlow final system architecture, November 2026: every stage of the system with standard
diagram shapes, formal notation and a legend.

Stages
  1 Data foundation          ground truth CFD datasets (data stores)
  2 Surrogate learning       preprocessing, GPU training, learned models, promotion gates, registry
  3 Calibrated screening     candidate design, geometry and mesh, surrogate inference, conformal bounds
  4 Design optimisation      optimiser, requirement check at the pessimistic bound, diverse shortlist
  5 CFD verification         OpenFOAM, convergence and bound check, verified recommendation
  6 Learning loop            verified cases appended, models refitted and fine tuned through the gates
  7 Delivery and visualisation   engineer, design brief, API, database, apps and renders

Shapes follow flowchart conventions: process = rectangle, learned model = rounded double border,
data store = cylinder, decision = diamond, input or output = parallelogram, report = document,
user interface = display, actor = figure. Dashed outlines mark parts planned for 20 November 2026.

Writes 5_Figures/Architecture/neuraflow_architecture.svg (colour) and _grey.svg (greyscale for the
documents); render them with 7_Code/app/render_svg.mjs.

Run:  python 7_Code/app/draw_architecture_final.py
"""
from __future__ import annotations

import base64
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def project_root(start):
    d = start
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "5_Figures")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(start))


ROOT = project_root(HERE)
OUT = os.path.join(ROOT, "5_Figures", "Architecture")
FONT = os.path.join(ROOT, "NeuraFlow_Studio", "web", "design", "fonts", "Inter-latin-var.woff2")

W, H = 3000, 1688
SANS = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
MATH = "'Cambria Math', 'STIX Two Math', 'Times New Roman', serif"

COLOUR = {
    "ink": "#1F2937", "body": "#475569", "faint": "#64748B",
    "process": ("#FFFFFF", "#475569"), "model": ("#EAF6EF", "#2E7D4F"), "data": ("#EAF2FB", "#2563A8"),
    "decision": ("#FFF6E5", "#B7791F"), "cfd": ("#FFF1E8", "#C2410C"), "ui": ("#F1ECFB", "#6D4FC2"),
    "io": ("#F8FAFC", "#475569"), "doc": ("#FFFFFF", "#C2410C"),
    "stage_fill": "#F8FAFC", "stage_stroke": "#D5DCE6", "badge": "#1F2937",
    "flow": "#334155", "loop": "#2E7D4F", "verify": "#C2410C", "planned": "#64748B",
}
GREY = {
    "ink": "#111111", "body": "#333333", "faint": "#555555",
    "process": ("#FFFFFF", "#333333"), "model": ("#EFEFEF", "#111111"), "data": ("#F5F5F5", "#333333"),
    "decision": ("#FFFFFF", "#333333"), "cfd": ("#F5F5F5", "#111111"), "ui": ("#FAFAFA", "#333333"),
    "io": ("#FFFFFF", "#333333"), "doc": ("#FFFFFF", "#333333"),
    "stage_fill": "#FAFAFA", "stage_stroke": "#BBBBBB", "badge": "#111111",
    "flow": "#222222", "loop": "#444444", "verify": "#111111", "planned": "#555555",
}

SIZE = {"title": 25, "body": 21, "math": 23, "note": 19}
LEAD = {"title": 32, "body": 27, "math": 30, "note": 24}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rich(s: str) -> str:
    """x_i, x_{ab} subscripts and x^{ab} superscripts as tspans."""
    out, i = [], 0
    for m in re.finditer(r"([_^])(\{[^}]*\}|.)", s):
        out.append(esc(s[i:m.start()]))
        txt = m.group(2)[1:-1] if m.group(2).startswith("{") else m.group(2)
        shift, size = ("-22%", "70%") if m.group(1) == "_" else ("38%", "70%")
        out.append(f'<tspan baseline-shift="{shift}" font-size="{size}">{esc(txt)}</tspan>')
        i = m.end()
    out.append(esc(s[i:]))
    return "".join(out)


class Fig:
    def __init__(self, pal):
        self.p = pal
        self.layers = {"stage": [], "lines": [], "shapes": [], "labels": []}

    # ---------------------------------------------------------------- text
    def text(self, cx, cy, lines, layer="shapes", anchor="middle"):
        """lines: [(style, text)], vertically centred on cy."""
        total = sum(LEAD[s] for s, _ in lines)
        y = cy - total / 2
        for style, t in lines:
            y += LEAD[style]
            base = y - (LEAD[style] - SIZE[style]) / 2 - 3
            if style == "title":
                attr = f'font-family="{SANS}" font-weight="700" fill="{self.p["ink"]}"'
            elif style == "math":
                attr = f'font-family="{MATH}" font-style="italic" fill="{self.p["ink"]}"'
            elif style == "note":
                attr = f'font-family="{SANS}" font-style="italic" fill="{self.p["faint"]}"'
            else:
                attr = f'font-family="{SANS}" fill="{self.p["body"]}"'
            self.layers[layer].append(f'<text x="{cx:.1f}" y="{base:.1f}" font-size="{SIZE[style]}" '
                                      f'text-anchor="{anchor}" {attr}>{rich(t)}</text>')

    def raw(self, layer, s):
        self.layers[layer].append(s)

    # ---------------------------------------------------------------- shapes
    def _style(self, kind, planned):
        fill, stroke = self.p[kind]
        dash = ' stroke-dasharray="11 7"' if planned else ""
        return f'fill="{fill}" stroke="{stroke}" stroke-width="2.6"{dash}'

    def block(self, kind, x, y, w, h, lines, planned=False, ty=0):
        st = self._style({"proc": "process"}.get(kind, kind), planned)
        s = self.layers["shapes"]
        if kind in ("proc", "cfd"):
            s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" {st}/>')
        elif kind == "model":
            s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="24" {st}/>')
            inner = self.p["model"][1]
            dash = ' stroke-dasharray="11 7"' if planned else ""
            s.append(f'<rect x="{x + 6}" y="{y + 6}" width="{w - 12}" height="{h - 12}" rx="19" fill="none" '
                     f'stroke="{inner}" stroke-width="1.2" opacity="0.7"{dash}/>')
        elif kind == "data":
            ry = 18
            s.append(f'<path d="M{x},{y + ry} A{w / 2},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} '
                     f'A{w / 2},{ry} 0 0 1 {x},{y + h - ry} Z" {st}/>')
            s.append(f'<path d="M{x},{y + ry} A{w / 2},{ry} 0 0 0 {x + w},{y + ry}" fill="none" '
                     f'stroke="{self.p["data"][1]}" stroke-width="2.6"/>')
            ty += ry * 0.6
        elif kind == "decision":
            cx, cy = x + w / 2, y + h / 2
            s.append(f'<polygon points="{cx},{y} {x + w},{cy} {cx},{y + h} {x},{cy}" {st}/>')
        elif kind == "io":
            k = 26
            s.append(f'<polygon points="{x + k},{y} {x + w},{y} {x + w - k},{y + h} {x},{y + h}" {st}/>')
        elif kind == "doc":
            wv = 16
            s.append(f'<path d="M{x},{y} H{x + w} V{y + h - wv} C{x + w * 0.72},{y + h - 2.6 * wv} '
                     f'{x + w * 0.28},{y + h + 0.6 * wv} {x},{y + h - wv} Z" {st}/>')
            ty -= wv * 0.4
        elif kind == "ui":
            r = h * 0.28
            s.append(f'<path d="M{x},{y + h / 2} L{x + r * 0.9},{y} H{x + w - r} A{r},{h / 2} 0 0 1 {x + w - r},'
                     f'{y + h} H{x + r * 0.9} Z" {st}/>')
        self.text(x + w / 2, y + h / 2 + ty, lines)
        return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y), "b": (x + w / 2, y + h),
                "x": x, "y": y, "w": w, "h": h, "cx": x + w / 2, "cy": y + h / 2}

    def actor(self, cx, top, label):
        c = self.p["ink"]
        s = self.layers["shapes"]
        s.append(f'<circle cx="{cx}" cy="{top + 16}" r="16" fill="none" stroke="{c}" stroke-width="2.6"/>')
        s.append(f'<path d="M{cx},{top + 32} V{top + 80} M{cx - 28},{top + 50} H{cx + 28} M{cx},{top + 80} '
                 f'L{cx - 22},{top + 116} M{cx},{top + 80} L{cx + 22},{top + 116}" fill="none" stroke="{c}" '
                 f'stroke-width="2.6" stroke-linecap="round"/>')
        self.text(cx, top + 140, [("title", label)])
        return {"r": (cx + 34, top + 60), "cx": cx}

    def stage(self, n, title, x, y, w, h, note=None, note_x=None, note_anchor="middle", tag=None):
        s = self.layers["stage"]
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{self.p["stage_fill"]}" '
                 f'stroke="{self.p["stage_stroke"]}" stroke-width="2"/>')
        s.append(f'<circle cx="{x + 34}" cy="{y + 36}" r="20" fill="{self.p["badge"]}"/>')
        s.append(f'<text x="{x + 34}" y="{y + 44}" font-family="{SANS}" font-weight="700" font-size="22" '
                 f'fill="#FFFFFF" text-anchor="middle">{n}</text>')
        s.append(f'<text x="{x + 66}" y="{y + 46}" font-family="{SANS}" font-weight="700" font-size="27" '
                 f'fill="{self.p["ink"]}">{esc(title)}</text>')
        if tag:
            tw = 0.6 * 14 * len(tag) + 18
            s.append(f'<rect x="{x + w - tw - 12}" y="{y + 21}" width="{tw:.1f}" height="27" rx="13.5" fill="none" '
                     f'stroke="{self.p["faint"]}" stroke-width="1.6"/>')
            s.append(f'<text x="{x + w - tw / 2 - 12:.1f}" y="{y + 39}" font-family="{SANS}" font-weight="600" '
                     f'font-size="14" letter-spacing="1.2" fill="{self.p["faint"]}" text-anchor="middle">'
                     f'{esc(tag.upper())}</text>')
        if note:
            nx = note_x if note_x is not None else (x + w / 2 if note_anchor == "middle" else x + 24)
            s.append(f'<text x="{nx}" y="{y + h - 18}" font-family="{SANS}" font-style="italic" '
                     f'font-size="19" fill="{self.p["faint"]}" text-anchor="{note_anchor}">{esc(note)}</text>')

    # ---------------------------------------------------------------- connectors
    def path(self, pts, kind="flow", arrow=True, dashed=False, start_arrow=False, width=2.6):
        c = self.p[kind]
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="12 8"' if dashed else ""
        me = f' marker-end="url(#a_{kind})"' if arrow else ""
        ms = f' marker-start="url(#s_{kind})"' if start_arrow else ""
        self.layers["lines"].append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{width}" '
                                    f'stroke-linejoin="round"{dash}{me}{ms}/>')

    def label(self, x, y, txt, kind="flow", anchor="middle"):
        c = self.p[kind] if kind in ("loop", "verify") else self.p["body"]
        wpx = 0.52 * 19 * len(txt) + 16
        x0 = x - wpx / 2 if anchor == "middle" else (x - 8 if anchor == "start" else x - wpx + 8)
        self.layers["labels"].append(f'<rect x="{x0:.1f}" y="{y - 17:.1f}" width="{wpx:.1f}" height="26" rx="6" '
                                     f'fill="#FFFFFF" fill-opacity="0.94"/>')
        self.layers["labels"].append(f'<text x="{x:.1f}" y="{y + 2:.1f}" font-family="{SANS}" font-size="19" '
                                     f'font-style="italic" fill="{c}" text-anchor="{anchor}">{esc(txt)}</text>')

    # ---------------------------------------------------------------- output
    def svg(self, font_b64):
        p = self.p
        markers = []
        for k in ("flow", "loop", "verify", "planned"):
            markers.append(f'<marker id="a_{k}" viewBox="0 0 12 12" refX="10.5" refY="6" markerWidth="9" '
                           f'markerHeight="9" orient="auto-start-reverse"><path d="M0,0 L12,6 L0,12 Z" '
                           f'fill="{p[k]}"/></marker>')
            markers.append(f'<marker id="s_{k}" viewBox="0 0 12 12" refX="1.5" refY="6" markerWidth="9" '
                           f'markerHeight="9" orient="auto-start-reverse"><path d="M0,0 L12,6 L0,12 Z" '
                           f'fill="{p[k]}"/></marker>')
        font = (f"@font-face{{font-family:Inter;src:url(data:font/woff2;base64,{font_b64}) format('woff2');"
                f"font-weight:100 900;}}") if font_b64 else ""
        body = "\n".join(self.layers["stage"] + self.layers["lines"] + self.layers["shapes"] + self.layers["labels"])
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
                f'<defs><style>{font}</style>{"".join(markers)}</defs>\n'
                f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n{body}\n</svg>\n')


def build(pal) -> Fig:
    f = Fig(pal)
    # ---------------------------------------------------------------- title
    f.raw("stage", f'<text x="48" y="92" font-family="{SANS}" font-weight="800" font-size="50" '
                   f'fill="{pal["ink"]}">NeuraFlow: system architecture</text>')
    f.raw("stage", f'<text x="48" y="128" font-family="{SANS}" font-size="23" fill="{pal["body"]}">AI accelerated '
                   f'aerodynamic design with CFD verification. Offline learning (stages 1 and 2), online design loop '
                   f'(3 to 5), learning loop (6) and delivery (7).</text>')
    f.raw("stage", f'<text x="2952" y="92" font-family="{SANS}" font-weight="700" font-size="24" '
                   f'fill="{pal["ink"]}" text-anchor="end">NeuraFlow Studio, November 2026</text>')
    f.raw("stage", f'<text x="2952" y="128" font-family="{SANS}" font-style="italic" font-size="20" '
                   f'fill="{pal["faint"]}" text-anchor="end">Measured values from our runs. Dashed outlines are '
                   f'planned for 20 November 2026.</text>')

    # ---------------------------------------------------------------- stage containers
    TOP, MAIN, LOOP = (150, 400), (430, 1290), (1318, 1506)
    f.stage(7, "Delivery and visualisation", 48, TOP[0], 2904, TOP[1] - TOP[0])
    cols = {1: (48, 448), 2: (476, 1206), 3: (1234, 1824), 4: (1852, 2372), 5: (2400, 2952)}
    names = {1: "Data foundation", 2: "Surrogate learning", 3: "Calibrated screening", 4: "Design optimisation",
             5: "CFD verification"}
    notes = {1: "Ground truth: RANS CFD", 2: "Offline, on free GPUs",
             3: "Fast path: 1,000 designs in seconds", 4: "Runs in Python or in the browser",
             5: "Verification path: minutes per design"}
    tags = {1: "offline", 2: "offline", 3: "online", 4: "online", 5: "online"}
    for n, (a, b) in cols.items():
        f.stage(n, names[n], a, MAIN[0], b - a, MAIN[1] - MAIN[0], notes[n], tag=tags[n],
                note_x=230 if n == 1 else None, note_anchor="start" if n == 5 else "middle")
    f.stage(6, "Learning loop", 48, LOOP[0], 2904, LOOP[1] - LOOP[0])

    # ---------------------------------------------------------------- 1 data foundation
    x1, w1 = 78, 340
    af = f.block("data", x1, 505, w1, 200, [("title", "AirfRANS benchmark"), ("body", "1,000 RANS aerofoil cases"),
                                            ("body", "Re 2 to 6 million"), ("math", "D_{2D} = {(x_i, u_i)}")])
    dn = f.block("data", x1, 735, w1, 200, [("title", "DrivAerNet++"), ("body", "8,150 car cases, 3D"),
                                            ("body", "surface pressure fields"), ("math", "D_{3D} = {(S_j, p_j)}")])
    vd = f.block("data", x1, 965, w1, 180, [("title", "Verified designs"), ("body", "our OpenFOAM runs, 24 so far"),
                                            ("math", "D_v")])

    # ---------------------------------------------------------------- 2 surrogate learning
    xl, xr, wl, wr = 506, 836, 300, 340
    pre = f.block("proc", xl, 505, wl, 140, [("title", "Preprocessing"), ("body", "2D meshes, 3D points"),
                                             ("body", "official splits"), ("body", "lift and drag truth table")])
    trn = f.block("proc", xl, 675, wl, 120, [("title", "GPU training"), ("body", "Modal A10G, Kaggle T4"),
                                             ("body", "resumable checkpoints")])
    fm = f.block("model", xr, 505, wr, 112, [("title", "Field model, 2D"), ("body", "Transolver, no slip wall"),
                                             ("math", "(u, v, p, ν_t) = f_θ(mesh, U_∞, α)")])
    cm = f.block("model", xr, 633, wr, 112, [("title", "3D car model"), ("body", "Transolver on surface points"),
                                             ("math", "p_s = g_φ(S),  U_∞ = 30 m/s")], planned=True)
    em = f.block("model", xr, 761, wr, 112, [("title", "Coefficient emulator"), ("body", "GP on 6 design numbers"),
                                             ("math", "C_l, log C_d ~ GP(μ, k)")])
    gate = f.block("decision", xr - 10, 905, wr + 20, 170, [("title", "Promotion"), ("title", "gates pass?")])
    reg = f.block("data", xr, 1105, wr, 140, [("title", "Model registry"), ("body", "versioned weights"),
                                              ("body", "calibrator per model")])

    # ---------------------------------------------------------------- 3 calibrated screening
    x3, w3 = 1290, 480
    cand = f.block("io", x3, 505, w3, 112, [("title", "Candidate design"), ("math", "x = (shape, Re, α)")])
    geo = f.block("proc", x3, 655, w3, 112, [("title", "Geometry and mesh"), ("body", "NACA mesher (2D), surface points (3D)")])
    inf = f.block("proc", x3, 800, w3, 150, [("title", "Surrogate inference"), ("math", "ŷ = f_θ(x)"),
                                             ("body", "1 ms emulator, 0.6 s field model"),
                                             ("body", "C_l, C_d by surface integration")])
    cal = f.block("proc", x3, 985, w3, 140, [("title", "Conformal bounds"), ("math", "ŷ ± q̂_{0.9}"),
                                             ("body", "split conformal on held out cases"),
                                             ("body", "per model and output, range check")])

    # ---------------------------------------------------------------- 4 design optimisation
    x4, w4 = 1888, 450
    opt = f.block("proc", x4, 505, w4, 140, [("title", "Optimiser"), ("body", "TPE in Python, cross entropy in browser"),
                                             ("math", "x* = argmax J(x),  s.t. g_{lo}(x) ≥ 0")])
    feas = f.block("decision", x4 + 15, 715, w4 - 30, 190, [("title", "Meets"), ("title", "requirements?"),
                                                            ("note", "at the pessimistic bound")])
    sl = f.block("proc", x4, 975, w4, 120, [("title", "Diverse shortlist"), ("body", "top k designs, spread apart")])

    # ---------------------------------------------------------------- 5 CFD verification
    x5, w5 = 2440, 470
    cfd = f.block("cfd", x5, 505, w5, 150, [("title", "OpenFOAM CFD"), ("math", "y = F(x)"),
                                            ("body", "k omega SST, 16 cores, about 25 min"),
                                            ("body", "converged: C_l, C_d settle within 0.5%")])
    chk = f.block("decision", x5 + 20, 715, w5 - 40, 190, [("title", "Converged, meets"), ("title", "requirements?")])
    rec = f.block("doc", x5, 975, w5, 150, [("title", "Verified design"), ("body", "and study report:"),
                                            ("body", "screened against CFD")])

    # ---------------------------------------------------------------- 6 learning loop
    app = f.block("proc", x1, 1376, w1, 104, [("title", "Append verified case"), ("math", "D_v ← D_v ∪ {(x*, F(x*))}"),
                                               ("body", "versioned, content hashed")])
    rft = f.block("proc", xl, 1376, 670, 104, [("title", "Refit and fine tune"),
                                               ("body", "emulator, calibrator, field models; then the gates")])

    # ---------------------------------------------------------------- 7 delivery and visualisation
    by, bh = 215, 140
    act = f.actor(132, 200, "Engineer")
    brief = f.block("io", 230, by, 330, bh, [("title", "Design brief"), ("body", "goal, requirements,"),
                                             ("body", "design space")])
    api = f.block("proc", 620, by, 310, bh, [("title", "REST API"), ("body", "FastAPI, API keys"),
                                             ("note", "public deployment open")])
    db = f.block("data", 990, by - 4, 270, bh + 8, [("title", "Database"), ("body", "projects, studies, jobs")])
    lab = f.block("ui", 1330, by, 430, bh, [("title", "Live lab"), ("body", "WebGPU solvers beside"),
                                            ("body", "ONNX networks")])
    v3d = f.block("ui", 1830, by, 480, bh, [("title", "3D viewer and renders"), ("body", "Blender, cars and wings,"),
                                            ("body", "AI against CFD")], planned=True)
    std = f.block("ui", 2390, by, 530, bh, [("title", "Studio web app"), ("body", "explorer, new study,"),
                                            ("body", "flow fields, models")])

    # ================================================================ connectors
    # 1 -> 2: data stores feed preprocessing through a bus
    bus = 462
    for c in (af, dn, vd):
        f.path([c["r"], (bus, c["cy"])], arrow=False)
    f.path([(bus, vd["cy"]), (bus, pre["cy"])], arrow=False)
    f.path([(bus, pre["cy"]), pre["l"]])
    # 2 internal
    f.path([pre["b"], trn["t"]])
    mb = 821
    f.path([trn["r"], (mb, trn["cy"])], arrow=False)
    f.path([(mb, fm["cy"]), (mb, em["cy"])], arrow=False)
    for m in (fm, cm, em):
        f.path([(mb, m["cy"]), m["l"]])
    rb = 1192
    for m in (fm, cm, em):
        f.path([m["r"], (rb, m["cy"])], arrow=False)
    f.path([(rb, fm["cy"]), (rb, gate["cy"])], arrow=False)
    f.path([(rb, gate["cy"]), (gate["x"] + gate["w"], gate["cy"])])
    f.label(1110, 890, "evaluate", anchor="middle")
    f.path([(gate["cx"], gate["y"] + gate["h"]), reg["t"]])
    f.label(gate["cx"] + 40, 1092, "pass", anchor="start")
    f.path([(gate["x"], gate["cy"]), (trn["cx"], gate["cy"]), trn["b"]])
    f.label(trn["cx"] + 12, 930, "fail: retrain", anchor="start")
    # 2 -> 3: registry serves the deployed models
    f.path([reg["r"], (1252, reg["cy"]), (1252, inf["cy"]), inf["l"]])
    f.label(1262, 1196, "model, calibrator, inference mode", anchor="start")
    # 3 internal
    f.path([(cand["cx"], cand["y"] + cand["h"]), geo["t"]])
    f.path([geo["b"], inf["t"]])
    f.path([inf["b"], cal["t"]])
    # 3 <-> 4: screening loop
    f.path([cal["r"], (1838, cal["cy"]), (1838, feas["cy"]), (feas["x"], feas["cy"])])
    f.label(1836, 958, "values with bounds", anchor="middle")
    f.path([(feas["cx"], feas["y"]), (opt["cx"], opt["y"] + opt["h"])])
    f.label(opt["cx"] + 14, 684, "objective and penalty", anchor="start")
    f.path([opt["l"], (1838, opt["cy"]), (1838, cand["cy"]), (cand["x"] + cand["w"] - 13, cand["cy"])])
    f.label(1836, 535, "propose x", anchor="middle")
    f.path([(feas["cx"], feas["y"] + feas["h"]), sl["t"]])
    f.label(feas["cx"] + 14, 944, "yes, after 1,000 designs", anchor="start")
    # 4 -> 5: shortlist to CFD
    f.path([sl["r"], (2386, sl["cy"]), (2386, cfd["cy"]), cfd["l"]], kind="verify")
    f.label(2386, 800, "top 2", kind="verify")
    # 5 internal
    f.path([cfd["b"], (chk["cx"], chk["y"])], kind="verify")
    f.path([(chk["cx"], chk["y"] + chk["h"]), rec["t"]], kind="verify")
    f.label(chk["cx"] + 14, 944, "yes", kind="verify", anchor="start")
    f.path([(chk["x"] + chk["w"], chk["cy"]), (2936, chk["cy"]), (2936, cfd["cy"]), cfd["r"]], kind="verify")
    f.label(2926, 688, "no: rerun or next design", kind="verify", anchor="end")
    # 5 -> 7: verified results to the Studio
    f.path([rec["r"], (2976, rec["cy"]), (2976, std["cy"]), std["r"]], kind="verify")
    f.label(2968, 1205, "verified results", kind="verify", anchor="end")
    # 5 -> 6 -> 1, 2: learning loop
    f.path([(2880, rec["y"] + rec["h"] - 21), (2880, 1494), (app["cx"], 1494), app["b"]], kind="loop", dashed=True)
    f.label(1700, 1494, "verified case", kind="loop")
    f.path([(390, app["y"]), (390, vd["y"] + vd["h"] - 10)], kind="loop", dashed=True)
    f.path([app["r"], rft["l"]], kind="loop", dashed=True)
    f.path([(520, rft["y"]), (520, 1298), (491, 1298), (491, trn["cy"]), trn["l"]], kind="loop", dashed=True)
    f.label(532, 1260, "new versions", kind="loop", anchor="start")
    # gate criteria, as defined in ARCHITECTURE section 8 and evaluation.gates
    f.raw("shapes", f'<rect x="506" y="1018" width="300" height="196" rx="10" fill="#FFFFFF" '
                    f'stroke="{pal["decision"][1]}" stroke-width="1.6" stroke-dasharray="4 4"/>')
    f.text(656, 1116, [("title", "Gate criteria"), ("note", "G1 field error ≤ current + 0.2 pt"),
                       ("note", "G2 rank ρ of C_l, C_d ≥ current"), ("note", "G3 wall velocity = 0"),
                       ("note", "G4 verified drag error ≤ current")])
    # 7: brief, API, database, study job
    f.path([act["r"], brief["l"]])
    f.path([brief["r"], api["l"]])
    f.path([api["r"], db["l"]], start_arrow=True)
    f.path([api["b"], (api["cx"], 416), (2235, 416), (2235, opt["y"])])
    f.label(1500, 416, "study job", anchor="middle")
    f.path([(std["cx"], std["y"]), (std["cx"], 192), (api["cx"] + 60, 192), (api["cx"] + 60, api["y"])],
           kind="planned", dashed=True)
    f.label(1700, 192, "browser studies today; through the API next", kind="flow")

    # ================================================================ legend
    ly = 1530
    f.raw("stage", f'<rect x="48" y="{ly}" width="2904" height="120" rx="14" fill="#FFFFFF" '
                   f'stroke="{pal["stage_stroke"]}" stroke-width="2"/>')
    f.raw("stage", f'<text x="72" y="{ly + 40}" font-family="{SANS}" font-weight="700" font-size="22" '
                   f'fill="{pal["ink"]}">Legend</text>')
    items = [("proc", "Process"), ("model", "Learned model"), ("data", "Data store"), ("decision", "Decision"),
             ("io", "Input or output"), ("doc", "Report"), ("ui", "User interface"), ("planned", "Planned")]
    x = 72
    for kind, name in items:
        if kind == "planned":
            f.block("proc", x, ly + 56, 74, 46, [], planned=True)
        else:
            f.block(kind, x, ly + 56, 74, 46, [])
        f.raw("labels", f'<text x="{x + 86}" y="{ly + 86}" font-family="{SANS}" font-size="20" '
                        f'fill="{pal["body"]}">{esc(name)}</text>')
        x += 86 + 0.53 * 20 * len(name) + 46
    for kind, name, dashed in (("flow", "Data flow", False), ("loop", "Learning loop", True),
                               ("verify", "Verification flow", False)):
        f.path([(x, ly + 79), (x + 70, ly + 79)], kind=kind, dashed=dashed)
        f.raw("labels", f'<text x="{x + 84}" y="{ly + 86}" font-family="{SANS}" font-size="20" '
                        f'fill="{pal["body"]}">{esc(name)}</text>')
        x += 84 + 0.53 * 20 * len(name) + 46
    return f


def main():
    os.makedirs(OUT, exist_ok=True)
    b64 = base64.b64encode(open(FONT, "rb").read()).decode() if os.path.exists(FONT) else ""
    for name, pal in (("neuraflow_architecture", COLOUR), ("neuraflow_architecture_grey", GREY)):
        path = os.path.join(OUT, name + ".svg")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(build(pal).svg(b64))
        print("wrote", path)


if __name__ == "__main__":
    main()
