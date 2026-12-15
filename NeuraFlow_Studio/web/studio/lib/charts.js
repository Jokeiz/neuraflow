/* Small SVG charts in the design system's language: hairline axes, quiet grid, crisp series (a glow only if asked),
   uncertainty bands, highlighted points and a shared tooltip. No dependencies. */
(function (global) {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  let uid = 0;

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceTicks(lo, hi, n = 5) {
    if (!(hi > lo)) { hi = lo + 1; }
    const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
    const f = step0 / mag, step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
    return { ticks: out, step };
  }

  function fmt(v, step) {
    if (Math.abs(v) < 1e-12) return "0";
    const s = step || Math.abs(v), e = Math.floor(Math.log10(s)), mant = +(s / 10 ** e).toFixed(6);
    const d = Math.max(0, -e + (Number.isInteger(mant) ? 0 : 1));
    return v.toFixed(Math.min(d, 6));
  }

  function extent(values, pad = 0.06, opts = {}) {
    let lo = Math.min(...values), hi = Math.max(...values);
    if (opts.min !== undefined) lo = opts.min;
    if (opts.max !== undefined) hi = opts.max;
    if (opts.min === undefined && opts.max === undefined) {
      const p = (hi - lo || Math.abs(hi) || 1) * pad;
      lo -= p; hi += p;
    }
    return [lo, hi];
  }

  const tip = (() => {
    let t = null;
    return {
      show(html, x, y) {
        if (!t) { t = document.createElement("div"); t.className = "nf-tip"; document.body.appendChild(t); }
        t.innerHTML = html; t.style.left = x + "px"; t.style.top = y + "px"; t.classList.add("is-on");
      },
      hide() { if (t) t.classList.remove("is-on"); },
    };
  })();

  /* options: {height, x:{label,min,max}, y:{label,min,max}, series:[{points:[[x,y]], color, width, dash,
     glow, fill}], bands:[{points:[[x,lo,hi]], color, opacity}], markers:[{x,y,color,r,ring,shape,tip}],
     hlines:[{y,color,label}], vlines:[{x,color,label}], tooltip:(x)=>html, crosshair:true} */
  function plot(container, o) {
    container.innerHTML = "";
    const W = Math.max(280, container.clientWidth || 600), H = o.height || 240;
    const m = { l: 48, r: 14, t: 10, b: 34, ...(o.margin || {}) };
    const xs = [], ys = [];
    (o.series || []).forEach(s => s.points.forEach(p => { xs.push(p[0]); ys.push(p[1]); }));
    (o.bands || []).forEach(b => b.points.forEach(p => { xs.push(p[0]); ys.push(p[1], p[2]); }));
    (o.markers || []).forEach(p => { xs.push(p.x); ys.push(p.y); });
    (o.hlines || []).forEach(h => ys.push(h.y));
    const [x0, x1] = extent(xs.length ? xs : [0, 1], 0.02, o.x || {});
    const [y0, y1] = extent(ys.length ? ys : [0, 1], 0.08, o.y || {});
    const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    const svg = el("svg", { class: "nf-chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H }, container);
    const id = "g" + (++uid);
    const defs = el("defs", {}, svg);
    const f = el("filter", { id: id + "glow", x: "-20%", y: "-20%", width: "140%", height: "140%" }, defs);
    el("feGaussianBlur", { stdDeviation: 2.4, result: "b" }, f);
    const mg = el("feMerge", {}, f); el("feMergeNode", { in: "b" }, mg); el("feMergeNode", { in: "SourceGraphic" }, mg);

    const gx = niceTicks(x0, x1, Math.max(3, Math.round((W - m.l - m.r) / 90)));
    const gy = niceTicks(y0, y1, Math.max(3, Math.round((H - m.t - m.b) / 50)));
    const grid = el("g", { class: "nf-grid" }, svg);
    gy.ticks.forEach(t => el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, grid));
    gx.ticks.forEach(t => el("line", { y1: m.t, y2: H - m.b, x1: X(t), x2: X(t) }, grid));
    const ax = el("g", { class: "nf-axis" }, svg);
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, ax);
    gy.ticks.forEach(t => { const tx = el("text", { x: m.l - 8, y: Y(t) + 3.5, "text-anchor": "end" }, ax); tx.textContent = (o.y && o.y.fmt) ? o.y.fmt(t) : fmt(t, gy.step); });
    gx.ticks.forEach(t => { const tx = el("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, ax); tx.textContent = (o.x && o.x.fmt) ? o.x.fmt(t) : fmt(t, gx.step); });
    if (o.x && o.x.label) { const t = el("text", { class: "nf-axis-title", x: W - m.r, y: H - 3, "text-anchor": "end" }, svg); t.textContent = o.x.label; }
    if (o.y && o.y.label) {
      const t = el("text", { class: "nf-axis-title", x: 0, y: 0, "text-anchor": "middle", transform: `translate(11 ${(m.t + H - m.b) / 2}) rotate(-90)` }, svg);
      t.textContent = o.y.label;
    }

    const clip = el("clipPath", { id: id + "c" }, defs);
    el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, clip);
    const plotG = el("g", { "clip-path": `url(#${id}c)` }, svg);

    (o.hlines || []).forEach(h => {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), stroke: h.color || "var(--nf-text-3)", "stroke-dasharray": "4 4", "stroke-width": 1 }, plotG);
      if (h.label) { const t = el("text", { x: W - m.r - 4, y: Y(h.y) - 5, "text-anchor": "end" }, plotG); t.textContent = h.label; t.style.fill = h.color || ""; }
    });
    (o.vlines || []).forEach(v => {
      el("line", { y1: m.t, y2: H - m.b, x1: X(v.x), x2: X(v.x), stroke: v.color || "var(--nf-text-3)", "stroke-dasharray": "4 4", "stroke-width": 1 }, plotG);
      if (v.label) { const t = el("text", { x: X(v.x) + 5, y: m.t + 11 }, plotG); t.textContent = v.label; t.style.fill = v.color || ""; }
    });
    (o.bands || []).forEach((b, i) => {
      const gid = `${id}band${i}`;
      const lg = el("linearGradient", { id: gid, x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
      el("stop", { offset: "0%", "stop-color": b.color, "stop-opacity": (b.opacity ?? 0.22) * 0.8 }, lg);
      el("stop", { offset: "100%", "stop-color": b.color, "stop-opacity": (b.opacity ?? 0.22) * 0.8 }, lg);
      const top = b.points.map(p => `${X(p[0])},${Y(p[2])}`), bot = b.points.slice().reverse().map(p => `${X(p[0])},${Y(p[1])}`);
      el("path", { class: "nf-band", d: "M" + top.join("L") + "L" + bot.join("L") + "Z", fill: `url(#${gid})` }, plotG);
    });
    (o.series || []).forEach((s, i) => {
      if (!s.points.length) return;
      const d = "M" + s.points.map(p => `${X(p[0]).toFixed(2)},${Y(p[1]).toFixed(2)}`).join("L");
      if (s.fill) {
        const gid = `${id}fill${i}`;
        const lg = el("linearGradient", { id: gid, x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
        el("stop", { offset: "0%", "stop-color": s.color, "stop-opacity": 0.14 }, lg);
        el("stop", { offset: "100%", "stop-color": s.color, "stop-opacity": 0 }, lg);
        el("path", { d: d + `L${X(s.points[s.points.length - 1][0])},${H - m.b}L${X(s.points[0][0])},${H - m.b}Z`, fill: `url(#${gid})` }, plotG);
      }
      el("path", { class: "nf-series", d, stroke: s.color, "stroke-width": s.width || 1.8, "stroke-dasharray": s.dash || null,
        filter: s.glow === true ? `url(#${id}glow)` : null, opacity: s.opacity ?? 1 }, plotG);
    });
    (o.markers || []).forEach(p => {
      const cx = X(p.x), cy = Y(p.y), r = p.r || 4;
      let node;
      if (p.shape === "diamond") node = el("path", { d: `M${cx},${cy - r * 1.3}L${cx + r * 1.3},${cy}L${cx},${cy + r * 1.3}L${cx - r * 1.3},${cy}Z`, fill: p.color, stroke: p.stroke || "rgba(0,0,0,.5)", "stroke-width": 1 }, plotG);
      else node = el("circle", { cx, cy, r, fill: p.ring ? "none" : p.color, stroke: p.ring ? p.color : (p.stroke || "none"), "stroke-width": p.ring ? 1.6 : 1, opacity: p.opacity ?? 1 }, plotG);
      if (p.tip) {
        node.style.cursor = "pointer";
        node.addEventListener("mousemove", e => tip.show(p.tip, e.clientX, e.clientY));
        node.addEventListener("mouseleave", tip.hide);
      }
    });
    if (o.tooltip) {
      const cross = el("g", { class: "nf-cross", visibility: "hidden" }, svg);
      const vl = el("line", { y1: m.t, y2: H - m.b }, cross);
      const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", e => {
        const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * (W / r.width);
        const xv = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
        const html = o.tooltip(xv);
        if (!html) { tip.hide(); cross.setAttribute("visibility", "hidden"); return; }
        vl.setAttribute("x1", px); vl.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
        tip.show(html, e.clientX, e.clientY);
      });
      hit.addEventListener("mouseleave", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
    }
    return { X, Y, svg, W, H };
  }

  /* horizontal bars: rows [{label, value, color, note}] */
  function bars(container, rows, o = {}) {
    container.innerHTML = "";
    const W = Math.max(260, container.clientWidth || 500), rowH = o.rowH || 26, H = rows.length * rowH + 6;
    const lw = o.labelWidth || 150, max = o.max || Math.max(...rows.map(r => r.value)) * 1.08;
    const svg = el("svg", { class: "nf-chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H }, container);
    rows.forEach((r, i) => {
      const y = i * rowH + 4;
      const t = el("text", { x: lw - 10, y: y + rowH / 2 + 2, "text-anchor": "end" }, svg); t.textContent = r.label;
      el("rect", { x: lw, y: y + 6, width: W - lw - 70, height: rowH - 14, rx: 3, fill: "var(--nf-bg-3)" }, svg);
      el("rect", { x: lw, y: y + 6, width: Math.max(2, (W - lw - 70) * r.value / max), height: rowH - 14, rx: 3, fill: r.color || "var(--nf-screen)", opacity: 0.85 }, svg);
      const v = el("text", { x: W - 62, y: y + rowH / 2 + 2 }, svg); v.textContent = r.note ?? r.value;
      v.style.fill = "var(--nf-text-2)";
    });
  }

  /* a section drawn to fit a box: loop of {x, y}; options {fill, stroke, meanLine, chord, glow} */
  function aerofoil(container, loop, o = {}) {
    container.innerHTML = "";
    const W = Math.max(260, container.clientWidth || 600), H = o.height || 200, pad = o.pad ?? 24;
    const xmin = -0.02, xmax = 1.02, ys = loop.map(p => p.y);
    const span = (xmax - xmin), scale = (W - 2 * pad) / span;
    const ymid = (Math.max(...ys) + Math.min(...ys)) / 2;
    const X = x => pad + (x - xmin) * scale, Y = y => H / 2 - (y - ymid) * scale;
    const svg = el("svg", { class: "nf-chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H }, container);
    const id = "a" + (++uid), defs = el("defs", {}, svg);
    const lg = el("linearGradient", { id: id + "f", x1: 0, x2: 1, y1: 0, y2: 0 }, defs);
    el("stop", { offset: "0%", "stop-color": "#3ec6b2", "stop-opacity": 0.16 }, lg);
    el("stop", { offset: "55%", "stop-color": "#3ec6b2", "stop-opacity": 0.09 }, lg);
    el("stop", { offset: "100%", "stop-color": "#3ec6b2", "stop-opacity": 0.05 }, lg);
    const f = el("filter", { id: id + "g", x: "-10%", y: "-30%", width: "120%", height: "160%" }, defs);
    el("feGaussianBlur", { stdDeviation: 3.5, result: "b" }, f);
    const mg = el("feMerge", {}, f); el("feMergeNode", { in: "b" }, mg); el("feMergeNode", { in: "SourceGraphic" }, mg);
    for (let i = 1; i <= 4; i++) {        /* faint streamlines for depth */
      const yy = H / 2 + (i % 2 ? -1 : 1) * (18 + 14 * Math.floor((i - 1) / 2)) * (H / 200);
      el("path", { d: `M0,${yy} C${W * 0.3},${yy} ${W * 0.4},${yy + (i % 2 ? -10 : 10)} ${W * 0.55},${yy + (i % 2 ? -8 : 6)} S${W * 0.85},${yy} ${W},${yy}`,
        fill: "none", stroke: "rgba(255,255,255,0.06)", "stroke-width": 1 }, svg);
    }
    if (o.chord !== false) el("line", { x1: X(0), x2: X(1), y1: Y(0), y2: Y(0), stroke: "rgba(255,255,255,0.16)", "stroke-dasharray": "3 4" }, svg);
    const d = "M" + loop.map(p => `${X(p.x).toFixed(2)},${Y(p.y).toFixed(2)}`).join("L") + "Z";
    el("path", { d, fill: `url(#${id}f)`, stroke: o.stroke || "#d9dde2", "stroke-width": 1.3, filter: o.glow === true ? `url(#${id}g)` : null }, svg);
    if (o.meanLine) el("path", { d: "M" + o.meanLine.map(p => `${X(p.x)},${Y(p.y)}`).join("L"), fill: "none", stroke: "rgba(227,167,64,0.8)", "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
    return { svg, X, Y };
  }

  global.NFChart = { plot, bars, aerofoil, tip, niceTicks };
})(window);
