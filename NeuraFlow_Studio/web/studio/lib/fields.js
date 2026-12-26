/* Flow field graphics: gridded fields exported by train_app.py::export_fields (bytes 1..255 over a
   stated range), drawn with perceptual colour maps tuned for a dark interface, and animated
   particles that follow the velocity field. */
(function (global) {
  "use strict";

  function decodeBytes(b64) {
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  function decodeField(b64, lo, hi) {
    const b = decodeBytes(b64), out = new Float32Array(b.length);
    for (let i = 0; i < b.length; i++) out[i] = b[i] === 0 ? NaN : lo + (b[i] - 1) / 254 * (hi - lo);
    return out;
  }
  function decodeMask(b64, n) {
    const b = decodeBytes(b64), out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = (b[i >> 3] >> (7 - (i & 7))) & 1;
    return out;
  }

  function hex(c) { return [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)]; }
  function ramp(stops) {          /* stops: [[value, "#rrggbb"], ...] ascending */
    const s = stops.map(([v, c]) => [v, hex(c)]);
    return v => {
      if (!(v === v)) return [0, 0, 0];
      if (v <= s[0][0]) return s[0][1];
      for (let i = 1; i < s.length; i++) {
        if (v <= s[i][0]) {
          const t = (v - s[i - 1][0]) / (s[i][0] - s[i - 1][0]), a = s[i - 1][1], b = s[i][1];
          return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
        }
      }
      return s[s.length - 1][1];
    };
  }
  const MAPS = {
    cp: { fn: ramp([[-3.2, "#f2fdff"], [-2.2, "#7fe9ff"], [-1.3, "#2a9fd6"], [-0.6, "#16466e"], [-0.15, "#0f1b2a"],
      [0.0, "#0c121b"], [0.2, "#2b1a14"], [0.5, "#8a3b1c"], [0.8, "#e07b2e"], [1.0, "#ffd58a"]]), lo: -3.2, hi: 1.0,
      label: "pressure coefficient", ticks: [-3, -2, -1, 0, 1] },
    speed: { fn: ramp([[0, "#05070b"], [0.35, "#0f2a36"], [0.7, "#156b6f"], [0.95, "#2fc5b0"], [1.15, "#8ff5e4"], [1.5, "#ffffff"]]),
      lo: 0, hi: 1.5, label: "speed / free stream", ticks: [0, 0.5, 1, 1.5] },
    diff: { fn: ramp([[-0.4, "#7fe9ff"], [-0.1, "#16466e"], [0, "#0c121b"], [0.1, "#8a3b1c"], [0.4, "#ffd58a"]]),
      lo: -0.4, hi: 0.4, label: "model minus CFD", ticks: [-0.4, -0.2, 0, 0.2, 0.4] },
  };

  function prepare(item) {
    const g = item.grid, n = g.w * g.h, r = item.ranges;
    const mask = decodeMask(item.mask, n);
    const sources = {};
    for (const k in item.fields) {
      const f = item.fields[k];
      const u = decodeField(f.u, r.u[0], r.u[1]), v = decodeField(f.v, r.v[0], r.v[1]), cp = decodeField(f.cp, r.cp[0], r.cp[1]);
      const speed = new Float32Array(n);
      for (let i = 0; i < n; i++) speed[i] = Math.hypot(u[i], v[i]);
      sources[k] = { u, v, cp, speed, surface_cp: f.surface_cp };
    }
    return { ...item, n, mask, sources };
  }

  function colourbar(el, mapName) {
    const m = MAPS[mapName], c = document.createElement("canvas");
    c.width = 256; c.height = 1;
    const ctx = c.getContext("2d"), img = ctx.createImageData(256, 1);
    for (let i = 0; i < 256; i++) {
      const [r, g, b] = m.fn(m.lo + (i / 255) * (m.hi - m.lo));
      img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b; img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    el.innerHTML = `<div class="nf-colorbar" style="background:url(${c.toDataURL()}) 0 0/100% 100%"></div>
      <div class="nf-row nf-between nf-small nf-muted" style="margin-top:4px">${m.ticks.map(t => `<span class="nf-num">${t}</span>`).join("")}</div>
      <div class="nf-small nf-muted" style="margin-top:2px">${m.label}</div>`;
  }

  /* paint a scalar into a canvas at the grid's resolution; the section is drawn on top by the caller */
  function paint(canvas, P, values, mapName) {
    const g = P.grid, m = MAPS[mapName];
    canvas.width = g.w; canvas.height = g.h;
    const ctx = canvas.getContext("2d"), img = ctx.createImageData(g.w, g.h), d = img.data;
    for (let i = 0; i < P.n; i++) {
      const o = 4 * i;
      if (P.mask[i]) { d[o] = 13; d[o + 1] = 18; d[o + 2] = 26; d[o + 3] = 255; continue; }
      const [r, gg, b] = m.fn(values[i]);
      d[o] = r; d[o + 1] = gg; d[o + 2] = b; d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  /* particles advected by the gridded velocity; drawn with fading trails on an overlay canvas */
  function Particles(canvas, P, src, opts = {}) {
    const g = P.grid, W = g.w, H = g.h;
    const N = opts.count || 1400, ctx = canvas.getContext("2d");
    let running = true, raf = null, field = src;
    const px = new Float32Array(N), py = new Float32Array(N), age = new Float32Array(N);
    const cellX = (g.x1 - g.x0) / (W - 1), cellY = (g.y1 - g.y0) / (H - 1);
    function sample(arr, x, y) {      /* x, y in grid units, y down */
      const i = Math.max(0, Math.min(W - 2, Math.floor(x))), j = Math.max(0, Math.min(H - 2, Math.floor(y)));
      const fx = x - i, fy = y - j, k = j * W + i;
      return (arr[k] * (1 - fx) + arr[k + 1] * fx) * (1 - fy) + (arr[k + W] * (1 - fx) + arr[k + W + 1] * fx) * fy;
    }
    function inside(x, y) { const i = Math.round(x), j = Math.round(y); return i < 0 || j < 0 || i >= W || j >= H || P.mask[j * W + i]; }
    function spawn(i, anywhere) {
      for (let t = 0; t < 20; t++) {
        const x = anywhere ? Math.random() * (W - 1) : Math.random() * 6, y = Math.random() * (H - 1);
        if (!inside(x, y)) { px[i] = x; py[i] = y; age[i] = Math.random() * 60; return; }
      }
      px[i] = 1; py[i] = 1; age[i] = 0;
    }
    for (let i = 0; i < N; i++) spawn(i, true);
    function resize() {
      const r = canvas.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.max(1, Math.round(r.width * dpr)); canvas.height = Math.max(1, Math.round(r.height * dpr));
    }
    resize();
    let last = 0, due = 0;
    function step(ts) {
      /* the same pace on every screen: at most 60 pictures a second, the extra ones of a 120 or 165 Hz screen are skipped */
      if (ts - last < 15 && ts < due) { if (running) raf = requestAnimationFrame(step); return; }
      due = Math.max(due + 1000 / 60, ts); last = ts;
      const sx = canvas.width / (W - 1), sy = canvas.height / (H - 1);
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,0.085)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.globalCompositeOperation = "lighter";
      ctx.lineWidth = Math.max(1, canvas.width / 900);
      ctx.strokeStyle = opts.colour || "rgba(210,255,248,0.55)";
      ctx.beginPath();
      const dt = opts.speed || 0.9;
      for (let i = 0; i < N; i++) {
        const u = sample(field.u, px[i], py[i]), v = sample(field.v, px[i], py[i]);
        const nx = px[i] + dt * u, ny = py[i] - dt * v * (cellX / cellY);   /* grid units; y grows downwards */
        if (inside(nx, ny) || age[i] > 240 || !(u === u)) { spawn(i, false); continue; }
        ctx.moveTo(px[i] * sx, py[i] * sy); ctx.lineTo(nx * sx, ny * sy);
        px[i] = nx; py[i] = ny; age[i] += 1;
      }
      ctx.stroke();
      if (running) raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    return {
      stop() { running = false; if (raf) cancelAnimationFrame(raf); ctx.clearRect(0, 0, canvas.width, canvas.height); },
      setField(s) { field = s; },
      resize,
    };
  }

  global.NFFields = { prepare, paint, colourbar, Particles, MAPS };
})(window);
