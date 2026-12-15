/* NeuraFlow 3D viewer: plain WebGL 2 (no libraries), for the Studio's 3D page.

   A live studio: the model stands on a turntable on a gloss floor (it is mirrored in it), lit by an
   overhead softbox, a key softbox and two rim strips that also show up as reflections in the clear coat;
   a contact shadow sits under it and the background is a soft gradient. Surfaces are coloured by a per
   vertex scalar through a colour map; an optional per vertex material code gives paint (0), tyre rubber
   (1) or wheel metal (2). Polylines (streamlines) are drawn unlit. Orbit with the mouse, zoom with the
   wheel, double click to reset.

   Data (window.NF_3D, built by scripts/build_view3d.py): every mesh has quantised positions (uint16,
   base64), triangle indices (uint32, base64), per vertex scalars (uint8, base64) for each field over a
   stated range, its bounding box and, for cars, the material codes. */
(function (global) {
  "use strict";

  function b64bytes(b64) {
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  const u16 = b64 => new Uint16Array(b64bytes(b64).buffer);
  const u32 = b64 => new Uint32Array(b64bytes(b64).buffer);

  function hex(c) { return [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)]; }
  function rampTexture(stops) {
    const out = new Uint8Array(256 * 4), lo = stops[0][0], hi = stops[stops.length - 1][0];
    const s = stops.map(([v, c]) => [(v - lo) / (hi - lo), hex(c)]);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let k = 1;
      while (k < s.length - 1 && t > s[k][0]) k++;
      const a = s[k - 1], b = s[k], w = Math.min(1, Math.max(0, (t - a[0]) / ((b[0] - a[0]) || 1)));
      for (let c = 0; c < 3; c++) out[i * 4 + c] = a[1][c] + w * (b[1][c] - a[1][c]);
      out[i * 4 + 3] = 255;
    }
    return out;
  }

  /* 4x4 matrices, column major */
  const M = {
    persp(fovy, aspect, near, far) {
      const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
      return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
    },
    lookAt(e, c, up) {
      const z = norm([e[0] - c[0], e[1] - c[1], e[2] - c[2]]), x = norm(cross(up, z)), y = cross(z, x);
      return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
        -dot(x, e), -dot(y, e), -dot(z, e), 1]);
    },
  };
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

  /* ---------------------------------------------------------------- shaders */
  const VS = `#version 300 es
  in vec3 aPos; in vec3 aNrm; in float aVal; in float aVal2; in float aMat;
  uniform mat4 uView, uProj; uniform vec3 uLo, uSpan, uUp; uniform float uMirror, uFloor;
  out vec3 vN; out vec3 vW; out float vV; out float vV2; out float vM; out float vH;
  void main() {
    vec3 p = uLo + aPos * uSpan; vec3 n = aNrm;
    float h = dot(p, uUp) - uFloor;
    if (uMirror > 0.5) { p -= 2.0 * h * uUp; n -= 2.0 * dot(n, uUp) * uUp; }
    vW = p; vN = n; vV = aVal; vV2 = aVal2; vM = aMat; vH = h;
    gl_Position = uProj * uView * vec4(p, 1.0);
  }`;

  const ENV = `
  uniform vec3 uUp, uFwd;
  /* the studio as seen in a reflection: dark walls, an overhead softbox, a key softbox and rim strips */
  vec3 studioEnv(vec3 r, float blur) {
    vec3 z = uUp, x = uFwd, y = cross(z, x);
    float rz = dot(r, z), rx = dot(r, x), ry = dot(r, y);
    vec3 c = mix(vec3(0.004, 0.005, 0.007), vec3(0.022, 0.026, 0.034), smoothstep(-0.25, 0.7, rz));
    float s = 0.035 + blur;
    if (rz > 0.04) {
      vec2 uv = vec2(rx, ry) / rz;
      c += vec3(3.0, 3.1, 3.3) * smoothstep(0.78 + s, 0.78 - s, abs(uv.x)) * smoothstep(0.30 + s, 0.30 - s, abs(uv.y));
    }
    float ay = abs(ry);
    if (ay > 0.04) {
      vec2 uv = vec2(rx, rz) / ay;
      c += vec3(1.3, 1.6, 2.0) * smoothstep(1.25 + s, 1.25 - s, abs(uv.x)) * smoothstep(0.07 + s, 0.07 - s, abs(uv.y - 0.12));
    }
    if (rx < -0.04) {
      vec2 uv = vec2(ry, rz) / (-rx);
      c += vec3(1.9, 1.85, 1.75) * smoothstep(0.38 + s, 0.38 - s, abs(uv.x + 0.6)) * smoothstep(0.24 + s, 0.24 - s, abs(uv.y - 0.5));
    }
    return c;
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec3 vN; in vec3 vW; in float vV; in float vV2; in float vM; in float vH;
  uniform sampler2D uMap; uniform vec3 uEye; uniform float uLit, uMirror, uStudio, uExposure, uSplit, uSide;
  ${ENV}
  out vec4 o;
  void main() {
    /* split view: left of the divider the first field (CFD), right of it the second (the model);
       an item can also be kept to one side (streamlines of CFD on the left, of the model on the right) */
    bool right = uSplit >= 0.0 && gl_FragCoord.x > uSplit;
    if (uSplit >= 0.0 && ((uSide < -0.5 && right) || (uSide > 0.5 && !right))) discard;
    vec3 srgb = texture(uMap, vec2(clamp(right ? vV2 : vV, 0.0, 1.0), 0.5)).rgb;
    float a = 1.0;
    if (uMirror > 0.5) a = 0.30 * exp(-max(vH, 0.0) * 1.4);
    if (uLit < 0.5) { o = vec4(srgb, a); return; }
    vec3 base = pow(srgb, vec3(2.2));
    vec3 n = normalize(vN); vec3 v = normalize(uEye - vW);
    if (dot(n, v) < 0.0) n = -n;
    if (uStudio < 0.5) {
      vec3 l1 = normalize(vec3(-0.4, 0.8, 0.6)), l2 = normalize(vec3(0.7, 0.3, -0.6));
      float d = 0.55 * max(dot(n, l1), 0.0) + 0.25 * max(dot(n, l2), 0.0);
      float spec = pow(max(dot(reflect(-l1, n), v), 0.0), 40.0) * 0.18;
      o = vec4(srgb * (0.4 + d) + vec3(spec), a);
      return;
    }
    vec3 kd = base; float f0 = 0.04, coat = 1.0, blur = 0.0; vec3 tint = vec3(1.0);
    if (vM > 1.5) { kd = vec3(0.04); f0 = 0.85; tint = vec3(0.70, 0.71, 0.74); blur = 0.06; }
    else if (vM > 0.5) { kd = vec3(0.012); f0 = 0.03; coat = 0.5; blur = 0.35; }
    vec3 side = cross(uUp, uFwd);
    vec3 lk = normalize(-uFwd * 0.55 + uUp * 0.75 - side * 0.45), lf = normalize(uFwd * 0.25 + uUp * 0.35 + side * 0.9);
    float up = dot(n, uUp);
    vec3 amb = mix(vec3(0.045, 0.05, 0.06), vec3(0.20, 0.22, 0.26), up * 0.5 + 0.5);
    vec3 col = kd * (amb + vec3(1.0, 0.97, 0.92) * 0.80 * max(dot(n, lk), 0.0) + vec3(0.8, 0.86, 0.96) * 0.28 * max(dot(n, lf), 0.0) + 0.12);
    vec3 r = reflect(-v, n);
    float fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    col += studioEnv(r, blur) * fr * coat * tint;
    col = vec3(1.0) - exp(-col * uExposure);
    o = vec4(pow(col, vec3(1.0 / 2.2)), a);
  }`;

  /* the floor: a large quad on the floor plane with the turntable, its lit rim and the contact shadow */
  const FLOOR_VS = `#version 300 es
  in vec2 aQ;
  uniform mat4 uView, uProj; uniform vec3 uCenter, uUp, uFwd; uniform float uSize;
  out vec2 vQ;
  void main() {
    vec3 side = cross(uUp, uFwd);
    vQ = aQ * uSize;
    vec3 p = uCenter + uFwd * vQ.x + side * vQ.y;
    gl_Position = uProj * uView * vec4(p, 1.0);
  }`;
  const FLOOR_FS = `#version 300 es
  precision highp float;
  in vec2 vQ;
  uniform vec2 uHalf, uOff; uniform float uR, uSize;
  out vec4 o;
  void main() {
    float r = length(vQ);
    vec3 horizon = vec3(0.030, 0.033, 0.040);   /* the background at eye level, so the floor melts into it */
    vec3 c = vec3(0.020, 0.022, 0.027) * (1.0 + 1.2 * exp(-r * r / (uR * uR * 1.6)));
    float a = 0.80;
    if (r < uR) { c = vec3(0.014, 0.015, 0.019) * (1.0 + 1.4 * exp(-r * r / (uR * uR * 0.7))); a = 0.84; }
    c += vec3(0.30, 0.31, 0.33) * 0.55 * smoothstep(uR * 0.010, 0.0, abs(r - uR));   /* a thin neutral turntable line */
    vec2 d = max(abs(vQ - uOff) - uHalf, 0.0);
    float sd = length(d), sc = max(uHalf.x, uHalf.y);
    c *= 1.0 - 0.78 * exp(-sd * 9.0 / sc);
    float far = smoothstep(0.12 * uSize, 0.85 * uSize, r);
    c = mix(c, horizon, far);
    a = mix(a, 1.0, far);
    o = vec4(pow(c, vec3(1.0 / 2.2)), a);
  }`;

  /* the background: a soft vertical gradient with a glow behind the model */
  const BG_VS = `#version 300 es
  in vec2 aQ; out vec2 vS;
  void main() { vS = aQ; gl_Position = vec4(aQ, 0.999, 1.0); }`;
  const BG_FS = `#version 300 es
  precision highp float;
  in vec2 vS; uniform float uStudio;
  out vec4 o;
  void main() {
    if (uStudio < 0.5) { o = vec4(0.066, 0.075, 0.090, 1.0); return; }
    vec3 top = vec3(0.007, 0.008, 0.010), mid = vec3(0.030, 0.033, 0.040);
    vec3 c = mix(mid, top, smoothstep(-0.1, 1.0, vS.y));
    c += vec3(0.016, 0.019, 0.024) * exp(-dot(vS * vec2(0.9, 1.6), vS * vec2(0.9, 1.6)) * 1.6);
    o = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
  }`;

  function compile(gl, src, type) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, vs, gl.VERTEX_SHADER));
    gl.attachShader(p, compile(gl, fs, gl.FRAGMENT_SHADER));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const info = gl.getActiveUniform(p, i); u[info.name] = gl.getUniformLocation(p, info.name); }
    return { p, u };
  }

  function normals(pos, idx) {
    const n = new Float32Array(pos.length);
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      n[a] += nx; n[a + 1] += ny; n[a + 2] += nz;
      n[b] += nx; n[b + 1] += ny; n[b + 2] += nz;
      n[c] += nx; n[c + 1] += ny; n[c + 2] += nz;
    }
    for (let i = 0; i < n.length; i += 3) {
      const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
      n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
    }
    return n;
  }

  function Viewer(canvas, opts = {}) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL 2 is not available in this browser");
    const mesh = program(gl, VS, FS), floor = program(gl, FLOOR_VS, FLOOR_FS), bg = program(gl, BG_VS, BG_FS);
    const A = { pos: gl.getAttribLocation(mesh.p, "aPos"), nrm: gl.getAttribLocation(mesh.p, "aNrm"),
      val: gl.getAttribLocation(mesh.p, "aVal"), val2: gl.getAttribLocation(mesh.p, "aVal2"),
      mat: gl.getAttribLocation(mesh.p, "aMat") };
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const quadVao = attrQuad(floor.p), bgVao = attrQuad(bg.p);
    function attrQuad(p) {
      const v = gl.createVertexArray();
      gl.bindVertexArray(v);
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      const l = gl.getAttribLocation(p, "aQ");
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      return v;
    }
    const maps = {};
    function mapTex(name, stops) {
      if (maps[name]) return maps[name];
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, rampTexture(stops));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return (maps[name] = t);
    }

    let items = [];
    let cam = { yaw: -0.6, pitch: 0.35, dist: 3, target: [0, 0, 0], up: [0, 1, 0], radius: 1 };
    let stage = { floorH: 0, center: [0, 0, 0], half: [1, 0.5], off: [0, 0], R: 2 };
    let home = null, auto = !!opts.autoRotate, studio = opts.studio !== false, raf = 0, dirty = true, last = 0;
    let split = null;          /* the divider of the split view, as a fraction of the width, or null */

    function buffer(data, target = gl.ARRAY_BUFFER) {
      const b = gl.createBuffer();
      gl.bindBuffer(target, b);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return b;
    }
    function clear() {
      items.forEach(it => { gl.deleteVertexArray(it.vao); it.bufs.forEach(b => gl.deleteBuffer(b)); });
      items = [];
    }
    /* mesh: {pos: Uint16Array, idx: Uint32Array, lo, hi, vals: Float32Array 0..1, vals2 (the split view's right
       side, default vals), side (-1 left only, 1 right only, in the split view), stops, mapName, lit, mat: Uint8Array} */
    function addMesh(m) {
      const n = m.pos.length / 3, P = new Float32Array(m.pos.length), span = [0, 1, 2].map(k => m.hi[k] - m.lo[k]);
      for (let i = 0; i < m.pos.length; i++) P[i] = m.lo[i % 3] + (m.pos[i] / 65535) * span[i % 3];
      const N = m.idx ? normals(P, m.idx) : new Float32Array(m.pos.length);
      const vao = gl.createVertexArray(), bufs = [];
      gl.bindVertexArray(vao);
      bufs.push(buffer(m.pos));
      gl.enableVertexAttribArray(A.pos);
      gl.vertexAttribPointer(A.pos, 3, gl.UNSIGNED_SHORT, true, 0, 0);
      bufs.push(buffer(N));
      gl.enableVertexAttribArray(A.nrm);
      gl.vertexAttribPointer(A.nrm, 3, gl.FLOAT, false, 0, 0);
      const vb = buffer(m.vals);
      bufs.push(vb);
      gl.enableVertexAttribArray(A.val);
      gl.vertexAttribPointer(A.val, 1, gl.FLOAT, false, 0, 0);
      let vb2 = null;
      if (A.val2 >= 0) {
        vb2 = m.vals2 ? buffer(m.vals2) : vb;
        if (m.vals2) bufs.push(vb2);
        gl.bindBuffer(gl.ARRAY_BUFFER, vb2);
        gl.enableVertexAttribArray(A.val2);
        gl.vertexAttribPointer(A.val2, 1, gl.FLOAT, false, 0, 0);
      }
      if (A.mat >= 0) {
        if (m.mat) {
          bufs.push(buffer(m.mat));
          gl.enableVertexAttribArray(A.mat);
          gl.vertexAttribPointer(A.mat, 1, gl.UNSIGNED_BYTE, false, 0, 0);
        } else {
          gl.disableVertexAttribArray(A.mat);
          gl.vertexAttrib1f(A.mat, 0);
        }
      }
      if (m.idx) bufs.push(buffer(m.idx, gl.ELEMENT_ARRAY_BUFFER));
      gl.bindVertexArray(null);
      const it = { vao, vb, bufs, count: m.idx ? m.idx.length : n, mode: m.idx ? gl.TRIANGLES : gl.LINES, indexed: !!m.idx,
        lo: m.lo, span, map: mapTex(m.mapName, m.stops), lit: m.lit !== false, hasMat: !!m.mat, reflect: m.reflect !== false,
        side: m.side || 0 };
      items.push(it);
      dirty = true;
      return it;
    }
    function setValues(it, vals) {
      gl.bindBuffer(gl.ARRAY_BUFFER, it.vb);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, vals);
      dirty = true;
    }
    /* frame the model; foot: the bounding box of the part that stands on the floor (for its shadow) */
    function frame(lo, hi, up, foot) {
      cam.target = [0, 1, 2].map(k => (lo[k] + hi[k]) / 2);
      cam.radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;
      cam.up = up || [0, 1, 0];
      cam.dist = cam.radius * 2.6;
      const u = cam.up, f = [1, 0, 0], s = cross(u, f);
      const fl = foot || { lo, hi };
      stage.floorH = dot(fl.lo, u) - (foot ? 0.0 : 0.04 * cam.radius);
      const c = [0, 1, 2].map(k => (fl.lo[k] + fl.hi[k]) / 2);
      const h = dot(c, u) - stage.floorH;
      stage.center = [c[0] - u[0] * h, c[1] - u[1] * h, c[2] - u[2] * h];
      const ext = [0, 1, 2].map(k => (fl.hi[k] - fl.lo[k]) / 2);
      stage.half = [Math.abs(dot(ext, f)), Math.abs(ext[0] * s[0]) + Math.abs(ext[1] * s[1]) + Math.abs(ext[2] * s[2])];
      stage.off = [0, 0];
      stage.R = Math.max(stage.half[0], stage.half[1]) * 1.35;
      home = { yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist };
      dirty = true;
    }
    function eye() {
      const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch), cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), t = cam.target;
      if (cam.up[2] === 1) return [t[0] + cam.dist * cp * cy, t[1] + cam.dist * cp * sy, t[2] + cam.dist * sp];
      return [t[0] + cam.dist * cp * sy, t[1] + cam.dist * sp, t[2] + cam.dist * cp * cy];
    }
    function drawItems(V, P, e, mirror) {
      gl.useProgram(mesh.p);
      const u = mesh.u;
      gl.uniformMatrix4fv(u.uView, false, V);
      gl.uniformMatrix4fv(u.uProj, false, P);
      gl.uniform3fv(u.uEye, e);
      gl.uniform3fv(u.uUp, cam.up);
      gl.uniform3fv(u.uFwd, [1, 0, 0]);
      gl.uniform1f(u.uFloor, stage.floorH);
      gl.uniform1f(u.uMirror, mirror ? 1 : 0);
      gl.uniform1f(u.uStudio, studio ? 1 : 0);
      gl.uniform1f(u.uExposure, 1.35);
      gl.uniform1f(u.uSplit, split == null ? -1 : split * canvas.width);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(u.uMap, 0);
      for (const it of items) {
        if (mirror && !it.reflect) continue;
        gl.uniform1f(u.uSide, it.side);
        gl.uniform3fv(u.uLo, it.lo);
        gl.uniform3fv(u.uSpan, it.span);
        gl.uniform1f(u.uLit, it.lit ? 1 : 0);
        gl.bindTexture(gl.TEXTURE_2D, it.map);
        gl.bindVertexArray(it.vao);
        if (!it.hasMat && A.mat >= 0) gl.vertexAttrib1f(A.mat, 0);
        if (it.indexed) gl.drawElements(it.mode, it.count, gl.UNSIGNED_INT, 0);
        else gl.drawArrays(it.mode, 0, it.count);
      }
      gl.bindVertexArray(null);
    }
    function draw() {
      const dpr = Math.min(global.devicePixelRatio || 1, 2);
      const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.066, 0.075, 0.090, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const e = eye(), V = M.lookAt(e, cam.target, cam.up), P = M.persp(0.62, w / h, cam.radius * 0.02, cam.radius * 40);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(bg.p);
      gl.uniform1f(bg.u.uStudio, studio ? 1 : 0);
      gl.bindVertexArray(bgVao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.enable(gl.DEPTH_TEST);
      if (studio) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        drawItems(V, P, e, true);                         /* the reflection in the floor */
        gl.useProgram(floor.p);
        const u = floor.u;
        gl.uniformMatrix4fv(u.uView, false, V);
        gl.uniformMatrix4fv(u.uProj, false, P);
        gl.uniform3fv(u.uCenter, stage.center);
        gl.uniform3fv(u.uUp, cam.up);
        gl.uniform3fv(u.uFwd, [1, 0, 0]);
        gl.uniform1f(u.uSize, cam.radius * 26);
        gl.uniform2fv(u.uHalf, stage.half);
        gl.uniform2fv(u.uOff, stage.off);
        gl.uniform1f(u.uR, stage.R);
        gl.bindVertexArray(quadVao);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.disable(gl.BLEND);
      }
      drawItems(V, P, e, false);
    }
    function loop(t) {
      raf = requestAnimationFrame(loop);
      const dt = last ? Math.min(0.05, (t - last) / 1000) : 0;
      last = t;
      if (auto && !drag) { cam.yaw += dt * 0.32; dirty = true; }
      if (dirty) { draw(); dirty = false; }
    }
    let drag = null;
    canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => {
      if (!drag) return;
      cam.yaw -= (e.clientX - drag.x) * 0.008;
      cam.pitch = Math.max(studio ? 0.02 : -1.45, Math.min(1.45, cam.pitch + (e.clientY - drag.y) * 0.008));
      drag = { x: e.clientX, y: e.clientY };
      dirty = true;
    });
    canvas.addEventListener("pointerup", () => { drag = null; });
    canvas.addEventListener("wheel", e => {
      e.preventDefault();
      cam.dist = Math.max(cam.radius * 0.8, Math.min(cam.radius * 8, cam.dist * Math.exp(e.deltaY * 0.0012)));
      dirty = true;
    }, { passive: false });
    canvas.addEventListener("dblclick", () => { if (home) Object.assign(cam, home); dirty = true; });
    raf = requestAnimationFrame(loop);

    return {
      gl, clear, addMesh, setValues, frame,
      setView(yaw, pitch, distScale) { cam.yaw = yaw; cam.pitch = pitch; if (distScale) cam.dist = cam.radius * distScale; home = { yaw, pitch, dist: cam.dist }; dirty = true; },
      setAuto(v) { auto = v; },
      setStudio(v) { studio = !!v; if (studio && cam.pitch < 0.02) cam.pitch = 0.05; dirty = true; },
      setSplit(frac) { split = frac == null ? null : Math.min(1, Math.max(0, frac)); dirty = true; },
      redraw() { dirty = true; },
      snapshot() { draw(); return canvas.toDataURL("image/png"); },
      stop() { cancelAnimationFrame(raf); clear(); },
    };
  }

  global.NFView3D = { Viewer, u16, u32, b64bytes, rampTexture };
})(window);
