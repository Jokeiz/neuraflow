/* Finite wings in the browser: the vortex lattice of neuraflow.wing3d (planar, flat panels turned by twist),
   coupled with the coefficient emulator's section lift and drag by the virtual twist method, the induced drag
   from a Glauert series, and the meshes the 3D viewer draws. Same method and checks as the Python module
   (docs/results/2026-11-16_finite_wings.md); the numbers agree with it to the printed digit for the same lattice. */
(function (global) {
  "use strict";
  const PI = Math.PI, D2R = PI / 180;

  function chordAt(w, eta) { return w.rootChord * (1 - (1 - w.taper) * Math.abs(eta)); }
  function geometry(w) {
    const s = w.span / 2, tanS = Math.tan(w.sweep * D2R), tanD = Math.tan(w.dihedral * D2R);
    return {
      s,
      xq: eta => Math.abs(eta) * s * tanS,
      zd: eta => Math.abs(eta) * s * tanD,
      twist: eta => -w.washout * Math.abs(eta) * D2R,            /* nose up positive, radians */
      chord: eta => chordAt(w, eta),
    };
  }
  /* a point on the flat reference surface (twist=false) or the twisted chord surface (twist=true) */
  function point(g, eta, xi, twist) {
    const c = g.chord(eta), xq = g.xq(eta), z0 = g.zd(eta), y = eta * g.s;
    const dx = -0.25 * c + xi * c, th = twist ? g.twist(eta) : 0;
    return [xq + dx * Math.cos(th), y, z0 - dx * Math.sin(th)];
  }
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = a => Math.hypot(a[0], a[1], a[2]);

  /* Biot Savart: velocity at p from a unit vortex segment a to b; core: a smoothing radius for streamlines */
  function seg(p, a, b, core) {
    const r1 = sub(p, a), r2 = sub(p, b), r0 = sub(b, a);
    const c = cross(r1, r2), c2 = dot(c, c), n1 = norm(r1), n2 = norm(r2);
    const l2 = dot(r0, r0);
    if (n1 < 1e-12 || n2 < 1e-12) return [0, 0, 0];
    const den = core ? c2 + core * core * l2 : c2;
    if (den <= 1e-10 * l2) return [0, 0, 0];
    const k = (dot(r0, mul(r1, 1 / n1)) - dot(r0, mul(r2, 1 / n2))) / (4 * PI * den);
    return mul(c, k);
  }
  function horseshoe(p, a, b, far, core) {
    const fa = [a[0] + far, a[1], a[2]], fb = [b[0] + far, b[1], b[2]];
    return add(add(seg(p, fa, a, core), seg(p, a, b, core)), seg(p, b, fb, core));
  }

  function luFactor(A, n) {
    const piv = new Int32Array(n);
    for (let i = 0; i < n; i++) piv[i] = i;
    for (let k = 0; k < n; k++) {
      let m = k, mv = Math.abs(A[k * n + k]);
      for (let i = k + 1; i < n; i++) { const v = Math.abs(A[i * n + k]); if (v > mv) { mv = v; m = i; } }
      if (m !== k) {
        for (let j = 0; j < n; j++) { const t = A[k * n + j]; A[k * n + j] = A[m * n + j]; A[m * n + j] = t; }
        const t = piv[k]; piv[k] = piv[m]; piv[m] = t;
      }
      const d = A[k * n + k];
      for (let i = k + 1; i < n; i++) {
        const f = (A[i * n + k] /= d);
        if (f !== 0) for (let j = k + 1; j < n; j++) A[i * n + j] -= f * A[k * n + j];
      }
    }
    return { A, piv, n };
  }
  function luSolve(F, b) {
    const { A, piv, n } = F, x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = b[piv[i]];
    for (let i = 0; i < n; i++) { let s = x[i]; for (let j = 0; j < i; j++) s -= A[i * n + j] * x[j]; x[i] = s; }
    for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let j = i + 1; j < n; j++) s -= A[i * n + j] * x[j]; x[i] = s / A[i * n + i]; }
    return x;
  }

  /* the lattice and its factorised influence matrix for one wing */
  function Lattice(w, ns = 36, nc = 3) {
    const g = geometry(w), N = ns * nc;
    const eta = Array.from({ length: ns + 1 }, (_, i) => -Math.cos(PI * i / ns));
    const xi = Array.from({ length: nc + 1 }, (_, j) => j / nc);
    const flat = eta.map(e => xi.map(x => point(g, e, x, false)));
    const tw = eta.map(e => xi.map(x => point(g, e, x, true)));
    const ba = [], bb = [], cp = [], nrm = [], stripOf = new Int32Array(N), axis = [];
    for (let i = 0; i < ns; i++) {
      for (let j = 0; j < nc; j++) {
        const A = flat[i][j], B = flat[i + 1][j], C = flat[i + 1][j + 1], Dd = flat[i][j + 1];
        ba.push(add(A, mul(sub(Dd, A), 0.25))); bb.push(add(B, mul(sub(C, B), 0.25)));
        cp.push(mul(add(add(A, mul(sub(Dd, A), 0.75)), add(B, mul(sub(C, B), 0.75))), 0.5));
        const n = cross(sub(tw[i + 1][j + 1], tw[i][j]), sub(tw[i + 1][j], tw[i][j + 1]));
        nrm.push(mul(n, 1 / norm(n)));
        stripOf[i * nc + j] = i;
      }
      const ax = sub(bb[i * nc], ba[i * nc]);
      axis.push(mul(ax, 1 / norm(ax)));
    }
    const far = 1000 * w.span, Amat = new Float64Array(N * N);
    for (let m = 0; m < N; m++) for (let k = 0; k < N; k++) Amat[m * N + k] = dot(horseshoe(cp[m], ba[k], bb[k], far, 0), nrm[m]);
    const F = luFactor(Amat, N);
    const etaC = eta.slice(0, ns).map((e, i) => 0.5 * (e + eta[i + 1]));
    const chord = etaC.map(e => g.chord(e)), dy = eta.slice(1).map((e, i) => (e - eta[i]) * g.s);
    const area = w.span * w.rootChord * (1 + w.taper) / 2, AR = w.span * w.span / area;
    /* Glauert series on the strip centres: least squares by the normal equations */
    const M = Math.min(Math.max(Math.floor(ns / 2), 3), 21);
    const th = etaC.map(e => Math.acos(Math.max(-1, Math.min(1, -e))));
    const G = th.map(t => Array.from({ length: M }, (_, k) => Math.sin((k + 1) * t)));
    const GtG = new Float64Array(M * M);
    for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) { let s = 0; for (let i = 0; i < ns; i++) s += G[i][a] * G[i][b]; GtG[a * M + b] = s; }
    const Gf = luFactor(GtG, M);
    return { w, g, ns, nc, N, ba, bb, cp, nrm, stripOf, axis, far, F, etaC, chord, dy, area, AR, G, Gf, M, flat };
  }

  function rotate(v, k, a) {
    const c = Math.cos(a), s = Math.sin(a), kv = cross(k, v), kd = dot(k, v);
    return [v[0] * c + kv[0] * s + k[0] * kd * (1 - c), v[1] * c + kv[1] * s + k[1] * kd * (1 - c), v[2] * c + kv[2] * s + k[2] * kd * (1 - c)];
  }

  function solveLattice(L, alphaDeg, vtwist) {
    const a = alphaDeg * D2R, vinf = [Math.cos(a), 0, Math.sin(a)], rhs = new Float64Array(L.N);
    for (let m = 0; m < L.N; m++) {
      const i = L.stripOf[m], n = vtwist ? rotate(L.nrm[m], L.axis[i], vtwist[i]) : L.nrm[m];
      rhs[m] = -dot(n, vinf);
    }
    const gam = luSolve(L.F, rhs), sg = new Float64Array(L.ns);
    for (let m = 0; m < L.N; m++) sg[L.stripOf[m]] += gam[m];
    let lift = 0;
    for (let i = 0; i < L.ns; i++) lift += sg[i] * L.dy[i];
    const CL = 2 * lift / L.area;
    const Gt = new Float64Array(L.M);
    for (let k = 0; k < L.M; k++) { let s = 0; for (let i = 0; i < L.ns; i++) s += L.G[i][k] * sg[i]; Gt[k] = s; }
    const An = luSolve(L.Gf, Gt);
    let delta = 0;
    for (let k = 1; k < L.M; k++) delta += (k + 1) * (An[k] / An[0]) * (An[k] / An[0]);
    if (!isFinite(delta)) delta = 0;
    const CDi = CL * CL * (1 + delta) / (PI * L.AR);
    const cl = Array.from(sg, (v, i) => 2 * v / L.chord[i]);
    return { gam, sg, CL, CDi, delta, cl };
  }

  /* fly the wing at an incidence with the emulator's sections (virtual twist coupling) */
  function solve(L, emu, alphaDeg, opts = {}) {
    const w = L.w, nu = opts.nu || 1.56e-5, U = w.speed;
    const re = L.chord.map(c => U * c / nu);
    let vt = new Float64Array(L.ns), sol, aeff, sec, it = 0, conv = false;
    while (it < (opts.maxIter || 60)) {
      it++;
      sol = solveLattice(L, alphaDeg, vt);
      aeff = sol.cl.map((c, i) => (c / (2 * PI) - vt[i]) / D2R);
      sec = aeff.map((a, i) => emu.predict(w.digits, a, re[i], false));
      let worst = 0;
      const next = new Float64Array(L.ns);
      for (let i = 0; i < L.ns; i++) {
        const d = sec[i].cl - sol.cl[i];
        worst = Math.max(worst, Math.abs(d));
        next[i] = vt[i] + 0.9 * d / (2 * PI);
      }
      if (worst < 2e-5) { conv = true; break; }
      vt = next;
    }
    let cdp = 0;
    for (let i = 0; i < L.ns; i++) cdp += sec[i].cd * L.chord[i] * L.dy[i];
    const CDp = cdp / L.area, CD = sol.CDi + CDp;
    const box = emu.box;
    const inRange = aeff.map((a, i) => a >= box.aoa_deg[0] && a <= box.aoa_deg[1] && Math.log10(re[i]) >= box.log10_reynolds[0] && Math.log10(re[i]) <= box.log10_reynolds[1]);
    return { alpha: alphaDeg, CL: sol.CL, CDi: sol.CDi, CDp, CD, LD: sol.CL / CD, e: 1 / (1 + sol.delta), iterations: it, converged: conv,
      strips: { eta: L.etaC, y: L.etaC.map(e => e * L.g.s), chord: L.chord, re, aeff, cl: sol.cl, cd: sec.map(s => s.cd), inRange },
      allInRange: inRange.every(Boolean), gam: sol.gam };
  }

  function atLift(L, emu, clTarget, opts = {}) {
    let a0 = opts.alpha0 != null ? opts.alpha0 : 2, a1 = a0 + 1;
    let r0 = solve(L, emu, a0, opts), r1 = solve(L, emu, a1, opts);
    for (let k = 0; k < 25; k++) {
      const f0 = r0.CL - clTarget, f1 = r1.CL - clTarget;
      if (Math.abs(f1) < 1e-5 || f1 === f0) return r1;
      const a2 = a1 - f1 * (a1 - a0) / (f1 - f0);
      a0 = a1; r0 = r1; a1 = Math.max(-6, Math.min(16, a2)); r1 = solve(L, emu, a1, opts);
    }
    return r1;
  }

  /* velocity per unit speed at p, with a vortex core so that streamlines can pass near the trailing legs */
  function velocity(L, res, p, core) {
    const a = res.alpha * D2R;
    let v = [Math.cos(a), 0, Math.sin(a)];
    for (let k = 0; k < L.N; k++) v = add(v, mul(horseshoe(p, L.ba[k], L.bb[k], L.far, core), res.gam[k]));
    return v;
  }
  /* streamlines from seeds just outboard of each tip, a little ahead of the leading edge: they wrap round the
     trailing vortex, the swirl that the induced drag pays for */
  function tipStreamlines(L, res, nSeeds = 6, steps = 260) {
    const s = L.g.s, ct = L.g.chord(1), xle = L.g.xq(1) - 0.25 * ct, z0 = L.g.zd(1);
    const core = 0.04 * ct, h = 0.06 * ct, lines = [];
    for (const side of [-1, 1]) {
      for (let k = 0; k < nSeeds; k++) {
        const ang = 2 * PI * k / nSeeds, r = 0.18 * ct;
        let p = [xle - 0.4 * ct, side * (s + r * Math.cos(ang) * 0.6), z0 + r * Math.sin(ang)];
        const pts = [p];
        for (let n = 0; n < steps; n++) {
          const v1 = velocity(L, res, p, core), m1 = add(p, mul(v1, h * 0.5));
          const v2 = velocity(L, res, m1, core);
          p = add(p, mul(v2, h));
          pts.push(p);
          if (p[0] > xle + 6 * ct) break;
        }
        lines.push(pts);
      }
    }
    return lines;
  }

  /* meshes for NFView3D: the wing's skin coloured by the local loading, its trailing legs and tip streamlines.
     Viewer axes: x along the free stream, y up, z along the span. */
  function meshes(L, res, opts = {}) {
    const w = L.w, g = L.g, loop = NACA.coordinates(w.digits).loop;      /* closed section outline, chord units */
    const nSpan = opts.nSpan || 61, pts = [], val = [], lineP = [];
    const etas = Array.from({ length: nSpan }, (_, i) => -Math.cos(PI * i / (nSpan - 1)));
    const st = res.strips, cbar = L.area / w.span;
    const load = st.cl.map((c, i) => c * st.chord[i] / cbar), lmax = Math.max(...load, 1e-9);
    const loadAt = e => {
      const E = st.eta;
      if (e <= E[0]) return load[0]; if (e >= E[E.length - 1]) return load[load.length - 1];
      let i = 0; while (E[i + 1] < e) i++;
      const t = (e - E[i]) / (E[i + 1] - E[i]); return load[i] * (1 - t) + load[i + 1] * t;
    };
    for (const e of etas) {
      const c = g.chord(e), xq = g.xq(e), z0 = g.zd(e), th = g.twist(e), y = e * g.s;
      const v = loadAt(e) / lmax;
      for (const q of loop) {
        const dx = -0.25 * c + q.x * c, dz = q.y * c;
        const X = xq + dx * Math.cos(th) + dz * Math.sin(th), Z = z0 - dx * Math.sin(th) + dz * Math.cos(th);
        pts.push([X, Z, y]);
        val.push(v);
      }
    }
    const nl = loop.length, idx = [];
    for (let i = 0; i < nSpan - 1; i++) for (let j = 0; j < nl - 1; j++) {
      const a = i * nl + j, b = a + 1, c = a + nl, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
    /* trailing legs from every fourth strip edge, five chords long, and the tip streamlines */
    const te = Array.from({ length: L.ns + 1 }, (_, i) => -Math.cos(PI * i / L.ns));
    te.forEach((e, i) => {
      if (i % 4 && i !== L.ns) return;
      const p = point(g, e, 1, true);
      lineP.push([p[0], p[2], p[1]], [p[0] + 5 * w.rootChord, p[2], p[1]]);
    });
    const stream = opts.streamlines === false ? [] : tipStreamlines(L, res);
    stream.forEach(s => { for (let k = 0; k < s.length - 1; k++) lineP.push([s[k][0], s[k][2], s[k][1]], [s[k + 1][0], s[k + 1][2], s[k + 1][1]]); });
    return { skin: { pts, val, idx }, lines: lineP };
  }

  global.NFWing = { Lattice, solve, atLift, meshes, chordAt };
})(window);
