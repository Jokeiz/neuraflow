/* The coefficient emulator in the browser: the same Gaussian process posterior as
   neuraflow.surrogate.emulator (Matern 5/2, one length scale per input, white noise), built from
   the artefact's training rows. Means are available at once from the exported weights; the
   Cholesky factor for the predictive spread is computed once, after the first paint. */
(function (global) {
  "use strict";

  function makeGP(g) {
    const n = g.X.length, d = g.X[0].length;
    const Z = new Float64Array(n * d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) Z[i * d + j] = (g.X[i][j] - g.x_mean[j]) / g.x_scale[j];
    const ls = g.length_scales, s2 = g.signal_var, SQ5 = Math.sqrt(5);
    const alpha = Float64Array.from(g.alpha);
    let L = null;

    function kvec(zq) {
      const k = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let r2 = 0;
        for (let j = 0; j < d; j++) { const t = (zq[j] - Z[i * d + j]) / ls[j]; r2 += t * t; }
        const s = SQ5 * Math.sqrt(r2);
        k[i] = s2 * (1 + s + s * s / 3) * Math.exp(-s);
      }
      return k;
    }

    function factor() {
      if (L) return;
      const K = new Float64Array(n * n);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) {
          let r2 = 0;
          for (let c = 0; c < d; c++) { const t = (Z[i * d + c] - Z[j * d + c]) / ls[c]; r2 += t * t; }
          const s = SQ5 * Math.sqrt(r2);
          const v = s2 * (1 + s + s * s / 3) * Math.exp(-s);
          K[i * n + j] = v; K[j * n + i] = v;
        }
        K[i * n + i] += g.noise_var;
      }
      for (let j = 0; j < n; j++) {               /* in place Cholesky, lower triangle */
        let s = K[j * n + j];
        for (let k = 0; k < j; k++) s -= K[j * n + k] * K[j * n + k];
        const ljj = Math.sqrt(Math.max(s, 1e-300));
        K[j * n + j] = ljj;
        for (let i = j + 1; i < n; i++) {
          let t = K[i * n + j];
          for (let k = 0; k < j; k++) t -= K[i * n + k] * K[j * n + k];
          K[i * n + j] = t / ljj;
        }
      }
      L = K;
    }

    function predict(x, wantSd) {
      const zq = x.map((v, j) => (v - g.x_mean[j]) / g.x_scale[j]);
      const k = kvec(zq);
      let m = 0;
      for (let i = 0; i < n; i++) m += k[i] * alpha[i];
      const out = { mean: g.y_mean + g.y_std * m };
      if (wantSd) {
        factor();
        const v = new Float64Array(n);              /* forward substitution L v = k */
        let q = 0;
        for (let i = 0; i < n; i++) {
          let t = k[i];
          for (let c = 0; c < i; c++) t -= L[i * n + c] * v[c];
          v[i] = t / L[i * n + i];
          q += v[i] * v[i];
        }
        out.sd = g.y_std * Math.sqrt(Math.max(s2 + g.noise_var - q, 1e-12));
      }
      return out;
    }
    return { predict, factor, n };
  }

  function features(digits, aoa, reynolds) {
    const [mc, mp] = NACA.maxCamber(digits, 2001);
    return [aoa, Math.log10(reynolds), digits[digits.length - 1] / 100, mc, mp, digits.length === 3 ? 1 : 0];
  }

  function Emulator(art) {
    const lcd = makeGP(art.log_cd), cl = makeGP(art.cl);
    const q = art.q;
    function inRange(x) {
      return art.features.every((f, i) => x[i] >= art.box[f][0] - 1e-9 && x[i] <= art.box[f][1] + 1e-9);
    }
    function predict(digits, aoa, re, withBounds = true) {
      const x = features(digits, aoa, re);
      const a = lcd.predict(x, withBounds), b = cl.predict(x, withBounds);
      const cd = Math.exp(a.mean), out = { cl: b.mean, cd, ld: b.mean / cd, inRange: inRange(x) };
      if (withBounds) {
        out.cd_lo = Math.exp(a.mean + q.cd_lo * a.sd); out.cd_hi = Math.exp(a.mean + q.cd_hi * a.sd);
        out.cl_lo = b.mean + q.cl_lo * b.sd; out.cl_hi = b.mean + q.cl_hi * b.sd;
        out.ld_lo = out.cl_lo >= 0 ? out.cl_lo / out.cd_hi : out.cl_lo / out.cd_lo;
        out.ld_hi = out.cl_hi >= 0 ? out.cl_hi / out.cd_lo : out.cl_hi / out.cd_hi;
      }
      return out;
    }
    return { predict, warm() { lcd.factor(); cl.factor(); }, name: art.name, box: art.box, features: art.features };
  }

  global.NFEmulator = { Emulator, features };
})(window);
