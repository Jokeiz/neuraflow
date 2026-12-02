/* NACA four and five digit sections, a port of neuraflow.geometry.naca (itself the AirfRANS
   generator), for drawing sections and for the emulator's inputs in the browser. */
(function (global) {
  "use strict";

  function thickness(t, x) {
    return 5 * t * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
  }

  function fiveDigitM(xf) {
    let m = 0.5;
    for (let i = 0; i < 200; i++) {
      const f = m * (1 - Math.sqrt(m / 3)) - xf;
      const df = 1 - 1.5 * Math.sqrt(m / 3);
      const n = Math.max(m - f / df, 0);
      if (Math.abs(n - m) <= 1e-15) { m = n; break; }
      m = n;
    }
    return m;
  }

  /* mean line as a function x -> [ordinate, slope], for camber params [M, P] or [L, P, Q] */
  function camberFn(params) {
    if (params.length === 2) {
      const m = params[0] / 100, p = params[1] / 10;
      if (p === 0) return x => [0, -2 * m * x];
      if (p === 1) return x => [0, 2 * m * (1 - x)];
      return x => (x < p
        ? [(m / (p * p)) * (2 * p * x - x * x), (2 * m / (p * p)) * (p - x)]
        : [(m / ((1 - p) ** 2)) * ((1 - 2 * p) + 2 * p * x - x * x), (2 * m / ((1 - p) ** 2)) * (p - x)]);
    }
    const [l, pp, q] = params;
    const cl = 0.15 * l, xf = pp / 20, m = fiveDigitM(xf);
    const r = (3 * m - 7 * m * m + 8 * m ** 3 - 4 * m ** 4) / Math.sqrt(m * (1 - m))
      - 1.5 * (1 - 2 * m) * (Math.PI / 2 - Math.asin(1 - 2 * m));
    const k1 = cl / r;
    if (q === 0) {
      return x => (x <= m
        ? [k1 * (x ** 3 - 3 * m * x * x + m * m * (3 - m) * x), k1 * (3 * x * x - 6 * m * x + m * m * (3 - m))]
        : [k1 * m ** 3 * (1 - x), -k1 * m ** 3]);
    }
    const k = (3 * (m - xf) ** 2 - m ** 3) / (1 - m) ** 3;
    return x => (x <= m
      ? [k1 * ((x - m) ** 3 - k * (1 - m) ** 3 * x - m ** 3 * x + m ** 3), k1 * (3 * (x - m) ** 2 - k * (1 - m) ** 3 - m ** 3)]
      : [k1 * (k * (x - m) ** 3 - k * (1 - m) ** 3 * x - m ** 3 * x + m ** 3), k1 * (3 * k * (x - m) ** 2 - k * (1 - m) ** 3 - m ** 3)]);
  }

  function split(digits) {
    return digits.length === 3 ? [digits.slice(0, 2), digits[2] / 100] : [digits.slice(0, 3), digits[3] / 100];
  }

  /* closed loop of {x, y}: upper surface from the trailing edge to the leading edge, then lower */
  function coordinates(digits, n = 240) {
    const [cp, t] = split(digits);
    const f = camberFn(cp);
    const up = [], lo = [];
    for (let i = 0; i <= n; i++) {
      const x = (1 - Math.cos(Math.PI * (1 - i / n))) / 2;
      const [yc, dyc] = f(x);
      const yt = thickness(t, x), th = Math.atan(dyc);
      up.push({ x: x - yt * Math.sin(th), y: yc + yt * Math.cos(th) });
      lo.push({ x: x + yt * Math.sin(th), y: yc - yt * Math.cos(th) });
    }
    return { upper: up, lower: lo, loop: up.concat(lo.slice(0, -1).reverse()) };
  }

  function meanLine(digits, n = 120) {
    const f = camberFn(split(digits)[0]);
    const out = [];
    for (let i = 0; i <= n; i++) { const x = i / n; out.push({ x, y: f(x)[0] }); }
    return out;
  }

  /* height and position of the mean line's highest point, as the emulator's inputs define them */
  function maxCamber(digits, n = 2001) {
    const f = camberFn(split(digits)[0]);
    let best = -Infinity, at = 0;
    for (let i = 0; i < n; i++) {
      const x = i / (n - 1), y = f(x)[0];
      if (y > best) { best = y; at = x; }
    }
    return [best, at];
  }

  function label(digits) {
    return "NACA " + digits.map(v => (Number.isInteger(v) ? String(v) : String(+v.toFixed(3)))).join(" ");
  }

  global.NACA = { thickness, camberFn, coordinates, meanLine, maxCamber, label };
})(window);
