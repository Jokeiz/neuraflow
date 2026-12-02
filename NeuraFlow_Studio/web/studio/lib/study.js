/* A design study that runs in the browser: the coefficient emulator screens every design, a
   cross entropy search steers towards the goal, requirements are held at the emulator's
   pessimistic bounds (the Studio's "calibrated" mode), and the shortlist is exported in the same
   format as scripts/run_emulator_study.py writes, so studio_app.py::verify_trials can solve it with
   OpenFOAM unchanged.

   NFStudy.run(emulator, spec, {onBatch, onDone}) -> {stop()} ; NFStudy.exportStudy(result) -> object */
(function (global) {
  "use strict";

  function rng(seed) {                       /* mulberry32: small, fast, repeatable */
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const PRIMES = [2, 3, 5, 7, 11, 13];
  function halton(i, b) { let f = 1, x = 0; while (i > 0) { f /= b; x += f * (i % b); i = Math.floor(i / b); } return x; }

  /* parameters of the search, in the order the unit cube uses */
  function params(spec) {
    const s = spec.space, tmin = 100 * (s.thickness_min || 0);
    const xx = [Math.max(s.xx[0], tmin), s.xx[1]];      /* thinner sections fail the requirement on geometry, cost nothing */
    const p = s.family === 4 ? [["M", s.m], ["P", s.p4], ["XX", xx]] : [["L", s.l], ["P", s.p5], ["XX", xx]];
    if (s.aoa[1] > s.aoa[0]) p.push(["aoa", s.aoa]);
    if (s.reynolds[1] > s.reynolds[0]) p.push(["logRe", [Math.log10(s.reynolds[0]), Math.log10(s.reynolds[1])]]);
    return p;
  }
  const r3 = v => Math.round(v * 1000) / 1000;

  function decode(spec, P, u) {
    const v = {};
    P.forEach(([k, [lo, hi]], j) => { v[k] = lo + (hi - lo) * u[j]; });
    const s = spec.space;
    const digits = s.family === 4 ? [r3(v.M), r3(v.P), r3(v.XX)] : [r3(v.L), r3(v.P), s.q || 0, r3(v.XX)];
    const aoa = r3(v.aoa != null ? v.aoa : s.aoa[0]);
    const re = v.logRe != null ? Math.pow(10, v.logRe) : s.reynolds[0];
    const prm = {};
    P.forEach(([k]) => { prm[k] = k === "logRe" ? re : r3(v[k]); });
    return { digits, aoa, re, params: prm };
  }

  /* score: larger is better; infeasible designs rank below every feasible one by how far off they are */
  function evaluate(emu, spec, d) {
    const p = emu.predict(d.digits, d.aoa, d.re, true);
    const c = spec.constraints, viol = [];
    if (c.cl_min != null) viol.push(Math.max(0, c.cl_min - p.cl_lo) / Math.max(Math.abs(c.cl_min), 0.1));
    if (c.cd_max != null) viol.push(Math.max(0, p.cd_hi - c.cd_max) / c.cd_max);
    const violation = viol.reduce((a, b) => a + b, 0) + (p.inRange ? 0 : 1);
    const obj = spec.objective === "max_ld" ? p.ld : spec.objective === "min_cd" ? -p.cd : p.cl;
    const feasible = violation === 0;
    return { p, violation, feasible, value: obj, score: feasible ? obj : -1e6 - 1e3 * violation };
  }

  function run(emu, spec, cb) {
    const P = params(spec), dim = P.length, N = spec.n_designs, batch = 25, nInit = Math.min(100, N);
    const r = rng(spec.seed || 1), t0 = performance.now();
    const trials = [], history = [];
    let best = null, stopped = false, i = 0;
    const shift = Array.from({ length: dim }, () => r());           /* scrambled Halton start */
    function propose() {
      if (i < nInit) return P.map((_, j) => (halton(i + 1, PRIMES[j]) + shift[j]) % 1);
      const pool = trials.slice().sort((a, b) => b.score - a.score).slice(0, Math.max(12, Math.round(0.06 * trials.length)));
      if (r() < 0.12) return P.map(() => r());                       /* keep exploring a little */
      const mu = new Array(dim).fill(0), sd = new Array(dim).fill(0);
      pool.forEach(t => t.u.forEach((x, j) => { mu[j] += x / pool.length; }));
      pool.forEach(t => t.u.forEach((x, j) => { sd[j] += (x - mu[j]) ** 2 / pool.length; }));
      const shrink = Math.max(0.35, 1 - trials.length / N);           /* narrow the search as it goes */
      const centre = r() < 0.5 ? mu : pool[Math.floor(r() * Math.min(pool.length, 4))].u;
      return centre.map((m, j) => Math.min(1, Math.max(0, m + gauss(r) * Math.max(Math.sqrt(sd[j]) * shrink, 0.01))));
    }
    function step() {
      if (stopped) return;
      const end = Math.min(N, i + batch);
      for (; i < end; i++) {
        const u = propose(), d = decode(spec, P, u), e = evaluate(emu, spec, d);
        const t = { number: i, u, ...d, ...e };
        trials.push(t);
        if (e.feasible && (!best || e.score > best.score)) best = t;
        history.push(best ? best.value : null);
      }
      cb.onBatch && cb.onBatch({ trials, best, done: i, total: N, seconds: (performance.now() - t0) / 1000 });
      if (i < N) setTimeout(step, 0);
      else {
        const res = { spec, trials, best, history, shortlist: shortlist(trials, spec.shortlist_size || 5, 0.05), seconds: (performance.now() - t0) / 1000, emulator: emu.name };
        cb.onDone && cb.onDone(res);
      }
    }
    setTimeout(step, 0);
    return { stop() { stopped = true; } };
  }

  /* the best feasible designs that sit apart from each other in the unit cube (as the Python loop does) */
  function shortlist(trials, k, minDist) {
    const out = [];
    trials.filter(t => t.feasible).sort((a, b) => b.score - a.score).forEach(t => {
      if (out.length >= k) return;
      const far = out.every(o => Math.sqrt(o.u.reduce((s, x, j) => s + (x - t.u[j]) ** 2, 0) / t.u.length) >= minDist);
      if (far) out.push(t);
    });
    return out;
  }

  const label = d => "NACA " + d.map(v => Number.isInteger(v) ? String(v) : String(r3(v))).join(" ");

  /* the study in the Python result format (neuraflow.optimize.study.StudyResult), for verify_trials */
  function exportStudy(res) {
    const s = res.spec, sp = s.space;
    const cons = [{ quantity: "thickness", kind: "min", bound: sp.thickness_min || 0 }];
    if (s.constraints.cl_min != null) cons.push({ quantity: "cl", kind: "min", bound: s.constraints.cl_min });
    if (s.constraints.cd_max != null) cons.push({ quantity: "cd", kind: "max", bound: s.constraints.cd_max });
    const spec = {
      name: s.name, objective: s.objective, n_initial: 100, batch_size: 16, max_evaluations: s.n_designs,
      shortlist_size: s.shortlist_size || 5, diversity: 0.05, patience_batches: s.n_designs, require_mesh_ok: false,
      seed: s.seed, robust: "calibrated", calibrator: res.emulator,
      space: { family: sp.family, m: sp.m, p4: sp.p4, l: sp.l, p5: sp.p5, q_values: [sp.q || 0], xx: sp.xx,
               reynolds: sp.reynolds, aoa: sp.aoa, constraints: cons },
    };
    const trials = res.trials.map(t => {
      const p = t.p, lab = label(t.digits);
      return {
        number: t.number, params: t.params,
        design: { digits: t.digits, aoa_deg: t.aoa, reynolds: t.re, label: lab },
        status: "complete", values: [s.objective === "min_cd" ? p.cd : t.value], cl: p.cl, cd: p.cd, ld: p.ld,
        thickness: t.digits[t.digits.length - 1] / 100,
        violation: t.violation, in_distribution: p.inRange, mesh_ok: null, error: null,
        result: { name: lab, flags: { in_distribution: p.inRange } },
        uq: { cl: p.cl, cd: p.cd, ld: p.ld, cl_lo: p.cl_lo, cl_hi: p.cl_hi, cd_lo: p.cd_lo, cd_hi: p.cd_hi, ld_lo: p.ld_lo, ld_hi: p.ld_hi,
              in_range: p.inRange, confidence_each: 0.9, confidence_ld: 0.8, calibrator: res.emulator },
      };
    });
    return { spec, trials, best: res.best ? [res.best.number] : [], shortlist: res.shortlist.map(t => t.number),
             history: res.history,                 /* larger is better, as in the Python loop (minus Cd for drag) */
             stopped_because: "evaluation budget reached", seconds: res.seconds, screening_model: res.emulator, cost_usd: 0.0,
             created_in: "NeuraFlow Studio web app" };
  }

  global.NFStudy = { run, exportStudy, shortlist, label };
})(window);
