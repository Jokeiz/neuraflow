"""The lab page's changes of 26 December 2026, as edits for build_app.py: heat that spreads and waves that travel.

Each pair is (text in the page after every earlier edit, text that replaces it). A frame used to move heat and waves by one
step of dt in grid units, a few thousandths of a cell, so heat kept its shape on screen and a wave only rose and sank
where it was. A frame now covers alpha dt = 0.2 of heat or c dt = 0.5 of a wave on the 256 grid, the settings the solvers
were checked at, and the networks are asked for the same stretch of time. Checked by
7_Code/lab_validation/lab_check4_page_clock.py. The colour maps and the Speed view are corrected as well.
"""
LAB_MOTION_EDITS = [
    # the damping slider starts at zero: at the old 0.001 a step it swamped the wave (Lab check 1)
    (r'''        <input id="p_damp" type="range" min="0.0" max="0.02" step="0.0005" value="0.001" />
        <span class="num" id="p_damp_v">0.0010</span>
''',
     r'''        <input id="p_damp" type="range" min="0.0" max="0.02" step="0.0005" value="0" />
        <span class="num" id="p_damp_v">0.0000</span>
'''),
    # the panel says how far one frame goes
    (r'''        <span class="num" id="p_res_v">256</span>
      </div>
''',
     r'''        <span class="num" id="p_res_v">256</span>
      </div>
      <div class="note" data-show="heat,wave" style="margin-top:8px">
        One frame covers many dt (250 for heat, 139 for waves on the 256 grid), in steps
        inside the stability limits, so you can watch the field move.
      </div>
'''),
    # the Speed view shows how fast the fluid moves; it used to draw the vorticity with another map
    (r'''
// brush stamp for walls (works on a separate pass shared by every equation).
''',
     r'''
// The Speed view: how fast the fluid moves, whatever its direction.
const WGSL_SPEED = `
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> P    : SimParams;
@group(0) @binding(1) var<storage, read>        vel : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write>  spd : array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let W = i32(P.width); let H = i32(P.height);
  let x = i32(gid.x); let y = i32(gid.y);
  if (x >= W || y >= H) { return; }
  let i = y * W + x;
  spd[i] = length(vel[i]);
}
`;

// brush stamp for walls (works on a separate pass shared by every equation).
'''),
    # colours on the graphics card: the last coefficient of inferno was wrong, so the brightest dye came out magenta
    # where the map is pale yellow, and the map for signed fields began at its middle, so nothing was ever blue
    (r'''  let c6 = vec3<f32>(25.1311, -13.6402, -22.0357);
  return c0 + t*(c1 + t*(c2 + t*(c3 + t*(c4 + t*(c5 + t*c6)))));
}

// Cool-warm diverging (for wave displacement which goes ±)
fn diverging(t: f32) -> vec3<f32> {
  let s = clamp((t + 1.0) * 0.5, 0.0, 1.0);
  let cool = vec3<f32>(0.23, 0.30, 0.75);
  let mid  = vec3<f32>(0.95, 0.95, 0.95);
  let warm = vec3<f32>(0.71, 0.02, 0.15);
  if (s < 0.5) { return mix(cool, mid, s * 2.0); }
  return mix(mid, warm, (s - 0.5) * 2.0);
''',
     r'''  let c6 = vec3<f32>(25.1311, -12.2427, -23.0703);
  return c0 + t*(c1 + t*(c2 + t*(c3 + t*(c4 + t*(c5 + t*c6)))));
}

// For the signed fields, wave displacement and vorticity: t runs from -1 to 1, dark at zero, blue below and
// orange above, the colours of the Studio's pressure maps
fn diverging(t: f32) -> vec3<f32> {
  let a  = clamp(abs(t), 0.0, 1.0);
  let c0 = vec3<f32>(0.070, 0.085, 0.110);
  let c1 = select(vec3<f32>(0.16, 0.50, 0.82), vec3<f32>(0.82, 0.33, 0.13), t > 0.0);
  let c2 = select(vec3<f32>(0.66, 0.90, 1.00), vec3<f32>(1.00, 0.86, 0.60), t > 0.0);
  if (a < 0.5) { return mix(c0, c1, a * 2.0); }
  return mix(c1, c2, a * 2.0 - 1.0);
'''),
    (r'''  else                   { col = diverging(t); }

  // wall overlay
  if (wall[i] > 0.5) {
    col = vec3<f32>(0.07, 0.09, 0.12);
''',
     r'''  else                   { col = diverging(t * 2.0 - 1.0); }

  // wall overlay
  if (wall[i] > 0.5) {
    col = select(vec3<f32>(0.07, 0.09, 0.12), vec3<f32>(0.36, 0.39, 0.44), R.cmap == 2u);   // lighter where zero is dark
'''),
    # how far one frame moves heat and waves, and how much of that one pass of a trained network covers
    (r'''
class Solver {
''',
     r'''
/* How far one frame moves heat and waves. In grid units a step of dt moves them a few thousandths of a cell, so at one
   step a frame heat kept its shape on screen and a wave only rose and sank where it was. A frame now covers many dt: on
   the 256 grid the default sliders give alpha dt = 0.2 for heat and c dt = 0.5 for waves, the settings of our checks
   against exact solutions, taken in as many steps as the stability limits ask for. Other grids show the same motion. */
const FRAME_DT = { heat: 250, wave: 139 };
function frameSteps(eq, P, W) {
  const s = W / 256, T = P.dt * FRAME_DT[eq] * (eq === 'heat' ? s * s : s);
  const lim = eq === 'heat' ? 0.24 / Math.max(P.alpha, 1e-3) : 0.7 / Math.max(P.c, 1e-3);   // CFL
  const n = Math.min(24, Math.max(1, Math.ceil(T / lim - 1e-9)));
  return { n, dt: Math.min(T / n, lim) };
}
/* The solver steps one pass of a trained network stands for: the networks were trained on a 64 grid to jump 8 steps of
   alpha dt = 0.025 (heat) or c dt = 0.036 (waves). */
function networkSpan(eq, P, W) {
  const k = W / 64, dt = frameSteps(eq, P, W).dt;
  return eq === 'heat' ? 8 * 0.025 * k * k / Math.max(P.alpha * dt, 1e-9) : 8 * 0.036 * k / Math.max(P.c * dt, 1e-9);
}

class Solver {
'''),
    # damping off by default
    (r'''      alpha: 0.20, c: 0.9, damp: 0.001,
''',
     r'''      alpha: 0.20, c: 0.9, damp: 0,
'''),
    # the pipeline of the Speed view
    (r'''    this.mVort     = mk(WGSL_VORT);

''',
     r'''    this.mVort     = mk(WGSL_VORT);
    this.mSpeed    = mk(WGSL_SPEED);

'''),
    (r'''    this.pVort    = cp(this.mVort);
  }
''',
     r'''    this.pVort    = cp(this.mVort);
    this.pSpeed   = cp(this.mSpeed);
  }
'''),
    # the solver's steps, graphics card: as many as the stability limits ask for, the brush shared between them
    (r'''    // CFL clamp: alpha * dt <= 0.24 keeps the explicit scheme stable
    const safeDt = Math.min(this.params.dt, 0.24 / Math.max(this.params.alpha, 1e-3));
    const realDt = this.params.dt; this.params.dt = safeDt; this._writeUni();
''',
     r'''    // one of the frame's steps, alpha * dt <= 0.24; the brush adds the same heat a frame whatever the step
    const { n, dt } = frameSteps('heat', this.params, this.W);
    const realDt = this.params.dt, realStr = this.params.brushStr;
    this.params.dt = dt; this.params.brushStr = realStr * realDt / (n * dt); this._writeUni();
'''),
    (r'''    [this.bHeatA, this.bHeatB] = [this.bHeatB, this.bHeatA];
    this.params.dt = realDt;
  }
''',
     r'''    [this.bHeatA, this.bHeatB] = [this.bHeatB, this.bHeatA];
    this.params.dt = realDt; this.params.brushStr = realStr;
  }
'''),
    (r'''    // CFL: c * dt <= 1/sqrt(2)  ≈ 0.707
    const safeDt = Math.min(this.params.dt, 0.7 / Math.max(this.params.c, 1e-3));
    const realDt = this.params.dt; this.params.dt = safeDt; this._writeUni();
''',
     r'''    // one of the frame's steps, c * dt <= 0.7 (the limit is 1/sqrt(2)); the brush is shared between them
    const { n, dt } = frameSteps('wave', this.params, this.W);
    const realDt = this.params.dt, realStr = this.params.brushStr;
    this.params.dt = dt; this.params.brushStr = realStr / n; this._writeUni();
'''),
    (r'''    this.params.dt = realDt;
''',
     r'''    this.params.dt = realDt; this.params.brushStr = realStr;
'''),
    # vorticity or speed, one pass
    (r'''  /* Compute vorticity into bVort from current velocity bVelA. Call after stepNS. */
  computeVort(enc) {
    const bg = this._bg(this.pVort, [
''',
     r'''  /* What the Vorticity and Speed views draw, from the current velocity bVelA into bVort. Call after stepNS. */
  computeVort(enc, speed = false) {
    const pipe = speed ? this.pSpeed : this.pVort;
    const bg = this._bg(pipe, [
'''),
    (r'''    this._dispatch(enc, this.pVort, bg);
''',
     r'''    this._dispatch(enc, pipe, bg);
'''),
    # the same on the CPU tier: parameters, steps, speed, colours
    (r'''      alpha: 0.20, c: 0.60, damp: 0.0005, visc: 0.0, diss: 0.002,
''',
     r'''      alpha: 0.20, c: 0.60, damp: 0, visc: 0.0, diss: 0.002,
'''),
    (r'''    const dt = Math.min(P.dt, 0.24 / Math.max(P.alpha, 1e-3));
''',
     r'''    const { n, dt } = frameSteps('heat', P, W), heat = P.brushStr * 60 * P.dt / n;
'''),
    (r'''        if (r2 < rr) v += P.brushStr * (1 - r2 / rr) * dt * 60;
''',
     r'''        if (r2 < rr) v += heat * (1 - r2 / rr);
'''),
    (r'''    const dt = Math.min(P.dt, 0.7 / Math.max(P.c, 1e-3));
''',
     r'''    const { n, dt } = frameSteps('wave', P, W);
'''),
    (r'''        if (r2 < rr) v += P.brushStr * (1 - r2 / rr) * 0.5;
''',
     r'''        if (r2 < rr) v += P.brushStr / n * (1 - r2 / rr) * 0.5;
'''),
    (r'''  computeVort() {
    const W = this.W, H = this.H;
''',
     r'''  computeVort(enc, speed = false) {
    const W = this.W, H = this.H;
    if (speed) {
      for (let i = 0; i < W * H; i++) this.bVort[i] = Math.hypot(this.bVelA[i * 2], this.bVelA[i * 2 + 1]);
      return;
    }
'''),
    (r'''      const s = Math.max(0, Math.min(1, (t + 1) * 0.5));
      const A = [0.23, 0.30, 0.75], M = [0.95, 0.95, 0.95], B = [0.71, 0.02, 0.15];
      const g = s < 0.5 ? s * 2 : (s - 0.5) * 2;
      const p = s < 0.5 ? A : M, q = s < 0.5 ? M : B;
''',
     r'''      const a = Math.min(1, Math.abs(t)), c0 = [0.070, 0.085, 0.110];
      const c1 = t > 0 ? [0.82, 0.33, 0.13] : [0.16, 0.50, 0.82], c2 = t > 0 ? [1.00, 0.86, 0.60] : [0.66, 0.90, 1.00];
      const g = a < 0.5 ? a * 2 : a * 2 - 1, p = a < 0.5 ? c0 : c1, q = a < 0.5 ? c1 : c2;
'''),
    (r'''         [25.1311, -13.6402, -22.0357]]
''',
     r'''         [25.1311, -12.2427, -23.0703]]
'''),
    (r'''        if (wall && wall[i] > 0.5) { r = 0.07; g = 0.09; b = 0.12; }
''',
     r'''        if (wall && wall[i] > 0.5) { if (cmap === 2) { r = 0.36; g = 0.39; b = 0.44; } else { r = 0.07; g = 0.09; b = 0.12; } }
'''),
    # the legend shows the colours in use
    (r'''  $('#stageLabel').textContent = `${modeName} · ${eqName}`;
}
''',
     r'''  $('#stageLabel').textContent = `${modeName} · ${eqName}`;
  // the bar shows the colours in use: viridis for heat, inferno for dye and speed, the signed map for waves and vorticity
  const signed = App.eq === 'wave' || (App.eq === 'ns' && App.nsRender === 'vort');
  const stops = signed ? '#a8e6ff, #2980d1, #12161c, #d15421, #ffdb99' : App.eq === 'heat' ? '#440154, #414487, #2a788e, #22a884, #7ad151, #fde725'
    : '#000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4';
  const lg = document.querySelector('#legend');
  lg.querySelector('.bar').style.background = `linear-gradient(to right, ${stops})`;
  lg.firstElementChild.textContent = signed ? 'negative' : 'low';
  lg.lastElementChild.textContent = signed ? 'positive' : 'high';
}
'''),
    # the fluid network's forecast in the Speed view
    (r'''  if (App.nsRender === 'vort' || App.nsRender === 'speed') {
''',
     r'''  if (App.nsRender === 'speed') {
    const spd = new Float32Array(mm);
    for (let i = 0; i < mm; i++) spd[i] = Math.hypot(pu[i], pv[i]);
    biResample(spd, M, M, App.surrCpu, W, W);
  } else if (App.nsRender === 'vort') {
'''),
    # the networks at the new pace: the stand in looks whole frames ahead; the wave network gets the change between two
    # frames scaled to its own step, and the damping of its training scheme is put back afterwards (Lab check 4)
    (r'''  const dt = App.solver.params.dt;
  const steps = Math.max(1, App.surrogateSteps || 16);
  const T = dt * steps;
''',
     r'''  const span = App.eq === 'ns' ? { n: 1, dt: App.solver.params.dt } : frameSteps(App.eq, App.solver.params, W);
  const dt = span.dt;                          // between the two fields of a wave
  const steps = Math.max(1, App.surrogateSteps || 16);
  const T = span.n * dt * steps;               // the analytic stand in looks this many frames ahead
'''),
    (r'''      biResample(prevCpu && prevCpu.length === W * H ? prevCpu : srcCpu, W, H, two.subarray(N * N), N, N);
      // a copy: with the network in a worker, ORT hands the input's memory over to it, which would empty the scratch
''',
     r'''      biResample(prevCpu && prevCpu.length === W * H ? prevCpu : srcCpu, W, H, two.subarray(N * N), N, N);
      // the pair is one step of this page apart; the network knows pairs one of its own steps apart (c dt = 0.036 of
      // its cells), so the change between them is scaled to that and the speed of the wave stays the same
      const r = 0.036 * (W / N) / Math.max(App.solver.params.c * dt, 1e-9);
      for (let i = 0; i < N * N; i++) two[N * N + i] = two[i] + (two[N * N + i] - two[i]) * r;
      // a copy: with the network in a worker, ORT hands the input's memory over to it, which would empty the scratch
'''),
    (r'''      buf.out.set(pred);
      biResample(buf.out, N, N, App.surrCpu, W, H);
''',
     r'''      buf.out.set(pred);
      if (meta.C === 2) {
        // the network learned from this scheme with a damping of 0.001 a step; what those 8 steps take from the wave
        // is put back, and the damping slider's share over the same stretch taken off (first order in both)
        const two = meta.in2, q = N * N, h = networkSpan('wave', App.solver.params, W);
        const back = 0.036 - App.solver.params.damp * h * (h + 1) / 2;
        for (let i = 0; i < q; i++) buf.out[i] += back * two[i] + 0.12 * (two[i] - two[q + i]);
      }
      biResample(buf.out, N, N, App.surrCpu, W, H);
'''),
    # the Benchmark button counts the solver steps that one pass of a network replaces
    (r'''    // The horizon must be the number of SOLVER SUBSTEPS one surrogate pass
    // replaces, not a guessed constant. Training forms targets HORIZON frames
    // ahead, and each stored frame is SUB solver substeps, so one pass spans
    // HORIZON * SUB substeps. Using 16 here understated the speedup by 20x to
    // 50x and is why the surrogate appeared to lose to the solver.
    //   heat  HORIZON 8 x HEAT_SUB 40 = 320
    //   wave  HORIZON 8 x WAVE_SUB 24 = 192
    //   ns    HORIZON 5 x NS_SUB 160  = 800
    const SPAN = { heat: 8 * 40, wave: 8 * 24, ns: 5 * 160 };
    // the fluid network was trained to jump exactly FLUID_HORIZON steps, so the
    // horizon slider does not apply to it
    const fluidNet = App.eq === 'ns' && !!App.fluidSession && App.useTrainedFNO && !App.inflow;
    const Hn = fluidNet ? FLUID_HORIZON : (App.surrogateSteps || SPAN[App.eq] || 16);
    const solverForHorizon = solverMs * Hn;
    const speedup = solverForHorizon / surrMs;
    const meta = App.fnoMeta && App.fnoMeta[App.eq];
''',
     r'''    // The horizon must be the number of solver steps one surrogate pass
    // replaces, not a guessed constant. The trained heat and wave networks
    // cover a fixed stretch of time (networkSpan); the solver crosses it in
    // the largest steps it takes on this page.
    // the fluid network was trained to jump exactly FLUID_HORIZON steps, so the
    // horizon slider does not apply to it
    const fluidNet = App.eq === 'ns' && !!App.fluidSession && App.useTrainedFNO && !App.inflow;
    const meta = App.fnoMeta && App.fnoMeta[App.eq];
    const Hn = fluidNet ? FLUID_HORIZON : meta && App.eq !== 'ns' ? +networkSpan(App.eq, s.params, App.res).toFixed(1)
                        : (App.surrogateSteps || 16);
    const solverForHorizon = solverMs * Hn;
    const speedup = solverForHorizon / surrMs;
'''),
    (r'''                    : App.surrogateSteps ? 'override' : 'HORIZON x SUB from training',
''',
     r'''                    : meta && App.eq !== 'ns' ? 'the time one pass of the network covers' : 'the steps ahead slider',
'''),
    # the loop takes the frame's steps, scales the Speed view to the fastest fluid, asks the networks more often when
    # they run in a worker, and counts every step in the cell updates a second
    (r'''  if      (App.eq === 'heat') App.solver.stepHeat(enc);
  else if (App.eq === 'wave') App.solver.stepWave(enc);
  else                        App.solver.stepNS(enc);
  App.device.queue.submit([enc.finish()]);
  if (App.analyticMode && App.eq === 'heat') App.analyticT += App.solver.params.dt;
  if (recState) recordTick();
  App.lastSolverMs = (App.lastSolverMs * 0.9) + ((performance.now() - t0) * 0.1);

  // Optional: compute vorticity if user requested it (cheap, one pass)
  if (App.eq === 'ns' && (App.nsRender === 'vort' || App.nsRender === 'speed')) {
    const enc2 = App.device.createCommandEncoder();
    App.solver.computeVort(enc2);
''',
     r'''  const span = App.eq === 'ns' ? { n: 1, dt: App.solver.params.dt } : frameSteps(App.eq, App.solver.params, App.res);
  for (let k = 0; k < span.n; k++) {
    if      (App.eq === 'heat') App.solver.stepHeat(enc);
    else if (App.eq === 'wave') App.solver.stepWave(enc);
    else                        App.solver.stepNS(enc);
  }
  App.frameSteps = span.n;
  App.device.queue.submit([enc.finish()]);
  if (App.analyticMode && App.eq === 'heat') App.analyticT += span.n * span.dt;
  if (recState) recordTick();
  App.lastSolverMs = (App.lastSolverMs * 0.9) + ((performance.now() - t0) * 0.1);

  // Optional: compute vorticity or speed if user requested it (cheap, one pass)
  if (App.eq === 'ns' && (App.nsRender === 'vort' || App.nsRender === 'speed')) {
    const enc2 = App.device.createCommandEncoder();
    App.solver.computeVort(enc2, App.nsRender === 'speed');
'''),
    (r'''    else if (App.nsRender === 'speed'){ vmin = 0;   vmax = 1.5; cmap = 1; }
''',
     r'''    else if (App.nsRender === 'speed') {      // the scale follows the fastest fluid in view, as the wave's does
      const f = App._cachedField; let m = 0;
      if (f) for (let i = 0; i < f.length; i += 7) if (f[i] > m) m = f[i];
      App._speedScale = 0.9 * (App._speedScale || 1) + 0.1 * Math.max(1.1 * m, 0.05);
      vmin = 0; vmax = App._speedScale; cmap = 1;
    }
'''),
    (r'''          // Keep the surrogate to roughly a quarter of wall time. A fast GPU
          // stays at 10 Hz; a slow one backs off on its own rather than
          // dragging the frame rate down with it.
          App.sampleInterval = Math.min(0.50, Math.max(0.10, (ms / 1000) * 4));
''',
     r'''          // Keep the surrogate to roughly a quarter of wall time on the main
          // thread, half of it in a worker, where it holds nothing up: up to 20
          // forecasts a second, and a slow machine backs off on its own rather
          // than dragging the frame rate down with it.
          const worker = typeof ort !== 'undefined' && ort.env.wasm.proxy;
          App.sampleInterval = Math.min(0.50, Math.max(worker ? 0.05 : 0.10, (ms / 1000) * (worker ? 2 : 4)));
'''),
    (r'''    const cells = App.res * App.res * fps;
''',
     r'''    const cells = App.res * App.res * fps * (App.frameSteps || 1);
'''),
    # the pace no longer hangs on the screen: on a 165 Hz laptop the lab ran almost three times as fast as on a 60 Hz one,
    # a wave crossed the field before the eye could follow it and the dye of the tour's last scene had faded to black
    (r'''let lastTs = 0, fpsAccum = 0, fpsCount = 0;
''',
     r'''let lastTs = 0, frameDue = 0, fpsAccum = 0, fpsCount = 0;
'''),
    (r'''  if (App.paused) { return; }
  const dt = ts ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
''',
     r'''  if (App.paused) { return; }
  // One picture covers a fixed stretch of time, so there are at most 60 a second on every screen: one of 120 or
  // 165 Hz asks for more, and the ones in between are skipped.
  if (ts && ts - lastTs < 15 && ts < frameDue) { return; }
  frameDue = Math.max(frameDue + 1000 / 60, ts || 0);
  const dt = ts ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
'''),
    # the tour hands the page over with something that keeps moving
    (r'''  if (_tourActive) return;
  _tourActive = true;
''',
     r'''  if (_tourActive) return;
  _tourActive = true;
  let touched = false;
  const onTouch = () => { touched = true; };
  window.addEventListener('pointerdown', onTouch);
'''),
    (r'''  _tourActive = false;
  console.log('[lab] tour finished');
''',
     r'''  // the dye of the last scene fades within seconds, so the lab is handed over with a wave, which keeps moving,
  // unless somebody has started to use it already
  window.removeEventListener('pointerdown', onTouch);
  if (!touched) document.querySelector('#eqPicker button[data-eq="wave"]')?.click();
  _tourActive = false;
  console.log('[lab] tour finished');
'''),
]
