// In page check of the deployed fluid network against the live WebGPU solver.
//
// Paste into the console of the NeuraFlow lab (it needs window.__NF_APP, which the
// app build exposes). It sets up a fluid scene, steps the real solver warmSteps
// times with the lid held the way the page holds it, builds the network input the
// same way the page does, forecasts sixteen steps, then steps the solver sixteen
// more and compares, together with the two simple forecasts. Returns relative L2
// per field on the 64 x 64 grid.
//
// The stepping is done here, not by the page's animation loop, so the result does
// not depend on the frame rate or on the tab being on screen.
//
// redyeSteps > 0 repaints the cavity preset's dye blob after the warm up and runs
// that many more steps before the check, which is what a user does when the dye
// of a long running scene has faded (dye loses 0.4 percent per step).
async function neuraflowFluidCheck(preset = null, warmSteps = 300, redyeSteps = 0) {
  const A = window.__NF_APP, S = A.solver, q = A.device.queue, W = A.res, M = 64, n = W * W;
  if (!A.fluidSession) throw new Error("fluid network not loaded");
  A.paused = true;
  document.querySelector('#eqPicker button[data-eq="ns"]').click();
  if (preset) document.querySelector('button[data-preset="' + preset + '"]').click();
  A.paused = true;
  if (S._writeUni) S._writeUni();
  await q.onSubmittedWorkDone();

  const slab = new Float32Array(W * 2);
  for (let i = 2; i < W - 2; i++) slab[2 * i] = 0.6;
  function steps(k) {                                // the page's loop: hold the lid, then step
    for (let s = 0; s < k; s++) {
      if (A.lidDriven) q.writeBuffer(S.bVelA, 2 * W * 2 * 4, slab);
      const enc = A.device.createCommandEncoder(); S.stepNS(enc); q.submit([enc.finish()]);
    }
  }
  async function rb(buf, count) {
    const r = A.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = A.device.createCommandEncoder(); e.copyBufferToBuffer(buf, 0, r, 0, count * 4); q.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ); const out = new Float32Array(r.getMappedRange().slice(0)); r.unmap(); r.destroy(); return out;
  }
  const f = W / M;
  function down(src, comp = 1, c = 0) {              // the page's biResample at 4j + 1.5, for W = 256
    const out = new Float32Array(M * M), o = f / 2 - 1;
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      const y0 = j * f + o, x0 = i * f + o;
      out[j * M + i] = 0.25 * (src[(y0 * W + x0) * comp + c] + src[(y0 * W + x0 + 1) * comp + c] +
                               src[((y0 + 1) * W + x0) * comp + c] + src[((y0 + 1) * W + x0 + 1) * comp + c]);
    }
    return out;
  }
  function wallDown(w) {
    const out = new Float32Array(M * M);
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      let m = 0;
      for (let b = 0; b < f; b++) for (let a = 0; a < f; a++) if (w[(j * f + b) * W + i * f + a] > 0.5) m = 1;
      out[j * M + i] = m;
    }
    return out;
  }
  function advect(u, v, d, k, dt, diss) {
    const disp = dt * M, keep = 1 - Math.min(0.5, diss);
    let a = Float32Array.from(d), b = new Float32Array(M * M);
    for (let s = 0; s < k; s++) {
      for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
        const o = j * M + i;
        const px = Math.min(M - 1.5, Math.max(0.5, i - u[o] * disp)), py = Math.min(M - 1.5, Math.max(0.5, j - v[o] * disp));
        const x0 = Math.floor(px), y0 = Math.floor(py), fx = px - x0, fy = py - y0;
        b[o] = ((a[y0 * M + x0] * (1 - fx) + a[y0 * M + x0 + 1] * fx) * (1 - fy) +
                (a[(y0 + 1) * M + x0] * (1 - fx) + a[(y0 + 1) * M + x0 + 1] * fx) * fy) * keep;
      }
      const t = a; a = b; b = t;
    }
    return a;
  }
  const rel = (p, y) => { let s = 0, t = 0; for (let i = 0; i < y.length; i++) { s += (p[i] - y[i]) ** 2; t += y[i] ** 2; } return Math.sqrt(s / Math.max(t, 1e-12)); };

  steps(warmSteps);
  if (redyeSteps > 0) {
    const blob = new Float32Array(n), s = W * 0.18;
    for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) blob[j * W + i] = 1.5 * Math.exp(-((i - W / 2) ** 2 + (j - W / 2) ** 2) / (2 * s * s));
    q.writeBuffer(S.bDyeA, 0, blob); q.writeBuffer(S.bDyeB, 0, blob);
    steps(redyeSteps);
  }
  await q.onSubmittedWorkDone();
  const vel0 = await rb(S.bVelA, 2 * n), dye0 = await rb(S.bDyeA, n), wall = await rb(S.bWall, n);
  const u0 = down(vel0, 2, 0), v0 = down(vel0, 2, 1), d0 = down(dye0), w0 = wallDown(wall);
  const C = A.fluidMeta.C, mm = M * M, x = new Float32Array(C * mm);
  x.set(u0, 0); x.set(v0, mm); x.set(d0, 2 * mm); x.set(w0, 3 * mm); x.fill(A.lidDriven ? 0.6 : 0, 4 * mm, 5 * mm);
  const adv = advect(u0, v0, d0, 16, S.params.dt, S.params.diss);
  if (C === 6) x.set(adv, 5 * mm);
  const t0 = performance.now();
  const out = await A.fluidSession.run({ [A.fluidMeta.inName]: new ort.Tensor("float32", x, [1, C, M, M]) });
  const netMs = performance.now() - t0;
  const y = out[A.fluidMeta.outName].data;

  steps(16);
  await q.onSubmittedWorkDone();
  const vel1 = await rb(S.bVelA, 2 * n), dye1 = await rb(S.bDyeA, n);
  const u1 = down(vel1, 2, 0), v1 = down(vel1, 2, 1), d1 = down(dye1);
  const mean = (o) => { o.mean = (o.u + o.v + o.dye) / 3; return o; };
  const net = mean({ u: rel(y.subarray(0, mm), u1), v: rel(y.subarray(mm, 2 * mm), v1), dye: rel(y.subarray(2 * mm, 3 * mm), d1) });
  const standin = mean({ u: rel(u0, u1), v: rel(v0, v1), dye: rel(adv, d1) });
  const same = mean({ u: rel(u0, u1), v: rel(v0, v1), dye: rel(d0, d1) });
  const speed = Math.sqrt(u1.reduce((s, a, i) => s + a * a + v1[i] * v1[i], 0) / mm);
  const dyeRms = Math.sqrt(d1.reduce((s, a) => s + a * a, 0) / mm);
  A.paused = false;
  return { scene: preset || "cavity (default)", warm_steps: warmSteps, redye_steps: redyeSteps, lid: A.lidDriven,
           channels: C, rms_speed: speed, rms_dye: dyeRms, network_ms: netMs,
           network: net, analytic_standin: standin, no_change: same };
}
