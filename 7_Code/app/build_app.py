"""Assemble the NeuraFlow application folder.

NeuraFlow_App/
    index.html      the live lab: WebGPU solvers, trained FNO surrogates, A|B view
    benchmark.html  the AirfRANS benchmark validation module (built by demo/build_demo.py)
    fno_heat.onnx   trained heat surrogate, 64 x 64, run in the browser by ONNX Runtime Web
    fno_wave.onnx   trained wave surrogate, 64 x 64 (both retrained November 2026, Lab check 2B;
                    the June 2026 files are kept in 6_Models/lab_networks_old_2026-06)

START_NEURAFLOW.bat in the project root serves the folder on port 8090 and opens
the lab. A server is needed because the browser will not fetch the .onnx files
from a file:// page.

The lab source lives in 7_Code/original_webgpu_lab/index.html and is not edited.
This script copies it and changes branding and navigation only, so every line of
solver and surrogate code in the app is the code that was built and tested.

Run:  python 7_Code/app/build_app.py
"""
import io, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def project_root(start):
    d = start
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "5_Figures")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(start))


ROOT = project_root(HERE)
APP = os.path.join(ROOT, "NeuraFlow_App")
LAB = os.path.join(ROOT, "7_Code", "original_webgpu_lab", "index.html")
MODELS = ["fno_heat.onnx", "fno_wave.onnx", "fno_fluid_64.onnx"]

EDITS = [
    ("<title>WebGPU Physics Lab — Solver × Neural Surrogate</title>",
     "<title>NeuraFlow · Real-Time Neural PDE Simulation in the Browser</title>"),
    ("<h1>WebGPU Physics Lab</h1>",
     "<h1>NeuraFlow</h1>"),
    ('<div class="sub">Real-time PDE solver × Fourier neural operator · in-browser</div>',
     '<div class="sub">Real-time neural PDE simulation in the browser · '
     'WebGPU solver × Fourier neural operator</div>'),
    ('<button class="btn" id="closeAbstract">ENTER THE LAB →</button>',
     '<button class="btn" id="closeAbstract">ENTER THE LIVE LAB →</button>\n'
     '      <a class="btn" href="benchmark.html" style="text-decoration:none;'
     'margin-left:10px;display:inline-block">BENCHMARK VALIDATION · AirfRANS →</a>\n'
     '      <a class="btn" href="/studio/" style="text-decoration:none;'
     'margin-left:10px;display:inline-block">NEURAFLOW STUDIO · 3D CARS AND WINGS →</a>'),
    ('<div class="brand">WEBGPU<span class="dot">·</span>PHYSICS<span class="dot">·</span>LAB</div>',
     '<div class="brand">NEURAFLOW<span class="dot">·</span>LIVE<span class="dot">·</span>LAB</div>'),
    ('    <div class="grow"></div>\n    <div class="badge" id="hwBadge">',
     '    <div class="grow"></div>\n'
     '    <a class="badge" href="benchmark.html" style="text-decoration:none;margin-right:10px" '
     'title="External validation of the surrogate approach on the AirfRANS benchmark">'
     'benchmark validation ↗</a>\n'
     '    <a class="badge" href="/studio/" style="text-decoration:none;margin-right:10px" '
     'title="NeuraFlow Studio: design studies, flow fields, 3D cars and the 3D viewer">studio ↗</a>\n'
     '    <div class="badge" id="hwBadge">'),
    ('alert("WebGPU Physics Lab v1\\n\\n"',
     'alert("NeuraFlow live lab\\n\\n"'),
    # a handle for automated checks, such as comparing the solver with its
    # Python port; it changes nothing the page does
    ("const CPU = { active: false, res: 64 };",
     "window.__NF_APP = App;   // handle for automated checks\nconst CPU = { active: false, res: 64 };"),
    # ---- trained fluid network (September 2026) --------------------------------
    # load it next to the heat and wave networks
    ("  // Back-compat aliases (some existing code paths still read these)\n",
     "  await loadFluidNet();\n\n  // Back-compat aliases (some existing code paths still read these)\n"),
    # report it in the status bar
    ("    $('#sNote').textContent = 'spectral neural operator · webgpu  (trained fno: ' + loaded.join('+') + ' loaded)';",
     "    $('#sNote').textContent = 'spectral neural operator · webgpu  (trained fno: ' + loaded.concat(App.fluidSession ? ['fluid'] : []).join('+') + ' loaded)';"),
    # use it for the fluid, ahead of the analytic stand in
    ("  // === Analytic spectral fallback (also used for wave and fluid) ===\n",
     "  // === Trained fluid network: closed box, lid and open flows (not inflow scenes) ===\n"
     "  if (App.eq === 'ns' && App.fluidSession && App.useTrainedFNO && !App.inflow) {\n"
     "    try { await runFluidNet(); return; }\n"
     "    catch (e) { warnThrottled('fluid-net', '[lab] fluid network failed, using the stand in:', e.message); }\n"
     "  }\n\n"
     "  // === Analytic spectral fallback (also used for wave and fluid) ===\n"),
    # the loader and runner themselves, placed with the other FNO helpers
    ("/* Bilinear resampler helpers (used to bridge solver grid ↔ FNO grid). */",
     "__FLUID_JS__\n\n/* Bilinear resampler helpers (used to bridge solver grid ↔ FNO grid). */"),
    # say what the fluid mode now runs
    ("        For fluid it falls back to a learned-style low-pass approximation.",
     "        For fluid a trained FNO forecasts velocity and dye 16 solver steps ahead\n"
     "        (closed box, lid driven and open flows); scenes with inflow use the analytic stand in."),
    # the old note about the 128 grid fluid model no longer describes the page
    ("  // Fluid keeps the analytic advection surrogate for now: the trained NS model\n"
     "  // reaches only ~42% val error and visibly overfits, so it is shipped but not\n"
     "  // used live until the physics-informed (PINO) loss is added.\n",
     "  // Fluid is handled further down by the trained fluid network (fno_fluid_64.onnx,\n"
     "  // September 2026). The older 128 grid fluid model stays unused: it reached only\n"
     "  // about 42% validation error.\n"),
    # the heat and wave networks were retrained in November 2026 (Lab check 2B)
    ("  // Trained FNO is used for heat and wave (4.1% / 12.5% val rel-L2).\n",
     "  // Trained FNO is used for heat and wave. Both networks were retrained in\n"
     "  // November 2026 on a broad set of fields (Lab check 2B, results note\n"
     "  // 2026-11-27_lab_check2_heat_wave.md): on held out fields they stay within\n"
     "  // 0.001 % (heat) and 0.05 % (wave) of their 64 x 64 solver. Like the analytic\n"
     "  // stand in, the wave network treats the current field as released from rest.\n"),
    # the benchmark: one pass of the fluid network stands in for 16 solver steps
    ("    const Hn = App.surrogateSteps || SPAN[App.eq] || 16;\n",
     "    // the fluid network was trained to jump exactly FLUID_HORIZON steps, so the\n"
     "    // horizon slider does not apply to it\n"
     "    const fluidNet = App.eq === 'ns' && !!App.fluidSession && App.useTrainedFNO && !App.inflow;\n"
     "    const Hn = fluidNet ? FLUID_HORIZON : (App.surrogateSteps || SPAN[App.eq] || 16);\n"),
    ("    const backend = meta ? ('trained FNO ' + meta.N + '×' + meta.N) : 'analytic operator';\n",
     "    const backend = fluidNet ? ('trained fluid FNO ' + FLUID_M + '×' + FLUID_M)\n"
     "                  : meta ? ('trained FNO ' + meta.N + '×' + meta.N) : 'analytic operator';\n"),
    ("      horizon_source: App.surrogateSteps ? 'override' : 'HORIZON x SUB from training',\n",
     "      horizon_source: fluidNet ? 'fluid network, trained 16 steps ahead'\n"
     "                    : App.surrogateSteps ? 'override' : 'HORIZON x SUB from training',\n"),
    # the caption under the sparklines said what the page first intended (December 2026): ONNX Runtime Web 1.19.2
    # ships no WebGPU provider in ort.min.js, so the networks run on WebAssembly, and the readout compares the
    # forecast with the field now (App.lastErr), so a perfect forecast shows the true change of the field
    ('<div class="spark-cap">Last 200 samples. Solver = classical WGSL compute. Surrogate = ONNX FNO forward pass '
     'on WebGPU EP. Error = ||solver − surrogate||₂ / ||solver||₂.</div>',
     '<div class="spark-cap">Last 200 samples. Solver = classical WGSL compute. Surrogate = ONNX FNO forward pass '
     '(ONNX Runtime Web, WebAssembly). Error = ||field now − forecast||₂ / ||field now||₂, smoothed: a perfect '
     'forecast shows the true change of the field.</div>'),
    ('<div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX '
     'with WebGPU execution provider.</p></div>',
     '<div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX '
     'and run by ONNX Runtime Web on WebAssembly.</p></div>'),
    # ---- NeuraFlow design system (October 2026): look only, loaded after the lab's styles ----
    ("</style>\n</head>",
     "</style>\n<link rel=\"stylesheet\" href=\"nf-lab.css\" />\n</head>"),
]

# Design system files copied next to the lab: its stylesheet and the two fonts (SIL OFL)
STUDIO_FONTS = os.path.join(ROOT, "NeuraFlow_Studio", "web", "design", "fonts")
STYLE_FILES = [(os.path.join(HERE, "nf-lab.css"), "nf-lab.css")]

# The fluid network runner. It reads velocity, dye and walls in one GPU copy so
# all three come from the same solver step, rebuilds the network input exactly as
# the training data was built (7_Code/fluid/fluid_train_lib.py), and paints the
# forecast of whichever field is on screen.
FLUID_JS = r"""
/* =============================================================================
   TRAINED FLUID NETWORK
   Input  [1, C, 64, 64]: u, v, dye, wall, lid (C = 5) plus, for the hybrid
   model, the dye carried along the frozen velocity (C = 6).
   Output [1, 3, 64, 64]: u, v, dye FLUID_HORIZON solver steps later.
   Trained on data from a PyTorch port of this page's solver that matches it to
   float32 rounding. See 7_Code/fluid.
   ============================================================================= */
const FLUID_M = 64, FLUID_HORIZON = 16, FLUID_LID = 0.6;

async function loadFluidNet() {
  App.fluidSession = null;
  let s = null;
  try {
    try { s = await ort.InferenceSession.create('fno_fluid_64.onnx', { executionProviders: ['webgpu', 'wasm'] }); }
    catch (e1) { s = await ort.InferenceSession.create('fno_fluid_64.onnx', { executionProviders: ['wasm'] }); }
  } catch (e) { console.log('[lab] fluid network not deployed:', (e.message || '').slice(0, 60)); return; }
  for (const C of [6, 5]) {
    try {
      const t = new ort.Tensor('float32', new Float32Array(C * FLUID_M * FLUID_M), [1, C, FLUID_M, FLUID_M]);
      const out = await s.run({ [s.inputNames[0]]: t });
      const d = out[s.outputNames[0]].data;
      if (d && d.length === 3 * FLUID_M * FLUID_M) {
        App.fluidSession = s;
        App.fluidMeta = { C, inName: s.inputNames[0], outName: s.outputNames[0] };
        console.log('[lab] FNO loaded · fluid ← fno_fluid_64.onnx · ' + C + ' channels in, u v dye out, ' + FLUID_HORIZON + ' steps ahead');
        return;
      }
    } catch (e) { /* not this channel count */ }
  }
  console.warn('[lab] fluid network present but its input shape was not recognised');
}

let _fluidReadInFlight = null;
async function readbackFluidState() {
  const S = App.solver, n = App.res * App.res;
  if (CPU.active) return { vel: S.bVelA.slice(0, 2 * n), dye: S.bDyeA.slice(0, n), wall: S.bWall.slice(0, n) };
  if (_fluidReadInFlight) { try { await _fluidReadInFlight; } catch (e) {} }
  _fluidReadInFlight = (async () => {
    if (!App._fluidStage || App._fluidStageN !== n) {
      if (App._fluidStage) App._fluidStage.destroy();
      App._fluidStage = App.device.createBuffer({ size: n * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      App._fluidStageN = n;
    }
    const st = App._fluidStage;
    const enc = App.device.createCommandEncoder();
    enc.copyBufferToBuffer(S.bVelA, 0, st, 0, n * 8);
    enc.copyBufferToBuffer(S.bDyeA, 0, st, n * 8, n * 4);
    enc.copyBufferToBuffer(S.bWall, 0, st, n * 12, n * 4);
    App.device.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(st.getMappedRange().slice(0));
    st.unmap();
    return { vel: all.subarray(0, 2 * n), dye: all.subarray(2 * n, 3 * n), wall: all.subarray(3 * n, 4 * n) };
  })();
  try { return await _fluidReadInFlight; }
  finally { _fluidReadInFlight = null; }
}

/* The stand in's advection on the 64 grid, used as the hybrid model's sixth input.
   Same arithmetic as advect_standin in fluid_train_lib.py. */
function fluidAdvect64(u, v, dye, steps, dt, diss) {
  const M = FLUID_M, disp = dt * M, keep = 1 - Math.min(0.5, diss);
  let a = Float32Array.from(dye), b = new Float32Array(M * M);
  const X0 = new Int32Array(M * M), Y0 = new Int32Array(M * M), FX = new Float32Array(M * M), FY = new Float32Array(M * M);
  for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
    const o = j * M + i;
    let px = i - u[o] * disp, py = j - v[o] * disp;
    px = Math.min(M - 1.5, Math.max(0.5, px)); py = Math.min(M - 1.5, Math.max(0.5, py));
    const x0 = Math.floor(px), y0 = Math.floor(py);
    X0[o] = x0; Y0[o] = y0; FX[o] = px - x0; FY[o] = py - y0;
  }
  for (let s = 0; s < steps; s++) {
    for (let o = 0; o < M * M; o++) {
      const x0 = X0[o], y0 = Y0[o], fx = FX[o], fy = FY[o];
      const r0 = y0 * M, r1 = r0 + M;
      b[o] = ((a[r0 + x0] * (1 - fx) + a[r0 + x0 + 1] * fx) * (1 - fy) +
              (a[r1 + x0] * (1 - fx) + a[r1 + x0 + 1] * fx) * fy) * keep;
    }
    const t = a; a = b; b = t;
  }
  return a;
}

async function runFluidNet() {
  const W = App.res, M = FLUID_M, n = W * W, S = App.solver;
  const st = await readbackFluidState();
  const vx = new Float32Array(n), vy = new Float32Array(n);
  for (let i = 0; i < n; i++) { vx[i] = st.vel[2 * i]; vy[i] = st.vel[2 * i + 1]; }
  const u = new Float32Array(M * M), v = new Float32Array(M * M), dye = new Float32Array(M * M), wall = new Float32Array(M * M);
  biResample(vx, W, W, u, M, M);
  biResample(vy, W, W, v, M, M);
  biResample(st.dye, W, W, dye, M, M);
  const f = Math.max(1, Math.round(W / M));
  for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
    let w = 0;
    for (let b = 0; b < f && !w; b++) for (let a = 0; a < f; a++) {
      if (st.wall[(j * f + b) * W + (i * f + a)] > 0.5) { w = 1; break; }
    }
    wall[j * M + i] = w;
  }
  const C = App.fluidMeta.C, mm = M * M;
  const x = new Float32Array(C * mm);
  x.set(u, 0); x.set(v, mm); x.set(dye, 2 * mm); x.set(wall, 3 * mm);
  x.fill(App.lidDriven ? FLUID_LID : 0, 4 * mm, 5 * mm);
  if (C === 6) x.set(fluidAdvect64(u, v, dye, FLUID_HORIZON, S.params.dt, S.params.diss), 5 * mm);
  const out = await App.fluidSession.run({ [App.fluidMeta.inName]: new ort.Tensor('float32', x, [1, C, M, M]) });
  const y = out[App.fluidMeta.outName].data;
  const pu = y.subarray(0, mm), pv = y.subarray(mm, 2 * mm), pd = y.subarray(2 * mm, 3 * mm);
  if (App.nsRender === 'vort' || App.nsRender === 'speed') {
    // the page's vorticity formula on the 64 grid (WGSL_VORT, with N = 64)
    const vort = new Float32Array(mm);
    const at = (arr, i, j) => arr[Math.min(M - 1, Math.max(0, j)) * M + Math.min(M - 1, Math.max(0, i))];
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      const dvdx = (at(pv, i + 1, j) - at(pv, i - 1, j)) * 0.5;
      const dudy = (at(pu, i, j + 1) - at(pu, i, j - 1)) * 0.5;
      vort[j * M + i] = (dvdx - dudy) * M * 0.5;
    }
    biResample(vort, M, M, App.surrCpu, W, W);
  } else {
    biResample(pd, M, M, App.surrCpu, W, W);
  }
  App.lastFluidForecast = { u: pu, v: pv, dye: pd, horizon: FLUID_HORIZON };
}
"""

BAT = r"""@echo off
title NeuraFlow - local server (port 8090)
pushd "%~dp0NeuraFlow_App"
echo ==========================================================
echo   NeuraFlow: Real-Time Neural PDE Simulation in the Browser
echo.
echo   Live lab              http://localhost:8090/index.html
echo   Benchmark validation  http://localhost:8090/benchmark.html
echo.
echo   Keep the server window open during the demo.
echo ==========================================================
python --version >nul 2>&1
if %errorlevel%==0 (
  start "NeuraFlow server 8090" cmd /k "python -m http.server 8090"
) else (
  start "NeuraFlow server 8090" cmd /k "py -m http.server 8090"
)
timeout /t 3 >nul
start "" "http://localhost:8090/index.html"
popd
exit
"""


def main():
    os.makedirs(APP, exist_ok=True)
    with io.open(LAB, encoding="utf-8") as f:
        html = f.read()
    # the lab file uses Windows line endings; match them so the edits land
    crlf = "\r\n" in html
    for old, new in EDITS:
        new = new.replace("__FLUID_JS__", FLUID_JS.strip("\n"))
        o = old.replace("\n", "\r\n") if crlf else old
        n = new.replace("\n", "\r\n") if crlf else new
        count = html.count(o)
        if count != 1:
            sys.exit("edit matched {} times, expected 1: {}".format(count, old[:70]))
        html = html.replace(o, n)
    with io.open(os.path.join(APP, "index.html"), "w", encoding="utf-8", newline="") as f:
        f.write(html)
    print("index.html      lab with NeuraFlow branding and a link to the benchmark module")

    for m in MODELS:
        src, dst = os.path.join(ROOT, "6_Models", m), os.path.join(APP, m)
        same = (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)
                and open(dst, "rb").read() == open(src, "rb").read())
        if not same:            # a file the local server is serving can be locked; only copy on change
            shutil.copy2(src, dst)
        print("{:<18} {:.1f} MB{}".format(m, os.path.getsize(dst) / 1e6, "" if not same else ", unchanged"))

    for src, name in STYLE_FILES:
        shutil.copy2(src, os.path.join(APP, name))
    os.makedirs(os.path.join(APP, "fonts"), exist_ok=True)
    for name in sorted(os.listdir(STUDIO_FONTS)):
        shutil.copy2(os.path.join(STUDIO_FONTS, name), os.path.join(APP, "fonts", name))
    print("nf-lab.css and fonts/  the NeuraFlow design system (look only)")

    with io.open(os.path.join(ROOT, "START_NEURAFLOW.bat"), "w", encoding="ascii", newline="\r\n") as f:
        f.write(BAT)
    print("START_NEURAFLOW.bat written to the project root")

    if not os.path.exists(os.path.join(APP, "benchmark.html")):
        print("note: benchmark.html not built yet, run 7_Code/demo/build_demo.py")


if __name__ == "__main__":
    main()
