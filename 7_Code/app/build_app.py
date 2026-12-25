"""Assemble the NeuraFlow application folder.

NeuraFlow_App/
    index.html      the live lab: WebGPU solvers, trained FNO surrogates, A|B view
    benchmark.html  the AirfRANS benchmark validation module (built by demo/build_demo.py)
    fno_heat.onnx   trained heat surrogate, 64 x 64, run in the browser by ONNX Runtime Web
    fno_wave.onnx   trained wave surrogate, 64 x 64, given the current and the previous field (Lab check 3,
                    14 December 2026; 6_Models/lab_wave2_vel). The heat network was retrained in November 2026
                    (Lab check 2B); the June 2026 files are kept in 6_Models/lab_networks_old_2026-06 and the
                    single field wave network of 1 to 14 December in 6_Models/lab_check2b

START_NEURAFLOW.bat in the project root serves the folder on port 8090 and opens
the lab. A server is needed because the browser will not fetch the .onnx files
from a file:// page.

The lab source lives in 7_Code/original_webgpu_lab/index.html and is not edited.
This script copies it and applies the edits below and in lab_loading.py and
lab_motion.py: branding, navigation, the trained networks and, since 26 December
2026, the pace of heat and waves, the colour maps and the Speed view.

Run:  python 7_Code/app/build_app.py
"""
import io, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lab_loading import LAB_LOADING_EDITS  # noqa: E402
from lab_motion import LAB_MOTION_EDITS  # noqa: E402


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

# ---- December 2026: no probes for files that are never deployed, no WebGPU provider request, a favicon, and a
# landing card that says what the site is, shows four results and links every part of the site
LAB_CAND_OLD = "    { key: 'heat', file: 'fno_heat_128.onnx' },\n    { key: 'wave', file: 'fno_wave_128.onnx' },\n    { key: 'ns',   file: 'fno_ns_128.onnx'   },\n    { key: 'heat', file: 'fno_heat.onnx' },   // 64x64 fallbacks\n    { key: 'wave', file: 'fno_wave.onnx' },\n    { key: 'heat', file: 'fno.onnx' },\n"
LAB_CAND_NEW = "    // NeuraFlow ships the 64 x 64 heat and wave networks only: probing for 128 grid files that are never\n    // deployed cost three failed requests and a console warning on every visit (December 2026)\n    { key: 'heat', file: 'fno_heat.onnx' },\n    { key: 'wave', file: 'fno_wave.onnx' },\n"
LAB_EP_OLD = "      try {\n        session = await ort.InferenceSession.create(c.file, { executionProviders: ['webgpu', 'wasm'] });\n      } catch (e1) {\n        session = await ort.InferenceSession.create(c.file, { executionProviders: ['wasm'] });\n      }\n"
LAB_EP_NEW = "      // ort.min.js 1.19 ships no WebGPU provider: asking for it only printed a warning (December 2026)\n      session = await ort.InferenceSession.create(c.file, { executionProviders: ['wasm'] });\n"
LAB_TITLE_OLD = '<title>NeuraFlow · Real-Time Neural PDE Simulation in the Browser</title>'
LAB_TITLE_NEW = '<title>NeuraFlow · Real-Time Neural PDE Simulation in the Browser</title>\n<meta name="theme-color" content="#0c0e11" />\n<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 34 34\'%3E%3Crect x=\'.5\' y=\'.5\' width=\'33\' height=\'33\' rx=\'8\' fill=\'%231b1f24\'/%3E%3Cpath d=\'M6 18.5c3.5-6 10.5-8 16.5-6.3 2.6.7 4.5 2 5.5 3.3-1.6.5-4.2.9-7.2.9-5.4 0-10.6-.2-14.8 2.1z\' fill=\'%233ec6b2\'/%3E%3Cpath d=\'M5 23c5-2.2 11-2.6 17-1.6M8 26.5c4-1.2 9-1.3 13.5-.6\' stroke=\'%23edeef0\' stroke-opacity=\'.4\' stroke-width=\'1.4\' fill=\'none\' stroke-linecap=\'round\'/%3E%3C/svg%3E" />'
LAB_ICON = LAB_TITLE_NEW.split('href="', 1)[1].rsplit('"', 1)[0]   # the favicon's data URI
LAB_LANDING_OLD = '<div class="abstract" id="abstract">\n  <div class="card">\n    <h1>NeuraFlow</h1>\n    <div class="sub">Real-time neural PDE simulation in the browser · WebGPU solver × Fourier neural operator</div>\n    <p>A working three-layer demonstration of AI-for-science deployment: a classical Navier–Stokes\n       / heat / wave solver runs as <b>WebGPU compute shaders</b> on your GPU; a\n       <b>Fourier Neural Operator</b> trained in PyTorch on the solver\'s own output predicts the same\n       physics in a single forward pass via <b>ONNX Runtime Web</b>; both render side-by-side with\n       live quantitative error.</p>\n    <div class="math">∂u/∂t + (u·∇)u = −∇p + ν ∇²u,&nbsp;&nbsp;∇·u = 0</div>\n    <div class="pillars">\n      <div class="pillar"><h3>Solver</h3><p>Stam-style operator splitting, Jacobi pressure projection, semi-Lagrangian advection — running entirely on GPU storage buffers.</p></div>\n      <div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX and run by ONNX Runtime Web on WebAssembly.</p></div>\n      <div class="pillar"><h3>Validation</h3><p>Live L² error against analytic Gaussian, mass conservation, Reynolds / Peclet diagnostics, recorded trajectory export.</p></div>\n    </div>\n    <p class="cite">Refs: Stam (SIGGRAPH 1999) · Harris (GPU Gems 2004) · Li et al., Fourier Neural Operator (2020) · Kovachki et al., Neural Operator survey (2023). WebGPU via W3C draft spec, ONNX Runtime Web 1.19.</p>\n    <div class="actions">\n      <button class="btn" id="closeAbstract">ENTER THE LIVE LAB →</button>\n      <a class="btn" href="benchmark.html" style="text-decoration:none;margin-left:10px;display:inline-block">BENCHMARK VALIDATION · AirfRANS →</a>\n      <a class="btn" href="/studio/" style="text-decoration:none;margin-left:10px;display:inline-block">NEURAFLOW STUDIO · 3D CARS AND WINGS →</a>\n    </div>\n  </div>\n</div>'
LAB_LANDING_NEW = '<div class="abstract" id="abstract">\n  <div class="card nf-landing" role="dialog" aria-labelledby="nfLandingTitle">\n    <div class="nf-landing-head">\n      <div class="nf-landing-mark" aria-hidden="true"></div>\n      <div>\n        <h1 id="nfLandingTitle">NeuraFlow</h1>\n        <div class="sub">Real-time neural PDE simulation in the browser</div>\n      </div>\n    </div>\n    <p class="nf-landing-lead">Fast neural models screen, CFD verifies. This is the <b>live lab</b>: heat, waves and fluid\n       solved on your graphics card through <b>WebGPU</b>, with trained <b>Fourier neural operators</b> forecasting the\n       same field beside the solver. <b>NeuraFlow Studio</b> takes the idea to real design: aerofoils, finite wings and\n       cars, with every recommended design checked by OpenFOAM.</p>\n    <div class="nf-landing-stats">\n      <div><b>≈250,000×</b><span>the emulator against CFD held to the same drag accuracy</span></div>\n      <div><b>38</b><span>designs verified with OpenFOAM; every recommendation is one of them</span></div>\n      <div><b>2.5%</b><span>mean error of the total drag of 150 cars the model never saw</span></div>\n      <div><b>0.0052</b><span>the lab\'s fluid network design on the public FNO benchmark (FNO 2D: 0.0128)</span></div>\n    </div>\n    <div class="actions">\n      <button class="btn" id="closeAbstract">Enter the live lab →</button>\n      <a class="btn" href="/studio/">Open NeuraFlow Studio →</a>\n    </div>\n    <nav class="nf-landing-links" aria-label="More of NeuraFlow">\n      <a href="/studio/#/view3d">3D car viewer</a>\n      <a href="/studio/#/wings">3D wings</a>\n      <a href="/studio/#/studies">Design studies</a>\n      <a href="benchmark.html">Benchmark validation · AirfRANS</a>\n      <a href="https://github.com/Jokeiz/neuraflow" target="_blank" rel="noopener">Code on GitHub ↗</a>\n    </nav>\n    <details class="nf-landing-more">\n      <summary>How the lab works</summary>\n      <div class="math">∂u/∂t + (u·∇)u = −∇p + ν ∇²u,&nbsp;&nbsp;∇·u = 0</div>\n      <div class="pillars">\n        <div class="pillar"><h3>Solver</h3><p>Stam-style operator splitting, Jacobi pressure projection and semi-Lagrangian advection, running entirely on GPU storage buffers.</p></div>\n        <div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX and run by ONNX Runtime Web on WebAssembly.</p></div>\n        <div class="pillar"><h3>Validation</h3><p>Solvers checked against exact solutions; the heat and wave networks within 0.05% of their solvers on held out fields; the fluid design on the public FNO benchmark.</p></div>\n      </div>\n      <p class="cite">Refs: Stam (SIGGRAPH 1999) · Harris (GPU Gems 2004) · Li et al., Fourier Neural Operator (2020) · Kovachki et al., Neural Operator survey (2023). WebGPU via W3C draft spec, ONNX Runtime Web 1.19.</p>\n    </details>\n  </div>\n</div>'

# ---- December 2026, Lab check 3: the wave state is two fields; the page reads both back in one transfer and gives
# them to a wave network that takes two inputs (or to the analytic operator), so a moving wave is continued
LAB_DEBUG_EDITS = [('/* Run abstract wiring once DOM is ready. */', "/* The lab's state, reachable from the console as NFLab (the page is a module, so App itself is not), and read by\n   7_Code/tools/check_lab_networks.mjs (December 2026). */\nwindow.NFLab = App;\n\n/* Run abstract wiring once DOM is ready. */"), ('      console.log(`[lab] FNO loaded · ${c.key} ← ${c.file} · ${meta.N}×${meta.N} · ${meta.in} → ${meta.out}`);', "      console.log(`[lab] FNO loaded · ${c.key} ← ${c.file} · ${meta.N}×${meta.N} · ${meta.in}${meta.C === 2 ? ' (current and previous field)' : ''} → ${meta.out}`);")]
LAB_WAVE2_EDITS = [('  // NOTE: gated behind App.useTrainedFNO. The live A|B view uses the analytic\n  // spectral operator below (the exact operator a converged FNO equals for a\n  // linear PDE), which gives a clean, matching side-by-side. Flip\n  // App.useTrainedFNO = true in the console to route through the ONNX model.\n', '  // App.useTrainedFNO is on by default; NFLab.useTrainedFNO = false in the console shows the analytic\n  // spectral operator below (the exact operator a converged FNO equals for a linear PDE).\n'), ('async function runSurrogate(srcCpu) {', 'async function runSurrogate(srcCpu, prevCpu = null) {'), ("    const buf = fnoScratch(N);\n    biResample(srcCpu, W, H, buf.in, N, N);\n    const tensor = new ort.Tensor('float32', buf.in, [1, 1, N, N]);\n", "    const buf = fnoScratch(N);\n    let tensor;\n    if (meta.C === 2) {\n      // the wave network of December 2026 takes the current and the previous field, the whole state of the\n      // leapfrog scheme, so its forecast continues a wave already in motion (Lab check 3)\n      const two = meta.in2 || (meta.in2 = new Float32Array(2 * N * N));\n      biResample(srcCpu, W, H, two.subarray(0, N * N), N, N);\n      biResample(prevCpu && prevCpu.length === W * H ? prevCpu : srcCpu, W, H, two.subarray(N * N), N, N);\n      tensor = new ort.Tensor('float32', two, [1, 2, N, N]);\n    } else {\n      biResample(srcCpu, W, H, buf.in, N, N);\n      tensor = new ort.Tensor('float32', buf.in, [1, 1, N, N]);\n    }\n"), ('    App.surrogate.predictWave(srcCpu, srcCpu, W, H,', '    App.surrogate.predictWave(srcCpu, prevCpu && prevCpu.length === W * H ? prevCpu : srcCpu, W, H,'), ("        const fld = await readbackField(\n          App.eq === 'heat' ? App.solver.fieldHeat()\n          : App.eq === 'wave' ? App.solver.fieldWave()\n          : (App.nsRender === 'vort' || App.nsRender === 'speed')\n              ? App.solver.fieldVort() : App.solver.fieldNS());\n", "        // the wave state is two fields, read in one transfer so both belong to the same step (December 2026)\n        const pair = App.eq === 'wave' ? await readbackWavePair() : null;\n        const fld = pair ? pair.curr : await readbackField(\n          App.eq === 'heat' ? App.solver.fieldHeat()\n          : (App.nsRender === 'vort' || App.nsRender === 'speed')\n              ? App.solver.fieldVort() : App.solver.fieldNS());\n"), ('          await runSurrogate(fld);\n          const ms = performance.now() - t1;\n', '          await runSurrogate(fld, pair ? pair.prev : null);\n          const ms = performance.now() - t1;\n'), ("async function probeModelN(session, meta, hint) {\n  const sizes = [hint, 128, 64, 256].filter((v, i, a) => v && a.indexOf(v) === i);\n  for (const N of sizes) {\n    try {\n      const t = new ort.Tensor('float32', new Float32Array(N * N), [1, 1, N, N]);\n      const out = await session.run({ [meta.in]: t });\n      const d = out[meta.out] && out[meta.out].data;\n      if (d && d.length === N * N) return N;\n    } catch (e) { /* wrong size for this model, try the next one */ }\n  }\n  return 0;\n}\n", "async function probeModelN(session, meta, hint) {\n  const sizes = [hint, 128, 64, 256].filter((v, i, a) => v && a.indexOf(v) === i);\n  // one input channel, or two for the wave network that is also given the previous field (December 2026)\n  for (const C of [1, 2]) {\n    for (const N of sizes) {\n      try {\n        const t = new ort.Tensor('float32', new Float32Array(C * N * N), [1, C, N, N]);\n        const out = await session.run({ [meta.in]: t });\n        const d = out[meta.out] && out[meta.out].data;\n        if (d && d.length === N * N) { meta.C = C; return N; }\n      } catch (e) { /* wrong size for this model, try the next one */ }\n    }\n  }\n  return 0;\n}\n"), ('/* Velocity (vec2) readback for the fluid surrogate. Single-flight, own buffer. */', '/* The wave state, the current and the previous field, read back in one transfer so both belong to the same\n   step (December 2026). Single-flight, own buffer. */\nlet _pairBuf = null, _pairInFlight = null;\nasync function readbackWavePair() {\n  const n = App.res * App.res;\n  if (CPU.active) return { curr: App.solver.bWaveCurr.slice(0, n), prev: App.solver.bWavePrev.slice(0, n) };\n  if (_pairInFlight) { await _pairInFlight; }\n  _pairInFlight = (async () => {\n    const sz = n * 4;\n    if (!_pairBuf || _pairBuf.size !== 2 * sz) {\n      if (_pairBuf) _pairBuf.destroy();\n      _pairBuf = App.device.createBuffer({ size: 2 * sz, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });\n    }\n    const enc = App.device.createCommandEncoder();\n    enc.copyBufferToBuffer(App.solver.bWaveCurr, 0, _pairBuf, 0, sz);\n    enc.copyBufferToBuffer(App.solver.bWavePrev, 0, _pairBuf, sz, sz);\n    App.device.queue.submit([enc.finish()]);\n    await _pairBuf.mapAsync(GPUMapMode.READ);\n    const all = new Float32Array(_pairBuf.getMappedRange().slice(0));\n    _pairBuf.unmap();\n    return { curr: all.subarray(0, n), prev: all.subarray(n, 2 * n) };\n  })();\n  try { return await _pairInFlight; }\n  finally { _pairInFlight = null; }\n}\n\n/* Velocity (vec2) readback for the fluid surrogate. Single-flight, own buffer. */')]

# ---- 14 December 2026, second UI pass: what the page shows matches what it runs
LAB_UI_EDITS = [
    # sections with data-show stayed on screen for every equation (the fluid's Render choice showed on heat
    # and wave); rows and whole sections now follow the equation
    ("function updateRowVisibility() {\n"
     "  $$('.row[data-show]').forEach(r => {\n"
     "    const list = r.dataset.show.split(',');\n"
     "    r.style.display = list.includes(App.eq) ? 'grid' : 'none';\n"
     "  });\n"
     "}\n",
     "function updateRowVisibility() {\n"
     "  // rows and whole sections: the fluid's Render choice used to show on heat and wave too (December 2026)\n"
     "  $$('[data-show]').forEach(r => {\n"
     "    const list = r.dataset.show.split(',');\n"
     "    r.style.display = list.includes(App.eq) ? (r.classList.contains('row') ? 'grid' : 'block') : 'none';\n"
     "  });\n"
     "}\n"),
    # the Surrogate section said heat and wave use the analytic kernel; the trained networks run, and the
    # analytic operator only stands in when a network cannot load
    ("        A spectral neural-operator-style predictor: 2D FFT → frequency-domain\n"
     "        transfer kernel → IFFT. For heat &amp; wave the kernel is the analytic Green's\n"
     "        function (the ground-truth operator a Fourier Neural Operator converges to).\n",
     "        Trained Fourier neural operators forecast the field on a 64 × 64 grid. For heat and\n"
     "        wave they learned from this lab's solvers (the wave network is given the current and\n"
     "        the previous field). If a network cannot load, the analytic operator stands in:\n"
     "        2D FFT, the exact transfer kernel, inverse FFT.\n"),
    # the status bar said "eq ns" for the fluid, and the field's label said DYE whatever was drawn
    ("      $('#sEq').textContent = App.eq;\n",
     "      $('#sEq').textContent = App.eq === 'ns' ? 'fluid' : App.eq;\n"),
    ("  $('#sEq').textContent = eq;\n",
     "  $('#sEq').textContent = eq === 'ns' ? 'fluid' : eq;\n"),
    ("  const eqName = { heat: 'HEAT EQUATION', wave: 'WAVE EQUATION', ns: 'NAVIER–STOKES (DYE)' }[App.eq];\n",
     "  const eqName = { heat: 'Heat equation', wave: 'Wave equation',\n"
     "    ns: 'Navier–Stokes, ' + ({ vort: 'vorticity', speed: 'speed' }[App.nsRender] || 'dye') }[App.eq];\n"),
    ("  const modeName = { solver: 'CLASSICAL', surrogate: 'SPECTRAL SURROGATE', split: 'CLASSICAL  |  SURROGATE' }[App.mode];\n",
     "  const modeName = { solver: 'Solver', surrogate: 'Neural surrogate', split: 'Solver  |  surrogate' }[App.mode];\n"),
    ("    App.nsRender = b.dataset.nsr;\n    console.log('[lab] ns render mode:', App.nsRender);\n",
     "    App.nsRender = b.dataset.nsr;\n    refreshLabel();\n    console.log('[lab] ns render mode:', App.nsRender);\n"),
    # the readout was labelled an error, but it compares the forecast with the field now (the change of the field
    # over the forecast); named for what it measures, so a moving wave's 30 percent is not read as the network's error
    ('<div class="spark-row" style="margin-top:8px"><span>L² rel. err</span>',
     '<div class="spark-row" style="margin-top:8px"><span>forecast change</span>'),
    ('<span class="k">L² rel. error</span>', '<span class="k">forecast change, L²</span>'),
    # the wave's colour scale was fixed at -1 to 1, so a spreading ring (a tenth of the pulse or less) faded into the
    # middle colour; the scale now follows the wave's largest displacement, smoothed, never below 0.05
    ("  if (App.eq === 'wave') { vmin = -1; vmax = 1; cmap = 2; }\n",
     "  if (App.eq === 'wave') {\n"
     "    const f = App._cachedField; let m = 0;\n"
     "    if (f) for (let i = 0; i < f.length; i += 7) { const a = Math.abs(f[i]); if (a > m) m = a; }\n"
     "    App._waveScale = 0.9 * (App._waveScale || 1) + 0.1 * Math.max(1.1 * m, 0.05);\n"
     "    vmin = -App._waveScale; vmax = App._waveScale; cmap = 2;\n"
     "  }\n"),
]

# ---- 15 December 2026, second edition of the design: the controls in sentence case, like the Studio
LAB_LABELS = [
    ('<button data-eq="heat" class="on">HEAT</button>', '<button data-eq="heat" class="on">Heat</button>'),
    ('<button data-eq="wave">WAVE</button>', '<button data-eq="wave">Wave</button>'),
    ('<button data-eq="ns">FLUID</button>', '<button data-eq="ns">Fluid</button>'),
    ('<button data-mode="solver" class="on">SOLVER</button>', '<button data-mode="solver" class="on">Solver</button>'),
    ('<button data-mode="surrogate">SURROGATE</button>', '<button data-mode="surrogate">Surrogate</button>'),
    ('<button data-nsr="dye" class="on">DYE</button>', '<button data-nsr="dye" class="on">Dye</button>'),
    ('<button data-nsr="vort">VORTICITY</button>', '<button data-nsr="vort">Vorticity</button>'),
    ('<button data-nsr="speed">SPEED</button>', '<button data-nsr="speed">Speed</button>'),
    ('<button data-tool="source" class="on">SOURCE</button>', '<button data-tool="source" class="on">Source</button>'),
    ('<button data-tool="wall">WALL</button>', '<button data-tool="wall">Wall</button>'),
    ('<button data-tool="erase">ERASE</button>', '<button data-tool="erase">Erase</button>'),
    ('id="btnReset">RESET FIELD</button>', 'id="btnReset">Reset field</button>'),
    ('id="btnClearWalls">CLEAR WALLS</button>', 'id="btnClearWalls">Clear walls</button>'),
    ('id="btnPause">PAUSE</button>', 'id="btnPause">Pause</button>'),
    ("e.target.textContent = App.paused ? 'RESUME' : 'PAUSE';", "e.target.textContent = App.paused ? 'Resume' : 'Pause';"),
    ('id="btnBench">BENCHMARK</button>', 'id="btnBench">Benchmark</button>'),
    ('data-preset="gaussian">HEAT · GAUSSIAN</button>', 'data-preset="gaussian">Heat · Gaussian</button>'),
    ('data-preset="hotspot">HEAT · HOT SPOT</button>', 'data-preset="hotspot">Heat · hot spot</button>'),
    ('data-preset="pulse">WAVE · PULSE</button>', 'data-preset="pulse">Wave · pulse</button>'),
    ('data-preset="cavity">FLUID · LID-DRIVEN CAVITY</button>', 'data-preset="cavity">Fluid · lid driven cavity</button>'),
    ('data-preset="cylinder">FLUID · FLOW PAST CYLINDER</button>', 'data-preset="cylinder">Fluid · flow past a cylinder</button>'),
    ('data-preset="taylorgreen">FLUID · TAYLOR–GREEN</button>', 'data-preset="taylorgreen">Fluid · Taylor–Green</button>'),
    ('data-scenario="chip">CHIP · HEAT DISPERSION</button>', 'data-scenario="chip">Chip · heat dispersion</button>'),
    ('data-scenario="wing">F1 WING · WAKE</button>', 'data-scenario="wing">F1 wing · wake</button>'),
    ('data-scenario="turbine">TURBINE BLADE · CASCADE</button>', 'data-scenario="turbine">Turbine blade · cascade</button>'),
    ('data-scenario="hull">SHIP HULL · STREAMLINES</button>', 'data-scenario="hull">Ship hull · streamlines</button>'),
    ('id="btnPng">SNAPSHOT PNG</button>', 'id="btnPng">Snapshot PNG</button>'),
    ('id="btnJson">STATE JSON</button>', 'id="btnJson">State JSON</button>'),
    ('id="btnRecord">REC 200 FRAMES</button>', 'id="btnRecord">Rec 200 frames</button>'),
]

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
     '<div class="brand"><span class="brand-name">NeuraFlow</span><span class="brand-sub">Live lab</span></div>'),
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
    # report it in the status bar; since December 2026 the note also says where each part runs: the
    # solvers on WebGPU, the networks on WebAssembly (it used to say webgpu for both)
    ("  const loaded = Object.keys(App.fnoSessions);\n"
     "  if (loaded.length === 0) {\n"
     "    $('#sNote').textContent = 'webgpu compute · analytic spectral surrogate';\n"
     "  } else {\n"
     "    $('#sNote').textContent = 'spectral neural operator · webgpu  (trained fno: ' + loaded.join('+') + ' loaded)';\n"
     "  }\n",
     "  const loaded = Object.keys(App.fnoSessions).concat(App.fluidSession ? ['fluid'] : []);\n"
     "  $('#sNote').textContent = loaded.length\n"
     "    ? 'solvers on WebGPU · trained networks on WebAssembly: ' + loaded.join(' + ')\n"
     "    : 'solvers on WebGPU · no trained network loaded, the analytic operator stands in';\n"),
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
     "  // 0.001 % (heat) and 0.05 % (wave) of their 64 x 64 solver. Since 14 December\n"
     "  // the wave network is given the previous field as well (Lab check 3), so a wave\n"
     "  // already in motion is continued, not restarted from rest.\n"),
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
     '(ONNX Runtime Web, WebAssembly). Forecast change = ||field now − forecast||₂ / ||field now||₂, smoothed: even a '
     'perfect forecast shows the true change of the field. The networks\' own error is checked offline against '
     'their solvers.</div>'),
    ('<div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX '
     'with WebGPU execution provider.</p></div>',
     '<div class="pillar"><h3>Surrogate</h3><p>FNO trained at 64² on solver-generated trajectories; deployed as ONNX '
     'and run by ONNX Runtime Web on WebAssembly.</p></div>'),
    (LAB_CAND_OLD, LAB_CAND_NEW),
    (LAB_EP_OLD, LAB_EP_NEW),
    (LAB_TITLE_OLD, LAB_TITLE_NEW),
    (LAB_LANDING_OLD, LAB_LANDING_NEW),
    *LAB_WAVE2_EDITS,
    *LAB_DEBUG_EDITS,
    *LAB_UI_EDITS,
    *LAB_LABELS,
    # ---- NeuraFlow design system (October 2026): look only, loaded after the lab's styles ----
    ("</style>\n</head>",
     "</style>\n<link rel=\"stylesheet\" href=\"nf-lab.css\" />\n</head>"),
    # ---- December 2026: link previews, tied labels, one network at a time in a worker (lab_loading.py) ----
    *LAB_LOADING_EDITS,
    # ---- 26 December 2026: heat spreads, waves travel, the colours and the Speed view are right (lab_motion.py) ----
    *LAB_MOTION_EDITS,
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
    // ort.min.js 1.19 ships no WebGPU provider: asking for it only printed a warning (December 2026)
    s = await ort.InferenceSession.create('fno_fluid_64.onnx', { executionProviders: ['wasm'] });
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

    bench = os.path.join(APP, "benchmark.html")
    if not os.path.exists(bench):
        print("note: benchmark.html not built yet, run 7_Code/demo/build_demo.py")
    else:
        # the benchmark page gets the same favicon as the lab (December 2026); idempotent
        with io.open(bench, encoding="utf-8") as f:
            bh = f.read()
        if 'rel="icon"' not in bh and bh.count("</head>") == 1:
            bh = bh.replace("</head>", '<link rel="icon" type="image/svg+xml" href="' + LAB_ICON + '" />\n</head>')
            with io.open(bench, "w", encoding="utf-8", newline="") as f:
                f.write(bh)
            print("benchmark.html  favicon added")


if __name__ == "__main__":
    main()
