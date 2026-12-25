"""The lab page's December 2026 changes to loading, labels and link previews, as edits for build_app.py.

Each pair is (text in the page after every earlier edit, text that replaces it). They were first published on
24 December 2026 and are kept apart from build_app.py because they change how the page loads, not what the lab
computes: the networks give the same numbers as before (7_Code/tools/check_lab_networks.mjs).
"""
LAB_LOADING_EDITS = [
    # what a link to the lab shows, and the app icons (22 December 2026)
    ('<meta name="description" content="A real-time, in-browser PDE simulator: classical WebGPU compute solver running alongside a Fourier neural-operator-style surrogate. Heat · Wave · 2D Navier–Stokes." />\n',
     r'''<meta name="description" content="A real-time, in-browser PDE simulator: classical WebGPU compute solver running alongside a Fourier neural-operator-style surrogate. Heat · Wave · 2D Navier–Stokes." />
<link rel="canonical" href="https://neuraflow-studio.vercel.app/" />
<link rel="manifest" href="/site.webmanifest" />
<link rel="apple-touch-icon" href="/icons/apple-touch-icon.png" />
<meta property="og:type" content="website" />
<meta property="og:site_name" content="NeuraFlow" />
<meta property="og:url" content="https://neuraflow-studio.vercel.app/" />
<meta property="og:title" content="NeuraFlow: AI explores the designs, CFD confirms the answers" />
<meta property="og:description" content="A live lab of neural networks running beside classical solvers in your browser, and NeuraFlow Studio for aerofoils, wings and cars, with every recommended design checked by OpenFOAM." />
<meta property="og:image" content="https://neuraflow-studio.vercel.app/og-image.jpg" />
<meta property="og:image:width" content="1200" />
<meta property="og:image:height" content="630" />
<meta property="og:image:alt" content="A test car coloured by the air pressure on it, beside the words: AI explores the designs, CFD confirms the answers." />
<meta name="twitter:card" content="summary_large_image" />
'''),
    # every control's name is tied to its input, for screen readers and larger touch targets
    ('        <label>dt</label>\n',
     '        <label for="p_dt">dt</label>\n'),
    ('        <label>diffusivity α</label>\n',
     '        <label for="p_alpha">diffusivity α</label>\n'),
    ('        <label>wave speed c</label>\n',
     '        <label for="p_c">wave speed c</label>\n'),
    ('        <label>damping</label>\n',
     '        <label for="p_damp">damping</label>\n'),
    ('        <label>viscosity ν</label>\n',
     '        <label for="p_visc">viscosity ν</label>\n'),
    ('        <label>dye dissipation</label>\n',
     '        <label for="p_diss">dye dissipation</label>\n'),
    ('        <label>pressure iters</label>\n',
     '        <label for="p_jac">pressure iters</label>\n'),
    ('        <label>resolution</label>\n',
     '        <label for="p_res">resolution</label>\n'),
    ('        <label>brush size</label>\n',
     '        <label for="p_brush">brush size</label>\n'),
    ('        <label>brush strength</label>\n',
     '        <label for="p_str">brush strength</label>\n'),
    ('        <label>steps ahead</label>\n',
     '        <label for="p_steps">steps ahead</label>\n'),
    # ONNX Runtime Web no longer holds up the page, and only the network the shown equation needs is loaded, in a
    # worker: a first visit downloads 7.6 MB instead of 22.8, and the page does not freeze while a network loads
    (r'''<!-- ONNX Runtime Web (loaded before the module so window.ort exists at init) -->
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js"></script>
''',
     r'''<!-- ONNX Runtime Web: deferred, so it downloads without holding up the page; deferred and module scripts run
     in document order, so window.ort still exists when the module below starts -->
<script defer src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js"></script>
'''),
    (r'''  // The surrogate ladder is unchanged: ONNX on WASM first, analytic if that fails.
  try { await loadFNO(); }
  catch (e) { console.warn('[lab] cpu tier: FNO unavailable, analytic surrogate will be used:', e.message); }
''',
     r'''  // The surrogate ladder is unchanged: ONNX on WASM first, analytic until it has loaded or if it fails.
  // Only the network the shown equation needs loads, behind the running lab (December 2026).
  loadModelFor(App.eq || 'heat');
'''),
    (r'''  // Try to load the trained FNO (fno.onnx alongside this page).
  // If absent or any failure, we silently fall back to the analytic surrogate.
  try { await loadFNO(); }
  catch (e) { console.warn('[lab] loadFNO threw:', e); }
''',
     r'''  // The trained network for the shown equation loads behind the running lab; until it has (or if it
  // cannot), the analytic surrogate stands in. The other equations' networks load when first shown, so a
  // visit downloads one network instead of three, about 5 MB instead of 20 (December 2026).
  loadModelFor(App.eq || 'heat');
'''),
    ('      App.eq = b.dataset.eq;\n',
     r'''      App.eq = b.dataset.eq;
      loadModelFor(App.eq);
'''),
    ('  App.eq = eq;\n',
     r'''  App.eq = eq;
  loadModelFor(eq);
'''),
    (r'''async function loadFNO() {
  if (typeof ort === 'undefined') {
    console.warn('ort not loaded — surrogate stays analytic'); return;
  }
  // Per-equation ONNX session table; falls back to legacy fno.onnx for backward compat.
  const candidates = [
    // NeuraFlow ships the 64 x 64 heat and wave networks only: probing for 128 grid files that are never
    // deployed cost three failed requests and a console warning on every visit (December 2026)
    { key: 'heat', file: 'fno_heat.onnx' },
    { key: 'wave', file: 'fno_wave.onnx' },
  ];
  App.fnoSessions = {};      // { heat: session, wave: session }
  App.fnoMeta     = {};      // { heat: { in, out, N }, wave: {...} }

  const tried = [];
  const absent = [];         // optional files that simply are not deployed
  const unusable = [];       // files that loaded but whose shape we could not match
  for (const c of candidates) {
    if (App.fnoSessions[c.key]) continue;   // already loaded a model for this equation
    try {
      let session = null;
      // ort.min.js 1.19 ships no WebGPU provider: asking for it only printed a warning (December 2026)
      session = await ort.InferenceSession.create(c.file, { executionProviders: ['wasm'] });
      const meta = { in: session.inputNames[0], out: session.outputNames[0], file: c.file };
      // The grid this model was exported at is a property of the file, not a
      // constant. Guessing it wrong makes every inference throw, once per
      // frame, forever. So we ask.
      const hint = /_(\d+)\.onnx$/.test(c.file) ? parseInt(RegExp.$1, 10) : 0;
      meta.N = await probeModelN(session, meta, hint);
      if (!meta.N) { unusable.push(c.file); tried.push(c.key + '?'); continue; }
      fnoScratch(meta.N);
      App.fnoSessions[c.key] = session;
      App.fnoMeta[c.key] = meta;
      console.log(`[lab] FNO loaded · ${c.key} ← ${c.file} · ${meta.N}×${meta.N} · ${meta.in}${meta.C === 2 ? ' (current and previous field)' : ''} → ${meta.out}`);
      tried.push(c.key + '✓');
    } catch (e) {
      // A candidate that is not deployed is an expected outcome, not a fault:
      // the list is deliberately longer than any one build ships.
      if (/404|not found|failed to fetch|no such file/i.test(e.message || '')) absent.push(c.file);
      else { unusable.push(c.file + ' (' + (e.message || '').slice(0, 60) + ')'); }
      tried.push(c.key + '✗');
    }
  }
  if (absent.length)   console.log('[lab] optional models not deployed:', absent.join(', '));
  if (unusable.length) console.warn('[lab] models present but unusable:', unusable.join(', '));

  await loadFluidNet();

  // Back-compat aliases (some existing code paths still read these)
  if (App.fnoSessions.heat) {
    App.fnoSession    = App.fnoSessions.heat;
    App.fnoInputName  = App.fnoMeta.heat.in;
    App.fnoOutputName = App.fnoMeta.heat.out;
  }

  const loaded = Object.keys(App.fnoSessions).concat(App.fluidSession ? ['fluid'] : []);
  $('#sNote').textContent = loaded.length
    ? 'solvers on WebGPU · trained networks on WebAssembly: ' + loaded.join(' + ')
    : 'solvers on WebGPU · no trained network loaded, the analytic operator stands in';
''',
     r'''/* One trained network per equation, loaded the first time that equation is shown (December 2026). Before, all
   three (about 20 MB) loaded and were probed before the lab started, which held a first visit for seconds. */
const MODEL_FILES = { heat: 'fno_heat.onnx', wave: 'fno_wave.onnx' };
const _modelLoads = {};
function loadModelFor(eq) {
  const key = eq === 'ns' ? 'fluid' : eq;
  if (!_modelLoads[key]) {
    _modelLoads[key] = (async () => {
      if (typeof ort === 'undefined') { console.warn('ort not loaded — surrogate stays analytic'); return; }
      // threads only where the page is cross origin isolated; elsewhere one thread, as before, and no warning
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
      // the networks run in a worker, so loading and running them never freezes the page: on a phone this took the
      // main thread's blocked time from about 6.4 to 1.1 seconds (Lighthouse style test, 4x slower CPU, December 2026)
      if (typeof Worker !== 'undefined') ort.env.wasm.proxy = true;
      try { await (key === 'fluid' ? loadFluidNet() : loadFNOFor(key)); }
      catch (e) { console.warn('[lab] network for', key, 'unavailable, the analytic surrogate stands in:', e.message); }
      refreshModelNote();
    })();
  }
  return _modelLoads[key];
}

function refreshModelNote() {
  const loaded = Object.keys(App.fnoSessions || {}).concat(App.fluidSession ? ['fluid'] : []);
  const note = $('#sNote');
  if (note) note.textContent = loaded.length
    ? 'solvers on WebGPU · trained networks on WebAssembly: ' + loaded.join(' + ')
    : 'solvers on WebGPU · the analytic operator stands in until a trained network loads';
}

async function loadFNOFor(key) {
  App.fnoSessions = App.fnoSessions || {};      // { heat: session, wave: session }
  App.fnoMeta     = App.fnoMeta || {};          // { heat: { in, out, N }, wave: {...} }
  const file = MODEL_FILES[key];
  if (!file || App.fnoSessions[key]) return;
  // ort.min.js 1.19 ships no WebGPU provider: asking for it only printed a warning (December 2026)
  const session = await ort.InferenceSession.create(file, { executionProviders: ['wasm'] });
  const meta = { in: session.inputNames[0], out: session.outputNames[0], file };
  // The grid this model was exported at is a property of the file, not a
  // constant. Guessing it wrong makes every inference throw, once per
  // frame, forever. So we ask.
  const hint = /_(\d+)\.onnx$/.test(file) ? parseInt(RegExp.$1, 10) : 0;
  meta.N = await probeModelN(session, meta, hint);
  if (!meta.N) { console.warn('[lab] model present but unusable:', file); return; }
  fnoScratch(meta.N);
  App.fnoSessions[key] = session;
  App.fnoMeta[key] = meta;
  if (key === 'heat') {       // back compat aliases (some existing code paths still read these)
    App.fnoSession    = session;
    App.fnoInputName  = meta.in;
    App.fnoOutputName = meta.out;
  }
  console.log(`[lab] FNO loaded · ${key} ← ${file} · ${meta.N}×${meta.N} · ${meta.in}${meta.C === 2 ? ' (current and previous field)' : ''} → ${meta.out}`);
'''),
    (r'''      tensor = new ort.Tensor('float32', two, [1, 2, N, N]);
    } else {
      biResample(srcCpu, W, H, buf.in, N, N);
      tensor = new ort.Tensor('float32', buf.in, [1, 1, N, N]);
''',
     r'''      // a copy: with the network in a worker, ORT hands the input's memory over to it, which would empty the scratch
      tensor = new ort.Tensor('float32', two.slice(), [1, 2, N, N]);
    } else {
      biResample(srcCpu, W, H, buf.in, N, N);
      tensor = new ort.Tensor('float32', buf.in.slice(), [1, 1, N, N]);
'''),
]
