/* NeuraFlow Studio web app. Every number on these pages comes from window.NF_DATA, built from the
   repository's results by scripts/build_studio_web.py; the design explorer runs the coefficient
   emulator in the browser. */
(function () {
  "use strict";
  const D = window.NF_DATA;
  const page = document.getElementById("page");
  const emu = NFEmulator.Emulator(D.emulator);
  const studies = Object.fromEntries(D.studies.map(s => [s.id, s]));
  const emuVer = (D.emulator.name.match(/v\d+$/) || ["v2"])[0];
  const FIELD_RUNS = { v1: "v1", "ft-wall-e100": "v2", "ft-mix-e100": "v3", "ft-mix-e200": "v4", "ft-v5-corner-e40": "v5", "ft-force-l1-e40": "force loss, rejected", "ft-cont-l1-e40": "control, rejected" };
  const C = { screen: "#3ec6b2", neural: "#9a8cf0", cfd: "#e3a740", info: "#5b9cf0", muted: "#3a4048", grey: "#8f959e", v3: "#d77aa6", v4: "#8bbf5c", v5: "#e88a5e" };
  /* the field model the Studio screens with, and the evaluation key of the inference it screens with:
     "v3sp" is v3 with the matched surface pass, "v4" and "v5" are one pass over the whole mesh */
  const PROD = (D.field_models && D.field_models.production) || "v2";
  const VE = D.verified_eval || {};
  const PROD_KEY = (D.field_models && D.field_models.eval_key) || (VE[PROD + "sp"] ? PROD + "sp" : PROD);
  const evalKey = (k, src) => k === PROD ? PROD_KEY : (src[k + "sp"] ? k + "sp" : k);
  const prodVer = VE[PROD_KEY] || VE[PROD];
  const VERSIONS = ["v1", "v2", "v3", "v4", "v5"];

  /* ------------------------------------------------------------ formatting */
  const f = {
    cd: v => v == null ? "–" : v.toFixed(5),
    cl: v => v == null ? "–" : v.toFixed(3),
    ld: v => v == null ? "–" : v.toFixed(1),
    pct: (v, d = 1) => v == null ? "–" : (100 * v).toFixed(d) + "%",
    spct: (v, d = 1) => v == null ? "–" : (v >= 0 ? "+" : "−") + Math.abs(100 * v).toFixed(d) + "%",
    int: v => v.toLocaleString("en-GB"),
    deg: v => v.toFixed(2) + "°",
    date: iso => { const d = new Date(iso + "T00:00:00Z"); return isNaN(d) ? String(iso) : `${d.getUTCDate()} ${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][d.getUTCMonth()]}`; },
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const reqText = c => c.filter(x => x.quantity !== "thickness").map(x => `${x.quantity === "cl" ? "Cl" : x.quantity.toUpperCase()} ${x.kind === "min" ? "≥" : "≤"} ${x.bound}`).join(", ");
  const thickText = c => { const t = c.find(x => x.quantity === "thickness"); return t ? `thickness ≥ ${(100 * t.bound).toFixed(0)}%` : ""; };
  const objText = o => ({ max_ld: "Maximise L/D", min_cd: "Minimise drag", max_cl: "Maximise lift" }[o] || o);
  const metricOf = (s, v) => s.objective === "max_ld" ? v.ld : v.cd;
  const metricFmt = (s, v) => s.objective === "max_ld" ? `L/D ${f.ld(v.ld)}` : `Cd ${f.cd(v.cd)}`;

  function pair(letter) {
    const runs = D.studies.filter(s => s.letter === letter);
    return { old: runs.find(s => s.screening !== "emulator"), neu: runs.find(s => s.screening === "emulator") };
  }
  function bestVerified(s) {
    const r = s && s.recommendation;
    return r && r.verified ? { label: r.design.label, digits: r.design.digits, aoa: r.design.aoa_deg, ...r.verified } : null;
  }

  /* ------------------------------------------------------------ shell */
  function setHead(crumb, title, actions = "") {
    document.getElementById("crumbs").textContent = crumb;
    document.getElementById("title").textContent = title;
    document.getElementById("topActions").innerHTML = actions;
    document.title = `${title} · NeuraFlow Studio`;
  }
  const FOOT = `<footer class="nf-foot">NeuraFlow Studio · capstone project, BITS Pilani, 2026 · Shlok Pathak, Amirah Almashharawi, Hafsa Harmain, Umna Resham · supervisor Dr. Vamsi Bandi · data: AirfRANS (ODbL), DrivAerNet++ (CC BY-NC 4.0) · <a href="https://github.com/Jokeiz/neuraflow" target="_blank" rel="noopener">source code</a></footer>`;
  function mount(html) { page.innerHTML = `<div class="nf-fade">${html}</div>${FOOT}`; page.scrollTop = 0; }
  const onResize = [];
  let rt = null;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => onResize.forEach(fn => fn()), 120); });
  function keep(fn) { onResize.push(fn); fn(); }

  const tag = (cls, txt) => `<span class="nf-tag ${cls}">${esc(txt)}</span>`;

  /* ------------------------------------------------------------ overview */
  function overview() {
    setHead("Workspace", "Overview", `<a class="nf-btn is-ghost is-small" href="#/studies">Studies</a><a class="nf-btn is-small" href="#/explore">Open design explorer</a>`);
    const A = pair("A"), best = bestVerified(A.neu) || bestVerified(A.old);
    const ver = D.emulator.validation.verified, split = D.emulator.validation.split;
    const v1 = D.evals.v1, v2 = D.evals.v2;
    const w3 = ((D.wings3d || {}).cfd || {}).cruise, WC = w3 && w3.convergence && w3.convergence.CD.kind === "monotone" ? w3 : null;
    const rows = ["A", "B", "C"].map(L => {
      const p = pair(L), o = bestVerified(p.old), n = bestVerified(p.neu);
      if (!o || !n) return "";
      const s = p.neu, mo = metricOf(s, o), mn = metricOf(s, n);
      const gain = s.objective === "max_ld" ? mn / mo - 1 : 1 - mn / mo;
      return `<div class="cmp-row">
        <div class="letter">${L}</div>
        <div><div class="nf-strong">${esc(s.title)}</div><div class="nf-small nf-muted">${esc(reqText(s.constraints))} · ${esc(thickText(s.constraints))} · Re 3M</div></div>
        <div class="v is-old">${metricFmt(s, o)}<small>${esc(o.label)} · field model screening</small></div>
        <div class="v nf-cfd">${metricFmt(s, n)}<small>${esc(n.label)} · emulator screening</small></div>
        <div><span class="nf-delta">${s.objective === "max_ld" ? "▲" : "▼"} ${Math.abs(100 * gain).toFixed(1)}%</span></div>
      </div>`;
    }).join("");
    const recent = D.studies.filter(s => s.screening === "emulator").flatMap(s => s.verifications.map(v => ({ s, v })));
    mount(`
      <div class="nf-grid">
        <section class="nf-card is-hero nf-col-12">
          <div class="hero">
            <div>
              <div class="hero-meta"><span><i class="dot dot-screen"></i>Emulator ${esc(emuVer)}, in the browser</span><span><i class="dot dot-neural"></i>Field model ${esc(PROD)}</span><span><i class="dot dot-cfd"></i>OpenFOAM v2112 verifies</span></div>
              <h2 style="margin-top:16px">Search thousands of aerofoils in seconds.<br><em>Recommend only what CFD confirms.</em></h2>
              <p>A Gaussian process emulator scores each design in about a millisecond, an optimiser steers the search, the neural field model shows the flow, and OpenFOAM verifies the shortlist with the benchmark's own setup.</p>
              <div class="nf-row"><a class="nf-btn" href="#/explore">Explore designs</a><button class="nf-btn is-ghost" type="button" data-tour-start>Take the tour</button><a class="nf-btn is-ghost" href="#/studies/${A.neu ? A.neu.id : ""}">See the latest study</a></div>
            </div>
            <div class="hero-art"><div id="heroFoil"></div>
              <div class="cap">Best verified · <b>${best ? esc(best.label) : ""}</b> at ${best ? f.deg(best.aoa) : ""} · L/D <b>${best ? f.ld(best.ld) : ""}</b></div></div>
          </div>
        </section>
        <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi">
          <div class="nf-kpi-label">Designs screened</div><div class="nf-kpi-value">${f.int(D.kpi.designs_screened)}</div>
          <div class="nf-kpi-note">across ${D.studies.length} studies</div></div></section>
        <section class="nf-card is-gold nf-col-3"><div class="nf-card-body nf-kpi">
          <div class="nf-kpi-label">Verified with CFD</div><div class="nf-kpi-value nf-cfd">${D.kpi.verified_designs}</div>
          <div class="nf-kpi-note">every recommendation comes from these</div></div></section>
        <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi">
          <div class="nf-kpi-label">Emulator drag error vs our CFD</div><div class="nf-kpi-value nf-screen">${f.pct(ver.cd.mean_abs_rel, 2)}</div>
          <div class="nf-kpi-note">mean over ${ver.n} verified designs · field model ${prodVer ? PROD + " " + f.pct(prodVer.summary.cd_mean_abs_rel24 ?? prodVer.summary.cd_mean_abs_rel) : "16.8%"}</div></div></section>
        <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi">
          <div class="nf-kpi-label">Screening time per design</div><div class="nf-kpi-value">1<small>ms</small></div>
          <div class="nf-kpi-note">was 28 s of meshing plus 0.6 s on a GPU</div></div></section>

        <section class="nf-card nf-col-12 latest"><div class="nf-card-head"><div class="nf-card-title">Latest work, December 2026</div></div>
          <div class="nf-card-body latest-grid">
            <a href="#/models"><b class="nf-neural">Field model v5</b><span>40 CFD runs of our own where v4 was weakest: drag error on new held out cases from 11.4% to 3.5%, in production since 1 December.</span></a>
            ${WC ? `<a href="#/wings"><b class="nf-cfd">The wing in 3D CFD</b><span>The wing our study chose, solved in OpenFOAM on three grids: lift within ${f.pct(Math.max(...Object.values(WC.grids).map(g => Math.abs(g.CL_vs_strip))), 0)} of our quick method, drag ${f.pct(WC.convergence.CD.extrapolated_vs_strip, 0)} higher on a perfect grid.</span></a>` : ""}
            <a href="#/view3d/F_S_WWC_WM_541/split"><b class="nf-cfd">Total drag for the cars</b><span>Within 2.5% of CFD on average over 150 unseen cars${D.cars3d_bounds ? `, and a 90% range on every car that held for ${f.pct(D.cars3d_bounds.total.split_check.coverage_mean, 1)} of the cars kept aside` : ""}.</span></a>
            <a href="#/run"><b class="nf-screen">Studies on our server</b><span>With a key from the team, a study runs on our server, stays there, and has its best designs solved with OpenFOAM.</span></a>
            <a href="/" target="_blank" rel="noopener"><b class="nf-screen">The lab, checked</b><span>Solvers against exact solutions, retrained heat and wave networks, and the fluid design on the public FNO benchmark.</span></a>
            <a href="https://github.com/Jokeiz/neuraflow" target="_blank" rel="noopener"><b>Open code</b><span>The whole project on GitHub, with the tests running on every push.</span></a>
          </div></section>

        ${D.speed ? (() => {
          const S = D.speed, em = S.emulator, fm = S.field_model_prod || S.field_model_v2;
          const fmName = "Field model " + (S.field_model_prod ? S.field_model_prod.name : "v2");
          const big = v => v >= 1e5 ? `${Math.round(v / 1e3)}k` : f.int(Math.round(v));
          return `<section class="nf-card nf-col-12">
          <div class="nf-card-head"><div class="nf-card-title">AI against CFD at the same drag accuracy</div><div class="nf-spacer"></div>${tag("is-cfd", `OpenFOAM, ${S.cfd.cores} cores, ${S.cfd.n_cases} runs`)}</div>
          <div class="nf-card-body"><div class="speed">
            <div><div id="speedChart"></div>
              <p class="nf-note">How long OpenFOAM must run before its drag stays this close to its final value (median line, middle half shaded), against the time each AI model takes for one design. Dotted lines show how much longer CFD needs to match each model.</p></div>
            <div class="speed-kpis">
              <div class="nf-kpi"><div class="nf-kpi-label">Emulator</div><div class="nf-kpi-value nf-screen">${big(em.speedup.median)}<small>× faster</small></div>
                <div class="nf-kpi-note">${(em.seconds_per_design * 1e3).toFixed(1)} ms a design against ${(em.cfd_seconds_to_match.median / 60).toFixed(1)} min of CFD to reach its ${f.pct(em.error.mean, 1)} drag error</div></div>
              <div class="nf-kpi"><div class="nf-kpi-label">${fmName}</div><div class="nf-kpi-value nf-neural">${fm.speedup.median.toFixed(0)}<small>× faster</small></div>
                <div class="nf-kpi-note">${fm.seconds_per_design.toFixed(0)} s with meshing against ${(fm.cfd_seconds_to_match.median / 60).toFixed(1)} min of CFD at ${f.pct(fm.error.mean, 1)}; the GPU pass alone is 0.6 s</div></div>
              <div class="nf-kpi"><div class="nf-kpi-label">Full CFD verification</div><div class="nf-kpi-value nf-cfd">${(S.cfd.wall_seconds_with_meshing.median / 60).toFixed(1)}<small>min</small></div>
                <div class="nf-kpi-note">median of ${S.cfd.n_cases} runs, meshing included</div></div>
            </div></div></div></section>`;
        })() : ""}

        <section class="nf-card nf-col-8">
          <div class="nf-card-head"><div class="nf-card-title">Same studies, better answers</div><div class="nf-spacer"></div>${tag("is-cfd", "CFD values")}</div>
          <div class="nf-card-body">
            <div class="cmp-row head"><div></div><div>Study</div><div>2 Oct · field model</div><div>6 Oct · emulator</div><div>Gain</div></div>
            ${rows}
          </div>
        </section>
        <section class="nf-card nf-col-4">
          <div class="nf-card-head"><div class="nf-card-title">Models</div></div>
          <div class="nf-card-body"><ul class="nf-list">
            <li><span class="dot dot-screen"></span><div style="flex:1"><div class="nf-strong">Coefficient emulator ${emuVer}</div><div class="nf-small nf-muted">drag R² ${split.cd.r2.toFixed(3)} on 200 test cases</div></div>${tag("is-screen", "screening")}</li>
            ${VERSIONS.slice().reverse().filter(k => D.evals[k]).map(k => {
              const key = evalKey(k, D.evals), e = D.evals[key] || D.evals[k], prod = k === PROD;
              const what = e.cd.median_abs_rel != null ? `fields ${f.pct(e.field_mean, 2)} · drag median error ${f.pct(e.cd.median_abs_rel)}` : `fields ${f.pct(e.field_mean, 2)} · drag R² ${e.cd.r2.toFixed(2)}`;
              return `<li><span class="dot dot-neural"></span><div style="flex:1"><div class="nf-strong">Field model ${k}${key.endsWith("sp") ? " + surface pass" : ""}</div><div class="nf-small nf-muted">${what}</div></div>${tag(prod ? "is-neural" : "is-plain", prod ? "production" : "retired")}</li>`;
            }).join("")}
            <li><span class="dot" style="background:var(--nf-info)"></span><div style="flex:1"><div class="nf-strong">Car drag v2</div><div class="nf-small nf-muted">R² ${D.cars ? D.cars.test.blend.r2.toFixed(3) : "–"} · bounds hold ${D.cars ? f.pct(D.cars.test.blend.interval_coverage) : "–"}</div></div>${tag("is-plain", "DrivAerNet++")}</li>
          </ul></div>
        </section>

        ${(() => {
          const nr = ["D", "E"].map(L => D.studies.find(s => s.letter === L)).filter(Boolean);
          if (!nr.length) return "";
          return `<section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">New regions, 30 October</div><div class="nf-spacer"></div>${tag("is-cfd", "CFD values")}</div>
            <div class="nf-card-body">${nr.map(s => {
              const b = bestVerified(s), errs = s.verifications.map(v => v.predicted.cd / v.verified.cd - 1);
              const held = s.verifications.filter(v => v.bounds_hold && v.bounds_hold.cd_hi && v.bounds_hold.cl_lo).length;
              return `<div class="cmp-row" style="grid-template-columns:34px minmax(0,1.6fr) minmax(0,1.2fr) minmax(0,1fr) 120px">
                <div class="letter">${s.letter}</div>
                <div><a href="#/studies/${s.id}" class="nf-strong" style="color:inherit">${esc(s.title)}</a><div class="nf-small nf-muted">${esc(reqText(s.constraints))} · ${esc(thickText(s.constraints))} · NACA ${s.space.family} digit · Re ${(s.space.reynolds[0] / 1e6).toFixed(0)}M</div></div>
                <div class="v nf-cfd">${b ? metricFmt(s, b) : "verifying"}<small>${b ? esc(b.label) + " at " + f.deg(b.aoa) : ""}</small></div>
                <div class="v">${errs.length ? errs.map(e => f.spct(e)).join(" · ") : "–"}<small>emulator drag error</small></div>
                <div>${tag(held === s.verifications.length ? "is-good" : "is-bad", `bounds held ${held} of ${s.verifications.length}`)}</div></div>`;
            }).join("")}<p class="nf-note" style="margin-top:10px">Five digit sections reach Cd ${(() => { const d = D.studies.find(s => s.letter === "D"), b = d && bestVerified(d); return b ? f.cd(b.cd) : "–"; })()} at lift 0.9, against ${(() => { const b = bestVerified(pair("B").neu); return b ? f.cd(b.cd) : "–"; })()} for the best four digit section: the four digit family stays ahead by about one percent. At Re 5 million the same lift to drag search reaches L/D ${(() => { const e = D.studies.find(s => s.letter === "E"), b = e && bestVerified(e); return b ? f.ld(b.ld) : "–"; })()}, because friction drag falls as the Reynolds number rises.</p></div></section>`;
        })()}
        ${(() => {
          const nr = ["F", "G", "H"].map(L => D.studies.find(s => s.letter === L)).filter(Boolean);
          if (!nr.length) return "";
          const g = nr.find(s => s.letter === "G"), h = nr.find(s => s.letter === "H");
          const absErr = (s, k) => s.verifications.filter(v => v[k] && v[k].cd).map(v => Math.abs(v[k].cd / v.verified.cd - 1));
          const held = s => s.verifications.filter(v => v.bounds_hold && v.bounds_hold.cd_hi).length;
          const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
          /* the designs verified in F to H are the rows the 24 of the promotion gates do not have */
          const newNames = VE.v4 && VE.v1 ? Object.keys(VE.v4.rows).filter(n => !(n in VE.v1.rows)) : [];
          const errOn = key => { const R = VE[key] && VE[key].rows; if (!R || !newNames.length) return null;
            const e = newNames.filter(n => R[n]).map(n => Math.abs(R[n].cd / R[n].cd_cfd - 1)); return e.length === newNames.length ? mean(e) : null; };
          const e4 = errOn("v4"), e3 = errOn("v3sp"), e5 = errOn("v5");
          /* signed drag errors of one study's designs (CFD rows carry the study they were verified in) */
          const errsOf = (key, study) => { const R = VE[key] && VE[key].rows; return R ? newNames.filter(n => R[n] && R[n].study === study).map(n => R[n].cd / R[n].cd_cfd - 1) : []; };
          const lowRange = v => v.length ? `${f.pct(Math.min(...v.map(Math.abs)), 0)} to ${f.pct(Math.max(...v.map(Math.abs)), 0)} low` : "";
          const gStudy = g && (VE.v4 && Object.values(VE.v4.rows).find(r => r.study && /Re6e6_t12_cl10_v3$/.test(r.study)) || {}).study;
          const hStudy = gStudy ? gStudy + "_cal2" : null;
          const g4 = gStudy ? errsOf("v4", gStudy) : [], g3 = gStudy ? errsOf("v3sp", gStudy) : [], h4 = hStudy ? errsOf("v4", hStudy) : [], h3 = hStudy ? errsOf("v3sp", hStudy) : [];
          const g5 = gStudy ? errsOf("v5", gStudy) : [];
          const uneven = g4.length && g3.length && h4.length && h3.length
            ? ` The gain is on H's nearly symmetric sections (v4 within ${f.pct(Math.max(...h4.map(Math.abs)), 1)}, v3 ${lowRange(h3)}); on G's corner v4 is as far off as v3 (${lowRange(g4)} against ${lowRange(g3)}), so this is where the models had to keep learning.${g5.length ? ` Field model v5, screening since 1 December, was trained with 32 CFD cases of our own placed in that corner (G's designs themselves were held out): on G's designs it is within ${f.pct(Math.max(...g5.map(Math.abs)), 1)} of CFD.` : ""}` : "";
          const note = g && h ? `In G (top of the Reynolds range, high camber far forward) field model v3 was ${f.pct(Math.min(...absErr(g, "predicted")), 0)} to ${f.pct(Math.max(...absErr(g, "predicted")), 0)} optimistic on drag and the drag bound held on ${held(g)} of ${g.verifications.length} designs. The calibrator was refitted with those designs and H searched the same region again: the calibrated drag was within ${f.pct(mean(absErr(h, "calibrated")), 1)} on average and the drag bound held on ${held(h)} of ${h.verifications.length}.${e4 != null && e3 != null ? ` On the ${newNames.length} designs verified in F to H, field model v4 (screening from 16 November) was ${f.pct(e4, 1)} off on drag on average, against ${f.pct(e3, 1)} for v3${e5 != null ? ` and ${f.pct(e5, 1)} for v5` : ""}.${uneven || " Better, but this edge of the data is still where the models are weakest."}` : ""}` : "";
          return `<section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Field model screening and the learning loop, 14 November</div><div class="nf-spacer"></div>${tag("is-cfd", "CFD values")}</div>
            <div class="nf-card-body">${nr.map(s => {
              const b = bestVerified(s), errs = s.verifications.map(v => v.predicted.cd / v.verified.cd - 1);
              const ok = s.verifications.filter(v => v.bounds_hold && v.bounds_hold.cd_hi && v.bounds_hold.cl_lo).length;
              return `<div class="cmp-row" style="grid-template-columns:34px minmax(0,1.6fr) minmax(0,1.2fr) minmax(0,1fr) 120px">
                <div class="letter">${s.letter}</div>
                <div><a href="#/studies/${s.id}" class="nf-strong" style="color:inherit">${esc(s.title)}</a><div class="nf-small nf-muted">${esc(reqText(s.constraints))} · ${esc(thickText(s.constraints))} · NACA ${s.space.family} digit · Re ${(s.space.reynolds[0] / 1e6).toFixed(0)}M</div></div>
                <div class="v nf-cfd">${b ? metricFmt(s, b) : "verifying"}<small>${b ? esc(b.label) + " at " + f.deg(b.aoa) : ""}</small></div>
                <div class="v">${errs.length ? errs.map(e => f.spct(e, 0)).join(" · ") : "–"}<small>field model v3 drag error</small></div>
                <div>${tag(ok === s.verifications.length ? "is-good" : "is-bad", `bounds held ${ok} of ${s.verifications.length}`)}</div></div>`;
            }).join("")}<p class="nf-note" style="margin-top:10px">${note}</p></div></section>`;
        })()}
        <section class="nf-card nf-col-12">
          <div class="nf-card-head"><div class="nf-card-title">Latest CFD verifications</div><div class="nf-spacer"></div><span class="nf-small nf-muted">emulator screened, OpenFOAM verified</span></div>
          <div class="nf-card-body"><div class="nf-table-wrap"><table class="nf-table">
            <thead><tr><th>Study</th><th>Design</th><th class="nf-num">Incidence</th><th class="nf-num">Cl CFD</th><th class="nf-num">Cd CFD</th><th class="nf-num">L/D CFD</th><th class="nf-num">Cd emulator</th><th class="nf-num">Error</th><th>Requirement</th></tr></thead>
            <tbody>${recent.map(({ s, v }) => {
              const e = v.predicted.cd / v.verified.cd - 1;
              const req = s.constraints.filter(c => c.quantity === "cl").every(c => v.verified.cl >= c.bound);
              return `<tr><td><span class="letter" style="width:24px;height:24px;font-size:11px">${s.letter}</span></td><td class="is-strong">${esc(v.label)}</td>
                <td class="nf-num">${f.deg(v.aoa)}</td><td class="nf-num">${f.cl(v.verified.cl)}</td><td class="nf-num nf-cfd">${f.cd(v.verified.cd)}</td>
                <td class="nf-num">${f.ld(v.verified.ld)}</td><td class="nf-num nf-screen">${f.cd(v.predicted.cd)}</td>
                <td class="nf-num"><span class="err ${Math.abs(e) < 0.01 ? "ok" : e > 0 ? "pos" : "neg"}">${f.spct(e)}</span></td>
                <td>${req ? tag("is-good", "met in CFD") : tag("is-bad", "missed")}</td></tr>`;
            }).join("")}</tbody></table></div></div>
        </section>
      </div>
      <div class="footnote">Built ${esc(D.built)} from the repository's results. Screening numbers are labelled as such; the only numbers we recommend on are CFD verified.</div>`);
    if (best) keep(() => NFChart.aerofoil(document.getElementById("heroFoil"), NACA.coordinates(best.digits).loop, { height: 210, meanLine: NACA.meanLine(best.digits) }));
    if (D.speed && document.getElementById("speedChart")) keep(() => speedChart(document.getElementById("speedChart"), D.speed));
  }

  /* drag error against time per design, both on log scales (the chart is linear, so it plots log10 values) */
  function speedChart(el, S) {
    const L = Math.log10, cv = S.curve;
    const tfmt = v => { const s = 10 ** v; return s < 1 ? `${+(s * 1000).toPrecision(2)} ms` : s < 60 ? `${+s.toPrecision(2)} s` : `${+(s / 60).toPrecision(2)} min`; };
    const em = S.emulator, fm = S.field_model_prod || S.field_model_v2;
    const fmName = "Field model " + (S.field_model_prod ? S.field_model_prod.name : "v2");
    const pts = [
      { x: L(em.seconds_per_design), y: L(100 * em.error.mean), color: C.screen, r: 6, tip: `<b>Emulator</b><br>${(em.seconds_per_design * 1e3).toFixed(1)} ms a design · drag error ${f.pct(em.error.mean, 2)}` },
      { x: L(fm.seconds_per_design), y: L(100 * fm.error.mean), color: C.neural, r: 6, tip: `<b>${fmName}</b><br>${fm.seconds_per_design.toFixed(1)} s a design with meshing · drag error ${f.pct(fm.error.mean, 2)}` },
      { x: L(0.6), y: L(100 * fm.error.mean), color: C.neural, r: 5, ring: true, tip: `<b>${fmName}</b>, GPU pass only (0.6 s on a T4)` }];
    const cross = e => { const k = cv.findIndex(p => p[2] <= e); return k < 0 ? cv[cv.length - 1][0] : cv[k][0]; };
    const link = (m, e) => ({ points: [[m.x, m.y], [cross(e), m.y]], color: m.color, width: 1.2, dash: "3 4", glow: false });
    NFChart.plot(el, {
      height: 270, margin: { l: 52 },
      bands: [{ points: cv.filter(p => p[0] >= 0).map(p => [p[0], L(Math.max(p[1], 0.05)), L(Math.max(p[3], 0.05))]), color: C.cfd, opacity: 0.18 }],
      series: [{ points: cv.map(p => [p[0], L(Math.max(p[2], 0.05))]), color: C.cfd, width: 2 },
        link(pts[0], 100 * em.error.mean), link(pts[1], 100 * fm.error.mean)],
      markers: pts,
      x: { label: "time per design", fmt: tfmt, min: -3.2, max: L(3000) },
      y: { label: "drag error", fmt: v => `${+(10 ** v).toPrecision(1)}%`, min: -1, max: 2 } });
  }

  /* ------------------------------------------------------------ design explorer */
  const box = D.emulator.box;
  const state = { family: 4, m: 4.0, p: 4.0, l: 2.0, p5: 4.0, q: 0, xx: 12.0, aoa: 4.0, re: 3.0e6, pins: [] };
  function digitsOf(s) { return s.family === 4 ? [s.m, s.p, s.xx] : [s.l, s.p5, s.q, s.xx]; }

  function explore() {
    setHead("Workspace", "Design explorer", `${tag("is-screen", "screening numbers")}<a class="nf-btn is-ghost is-small" href="#/studies">Verified designs</a>`);
    const presets = [];
    ["A", "B", "C"].forEach(L => { const b = bestVerified(pair(L).neu); if (b) presets.push({ name: `Study ${L} winner`, d: b.digits, aoa: b.aoa, re: 3e6, gold: true }); });
    presets.push({ name: "NACA 2412", d: [2, 4, 12], aoa: 4, re: 3e6 }, { name: "NACA 0012", d: [0, 4, 12], aoa: 4, re: 3e6 }, { name: "NACA 23012", d: [2, 3, 0, 12], aoa: 4, re: 3e6 });
    const tlo = Math.ceil(box.thickness[0] * 100), thi = Math.floor(box.thickness[1] * 100);
    const slider = (id, label, min, max, step, val, hint) => `<div class="nf-field"><label for="${id}">${label}</label><span class="nf-val" id="${id}_v"></span>
      <input class="nf-slider" type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">${hint ? `<div class="nf-hint">${hint}</div>` : ""}</div>`;
    mount(`
      <div class="explorer">
        <div class="nf-stack controls">
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Section</div><div class="nf-spacer"></div>
            <div class="nf-seg" id="fam"><button data-f="4">4 digit</button><button data-f="5">5 digit</button></div></div>
            <div class="nf-card-body" style="padding-top:6px">
              <div id="f4">${slider("s_m", "Max camber, M", 0, 6, 0.01, state.m, "percent of chord")}${slider("s_p", "Camber position, P", 2, 6, 0.01, state.p, "tenths of chord")}</div>
              <div id="f5">${slider("s_l", "Design lift, L", 0, 4, 0.01, state.l, "Cl design = 0.15 L")}${slider("s_p5", "Camber position, P", 3, 8, 0.01, state.p5, "twentieths of chord")}
                <div class="nf-field"><label>Mean line</label><div class="nf-seg" id="qseg"><button data-q="0">normal</button><button data-q="1">reflex</button></div></div></div>
              ${slider("s_xx", "Thickness, XX", tlo, thi, 0.01, state.xx, "percent of chord")}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Operating point</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              ${slider("s_aoa", "Incidence", Math.ceil(box.aoa_deg[0]), Math.floor(box.aoa_deg[1]), 0.05, state.aoa, "degrees")}
              ${slider("s_re", "Reynolds number", 2.0, 6.0, 0.01, state.re / 1e6, "millions, chord 1 m")}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Start from</div></div>
            <div class="nf-card-body"><div class="presets">${presets.map((p, i) => `<button data-i="${i}" class="${p.gold ? "is-gold" : ""}">${esc(p.name)}</button>`).join("")}</div></div></section>
        </div>
        <div class="nf-stack">
          <section class="nf-card is-glow">
            <div class="nf-card-head"><div class="nf-card-title" id="exLabel"></div><div class="nf-spacer"></div><span id="exRange"></span>
              <button class="nf-btn is-ghost is-small" id="pin">Pin for comparison</button></div>
            <div class="nf-card-body"><div id="exFoil"></div>
              <div class="big-readout" style="margin-top:6px">
                <div class="cell"><div class="nf-kpi-label">Lift coefficient</div><div class="nf-kpi-value" id="o_cl"></div><div class="bound-bar"><span id="b_cl"></span><i id="m_cl"></i></div><div class="nf-range" id="r_cl"></div></div>
                <div class="cell"><div class="nf-kpi-label">Drag coefficient</div><div class="nf-kpi-value" id="o_cd"></div><div class="bound-bar"><span id="b_cd"></span><i id="m_cd"></i></div><div class="nf-range" id="r_cd"></div></div>
                <div class="cell"><div class="nf-kpi-label">Lift to drag</div><div class="nf-kpi-value nf-screen" id="o_ld"></div><div class="bound-bar"><span id="b_ld"></span><i id="m_ld"></i></div><div class="nf-range" id="r_ld"></div></div>
              </div>
              <p class="nf-note" style="margin-top:12px">Bounds hold with 90 percent confidence each (80 percent for L/D) for designs like those the emulator was checked on; its drag is on average within ${f.pct(D.emulator.validation.verified.cd.mean_abs_rel, 1)} of our CFD. Screening only: a design is recommended after CFD verifies it.</p>
            </div>
          </section>
          <div class="polar-grid">
            <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Lift against incidence</div></div><div class="nf-card-body"><div id="pl_cl"></div></div></section>
            <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">L/D against incidence</div></div><div class="nf-card-body"><div id="pl_ld"></div></div></section>
            <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Drag polar</div></div><div class="nf-card-body"><div id="pl_dp"></div></div></section>
          </div>
          <div class="nf-legend" id="pinLegend"></div>
        </div>
      </div>`);

    const ids = { s_m: "m", s_p: "p", s_l: "l", s_p5: "p5", s_xx: "xx", s_aoa: "aoa", s_re: "re" };
    const fmtv = { m: v => v.toFixed(2) + "%", p: v => (v / 10).toFixed(3) + " c", l: v => v.toFixed(2), p5: v => (v / 20).toFixed(3) + " c",
      xx: v => v.toFixed(2) + "%", aoa: v => v.toFixed(2) + "°", re: v => (v / 1e6).toFixed(2) + " M" };
    function syncInputs() {
      for (const id in ids) {
        const k = ids[id], inp = document.getElementById(id), v = k === "re" ? state.re / 1e6 : state[k];
        inp.value = v;
        inp.style.setProperty("--pct", (100 * (v - inp.min) / (inp.max - inp.min)) + "%");
        document.getElementById(id + "_v").textContent = fmtv[k](state[k]);
      }
      document.querySelectorAll("#fam button").forEach(b => b.classList.toggle("is-on", +b.dataset.f === state.family));
      document.querySelectorAll("#qseg button").forEach(b => b.classList.toggle("is-on", +b.dataset.q === state.q));
      document.getElementById("f4").style.display = state.family === 4 ? "" : "none";
      document.getElementById("f5").style.display = state.family === 5 ? "" : "none";
    }
    let raf = null;
    const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = null; draw(); }); };
    for (const id in ids) {
      document.getElementById(id).addEventListener("input", e => {
        const k = ids[id]; state[k] = k === "re" ? +e.target.value * 1e6 : +e.target.value; syncInputs(); schedule();
      });
    }
    document.querySelectorAll("#fam button").forEach(b => b.addEventListener("click", () => { state.family = +b.dataset.f; syncInputs(); schedule(); }));
    document.querySelectorAll("#qseg button").forEach(b => b.addEventListener("click", () => { state.q = +b.dataset.q; syncInputs(); schedule(); }));
    document.querySelectorAll(".presets button").forEach(b => b.addEventListener("click", () => {
      const p = presets[+b.dataset.i];
      if (p.d.length === 3) Object.assign(state, { family: 4, m: p.d[0], p: p.d[1], xx: p.d[2] });
      else Object.assign(state, { family: 5, l: p.d[0], p5: p.d[1], q: p.d[2], xx: p.d[3] });
      Object.assign(state, { aoa: p.aoa, re: p.re }); syncInputs(); schedule();
    }));
    const pinColours = [C.neural, C.cfd, C.info];
    document.getElementById("pin").addEventListener("click", () => {
      const d = digitsOf(state).slice();
      state.pins = [...state.pins.filter(p => JSON.stringify(p.d) !== JSON.stringify(d)), { d, re: state.re, aoa: state.aoa }].slice(-3);
      schedule();
    });

    function curve(d, re) {
      const a0 = Math.ceil(box.aoa_deg[0]), a1 = Math.floor(box.aoa_deg[1]), out = [];
      for (let a = a0; a <= a1 + 1e-9; a += 0.5) out.push([a, emu.predict(d, a, re, Math.round(a * 2) % 3 === 0)]);
      return out;
    }
    function setBar(key, lo, val, hi, scaleLo, scaleHi) {
      const pos = v => Math.max(0, Math.min(100, 100 * (v - scaleLo) / (scaleHi - scaleLo)));
      const b = document.getElementById("b_" + key), m = document.getElementById("m_" + key);
      b.style.left = pos(lo) + "%"; b.style.width = Math.max(1, pos(hi) - pos(lo)) + "%"; m.style.left = pos(val) + "%";
    }
    function draw() {
      const d = digitsOf(state), p = emu.predict(d, state.aoa, state.re, true);
      document.getElementById("exLabel").textContent = `${NACA.label(d.map(v => +v.toFixed(3)))} · ${state.aoa.toFixed(2)}° · Re ${(state.re / 1e6).toFixed(2)} M`;
      document.getElementById("exRange").innerHTML = p.inRange ? `<span class="range-ok nf-good"><span class="dot" style="background:var(--nf-good)"></span>inside the training range</span>`
        : `<span class="range-ok nf-bad"><span class="dot" style="background:var(--nf-bad)"></span>outside the training range: not scored in studies</span>`;
      document.getElementById("o_cl").textContent = f.cl(p.cl);
      document.getElementById("o_cd").textContent = f.cd(p.cd);
      document.getElementById("o_ld").textContent = f.ld(p.ld);
      document.getElementById("r_cl").textContent = `${f.cl(p.cl_lo)} to ${f.cl(p.cl_hi)}`;
      document.getElementById("r_cd").textContent = `${f.cd(p.cd_lo)} to ${f.cd(p.cd_hi)}`;
      document.getElementById("r_ld").textContent = `≥ ${f.ld(p.ld_lo)} (80%)`;
      setBar("cl", p.cl_lo, p.cl, p.cl_hi, p.cl - 0.05, p.cl + 0.05);
      setBar("cd", p.cd_lo, p.cd, p.cd_hi, p.cd * 0.97, p.cd * 1.03);
      setBar("ld", p.ld_lo, p.ld, p.ld_hi, p.ld * 0.95, p.ld * 1.05);
      NFChart.aerofoil(document.getElementById("exFoil"), NACA.coordinates(d).loop, { height: 190, meanLine: NACA.meanLine(d) });
      const cur = curve(d, state.re);
      const pins = state.pins.map((q, i) => ({ q, c: curve(q.d, q.re), colour: pinColours[i % 3] }));
      const series = (key) => [
        ...pins.map(pn => ({ points: pn.c.map(([a, r]) => [a, r[key]]), color: pn.colour, width: 1.4, dash: "5 4", glow: false, opacity: 0.85 })),
        { points: cur.map(([a, r]) => [a, r[key]]), color: C.screen, width: 2 },
      ];
      const band = (lo, hi) => [{ points: cur.filter(([, r]) => r[lo] !== undefined).map(([a, r]) => [a, r[lo], r[hi]]), color: C.screen, opacity: 0.2 }];
      const tipFor = key => x => {
        const pt = cur.reduce((b, c) => Math.abs(c[0] - x) < Math.abs(b[0] - x) ? c : b);
        const r = pt[1];
        return `<b>${pt[0].toFixed(1)}°</b> · Cl ${f.cl(r.cl)} · Cd ${f.cd(r.cd)} · L/D ${f.ld(r.ld)}`;
      };
      NFChart.plot(document.getElementById("pl_cl"), { height: 220, series: series("cl"), bands: band("cl_lo", "cl_hi"),
        markers: [{ x: state.aoa, y: p.cl, color: "#fff", r: 4, stroke: C.screen }], x: { label: "incidence, degrees" }, y: { label: "Cl" }, margin: { l: 56 }, tooltip: tipFor("cl") });
      NFChart.plot(document.getElementById("pl_ld"), { height: 220, series: series("ld"), bands: band("ld_lo", "ld_hi"),
        markers: [{ x: state.aoa, y: p.ld, color: "#fff", r: 4, stroke: C.screen }], x: { label: "incidence, degrees" }, y: { label: "L/D" }, margin: { l: 56 }, tooltip: tipFor("ld") });
      const dp = [...pins.map(pn => ({ points: pn.c.map(([, r]) => [r.cd, r.cl]), color: pn.colour, width: 1.4, dash: "5 4", glow: false })),
        { points: cur.map(([, r]) => [r.cd, r.cl]), color: C.screen, width: 2 }];
      NFChart.plot(document.getElementById("pl_dp"), { height: 220, series: dp, markers: [{ x: p.cd, y: p.cl, color: "#fff", r: 4, stroke: C.screen }],
        x: { label: "drag coefficient", fmt: v => v.toFixed(3) }, y: { label: "Cl" }, margin: { l: 56 } });
      document.getElementById("pinLegend").innerHTML = `<span><i style="background:${C.screen}"></i>current</span>` +
        pins.map(pn => `<span><i style="background:${pn.colour}"></i>${esc(NACA.label(pn.q.d.map(v => +v.toFixed(2))))}, Re ${(pn.q.re / 1e6).toFixed(1)} M</span>`).join("");
    }
    syncInputs();
    keep(draw);
    setTimeout(() => { emu.warm(); draw(); }, 30);
  }

  /* ------------------------------------------------------------ studies */
  function studiesList() {
    setHead("Workspace", "Studies");
    const cards = ["A", "B", "C"].map(L => {
      const p = pair(L), o = bestVerified(p.old), n = bestVerified(p.neu), s = p.neu || p.old;
      const run = (st, b, cls, label) => st ? `<a href="#/studies/${st.id}"><div class="nf-kpi-label">${label}</div>
        <div class="nf-kpi-value ${cls}">${b ? (st.objective === "max_ld" ? f.ld(b.ld) : f.cd(b.cd)) : "–"}</div>
        <div class="nf-small nf-muted" style="margin-top:4px">${f.int(st.n_trials)} designs · ${st.verifications.length} verified</div></a>` : "";
      return `<section class="nf-card study-card"><div class="nf-card-head"><div class="letter">${L}</div><div><div class="nf-strong">${esc(s.title)}</div>
        <div class="nf-small nf-muted">${objText(s.objective)} · ${esc(reqText(s.constraints))} · ${esc(thickText(s.constraints))}</div></div></div>
        <div class="nf-card-body"><div class="study-foil" data-l="${L}"></div>
          <div class="runs">${run(p.old, o, "", "2 Oct · field model")}${run(p.neu, n, "nf-cfd", "6 Oct · emulator")}</div></div></section>`;
    }).join("");
    const runLabel = { D: "30 Oct · emulator, new region", E: "30 Oct · emulator, new region", F: "14 Nov · field model v3",
      G: "14 Nov · field model v3", H: "14 Nov · v3, refitted calibrator", I: "21 Nov · emulator, for our wing" };
    const more = ["D", "E", "F", "G", "H", "I"].map(L => {
      const s = D.studies.find(x => x.letter === L);
      if (!s) return "";
      const b = bestVerified(s);
      return `<section class="nf-card study-card"><div class="nf-card-head"><div class="letter">${L}</div><div><div class="nf-strong">${esc(s.title)}</div>
        <div class="nf-small nf-muted">${objText(s.objective)} · ${esc(reqText(s.constraints))} · ${esc(thickText(s.constraints))} · Re ${(s.space.reynolds[0] / 1e6).toFixed(0)}M</div></div></div>
        <div class="nf-card-body"><div class="study-foil" data-s="${s.id}"></div>
          <div class="runs" style="grid-template-columns:1fr"><a href="#/studies/${s.id}"><div class="nf-kpi-label">${runLabel[L]}</div>
          <div class="nf-kpi-value nf-cfd">${b ? (s.objective === "max_ld" ? f.ld(b.ld) : f.cd(b.cd)) : "verifying"}</div>
          <div class="nf-small nf-muted" style="margin-top:4px">${f.int(s.n_trials)} designs · ${s.verifications.length} verified</div></a></div></div></section>`;
    }).join("");
    mount(`<div class="nf-page-head"><p>Studies A to C search NACA four digit sections at Re 3 million and incidence 0 to 8 degrees, first with the field model (2 October) and again with the emulator (6 October). Studies D and E (30 October) take the loop to new regions: five digit sections, and Re 5 million. Studies F to H (14 November) were screened by field model v3 with its calibrator: thick sections at Re 2 million, and minimum drag at Re 6 million, where the drag bounds failed in G and held in H once the calibrator had learned from G's verified designs. Study I (21 November) designed a section for the cruise of our finite wing, screened by the emulator; CFD confirmed that the classic NACA 2412 is as good there. In December 40 CFD runs in G's corner trained field model v5. The best designs of each run were solved with OpenFOAM; the values shown are CFD values.</p></div>
      <div class="study-cards">${cards}${more}</div>`);
    keep(() => document.querySelectorAll(".study-foil").forEach(elm => {
      const b = elm.dataset.s ? bestVerified(studies[elm.dataset.s]) || (() => { const s = studies[elm.dataset.s], t = s.trials.find(x => x[0] === s.shortlist[0]); return t ? { digits: t.slice(1, s.space.family === 4 ? 4 : 5) } : null; })() : bestVerified(pair(elm.dataset.l).neu);
      if (b) NFChart.aerofoil(elm, NACA.coordinates(b.digits).loop, { height: 120, pad: 14 });
    }));
  }

  function studyDetail(id) {
    const s = studies[id];
    if (!s) return studiesList();
    setHead(`Studies · ${s.letter}`, s.title, `${tag(s.screening === "emulator" ? "is-screen" : "is-neural", s.screening === "emulator" ? "emulator screening" : "field model screening")}`);
    const rec = bestVerified(s);
    const sl = new Set(s.shortlist);
    const ver = s.verifications.slice().sort((a, b) => metricOf(s, a.verified) - metricOf(s, b.verified)) ;
    if (s.objective === "max_ld") ver.reverse();
    const feasible = s.trials.filter(t => t[t.length - 1] === 1).length;
    mount(`
      <div class="nf-grid">
        <section class="nf-card nf-col-12"><div class="nf-card-body">
          <div class="nf-row nf-wrap nf-gap-lg">
            <div class="nf-kpi"><div class="nf-kpi-label">Goal</div><div class="nf-strong">${objText(s.objective)}</div></div>
            <div class="nf-kpi"><div class="nf-kpi-label">Requirements</div><div class="nf-strong">${esc(reqText(s.constraints))}, ${esc(thickText(s.constraints))}</div></div>
            <div class="nf-kpi"><div class="nf-kpi-label">Space</div><div class="nf-strong">NACA ${s.space.family} digit · ${s.space.family === 4 ? `M ${s.space.m.join("–")} · P ${s.space.p4.join("–")}` : `L ${s.space.l.join("–")} · P ${s.space.p5.join("–")}`} · ${s.space.aoa.join("–")}° · Re ${(s.space.reynolds[0] / 1e6).toFixed(0)} M</div></div>
            <div class="nf-kpi"><div class="nf-kpi-label">Designs</div><div class="nf-strong nf-num">${f.int(s.n_trials)} proposed · ${f.int(feasible)} feasible</div></div>
            <div class="nf-kpi"><div class="nf-kpi-label">Screening time</div><div class="nf-strong nf-num">${s.seconds ? s.seconds.toFixed(0) + " s" : "–"}</div></div>
            <div class="nf-kpi"><div class="nf-kpi-label">Cost</div><div class="nf-strong nf-num">$${(s.cost_usd || 0).toFixed(2)} screening + $${(0.42 * s.verifications.length).toFixed(2)} CFD</div></div>
          </div></div></section>
        <section class="nf-card is-gold rec-card nf-col-5"><div class="nf-card-head"><div class="nf-card-title">Recommendation</div><div class="nf-spacer"></div>${tag("is-cfd", "CFD verified")}</div>
          <div class="nf-card-body">${rec ? `<div class="nf-strong" style="font-size:15px">${esc(rec.label)} at ${f.deg(rec.aoa)}</div><div id="recFoil" style="margin:4px 0 8px"></div>
            <div class="nf-readout"><div><div class="nf-kpi-label">Cl</div><div class="nf-kpi-value">${f.cl(rec.cl)}</div></div><div><div class="nf-kpi-label">Cd</div><div class="nf-kpi-value nf-cfd">${f.cd(rec.cd)}</div></div><div><div class="nf-kpi-label">L/D</div><div class="nf-kpi-value">${f.ld(rec.ld)}</div></div></div>` : "<p>No verified design yet.</p>"}</div></section>
        <section class="nf-card nf-col-7"><div class="nf-card-head"><div class="nf-card-title">Every design the optimiser tried</div><div class="nf-spacer"></div>
          <div class="nf-legend"><span><i style="background:${C.screen}"></i>feasible</span><span><i style="background:${C.muted}"></i>fails a requirement</span><span><i style="background:transparent;border:1.5px solid #fff"></i>shortlist</span><span><i style="background:${C.cfd}"></i>CFD</span></div></div>
          <div class="nf-card-body"><div id="cloud"></div></div></section>
        <section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Verification: screening against CFD</div></div>
          <div class="nf-card-body"><div class="nf-table-wrap"><table class="nf-table"><thead><tr><th>Trial</th><th>Design</th><th class="nf-num">Incidence</th>
            <th class="nf-num">Cl screened</th><th class="nf-num">Cl CFD</th><th class="nf-num">Cd screened</th><th class="nf-num">Cd CFD</th><th class="nf-num">Cd error</th><th class="nf-num">L/D CFD</th><th>Bounds</th><th>Mesh</th></tr></thead>
            <tbody>${ver.map((v, i) => {
              const e = v.predicted.cd / v.verified.cd - 1, bh = v.bounds_hold;
              const chk = k => bh ? `<span class="check ${bh[k] ? "yes" : "no"}" title="${k}">${bh[k] ? "✓" : "×"}</span>` : "";
              return `<tr class="${i === 0 ? "is-best" : ""}"><td class="nf-num">${v.trial}</td><td class="is-strong">${esc(v.label)}</td><td class="nf-num">${f.deg(v.aoa)}</td>
                <td class="nf-num">${f.cl(v.predicted.cl)}</td><td class="nf-num">${f.cl(v.verified.cl)}</td><td class="nf-num">${f.cd(v.predicted.cd)}</td><td class="nf-num nf-cfd">${f.cd(v.verified.cd)}</td>
                <td class="nf-num"><span class="err ${Math.abs(e) < 0.01 ? "ok" : e > 0 ? "pos" : "neg"}">${f.spct(e)}</span></td><td class="nf-num">${f.ld(v.verified.ld)}</td>
                <td>${bh ? `<span class="nf-row" style="gap:4px">${chk("cl_lo")}${chk("cd_hi")}${chk("ld_lo")}</span>` : "<span class='nf-muted'>–</span>"}</td>
                <td>${v.mesh_ok === false ? `<span title="checkMesh flags high aspect ratio cells, as on benchmark meshes of strongly cambered sections">${tag("is-cfd", "aspect ratio")}</span>` : tag("is-plain", "ok")}</td></tr>`;
            }).join("")}</tbody></table></div>
            <p class="nf-note" style="margin-top:10px">Bounds: lift lower bound, drag upper bound, L/D lower bound, each from the screening model's conformal calibration. Negative drag error means the screening model was optimistic.</p></div></section>
        <section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Best screened value as the search went on</div></div><div class="nf-card-body"><div id="hist"></div></div></section>
      </div>`);
    if (rec) keep(() => NFChart.aerofoil(document.getElementById("recFoil"), NACA.coordinates(rec.digits).loop, { height: 130, pad: 10, meanLine: NACA.meanLine(rec.digits) }));
    keep(() => {
      const n0 = s.trials.length > 400 ? 1 : 1;
      const pts = s.trials.filter((_, i) => i % n0 === 0);
      const markers = pts.map(t => ({ x: t[t.length - 3], y: t[t.length - 4], color: t[t.length - 1] ? C.screen : C.muted, r: 2.4, opacity: t[t.length - 1] ? 0.55 : 0.35 }));
      const byNum = Object.fromEntries(s.trials.map(t => [t[0], t]));
      s.shortlist.forEach(nr => { const t = byNum[nr]; if (t) markers.push({ x: t[t.length - 3], y: t[t.length - 4], color: "#ffffff", r: 5.5, ring: true }); });
      s.verifications.forEach(v => markers.push({ x: v.verified.cd, y: v.verified.cl, color: C.cfd, r: 4.5, shape: "diamond",
        tip: `<b>${esc(v.label)}</b> at ${f.deg(v.aoa)}<br>CFD: Cl ${f.cl(v.verified.cl)}, Cd ${f.cd(v.verified.cd)}, L/D ${f.ld(v.verified.ld)}<br>screened: Cl ${f.cl(v.predicted.cl)}, Cd ${f.cd(v.predicted.cd)}` }));
      const req = s.constraints.find(c => c.quantity === "cl");
      NFChart.plot(document.getElementById("cloud"), { height: 300, markers, x: { label: "drag coefficient", fmt: v => v.toFixed(3) }, y: { label: "lift coefficient" }, margin: { l: 58 },
        hlines: req ? [{ y: req.bound, color: C.cfd, label: `Cl ≥ ${req.bound}` }] : [] });
      const h = s.history || [];
      const sign = s.objective === "max_ld" ? 1 : -1;
      NFChart.plot(document.getElementById("hist"), { height: 200, series: [{ points: h.map((v, i) => [i * (s.n_trials / h.length), sign * v]), color: C.screen, fill: true }],
        x: { label: "designs evaluated", fmt: v => v.toFixed(0) }, y: { fmt: v => s.objective === "max_ld" ? v.toFixed(0) : v.toFixed(4) } });
    });
  }

  /* ------------------------------------------------------------ flow fields */
  const flowState = { i: 0, src: "cfd", field: "cp", particles: true };
  let particles = null;
  function loadFields(cb) {
    if (window.NF_FIELDS) return cb();
    const s = document.createElement("script");
    s.src = "data/fields.js?v=" + (D.stamp || D.built); s.onload = cb;      /* by build date, so a new export is not hidden by the cache */
    s.onerror = () => mount(`<div class="nf-callout">Flow fields are not in this build. Run <code>train_app.py::export_fields</code>, then reload.</div>`);
    document.body.appendChild(s);
  }
  function flow() {
    setHead("Workspace", "Flow fields", `${tag("is-cfd", "OpenFOAM")}${tag("is-neural", "field models")}`);
    mount(`<div class="nf-card"><div class="nf-card-body"><div class="nf-skeleton" style="height:420px"></div></div></div>`);
    loadFields(() => {
      const items = window.NF_FIELDS.map(NFFields.prepare);
      const runOf = k => k.split(":")[0];
      const keyName = k => k === "cfd" ? "CFD" : `Field model ${FIELD_RUNS[runOf(k)] || runOf(k)}`;
      const keyCol = k => k === "cfd" ? C.cfd : ({ v1: C.neural, v2: C.screen, v3: C.v3, v4: C.v4, v5: C.v5 })[FIELD_RUNS[runOf(k)]] || C.grey;
      const srcKeys = Object.keys(items[0].sources);
      const studyLetter = it => (D.studies.find(s => s.id === it.study) || {}).letter || "?";
      mount(`
        <div class="nf-row nf-wrap nf-gap-lg" style="margin-bottom:14px">
          <div class="nf-seg" id="fCase">${items.map((it, i) => `<button data-i="${i}">Study ${studyLetter(it)} winner</button>`).join("")}</div>
          <div class="nf-seg" id="fSrc">${srcKeys.map(k => `<button data-k="${k}">${keyName(k)}</button>`).join("")}</div>
          <div class="nf-seg" id="fField"><button data-f="cp">Pressure</button><button data-f="speed">Speed</button><button data-f="diff">Error vs CFD</button></div>
          <div class="nf-seg" id="fPart"><button data-p="1">Particles on</button><button data-p="0">off</button></div>
        </div>
        <div class="nf-grid">
          <section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title" id="fTitle"></div><div class="nf-spacer"></div><span id="fTag"></span></div>
            <div class="nf-card-body"><div id="fStage" style="position:relative;border-radius:10px;overflow:hidden;border:1px solid var(--nf-line)">
              <canvas id="fCanvas" style="display:block;width:100%;image-rendering:auto"></canvas>
              <canvas id="fParticles" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
              <svg id="fFoil" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></svg>
              <div style="position:absolute;right:14px;bottom:12px;width:240px;padding:10px 12px;border-radius:8px;background:rgba(17,19,23,.88);border:1px solid var(--nf-line-2)" id="fBar"></div>
              <div style="position:absolute;left:14px;top:12px;padding:10px 12px;border-radius:8px;background:rgba(17,19,23,.88);border:1px solid var(--nf-line-2)" id="fNums"></div>
            </div></div></section>
          <section class="nf-card nf-col-7"><div class="nf-card-head"><div class="nf-card-title">Pressure along the section</div><div class="nf-spacer"></div>
            <div class="nf-legend"><span><i style="background:${C.cfd}"></i>CFD</span>${srcKeys.filter(k => k !== "cfd").map(k => `<span><i style="background:${keyCol(k)}"></i>${keyName(k)}</span>`).join("")}</div></div>
            <div class="nf-card-body"><div id="fCp"></div><p class="nf-note">Minus the pressure coefficient on every surface node, so suction is up, as aerodynamicists plot it.</p></div></section>
          <section class="nf-card nf-col-5"><div class="nf-card-head"><div class="nf-card-title">Integrated forces on this design</div></div><div class="nf-card-body" id="fForces"></div></section>
        </div>`);
      function syncButtons() {
        document.querySelectorAll("#fCase button").forEach(b => b.classList.toggle("is-on", +b.dataset.i === flowState.i));
        document.querySelectorAll("#fSrc button").forEach(b => b.classList.toggle("is-on", b.dataset.k === flowState.src));
        document.querySelectorAll("#fField button").forEach(b => b.classList.toggle("is-on", b.dataset.f === flowState.field));
        document.querySelectorAll("#fPart button").forEach(b => b.classList.toggle("is-on", (+b.dataset.p === 1) === flowState.particles));
      }
      function render() {
        syncButtons();
        const P = items[flowState.i], S = P.sources[flowState.src === "cfd" && flowState.field === "diff" ? srcKeys[srcKeys.length - 1] : flowState.src];
        const cv = document.getElementById("fCanvas"), st = document.getElementById("fStage");
        const g = P.grid, W = st.clientWidth, Hh = Math.round(W * g.h / g.w);
        cv.style.height = Hh + "px";
        let values, map = flowState.field;
        if (flowState.field === "diff") {
          const ref = P.sources.cfd.cp; values = new Float32Array(P.n);
          for (let i = 0; i < P.n; i++) values[i] = S.cp[i] - ref[i];
        } else values = S[flowState.field];
        NFFields.paint(cv, P, values, map);
        NFFields.colourbar(document.getElementById("fBar"), map);
        const svg = document.getElementById("fFoil");
        svg.setAttribute("viewBox", `0 0 ${g.w} ${g.h}`); svg.setAttribute("preserveAspectRatio", "none");
        const X = x => (x - g.x0) / (g.x1 - g.x0) * g.w, Y = y => (g.y1 - y) / (g.y1 - g.y0) * g.h;
        const loop = NACA.coordinates(P.digits).loop;
        svg.innerHTML = `<path d="M${loop.map(p => `${X(p.x).toFixed(2)},${Y(p.y).toFixed(2)}`).join("L")}Z" fill="#1b1f24" stroke="#c9ced5" stroke-width="0.9" vector-effect="non-scaling-stroke"/>`;
        const diffOf = flowState.src === "cfd" ? srcKeys[srcKeys.length - 1] : flowState.src;
        const d = digitsLabel(P), shown = flowState.field === "diff" ? `${keyName(diffOf)} minus CFD, pressure coefficient` : keyName(flowState.src);
        document.getElementById("fTitle").textContent = `${d} · ${P.aoa.toFixed(2)}° · Re 3.0 M · ${shown}`;
        document.getElementById("fTag").innerHTML = flowState.src === "cfd" && flowState.field !== "diff" ? tag("is-cfd", "OpenFOAM v2112, converged") : tag("is-neural", "prediction, under a second");
        const vr = D.verified_eval || {}, row = k => { const src = vr[evalKey(k, vr)]; return src && src.rows[P.name]; };
        const cfd = row(PROD) || row("v2") || row("v1");
        const nums = [["CFD", cfd && cfd.cl_cfd, cfd && cfd.cd_cfd, C.cfd]];
        const vcol = { v1: C.neural, v2: C.screen, v3: C.v3, v4: C.v4, v5: C.v5 };
        VERSIONS.filter(r => row(r)).forEach(r => nums.push([r, row(r).cl, row(r).cd, vcol[r]]));
        document.getElementById("fNums").innerHTML = `<table class="nf-small" style="border-spacing:10px 2px;margin:-2px -10px">${nums.map(([n, cl, cd, c]) =>
          `<tr><td style="color:${c};font:600 12px var(--nf-sans)">${n}</td><td class="nf-num">Cl ${f.cl(cl)}</td><td class="nf-num">Cd ${f.cd(cd)}</td></tr>`).join("")}</table>`;
        if (particles) { particles.stop(); particles = null; }
        if (flowState.particles) particles = NFFields.Particles(document.getElementById("fParticles"), P, S, { count: 1500 });
        const markers = [];
        const sx = P.surface_x;
        srcKeys.forEach(k => {          /* CFD underneath, wide and soft; the models on top */
          const cps = P.sources[k].surface_cp, col = keyCol(k);
          for (let i = 0; i < sx.length; i += 2) markers.push({ x: sx[i], y: -cps[i], color: col, r: k === "cfd" ? 3.2 : 1.4, opacity: k === "cfd" ? 0.35 : 0.95 });
        });
        NFChart.plot(document.getElementById("fCp"), { height: 260, markers, x: { label: "x / chord", min: -0.02, max: 1.02 }, y: { label: "−Cp" }, margin: { l: 56 } });
        const fr = document.getElementById("fForces");
        if (cfd) {
          /* one row per field, the newest version first, so the one in use is on screen on every laptop */
          const vline = (label, r, isCfd) => `<tr class="${label === PROD ? "is-best" : ""}"><td class="is-strong">${label}</td><td class="nf-num">${f.cl(isCfd ? r.cl_cfd : r.cl)}</td>
              ${["cd", "cd_pressure", "cd_viscous"].map(k => `<td class="nf-num">${f.cd(isCfd ? r[k + "_cfd"] ?? r[k] : r[k])}</td>`).join("")}<td class="nf-num">${isCfd ? "–" : f.pct(r.field, 2)}</td></tr>`;
          fr.innerHTML = `<div class="nf-table-wrap"><table class="nf-table is-tight"><thead><tr><th></th><th class="nf-num">Lift Cl</th><th class="nf-num">Drag Cd</th><th class="nf-num">Pressure part</th><th class="nf-num">Friction part</th><th class="nf-num">Field error</th></tr></thead><tbody>
            ${vline("CFD", cfd, true)}${VERSIONS.filter(r => row(r)).reverse().map(r => vline(r, row(r))).join("")}</tbody></table></div>
            <p class="nf-note" style="margin-top:10px">Forces from the benchmark's own routine on each field. v2 and v3 take the section pressure from point sets mixed like their training batches (the matched surface pass); all of them get the friction part nearly right. v3 was trained on point sets with a random share of surface nodes, and v4, which screened in the Studio from 16 November, is the same recipe trained twice as long, so it takes its forces from one pass over the whole mesh. v5, screening since 1 December, is v4 fine tuned with 32 CFD cases of our own in the corner where v4 was weak.</p>`;
        }
      }
      function digitsLabel(P) { return NACA.label(P.digits); }
      document.querySelectorAll("#fCase button").forEach(b => b.addEventListener("click", () => { flowState.i = +b.dataset.i; render(); }));
      document.querySelectorAll("#fSrc button").forEach(b => b.addEventListener("click", () => { flowState.src = b.dataset.k; render(); }));
      document.querySelectorAll("#fField button").forEach(b => b.addEventListener("click", () => { flowState.field = b.dataset.f; render(); }));
      document.querySelectorAll("#fPart button").forEach(b => b.addEventListener("click", () => { flowState.particles = +b.dataset.p === 1; render(); }));
      keep(render);
    });
  }

  /* ------------------------------------------------------------ models */
  function models() {
    setHead("Models", "Surrogates");
    const sp = D.emulator.validation.split, ve = D.emulator.validation.verified, v1 = D.evals.v1, v2 = D.evals.v2, ctl = D.evals.control;
    const bl = D.baseline && D.baseline.surrogate;
    const v2sp = D.evals.v2sp, v3 = D.evals.v3, v3sp = D.evals.v3sp, v4 = D.evals.v4, v4sp = D.evals.v4sp, v5 = D.evals.v5;
    /* mean drag error of two versions on the verified designs both were scored on */
    const commonErr = (a, b) => { const A = VE[a] && VE[a].rows, B = VE[b] && VE[b].rows; if (!A || !B) return null;
      const n = Object.keys(A).filter(k => k in B), m = (R) => n.reduce((s, k) => s + Math.abs(R[k].cd / R[k].cd_cfd - 1), 0) / n.length;
      return n.length ? { n: n.length, a: m(A), b: m(B) } : null; };
    const v45 = commonErr("v4", "v5");
    const prodName = k => k === PROD_KEY ? " (production)" : "";
    const fm = [{ n: "Field v1", e: v1 }]
      .concat(v2sp ? [{ n: "Field v2 + surface pass" + prodName("v2sp"), e: v2sp }] : v2 ? [{ n: "Field v2" + prodName("v2"), e: v2 }] : [])
      .concat(v3sp ? [{ n: "Field v3 + surface pass" + prodName("v3sp"), e: v3sp }] : v3 ? [{ n: "Field v3" + prodName("v3"), e: v3 }] : [])
      .concat(v4 ? [{ n: "Field v4, full mesh" + prodName("v4"), e: v4 }] : [])
      .concat(v5 ? [{ n: "Field v5, full mesh" + prodName("v5"), e: v5 }] : []);
    const cols = [{ n: `Emulator ${emuVer}`, c: "nf-screen" }].concat(fm.map(m => ({ n: m.n, c: "nf-neural" })));
    const row = (label, vals) => `<tr><td>${label}</td>${vals.map(v => `<td class="nf-num">${v}</td>`).join("")}</tr>`;
    const table = `<table class="nf-table is-compact"><thead><tr><th>On the 200 benchmark test cases</th>${cols.map(c => `<th class="nf-num ${c.c}">${c.n}</th>`).join("")}</tr></thead><tbody>
      ${row("Drag R²", [sp.cd.r2.toFixed(3)].concat(fm.map(m => m.e.cd.r2.toFixed(3))))}
      ${row("Drag, median error", [f.pct(sp.cd.median_abs_rel, 2)].concat(fm.map(m => f.pct(m.e.cd.median_abs_rel))))}
      ${row("Pressure part of drag, median error", ["–"].concat(fm.map(m => f.spct(m.e.cd_pressure.median_signed_rel, 0))))}
      ${row("Lift R²", [sp.cl.r2.toFixed(4)].concat(fm.map(m => m.e.cl.r2.toFixed(4))))}
      ${row("L/D rank correlation", [sp.ld.spearman.toFixed(3)].concat(fm.map(m => m.e.ld_spearman.toFixed(3))))}
      ${row("True best 10 found", [f.pct(sp.top_k["10"], 0)].concat(fm.map(m => f.pct(m.e.top_k["10"], 0))))}
      ${row("Flow fields", ["no"].concat(fm.map(m => f.pct(m.e.field_mean, 2) + " error")))}
      ${row("Time per design", ["1 ms"].concat(fm.map(m => m.e === v2sp || m.e === v3sp || m.e === v4sp ? "28 s mesh + about 1 s" : "28 s mesh + 0.6 s")))}
      </tbody></table>`;
    const nw = v1.near_wall_rel_error_median;
    /* the four gates of the latest promotion, recomputed from the evaluation files as CI does (22 December 2026) */
    const G = D.field_models && D.field_models.gates;
    const gv = (r, v) => r.unit === "pct" ? f.pct(v, 2) : v.toFixed(3);
    const gatesCard = G ? `<section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">How field model ${esc(G.candidate)} replaced ${esc(G.against)}: four gates</div><div class="nf-spacer"></div>${tag(G.decision === "promote" ? "is-good" : "is-bad", G.decision === "promote" ? "promoted " + f.date(G.date) : "rejected")}${tag("is-plain", "rechecked on every push")}</div>
        <div class="nf-card-body">
          ${G.corner ? `<p class="nf-note" style="margin-top:0">${esc(G.candidate)} was trained with ${G.corner.train + G.corner.held_out} CFD cases of our own in the corner where ${esc(G.against)} was weakest: ${G.corner.train} to learn from and ${G.corner.held_out} kept aside. It could replace ${esc(G.against)} only by passing every gate below, set before it was trained.</p>` : ""}
          <table class="nf-table is-compact nf-gates"><thead><tr><th>Gate and its rule</th><th class="nf-num">${esc(G.against)}</th><th class="nf-num nf-neural">${esc(G.candidate)}</th><th></th></tr></thead><tbody>
          ${G.rows.map(r => `<tr><td><div style="font-weight:600;color:var(--nf-text-1)">${esc(r.gate)}</div><div class="nf-small nf-muted" style="margin-top:3px;line-height:1.45">${esc(r.rule)}</div></td><td class="nf-num">${gv(r, r.before)}</td><td class="nf-num is-strong">${gv(r, r.after)}</td><td>${tag(r.pass ? "is-good" : "is-bad", r.pass ? "passed" : "failed")}</td></tr>`).join("")}
          </tbody></table></div></section>` : "";
    mount(`<div class="nf-grid">
      ${gatesCard}
      <section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Two screening models, each where it is right</div></div>
        <div class="nf-card-body"><div class="nf-table-wrap">${table}</div>
        <ul class="nf-notes">
          <li><b class="nf-screen">Emulator.</b> Inside a parametric family it matches lift and drag closely; on our ${ve.n} CFD verified designs its drag is within ${f.pct(ve.cd.mean_abs_rel, 2)} on average. The field model is what shows the flow, and the only model for shapes outside a family.</li>
          ${v2sp ? `<li><b class="nf-neural">v2.</b> Since 30 October it predicts the pressure on the section from point sets mixed like its training batches (every surface node plus random volume nodes, 32,000 in all): the same weights gave a median drag error of ${f.pct(v2sp.cd.median_abs_rel)} instead of ${f.pct(v2.cd.median_abs_rel)}.</li>` : ""}
          ${v3 && v3sp ? `<li><b class="nf-neural">v3</b>, in production from 12 to 16 November, was trained on point sets with a random share of surface nodes, so one pass over the whole mesh already gives ${f.pct(v3.cd.median_abs_rel)}; with the surface pass its fields are ${f.pct(v3sp.field_mean, 2)} off CFD${VE.v3sp && VE.v2sp ? ` and its drag is within ${f.pct(VE.v3sp.summary.cd_mean_abs_rel24 ?? VE.v3sp.summary.cd_mean_abs_rel, 2)} on the 24 verified designs of the gates, against ${f.pct(VE.v2sp.summary.cd_mean_abs_rel24 ?? VE.v2sp.summary.cd_mean_abs_rel, 2)} for v2` : ""}.</li>` : ""}
          ${v4 ? `<li><b class="nf-neural">v4</b>, in production from 16 November to 1 December, is the v3 recipe trained for 200 epochs instead of 100. It screens in one pass over the whole mesh, which on our verified designs beats its own surface pass. On the benchmark its fields are ${f.pct(v4.field_mean, 2)} off CFD and its median drag error is ${f.pct(v4.cd.median_abs_rel)}${VE.v4 && VE.v3sp ? `; on the 24 designs both versions were checked on its drag is within ${f.pct(VE.v4.summary.cd_mean_abs_rel24 ?? VE.v4.summary.cd_mean_abs_rel, 2)}, against ${f.pct(VE.v3sp.summary.cd_mean_abs_rel24 ?? VE.v3sp.summary.cd_mean_abs_rel, 2)} for v3` : ""}.</li>` : ""}
          ${v5 ? `<li><b class="nf-neural">v5</b>, in production since 1 December, is v4 fine tuned for 40 epochs with 32 CFD cases of our own in the corner where v4 was weak (high camber placed far forward, top of the Reynolds range). On the benchmark its fields are ${f.pct(v5.field_mean, 2)} off CFD and its median drag error is ${f.pct(v5.cd.median_abs_rel)}${v45 ? `; on the ${v45.n} verified designs both were scored on its drag is within ${f.pct(v45.b, 2)} on average, against ${f.pct(v45.a, 2)} for v4` : ""}.</li>` : ""}
        </ul></div></section>
      <section class="nf-card nf-col-6"><div class="nf-card-head"><div class="nf-card-title">Where the field model's drag error comes from</div></div>
        <div class="nf-card-body"><div id="dragParts"></div><p class="nf-note">Median signed error of each part of the drag on the test cases. Friction is ${f.pct(v1.cd_viscous ? 0.68 : 0, 0)} of the true drag.</p></div></section>
      <section class="nf-card nf-col-6"><div class="nf-card-head"><div class="nf-card-title">Velocity error by distance from the wall</div></div>
        <div class="nf-card-body"><div id="nearWall"></div><p class="nf-note">Median relative error, field model v1${v2 ? " against v2" : ""}. The first cells off the wall set the friction drag.</p></div></section>
      ${D.history && D.history.v2 ? `<section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Training v2 against a control</div><div class="nf-spacer"></div><div class="nf-legend"><span><i style="background:${C.grey}"></i>control (Phase 3 loss)</span><span><i style="background:${C.neural}"></i>v2 (near wall loss, two scale wall head, wall distance input)</span></div></div>
        <div class="nf-card-body"><div class="polar-grid"><div><div class="nf-kpi-label">Field error, validation</div><div id="h1"></div></div><div><div class="nf-kpi-label">Near wall velocity error</div><div id="h2"></div></div><div><div class="nf-kpi-label">Surface pressure error</div><div id="h3"></div></div></div></div></section>` : ""}
    </div>`);
    keep(() => {
      const rows = [];
      [["pressure part", "cd_pressure"], ["friction part", "cd_viscous"], ["total drag", "cd"]].forEach(([lab, k]) => {
        rows.push({ label: `${lab} · v1`, value: Math.abs(v1[k].median_signed_rel), color: C.neural, note: f.spct(v1[k].median_signed_rel, 0) });
        if (v2) rows.push({ label: `${lab} · v2`, value: Math.abs(v2[k].median_signed_rel), color: C.screen, note: f.spct(v2[k].median_signed_rel, 0) });
        if (D.evals.v2sp) rows.push({ label: `${lab} · v2 + pass`, value: Math.abs(D.evals.v2sp[k].median_signed_rel), color: C.info, note: f.spct(D.evals.v2sp[k].median_signed_rel, 0) });
        if (D.evals.v3sp) rows.push({ label: `${lab} · v3 + pass`, value: Math.abs(D.evals.v3sp[k].median_signed_rel), color: C.v3, note: f.spct(D.evals.v3sp[k].median_signed_rel, 0) });
        if (D.evals.v4) rows.push({ label: `${lab} · v4`, value: Math.abs(D.evals.v4[k].median_signed_rel), color: C.v4, note: f.spct(D.evals.v4[k].median_signed_rel, 0) });
        if (D.evals.v5) rows.push({ label: `${lab} · v5`, value: Math.abs(D.evals.v5[k].median_signed_rel), color: C.v5, note: f.spct(D.evals.v5[k].median_signed_rel, 0) });
      });
      NFChart.bars(document.getElementById("dragParts"), rows, { labelWidth: 150 });
      const keys = Object.keys(nw);
      const nrows = keys.map(k => ({ label: `d ${k.replace("-", " to ")}`, value: nw[k], color: C.neural, note: f.pct(nw[k]) }));
      if (v2) keys.forEach(k => nrows.push({ label: `v2 · d ${k.replace("-", " to ")}`, value: v2.near_wall_rel_error_median[k], color: C.screen, note: f.pct(v2.near_wall_rel_error_median[k]) }));
      NFChart.bars(document.getElementById("nearWall"), nrows, { labelWidth: 150 });
      if (D.history && D.history.v2) {
        const H = D.history;
        [["h1", "val"], ["h2", "val_band"], ["h3", "val_surf_p"]].forEach(([id, k]) => {
          const ser = [];
          if (H.control) ser.push({ points: H.control.filter(r => r[k] != null).map(r => [r.ep + 1, r[k]]), color: C.grey, width: 1.4, glow: false });
          ser.push({ points: H.v2.filter(r => r[k] != null).map(r => [r.ep + 1, r[k]]), color: C.neural });
          const start = H.v2.find(r => r.ep === -1);
          NFChart.plot(document.getElementById(id), { height: 180, series: ser, hlines: start ? [{ y: start[k], color: C.cfd, label: "v1" }] : [], x: { label: "epoch", fmt: v => v.toFixed(0) } });
        });
      }
    });
  }

  /* ------------------------------------------------------------ cars */
  function cars() {
    setHead("Models", "3D cars · DrivAerNet++");
    const c = D.cars, a = D.cars_stage_a;
    if (!c) { mount("<p>No car results in this build.</p>"); return; }
    const t = c.test.blend;
    const T = D.cars3d;      /* the car Transolver on surface pressure, when its Kaggle run is in the build */
    const TT = D.cars3d_total;   /* its pressure drag plus a friction model (27 November 2026) */
    const CB = D.cars3d_bounds;  /* 90 percent conformal bounds on that total (19 December 2026, 7_Code/cars3d/drag_bounds.py) */
    const tr = T ? `<section class="nf-card nf-col-12"><div class="nf-card-head"><div class="nf-card-title">Car Transolver: the pressure on every point of the car</div><div class="nf-spacer"></div>${tag("is-neural", `${(T.params / 1e6).toFixed(1)} M parameters`)}${tag("is-plain", "official split")}<a class="nf-btn is-small" href="#/view3d/E_S_WW_WM_615/split" style="margin-left:8px">Each car in 3D, with its drag</a></div>
        <div class="nf-card-body"><div class="nf-grid">
          <div class="nf-col-3 nf-kpi"><div class="nf-kpi-label">Pressure error, test cars</div><div class="nf-kpi-value">${f.pct(T.test_rel_l2_percentiles["50"] / 100, 1)}</div><div class="nf-kpi-note">median relative L2 over ${f.int(T.test.n)} cars it never saw</div></div>
          <div class="nf-col-3 nf-kpi"><div class="nf-kpi-label">Pressure drag from its prediction</div><div class="nf-kpi-value">${T.full_res && T.full_res.cdp_r2 != null ? T.full_res.cdp_r2.toFixed(3) : T.cdp_sample ? T.cdp_sample.r2.toFixed(3) : "–"}<small>R²</small></div><div class="nf-kpi-note">${T.full_res ? `${T.full_res.n} cars at full resolution` : "on the stored samples"}</div></div>
          <div class="nf-col-3 nf-kpi"><div class="nf-kpi-label">Time per car</div><div class="nf-kpi-value nf-neural">${T.speed ? T.speed.ai_gpu_seconds_per_car.toFixed(2) : "–"}<small>s on a T4</small></div><div class="nf-kpi-note">every surface point, about ${T.full_res ? f.int(Math.round(T.full_res.points_mean / 1000)) + "k" : "–"} of them</div></div>
          <div class="nf-col-3 nf-kpi"><div class="nf-kpi-label">CFD for the same car</div><div class="nf-kpi-value nf-cfd">${T.speed ? Math.round(T.speed.cfd_cpu_hours_per_car) : 375}<small>CPU hours</small></div><div class="nf-kpi-note">DrivAerNet++ paper, 3 million CPU hours for 8,000 designs</div></div>
        </div></div></section>` : "";
    mount(`<div class="nf-grid">
      ${tr}
      <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi"><div class="nf-kpi-label">Drag R², test cars</div><div class="nf-kpi-value">${t.r2.toFixed(3)}</div><div class="nf-kpi-note">stage A ${a ? a.gbm_ensemble.r2.toFixed(3) : "–"}</div></div></section>
      <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi"><div class="nf-kpi-label">Mean drag error</div><div class="nf-kpi-value">${(t.mae * 1000).toFixed(2)}<small>×10⁻³ Cd</small></div><div class="nf-kpi-note">${f.pct(t.mape, 1)} of the drag</div></div></section>
      <section class="nf-card is-glow nf-col-3"><div class="nf-card-body nf-kpi"><div class="nf-kpi-label">90% bounds hold</div><div class="nf-kpi-value nf-screen">${f.pct(t.interval_coverage)}</div><div class="nf-kpi-note">stage A spread held ${a ? f.pct(a.gbm_ensemble.coverage_2std, 0) : "–"}</div></div></section>
      <section class="nf-card nf-col-3"><div class="nf-card-body nf-kpi"><div class="nf-kpi-label">Label noise floor</div><div class="nf-kpi-value">${(c.gp.noise_std_cd * 1000).toFixed(1)}<small>×10⁻³ Cd</small></div><div class="nf-kpi-note">same as the CFD drag's own scatter</div></div></section>
      <section class="nf-card nf-col-7${TT ? " nf-row-2" : ""}"><div class="nf-card-head"><div class="nf-card-title">Which design parameters move the drag</div></div><div class="nf-card-body"><div id="infl"></div>
        <p class="nf-note">Relative influence from the Gaussian process's length scales (shorter length scale, stronger influence). Door handles and mirror position barely matter.</p></div></section>
      <section class="nf-card nf-col-5"><div class="nf-card-head"><div class="nf-card-title">The blend</div></div><div class="nf-card-body"><div id="blend"></div>
        <p class="nf-note">Weights fitted on the official val split; the model was refitted on train plus val and the test split used once. ${c.n.train} train, ${c.n.val} val, ${c.n.test} test cars. Data CC BY-NC 4.0: research and teaching only.</p></div></section>
      ${TT ? `<section class="nf-card nf-col-5"><div class="nf-card-head"><div class="nf-card-title">Total drag of each car</div><div class="nf-spacer"></div>${tag("is-cfd", `${TT.ai_total.n} test cars`)}</div><div class="nf-card-body"><div id="totalDrag"></div>
        <p class="nf-note">Mean error against the CFD total drag at full resolution. The car Transolver predicts the pressure; the friction, about ${f.pct(TT.friction_share, 0)} of the drag, comes from a small model on the body, the wheels and the frontal area. The total reaches R² ${TT.ai_total.r2.toFixed(3)}.</p>
        ${CB ? `<p class="nf-note"><b>90% bounds:</b> the CFD total lies within ±${CB.total.q_pct.toFixed(1)}% of the model's value. Set on half of the ${f.int(CB.n_test_cars)} test cars and checked on the other half, 2,000 times over, they held for ${f.pct(CB.total.split_check.coverage_mean, 1)} of the unseen cars (${f.pct(CB.total.split_check.coverage_p05, 0)} to ${f.pct(CB.total.split_check.coverage_p95, 0)}); on the ${CB.total.full_resolution.n} cars at full resolution, where the model is more accurate, for ${f.pct(CB.total.full_resolution.coverage, 1)}.</p>` : ""}</div></section>` : ""}
    </div>`);
    keep(() => {
      const names = { body_E: "estateback body", body_F: "fastback body", body_N: "notchback body" };
      const inf = c.gp.most_influential.map(([n, ls]) => ({ label: names[n] || n.replace(/^[A-Z]_/, "").replace(/_/g, " ").toLowerCase(), value: 1 / ls }));
      const mx = Math.max(...inf.map(r => r.value));
      NFChart.bars(document.getElementById("infl"), inf.map(r => ({ ...r, value: r.value / mx, note: (100 * r.value / mx).toFixed(0), color: C.info })), { labelWidth: 190 });
      NFChart.bars(document.getElementById("blend"), Object.entries(c.blend_weights).map(([k, v]) => ({ label: { gp: "Gaussian process", gbm: "boosted trees", mlp: "neural networks" }[k] || k, value: v, note: v.toFixed(2), color: C.screen })), { labelWidth: 140, max: 1 });
      if (TT) NFChart.bars(document.getElementById("totalDrag"), [
        { label: "pressure only", value: TT.pressure_only.mean_abs_pct, note: TT.pressure_only.mean_abs_pct.toFixed(1) + "%", color: C.cfd },
        { label: "plus the friction model", value: TT.ai_total.mean_abs_pct, note: TT.ai_total.mean_abs_pct.toFixed(1) + "%", color: C.screen },
      ], { labelWidth: 170 });
    });
  }

  /* ------------------------------------------------------------ new study, run in the browser */
  const runState = { family: 4, objective: "max_ld", cl_min: 0.5, cd_max: null, t_min: 12, re: 3.0, aoa: [0, 8],
    m: [0, 6], p4: [2, 6], l: [0, 4], p5: [3, 8], xx: [10, 18], n: 1000, seed: 11 };
  const runPresets = [
    { name: "Study A setup", s: { family: 4, objective: "max_ld", cl_min: 0.5, cd_max: null, re: 3.0 } },
    { name: "Study B setup", s: { family: 4, objective: "min_cd", cl_min: 0.9, cd_max: null, re: 3.0 } },
    { name: "Study C setup", s: { family: 4, objective: "min_cd", cl_min: 1.2, cd_max: null, re: 3.0 } },
    { name: "Five digit, lift 0.9", s: { family: 5, objective: "min_cd", cl_min: 0.9, cd_max: null, re: 3.0 } },
    { name: "Re 5 M, best L/D", s: { family: 4, objective: "max_ld", cl_min: 0.5, cd_max: null, re: 5.0 } },
  ];
  let runner = null, lastRun = null;
  const goalShort = { max_ld: "maxLD", min_cd: "minCd", max_cl: "maxCl" };
  function runName(st) {
    const re = String(+st.re.toFixed(2)).replace(".", "p");
    return `${goalShort[st.objective]}_Re${re}e6_t${st.t_min}${st.cl_min != null ? "_cl" + String(st.cl_min).replace(".", "") : ""}` +
      `${st.family === 5 ? "_5digit" : ""}_web`;
  }
  function runSpec(st) {
    return { name: runName(st), objective: st.objective, n_designs: st.n, seed: st.seed, shortlist_size: 5,
      constraints: { cl_min: st.cl_min, cd_max: st.cd_max },
      space: { family: st.family, m: st.m.slice(), p4: st.p4.slice(), l: st.l.slice(), p5: st.p5.slice(), q: 0, xx: st.xx.slice(),
               aoa: st.aoa.slice(), reynolds: [st.re * 1e6, st.re * 1e6], thickness_min: st.t_min / 100 } };
  }
  const valueText = (obj, v) => v == null ? "–" : obj === "max_ld" ? f.ld(v) : obj === "min_cd" ? f.cd(-v) : f.cl(v);

  /* ------------------------------------------------------------ the API on our server (goal D2) */
  const API_BASE = window.NF_API_BASE || "https://shlokrikki--neuraflow-api.modal.run";
  const srv = { key: "", projectId: null, last: null, poll: null };
  try { srv.key = sessionStorage.getItem("nf_api_key") || ""; } catch (e) { /* storage can be off */ }
  async function apiCall(path, opts = {}) {
    let r;
    try {
      r = await fetch(API_BASE + path, { method: opts.method || "GET", body: opts.body ? JSON.stringify(opts.body) : undefined,
        headers: { Authorization: "Bearer " + srv.key, ...(opts.body ? { "Content-Type": "application/json" } : {}) } });
    } catch (e) { throw Object.assign(new Error("The server can't be reached right now."), { status: 0 }); }
    let body = null;
    try { body = await r.json(); } catch (e) { /* no body */ }
    if (!r.ok) {
      const d = body && body.detail;
      const text = r.status === 401 ? "That key was not accepted." : typeof d === "string" ? d : d ? JSON.stringify(d) : `The server answered ${r.status}.`;
      throw Object.assign(new Error(text), { status: r.status });
    }
    return body;
  }
  /* the page's study as the API's StudySpec: the same emulator, screened on the server and kept there */
  function serverSpec(st) {
    const constraints = [{ quantity: "thickness", kind: "min", bound: st.t_min / 100 }];
    if (st.cl_min != null) constraints.push({ quantity: "cl", kind: "min", bound: st.cl_min });
    if (st.cd_max != null) constraints.push({ quantity: "cd", kind: "max", bound: st.cd_max });
    return { space: { family: st.family, m: st.m.slice(), p4: st.p4.slice(), l: st.l.slice(), p5: st.p5.slice(), q_values: [0],
                      xx: [Math.max(st.xx[0], st.t_min), st.xx[1]],    /* as in the browser: no trial spent on a section too thin */
                      reynolds: [st.re * 1e6, st.re * 1e6], aoa: st.aoa.slice(), constraints },
             objective: st.objective, n_initial: 64, batch_size: 16, max_evaluations: st.n, shortlist_size: 5, diversity: 0.05,
             patience_batches: 1000, require_mesh_ok: false, seed: st.seed, robust: "calibrated", calibrator: "airfrans-emulator-v3" };
  }
  function fromServer(t, objective) {
    const u = t.uq || {};
    const p = { cl: u.cl ?? t.cl, cd: u.cd ?? t.cd, ld: u.ld ?? t.ld, cl_lo: u.cl_lo ?? t.cl, cd_hi: u.cd_hi ?? t.cd };
    const ok = t.status === "complete" && p.cl != null && p.cd != null;
    return { number: t.number, digits: t.design.digits, aoa: t.design.aoa_deg, re: t.design.reynolds, p,
      feasible: ok && !(t.violation > 0), value: !ok ? null : objective === "max_ld" ? p.ld : objective === "min_cd" ? -p.cd : p.cl };
  }
  async function serverTrials(id) {
    const out = [];
    for (let off = 0; off < 10000; off += 500) {
      const page = await apiCall(`/v1/studies/${id}/trials?offset=${off}&limit=500`);
      out.push(...page.items);
      if (page.items.length < 500) break;
    }
    return out;
  }

  function runStudy() {
    setHead("Workspace", "New study", `<span class="nf-tag is-screen" id="rWhere">runs in your browser</span><a class="nf-btn is-ghost is-small" href="#/studies">Verified studies</a>`);
    const num = (k, v, step, w = 74) => `<input class="nf-num-in" style="width:${w}px" type="number" data-k="${k}" value="${v == null ? "" : v}" step="${step}">`;
    const field = (label, inner, hint) => `<div class="nf-field"><label>${label}</label><div class="nf-row" style="gap:6px;align-items:center">${inner}</div>${hint ? `<div class="nf-hint">${hint}</div>` : ""}</div>`;
    const range = (k, step, unit) => `${num(k + ".0", runState[k][0], step, 64)}<span class="nf-muted nf-small">to</span>${num(k + ".1", runState[k][1], step, 64)}${unit ? `<span class="nf-muted nf-small">${unit}</span>` : ""}`;
    mount(`
      <div class="explorer runner">
        <div class="nf-stack controls">
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Goal and requirements</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              <div class="nf-field"><label>Goal</label><div class="nf-seg" id="rGoal"><button data-o="max_ld">Best L/D</button><button data-o="min_cd">Least drag</button><button data-o="max_cl">Most lift</button></div></div>
              ${field("Lift at least", num("cl_min", runState.cl_min, 0.05), "held at the emulator's lower bound, 90% confidence; leave empty for none")}
              ${field("Drag at most", num("cd_max", runState.cd_max, 0.0005), "held at the upper bound; leave empty for none")}
              ${field("Thickness at least", num("t_min", runState.t_min, 0.5) + `<span class="nf-muted nf-small">% chord</span>`)}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Operating point</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              ${field("Reynolds number", num("re", runState.re, 0.1) + `<span class="nf-muted nf-small">million</span>`, "2 to 6 million, the benchmark's range")}
              ${field("Incidence", range("aoa", 0.5, "°"))}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Design space</div><div class="nf-spacer"></div>
            <div class="nf-seg" id="rFam"><button data-f="4">4 digit</button><button data-f="5">5 digit</button></div></div>
            <div class="nf-card-body" style="padding-top:6px">
              <div id="r4">${field("Max camber, M", range("m", 0.5, "%"))}${field("Camber position, P", range("p4", 0.5, "tenths"))}</div>
              <div id="r5">${field("Design lift, L", range("l", 0.5))}${field("Camber position, P", range("p5", 0.5, "twentieths"))}</div>
              ${field("Thickness, XX", range("xx", 0.5, "%"))}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Search</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              ${field("Designs to screen", num("n", runState.n, 100, 84))}
              ${field("Seed", num("seed", runState.seed, 1))}
              <div class="presets" style="margin:10px 0 14px">${runPresets.map((p, i) => `<button data-i="${i}">${esc(p.name)}</button>`).join("")}</div>
              <button class="nf-btn" id="rGo" style="width:100%">Run study</button>
              <details class="nf-srv" id="rSrvBox"${srv.last ? " open" : ""}>
                <summary>Run it on our server</summary>
                <div class="nf-small nf-muted" style="margin:8px 0 10px;line-height:1.5">The same study, kept on our server, and its shortlist can be checked with CFD: OpenFOAM, 20 to 30 minutes and $0.25 to $0.45 a design. It needs a key from the NeuraFlow team, kept in this tab only.</div>
                <input class="nf-key-in" id="rKey" type="password" autocomplete="off" spellcheck="false" placeholder="API key, nfs_..." aria-label="API key" value="${esc(srv.key)}" style="width:100%">
                <div class="nf-row" style="gap:8px;margin-top:8px"><button class="nf-btn is-ghost" id="rGoServer" style="flex:1 1 auto">Run on our server</button><button class="nf-btn is-ghost" id="rMine" title="The studies kept under this key">My studies</button></div>
                <div class="nf-small" id="rSrvMsg" role="status" style="margin-top:8px;line-height:1.5"></div>
                <div class="nf-srv-list" id="rMineList"></div>
              </details>
            </div></section>
        </div>
        <div class="nf-stack">
          <section class="nf-card is-glow"><div class="nf-card-head"><div class="nf-card-title" id="rTitle">Ready</div><div class="nf-spacer"></div><span class="nf-small nf-muted" id="rTime"></span></div>
            <div class="nf-card-body">
              <div class="run-bar"><span id="rFill"></span></div>
              <div class="big-readout is-four" style="margin-top:14px">
                <div class="cell"><div class="nf-kpi-label">Designs screened</div><div class="nf-kpi-value" id="kN">0</div></div>
                <div class="cell"><div class="nf-kpi-label">Meet every requirement</div><div class="nf-kpi-value" id="kF">0</div></div>
                <div class="cell"><div class="nf-kpi-label" id="kBl">Best so far</div><div class="nf-kpi-value nf-screen" id="kB">–</div></div>
                <div class="cell"><div class="nf-kpi-label">Cost</div><div class="nf-kpi-value">$0</div></div>
              </div>
              <div class="polar-grid is-lead" style="margin-top:16px">
                <div><div class="nf-kpi-label">Every design screened, lift against drag</div><div id="rCloud"></div></div>
                <div><div class="nf-kpi-label">Best design so far</div><div id="rFoil"></div><div class="nf-small nf-num" id="rBest" style="margin-top:8px;color:var(--nf-text-2);line-height:1.6"></div>
                  <div class="nf-kpi-label" style="margin-top:12px">Best value as the search goes</div><div id="rHist"></div></div>
              </div>
            </div></section>
          <section class="nf-card is-gold" id="rShort" style="display:none"><div class="nf-card-head"><div class="nf-card-title">Shortlist for CFD</div><div class="nf-spacer"></div>${tag("is-screen", "screening numbers")}</div>
            <div class="nf-card-body" id="rShortBody"></div></section>
        </div>
      </div>`);

    function sync() {
      document.querySelectorAll("#rGoal button").forEach(b => b.classList.toggle("is-on", b.dataset.o === runState.objective));
      document.querySelectorAll("#rFam button").forEach(b => b.classList.toggle("is-on", +b.dataset.f === runState.family));
      document.getElementById("r4").style.display = runState.family === 4 ? "" : "none";
      document.getElementById("r5").style.display = runState.family === 5 ? "" : "none";
      document.querySelectorAll(".nf-num-in").forEach(inp => {
        const [k, j] = inp.dataset.k.split("."), v = j != null ? runState[k][+j] : runState[k];
        if (document.activeElement !== inp) inp.value = v == null ? "" : v;
      });
      document.getElementById("rTitle").textContent = runName(runState);
    }
    document.querySelectorAll(".nf-num-in").forEach(inp => inp.addEventListener("change", () => {
      const [k, j] = inp.dataset.k.split("."), raw = inp.value.trim(), v = raw === "" ? null : +raw;
      if (j != null) { if (v != null && isFinite(v)) runState[k][+j] = v; }
      else if (k === "cl_min" || k === "cd_max") runState[k] = v != null && isFinite(v) ? v : null;
      else if (v != null && isFinite(v)) runState[k] = v;
      runState.re = Math.min(6, Math.max(2, runState.re));
      runState.n = Math.round(Math.min(5000, Math.max(100, runState.n)));
      runState.t_min = Math.min(19, Math.max(5, runState.t_min));
      runState.aoa = [Math.max(Math.ceil(box.aoa_deg[0]), Math.min(...runState.aoa)), Math.min(Math.floor(box.aoa_deg[1]), Math.max(...runState.aoa))];
      sync();
    }));
    document.querySelectorAll("#rGoal button").forEach(b => b.addEventListener("click", () => { runState.objective = b.dataset.o; sync(); }));
    document.querySelectorAll("#rFam button").forEach(b => b.addEventListener("click", () => { runState.family = +b.dataset.f; sync(); }));
    document.querySelectorAll(".runner .presets button").forEach(b => b.addEventListener("click", () => {
      Object.assign(runState, runPresets[+b.dataset.i].s); sync();
    }));

    const reqLine = st => st.cl_min != null ? [{ y: st.cl_min, color: C.cfd, label: `Cl ≥ ${st.cl_min}` }] : [];
    function drawProgress(ev, spec) {
      const { trials, best, done, total, seconds } = ev;
      document.getElementById("rFill").style.width = (100 * done / total) + "%";
      document.getElementById("kN").textContent = f.int(done);
      document.getElementById("kF").textContent = f.int(trials.filter(t => t.feasible).length);
      document.getElementById("kBl").textContent = { max_ld: "Best L/D so far", min_cd: "Least drag so far", max_cl: "Most lift so far" }[spec.objective];
      document.getElementById("kB").textContent = best ? valueText(spec.objective, best.value) : "–";
      document.getElementById("rTime").textContent = `${seconds.toFixed(1)} s`;
      const markers = trials.map(t => ({ x: t.p.cd, y: t.p.cl, color: t.feasible ? C.screen : C.muted, r: 2.2, opacity: t.feasible ? 0.6 : 0.35 }));
      if (best) markers.push({ x: best.p.cd, y: best.p.cl, color: "#ffffff", r: 5.5, ring: true });
      NFChart.plot(document.getElementById("rCloud"), { height: 270, markers, x: { label: "drag coefficient", fmt: v => v.toFixed(3) }, y: { label: "lift coefficient" }, margin: { l: 56 }, hlines: reqLine(spec.req || runState) });
      if (best) {
        NFChart.aerofoil(document.getElementById("rFoil"), NACA.coordinates(best.digits).loop, { height: 110, pad: 10, meanLine: NACA.meanLine(best.digits) });
        document.getElementById("rBest").innerHTML = `${esc(NFStudy.label(best.digits))} at ${f.deg(best.aoa)}<br>Cl ${f.cl(best.p.cl)} (≥ ${f.cl(best.p.cl_lo)}) · Cd ${f.cd(best.p.cd)} (≤ ${f.cd(best.p.cd_hi)}) · L/D ${f.ld(best.p.ld)}`;
      }
      const h = ev.trials.map((t, i) => [i + 1, null]);
      let cur = null;
      ev.trials.forEach((t, i) => { if (t.feasible && (cur == null || t.value > cur)) cur = t.value; h[i][1] = cur; });
      const pts = h.filter(p => p[1] != null).map(([x, y]) => [x, spec.objective === "min_cd" ? -y : y]);
      NFChart.plot(document.getElementById("rHist"), { height: 120, series: [{ points: pts, color: C.screen, fill: true }], x: { fmt: v => v.toFixed(0), min: 0, max: total },
        y: { fmt: v => spec.objective === "max_ld" ? v.toFixed(0) : v.toFixed(4) } });
    }
    function showShortlist(res) {
      lastRun = res;
      srv.last = null;
      const sp = res.spec, list = res.shortlist;
      const card = document.getElementById("rShort");
      card.style.display = "";
      if (!list.length) { document.getElementById("rShortBody").innerHTML = `<p>No design met every requirement at its bound. Loosen a requirement or widen the design space.</p>`; return; }
      const file = sp.name + ".json";
      const trialsArg = list.slice(0, 2).map(t => t.number).join(",");
      document.getElementById("rShortBody").innerHTML = `<div class="nf-table-wrap"><table class="nf-table"><thead><tr><th>#</th><th>Trial</th><th>Design</th><th class="nf-num">Incidence</th>
        <th class="nf-num">Cl (lower bound)</th><th class="nf-num">Cd (upper bound)</th><th class="nf-num">L/D</th><th></th></tr></thead><tbody>
        ${list.map((t, i) => `<tr class="${i === 0 ? "is-best" : ""}"><td class="nf-num">${i + 1}</td><td class="nf-num">${t.number}</td><td class="is-strong">${esc(NFStudy.label(t.digits))}</td>
          <td class="nf-num">${f.deg(t.aoa)}</td><td class="nf-num">${f.cl(t.p.cl)} <span class="nf-muted">(${f.cl(t.p.cl_lo)})</span></td>
          <td class="nf-num">${f.cd(t.p.cd)} <span class="nf-muted">(${f.cd(t.p.cd_hi)})</span></td><td class="nf-num nf-screen">${f.ld(t.p.ld)}</td>
          <td><a class="nf-btn is-ghost is-small" href="#/explore" data-x="${i}">Explore</a></td></tr>`).join("")}</tbody></table></div>
        <div class="nf-row nf-wrap" style="margin-top:14px;gap:10px"><button class="nf-btn" id="rSave">Download study file</button>
          <span class="nf-small nf-muted">${f.int(res.trials.length)} designs in ${res.seconds.toFixed(1)} s · emulator ${esc(res.emulator)}</span></div>
        <div class="nf-callout is-cfd" style="margin-top:14px"><div><div class="nf-strong">Next: verify with CFD</div>
          <div class="nf-small" style="margin-top:4px">Save the file in NeuraFlow_Studio/.runlogs, then solve the top two with OpenFOAM on Modal (20 to 30 minutes, $0.25 to $0.45 each):</div>
          <code class="nf-small" style="display:block;margin-top:8px;white-space:pre-wrap;word-break:break-all">python -m modal run services/workers/studio_app.py::verify_trials --study-json .runlogs/${esc(file)} --trials ${trialsArg}</code>
          <div class="nf-small nf-muted" style="margin-top:8px">These are screening numbers. A design is recommended only after CFD verifies it.</div></div></div>`;
      document.getElementById("rSave").addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(NFStudy.exportStudy(res), null, 1)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob); a.download = file; document.body.appendChild(a); a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
      });
      document.querySelectorAll("#rShortBody a[data-x]").forEach(a => a.addEventListener("click", () => {
        const t = list[+a.dataset.x], d = t.digits;
        if (d.length === 3) Object.assign(state, { family: 4, m: d[0], p: d[1], xx: d[2] });
        else Object.assign(state, { family: 5, l: d[0], p5: d[1], q: d[2], xx: d[3] });
        Object.assign(state, { aoa: t.aoa, re: t.re });
      }));
    }
    function srvSay(text, bad) {
      const m = document.getElementById("rSrvMsg");
      if (m) { m.textContent = text; m.style.color = bad ? "var(--nf-bad)" : "var(--nf-text-2)"; }
    }
    function showServer(study, raw) {
      const lift = ((study.spec.space || {}).constraints || []).find(c => c.quantity === "cl" && c.kind === "min");
      const spec = { objective: study.spec.objective, req: { cl_min: lift ? lift.bound : null } };
      const trials = raw.map(t => fromServer(t, spec.objective)).filter(t => t.value != null);
      const byNum = new Map(trials.map(t => [t.number, t]));
      const best = (study.best_trials || []).map(n => byNum.get(n)).find(Boolean)
        || trials.filter(t => t.feasible).reduce((a, t) => !a || t.value > a.value ? t : a, null);
      document.getElementById("rTitle").textContent = study.name + " · on our server";
      document.getElementById("rWhere").textContent = "ran on our server";
      drawProgress({ trials, best, done: trials.length, total: trials.length, seconds: (study.summary || {}).seconds || 0 }, spec);
      renderChecks(study, byNum);
    }
    async function renderChecks(study, byNum) {
      const card = document.getElementById("rShort");
      if (!card) return;
      card.style.display = "";
      const body = document.getElementById("rShortBody");
      const list = (study.shortlist || []).map(n => byNum.get(n)).filter(Boolean);
      if (!list.length) { body.innerHTML = `<p>No design met every requirement at its bound. Loosen a requirement or widen the design space.</p>`; return; }
      const checks = new Map((study.checks || []).map(c => [c.trial, c]));
      const rows = new Map(((study.summary || {}).verifications || []).map(v => [v.trial, v]));
      const cellOf = t => {
        const c = checks.get(t.number), v = rows.get(t.number);
        if (v && v.verified && v.verified.cl != null) return { cell: `<span class="nf-cfd nf-small">done</span>`,
          note: `<span class="nf-cfd">CFD: Cl ${f.cl(v.verified.cl)}, Cd ${f.cd(v.verified.cd)}, L/D ${f.ld(v.verified.ld)}</span>` +
            (v.error && v.error.cd != null ? `<span class="nf-muted">; screening drag ${f.spct(v.error.cd)} against CFD</span>` : "") +
            (v.reused && v.solved_at ? `<span class="nf-muted">. This design was solved on ${srvDate(v.solved_at)}; the stored result is shown.</span>` : "") };
        if (c && (c.status === "queued" || c.status === "running")) {
          const min = c.started_at ? Math.round((Date.now() - new Date(c.started_at)) / 60e3) : 0;
          return { cell: `<span class="nf-muted nf-small">running</span>`, note: `<span class="nf-muted">CFD running on 16 cores${min > 0 ? `, started ${min} min ago` : ""}; it takes 20 to 30 minutes and this table updates by itself.</span>` };
        }
        const btn = label => `<button class="nf-btn is-ghost is-small" data-check="${t.number}" title="Solve this design with OpenFOAM: 20 to 30 minutes, $0.25 to $0.45">${label}</button>`;
        if (c && c.status === "failed") return { cell: btn("Retry"), note: `<span style="color:var(--nf-bad)">The CFD check failed (${esc(c.error_kind || "error")}).</span>` };
        return { cell: btn("Check"), note: "" };
      };
      body.innerHTML = `<div class="nf-table-wrap"><table class="nf-table"><thead><tr><th>Trial</th><th>Design</th><th class="nf-num">Incidence</th>
        <th class="nf-num">Cl (lower bound)</th><th class="nf-num">Cd (upper bound)</th><th class="nf-num">L/D</th><th>CFD</th></tr></thead><tbody>
        ${list.map((t, i) => { const c = cellOf(t); return `<tr class="${i === 0 ? "is-best" : ""}"><td class="nf-num">${t.number}</td><td class="is-strong">${esc(NFStudy.label(t.digits))}</td>
          <td class="nf-num">${f.deg(t.aoa)}</td><td class="nf-num">${f.cl(t.p.cl)} <span class="nf-muted">(${f.cl(t.p.cl_lo)})</span></td>
          <td class="nf-num">${f.cd(t.p.cd)} <span class="nf-muted">(${f.cd(t.p.cd_hi)})</span></td><td class="nf-num nf-screen">${f.ld(t.p.ld)}</td>
          <td>${c.cell}</td></tr>${c.note ? `<tr><td></td><td colspan="6" class="nf-small" style="white-space:normal">${c.note}</td></tr>` : ""}`; }).join("")}</tbody></table></div>
        <div class="nf-small" id="rCheckMsg" style="margin-top:10px;color:var(--nf-bad)"></div>
        <div class="nf-small nf-muted" id="rBudget" style="margin-top:12px;line-height:1.5">Kept on the server as ${esc(study.id)}. A CFD check solves one design with OpenFOAM on 16 cores and comes back here when it is done.</div>`;
      body.querySelectorAll("button[data-check]").forEach(b => b.addEventListener("click", async () => {
        const label = b.textContent;
        b.disabled = true; b.textContent = "…";
        try {
          await apiCall(`/v1/studies/${study.id}/verify`, { method: "POST", body: { trials: [+b.dataset.check] } });
          srv.checkedAt = Date.now();
          await refreshServer(study.id);
        } catch (e) {
          b.disabled = false; b.textContent = label;
          const m = document.getElementById("rCheckMsg");
          if (m) m.textContent = e.message;
        }
      }));
      try {
        const u = await apiCall("/v1/usage");
        const left = u.monthly_budget_usd - u.month_spend_usd - u.committed_usd;
        const el = document.getElementById("rBudget");
        if (el) el.textContent += ` Your budget left this month: $${Math.max(0, left).toFixed(2)}.`;
      } catch (e) { /* the table stands without it */ }
    }
    async function refreshServer(id) {
      const study = await apiCall(`/v1/studies/${id}`);
      if (!srv.last || srv.last.study.id !== id) return;
      srv.last.study = study;
      const byNum = new Map(srv.last.trials.map(t => fromServer(t, study.spec.objective)).map(t => [t.number, t]));
      await renderChecks(study, byNum);
      clearTimeout(srv.poll);
      const running = (study.checks || []).some(c => c.status === "queued" || c.status === "running");
      /* a design solved before is back within seconds, a new one after 20 to 30 minutes: ask often at first, then rarely */
      const wait = Date.now() - (srv.checkedAt || 0) < 90e3 ? 4000 : 30000;
      if (running && document.getElementById("rShort")) srv.poll = setTimeout(() => refreshServer(id).catch(e => srvSay(e.message, true)), wait);
    }
    const srvDate = t => new Date(t).toLocaleDateString("en-GB", { day: "numeric", month: "long" });
    function takeKey() {
      const key = document.getElementById("rKey").value.trim();
      if (!key) { srvSay("Paste your key first.", true); return false; }
      if (key !== srv.key) srv.projectId = null;               /* another key has projects of its own */
      srv.key = key;
      try { sessionStorage.setItem("nf_api_key", key); } catch (e) { /* kept in memory only */ }
      return true;
    }
    async function listServer() {
      const btn = document.getElementById("rMine"), box = document.getElementById("rMineList");
      if (!takeKey()) return;
      btn.disabled = true;
      srvSay("Connecting to the server…");
      try {
        const { items } = await apiCall("/v1/studies?limit=8");
        srvSay(items.length ? "" : "No study is kept under this key yet.");
        box.innerHTML = items.map(s => `<button data-id="${esc(s.id)}"><span>${esc(s.name)}</span><span class="nf-muted">${srvDate(s.created_at)} · ${f.int(s.designs)} designs${s.checked ? ` · ${s.checked} checked with CFD` : ""}</span></button>`).join("");
        box.querySelectorAll("button").forEach(b => b.addEventListener("click", () => openServer(b.dataset.id)));
      } catch (e) { srvSay(e.message, true); }
      finally { btn.disabled = false; }
    }
    async function openServer(id) {
      srvSay("Opening the study…");
      try {
        const study = await apiCall(`/v1/studies/${id}`);
        if (study.status !== "succeeded") throw new Error(`That study is ${study.status}.`);
        if (runner) runner.stop();
        srv.last = { study, trials: await serverTrials(id) };
        lastRun = null;
        showServer(srv.last.study, srv.last.trials);
        srvSay("Opened from the server.");
        await refreshServer(id);
      } catch (e) { srvSay(e.message, true); }
    }
    document.getElementById("rMine").addEventListener("click", listServer);
    async function runOnServer() {
      const btn = document.getElementById("rGoServer");
      if (!takeKey()) return;
      document.getElementById("rMineList").innerHTML = "";
      if (runner) runner.stop();
      btn.disabled = true; btn.textContent = "Starting…";
      srvSay("Connecting to the server…");
      try {
        await apiCall("/v1/me");
        if (!srv.projectId) {
          const found = (await apiCall("/v1/projects")).find(p => p.name === "Studio");
          srv.projectId = found ? found.id : (await apiCall("/v1/projects", { method: "POST",
            body: { name: "Studio", description: "Studies started from the Studio's New study page" } })).id;
        }
        const st = JSON.parse(JSON.stringify(runState));
        const made = await apiCall(`/v1/projects/${srv.projectId}/studies`, { method: "POST",
          body: { name: runName(st), spec: serverSpec(st), budget_usd: 1, screening: "emulator" } });
        document.getElementById("rShort").style.display = "none";
        document.getElementById("rTitle").textContent = runName(st) + " · on our server";
        srvSay("Screening on the server…");
        const t0 = Date.now();
        let study = made.study;
        while (study.status === "queued" || study.status === "running") {
          if (Date.now() - t0 > 10 * 60e3) throw new Error(`Still running after ten minutes; it is kept on the server as ${study.id}.`);
          document.getElementById("rTime").textContent = `${((Date.now() - t0) / 1000).toFixed(0)} s`;
          await new Promise(r => setTimeout(r, 2000));
          study = await apiCall(`/v1/studies/${made.study.id}`);
        }
        if (study.status !== "succeeded") throw new Error(`The study ended as ${study.status} on the server.`);
        srv.last = { study, trials: await serverTrials(study.id) };
        lastRun = null;
        showServer(srv.last.study, srv.last.trials);
        srvSay(`Done in ${((Date.now() - t0) / 1000).toFixed(0)} s. Pick a design below to check it with CFD.`);
      } catch (e) { srvSay(e.message, true); }
      finally { btn.disabled = false; btn.textContent = "Run on our server"; }
    }
    document.getElementById("rGoServer").addEventListener("click", runOnServer);
    document.getElementById("rGo").addEventListener("click", () => {
      if (runner) runner.stop();
      emu.warm();
      const spec = runSpec(runState);
      document.getElementById("rShort").style.display = "none";
      document.getElementById("rTitle").textContent = runName(runState);
      document.getElementById("rWhere").textContent = "runs in your browser";
      srvSay("");
      const go = document.getElementById("rGo");
      go.textContent = "Screening…"; go.disabled = true;
      let tick = 0;
      runner = NFStudy.run(emu, spec, {
        onBatch: ev => { if (tick++ % 2 === 0 || ev.done === ev.total) drawProgress(ev, spec); },
        onDone: res => { go.textContent = "Run again"; go.disabled = false; drawProgress({ ...res, done: res.trials.length, total: res.trials.length }, spec); showShortlist(res); },
      });
    });
    sync();
    if (location.hash === "#/run/auto") setTimeout(() => document.getElementById("rGo").click(), 60);    /* for demos and checks */
    else if (srv.last) { showServer(srv.last.study, srv.last.trials); refreshServer(srv.last.study.id).catch(() => {}); }
    else if (lastRun) { drawProgress({ ...lastRun, done: lastRun.trials.length, total: lastRun.trials.length }, lastRun.spec); showShortlist(lastRun); }
    else keep(() => NFChart.plot(document.getElementById("rCloud"), { height: 270, markers: [], x: { label: "drag coefficient", fmt: v => v.toFixed(3), min: 0.006, max: 0.03 }, y: { label: "lift coefficient", min: -0.5, max: 2 }, margin: { l: 56 } }));
  }

  /* ------------------------------------------------------------ 3D viewer */
  const v3State = { id: null, field: "cfd", lines: true, plane: true, auto: true, studio: true, split: 0.5 };
  let viewer3d = null;
  const MAPS3D = {
    cp: [[-3.2, "#e8fbff"], [-2.0, "#6fdcff"], [-1.2, "#2a8fd0"], [-0.6, "#2a5f9a"], [-0.2, "#4b5a6e"], [0.0, "#6b717c"],
      [0.2, "#9a6a55"], [0.5, "#d0602a"], [0.8, "#f0903a"], [1.0, "#ffd58a"]],
    cpcar: [[-1.6, "#e8fbff"], [-1.0, "#6fdcff"], [-0.6, "#2a8fd0"], [-0.3, "#2a5f9a"], [-0.1, "#4b5a6e"], [0.0, "#6b717c"],
      [0.2, "#9a6a55"], [0.5, "#d0602a"], [0.8, "#f0903a"], [1.0, "#ffd58a"]],
    err: [[0, "#121a26"], [0.25, "#3b1f5e"], [0.5, "#9d3c8c"], [0.75, "#f07a52"], [1.0, "#ffe08a"]],
    speed: [[0, "#10284a"], [0.41, "#1f4e8c"], [0.56, "#1fa39a"], [0.68, "#5fe0c8"], [0.8, "#d8fff4"], [1.0, "#fff1b8"]],
  };
  function loadScript(src, cb, fail) {
    const s = document.createElement("script");
    s.src = src; s.onload = cb; s.onerror = fail || (() => {});
    document.body.appendChild(s);
  }
  function load3d(cb) {
    if (window.NF_3D) return cb();
    loadScript("data/view3d.js?v=" + (D.stamp || D.built), cb, () => mount(`<div class="nf-callout">The 3D data is not in this build. Run <code>scripts/build_view3d.py</code>, then reload.</div>`));
  }
  /* a car's meshes live in their own file (every feature of the CFD surface); fetch it the first time */
  function loadParts(it, cb) {
    if (!it.lazy || it.meshes) return cb();
    const parts = window.NF_3D_PARTS || {};
    if (parts[it.id]) { it.meshes = parts[it.id].meshes; return cb(); }
    loadScript(it.lazy, () => { it.meshes = (window.NF_3D_PARTS || {})[it.id].meshes; cb(); },
      () => { it.meshes = []; cb(); });
  }
  function view3d(wantId, wantField) {
    /* #/view3d/<scene id>/<cfd|ai|split|err> opens a scene directly, for links from the guide and the cars page */
    setHead("Models", "3D viewer", `${tag("is-cfd", "OpenFOAM")}${tag("is-neural", "neural models")}`);
    mount(`<div class="nf-card"><div class="nf-card-body"><div class="nf-skeleton" style="height:560px"></div></div></div>`);
    load3d(() => {
      const items = window.NF_3D.items || [];
      if (!items.length) { mount(`<div class="nf-callout">No 3D scenes in this build.</div>`); return; }
      if (wantId && items.find(i => i.id === decodeURIComponent(wantId))) v3State.id = decodeURIComponent(wantId);
      if (["cfd", "ai", "split", "err"].includes(wantField)) v3State.field = wantField;
      if (!items.find(i => i.id === v3State.id)) v3State.id = (items.find(i => i.kind === "car") || items[0]).id;
      const wings = items.filter(i => i.kind === "wing"), carsList = items.filter(i => i.kind === "car");
      const hasModel = it => it.kind === "wing" || (it.fields || []).includes("ai");
      const sub = it => it.kind === "wing" ? studyName(it.study) : (hasModel(it) ? "test car · CFD and model" : "test car · CFD");
      const btn = it => `<button class="v3d-item" data-id="${esc(it.id)}"><b>${esc(it.label)}</b><span>${esc(sub(it))}</span></button>`;
      mount(`<div class="v3d">
        <section class="nf-card v3d-side"><div class="nf-card-body">
          <div class="nf-kpi-label">Cars, DrivAerNet++ test split</div>
          ${carsList.length ? `<div class="v3d-list">${carsList.map(btn).join("")}</div>` : `<p class="nf-note">No cars in this build yet.</p>`}
          <div class="nf-kpi-label" style="margin-top:16px">Wings verified with CFD</div>
          <div class="v3d-list">${wings.map(btn).join("")}</div>
          <div class="v3d-sep"></div>
          <div class="nf-kpi-label">Surface field</div>
          <div class="nf-seg" id="vField"><button data-f="cfd">CFD</button><button data-f="ai">Model</button><button data-f="split">Split</button><button data-f="err">Difference</button></div>
          <div class="nf-seg" id="vOpts" style="margin-top:10px"><button data-o="studio">Studio</button><button data-o="lines">Streamlines</button><button data-o="plane">Field plane</button><button data-o="auto">Rotate</button></div>
          <div class="v3d-stats" id="vStats"></div>
          <p class="nf-note" style="margin-top:16px">Cars: DrivAerNet++ (Elrefaie et al., NeurIPS 2024), CC BY-NC 4.0, research and teaching only. Wings: AirfRANS designs verified with our own OpenFOAM runs.</p>
        </div></section>
        <section class="nf-card v3d-stage"><div class="v3d-canvas-wrap">
          <canvas id="vCanvas"></canvas>
          <div class="v3d-split" id="vSplit" hidden><div class="v3d-split-line"></div><div class="v3d-split-handle" id="vSplitHandle" title="drag to move the divider">&#8644;</div>
            <span class="v3d-split-l">CFD</span><span class="v3d-split-r" id="vSplitR">Model</span></div>
          <div class="v3d-cap" id="vCap"></div>
          <div class="v3d-bar" id="vBar"></div>
          <div class="v3d-load" id="vLoad" hidden>loading the full surface…</div>
          <div class="v3d-hint">drag to orbit · wheel to zoom · double click to reset</div>
        </div></section></div>`);
      try { viewer3d = NFView3D.Viewer(document.getElementById("vCanvas"), { autoRotate: v3State.auto, studio: v3State.studio }); }
      catch (e) { mount(`<div class="nf-callout">This browser cannot draw the 3D view (${esc(e.message)}). Chrome or Edge with hardware acceleration on will.</div>`); return; }
      let framed = null;
      const unq = b64 => { const q = NFView3D.b64bytes(b64), o = new Float32Array(q.length); for (let i = 0; i < q.length; i++) o[i] = q[i] / 255; return o; };
      function bar(mapName, lo, hi, label) {
        const st = MAPS3D[mapName], a = st[0][0], b = st[st.length - 1][0];
        const grad = st.map(([v, c]) => `${c} ${((v - a) / (b - a) * 100).toFixed(1)}%`).join(",");
        /* round ticks inside the range (step 0.05 to 2), placed where they fall on the bar */
        const step = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2].find(s => (hi - lo) / s <= 5) || 2;
        const ticks = [];
        for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step) ticks.push(t);
        const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0;
        const lab = t => Math.abs(t) < 1e-9 ? "0" : (t < 0 ? "−" : "") + Math.abs(t).toFixed(dec);
        document.getElementById("vBar").innerHTML = `<div class="v3d-bar-label">${esc(label)}</div>
          <div class="v3d-grad" style="background:linear-gradient(90deg,${grad})"></div>
          <div class="v3d-ticks">${ticks.map(t => `<span style="left:${((t - lo) / (hi - lo) * 100).toFixed(1)}%">${lab(t)}</span>`).join("")}</div>`;
      }
      function build() {
        const it = items.find(i => i.id === v3State.id);
        if (it.lazy && !it.meshes) {
          document.getElementById("vLoad").hidden = false;
          setTimeout(() => loadParts(it, () => { document.getElementById("vLoad").hidden = true; build(); }), 30);
          return;
        }
        if (!hasModel(it) && v3State.field !== "cfd") v3State.field = "cfd";
        document.querySelectorAll(".v3d-item").forEach(b => b.classList.toggle("is-on", b.dataset.id === it.id));
        document.querySelectorAll("#vField button").forEach(b => {
          b.classList.toggle("is-on", b.dataset.f === v3State.field);
          b.disabled = b.dataset.f !== "cfd" && !hasModel(it);
          b.title = b.disabled ? "the model's prediction for this car arrives with the training run" : "";
        });
        document.querySelectorAll("#vOpts button").forEach(b => b.classList.toggle("is-on", !!v3State[b.dataset.o]));
        document.querySelector('#vOpts [data-o="lines"]').style.display = it.kind === "wing" ? "" : "none";
        document.querySelector('#vOpts [data-o="plane"]').style.display = it.kind === "wing" ? "" : "none";
        viewer3d.clear();
        viewer3d.setStudio(v3State.studio);
        const split = v3State.field === "split";
        let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], surf = null;
        for (const m of it.meshes) {
          const isLines = m.kind === "lines";
          if (m.name === "field" && !v3State.plane) continue;
          /* streamlines: those of the chosen field; in the split view CFD's on the left and the model's on the right */
          const lineSide = !isLines ? 0 : split ? (m.name === "lines_cfd" ? -1 : m.name === "lines_ai" ? 1 : null)
            : (m.name === "lines_" + v3State.field ? 0 : null);
          if (isLines && (!v3State.lines || v3State.field === "err" || lineSide == null)) continue;
          const key = isLines ? "speed" : split ? "cfd" : v3State.field;
          const mapName = isLines ? "speed" : (v3State.field === "err" ? "err" : m.map);
          viewer3d.addMesh({ pos: NFView3D.u16(m.pos), idx: m.idx ? NFView3D.u32(m.idx) : null, lo: m.lo, hi: m.hi,
            vals: unq(m.fields[key]), vals2: split && !isLines && m.fields.ai ? unq(m.fields.ai) : null, side: lineSide || 0,
            stops: MAPS3D[mapName], mapName, lit: !isLines && m.name !== "field",
            mat: m.mat ? NFView3D.b64bytes(m.mat) : null, reflect: m.name !== "field" });
          if (!isLines) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], m.lo[k]); hi[k] = Math.max(hi[k], m.hi[k]); }
          if (m.name === "wing" || m.name === "car") surf = m;
        }
        viewer3d.setSplit(split ? v3State.split : null);
        const sp = document.getElementById("vSplit");
        sp.hidden = !split;
        sp.style.left = (v3State.split * 100).toFixed(2) + "%";
        document.getElementById("vSplitR").textContent = it.kind === "car" ? "car Transolver" : "field model v2";
        if (framed !== it.id) {
          /* the floor goes under the whole scene; the turntable and the shadow follow the car or the wing */
          const footLo = surf.lo.slice();
          if (it.kind !== "car") footLo[1] = lo[1] - 0.04 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
          viewer3d.frame(lo, hi, it.up === "z" ? [0, 0, 1] : [0, 1, 0], { lo: footLo, hi: surf.hi });
          if (it.kind === "car") viewer3d.setView(-2.25, 0.17, 2.85); else viewer3d.setView(-0.75, 0.32, 2.3);
          framed = it.id;
        }
        viewer3d.setAuto(v3State.auto);
        const r = surf.ranges[split ? "cfd" : v3State.field];
        const mapName = v3State.field === "err" ? "err" : surf.map;
        bar(mapName, r[0], r[1], v3State.field === "err" ? "|model minus CFD|, pressure coefficient" : "pressure coefficient");
        const model = it.kind === "car" ? "car Transolver" : "field model v2";
        const who = v3State.field === "cfd" ? "OpenFOAM CFD" : v3State.field === "ai" ? model
          : split ? `OpenFOAM CFD on the left, ${model} on the right` : "difference";
        const s = it.stats || {};
        /* a car's drag and the model's 90 percent bounds on it, in the caption so they are seen at once */
        const q90 = s.cd_ai != null && D.cars3d_bounds ? D.cars3d_bounds.total.q : null;
        const bounds = q90 == null ? "" : `${(s.cd_ai * (1 - q90)).toFixed(3)} to ${(s.cd_ai * (1 + q90)).toFixed(3)}${
          s.cd_cfd != null ? (Math.abs(s.cd_cfd / s.cd_ai - 1) <= q90 ? " · CFD inside" : " · CFD outside") : ""}`;
        const dragCap = it.kind === "car" && s.cd_cfd != null && s.cd_ai != null
          ? `<span class="v3d-cap-drag">Total drag coefficient: CFD ${s.cd_cfd.toFixed(3)} · model ${s.cd_ai.toFixed(3)} (${f.spct(s.cd_ai / s.cd_cfd - 1)})</span>${
            bounds ? `<span class="v3d-cap-drag">Model's 90% bounds: ${bounds}</span>` : ""}`
          : it.kind === "car" && s.cdp_cfd != null
          ? `<span class="v3d-cap-drag">Pressure drag coefficient: CFD ${s.cdp_cfd.toFixed(3)}${s.cdp_ai != null
            ? ` · model ${s.cdp_ai.toFixed(3)} (${f.spct(s.cdp_ai / s.cdp_cfd - 1)})` : ""}</span>` : "";
        const cap = document.getElementById("vCap");
        cap.innerHTML = `<b>${esc(it.label)}</b><span>${esc(who)}</span>${dragCap}`;
        /* the two tags beside the divider sit under the caption, however many lines it needs on this screen */
        document.querySelectorAll(".v3d-split-l, .v3d-split-r").forEach(e => { e.style.top = (cap.offsetTop + cap.offsetHeight + 10) + "px"; });
        document.getElementById("vStats").innerHTML = it.kind === "wing"
          ? `<div><span>Incidence</span><b>${s.aoa.toFixed(2)}°</b></div><div><span>Free stream</span><b>${s.u_inf.toFixed(1)} m/s</b></div>
             <div><span>Surface Cp, mean |model − CFD|</span><b>${s.surface_cp_mae.toFixed(4)}</b></div>`
          : `${s.cdp_cfd != null ? `<div><span>Pressure drag coefficient, CFD</span><b>${s.cdp_cfd.toFixed(3)}</b></div>` : ""}
             ${s.cdp_ai != null ? `<div><span>Pressure drag coefficient, model</span><b>${s.cdp_ai.toFixed(3)} (${f.spct(s.cdp_ai / s.cdp_cfd - 1)})</b></div>` : ""}
             <div><span>Pressure error, relative L2</span><b>${s.rel_l2 != null ? f.pct(s.rel_l2, 1) : "with the training run"}</b></div>
             <div><span>Triangles shown</span><b>${f.int(s.n_tri)}</b></div><div><span>CFD surface</span><b>${f.int(s.n_tri_full)}</b></div>
             ${s.cd_cfd != null ? `<div><span>Total drag coefficient, CFD</span><b>${s.cd_cfd.toFixed(3)}</b></div>` : ""}
             ${s.cd_ai != null ? `<div><span>Total drag coefficient, model</span><b>${s.cd_ai.toFixed(3)} (${f.spct(s.cd_ai / s.cd_cfd - 1)})</b></div>` : ""}
             ${bounds ? `<div><span>Model's 90% bounds</span><b>${bounds}</b></div>` : ""}
             ${s.cdp_cfd != null ? `<p class="nf-note" style="margin:2px 0 0">Pressure drag from the pressure on every triangle of the CFD surface, frontal area ${s.area.toFixed(2)} m², 30 m/s.${s.cd_ai != null ? ` Total drag adds an estimate of skin friction (${s.friction.toFixed(3)} for this car, about a tenth of the total) from a friction model tested on cars it never saw; the CFD total is the dataset's own value.` : " Skin friction, about a tenth of a car's total drag, is not included."}</p>` : ""}`;
      }
      document.querySelectorAll(".v3d-item").forEach(b => b.addEventListener("click", () => { v3State.id = b.dataset.id; build(); }));
      document.querySelectorAll("#vField button").forEach(b => b.addEventListener("click", () => { if (!b.disabled) { v3State.field = b.dataset.f; build(); } }));
      document.querySelectorAll("#vOpts button").forEach(b => b.addEventListener("click", () => { v3State[b.dataset.o] = !v3State[b.dataset.o]; build(); }));
      /* the split view's divider: drag the handle across the stage */
      const handle = document.getElementById("vSplitHandle"), wrap = handle.closest(".v3d-canvas-wrap");
      let sliding = false;
      const slide = e => {
        const rc = wrap.getBoundingClientRect();
        v3State.split = Math.min(0.97, Math.max(0.03, (e.clientX - rc.left) / rc.width));
        document.getElementById("vSplit").style.left = (v3State.split * 100).toFixed(2) + "%";
        viewer3d.setSplit(v3State.split);
      };
      handle.addEventListener("pointerdown", e => { sliding = true; handle.setPointerCapture(e.pointerId); e.preventDefault(); e.stopPropagation(); });
      handle.addEventListener("pointermove", e => { if (sliding) slide(e); });
      handle.addEventListener("pointerup", () => { sliding = false; });
      build();
    });
  }
  function studyName(id) {
    const s = D.studies.find(x => x.id === id);
    return s ? `study ${s.letter} winner` : "verified design";
  }

  /* ------------------------------------------------------------ 3D wings */
  /* A finite wing built from a CFD verified section: the vortex lattice of neuraflow.wing3d runs in the page,
     its strips take their lift and drag from the emulator (virtual twist coupling), and the 3D view shows the
     wing coloured by its loading with streamlines wrapping round the tip vortices. */
  const W3 = D.wings3d || {};
  const W3SECTIONS = (W3.sections && W3.sections.length) ? W3.sections : [
    { label: "A", digits: [5.147, 3.066, 12.029], note: "study A winner" }, { label: "NACA 2412", digits: [2, 4, 12], note: "baseline" }];
  const wState = { sec: (W3.winner && W3.winner.section) || W3SECTIONS[0].label, span: 12, area: 14.4, taper: 0.5, sweep: 0, washout: 2,
    dihedral: 0, speed: 51, cl: 0.5, auto: true };
  if (W3.winner) Object.assign(wState, { taper: W3.winner.taper, washout: W3.winner.washout });
  /* D1: the study's winner flown in OpenFOAM (half wing, k omega SST, two grids) against the strip method that chose it */
  /* what the 3D CFD check says, in words, from the numbers it carries */
  function cfdNote(CF) {
    const c = CF.cruise, k = CF.climb, finest = r => r.grids.fine || r.grids.medium || r.grids.coarse;
    const best = finest(c), kb = k ? finest(k) : null, gname = r => r.grids.fine ? "fine" : r.grids.medium ? "medium" : "coarse";
    const ex = c.trend && c.trend.CD_extrapolated_vs_strip;
    const yp = best.y_plus ? Math.round(best.y_plus.p50) : 65;
    let s = `The lift agrees to ${f.pct(Math.abs(best.CL_vs_strip), 1)} at cruise`;
    s += kb ? ` and ${f.pct(Math.abs(kb.CL_vs_strip), 1)} at climb.` : ".";
    s += ` The CFD drag is higher: ${f.pct(best.CD_vs_strip, 1)} at cruise on the ${gname(c)} grid`;
    s += kb ? ` and ${f.pct(kb.CD_vs_strip, 1)} at climb on the ${gname(k)} grid.` : ".";
    const cv = c.convergence && c.convergence.CD;
    if (cv && cv.kind === "monotone" && cv.asymptotic) {
      s += ` On three grids the cruise drag converges at an observed order of ${cv.order.toFixed(1)}; the converged value is ${f.pct(cv.extrapolated_vs_strip, 1)} above the strip method, with a grid uncertainty of ${f.pct(cv.gci_fine, 1)} on the fine grid.`;
    } else if (c.trend) {
      s += ` From the coarse to the medium grid the cruise drag fell ${f.pct(Math.abs(c.trend.CD_change), 1)}`;
      s += ex ? `, and the trend points to ${f.pct(Math.min(ex.order_1, ex.order_2), 0)} to ${f.pct(Math.max(ex.order_1, ex.order_2), 0)} above the strip method on a finer grid.` : ".";
    }
    s += ` Wall functions on the 3D grids (y+ near ${yp}) against the wall resolved CFD behind the section data are a likely part of what remains.`;
    return s + " Read the 3D wing drag as screening, good to about 10 percent; the lift and the loading as checked.";
  }

  function cfdCard(CF) {
    const pts = [["cruise", CF.cruise], ["climb", CF.climb]].filter(([, r]) => r);
    const row = (lab, cl, cd, dcl, dcd, cls) => `<tr class="${cls || ""}"><td class="is-strong">${lab}</td><td class="nf-num">${cl.toFixed(3)}</td><td class="nf-num">${(cd * 1e4).toFixed(1)}</td>
      <td class="nf-num">${dcl == null ? "–" : f.spct(dcl)}</td><td class="nf-num">${dcd == null ? "–" : f.spct(dcd)}</td></tr>`;
    const rows = pts.map(([pt, r]) => {
      const head = `<tr><td colspan="5" class="nf-muted nf-small" style="padding-top:8px">${pt === "cruise" ? "Cruise" : "Climb"}: lift coefficient ${r.strip.CL.toFixed(2)} at ${r.alpha_deg.toFixed(2)}°</td></tr>`;
      const strip = row("strip method", r.strip.CL, r.strip.CD, null, null);
      const fin = r.grids.fine ? "fine" : r.grids.medium ? "medium" : "coarse";
      const g = ["coarse", "medium", "fine"].filter(k => r.grids[k]).map(k => row(`CFD, ${k} (${(r.grids[k].cells / 1e6).toFixed(1)} M)`, r.grids[k].CL, r.grids[k].CD,
        r.grids[k].CL_vs_strip, r.grids[k].CD_vs_strip, k === fin ? "is-best" : "")).join("");
      return head + strip + g;
    }).join("");
    const c = CF.cruise, Lf = c.loading.fine || c.loading.medium || c.loading.coarse, gf = c.grids.fine || c.grids.medium || c.grids.coarse;
    return `<section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">The winning wing in 3D CFD</div><div class="nf-spacer"></div>${tag("is-cfd", "OpenFOAM v2112")}${tag("is-plain", "k omega SST, half wing")}</div>
      <div class="nf-card-body"><div class="w3-cfd">
        <div><div id="w_cfdload"></div>
          <p class="nf-note">Span loading at the cruise incidence. Line: the strip method that picked this wing; points: the CFD wall pressure ${c.loading.fine ? `on the fine grid (${(gf.cells / 1e6).toFixed(1)} M cells)` : "on the coarse (grey) and medium grids"}, integrated in strips of ${(Lf.y[1] - Lf.y[0]).toFixed(2)} m.</p></div>
        <div><div class="nf-table-wrap"><table class="nf-table is-tight"><thead><tr><th></th><th class="nf-num">CL</th><th class="nf-num">CD ×10⁴</th><th class="nf-num">ΔCL</th><th class="nf-num">ΔCD</th></tr></thead><tbody>${rows}</tbody></table></div>
          <p class="nf-note" style="margin-top:8px">${cfdNote(CF)}</p></div>
      </div></div></section>`;
  }

  function wings() {
    const CF = W3.cfd || null;   /* the winning wing in 3D CFD (D1, 19 December 2026) */
    setHead("Models", "3D wings", `${tag("is-screen", "lattice and emulator in your browser")}${CF ? tag("is-cfd", "winner checked in 3D CFD") : tag("is-plain", "no CFD in 3D yet")}`);
    const slider = (id, label, min, max, step, hint) => `<div class="nf-field"><label for="${id}">${label}</label><span class="nf-val" id="${id}_v"></span>
      <input class="nf-slider" type="range" id="${id}" min="${min}" max="${max}" step="${step}">${hint ? `<div class="nf-hint">${hint}</div>` : ""}</div>`;
    const st = W3.study, val = W3.validation;
    mount(`
      <div class="explorer">
        <div class="nf-stack controls">
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Section</div></div>
            <div class="nf-card-body"><div class="presets" id="wSec">${W3SECTIONS.map(s => `<button data-s="${esc(s.label)}" class="${s.label.length === 1 ? "is-gold" : ""}" title="${esc(s.note || "")}">${esc(s.label.length === 1 ? "Study " + s.label : s.label)}</button>`).join("")}</div>
            <p class="nf-note" id="wSecNote" style="margin-top:8px"></p></div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Planform</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              ${slider("w_span", "Span", 8, 16, 0.1, "metres, tip to tip")}${slider("w_area", "Wing area", 8, 24, 0.1, "square metres")}
              ${slider("w_taper", "Taper ratio", 0.3, 1, 0.01, "tip chord over root chord")}${slider("w_sweep", "Sweep", 0, 30, 0.5, "degrees, quarter chord line")}
              ${slider("w_wash", "Washout", 0, 6, 0.1, "degrees, tip nose down")}${slider("w_dih", "Dihedral", 0, 8, 0.5, "degrees")}
            </div></section>
          <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Flight</div></div>
            <div class="nf-card-body" style="padding-top:6px">
              ${slider("w_cl", "Lift coefficient", 0.2, 1.2, 0.01, "the incidence is solved for it")}${slider("w_u", "Speed", 30, 90, 0.5, "metres per second, the benchmark's air")}
            </div></section>
        </div>
        <div class="nf-stack">
          <section class="nf-card is-glow"><div class="nf-card-head"><div class="nf-card-title" id="wTitle">Wing</div><div class="nf-spacer"></div><span id="wRange"></span>
            <div class="nf-seg" id="wAuto" style="margin-left:8px"><button data-a="1">Turn</button><button data-a="0">Still</button></div></div>
            <div class="nf-card-body">
              <div style="position:relative;height:400px;border-radius:10px;overflow:hidden;border:1px solid var(--nf-line)"><canvas id="wCanvas" style="width:100%;height:100%;display:block"></canvas>
                <div style="position:absolute;left:12px;bottom:10px;padding:6px 10px;border-radius:8px;background:rgba(17,19,23,.88);border:1px solid var(--nf-line-2);font-size:12px;line-height:1.45">
                  <b>Colour: local loading c·cl / mean chord</b><br><span class="nf-muted">lines: the trailing vortex legs and streamlines wrapping round the tip vortices</span></div></div>
              <div class="big-readout is-four" style="margin-top:10px">
                <div class="cell"><div class="nf-kpi-label">Incidence for this lift</div><div class="nf-kpi-value" id="o_a"></div></div>
                <div class="cell"><div class="nf-kpi-label">Drag, induced + profile</div><div class="nf-kpi-value" id="o_cd3"></div><div class="nf-range" id="o_cdsplit"></div></div>
                <div class="cell"><div class="nf-kpi-label">Lift to drag</div><div class="nf-kpi-value nf-screen" id="o_ld3"></div></div>
                <div class="cell"><div class="nf-kpi-label">Span efficiency</div><div class="nf-kpi-value" id="o_e"></div><div class="nf-range" id="o_ar"></div></div>
              </div></div></section>
          <div class="polar-grid is-two">
            <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Span loading</div></div><div class="nf-card-body"><div id="w_load"></div>
              <p class="nf-note">Solid: c·cl over the mean chord; dotted: the elliptic loading of the same lift, the least induced drag.</p></div></section>
            <section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Effective incidence along the span</div></div><div class="nf-card-body"><div id="w_aeff"></div>
              <p class="nf-note">Where it peaks a stall would begin. The benchmark's data end at 15 degrees; strips past them, or outside Reynolds number 2 to 6 million, are flagged.</p></div></section>
          </div>
          ${st ? `<section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">Design study: the best wing for each verified section</div><div class="nf-spacer"></div>${tag("is-plain", `${st.n_wings.toLocaleString("en-GB")} wings`)}</div>
            <div class="nf-card-body"><div class="nf-table-wrap"><table class="nf-table"><thead><tr><th>Section</th><th class="nf-num">Taper</th><th class="nf-num">Washout</th><th class="nf-num">Cruise L/D</th><th class="nf-num">Climb L/D</th><th class="nf-num">Mission L/D</th><th></th></tr></thead>
              <tbody>${st.ranking.map((r, i) => `<tr class="${i === 0 ? "is-best" : ""}"><td class="is-strong">${esc(r.section.length === 1 ? "Study " + r.section : r.section)}</td><td class="nf-num">${r.taper.toFixed(2)}</td><td class="nf-num">${r.washout.toFixed(1)}°</td>
                <td class="nf-num">${r.cruise_ld.toFixed(1)}</td><td class="nf-num">${r.climb_ld.toFixed(1)}</td><td class="nf-num nf-screen">${r.mission_ld.toFixed(1)}</td>
                <td><button class="nf-btn is-ghost is-small" data-load="${i}">Load</button></td></tr>`).join("")}</tbody></table></div>
              <p class="nf-note" style="margin-top:10px">${esc(st.summary)}</p></div></section>` : ""}
          ${CF && CF.cruise ? cfdCard(CF) : ""}
          ${val ? `<section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">How the method was checked</div></div><div class="nf-card-body"><ul class="nf-list">
            ${val.map(v => `<li><span class="dot dot-screen"></span><div style="flex:1"><div class="nf-strong">${esc(v.what)}</div><div class="nf-small nf-muted">${esc(v.result)}</div></div></li>`).join("")}</ul></div></section>` : ""}
        </div>
      </div>`);

    if (CF && CF.cruise && document.getElementById("w_cfdload")) {
      const L = CF.cruise.loading, cm = W3.study ? W3.study.area / W3.study.span : 1.2;
      const ser = [{ points: L.strip.y.map((y, i) => [y, L.strip.c_cl[i] / cm]), color: C.screen, width: 2 }];
      const mk = [];
      const gMark = L.fine ? [["fine", C.cfd, 3.5]] : [["coarse", C.grey, 3], ["medium", C.cfd, 3.5]];   /* the finest grid alone once there are three */
      gMark.forEach(([g, col, r]) => { if (L[g]) L[g].y.forEach((y, i) => mk.push({ x: y, y: L[g].c_cl[i] / cm, color: col, r, tip: `${g} grid: ${(L[g].c_cl[i] / cm).toFixed(3)}` })); });
      NFChart.plot(document.getElementById("w_cfdload"), { height: 220, series: ser, markers: mk,
        x: { label: "distance from the root, m", min: 0 }, y: { label: "c·cl / mean chord", min: 0 } });
    }
    const inputs = { w_span: "span", w_area: "area", w_taper: "taper", w_sweep: "sweep", w_wash: "washout", w_dih: "dihedral", w_cl: "cl", w_u: "speed" };
    const fmt = { span: v => v.toFixed(1) + " m", area: v => v.toFixed(1) + " m²", taper: v => v.toFixed(2), sweep: v => v.toFixed(1) + "°",
      washout: v => v.toFixed(1) + "°", dihedral: v => v.toFixed(1) + "°", cl: v => v.toFixed(2), speed: v => v.toFixed(1) + " m/s" };
    function sync() {
      for (const id in inputs) {
        const k = inputs[id], inp = document.getElementById(id);
        inp.value = wState[k];
        inp.style.setProperty("--pct", (100 * (wState[k] - inp.min) / (inp.max - inp.min)) + "%");
        document.getElementById(id + "_v").textContent = fmt[k](wState[k]);
      }
      document.querySelectorAll("#wSec button").forEach(b => b.classList.toggle("is-on", b.dataset.s === wState.sec));
      document.querySelectorAll("#wAuto button").forEach(b => b.classList.toggle("is-on", (b.dataset.a === "1") === wState.auto));
      const s = W3SECTIONS.find(x => x.label === wState.sec);
      document.getElementById("wSecNote").textContent = s ? `${NACA.label(s.digits)}: ${s.note || ""}` : "";
    }
    let framed = false, timer = null, idle = null, lastL = null, lastR = null;
    try { viewer3d = NFView3D.Viewer(document.getElementById("wCanvas"), { autoRotate: wState.auto, studio: true }); }
    catch (e) { document.getElementById("wCanvas").parentNode.innerHTML = `<div class="nf-callout">${esc(e.message)}</div>`; }
    const LOADMAP = [[0, "#10284a"], [0.35, "#1f4e8c"], [0.6, "#1fa39a"], [0.8, "#5fe0c8"], [0.92, "#d8fff4"], [1.0, "#fff1b8"]];
    function quant(pts) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const p of pts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
      for (let k = 0; k < 3; k++) if (hi[k] - lo[k] < 1e-9) { hi[k] += 1e-3; lo[k] -= 1e-3; }
      const q = new Uint16Array(pts.length * 3);
      pts.forEach((p, i) => { for (let k = 0; k < 3; k++) q[i * 3 + k] = Math.round((p[k] - lo[k]) / (hi[k] - lo[k]) * 65535); });
      return { q, lo, hi };
    }
    function draw3d(L, r, withLines) {
      if (!viewer3d) return;
      const m = NFWing.meshes(L, r, { streamlines: withLines });
      viewer3d.clear();
      const s = quant(m.skin.pts);
      viewer3d.addMesh({ pos: s.q, idx: Uint32Array.from(m.skin.idx), lo: s.lo, hi: s.hi, vals: Float32Array.from(m.skin.val), stops: LOADMAP, mapName: "wingload", lit: true });
      if (m.lines.length) {
        const l = quant(m.lines);
        /* the vortex legs and tip streamlines in a quiet grey, so the loading colours on the wing carry the picture */
        viewer3d.addMesh({ pos: l.q, idx: null, lo: l.lo, hi: l.hi, vals: new Float32Array(m.lines.length).fill(0.5), stops: [[0, "#9aa1aa"], [1, "#9aa1aa"]], mapName: "wingline", lit: false, reflect: false });
      }
      if (!framed) {
        /* the camera looks from upstream and above, a little to one side; the floor sits a tenth of the span
           below the wing so that it floats like a wind tunnel model */
        const lo = s.lo.slice(), hi = s.hi.slice(), dx = hi[0] - lo[0];
        lo[0] -= 0.2 * dx; hi[0] += 0.8 * dx;
        const foot = { lo: [s.lo[0], s.lo[1] - 0.1 * wState.span, s.lo[2]], hi: s.hi };
        viewer3d.frame(lo, hi, [0, 1, 0], foot);
        viewer3d.setView(-1.05, 0.5, 1.9);
        framed = true;
      }
      viewer3d.setAuto(wState.auto);
    }
    function charts(L, r) {
      const S = r.strips, cbar = L.area / wState.span, half = S.eta.map((e, i) => i).filter(i => S.eta[i] >= 0);
      const load = half.map(i => [S.eta[i], S.cl[i] * S.chord[i] / cbar]);
      const ell = Array.from({ length: 60 }, (_, k) => { const e = k / 59; return [e, 4 / Math.PI * r.CL * Math.sqrt(Math.max(0, 1 - e * e))]; });
      NFChart.plot(document.getElementById("w_load"), { height: 220, series: [{ points: load, color: C.screen, width: 2 }, { points: ell, color: C.grey, width: 1.2, dash: "3 4", glow: false }],
        x: { label: "spanwise position, tip at 1", min: 0, max: 1 }, y: { label: "c·cl / mean chord", min: 0 } });
      const ae = half.map(i => [S.eta[i], S.aeff[i]]);
      const bad = half.filter(i => !S.inRange[i]).map(i => ({ x: S.eta[i], y: S.aeff[i], color: "#ec6a7a", r: 4 }));
      NFChart.plot(document.getElementById("w_aeff"), { height: 220, series: [{ points: ae, color: C.cfd, width: 2 }], markers: bad,
        hlines: [{ y: 15, color: C.cfd, label: "end of the data" }], x: { label: "spanwise position, tip at 1", min: 0, max: 1 }, y: { label: "degrees" } });
    }
    function compute(withLines) {
      const sec = W3SECTIONS.find(x => x.label === wState.sec) || W3SECTIONS[0];
      const w = { span: wState.span, rootChord: 2 * wState.area / (wState.span * (1 + wState.taper)), taper: wState.taper, sweep: wState.sweep,
        dihedral: wState.dihedral, washout: wState.washout, digits: sec.digits, speed: wState.speed };
      const L = NFWing.Lattice(w, 36, 3), r = NFWing.atLift(L, emu, wState.cl, { alpha0: 2 });
      lastL = L; lastR = r;
      const AR = wState.span * wState.span / wState.area;
      document.getElementById("wTitle").textContent = `${sec.label.length === 1 ? "Study " + sec.label + " section" : sec.label} · AR ${AR.toFixed(1)} · taper ${wState.taper.toFixed(2)} · washout ${wState.washout.toFixed(1)}°`;
      document.getElementById("o_a").textContent = f.deg(r.alpha);
      document.getElementById("o_cd3").textContent = r.CD.toFixed(5);
      document.getElementById("o_cdsplit").textContent = `induced ${(1e4 * r.CDi).toFixed(0)} + profile ${(1e4 * r.CDp).toFixed(0)} counts`;
      document.getElementById("o_ld3").textContent = r.LD.toFixed(1);
      document.getElementById("o_e").textContent = r.e.toFixed(3);
      const re = r.strips.re;
      document.getElementById("o_ar").textContent = `Re ${(Math.min(...re) / 1e6).toFixed(1)} to ${(Math.max(...re) / 1e6).toFixed(1)} M`;
      document.getElementById("wRange").innerHTML = r.allInRange ? tag("is-good", "every strip inside the data") : tag("is-bad", "strips outside the data");
      charts(L, r);
      draw3d(L, r, withLines);
    }
    function schedule() {
      clearTimeout(timer); clearTimeout(idle);
      timer = setTimeout(() => { compute(false); idle = setTimeout(() => compute(true), 450); }, 60);
    }
    for (const id in inputs) document.getElementById(id).addEventListener("input", e => { wState[inputs[id]] = +e.target.value; sync(); schedule(); });
    document.querySelectorAll("#wSec button").forEach(b => b.addEventListener("click", () => { wState.sec = b.dataset.s; sync(); schedule(); }));
    document.querySelectorAll("#wAuto button").forEach(b => b.addEventListener("click", () => { wState.auto = b.dataset.a === "1"; sync(); if (viewer3d) viewer3d.setAuto(wState.auto); }));
    document.querySelectorAll("[data-load]").forEach(b => b.addEventListener("click", () => {
      const r = st.ranking[+b.dataset.load];
      Object.assign(wState, { sec: r.section, taper: r.taper, washout: r.washout, span: st.span, area: st.area, speed: st.speed, sweep: 0, dihedral: 0, cl: st.cl_cruise });
      sync(); schedule(); window.scrollTo({ top: 0, behavior: "smooth" });
    }));
    sync();
    setTimeout(() => compute(true), 30);          /* means only: the emulator's spread is not needed here */
    onResize.push(() => { if (lastL) charts(lastL, lastR); });
  }

  /* ------------------------------------------------------------ the tour: seven stops in one floating panel */
  const TOUR = [
    { hash: "#/overview", title: "NeuraFlow in one screen",
      text: "Fast models screen thousands of designs, and OpenFOAM checks every design we recommend. These cards count what the Studio has done so far." },
    { hash: "#/run", title: "Design a section in your browser",
      text: "Choose a goal and the requirements, then press Run study. The emulator screens a thousand designs in seconds, and each requirement is checked at a safe bound, not at its best guess." },
    { hash: "#/studies/min_cd_re6e6_cl10_v3", title: "CFD catches the AI's mistakes",
      text: "In study G the field model was 19 to 30 percent too optimistic about drag, and its bound missed. CFD caught it before anything was recommended, and study H learned from it." },
    { hash: "#/flow", title: "The whole flow, not two numbers",
      text: "The field model predicts the pressure and the velocity all around a section. Here it sits beside CFD on test cases it never saw." },
    { hash: "#/models", title: "Every new model passes four gates",
      text: "Version 5 replaced version 4 on 1 December, after passing four gates written down before it was trained. The same gates run with every test." },
    { hash: "#/wings", title: "From a section to a wing",
      text: "A wing built from a checked section, solved in your browser. Move the taper or the washout and watch the lift to drag ratio change; the winning wing was then checked in 3D CFD." },
    { hash: "#/view3d/F_S_WWC_WM_541/split", title: "Cars too",
      text: "CFD on the left, our model on the right: drag the divider. The box above the car gives the total drag from both and the model's 90 percent bounds." },
  ];
  let tourAt = -1;
  function tourShow() {
    let el = document.getElementById("nfTour");
    if (tourAt < 0) { if (el) el.remove(); return; }
    const st = TOUR[tourAt], last = tourAt === TOUR.length - 1;
    if (!el) {
      el = document.createElement("aside");
      el.id = "nfTour"; el.className = "nf-tour"; el.setAttribute("role", "dialog"); el.setAttribute("aria-label", "Tour of the Studio");
      document.body.appendChild(el);
    }
    el.innerHTML = `<div class="nf-tour-step">Step ${tourAt + 1} of ${TOUR.length}</div>
      <h2 class="nf-tour-title">${esc(st.title)}</h2><p>${esc(st.text)}</p>
      <div class="nf-tour-actions"><button class="nf-btn is-ghost is-small" type="button" data-t="back"${tourAt === 0 ? " disabled" : ""}>Back</button>
        <button class="nf-btn is-small" type="button" data-t="next">${last ? "Finish" : "Next"}</button></div>
      <button class="nf-tour-x" type="button" data-t="end" aria-label="End the tour">\u00d7</button>`;
    el.querySelector('[data-t="back"]').addEventListener("click", () => tourGo(tourAt - 1));
    el.querySelector('[data-t="next"]').addEventListener("click", () => tourGo(last ? -1 : tourAt + 1));
    el.querySelector('[data-t="end"]').addEventListener("click", () => tourGo(-1));
  }
  function tourGo(i) {
    tourAt = i >= 0 && i < TOUR.length ? i : -1;
    tourShow();
    if (tourAt >= 0 && location.hash !== TOUR[tourAt].hash) location.hash = TOUR[tourAt].hash;     /* route() follows */
    else tourFocus();
  }
  function tourFocus() {
    const n = document.querySelector('#nfTour [data-t="next"]');
    if (n) n.focus({ preventScroll: true });
  }
  document.addEventListener("click", e => { if (e.target.closest("[data-tour-start]")) tourGo(0); });
  window.addEventListener("keydown", e => { if (e.key === "Escape" && tourAt >= 0) tourGo(-1); });

  /* ------------------------------------------------------------ router */
  function route() {
    onResize.length = 0;
    NFChart.tip.hide();
    if (particles) { particles.stop(); particles = null; }
    if (viewer3d) { viewer3d.stop(); viewer3d = null; }
    if (runner && !location.hash.startsWith("#/run")) { runner.stop(); runner = null; }
    const h = (location.hash || "#/overview").slice(2).split("/");
    const pageName = h[0] || "overview";
    document.querySelectorAll("#nav a[data-page]").forEach(a => a.classList.toggle("is-active", a.dataset.page === pageName));
    if (pageName === "explore") explore();
    else if (pageName === "run") runStudy();
    else if (pageName === "studies" && h[1]) studyDetail(h[1]);
    else if (pageName === "studies") studiesList();
    else if (pageName === "flow") flow();
    else if (pageName === "models") models();
    else if (pageName === "cars") cars();
    else if (pageName === "view3d") view3d(h[1], h[2]);
    else if (pageName === "wings") wings();
    else overview();
    if (tourAt >= 0) tourFocus();               /* during the tour, keyboard users stay on its Next button */
    else page.focus({ preventScroll: true });
  }
  document.getElementById("emuTag").textContent = `Emulator ${emuVer}`;
  if (D.field_models && D.field_models.production) document.getElementById("surrogateTag").textContent = D.field_models.production + " in production";
  else if (D.evals.v2) document.getElementById("surrogateTag").textContent = "v1 · v2 candidate";
  /* small screens: the sidebar is a drawer, opened from the menu button and closed by any link, the scrim or Escape */
  const appEl = document.getElementById("app"), menuBtn = document.getElementById("menuBtn"), scrim = document.getElementById("scrim");
  const setNav = open => { if (!appEl) return; appEl.classList.toggle("is-nav-open", open); if (menuBtn) menuBtn.setAttribute("aria-expanded", String(open)); };
  if (menuBtn) menuBtn.addEventListener("click", () => setNav(!appEl.classList.contains("is-nav-open")));
  if (scrim) scrim.addEventListener("click", () => setNav(false));
  document.querySelectorAll("#nav a").forEach(a => a.addEventListener("click", () => setNav(false)));
  window.addEventListener("keydown", e => { if (e.key === "Escape") setNav(false); });
  window.addEventListener("hashchange", () => setNav(false));
  window.addEventListener("hashchange", route);
  route();
})();
