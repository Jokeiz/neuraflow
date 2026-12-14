// Open every page of the site in headless Chrome, wait in real time, and record a screenshot, the console errors and
// warnings, uncaught exceptions and failed requests of each. For checking the UI before and after a change.
//
//   node 7_Code/tools/audit_pages.mjs --base=http://127.0.0.1:8099 --out=<folder> [--w=1440] [--h=900] [--tag=desktop]
//        [--pages=name:/path,name:/path@click=<selector>[&&<selector>]] [--wait=ms before] [--after=ms per click]
//
// Writes <out>/<tag>_<page>.png and <out>/<tag>_report.json. Node 22, nothing to install.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const A = Object.fromEntries(process.argv.slice(2).map(a => { const [k, ...v] = a.replace(/^--/, "").split("="); return [k, v.join("=")]; }));
const BASE = (A.base || "http://127.0.0.1:8099").replace(/\/$/, "");
const OUT = A.out || "audit";
const W = +(A.w || 1440), H = +(A.h || 900), TAG = A.tag || `${W}x${H}`, PORT = +(A.port || 9377);
const MOBILE = W < 700;
const PAGES = (A.pages ? A.pages.split(",") : [
  "lab:/", "bench:/benchmark.html",
  "overview:/studio/#/overview", "explore:/studio/#/explore", "studies:/studio/#/studies",
  "studyG:/studio/#/studies/min_cd_re6e6_cl10_v3", "studyI:/studio/#/studies/minCd_Re4e6_t12_cl055_emulator",
  "run:/studio/#/run/auto", "flow:/studio/#/flow", "models:/studio/#/models", "cars:/studio/#/cars",
  "view3d:/studio/#/view3d/F_S_WWC_WM_541/split", "wings:/studio/#/wings",
]).map(s => { const i = s.indexOf(":"); const [u, click] = s.slice(i + 1).split("@click=");
  return { name: s.slice(0, i), url: BASE + u, click }; });
const sleep = ms => new Promise(r => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });

class CDP {
  constructor(url) {
    this.id = 0; this.pending = new Map(); this.handlers = {};
    this.ws = new WebSocket(url);
    this.ready = new Promise((res, rej) => { this.ws.onopen = res; this.ws.onerror = rej; });
    this.ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.id && this.pending.has(m.id)) {
        const { res, rej } = this.pending.get(m.id); this.pending.delete(m.id);
        m.error ? rej(new Error(m.error.message)) : res(m.result);
      } else if (m.method && this.handlers[m.method]) this.handlers[m.method](m.params);
    };
  }
  send(method, params = {}) { const id = ++this.id; this.ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => this.pending.set(id, { res, rej })); }
  on(method, fn) { this.handlers[method] = fn; }
}

const ud = fs.mkdtempSync(path.join(os.tmpdir(), "nfaudit-"));
const proc = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${ud}`, `--window-size=${W},${H}`,
  "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", "--enable-features=Vulkan",
  "--use-angle=d3d11", "about:blank"], { stdio: "ignore" });
let wsUrl;
for (let i = 0; i < 80 && !wsUrl; i++) {
  try { wsUrl = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find(t => t.type === "page")?.webSocketDebuggerUrl; }
  catch { /* not up yet */ }
  if (!wsUrl) await sleep(250);
}
const cdp = new CDP(wsUrl);
await cdp.ready;
let log = [];
cdp.on("Runtime.consoleAPICalled", p => { if (["error", "warning", "assert"].includes(p.type)) log.push({ kind: "console." + p.type, text: p.args.map(a => a.value ?? a.description ?? "").join(" ").slice(0, 400) }); });
cdp.on("Runtime.exceptionThrown", p => log.push({ kind: "exception", text: (p.exceptionDetails.exception?.description || p.exceptionDetails.text || "").slice(0, 500) }));
cdp.on("Log.entryAdded", p => { if (p.entry.level === "error" || p.entry.level === "warning") log.push({ kind: "log." + p.entry.level, text: (p.entry.text + " " + (p.entry.url || "")).slice(0, 400) }); });
cdp.on("Network.loadingFailed", p => { if (!p.canceled) log.push({ kind: "net.failed", text: `${p.errorText} ${p.requestId}` }); });
const reqUrl = {};
cdp.on("Network.requestWillBeSent", p => { reqUrl[p.requestId] = p.request.url; });
cdp.on("Network.responseReceived", p => { if (p.response.status >= 400) log.push({ kind: "net." + p.response.status, text: p.response.url }); });
for (const d of ["Page", "Runtime", "Log", "Network"]) await cdp.send(`${d}.enable`);
await cdp.send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: MOBILE });
if (MOBILE) await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });

const report = [];
for (const p of PAGES) {
  log = [];
  await cdp.send("Page.navigate", { url: p.url });
  await sleep(+(A.wait || 7000));
  if (p.click) {   // a page state after one click or a chain (a&&b), such as the menu drawer opened; --after=ms per click
    for (const step of p.click.split("&&")) {      // a step may carry its own wait: <selector>~<ms>
      const [sel, ms] = step.split("~");
      await cdp.send("Runtime.evaluate", { expression: `document.querySelector(${JSON.stringify(sel)})?.click()` });
      await sleep(ms ? +ms : +(A.after || 900));
    }
  }
  const metrics = await cdp.send("Runtime.evaluate", { returnByValue: true, expression: `(() => {
    const d = document.documentElement, b = document.body;
    const wide = [...document.querySelectorAll('body *')].filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.right > innerWidth + 2; })
      .slice(0, 8).map(e => (e.id ? '#' + e.id : e.tagName.toLowerCase() + (e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : '')) + ' ' + Math.round(e.getBoundingClientRect().right));
    const tiny = [...document.querySelectorAll('body *')].filter(e => e.childNodes.length && [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim().length > 2))
      .map(e => parseFloat(getComputedStyle(e).fontSize)).filter(s => s < 11).length;
    const tinyWhere = [...document.querySelectorAll('body *')].filter(e => e.childNodes.length && [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim().length > 2))
      .filter(e => parseFloat(getComputedStyle(e).fontSize) < 11).slice(0, 6)
      .map(e => e.tagName.toLowerCase() + (e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : '') + ' ' + getComputedStyle(e).fontSize + ' "' + e.textContent.trim().slice(0, 30) + '"');
    return { title: document.title, scrollW: d.scrollWidth, scrollH: d.scrollHeight, overflowX: d.scrollWidth > innerWidth + 2, wide, tinyTextNodes: tiny, tinyWhere };
  })()` });
  const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
  fs.writeFileSync(path.join(OUT, `${TAG}_${p.name}.png`), Buffer.from(shot.data, "base64"));
  report.push({ page: p.name, url: p.url, ...metrics.result.value, issues: log });
  console.log(p.name, "issues:", log.length, "| overflowX:", metrics.result.value.overflowX, "| tiny text:", metrics.result.value.tinyTextNodes);
}
fs.writeFileSync(path.join(OUT, `${TAG}_report.json`), JSON.stringify(report, null, 1));
proc.kill();
process.exit(0);
