// Open the live lab in headless Chrome, enter it, and run each equation in the A | B view for a while; report which
// network files loaded, their grid and number of input channels, whether the page fell back to the analytic
// operator, and every console error. For checking a new network file before it is published.
//
//   node 7_Code/tools/check_lab_networks.mjs [--base=http://127.0.0.1:8099] [--out=<report.json>]
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const A = Object.fromEntries(process.argv.slice(2).map(a => { const [k, ...v] = a.replace(/^--/, "").split("="); return [k, v.join("=")]; }));
const BASE = (A.base || "http://127.0.0.1:8099").replace(/\/$/, ""), PORT = +(A.port || 9395);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const ud = fs.mkdtempSync(path.join(os.tmpdir(), "nflab-"));
const proc = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${ud}`, "--window-size=1440,900",
  "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=d3d11",
  "about:blank"], { stdio: "ignore" });
let wsUrl;
for (let i = 0; i < 80 && !wsUrl; i++) {
  try { wsUrl = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find(t => t.type === "page")?.webSocketDebuggerUrl; }
  catch { /* not up yet */ }
  if (!wsUrl) await sleep(250);
}
const ws = new WebSocket(wsUrl);
await new Promise(r => { ws.onopen = r; });
let id = 0; const pending = new Map(); const logs = [];
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
  else if (m.method === "Runtime.consoleAPICalled") logs.push({ type: m.params.type, text: m.params.args.map(a => a.value ?? a.description ?? "").join(" ").slice(0, 300) });
  else if (m.method === "Runtime.exceptionThrown") logs.push({ type: "exception", text: (m.params.exceptionDetails.exception?.description || "").slice(0, 300) });
};
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const js = async expr => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  return r.exceptionDetails ? { exception: (r.exceptionDetails.exception?.description || r.exceptionDetails.text || '').slice(0, 300) } : r.result?.value; };
await send("Runtime.enable"); await send("Page.enable");
await send("Page.navigate", { url: BASE + "/" });
await sleep(6000);
await js(`document.querySelector('#closeAbstract')?.click()`);
// entering the lab starts a short tour through the three equations; wait for it to end so it does not switch the
// equation while one is being measured (it logs "[lab] tour finished"; 25 s at most)
for (let t = 0; t < 50 && !logs.some(l => /tour finished/.test(l.text)); t++) await sleep(500);
await sleep(500);
const report = { url: BASE, equations: {} };
for (const eq of ["heat", "wave", "ns"]) {
  await js(`document.querySelector('#eqPicker button[data-eq="${eq}"]')?.click()`);
  await sleep(800);
  await js(`document.querySelector('#modePicker button[data-mode="split"]')?.click()`);
  await sleep(7000);
  report.equations[eq] = await js(`(() => {
    const App = window.NFLab;
    if (!App) return { error: 'window.NFLab not found' };
    const m = (App.fnoMeta && App.fnoMeta['${eq}']) || null;
    return { network: m ? { file: m.file, N: m.N, channels: m.C || 1, input: m.in, output: m.out } : null,
             fluidNetwork: '${eq}' === 'ns' ? !!App.fluidSession : undefined,
             useTrainedFNO: App.useTrainedFNO, lastErr: App.lastErr, lastSurrMs: App.lastSurrMs, mode: App.mode, eq: App.eq };
  })()`);
}
report.console = logs.filter(l => l.type !== "log" || /FNO|fluid|network|model/i.test(l.text));
console.log(JSON.stringify(report, null, 1));
if (A.out) fs.writeFileSync(A.out, JSON.stringify(report, null, 1));
proc.kill();
process.exit(0);
