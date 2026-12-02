// Render an SVG figure to PNG and vector PDF with headless Chrome over the DevTools protocol
// (Node 22, nothing to install). The page size is read from the SVG's width and height.
//
//   node 7_Code/app/render_svg.mjs --svg=<file.svg> [--png=<out.png>] [--pdf=<out.pdf>] [--scale=2]

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const CHROME = process.env.CHROME || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const A = Object.fromEntries(process.argv.slice(2).map(a => { const [k, ...v] = a.replace(/^--/, "").split("="); return [k, v.join("=")]; }));
if (!A.svg) { console.error("usage: --svg=<file.svg> [--png=out.png] [--pdf=out.pdf] [--scale=2]"); process.exit(2); }
const svgText = fs.readFileSync(A.svg, "utf8");
const W = +(svgText.match(/width="(\d+)"/) || [0, 1600])[1], H = +(svgText.match(/height="(\d+)"/) || [0, 900])[1];
const SCALE = +(A.scale || 2), PORT = +(A.port || 9335);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const ud = fs.mkdtempSync(path.join(os.tmpdir(), "nfsvg-"));
const proc = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${ud}`,
  "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", "about:blank"], { stdio: "ignore" });
let ws;
try {
  let url;
  for (let i = 0; i < 80 && !url; i++) {
    try { url = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find(t => t.type === "page")?.webSocketDebuggerUrl; }
    catch { /* not up yet */ }
    if (!url) await sleep(250);
  }
  if (!url) throw new Error("Chrome did not start");
  ws = new WebSocket(url);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0; const pending = new Map();
  ws.onmessage = ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  // wrap the SVG in a page with no margins so both the screenshot and the PDF are exactly the figure
  const html = `<!doctype html><html><head><style>@page{size:${W}px ${H}px;margin:0}html,body{margin:0;padding:0;background:#fff}
    img{display:block;width:${W}px;height:${H}px}</style></head><body><img src="${pathToFileURL(path.resolve(A.svg)).href}"></body></html>`;
  const page = path.join(ud, "page.html");
  fs.writeFileSync(page, html);
  await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: SCALE, mobile: false });
  await send("Page.enable");
  await send("Page.navigate", { url: pathToFileURL(page).href });
  await sleep(2500);
  if (A.png) {
    const shot = await send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: W, height: H, scale: 1 } });
    fs.writeFileSync(A.png, Buffer.from(shot.result.data, "base64"));
    console.log("wrote", A.png, `${W * SCALE}x${H * SCALE}`);
  }
  if (A.pdf) {
    const pdf = await send("Page.printToPDF", { printBackground: true, preferCSSPageSize: true, marginTop: 0, marginBottom: 0,
      marginLeft: 0, marginRight: 0, paperWidth: W / 96, paperHeight: H / 96 });
    fs.writeFileSync(A.pdf, Buffer.from(pdf.result.data, "base64"));
    console.log("wrote", A.pdf);
  }
} finally {
  try { ws && ws.close(); } catch { /* closing anyway */ }
  proc.kill();
}
