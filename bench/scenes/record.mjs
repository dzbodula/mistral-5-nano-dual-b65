#!/usr/bin/env node
// Opens pages in Chrome and films them, frame by frame, on a clock the recorder sets: a slow page is filmed as smoothly as a fast one.
//
//     node record.mjs --out frames --seconds 12 --fps 20 --size 640x400 scenes/v8/mistral-1.html ...
//
// For every page: OUT/<scene>-<name>.json with its errors, whether the picture changes, and how fast it runs by itself; and one PNG per frame.
// Needs Node 22 or newer and Chrome (CHROME=/path/to/chrome). A page may load three.js from jsdelivr and nothing else.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (name, other) => { const i = args.indexOf("--" + name); return i < 0 ? other : args.splice(i, 2)[1]; };
const out = opt("out", "frames"), seconds = +opt("seconds", 12), fps = +opt("fps", 20), skip = +opt("skip", 2), jobs = +opt("jobs", 3);
const [w, h] = opt("size", "640x400").split("x").map(Number);
const chrome = process.env.CHROME || "google-chrome";
const ALLOWED = "https://cdn.jsdelivr.net/npm/three@0.187.0/";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Runs before the page's own code: time stands still until the recorder moves it on.
const CLOCK = `(() => {
  let now = 0, id = 0; const waiting = new Map(), timers = new Map(), start = 1.8e12;
  const RealDate = Date;
  performance.now = () => now;
  window.Date = class extends RealDate { constructor(...a) { a.length ? super(...a) : super(start + now); } static now() { return start + now; } };
  window.requestAnimationFrame = (f) => { waiting.set(++id, f); return id; };
  window.cancelAnimationFrame = (i) => waiting.delete(i);
  window.setTimeout = (f, ms = 0, ...a) => { timers.set(++id, { at: now + (+ms || 0), f, a }); return id; };
  window.setInterval = (f, ms = 0, ...a) => { timers.set(++id, { at: now + Math.max(1, +ms || 0), every: Math.max(1, +ms || 0), f, a }); return id; };
  window.clearTimeout = window.clearInterval = (i) => timers.delete(i);
  window.__step = (ms) => {
    now += ms;
    for (const [i, t] of [...timers]) while (timers.has(i) && t.at <= now) {
      if (t.every) t.at += t.every; else timers.delete(i);
      if (typeof t.f === "function") try { t.f(...t.a); } catch (e) { reportError(e); }
    }
    const due = [...waiting.values()]; waiting.clear();
    for (const f of due) try { f(now); } catch (e) { reportError(e); }
    return due.length;
  };
})();`;

class Tab {
  constructor(ws) {
    this.ws = ws; this.n = 0; this.calls = new Map(); this.on = () => {};
    ws.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.id) { const c = this.calls.get(d.id); this.calls.delete(d.id); d.error ? c.no(new Error(d.error.message)) : c.ok(d.result); } else this.on(d.method, d.params);
    };
  }
  send(method, params = {}, limit = 60000) {
    return new Promise((ok, no) => {
      const id = ++this.n, t = setTimeout(() => { this.calls.delete(id); no(new Error(method + " took too long")); }, limit);
      this.calls.set(id, { ok: (r) => { clearTimeout(t); ok(r); }, no: (e) => { clearTimeout(t); no(e); } });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
}

async function open(port, url, clock) {
  const info = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  const ws = new WebSocket(info.webSocketDebuggerUrl);
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  const tab = new Tab(ws), errors = [], blocked = [];
  let loaded; const ready = new Promise((r) => (loaded = r));
  tab.on = (method, p) => {
    if (method === "Page.loadEventFired") loaded();
    if (method === "Runtime.exceptionThrown") errors.push((p.exceptionDetails.exception?.description || p.exceptionDetails.text).split("\n")[0]);
    if (method === "Runtime.consoleAPICalled" && p.type === "error") errors.push("console: " + p.args.map((a) => a.value ?? a.description ?? "").join(" ").split("\n")[0].slice(0, 300));
    if (method === "Fetch.requestPaused") {
      const u = p.request.url, fine = u.startsWith("file:") ? u === url : u.startsWith(ALLOWED) || /^(data|blob):/.test(u);
      if (!fine && !u.endsWith("/favicon.ico")) blocked.push(u);
      tab.send(fine ? "Fetch.continueRequest" : "Fetch.failRequest", { requestId: p.requestId, ...(fine ? {} : { errorReason: "BlockedByClient" }) }).catch(() => {});
    }
  };
  await tab.send("Page.enable"); await tab.send("Runtime.enable");
  await tab.send("Fetch.enable", { patterns: [{ urlPattern: "*" }] });
  await tab.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  if (clock) await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: CLOCK });
  await tab.send("Page.navigate", { url });
  await Promise.race([ready, sleep(30000)]);
  await sleep(1500);
  return { tab, errors, blocked, close: async () => { ws.close(); await fetch(`http://127.0.0.1:${port}/json/close/${info.id}`).catch(() => {}); } };
}

const evaluate = async (tab, expression, limit) => (await tab.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, limit)).result.value;
const shot = async (tab) => Buffer.from((await tab.send("Page.captureScreenshot", { format: "png" })).data, "base64");

mkdirSync(out, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), "scenes-"));
const browser = spawn(chrome, ["--headless=new", "--remote-debugging-port=0", "--user-data-dir=" + profile, "--no-first-run", "--mute-audio", "--hide-scrollbars",
  "--enable-gpu", "--ignore-gpu-blocklist", "--js-flags=--max-old-space-size=2048", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const port = await new Promise((ok, no) => {
  let text = ""; setTimeout(() => no(new Error("Chrome did not start: " + text)), 20000).unref();
  browser.stderr.on("data", (d) => { text += d; const m = text.match(/ws:\/\/127\.0\.0\.1:(\d+)/); if (m) ok(+m[1]); });
});
try {
  const pages = args.map((file) => ({ url: pathToFileURL(resolve(file)).href, label: basename(dirname(resolve(file))) + "-" + basename(file, ".html"), row: {} }));
  // first as a visitor sees it, one page at a time: real time, errors, frames per second
  for (const { url, label, row } of pages) {
    row.page = label;
    try {
      const a = await open(port, url, false);
      row.fps = await evaluate(a.tab, `new Promise(r => { let n = 0, t0; const f = t => { t0 ??= t; n++; t - t0 > 3000 ? r(Math.round((n - 1) / (t - t0) * 1000)) : requestAnimationFrame(f); }; requestAnimationFrame(f); })`, 40000).catch(() => 0);
      row.canvas = await evaluate(a.tab, `document.querySelectorAll("canvas").length`).catch(() => 0);
      row.gpu = await evaluate(a.tab, `(() => { const g = document.createElement("canvas").getContext("webgl2"), e = g?.getExtension("WEBGL_debug_renderer_info"); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : ""; })()`).catch(() => "");
      row.errors = [...new Set(a.errors)].slice(0, 8); row.error_count = a.errors.length; row.blocked = [...new Set(a.blocked)];
      await a.close();
    } catch (e) { row.failed = String(e.message || e); }
  }
  // then frame by frame, a few pages at once: their clock doesn't care how long a frame takes
  const film = async ({ url, label, row }) => {
    try {
      const b = await open(port, url, true), dir = join(out, label), seen = new Set(), step = 1000 / fps, sub = Math.max(1, Math.round(60 / fps));
      rmSync(dir, { recursive: true, force: true }); mkdirSync(dir, { recursive: true });
      const steps = (n, ms) => evaluate(b.tab, `(async () => { for (let i = 0; i < ${n}; i++) { __step(${ms}); await 0; } })()`, 120000);
      for (let i = 0; i < skip; i++) await steps(60, 1000 / 60);
      for (let i = 0; i < seconds * fps; i++) {
        await steps(sub, step / sub);
        const png = await shot(b.tab);
        seen.add(createHash("md5").update(png).digest("hex"));
        writeFileSync(join(dir, String(i).padStart(4, "0") + ".png"), png);
      }
      row.frames = Math.ceil(seconds * fps); row.different_frames = seen.size;
      await b.close();
    } catch (e) { row.failed = String(e.message || e); }
    writeFileSync(join(out, label + ".json"), JSON.stringify(row, null, 1));
    console.log(JSON.stringify(row));
  };
  const queue = [...pages];
  await Promise.all(Array.from({ length: jobs }, async () => { while (queue.length) await film(queue.shift()); }));
} finally { browser.kill(); await sleep(800); try { rmSync(profile, { recursive: true, force: true }); } catch {} }
process.exit(0);
