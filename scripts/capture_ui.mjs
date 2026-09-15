// 用 CDP 打开看板、等待 N 秒、抓图并取回页面内诊断信息。
// SSE 长连接会让 --virtual-time-budget 永远等不到"空闲"，所以必须走 CDP。
//
//   node scripts/capture_ui.mjs <url> <out.png> [waitSeconds] [port]
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const url = process.argv[2];
const out = process.argv[3] || 'shot.png';
const waitS = Number(process.argv[4] || 12);
const port = Number(process.argv[5] || 9333);
if (!url) { console.error('用法: node capture_ui.mjs <url> <out.png> [waitS] [port]'); process.exit(2); }

const CHROME = process.env.CHROME_BIN
  || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const profile = mkdtempSync(join(tmpdir(), 'cdp-'));

const chrome = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--hide-scrollbars', '--window-size=1920,1080', '--force-device-scale-factor=1',
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  'about:blank',
], { stdio: 'inherit' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function findTarget() {
  for (let i = 0; i < 60; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page && page.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch { /* 还没起来 */ }
    await sleep(250);
  }
  throw new Error('CDP 目标未就绪');
}

let id = 0;
function makeClient(ws) {
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
    }
  });
  return (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
    setTimeout(() => { if (pending.has(mid)) { pending.delete(mid); reject(new Error(method + ' 超时')); } }, 60000);
  });
}

try {
  const wsUrl = await findTarget();
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  const send = makeClient(ws);

  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',
    { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });

  const loads = [];
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.method === 'Page.loadEventFired') loads.push(Date.now());
  });

  await send('Page.navigate', { url });
  // 等页面加载 + SSE 推送若干帧
  await sleep(waitS * 1000);

  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  writeFileSync(out, Buffer.from(shot.data, 'base64'));

  const probe = await send('Runtime.evaluate', {
    returnByValue: true,
    expression: `(() => {
      const S = window.__dashboard || null;
      const q = (id) => { const e = document.getElementById(id); return e ? (e.textContent || '').trim().slice(0, 90) : null; };
      return {
        readyState: document.readyState,
        tiles: {
          clock: q('clock'), frame: q('chip-frame'), rule: q('chip-rule'),
          contig: q('chip-contig'), pulse: q('pulse'),
        },
        risk: q('risk-name'),
        verdict: q('verdict'),
        liveInfo: (document.getElementById('live-info') || {}).textContent?.trim().slice(0, 220) || null,
        liveInfoVisible: !(document.getElementById('live-info') || {}).hidden,
        runways: document.querySelectorAll('#runways .runway').length,
        attrs: document.querySelectorAll('#attribution .attr').length,
        timelineNodes: document.querySelectorAll('#timeline circle').length,
        seriesSvgs: document.querySelectorAll('#series svg').length,
        footer: q('footer'),
        mode: S ? S.mode : 'n/a',
        rateSelect: (document.getElementById('live-rate') || {}).value || null,
        rateSelectLabel: (() => {
          const s = document.getElementById('live-rate');
          return s && s.selectedOptions[0] ? s.selectedOptions[0].textContent.trim() : null;
        })(),
        feedRate: S && S.feed ? S.feed.rate_s : null,
        liveSnaps: S ? S.liveSnaps.length : 'n/a',
        pos: S ? S.pos : null,
        framesLen: S ? S.frames.length : null,
        frameIdxAtPos: S && S.frames.length ? S.frames[S.pos].index : null,
        idx148present: S ? S.frames.findIndex((f) => f.index === 148) : null,
        idxListHead: S ? S.frames.slice(0, 5).map((f) => f.index) : null,
        snapTs: S && S.snap ? S.snap.frame.timestamp : null,
        snapGap: S && S.snap && S.snap.stream ? S.snap.stream.gap_min : null,
        snapBuf: S && S.snap && S.snap.stream ? (S.snap.stream.buffered + '/' + S.snap.stream.seq_len) : null,
        bodyText: document.body.innerText.slice(0, 200).replace(/\\s+/g, ' '),
      };
    })()`,
  });

  console.log(JSON.stringify({ out, waitS, loads: loads.length, probe: probe.result.value }, null, 2));
  ws.close();
} catch (err) {
  console.error('抓图失败:', err.message);
  process.exitCode = 1;
} finally {
  chrome.kill();
}
