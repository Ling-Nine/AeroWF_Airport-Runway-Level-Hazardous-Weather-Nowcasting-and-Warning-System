/* 跑道级危险天气临近预警终端 —— 前端主逻辑
 *
 * 设计基线：docs/UI设计.md
 * 数据来源：/api/meta · /api/frames · /api/snapshot · /api/latency
 *
 * 三条铁律：
 *   1. 界面不出现任何写死的数字 —— 拔掉后端就空，接上就有值。
 *   2. 每个派生数字都带 source（模型/物理/规则/常量），渲染时统一挂 tooltip。
 *   3. 稀疏采样显式标注（斜纹 + 间隔分钟数），绝不伪装成连续序列。
 */
'use strict';

// ------------------------------------------------------------------ 状态

const S = {
  meta: null,
  mode: 'replay',        // 'replay' | 'live'
  icao: null,
  frames: [],            // 采样帧列表（稀疏）
  pos: 0,                // 当前帧在 frames 中的位置
  snap: null,
  snapCache: new Map(),  // index -> snapshot
  selectedRunway: null,  // null | runway index
  playing: false,
  speed: 1,
  timer: null,
  bookmarks: [],         // danger_bookmark 为真的 pos
  latency: null,
  // ---- 实时流 ----
  es: null,              // EventSource
  liveSnaps: [],         // 最近若干帧的流历史（画事件条）
  feed: null,            // /api/live/status 的内容
  lastLevel: null,       // 上一帧模型等级（判断跳变闪烁）
};

// ------------------------------------------------------------------ 工具

const $ = (id) => document.getElementById(id);
const SVGNS = 'http://www.w3.org/2000/svg';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function num(v, nd = 1, dash = '—') {
  return (v === null || v === undefined || Number.isNaN(v)) ? dash : Number(v).toFixed(nd);
}
function levelColor(level) {
  return (S.meta && S.meta.level_hex[String(level)]) || '#8B98A5';
}
function levelIcon(level) {
  return (S.meta && S.meta.level_icon[String(level)]) || '?';
}
/** 图表绘制宽度。
 *
 * **必须量当前容器，不能复用上一张 svg 的 viewBox 宽度。** 早期实现优先取已有 svg 的
 * viewBox，于是从第二次重绘起一直在沿用上一轮的量度；一旦容器变宽（进入实时模式会多出
 * 状态栏、抽屉开合、窗口缩放），svg 按 `width:100%` 拉到新宽度而 viewBox 还是旧的，
 * 图形与文字就被水平拉长 —— 实测实时模式下 viewBox 932 对渲染宽 1878，正好拉长 2 倍。
 *
 * 返回 0 说明容器尚未完成布局，调用方应跳过本次绘制。
 */
function chartWidth(el) {
  return el ? el.clientWidth : 0;
}

/** 画图的最小宽度门槛：低于它说明还没布局好，跳过比画歪更好（下一帧会再画）。 */
const MIN_CHART_W = 40;

function toast(msg, ms = 1600) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.hidden = true; }, ms);
}

/** 溯源 tooltip：任何带 data-tip 的元素悬停即显示。 */
function attachTip(el, text) { el.setAttribute('data-tip', text); }
document.addEventListener('mouseover', (e) => {
  const el = e.target.closest('[data-tip]');
  if (!el) return;
  const tp = $('tooltip');
  tp.innerHTML = el.getAttribute('data-tip');
  tp.hidden = false;
});
document.addEventListener('mousemove', (e) => {
  const tp = $('tooltip');
  if (tp.hidden) return;
  const pad = 14;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + tp.offsetWidth > innerWidth - 8) x = e.clientX - tp.offsetWidth - pad;
  if (y + tp.offsetHeight > innerHeight - 8) y = e.clientY - tp.offsetHeight - pad;
  tp.style.left = x + 'px';
  tp.style.top = y + 'px';
});
document.addEventListener('mouseout', (e) => {
  if (e.target.closest('[data-tip]')) $('tooltip').hidden = true;
});

// ------------------------------------------------------------------ API

async function api(path) {
  const r = await fetch(path);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}

// ------------------------------------------------------------------ 启动

async function boot() {
  S.meta = await api('/api/meta');

  const sel = $('airport');
  sel.innerHTML = '';
  for (const a of S.meta.airports) {
    const o = document.createElement('option');
    o.value = a; o.textContent = a;
    sel.appendChild(o);
  }
  sel.onchange = () => selectAirport(sel.value);

  $('btn-drawer').onclick = () => toggleDrawer(true);
  $('btn-drawer-close').onclick = () => toggleDrawer(false);
  $('btn-play').onclick = () => setPlaying(!S.playing);
  $('btn-speed').onclick = () => cycleSpeed();
  $('btn-bookmark').onclick = () => jumpBookmark();

  // 模式切换
  $('mode-replay').onclick = () => { if (S.mode !== 'replay') exitLive(); };
  $('mode-live').onclick = () => enterLive(S.icao);
  $('btn-live-pause').onclick = async () => {
    const st = (S.feed && S.feed.state) || 'idle';
    const j = await liveControl(st === 'feeding' ? 'pause' : 'resume');
    if (j) $('btn-live-pause').textContent = (j.state === 'feeding') ? '❚❚ 暂停' : '▶ 继续';
  };
  $('btn-live-reset').onclick = () => { S.liveSnaps = []; liveControl('reset', { from_pos: 0 }); };
  $('live-rate').onchange = (e) => setLiveRate(Number(e.target.value));

  window.addEventListener('resize', debounce(() => { renderTimeline(); renderSeries(); renderCrosswindChart(); }, 120));
  document.addEventListener('keydown', onKey);

  renderFooter();
  renderDrawer();

  // 深链：?icao=ZBAD&i=123 直接跳到某帧（录屏与验收用）
  const q = new URLSearchParams(location.search);
  const wantIcao = (q.get('icao') || '').toUpperCase();
  const start = S.meta.airports.includes(wantIcao) ? wantIcao : S.meta.airports[0];
  $('airport').value = start;

  // 默认进【实时】：进界面即开始按设定节奏运转，随时可点【回放】切回去。
  // ?mode=replay 或 ?mode=live 可覆盖。
  const wantMode = (q.get('mode') || 'live').toLowerCase();
  const mode = (wantMode === 'replay') ? 'replay' : 'live';

  // 载入帧列表即可，不必先取一次回放快照 —— 实时模式马上会被推送覆盖，
  // 少一次 /api/snapshot 往返，也让首屏更快出现内容。
  await selectAirport(start, { fetch: mode === 'replay' });

  if (mode === 'live') {
    enterLive(start);
  } else {
    const wantI = q.get('i');
    if (wantI !== null) {
      const idx = Number(wantI);
      const p = S.frames.findIndex((f) => f.index === idx);
      if (p >= 0) await show(p);
    }
  }
}

async function selectAirport(icao, opts) {
  const doFetch = !opts || opts.fetch !== false;
  if (S.playing) setPlaying(false);
  if (S.mode === 'live') {
    // 实时模式下切机场 = 让服务端换流，由推送驱动重绘，不走回放路径
    S.icao = icao;
    S.liveSnaps = [];
    S.selectedRunway = null;
    await liveControl('start', { icao });
    return;
  }
  S.icao = icao;
  S.selectedRunway = null;
  S.snapCache.clear();
  S.snap = null;

  const fr = await api(`/api/frames?icao=${icao}`);
  S.frames = fr.frames;
  S.bookmarks = S.frames.map((f, i) => (f.danger_bookmark ? i : -1)).filter((i) => i >= 0);
  $('chip-bookmarks').textContent = `⚠ 危险书签 ${S.bookmarks.length}`;
  $('chip-bookmarks').className = 'chip' + (S.bookmarks.length ? ' warn' : '');

  // 默认停在第一个危险书签（演示视频主线：直接看到危险时刻）
  S.pos = S.bookmarks.length ? Math.max(0, S.bookmarks[0] - 3) : 0;
  renderTimeline();
  if (doFetch) await show(S.pos);

  // 时延异步拉取，不阻塞首屏
  api(`/api/latency?icao=${icao}`).then((d) => { S.latency = d; renderLatency(); })
    .catch(() => { S.latency = null; renderLatency(); });
}

// ------------------------------------------------------------------ 切帧

async function show(pos) {
  if (!S.frames.length) return;
  S.pos = clamp(pos, 0, S.frames.length - 1);
  const idx = S.frames[S.pos].index;

  let snap = S.snapCache.get(idx);
  if (!snap) {
    try {
      snap = await api(`/api/snapshot?icao=${S.icao}&i=${idx}`);
    } catch (err) {
      toast('取帧失败：' + err.message);
      return;
    }
    S.snapCache.set(idx, snap);
    if (S.snapCache.size > 30) S.snapCache.delete(S.snapCache.keys().next().value);
  }
  S.snap = snap;
  renderAll(true);
}

function step(d) {
  setPlaying(false);
  show(S.pos + d);
}

function jumpBookmark() {
  if (!S.bookmarks.length) { toast('该机场没有危险帧'); return; }
  const next = S.bookmarks.find((p) => p > S.pos);
  const target = (next === undefined) ? S.bookmarks[0] : next;
  setPlaying(false);
  show(target);
  toast(`危险帧 ${S.bookmarks.indexOf(target) + 1}/${S.bookmarks.length}　${S.frames[target].timestamp}`);
}

function setPlaying(on) {
  S.playing = on;
  $('btn-play').textContent = on ? '❚❚ 暂停' : '▶ 播放';
  $('btn-play').classList.toggle('active', on);
  clearInterval(S.timer);
  if (on) {
    const ms = Math.round(600 / S.speed);
    S.timer = setInterval(() => {
      if (S.pos >= S.frames.length - 1) { setPlaying(false); return; }
      show(S.pos + 1);
    }, ms);
  }
}

function cycleSpeed() {
  S.speed = S.speed === 0.5 ? 1 : S.speed === 1 ? 2 : S.speed === 2 ? 4 : 0.5;
  $('btn-speed').textContent = S.speed.toFixed(1) + '×';
  if (S.playing) setPlaying(true);
}

function onKey(e) {
  if (e.target.tagName === 'SELECT') return;

  // 实时模式下，帧由服务端推送，键盘不做逐帧控制
  if (S.mode === 'live') {
    switch (e.key) {
      case ' ':      e.preventDefault(); $('btn-live-pause').click(); break;
      case 'r': case 'R': $('btn-live-reset').click(); break;
      case 'a': case 'A': {
        const list = S.meta.airports;
        const k = (list.indexOf(S.icao) + 1) % list.length;
        $('airport').value = list[k];
        selectAirport(list[k]);
        break;
      }
      case 'Escape': if (!$('drawer').hidden) toggleDrawer(false); break;
      case 'l': case 'L': exitLive(); break;
    }
    return;
  }

  switch (e.key) {
    case 'ArrowLeft':  e.preventDefault(); step(-1); break;
    case 'ArrowRight': e.preventDefault(); step(1); break;
    case ' ':          e.preventDefault(); setPlaying(!S.playing); break;
    case 'Home':       e.preventDefault(); setPlaying(false); show(0); break;
    case 'End':        e.preventDefault(); setPlaying(false); show(S.frames.length - 1); break;
    case 'd': case 'D': jumpBookmark(); break;
    case 'l': case 'L': enterLive(S.icao); break;
    case 'a': case 'A': {
      const list = S.meta.airports;
      const k = (list.indexOf(S.icao) + 1) % list.length;
      $('airport').value = list[k];
      selectAirport(list[k]);
      break;
    }
    case '1': S.speed = 0.5; $('btn-speed').textContent = '0.5×'; if (S.playing) setPlaying(true); break;
    case '2': S.speed = 1;   $('btn-speed').textContent = '1.0×'; if (S.playing) setPlaying(true); break;
    case '3': S.speed = 2;   $('btn-speed').textContent = '2.0×'; if (S.playing) setPlaying(true); break;
    case 'Escape':
      if (!$('drawer').hidden) toggleDrawer(false);
      else if (S.selectedRunway !== null) { S.selectedRunway = null; renderRunways(); renderAttribution(); }
      break;
  }
}

const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

// ------------------------------------------------------------------ 实时模式

/** 切到实时模式：建立 SSE 长连接，由服务端按 tick 推送真实推理结果。
 *
 * 从回放切过来时 `S.snap` 还是回放那一帧，先原样重绘一次，避免出现空白面板
 * 或"沿用旧数字"的错觉；等推送到达后自然被覆盖。
 */
function enterLive(icao) {
  if (S.mode === 'live' && S.es) return;
  setPlaying(false);
  const hadReplaySnap = !!S.snap;      // 先记下来：下面会清缓存
  S.mode = 'live';
  S.liveSnaps = [];
  S.snapCache.clear();
  S.selectedRunway = null;
  if (icao) S.icao = icao;

  $('mode-live').classList.add('active');
  $('mode-replay').classList.remove('active');
  $('live-controls').hidden = false;
  $('replay-controls').hidden = true;
  $('live-info').hidden = false;
  $('btn-bookmark').hidden = true;
  closeLive();

  // **先建流、再重绘**：重绘里任何异常都不该让推送连不上。
  // 早先顺序相反（先 renderAll 再 new EventSource），一次渲染报错就让 EventSource
  // 从未被创建，表现为"实时 → 回放 → 实时 之后画面停住"。
  const es = new EventSource('/api/live/stream');
  S.es = es;

  // 立刻按新布局重绘一帧，别让界面空着等第一条推送
  renderAll(true, hadReplaySnap);

  es.addEventListener('hello', (e) => {
    S.feed = JSON.parse(e.data);
    renderLiveInfo();
  });
  es.addEventListener('reset', (e) => {
    S.feed = JSON.parse(e.data);
    S.liveSnaps = [];
  });
  es.addEventListener('error', (e) => {
    if (e.data) toast('推送错误：' + (JSON.parse(e.data).error || '未知'));
  });
  es.addEventListener('snapshot', (e) => {
    const snap = JSON.parse(e.data);
    S.icao = snap.frame.icao;
    S.snap = snap;
    S.liveSnaps.push({
      timestamp: snap.frame.timestamp,
      model: snap.decision.model.level,
      rule: snap.decision.rule.level,
      gap: (snap.stream || {}).gap_min || 0,
      state: snap.decision.consistency.state,
    });
    if (S.liveSnaps.length > 400) S.liveSnaps.shift();
    renderAll(true);
  });
  es.onerror = () => {
    // EventSource 会自动重连；这里只提示
    const p = $('pulse');
    if (p) { p.className = 'pulse idle'; p.textContent = '○ 连接中断，重连中'; }
  };

  // 让服务端开始推（幂等）
  liveControl('start', { icao: S.icao });
}

function closeLive() {
  if (S.es) { S.es.close(); S.es = null; }
}

/** 回到历史回放模式。尽量停在与实时流当前时刻对应的那一帧，便于对照。 */
async function exitLive() {
  S.mode = 'replay';
  closeLive();
  $('mode-replay').classList.add('active');
  $('mode-live').classList.remove('active');
  $('live-controls').hidden = true;
  $('replay-controls').hidden = false;
  $('live-info').hidden = true;
  $('pulse').hidden = true;
  $('btn-bookmark').hidden = false;

  // 切回放时对齐到实时流刚推到的那个时刻。
  // 用 frame.index 而不是 timestamp 字符串：实时那条帧序号来自服务端的流位置，
  // 与回放列表的序号同源，比字符串比较可靠。
  const liveIdx = S.snap && S.snap.frame ? S.snap.frame.index : null;
  await selectAirport(S.icao, { fetch: false });

  let target = S.bookmarks.length ? Math.max(0, S.bookmarks[0] - 3) : 0;
  if (liveIdx !== null && liveIdx !== undefined) {
    const p = S.frames.findIndex((f) => f.index === liveIdx);
    if (p >= 0) target = p;
  }
  await show(target);
}

async function liveControl(action, extra) {
  try {
    const r = await fetch('/api/live/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ action }, extra || {})),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    S.feed = j;
    renderLiveInfo();
    return j;
  } catch (err) {
    toast('实时控制失败：' + err.message);
    return null;
  }
}

function setLiveRate(rate) {
  $('live-rate').value = String(rate);
  liveControl('start', { rate_s: rate });
}

/** 实时模式的状态条：口径声明 + 缓冲/推流/计算耗时 + 滑窗证据。 */
function renderLiveInfo() {
  const host = $('live-info');
  if (!host) return;
  const st = (S.snap && S.snap.stream) || {};
  const f = S.feed || {};
  const cm = st.compute_ms;
  const label = f.rate_label || st.rate_label || '—';
  const run = st.contiguous_run ?? 0;
  const trueFlow = label.indexOf('1:1') === 0;

  // 下拉框对齐服务端实际节奏：否则会一直显示 HTML 里写死的那个选项，
  // 让人以为"实际在用 30 秒"，而服务端其实按另一个值在推。
  const sel = $('live-rate');
  const rate = f.rate_s ?? st.rate_s;
  if (sel && rate !== undefined && rate !== null) {
    const want = String(rate);
    if ([...sel.options].some((o) => o.value === want) && sel.value !== want) {
      sel.value = want;   // 只改显示，不触发 onchange
    }
  }

  // 可验证的滑窗证据：连续 15 分钟相邻帧数 ≥ 96 时，缓冲里的 96 步全部互不重叠
  const slideTag = run >= 96
    ? `<span class="live-ok">✔ 连续流 ${run} 帧，窗口全由连续观测攒成</span>`
    : `<span class="li">连续流 <b>${run}</b> 帧</span>`;

  host.innerHTML =
    `<span class="live-tag${trueFlow ? ' true' : ''}">${trueFlow ? '1:1 真实 15 分钟节奏' : '历史回放 · 调度压缩'}</span>
     <span class="li">观测源 <b>真实采样帧</b></span>
     <span class="li">缓冲 <b>${st.buffered ?? 0}/${st.seq_len ?? 96}</b> 步</span>
     <span class="li">已推观测 <b>${st.steps_pushed ?? 0}</b> 条</span>
     <span class="li">本帧推理 <b>${cm === null || cm === undefined ? '—' : cm + ' ms'}</b></span>
     <span class="li">节奏 <b>${esc(label)}</b></span>
     ${slideTag}`;

  attachTip(host,
    `<span class="t-src">实时流口径</span><br>` +
    `模型每条观测走一次<b>真实推理</b>：观测 push 进 LiveStreamSource 的 96 步环形缓冲，` +
    `攒满 96 步产出一个 Window，再经 AeroWF 得到风险等级。<br>` +
    `节奏：<b>${esc(label)}</b>。设为 900 秒时与数据集相邻窗口的真实间隔（15 分钟）<b>完全一致</b>，` +
    `即 1:1 真实流式节奏。<br>` +
    `连续流 ${run} 帧：相邻帧 15 分钟相邻时，每 tick 只推入 1 条新观测，` +
    `环形缓冲整体前移一格，窗口平滑滑动；连续 ≥ 96 帧时窗口 96 步全是互不重叠的真实观测。<br>` +
    `<b>不插值、不编造观测</b>：所有观测都取自数据集的真实采样帧。`);
}

/** 实时模式时间轴：流到达序列（时间不连续，故按到达序号等距绘制并标出真实间隔）。 */
function renderLiveTimeline() {
  const host = $('timeline');
  const snaps = S.liveSnaps;
  if (!snaps.length) {
    host.innerHTML = '<div class="dim" style="font-size:12px;padding:8px">等待第一帧推送…</div>';
    return;
  }
  const W = chartWidth(host);
  if (W < MIN_CHART_W) return;
  const H = 96;
  const n = snaps.length;
  const padL = 10, padR = 10, padT = 24, laneH = 30;
  const x = (i) => padL + (W - padL - padR) * (n === 1 ? 0.5 : i / (n - 1));
  const laneY = padT + laneH * 0.5;

  let s = `<svg width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  s += `<line x1="${padL}" y1="${laneY}" x2="${W - padR}" y2="${laneY}" stroke="#1E2A38"/>`;

  for (let i = 0; i < n; i++) {
    const f = snaps[i];
    const last = i === n - 1;
    s += `<circle cx="${x(i).toFixed(1)}" cy="${laneY}" r="${last ? 6 : 3.5}" ` +
      `fill="${levelColor(f.rule)}" opacity="${last ? 1 : 0.7}" stroke="${last ? '#E6EDF3' : 'none'}" stroke-width="1.5"/>`;
    s += `<circle cx="${x(i).toFixed(1)}" cy="${laneY + 11}" r="${last ? 4.5 : 2.5}" ` +
      `fill="${levelColor(f.model)}" opacity="${last ? 1 : 0.55}"/>`;
  }

  // 最后一条到达线的标记
  const cur = snaps[n - 1];
  s += `<polygon points="${x(n - 1) - 7},${padT - 6} ${x(n - 1) + 7},${padT - 6} ${x(n - 1)},${padT + 2}" fill="#3B9DFF"/>`;
  s += `<text x="${x(n - 1)}" y="${H - 4}" text-anchor="middle" fill="#E6EDF3" font-size="10">${esc(cur.timestamp)}</text>`;
  s += `<text x="${padL}" y="${H - 4}" fill="#8B98A5" font-size="10">${esc(snaps[0].timestamp)}</text>`;
  s += `<text x="${padL}" y="${padT - 10}" fill="#8B98A5" font-size="10">上排 = 规则口径　下排 = 模型口径　共 ${n} 帧（按到达顺序等距）</text>`;
  s += `</svg>`;
  host.innerHTML = s;

  attachTip(host.querySelector('svg'),
    `<span class="t-src">实时流时间轴</span><br>` +
    `横轴是<b>到达顺序</b>，不是等距时间 —— 因为两次观测的真实间隔并不均匀。<br>` +
    `上排圆点 = 规则口径等级，下排 = 模型口径等级，颜色同图例。<br>` +
    `顶栏的"观测间隔 N min"给出每次到达的真实间隔。`);
}

// ------------------------------------------------------------------ ① 顶栏

/** 窗口区间标签。timestamp 是窗口**起点**，故区间是 [start → end]。 */
function boundsLabel(f) {
  const s = f.window_start || f.timestamp;
  const e = f.window_end || '';
  return e ? `窗口 ${s} → ${e}（96 步 × 15 min = 24 h）` : `窗口起点 ${s}`;
}

function renderTopbar() {
  const f = S.snap.frame;
  $('clock').textContent = f.timestamp;

  if (S.mode === 'live') {
    const st = S.snap.stream || {};
    const b = boundsLabel(f);
    $('window-span').textContent = b;
    $('chip-frame').textContent =
      `tick ${st.ticks ?? 0}　缓冲 ${st.buffered ?? 0}/${st.seq_len ?? 96}`;
    $('chip-frame').className = 'chip on';
  } else {
    $('window-span').textContent = boundsLabel(f);
    $('chip-frame').textContent = `帧 ${f.pos + 1}/${f.total}　${f.icao} · ${f.num_runways} 跑道`;
    $('chip-frame').className = 'chip on';
  }

  const rl = S.mode === 'live'
    ? (S.snap.decision.rule.level ?? -1)
    : (S.frames[S.pos] ? S.frames[S.pos].rule_level : -1);
  $('chip-rule').textContent = `规则 ${S.meta.risk_levels[rl] ?? '—'}`;
  $('chip-rule').className = 'chip on';

  const c = $('chip-contig');
  const gap = S.mode === 'live' ? ((S.snap.stream || {}).gap_min ?? 0) : f.gap_min;
  if (gap > S.meta.gap_threshold_min) {
    c.textContent = `间隔 ${gap} min`;
    c.className = 'chip warn';
    c.setAttribute('data-tip', `本次观测与上一次相隔 <b>${gap} 分钟</b>。<br>` +
      `这是<b>数据集真实的采样密度</b>（子集中位间隔约 7 小时），不是 15 分钟实时节奏。<br>` +
      `因此窗口整体跳变；只有间隔 15 分钟时才会平滑滑动一格。`);
  } else {
    c.textContent = gap > 0 ? `间隔 ${gap} min` : (S.mode === 'live' ? '流起点' : '采样起点');
    c.className = 'chip ok';
    c.setAttribute('data-tip', gap > 0
      ? `与上一次观测相隔 <b>${gap} 分钟</b>，窗口平滑滑动。`
      : '该流的第一个观测。');
  }

  const pulse = $('pulse');
  pulse.hidden = (S.mode !== 'live');
  if (S.mode === 'live') {
    const feeding = (S.snap.stream || {}).state === 'feeding';
    pulse.className = 'pulse ' + (feeding ? 'on' : 'idle');
    pulse.textContent = feeding ? '● 实时' : '○ 暂停';
  }
}

/** 统一重绘 —— 实时与回放共用同一套渲染，保证两种模式的视觉与口径完全一致。
 *
 * `hasSnap` 告诉本函数"现在确实已经有一帧数据了"。不能用 `S.snap` 判断：
 * 实时模式下 boot() 会刻意不预取回放快照（省一次往返），此时 `S.snap` 是 null，
 * 而 `enterLive()` 之前会把它清空 —— 若在这里直接 return，回放模式下按
 * 【实时】就会切出一块空白，直到下一次点击或窗口 resize 才补画。
 */
/** 单个面板渲染失败不应让整个看板停摆。
 *
 * 这条防线是必要的：早先一个 `renderDecision` 的 TypeError 直接打断 renderAll，
 * 症状却表现为"跑道面板不更新"——因为出问题的面板排在它前面。失败时打日志，
 * 不静默吞掉，否则真正的 bug 会被藏起来。
 */
function safeRender(name, fn) {
  try { fn(); } catch (err) { console.error(`[render] ${name} 失败:`, err); }
}

function renderAll(animated, hasSnap) {
  if (!S.snap && !hasSnap) return;
  safeRender('topbar', renderTopbar);
  safeRender('decision', () => renderDecision(animated ? S.lastLevel : null));
  const prevLevel = S.snap && S.snap.decision ? S.snap.decision.model.level : undefined;
  if (prevLevel !== undefined) S.lastLevel = prevLevel;
  safeRender('runways', renderRunways);
  safeRender('attribution', renderAttribution);
  safeRender('crosswind', renderCrosswindChart);
  safeRender('timeline', () => (S.mode === 'live' ? renderLiveTimeline() : renderTimeline()));
  safeRender('series', renderSeries);
  safeRender('liveInfo', renderLiveInfo);
}

// ------------------------------------------------------------------ ② 主判定卡

function renderDecision(prevLevel) {
  const d = S.snap.decision;
  const m = d.model, r = d.rule;

  const card = $('risk-card');
  card.style.borderLeftColor = levelColor(m.level);
  $('risk-icon').style.color = levelColor(m.level);
  $('risk-icon').textContent = levelIcon(m.level);
  $('risk-name').style.color = levelColor(m.level);
  $('risk-name').textContent = m.name;
  $('risk-conf').textContent = `置信度 ${num(m.confidence, 3)}`;
  $('risk-agree').textContent = d.consistency.confident ? '高置信' : '需留意';

  attachTip(card,
    `<span class="t-src">AeroWF 分类头（机场级）</span><br>` +
    `模型对「本机场此刻」给出的风险等级与置信度。<br>` +
    `等级由隐藏表征经分类头 + softmax 得到，不是逐跑道预测。<br>` +
    `<b>confident</b> = 双口径一致且最大概率 ≥ 0.85 → ${d.consistency.confident}`);

  // 概率条
  const box = $('probs');
  box.innerHTML = '';
  S.meta.risk_levels.forEach((name, k) => {
    const p = m.probs[k] ?? 0;
    const row = document.createElement('div');
    row.className = 'prow';
    row.innerHTML =
      `<span class="pname">${esc(name)}</span>` +
      `<span class="pbar"><i style="width:${(p * 100).toFixed(1)}%;background:${levelColor(k)}"></i></span>` +
      `<span class="pval">${num(p, 4)}</span>`;
    attachTip(row, `<span class="t-src">AeroWF 分类头</span><br>P(${esc(name)}) = <b>${num(p, 4)}</b>`);
    box.appendChild(row);
  });

  // 双口径
  $('dual-model').textContent = `${m.name} (${num(m.confidence, 2)})`;
  $('dual-model').style.color = levelColor(m.level);
  $('dual-rule').textContent = r.level >= 0 ? r.name : '未标注';
  $('dual-rule').style.color = r.level >= 0 ? levelColor(r.level) : 'var(--muted)';
  $('dual-model-note').textContent = m.source;
  $('dual-rule-note').textContent = r.source;

  const v = $('verdict');
  v.className = 'verdict ' + d.consistency.state;
  v.textContent = d.consistency.note;
  attachTip(v,
    `<span class="t-src">一致性判定</span><br>` +
    `模型口径 = <b>${esc(m.name)}</b>（分类头）<br>` +
    `规则口径 = <b>${esc(r.name)}</b>（RiskThresholds 业务阈值）<br>` +
    `状态 = <b>${esc(d.consistency.state)}</b><br>` +
    `两者一致 → 置信度可信；分歧 → 提示人工确认。`);

  const rr = $('rule-reasons');
  rr.innerHTML = '';
  (r.reasons || []).forEach((t) => {
    const div = document.createElement('div');
    div.textContent = '· ' + t;
    attachTip(div, `<span class="t-src">规则口径触发原因（物理量）</span><br>${esc(t)}`);
    rr.appendChild(div);
  });

  $('action').textContent = d.action || '—';

  // METAR
  const w = d.weather;
  const kv = $('weather');
  const rows = [
    ['天气码', w.weather_code_id, 'METAR 全球天气词表编号（21 类词表，实测仅出现少数几类）'],
    ['天空状况', w.sky_condition, 'sky_condition 类别码'],
    ['能见度', num(w.visibility_mi, 2) + ' mi', '由 <b>exo_scaler</b> 反标准化回物理量（英里）。阈值判定必须用物理量，不能用标准化的 z-score。'],
    ['云高', num(w.cloud_height_ft, 0) + ' ft', '反标准化时带 <b>log1p</b> 逆变换：x = expm1(z·σ+μ)'],
    ['阵风', w.has_gust ? '有' : '无', 'gust_speed 字段实测恒为 0，不可用；阵风信息以 has_gust 为准'],
    ['CAVOK', w.is_cavok ? '是' : '否', 'CAVOK 表示能见度/云高/天气均良好，规则口径直接判正常'],
  ];
  kv.innerHTML = '';
  for (const [k, val, tip] of rows) {
    const div = document.createElement('div');
    div.innerHTML = `<span class="k">${k}</span><span class="v">${esc(val)}</span>`;
    attachTip(div, `<span class="t-src">METAR 观测</span><br>${tip}<br>实测值：<b>${esc(val)}</b>`);
    kv.appendChild(div);
  }

  renderLatency();

  // 等级跳变闪烁 —— 演示视频最值钱的 3 秒。
  // `prevLevel` 是**等级数字**（renderAll 传的是 S.lastLevel），不是 decision 对象；
  // 早先这里写成 `prev.decision.model.level`，等级为 1/2 时对数字取属性得到 undefined，
  // 再读 .model 抛 TypeError，把整个 renderAll 打断 —— 后面所有面板都不再更新。
  if (prevLevel !== null && prevLevel !== undefined && prevLevel !== m.level) {
    card.classList.remove('flash');
    void card.offsetWidth;
    card.classList.add('flash');
  }
}

function renderLatency() {
  const el = $('latency');
  if (!S.latency) { el.textContent = '尚未预热该机场（首次请求会批量推理）'; return; }
  const s = S.latency.stats || {};
  const b = S.latency.backend || {};
  const dev = (b.device || 'cpu').toUpperCase();
  el.innerHTML =
    `<div data-tip="端到端时延分位数。<br>统计口径：每批 <b>${S.latency.batch_size}</b> 个样本，` +
    `故此处为摊薄后的单样本时延；报『在线时延』应用 batch=1 单帧推理。">` +
    `p50 <b>${num(s.p50_ms, 1)}</b> · p95 <b>${num(s.p95_ms, 1)}</b> · p99 <b>${num(s.p99_ms, 1)}</b> ms` +
    `　n=${s.n ?? '—'}</div>` +
    `<div class="dim">${dev} · torch ${esc(b.torch_version || '—')} · ` +
    `${(b.num_parameters || 0).toLocaleString()} 参数` +
    `${b.cuda_available ? '' : ' · 无 GPU'}</div>`;
}

// ------------------------------------------------------------------ ③ 跑道表

function renderRunways() {
  const box = $('runways');
  box.innerHTML = '';
  const rows = S.snap.runways;
  const thr = S.snap.history.thresholds;

  for (const rw of rows) {
    const over = !!rw.over_danger;
    const warn = !over && !!rw.over_restricted;
    const div = document.createElement('div');
    div.className = 'runway' + (over ? ' over' : warn ? ' warn-r' : '') +
      (S.selectedRunway === rw.index ? ' sel' : '');

    const ratio = rw.crosswind_ratio ?? 0;
    const ratioMax = (thr.crosswind_danger / thr.crosswind_restricted) || 1.875;
    const wPct = clamp(ratio / ratioMax, 0, 1) * 100;
    const col = over ? 'var(--danger)' : warn ? 'var(--restricted)' : 'var(--phys)';

    div.innerHTML =
      `<div class="rw-id">${esc(rw.designator)}
         <span class="sub">${rw.heading_true_deg === null ? '缺方位角' : '真方位 ' + num(rw.heading_true_deg, 0) + '°'}</span>
       </div>
       <div class="rw-fig">
         风 <b>${num(rw.wind_dir, 0)}° / ${num(rw.wind_speed, 1)}</b> m/s<br>
         <span class="dim">顶风</span> <b>${num(rw.headwind, 1)}</b>
         <span class="dim"> 顺风</span> <b>${num(rw.tailwind, 1)}</b>
       </div>
       <div class="rw-fig">
         <span class="dim">侧风</span> <b style="color:${col}">${num(rw.abs_crosswind, 1)}</b> m/s
         <div class="gauge">
           <div class="gauge-track"><i style="width:${wPct}%;background:${col}"></i></div>
           <div class="gauge-ticks">
             <span style="left:${(100 / ratioMax).toFixed(1)}%">${num(thr.crosswind_restricted, 0)}</span>
             <span style="left:100%">${num(thr.crosswind_danger, 0)}</span>
           </div>
         </div>
       </div>`;

    attachTip(div,
      `<span class="t-src">物理计算（不经过模型）</span><br>` +
      `跑道 <b>${esc(rw.designator)}</b>，真方位 ${num(rw.heading_true_deg, 1)}°<br>` +
      `风矢量 (wind_x, wind_y) → 风速 ${num(rw.wind_speed, 2)} m/s，风向 ${num(rw.wind_dir, 1)}°<br>` +
      `分解到跑道坐标系：顶风 = V·cos(Δ)，侧风 = V·sin(Δ)<br>` +
      `侧风严重度 = 实测 / 受限阈值 = <b>${num(ratio, 3)}</b>${ratio >= 1 ? ' → <b style="color:#FF4D4F">已越限</b>' : ''}<br>` +
      `<span style="color:#FFB020">⚠ 跑道方位角磁差为 0，下标↔编号对应关系为假定值，未按 AIP 核实。</span>`);

    div.onclick = () => {
      S.selectedRunway = (S.selectedRunway === rw.index) ? null : rw.index;
      renderRunways(); renderAttribution();
    };
    box.appendChild(div);
  }
}

/** 跑道侧风 vs 阈值 —— 上下两图。
 *  上图：绝对量程（0 ~ 危险阈值），说明"离阈值还有多远"；
 *  下图：自适应量程（0 ~ 实测最大），让几 m/s 的差异也能看清相对关系。
 *  两张图都标了各自量程，避免观众误读比例。 */
function renderCrosswindChart() {
  const host = $('cb-chart');
  if (!host || !S.snap) return;
  const rows = S.snap.runways;
  const thr = S.snap.history.thresholds;
  const W = chartWidth(host);
  if (W < MIN_CHART_W) return;

  const vals = rows.map((r) => r.abs_crosswind ?? 0);
  const unit = (v) => num(v, 1);
  const paint = (r) => r.over_danger ? '#FF4D4F' : r.over_restricted ? '#FFB020' : '#3B9DFF';

  /** 画一张横向条形图。`absolute=false` 时按实测最大值自适应量程。 */
  const chart = (maxVal, refs, title, absolute) => {
    const H = 104;
    const padL = 88, padR = 62, padT = 18, padB = 20;
    const sx = (v) => padL + (W - padL - padR) * clamp(v / maxVal, 0, 1);
    const per = Math.max(10, (H - padT - padB) / Math.max(rows.length, 1));
    const bh = Math.min(9, per * 0.5);

    let s = `<svg width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
    s += `<text class="lbl" x="0" y="10" fill="#8B98A5">${esc(title)}</text>`;
    s += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#1E2A38"/>`;
    s += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR + 30}" y2="${H - padB}" stroke="#1E2A38"/>`;

    for (const [v, col, lab] of refs) {
      if (v > maxVal) continue;
      s += `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="${col}" stroke-dasharray="4 3"/>`;
      s += `<text class="lbl" x="${sx(v).toFixed(1)}" y="${H - 7}" text-anchor="middle" fill="${col}">${lab} ${v}</text>`;
    }

    rows.forEach((r, i) => {
      const cy = padT + per * (i + 0.5);
      const v = r.abs_crosswind ?? 0;
      const bw = Math.max(absolute ? 0 : 0.7, sx(v) - padL);   // 自适应图给最小可见宽度
      s += `<text class="lbl" x="${padL - 8}" y="${cy + 3}" text-anchor="end" fill="#E6EDF3">${esc(r.designator)}</text>`;
      s += `<rect x="${padL}" y="${(cy - bh / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh}" fill="${paint(r)}" rx="1"/>`;
      s += `<text class="lbl" x="${(padL + bw + 6).toFixed(1)}" y="${cy + 3}" fill="${paint(r)}">${unit(v)}</text>`;
    });

    s += `<text class="lbl" x="${W - padR + 30}" y="${H - 7}" text-anchor="end" fill="#8B98A5">量程 0~${num(maxVal, 1)} m/s</text>`;
    s += `</svg>`;
    return s;
  };

  const danger = thr.crosswind_danger || 15;
  const restricted = thr.crosswind_restricted || 8;
  const refs = [[restricted, '#FFB020', '受限'], [danger, '#FF4D4F', '危险']];
  const actualMax = Math.max(...vals, 0.5);

  host.innerHTML =
    chart(danger * 1.06, refs, '绝对量程：离运行阈值还有多远', true) +
    chart(actualMax * 1.15, [], '自适应量程：各跑道侧风的相对大小', false);

  attachTip(host.querySelector('svg'),
    `<span class="t-src">物理计算</span><br>每条跑道最后一个时间步的侧风分量绝对值。<br>` +
    `<b>上图</b>按 0~危险阈值 定标 —— 看的是"离越限还有多远"。<br>` +
    `<b>下图</b>按实测最大值定标 —— 小风速时也能看清各跑道的相对差异。<br>` +
    `两图量程不同，比例不可直接互比。<br>` +
    `阈值来源：<b>RiskThresholds</b>（当前为占位值，上生产前须替换为机场实际运行标准）。`);
}

// ------------------------------------------------------------------ ④ 归因卡

function renderAttribution() {
  const box = $('attribution');
  const hint = $('filter-hint');
  box.innerHTML = '';

  let items = S.snap.attribution.slice();
  if (S.selectedRunway !== null) {
    const rw = S.snap.runways[S.selectedRunway];
    items = items.filter((a) => a.runway_index === S.selectedRunway || a.runway_index < 0);
    hint.hidden = false;
    hint.textContent = `仅显示跑道 ${rw.designator} 相关的归因项（再点该跑道行取消）`;
  } else {
    hint.hidden = true;
  }

  if (!items.length) {
    box.innerHTML = '<div class="dim" style="font-size:12px">本帧没有越限项，归因面板仅在有触发变量时显示。</div>';
    return;
  }

  for (const a of items) {
    const sev = a.severity ?? 0;
    const pct = clamp(sev / 2, 0, 1) * 100;   // 2.0 倍阈值封顶
    const col = a.over ? 'var(--danger)' : 'var(--phys)';
    const div = document.createElement('div');
    div.className = 'attr' + (a.over ? ' over' : '');
    div.innerHTML =
      `<div class="attr-row">
         <span class="attr-name">
           <b>${esc(a.name)}</b>${a.designator ? '　' + esc(a.designator) : ''}
           ${a.over ? '<span class="attr-flag">越限</span>' : ''}
         </span>
         <span>
           <span class="attr-val" style="color:${col}">${num(a.value, 1)}</span>
           <span class="attr-unit">${esc(a.unit || '')}</span>
         </span>
       </div>
       <div class="attr-bar"><i style="width:${pct.toFixed(1)}%;background:${col}"></i></div>
       <div class="attr-detail">${esc(a.detail)}</div>`;
    attachTip(div,
      `<span class="t-src">物理归因（确定性计算，不经过模型）</span><br>` +
      `变量 <b>${esc(a.name)}</b> = ${num(a.value, 1)}${esc(a.unit || '')}<br>` +
      `严重度 = <b>${num(sev, 3)}</b>（≥ 1.0 即已越限）<br>` +
      `${esc(a.detail)}<br>` +
      `模型换任何后端（torch / ONNX），本结果都不变。`);
    box.appendChild(div);
  }
}

// ------------------------------------------------------------------ ⑤ 时间轴

function renderTimeline() {
  const host = $('timeline');
  if (!S.frames.length) return;
  const W = chartWidth(host);
  if (W < MIN_CHART_W) return;
  const H = 96;
  const padL = 10, padR = 10, padT = 22, laneH = 30;

  const n = S.frames.length;
  const x = (i) => padL + (W - padL - padR) * (n === 1 ? 0.5 : i / (n - 1));
  const ruleY = padT + laneH * 0.5;

  let s = `<svg width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;

  // 规则口径：连续段画带（按实际采样点连接），间断处画斜纹
  for (let i = 1; i < n; i++) {
    const a = S.frames[i - 1], b = S.frames[i];
    if (!b.contiguous) continue;
    if (a.rule_level !== b.rule_level) continue;
    s += `<rect x="${x(i - 1).toFixed(1)}" y="${ruleY - 5}" width="${Math.max(0, x(i) - x(i - 1)).toFixed(1)}" ` +
      `height="10" fill="${levelColor(a.rule_level)}" opacity="0.55"/>`;
  }
  // 间断处：斜纹
  for (let i = 1; i < n; i++) {
    if (S.frames[i].contiguous) continue;
    const w = Math.max(4, x(i) - x(i - 1));
    s += `<rect x="${x(i - 1).toFixed(1)}" y="${ruleY - 5}" width="${w.toFixed(1)}" height="10" fill="url(#hatch)"/>`;
  }
  // 采样点
  for (let i = 0; i < n; i++) {
    const f = S.frames[i];
    const c = levelColor(f.rule_level);
    s += `<circle cx="${x(i).toFixed(1)}" cy="${ruleY}" r="${i === S.pos ? 5 : 3}" ` +
      `fill="${c}" stroke="${i === S.pos ? '#E6EDF3' : 'none'}" stroke-width="1.5"/>`;
  }

  // 危险书签
  for (const p of S.bookmarks) {
    s += `<text x="${x(p).toFixed(1)}" y="${padT - 8}" text-anchor="middle" fill="#FF4D4F" font-size="11">▲</text>`;
  }

  // 模型口径：当前帧判定
  const mLevel = S.snap ? S.snap.decision.model.level : 0;
  if (S.snap) {
    s += `<polygon points="${x(S.pos) - 6},${ruleY + 16} ${x(S.pos) + 6},${ruleY + 16} ${x(S.pos)},${ruleY + 24}" ` +
      `fill="${levelColor(mLevel)}"/>`;
    s += `<text x="${x(S.pos)}" y="${H - 4}" text-anchor="middle" fill="#E6EDF3" font-size="10">${esc(S.snap.frame.timestamp)}</text>`;
  }

  // 时间刻度：首/尾
  s += `<text x="${padL}" y="${H - 4}" fill="#8B98A5" font-size="10">${esc(S.frames[0].timestamp)}</text>`;
  s += `<text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#8B98A5" font-size="10">${esc(S.frames[n - 1].timestamp)}</text>`;
  s += `<defs><pattern id="hatch" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">` +
    `<rect width="6" height="6" fill="#0F1620"/><rect width="3" height="6" fill="#2A3441"/></pattern></defs>`;
  s += `</svg>`;

  host.innerHTML = s;
  const svg = host.querySelector('svg');
  svg.style.cursor = 'crosshair';
  svg.onclick = (e) => {
    const r = svg.getBoundingClientRect();
    const scale = W / r.width;
    const cx = (e.clientX - r.left) * scale;
    const i = n === 1 ? 0 : Math.round((cx - padL) / ((W - padL - padR) / (n - 1)));
    setPlaying(false);
    show(clamp(i, 0, n - 1));
  };
  attachTip(svg,
    `<span class="t-src">时间轴</span><br>` +
    `底色带 = <b>规则口径</b>（业务阈值判定）；三角标记 = <b>模型口径</b>（分类头）。<br>` +
    `圆点 = 实际采样帧，共 ${n} 帧。<br>` +
    `<span style="color:#FFB020">斜纹区 = 相邻采样间隔 &gt; ${S.meta.gap_threshold_min} 分钟，不是连续序列。</span><br>` +
    `点击任意位置可跳帧。`);
}

function renderSeries() {
  const host = $('series');
  if (!S.snap) return;
  const ser = S.snap.history.series;
  const thr = S.snap.history.thresholds;

  host.innerHTML =
    `<div class="series-box">
       <div class="series-title"><span>窗口内 24h 连续观测 · 最大风速 (m/s)</span><span class="dim">96 × 15 min</span></div>
       <div id="ser-wind"></div>
     </div>
     <div class="series-box">
       <div class="series-title"><span>窗口内 24h 连续观测 · 最大侧风 (m/s)</span><span class="dim">逐跑道取最严</span></div>
       <div id="ser-cross"></div>
     </div>`;

  drawSeries($('ser-wind'), ser.wind_speed,
    [{ v: thr.wind_restricted, c: '#FFB020', t: '受限' }, { v: thr.wind_danger, c: '#FF4D4F', t: '危险' }]);
  drawSeries($('ser-cross'), ser.crosswind,
    [{ v: thr.crosswind_restricted, c: '#FFB020', t: '受限' }, { v: thr.crosswind_danger, c: '#FF4D4F', t: '危险' }]);

  const tip = `<span class="t-src">物理计算</span><br>取自当前窗口内部 <b>96 个真实时间步</b>` +
    `（${esc(ser.start)} → ${esc(ser.end)}，15 分钟一步）。<br>` +
    `这是连续观测，与上方稀疏的采样帧无关。<br>${esc(ser.source)}`;
  attachTip($('ser-wind').parentElement, tip);
  attachTip($('ser-cross').parentElement, tip);
}

function drawSeries(host, data, lines) {
  if (!host) return;
  if (!data || !data.length) { host.innerHTML = '<div class="dim" style="font-size:11px">无数据</div>'; return; }
  const W = chartWidth(host);
  if (W < MIN_CHART_W) return;
  const H = 58;
  const padL = 26, padR = 6, padT = 6, padB = 10;

  const vmax = Math.max(...data, ...lines.map((l) => l.v), 1) * 1.12;
  const n = data.length;
  const x = (i) => padL + (W - padL - padR) * (n === 1 ? 0.5 : i / (n - 1));
  const y = (v) => H - padB - (H - padT - padB) * clamp(v / vmax, 0, 1);

  let s = `<svg width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  for (const l of lines) {
    s += `<line x1="${padL}" y1="${y(l.v).toFixed(1)}" x2="${W - padR}" y2="${y(l.v).toFixed(1)}" stroke="${l.c}" stroke-dasharray="4 3" opacity="0.8"/>`;
    s += `<text class="lbl" x="${padL - 3}" y="${(y(l.v) + 3).toFixed(1)}" text-anchor="end" fill="${l.c}" font-size="9">${l.v}</text>`;
  }
  const pts = data.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  s += `<polyline points="${pts}" fill="none" stroke="#3B9DFF" stroke-width="1.6"/>`;
  s += `<text class="lbl" x="${W - padR}" y="${padT + 6}" text-anchor="end" fill="#8B98A5" font-size="9">峰值 ${num(Math.max(...data), 1)}</text>`;
  s += `</svg>`;
  host.innerHTML = s;
}

// ------------------------------------------------------------------ ⑥ 底栏 / 抽屉

function renderFooter() {
  const m = S.meta;
  const d = m.data;
  const dist = d.risk_distribution && d.risk_distribution.counts ? d.risk_distribution.counts : {};
  const parts = [
    `数据 ${d.data_dir} · split=${d.split} · ${d.num_windows} 窗口`,
    `规则标签分布 正常 ${dist['正常'] ?? '—'} / 受限 ${dist['受限'] ?? '—'} / 危险 ${dist['危险'] ?? '—'}`,
    m.random_weights
      ? '<span class="warn">⚠ 随机初始化权重 —— 等级与概率无任何意义</span>'
      : `模型 AeroWF ${(m.model.num_parameters || 0).toLocaleString()} 参数 · ${m.model.device} · torch ${m.model.torch_version}`,
    `归一化 ${m.bounds_path ? '复用 train bounds' : '<span class="warn">未找到 bounds.json</span>'}`,
    '阈值表 v0 占位值（须替换为机场实际运行标准）',
    '口径：机场级风险由模型给出，跑道级细节为物理计算',
  ];
  $('footer').innerHTML = parts.map((p) => `<span>${p}</span>`).join('<span class="dim">│</span>');
}

function toggleDrawer(on) {
  $('drawer').hidden = !on;
  if (on) renderDrawer();
}

function renderDrawer() {
  const m = S.meta;
  const d = m.data;
  const th = m.thresholds;
  const rw = Object.entries(m.runways || {}).map(([icao, list]) =>
    `<tr><td>${esc(icao)}</td><td>${list.map((r) =>
      `${esc(r.designator)} ${r.heading_true_deg ?? '?'}°`).join(' · ')}</td></tr>`).join('');

  // 实时流相关实况（未进入实时模式时显示占位）
  const st = (S.snap && S.snap.stream) || {};
  const cmText = st.compute_ms === null || st.compute_ms === undefined ? '—' : st.compute_ms + ' ms';
  const feedText = S.feed && S.feed.rate_s ? S.feed.rate_s + ' s/帧' : '—';
  const bufText = st.seq_len ? `${st.buffered ?? 0} / ${st.seq_len} 步` : '—';
  const stepsText = st.steps_pushed ?? '—';

  $('drawer-body').innerHTML = `
    <h3>口径声明（最重要）</h3>
    <p><b>模型输出是机场级的</b>：AeroWF 的层次聚合器把 N 条跑道聚合成一个机场级表示，
       分类头只给一个风险等级。跑道级细节（哪条跑道侧风超限）来自
       <b>物理计算</b>，不经过模型。这忠于论文的 classify() 结构。</p>

    <h3>数据事实</h3>
    <table>
      <tr><td>数据目录</td><td>${esc(d.data_dir)}</td></tr>
      <tr><td>split / 窗口数</td><td>${esc(d.split)} / ${d.num_windows}</td></tr>
      <tr><td>各机场窗口</td><td>${esc(Object.entries(d.by_airport).map(([k, v]) => `${k}:${v}`).join(' '))}</td></tr>
      <tr><td>窗口形状</td><td>N_max=${d.N_max} · 96 步 × 15 min = 24 h</td></tr>
      <tr><td>跑道数（变基数）</td><td>${esc(Object.entries(d.by_airport).map(([k]) =>
        `${k}:${(m.runways[k] || []).length}`).join(' '))}</td></tr>
      <tr><td>天气码取值</td><td>${esc((d.weather_labels_present || []).join(', '))}（词表 21 类，实测仅少数）</td></tr>
    </table>
    <div class="caveat">
      <b>采样是抽样的，不是连续 15 分钟序列。</b>
      各机场约 100 个采样窗口，间隔中位数约 7 小时；时间轴上相邻采样点之间的间隔用斜纹标出。
      但<b>每个窗口内部</b>的 96 个时间步是真实连续的，底部曲线取自这里。
    </div>

    <h3>风险阈值（占位值）</h3>
    <table>
      <tr><td>能见度 受限 / 危险</td><td>${th.vis_restricted_mi} / ${th.vis_danger_mi} mi</td></tr>
      <tr><td>云高 受限 / 危险</td><td>${th.ceiling_restricted_ft} / ${th.ceiling_danger_ft} ft</td></tr>
      <tr><td>侧风 受限 / 危险</td><td>${th.crosswind_restricted_ms} / ${th.crosswind_danger_ms} m/s</td></tr>
      <tr><td>风速 受限 / 危险</td><td>${th.wind_restricted_ms} / ${th.wind_danger_ms} m/s</td></tr>
      <tr><td>CAVOK 强制正常</td><td>${th.cavok_force_normal}</td></tr>
      <tr><td>阵风至少受限</td><td>${th.gust_at_least_restricted}</td></tr>
    </table>
    <div class="caveat">
      以上为<b>打通链路的占位值</b>，上生产前必须替换为该机场的实际运行标准
      （低能见度运行程序、侧风限制、云底高要求等）并留存依据。
    </div>

    <h3>跑道方位角</h3>
    <table>${rw}</table>
    <div class="caveat">
      磁差表当前<b>一律为 0</b>，且张量下标与跑道编号的对应关系为<b>假定值</b>，未经 AIP 核实。
      侧风分解因此可能带 5~7° 误差。核实后填入 <b>MAGVAR_DEG</b> 即可消除。
    </div>

    <h3>模型与运行环境</h3>
    <table>
      <tr><td>后端 / 设备</td><td>${esc(m.model.backend || '—')} / ${esc(m.model.device || '—')}</td></tr>
      <tr><td>torch / CUDA</td><td>${esc(m.model.torch_version || '—')} / ${m.model.cuda_available ? '可用' : '不可用'}</td></tr>
      <tr><td>参数量</td><td>${(m.model.num_parameters || 0).toLocaleString()}</td></tr>
      <tr><td>权重</td><td>${esc(m.checkpoint || '（随机初始化）')}</td></tr>
      <tr><td>归一化参数</td><td>${esc(m.bounds_path || '未找到 bounds.json')}</td></tr>
      <tr><td>物理归因</td><td>${m.model.attribution ? '启用（不经过模型）' : '关闭'}</td></tr>
    </table>
    ${m.bounds_warning ? `<div class="caveat">${esc(m.bounds_warning)}</div>` : ''}

    <h3>实时流（作为卖点的部分）</h3>
    <p>点顶栏 <b>实时</b> 按钮进入。工作方式是：观测逐个 push 进
       <b>LiveStreamSource</b> 的 96 步环形缓冲 → 攒满后产出一个窗口 →
       经 AeroWF <b>真实推理</b> → 通过 <b>Server-Sent Events</b> 推给浏览器。</p>
    <div class="caveat">
      <b>这是"历史回放 · 调度压缩"，不是在线 AWOS 接入。</b>
      观测取自已发布的<b>真实采样帧</b>，推送节奏被压缩（默认 1 秒/帧）；
      而两次观测之间的<b>真实时间间隔</b>（常为数百分钟）原样显示在顶栏。
      本子集各机场仅 100 帧、间隔中位约 7 小时，<b>不具备 15 分钟连续序列</b>，
      因此窗口在大多数 tick 上会整体跳变；只有间隔 15 分钟时才平滑滑动一格。
      我们选择如实标注，而不是把抽样数据伪装成连续流。
    </div>
    <table>
      <tr><td>本帧推理耗时</td><td>${cmText}</td></tr>
      <tr><td>推送节奏</td><td>${feedText}</td></tr>
      <tr><td>环形缓冲</td><td>${bufText}</td></tr>
      <tr><td>累计推入观测</td><td>${stepsText} 步</td></tr>
    </table>

    <h3>诚实性说明</h3>
    <ul>${(m.caveats || []).map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
    <p class="dim">技术基座：AeroWF: A Geometric Spectral-Temporal Dual-Stream Learning Framework
       for Aerodrome Weather Forecasting. KDD '26. DOI: 10.1145/3770855.3817822</p>`;
}

// ------------------------------------------------------------------ 启动

// 暴露状态供自检脚本（scripts/capture_ui.mjs）读取，只读用途
window.__dashboard = S;

boot().catch((e) => {
  document.body.innerHTML =
    `<div style="padding:40px;font:14px/1.7 monospace;color:#FF4D4F">
       看板启动失败：${esc(e.message)}<br><br>
       <span style="color:#8B98A5">请确认服务已启动：
       python -m aic.web --data_dir subset/finetune --split test --checkpoint weights/risk_best.pth</span>
     </div>`;
});
