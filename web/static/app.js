/* 跑道级危险天气临近预警终端 —— 前端主逻辑
 *
 * 设计基线：docs/UI设计.md
 * 数据来源：/api/meta · /api/frames · /api/snapshot · /api/latency
 *
 * 三条铁律：
 *   1. 界面不出现任何写死的数字 —— 拔掉后端就空，接上就有值。
 *   2. 每个派生数字都带 source（模型/物理/规则/常量），渲染时统一挂 tooltip。
 *   3. 采样密度由服务端实测后显式标注（斜纹 + 间隔分钟数），绝不把间断当成连续。
 */
'use strict';

// ------------------------------------------------------------------ 状态

const S = {
  meta: null,
  mode: 'replay',        // 'replay' | 'live'
  icao: null,
  frames: [],            // 当前时间轴片段的帧列表
  pos: 0,                // 当前帧在 frames 中的位置（片段内相对位置）
  snap: null,
  snapCache: new Map(),  // index -> snapshot
  selectedRunway: null,  // null | runway index
  playing: false,
  speed: 1,
  timer: null,
  bookmarks: [],         // danger_bookmark 为真的 pos
  latency: null,
  // ---- 时间轴片段（全量数据集 27101 帧，不能整份塞给浏览器）----
  posStart: 0,           // frames[0] 的**绝对**帧号（= frames[i].index）
  posEnd: 0,             // frames 之后的第一个绝对帧号
  total: 0,              // 该机场总帧数
  dataset: null,         // {first, last, total, step_min}
  spanMin: 10080,        // 时间轴跨度（分钟）
  startTime: '',         // 片段起点（UTC 字符串，与数据同一时钟）
  splitRanges: [],       // 各 split 的区间，用于显示"这一帧属于哪一份"
  sampling: '',          // 采样密度说明（服务端实测，载入机场后才拿得到）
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

// 数据时钟是 UTC，时间戳按原样显示。**解析与格式化都必须显式带 Z** ——
// `new Date('2025-07-29T00:00')` 在浏览器里按**本地时区**解析，
// 这样算出来的整条时间轴会整体偏移 8 小时，且看起来完全合理，极难发现。
const parseTs = (s) => new Date(String(s).replace(' ', 'T').slice(0, 16) + ':00Z');
const fmtTs = (d) => d.toISOString().slice(0, 16);
const shiftTs = (s, minutes) => fmtTs(new Date(parseTs(s).getTime() + minutes * 60000));
// ISO 字符串按字典序比较即等于按时间比较（同格式、同 UTC）
const clampTs = (s, lo, hi) => (s < lo ? lo : (s > hi ? hi : s));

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
/** 天气现象的专用色 —— **与红/黄/绿三档分开**。
 *
 * 那三档表示"运行限制的严重度"，天气现象只回答"现在是什么天气"，是另一个轴。
 * 旧版拿 --normal 的绿表示"无不利天气"，结果旁边一栏红着、这栏绿着，读起来像矛盾。
 * 用独立的浅蓝/橙，就不存在"绿灯=没事"的误读。
 */
const PH_HEX = { normal: '#6FD3F2', bad: '#FF8A3D' };
function phColor(state) {
  return state === 'normal' ? PH_HEX.normal : PH_HEX.bad;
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
  $('btn-live-reset').onclick = () => { S.liveSnaps = []; liveControl('reset', { from_pos: liveFromPos() }); };
  $('live-rate').onchange = (e) => setLiveRate(Number(e.target.value));

  // 时间轴范围控件：开始时间 + 跨度。两者都只决定"看哪一段"，
  // 不改变数据本身 —— 换完立刻按新片段重取一次帧列表。
  $('start-time').onchange = (e) => {
    S.startTime = e.target.value || S.startTime;
    loadSpan({});
  };
  $('span').onchange = (e) => {
    S.spanMin = Number(e.target.value) || S.spanMin;
    loadSpan({});
  };
  $('btn-latest').onclick = () => {
    if (!S.dataset) return;
    // 末尾那一段：起点 = 数据末尾 − 跨度，再夹回数据起点
    S.startTime = clampTs(shiftTs(S.dataset.last, -S.spanMin), S.dataset.first, S.dataset.last);
    loadSpan({});
  };

  window.addEventListener('resize', debounce(() => { renderTimeline(); renderSeries(); renderCrosswindChart(); }, 120));
  document.addEventListener('keydown', onKey);

  renderFooter();
  renderDrawer();

  // 深链：?icao=ZBAD&t=2025-07-29T00:00&span=10080&i=15196&mode=replay
  // （录屏与验收用；i 是**绝对**帧号）
  const q = new URLSearchParams(location.search);
  const wantIcao = (q.get('icao') || '').toUpperCase();
  const start = S.meta.airports.includes(wantIcao) ? wantIcao : S.meta.airports[0];
  $('airport').value = start;

  const wantSpan = Number(q.get('span') || 0);
  if (wantSpan > 0) { S.spanMin = wantSpan; $('span').value = String(wantSpan); }
  const wantT = q.get('t');
  if (wantT) S.startTime = wantT;

  // 默认进【实时】：进界面即开始按设定节奏运转，随时可点【回放】切回去。
  // ?mode=replay 或 ?mode=live 可覆盖。
  const wantMode = (q.get('mode') || 'live').toLowerCase();
  const mode = (wantMode === 'replay') ? 'replay' : 'live';

  // 载入帧列表即可，不必先取一次回放快照 —— 实时模式马上会被推送覆盖，
  // 少一次 /api/snapshot 往返，也让首屏更快出现内容。
  const wantI = q.get('i');
  await selectAirport(start, {
    fetch: mode === 'replay',
    absPos: (wantI !== null && wantI !== '') ? Number(wantI) : null,
  });

  if (mode === 'live') enterLive(start);
}

// ------------------------------------------------------------------ 时间轴片段

//: `/api/range` 的结果按机场缓存 —— 它是"数据集的起止时间"，不随界面操作变化。
const RANGE_CACHE = new Map();

/** 取（并缓存）数据集时间跨度。时间选择器的上下界靠它。 */
async function ensureRange(icao) {
  if (RANGE_CACHE.has(icao)) {
    applyRange(RANGE_CACHE.get(icao));
    return RANGE_CACHE.get(icao);
  }
  const r = await api(`/api/range?icao=${icao}`);
  RANGE_CACHE.set(icao, r);
  applyRange(r);
  return r;
}

function applyRange(r) {
  S.dataset = { first: r.first, last: r.last, total: r.total, step_min: r.step_min };
  S.total = r.total;
  S.splitRanges = r.split_ranges || [];
  // 采样密度只有载入某个机场之后才算得出来，所以它跟着 /api/range 回来。
  // 抽屉是开机时就渲染的，那时还没载入任何机场 —— 这里拿到就顺手刷新一次。
  if (r.sampling) { S.sampling = r.sampling; renderDrawer(); }
  const inp = $('start-time');
  if (inp) {
    // datetime-local 的 min/max 用同一个 UTC 字符串：**不转本地时区**。
    // 数据的时钟是 UTC，选择器里显示的就是数据的时刻。
    inp.min = r.first;
    inp.max = r.last;
  }
}

/**
 * 取当前机场、当前开始时间与跨度的那一段帧。
 *
 * 全量数据每机场 27101 帧，整份发给浏览器既慢（约 7 MB JSON）也画不出来，
 * 所以时间轴永远是**片段**：`loadSpan()` 负责换片段，`step()` 负责在片段内切帧。
 */
async function loadSpan(opts) {
  const o = opts || {};
  const r = await ensureRange(S.icao);
  if (!S.startTime) S.startTime = r.first;
  S.startTime = clampTs(S.startTime, r.first, r.last);

  const fr = await api(`/api/frames?icao=${S.icao}&span_min=${S.spanMin}`
    + `&start=${encodeURIComponent(S.startTime)}`);
  S.frames = fr.frames;
  S.posStart = fr.pos_start;
  S.posEnd = fr.pos_end;
  S.total = fr.total;
  if (fr.dataset) applyRange({ ...fr.dataset, split_ranges: S.splitRanges });
  S.bookmarks = S.frames.map((f, i) => (f.danger_bookmark ? i : -1)).filter((i) => i >= 0);
  $('chip-bookmarks').textContent = `⚠ 关注帧 ${S.bookmarks.length}`;
  $('chip-bookmarks').className = 'chip' + (S.bookmarks.length ? ' warn' : '');
  if (S.frames.length) $('start-time').value = S.frames[0].timestamp;

  // 落在哪一帧：显式指定绝对帧号就用它，否则片段第一帧
  let rel = 0;
  if (o.absPos !== undefined && o.absPos !== null && !Number.isNaN(o.absPos)) {
    rel = Number(o.absPos) - S.posStart;
  }
  S.pos = clamp(rel, 0, Math.max(0, S.frames.length - 1));
  renderTimeline();
  if (o.fetch !== false) await show(S.pos);
}

//: 实时流从哪一帧开始 —— 优先接上当前正在看的帧，否则用片段起点。
function liveFromPos() {
  const cur = S.frames && S.frames[S.pos];
  return cur ? cur.index : (S.posStart || 0);
}

async function selectAirport(icao, opts) {
  const o = opts || {};
  const doFetch = o.fetch !== false;
  if (S.playing) setPlaying(false);
  // 只有**真的换机场**才把开始时间复位。首次选择时 S.icao 还是 null，
  // 若把它也算成"切换"，深链里的 ?t=2025-07-28 会在 boot 里被悄悄清掉 ——
  // 表现为"传了 t 却总是停在数据集起点"，而且没有任何报错。
  const switching = S.icao !== null && icao !== S.icao;
  S.icao = icao;
  S.selectedRunway = null;
  S.snapCache.clear();
  S.snap = null;
  if (switching) S.startTime = '';          // 换机场回到数据集起点

  if (S.mode === 'live') {
    // 实时模式下切机场 = 让服务端换流，由推送驱动重绘，不走回放路径
    S.liveSnaps = [];
    await ensureRange(icao);
    if (o.absPos !== undefined && o.absPos !== null) S.posStart = Number(o.absPos);
    await liveControl('start', { icao, from_pos: S.posStart });
    return;
  }

  await loadSpan({ fetch: doFetch, absPos: o.absPos });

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

//: 片段滑动的互斥锁 —— 滚动要重新取帧（异步），连按方向键时不能并发
let scrolling = false;

/**
 * 把时间轴整体挪一段（回放走到片段边界时用）。
 *
 * 片段是有界的（27101 帧画不出来），但"回放"不该在边界上停住 ——
 * 往前把片段接上去继续播，用户只感到时间在走。
 */
async function scrollSpan(dir) {
  if (scrolling || !S.dataset || !S.frames.length) return;
  scrolling = true;
  try {
    const stepMin = S.dataset.step_min || 15;
    let want;
    if (dir > 0) {
      // 往后：新片段从"当前片段末尾的下一帧"开始
      want = shiftTs(S.frames[S.frames.length - 1].timestamp, stepMin);
    } else {
      // 往前：新片段要**以当前片段第一帧的前一帧结尾**。
      // 片段两端都含（[S, S+span] 共 span/step+1 帧），所以起点要退 span+step，
      // 只退 span-step 会让"前一帧"落在当前位置的**后面**，按 ← 反而往前走。
      want = shiftTs(S.frames[0].timestamp, -(S.spanMin + stepMin));
    }
    want = clampTs(want, S.dataset.first, S.dataset.last);
    if (want === S.startTime) return;          // 已经在数据边缘，无片段可挪
    S.startTime = want;
    await loadSpan({});
    await show(dir > 0 ? 0 : S.frames.length - 1);
  } finally {
    scrolling = false;
  }
}

function step(d) {
  setPlaying(false);
  const next = S.pos + d;
  if (next < 0 || next >= S.frames.length) { scrollSpan(d); return; }
  show(next);
}

/** Home / End：跳到**整个数据集**的首段 / 末段（不是当前片段的两端）。 */
async function jumpEdge(which) {
  if (!S.dataset) return;
  if (which === 'first') {
    if (S.startTime !== S.dataset.first) { S.startTime = S.dataset.first; await loadSpan({}); }
    else await show(0);
    return;
  }
  const last = clampTs(shiftTs(S.dataset.last, -S.spanMin), S.dataset.first, S.dataset.last);
  if (S.startTime !== last) { S.startTime = last; await loadSpan({}); }
  await show(S.frames.length - 1);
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
      const next = S.pos + 1;
      if (next >= S.frames.length) {
        if (S.posEnd >= S.total) { setPlaying(false); return; }   // 数据到头了
        scrollSpan(1);                                            // 接下一段继续播
        return;
      }
      show(next);
    }, ms);
  }
}

function cycleSpeed() {
  S.speed = S.speed === 0.5 ? 1 : S.speed === 1 ? 2 : S.speed === 2 ? 4 : 0.5;
  $('btn-speed').textContent = S.speed.toFixed(1) + '×';
  if (S.playing) setPlaying(true);
}

function onKey(e) {
  // SELECT 有方向键语义；INPUT 是新增的开始时间选择器 —— 在里面敲空格/方向键
  // 绝不能触发切帧或播放，否则改个时间就会顺带把时间轴动掉。
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;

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
    case 'Home':       e.preventDefault(); setPlaying(false); jumpEdge('first'); break;
    case 'End':        e.preventDefault(); setPlaying(false); jumpEdge('last'); break;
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
      // 下排画的是**天气现象**（取自 METAR），用自己的浅蓝/橙色，不套红黄绿
      ph: (snap.decision.phenomenon || {}).state || 'unknown',
      rule: snap.decision.rule.level,
      gap: (snap.stream || {}).gap_min || 0,
    });
    if (S.liveSnaps.length > 400) S.liveSnaps.shift();
    renderAll(true);
  });
  es.onerror = () => {
    // EventSource 会自动重连；这里只提示
    const p = $('pulse');
    if (p) { p.className = 'pulse idle'; p.textContent = '○ 连接中断，重连中'; }
  };

  // 让服务端开始推（幂等）。**从当前所在的那一帧起推** —— 不传 from_pos 就会
  // 从数据集第 0 帧（2025-02-20）开始，与用户刚在看的时间完全脱节。
  liveControl('start', { icao: S.icao, from_pos: liveFromPos() });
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
  // 全量数据下这一步必须**先把片段挪过去**：实时停在第 20000 帧时，
  // 时间轴若还停在 2 月那一段，`findIndex` 找不到该帧、会静默落到别的帧上。
  const liveIdx = S.snap && S.snap.frame ? S.snap.frame.index : null;
  const liveTs = S.snap && S.snap.frame ? S.snap.frame.timestamp : null;
  if (liveTs && S.dataset) {
    // 片段末尾往里留一个步长，保证实时那一帧落在片段内
    const stepMin = S.dataset.step_min || 15;
    S.startTime = clampTs(shiftTs(liveTs, -(S.spanMin - stepMin)),
                          S.dataset.first, S.dataset.last);
  }
  await selectAirport(S.icao, { fetch: liveIdx === null || liveIdx === undefined,
                                absPos: liveIdx });
  if (liveIdx === null || liveIdx === undefined) {
    // 实时还没推过任何一帧：退回到第一个关注帧附近
    await show(S.bookmarks.length ? Math.max(0, S.bookmarks[0] - 3) : 0);
  }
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
     ${(f.dropped ? `<span class="li" style="color:var(--danger)">⚠ 已丢帧 <b>${f.dropped}</b>` +
       `（客户端消费过慢）</span>` : '')}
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
      `fill="${phColor(f.ph)}" opacity="${last ? 1 : 0.55}"/>`;
  }

  // 最后一条到达线的标记
  const cur = snaps[n - 1];
  s += `<polygon points="${x(n - 1) - 7},${padT - 6} ${x(n - 1) + 7},${padT - 6} ${x(n - 1)},${padT + 2}" fill="#3B9DFF"/>`;
  s += `<text x="${x(n - 1)}" y="${H - 4}" text-anchor="middle" fill="#E6EDF3" font-size="10">${esc(cur.timestamp)}</text>`;
  s += `<text x="${padL}" y="${H - 4}" fill="#8B98A5" font-size="10">${esc(snaps[0].timestamp)}</text>`;
  s += `<text x="${padL}" y="${padT - 10}" fill="#8B98A5" font-size="10">上排 = 运行限制　下排 = 天气现象　共 ${n} 帧（按到达顺序等距）</text>`;
  s += `</svg>`;
  host.innerHTML = s;

  attachTip(host.querySelector('svg'),
    `<span class="t-src">实时流时间轴</span><br>` +
    `横轴是<b>到达顺序</b>，不是等距时间 —— 因为两次观测的真实间隔并不均匀。<br>` +
    `上排圆点 = 运行限制等级（红黄绿三档），下排 = 天气现象（浅蓝=良好 / 橙=有现象或不明）。<br>` +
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
    // 片段有界（全量数据每机场 27101 帧），所以除了绝对序号，也报当前片段的范围，
    // 免得把"帧 700/27101"误读成"数据只有 700 帧"。
    const seg = (S.posStart !== S.posEnd)
      ? `　片段 ${S.posStart + 1}–${S.posEnd}` : '';
    $('chip-frame').textContent =
      `帧 ${f.pos + 1}/${f.total}${seg}　${f.icao} · ${f.num_runways} 跑道`;
    $('chip-frame').className = 'chip on';
  }

  // 数据段：train / val / test。三份的用途与评价口径不同，必须能分辨
  const split = (S.mode === 'live') ? '' : (S.frames[S.pos] && S.frames[S.pos].split) || '';
  $('chip-split').textContent = split ? `数据段 ${split}` : '数据段 —';
  $('chip-split').className = 'chip' + (split ? ' on' : '');

  const rl = S.mode === 'live'
    ? (S.snap.decision.rule.level ?? -1)
    : (S.frames[S.pos] ? S.frames[S.pos].rule_level : -1);
  $('chip-rule').textContent = `规则 ${S.meta.risk_levels[rl] ?? '—'}`;
  $('chip-rule').className = 'chip on';

  const ph = S.snap.decision.phenomenon || {};
  // 只放现象名，不再加"天气"前缀 —— 名字本身已经带了（"天气良好"/"天气现象不明"），
  // 否则会显示成"天气 天气良好"。
  $('chip-model').textContent = ph.label || '—';
  // 用天气现象自己的色（浅蓝/橙），**不套红黄绿** —— 那是运行限制的轴
  $('chip-model').style.color = phColor(ph.state);
  $('chip-model').className = 'chip on';
  $('chip-model').setAttribute('data-tip',
    `取自 <b>METAR 实测报文</b>${ph.note ? '：' + esc(ph.note) : ''}。<br>` +
    `它回答「<b>现在是什么天气</b>」，与左边的「<b>是否越过运行限制</b>」<b>不是同一个问题</b>，` +
    `两者不一致属正常。`);

  const c = $('chip-contig');
  const gap = S.mode === 'live' ? ((S.snap.stream || {}).gap_min ?? 0) : f.gap_min;
  if (gap > S.meta.gap_threshold_min) {
    c.textContent = `间隔 ${gap} min`;
    c.className = 'chip warn';
    c.setAttribute('data-tip', `本次观测与上一次相隔 <b>${gap} 分钟</b>。<br>` +
      `全量数据是<b>连续 15 分钟序列</b>，正常应为 15 分钟；超过 `
      + `${S.meta.gap_threshold_min} 分钟说明这一段采样有间断，窗口会整体跳变，` +
      `时间轴上以斜纹标出。`);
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

/** 输入体检警示条 —— 数据坏了就必须显眼。
 *
 * 判级在服务端被**跳过**（等级置 -1「未标注」），这里让它在界面上不可忽略。
 * 之前抽屉里写着「缺测一律显式标注」，而代码里既没有缺测检测、也没有任何警示 ——
 * 这条是承诺与实现不符，比功能弱更严重。
 */
function renderDataWarning() {
  const el = $('data-warn');
  if (!el) return;
  const q = (S.snap && S.snap.frame && S.snap.frame.data_quality) || null;
  if (!q || q.ok !== false) { el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `<b>⚠ 输入体检未通过 —— 本帧模型未参与推理，等级为「未标注」</b>　` +
    `${esc((q.issues || []).join('；'))}` +
    `<span class="dim">　（判级被跳过，而不是给出一个看起来正常的等级）</span>`;
}

function renderAll(animated, hasSnap) {
  if (!S.snap && !hasSnap) return;
  // 警示条排在最前：即使后面某个面板渲染抛错，它也必须先出来
  safeRender('dataWarn', renderDataWarning);
  safeRender('topbar', renderTopbar);
  safeRender('decision', () => renderDecision(animated ? S.lastLevel : null));
  // 跳变闪烁跟的是**规则口径**等级（三档、可核对），不是模型的二值概率
  const prevLevel = S.snap && S.snap.decision ? S.snap.decision.rule.level : undefined;
  if (prevLevel !== undefined) S.lastLevel = prevLevel;
  safeRender('runways', renderRunways);
  safeRender('skillLine', renderSkillLine);
  safeRender('fcReasons', renderForecastReasons);
  safeRender('attribution', renderAttribution);
  safeRender('crosswind', renderCrosswindChart);
  safeRender('timeline', () => (S.mode === 'live' ? renderLiveTimeline() : renderTimeline()));
  safeRender('series', renderSeries);
  safeRender('liveInfo', renderLiveInfo);
}

// ------------------------------------------------------------------ ② 主判定卡

function renderDecision(prevLevel) {
  const d = S.snap.decision;
  const r = d.rule;

  const card = $('risk-card');
  card.style.borderLeftColor = levelColor(r.level);
  $('risk-icon').style.color = levelColor(r.level);
  $('risk-icon').textContent = levelIcon(r.level);
  $('risk-name').style.color = levelColor(r.level);
  $('risk-name').textContent = r.name;
  $('risk-source').textContent = r.source;

  attachTip(card,
    `<span class="t-src">规则口径（物理阈值，不经过模型）</span><br>` +
    `答的是「<b>是否越过运行限制</b>」：侧风 / 风速 / 能见度 / 云高。<br>` +
    `全部为确定性计算 —— 换任何推理后端，这一格都不变。<br>` +
    `阈值当前为<b>占位值</b>，上生产前须替换为机场实际运行标准。`);

  // 触发原因
  const rr = $('rule-reasons');
  rr.innerHTML = '';
  (r.reasons || []).forEach((t) => {
    const div = document.createElement('div');
    div.textContent = '· ' + t;
    attachTip(div, `<span class="t-src">规则口径触发原因（物理量）</span><br>${esc(t)}`);
    rr.appendChild(div);
  });

  // 运行限制 与 天气现象：并列展示，不做一致性推断
  $('dual-rule').textContent = r.name;
  $('dual-rule').style.color = levelColor(r.level);

  const ph = d.phenomenon || {};
  const pv = $('dual-phenomenon');
  pv.textContent = ph.label || '—';
  pv.style.color = phColor(ph.state);
  $('dual-phenomenon-note').textContent = ph.note || '';
  attachTip($('cell-phenomenon'),
    `<span class='t-src'>天气现象怎么来的</span><br>` +
    `现象名取自 <b>METAR 实测报文</b>（天气码 ${num(ph.code, 0)}` +
    `${ph.abbrev ? ' = ' + esc(ph.abbrev) : ''}），<b>是报告不是预测</b> —— ` +
    `分类头是二分类的，本来就分不出雨 / 雾 / 霾。<br>` +
    (ph.state === 'normal'
      ? `不利迹象 ${num(ph.p_adverse, 3)}，低于提示线 ${num(ph.p_hint, 2)} → 显示“天气良好”。`
      : ph.state === 'adverse'
        ? `METAR 报了具体现象，按原样显示，未做任何推断。`
        : `METAR 未报不利现象，但不利迹象 ${num(ph.p_adverse, 3)} 超过提示线 ` +
          `${num(ph.p_hint, 2)} → 不报“良好”，改说“不明”。`) +
    `<br><span style='color:#FFB020'>⚠ 提示线是占位值</span>：该模型的输出量程远低于 0.5` +
    `（实测 400 帧中位 0.05、最大 0.54），拿 0.5 当门槛会让 99% 的帧都显示“良好”。`);

  const v = $('verdict');
  v.className = 'verdict';
  v.textContent = '两者答不同问题 · 不一致属正常，不作置信度推断';
  attachTip(v,
    `<span class="t-src">为什么不做一致性推断</span><br>` +
    `一边问「<b>是否越过运行限制</b>」（侧风/风速/能见度/云高，物理阈值）。<br>` +
    `另一边问「<b>现在是什么天气</b>」，取自 <b>METAR 实测报文</b>（雨/雾/霾…）。<br>` +
    `两者不是对同一问题的两次独立测量，所以「一致」不能当置信度、「不一致」也不是异常。<br>` +
    `实测就有「风已到大风级别、而 METAR 报的是良好天气」的帧 —— 两者都对。`);

  $('action').textContent = d.action || '—';

  // METAR
  const w = d.weather;
  const kv = $('weather');
  const rows = [
    ['天气码', w.weather_code_id, 'METAR 全球天气词表编号（21 类词表；本数据实测仅出现 <GOOD_WX>/RA/BR/HZ）'],
    ['天空状况', w.sky_condition, 'sky_condition 类别码（本数据实测恒为 0，无信息）'],
    ['能见度', num(w.visibility_mi, 2) + ' mi', '由数据自带的 <b>exo_scaler</b> 反标准化回物理量（英里）。上限 6.21 mi = 10 km = CAVOK 标准，可交叉验证单位。'],
    ['云高', num(w.cloud_height_ft, 0) + ' ft', '反标准化时带 <b>log1p</b> 逆变换：x = expm1(z·σ+μ)。上限 10000 ft。'],
    ['阵风', w.has_gust ? '有' : '无', 'gust_speed 字段实测恒为 0，不可用；阵风信息以 has_gust 为准。<b>注意 val/test 里 has_gust 恒为 0</b>，只在 train 出现。'],
    ['CAVOK', w.is_cavok ? '是' : '否', 'CAVOK = 能见度 ≥10 km、无低于 5000 ft 的云、无显著天气。<b>它不含风</b> —— 所以规则口径只用它豁免能见度 / 云高两项，风速与侧风仍照常判定。（曾经写成"直接判正常"的全局短路，结果 30 m/s 强风被显示成正常。）'],
  ];
  kv.innerHTML = '';
  for (const [k, val, tip] of rows) {
    const div = document.createElement('div');
    div.innerHTML = `<span class="k">${k}</span><span class="v">${esc(val)}</span>`;
    attachTip(div, `<span class="t-src">METAR 观测</span><br>${tip}<br>实测值：<b>${esc(val)}</b>`);
    kv.appendChild(div);
  }

  renderLatency();

  // 等级跳变闪烁
  if (prevLevel !== null && prevLevel !== undefined && prevLevel !== r.level) {
    card.classList.remove('flash');
    void card.offsetWidth;
    card.classList.add('flash');
  }
}

function renderLatency() {
  const el = $('latency');
  if (!S.latency) { el.textContent = '尚未预热该机场（首次请求会逐帧推理）'; return; }
  const s = S.latency.stats || {};
  const b = S.latency.backend || {};
  const dev = (b.device || 'cpu').toUpperCase();
  const online = s.online_p50_ms;
  el.innerHTML =
    // 在线时延（batch=1）放第一位 —— 这是"来一帧算一帧"的真实口径
    (online === undefined || online === null ? '' :
      `<div data-tip="<b>在线时延 = batch=1 逐帧推理</b>，即「来一帧算一帧」的真实单帧口径。<br>` +
      `逐帧测 ${s.online_n} 次，丢掉第 1 次（避免惰性初始化混入）。">` +
      `在线 p50 <b>${num(online, 1)}</b> · p95 <b>${num(s.online_p95_ms, 1)}</b> ms` +
      `　<span class="dim">batch=1 · n=${s.online_n}</span></div>`) +
    // 摊薄值单列，并说明它明显更小，避免被当成单帧时延
    `<div data-tip="面板预热与切帧查表走的是 batch=${S.latency.batch_size}，` +
    `所以这组是<b>摊薄后</b>的单样本时延，<b>明显小于</b>在线时延。<br>` +
    `两个口径都给，免得把摊薄值当成单帧时延报出去。">` +
    `预热摊薄 p50 <b>${num(s.p50_ms, 1)}</b> · p95 <b>${num(s.p95_ms, 1)}</b> ms` +
    `　<span class="dim">batch=${S.latency.batch_size} · n=${s.n ?? '—'}</span></div>` +
    `<div class="dim">${dev} · torch ${esc(b.torch_version || '—')} · ` +
    `${(b.num_parameters || 0).toLocaleString()} 参数` +
    `${b.cuda_available ? '' : ' · 无 GPU'}</div>`;
}

// ------------------------------------------------------------------ ② 跑道表（含风场预报）

/** 技巧分行 —— 一行说完，细节在 tooltip 里。
 *
 * 预报是**残差在 persistence 之上**（修正分支初始化为 0），所以"比沿用上一观测更差"
 * 结构上不可达。这一行是使用者判断"该信多少"的唯一依据，必须常驻可见。
 */
function renderSkillLine() {
  const host = $('forecast-skill');
  if (!host) return;
  const sk = ((S.meta.model || {}).forecast_skill) || {};
  const sm = sk.skill_vs_persistence || {};
  const mdl = sk.model_mae_ms || {};
  const pers = sk.persistence_mae_ms || {};
  const hs = (S.meta.model || {}).horizons || Object.keys(sm);

  const items = hs.map((h) => {
    const s = sm[String(h)];
    const pct = (s === null || s === undefined) ? '—'
      : ((s >= 0 ? '+' : '') + (s * 100).toFixed(1) + '%');
    const cls = (s === null || s === undefined) ? 'flat' : (s > 0.05 ? 'ok' : (s < -0.02 ? 'bad' : 'flat'));
    return `<span class="sk-item ${cls}">T+${h} <b>${pct}</b></span>`;
  }).join('<span class="dim"> · </span>');

  host.innerHTML = `<span class="sk-lb">预报技巧</span>${items}` +
    `<span class="dim">　vs persistence（离线验证）</span>`;

  attachTip(host,
    `<span class="t-src">为什么给技巧分</span><br>` +
    `风场预报头输出 <b>persistence + 修正</b>，修正分支最后一层初始化为 0 —— ` +
    `训练起点<b>就是</b>"沿用上一观测"，"比它更差"结构上不可达。<br>` +
    `T+1（15 min）与 persistence 打平：15 分钟的风自相关极高，这是物理硬边界，不是模型缺陷。<br>` +
    `T+4 / T+8 有约 20% 正技巧；` +
    `<span style='color:#FFB020'>⚠ 但 RMSE 在这两档比 persistence 差 2~8%</span>（尾部更重）。<br>` +
    `MAE（m/s）模型 / persistence：` +
    hs.map((h) => `T+${h} ${num(mdl[String(h)], 3)} / ${num(pers[String(h)], 3)}`).join(' · ') + `<br>` +
    `<span class="dim">技巧分为离线验证值（完整 Aero-Task test，n=105508，逐跑道）；` +
    `本服务不重算，故属外部事实而非服务端推导值。${esc(sk.caveat || '')}</span>`);
}

/** 各预报时程的触发原因 —— 每个时程一行，不堆面板。 */
function renderForecastReasons() {
  const host = $('forecast-reasons');
  if (!host) return;
  const fo = S.snap.forecast || {};
  const hs = fo.horizons || [];
  if (!hs.length) { host.innerHTML = ''; return; }
  host.innerHTML = hs.map((h) =>
    `<div class="fz"><span class="fz-lb" style="color:${levelColor(h.level)}">` +
    `${esc(h.label)} ${esc(h.level_name)}</span>` +
    `<span class="fz-tx" data-tip="${esc((h.reasons || []).join('；'))}">` +
    `${esc((h.reasons || []).join('；') || '无触发项')}</span></div>`).join('');
}

// ------------------------------------------------------------------ ③ 跑道表

function renderRunways() {
  const box = $('runways');
  if (!box) return;
  const rows = S.snap.runways || [];
  const fo = S.snap.forecast || { horizons: [] };
  const levels = S.meta.risk_levels || [];

  const cols = [{ label: '此刻', minutes: 0, level: S.snap.decision.rule.level, rows }]
    .concat((fo.horizons || []).map((h) => ({
      label: h.label, minutes: h.minutes, level: h.level, rows: h.runways,
    })));

  /** 一格只留两个数（风 / 侧风，预报格再带 Δ），细节全进 tooltip。 */
  const cell = (r, isNow) => {
    if (!r) return '<div class="rw-cell dim">—</div>';
    const over = r.over_danger ? ' over' : (r.over_restricted ? ' warn' : '');
    // 侧风与风速**分开着色**：风与跑道近乎对齐时侧风很小（实测 30 m/s 顶风只对应
    // 5.2 m/s 侧风），只按侧风着色会让"大风"完全看不见。危害里这两项是两回事。
    const cw = r.over_danger_crosswind ? ' cx-over'
      : (r.over_restricted_crosswind ? ' cx-warn' : '');
    const wd = r.over_danger_wind ? ' wd-over'
      : (r.over_restricted_wind ? ' wd-warn' : '');
    const d = (v) => (v === null || v === undefined || v === 0) ? ''
      : `<span class="d ${v > 0 ? 'up' : 'dn'}">${v > 0 ? '+' : ''}${num(v, 1)}</span>`;
    const marks = [];
    if (r.over_danger_wind) marks.push('风速 ≥ 危险阈值');
    else if (r.over_restricted_wind) marks.push('风速 ≥ 受限阈值');
    if (r.over_danger_crosswind) marks.push('侧风 ≥ 危险阈值');
    else if (r.over_restricted_crosswind) marks.push('侧风 ≥ 受限阈值');
    // ⚠ 提示文本写在**属性值**里，内部一律单引号 —— 属性由双引号定界，
    // 里面再出现双引号会提前闭合属性、把尾巴当正文渲染出来。
    const tip = `<span class='t-src'>物理计算（不经过模型）` +
      `${isNow ? ' · 实测风场' : ' · 风场来自预报'}</span><br>` +
      `跑道 ${esc(r.designator)}，真方位 ${num(r.heading_true_deg, 1)}°<br>` +
      `风速 ${num(r.wind_speed, 2)} m/s（阈值 ${num(r.threshold_wind_restricted, 1)} / ` +
      `${num(r.threshold_wind_danger, 1)}，严重度 ${num(r.wind_ratio, 3)}）<br>` +
      `侧风 ${num(r.abs_crosswind, 2)} m/s（阈值 ${num(r.threshold_restricted, 1)} / ` +
      `${num(r.threshold_danger, 1)}，严重度 ${num(r.crosswind_ratio, 3)}）<br>` +
      `风向 ${num(r.wind_dir, 1)}° · 顶风 ${num(r.headwind, 1)} · ` +
      `顺风 ${num(r.tailwind, 1)} m/s<br>` +
      (marks.length ? `<b style='color:#FF4D4F'>越限：${marks.join('；')}</b><br>` : '') +
      (isNow ? '' : `相对此刻：Δ侧风 ${num(r.crosswind_delta, 1)} · ` +
        `Δ风速 ${num(r.wind_speed_delta, 1)} m/s<br>`) +
      `${r.verified ? '' : "<span style='color:#FFB020'>⚠ 跑道方位未按 AIP 核实</span>"}`;
    return `<div class="rw-cell${over}" data-tip="${tip}">` +
      `<span class="rw-wd${wd}">风 <b>${num(r.wind_speed, 1)}</b></span>` +
      `<span class="rw-cx${cw}">侧 <b>${num(r.abs_crosswind, 1)}</b>` +
      `${isNow ? '' : d(r.crosswind_delta)}</span></div>`;
  };

  let h = '<div class="rw-row rw-head"><div class="rw-id">跑道</div>' + cols.map((c) =>
    `<div class="rw-hd"><span>${esc(c.label)}` +
    (c.minutes ? `<span class="dim"> ${c.minutes}min</span>` : '') + '</span>' +
    `<span class="lv" style="background:${levelColor(c.level)}">` +
    `${esc(levels[c.level] || '—')}</span></div>`).join('') + '</div>';

  for (let i = 0; i < rows.length; i++) {
    const r0 = rows[i] || {};
    h += `<div class="rw-row${S.selectedRunway === r0.index ? ' sel' : ''}" data-rw="${r0.index}">` +
      `<div class="rw-id">${esc(r0.designator || '#' + i)}` +
      `<span class="sub">${r0.heading_true_deg === null ? '缺方位角'
        : num(r0.heading_true_deg, 0) + '°'}</span></div>` +
      cols.map((c, ci) => cell(c.rows[i], ci === 0)).join('') + '</div>';
  }
  box.innerHTML = h;

  // 点跑道行 → 只看该跑道的归因（事件委托，不给每行挂 handler）
  box.querySelectorAll('.rw-row[data-rw]').forEach((el) => {
    el.onclick = () => {
      const idx = Number(el.getAttribute('data-rw'));
      S.selectedRunway = (S.selectedRunway === idx) ? null : idx;
      renderRunways(); renderAttribution();
    };
  });

  const head = box.querySelector('.rw-head');
  if (head) attachTip(head,
    `<span class='t-src'>列口径</span><br>` +
    `<b>此刻</b>：窗口最后一个时间步的实测风场。<br>` +
    `<b>T+1 / T+4 / T+8</b>：预报头输出的风场（15 / 60 / 120 min），` +
    `再经<b>同一套</b>物理分解与阈值判级。<br>` +
    `每格 Δ 是相对此刻的变化。<br>` +
    `<span style='color:#FFB020'>⚠ 预报时程的能见度 / 云高沿用当前观测</span>（模型不预报它们），` +
    `故那一列的等级是「预报风场 + 当前能见度/云高」的混合量。`);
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

/** 时间轴：小跨度逐帧画点，大跨度按**像素列聚合**。
 *
 * 为什么必须聚合：全量数据一段 7 天就是 673 帧，30 天 2881 帧。旧实现把每帧都
 * 画成 band + circle（约 3 个节点/帧），27101 帧会有 ~8 万个 SVG 节点，
 * 布局与绘制直接卡死，而且点间距不足 1 px、只会糊成一片。
 * 聚合成"每列取最坏等级"之后，节点数与跨度无关（约等于像素宽度），
 * 而且在一列里**危险优先**，长跨度下反而更容易看出危险时段。
 */
function renderTimeline() {
  const host = $('timeline');
  if (!S.frames.length) return;
  const W = chartWidth(host);
  if (W < MIN_CHART_W) return;
  const H = 96;
  const padL = 10, padR = 10, padT = 22, laneH = 30;

  const n = S.frames.length;
  const inner = Math.max(1, W - padL - padR);
  const x = (i) => padL + inner * (n === 1 ? 0.5 : i / (n - 1));
  const ruleY = padT + laneH * 0.5;
  const perFrame = n <= 1 || inner / (n - 1) >= 4;   // 每帧 ≥ 4 px 才逐帧画

  let s = `<svg width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;

  if (perFrame) {
    // 规则口径：连续段画带（按实际采样点连接），间断处画斜纹
    for (let i = 1; i < n; i++) {
      const a = S.frames[i - 1], b = S.frames[i];
      if (!b.contiguous) continue;
      if (a.rule_level !== b.rule_level) continue;
      s += `<rect x="${x(i - 1).toFixed(1)}" y="${ruleY - 5}" width="${Math.max(0, x(i) - x(i - 1)).toFixed(1)}" ` +
        `height="10" fill="${levelColor(a.rule_level)}" opacity="0.55"/>`;
    }
    for (let i = 1; i < n; i++) {
      if (S.frames[i].contiguous) continue;
      const w = Math.max(4, x(i) - x(i - 1));
      s += `<rect x="${x(i - 1).toFixed(1)}" y="${ruleY - 5}" width="${w.toFixed(1)}" height="10" fill="url(#hatch)"/>`;
    }
    for (let i = 0; i < n; i++) {
      const f = S.frames[i];
      const c = levelColor(f.rule_level);
      s += `<circle cx="${x(i).toFixed(1)}" cy="${ruleY}" r="${i === S.pos ? 5 : 3}" ` +
        `fill="${c}" stroke="${i === S.pos ? '#E6EDF3' : 'none'}" stroke-width="1.5"/>`;
    }
    for (const p of S.bookmarks) {
      s += `<text x="${x(p).toFixed(1)}" y="${padT - 8}" text-anchor="middle" fill="#FF4D4F" font-size="11">▲</text>`;
    }
  } else {
    // 按像素列聚合：一列里取**最坏**等级，危险优先，其次受限
    const cols = Math.max(1, Math.floor(inner));
    const colW = inner / cols;
    const colOf = (i) => clamp(Math.floor((x(i) - padL) / colW), 0, cols - 1);
    const worst = new Int8Array(cols).fill(-1);
    const hatch = new Uint8Array(cols);
    const mark = new Uint8Array(cols);
    for (let i = 0; i < n; i++) {
      const f = S.frames[i];
      const c = colOf(i);
      if (f.rule_level > worst[c]) worst[c] = f.rule_level;
      if (!f.contiguous) hatch[c] = 1;
      if (f.danger_bookmark) mark[c] = 1;
    }
    for (let c = 0; c < cols; c++) {
      const x0 = padL + c * colW;
      const wpx = Math.ceil(colW) + 0.5;
      // 未标注（-1）用灰，绝不落进"正常"的绿色 —— 那会把坏数据画成好消息
      s += `<rect x="${x0.toFixed(1)}" y="${ruleY - 5}" width="${wpx}" height="10" ` +
        `fill="${levelColor(worst[c])}" opacity="${worst[c] >= 0 ? 0.75 : 0.35}"/>`;
      if (hatch[c]) {
        s += `<rect x="${x0.toFixed(1)}" y="${ruleY - 5}" width="${wpx}" height="10" fill="url(#hatch)"/>`;
      }
      if (mark[c]) {
        s += `<rect x="${(x0 + colW / 2 - 1).toFixed(1)}" y="${padT - 12}" width="2" height="7" fill="#FF4D4F"/>`;
      }
    }
  }

  // 天气现象：当前帧。它只有两态（有/无具体天气现象），故画二值色；
  // 三档（红黄绿）是运行限制那条轴的事（上方色带），两者不共用颜色。
  const phState = (S.snap && S.snap.decision.phenomenon)
    ? S.snap.decision.phenomenon.state : 'unknown';
  if (S.snap) {
    s += `<line x1="${x(S.pos).toFixed(1)}" y1="${padT - 14}" x2="${x(S.pos).toFixed(1)}" y2="${ruleY + 9}" ` +
      `stroke="#E6EDF3" stroke-width="1" opacity="0.5"/>`;
    s += `<polygon points="${x(S.pos) - 6},${ruleY + 16} ${x(S.pos) + 6},${ruleY + 16} ${x(S.pos)},${ruleY + 24}" ` +
      `fill="${phColor(phState)}"/>`;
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
    const i = n === 1 ? 0 : Math.round((cx - padL) / (inner / (n - 1)));
    setPlaying(false);
    show(clamp(i, 0, n - 1));
  };

  const seg = `本段 ${esc(S.frames[0].timestamp)} → ${esc(S.frames[n - 1].timestamp)}` +
    `（${n} 帧，${S.posStart}–${S.posEnd - 1} / 共 ${S.total} 帧）`;
  attachTip(svg,
    `<span class="t-src">时间轴</span><br>` +
    `底色带 = <b>运行限制</b>（物理阈值判定，红黄绿三档）；三角标记 = <b>天气现象</b>` +
    `（取自 METAR 报文，浅蓝=良好 / 橙=有现象或不明）。<br>` +
    seg + `<br>` +
    (perFrame
      ? `圆点 = 实际采样帧（每帧 ≥ 4 px，逐帧绘制）。<br>`
      : `<b>已按像素列聚合</b>：每列取该列内<span style="color:#FF4D4F">最坏</span>等级，` +
        `红色小块 = 该列内有危险帧。<br>`) +
    `<span style="color:#FFB020">斜纹区 = 相邻采样间隔 &gt; ${S.meta.gap_threshold_min} 分钟，不是连续序列。</span><br>` +
    `点击任意位置可跳帧；改顶栏的开始时间/跨度可换一段。`);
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
    `这是连续观测，窗口内部 96 个时间步一步不缺。<br>${esc(ser.source)}`;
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
  const dist = (d.risk_distribution && d.risk_distribution.counts) || {};
  const parts = [
    `数据 ${d.data_dir} · split=${d.split} · ${d.num_windows} 窗口`,
    `规则口径分布 正常 ${dist['正常'] ?? '—'} / 受限 ${dist['受限'] ?? '—'} / 危险 ${dist['危险'] ?? '—'}`,
    `模型 ${(m.model.num_parameters || 0).toLocaleString()} 参数 · ${m.model.device} · ` +
      `horizons ${(m.model.horizons || []).join('/')}`,
    `归一化 ${m.bounds_path ? '复用 train bounds' : '<span class="warn">未找到 bounds.json</span>'}`,
    '阈值表 v0 占位值（须替换为机场实际运行标准）',
    '口径：运行限制由物理阈值判定 · 天气现象取自 METAR 报文 · 跑道级细节为物理计算',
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
    <p>面板上并排的两格回答的是<b>两个不同的问题</b>，所以不能拿"是否一致"当可信度：</p>
    <table>
      <tr><td><b>运行限制</b></td><td>问「<b>是否越过运行限制</b>」<br>
        答：正常 / 受限 / 危险（三档，红黄绿）<br>
        依据：侧风 / 风速 / 能见度 / 云高的<b>物理阈值</b>，确定性计算，<b>不经过模型</b></td></tr>
      <tr><td><b>天气现象</b></td><td>问「<b>现在是什么天气</b>」<br>
        答：天气良好 / 雨 / 轻雾 / 霾 / …（浅蓝 / 橙）<br>
        依据：<b>METAR 实测报文</b>里的天气码 —— <b>是报告，不是预测</b></td></tr>
    </table>
    <div class="caveat">
      两者刻意用<b>不同的颜色</b>：红黄绿表示"运行限制的严重度"，浅蓝/橙只表示"有没有天气现象"，
      不是同一个轴，避免把"天气良好"的浅蓝读成安全通行证。<br>
      实测就有「风已到大风级别、而 METAR 报的是良好天气」的帧 —— 两者都对，只是问题不同。<br>
      <b>天气现象名不由模型给出</b>：分类头是二分类的（好天气 vs 其余），本来就分不出雨 / 雾 / 霾，
      硬让它猜等于编。它的输出只当一条<b>旁证</b> —— METAR 报良好而无"不利迹象"时才报"天气良好"，
      超过提示线就改说「天气现象不明」。<br>
      另注：该分类头其实主要是在<b>读 METAR</b>（只用 METAR 一类输入的 AUC 到 0.9993，单看能见度 0.946），
      因为 BR(雾)/HZ(霾) 本来就按能见度阈值定义 —— 所以它不是"从传感器识别天气"的证据。<br>
      <b>跑道级细节</b>（哪条跑道侧风超限）全部来自物理计算，不经过模型。
    </div>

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
      <b>采样密度（由服务端实测给出，界面不另写一份）：</b>
      ${esc(S.sampling || m.sampling || '')}<br>
      每个窗口内部的 96 个时间步都是真实观测，底部曲线取自这里。
    </div>

    <h3>风险阈值（占位值）</h3>
    <table>
      <tr><td>能见度 受限 / 危险</td><td>${th.vis_restricted_mi} / ${th.vis_danger_mi} mi</td></tr>
      <tr><td>云高 受限 / 危险</td><td>${th.ceiling_restricted_ft} / ${th.ceiling_danger_ft} ft</td></tr>
      <tr><td>侧风 受限 / 危险</td><td>${th.crosswind_restricted_ms} / ${th.crosswind_danger_ms} m/s</td></tr>
      <tr><td>风速 受限 / 危险</td><td>${th.wind_restricted_ms} / ${th.wind_danger_ms} m/s</td></tr>
      <tr><td>CAVOK 豁免能见度/云高</td><td>${th.cavok_skips_vis_ceiling}
        <span class="dim">（CAVOK 不含风，风速/侧风仍单独判定）</span></td></tr>
      <tr><td>阵风至少受限</td><td>${th.gust_at_least_restricted}</td></tr>
      <tr><td>「天气现象不明」提示线</td><td>不利迹象 ≥ ${th.adverse_hint_p}
        <span class="dim">（不能用 0.5：该头量程实测中位 0.05、最大 0.54）</span></td></tr>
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
      <tr><td>参数量（两个头合计）</td><td>${(m.model.num_parameters || 0).toLocaleString()}</td></tr>
      <tr><td>风险分类头</td><td>${esc(m.model.risk_checkpoint || '—')}</td></tr>
      <tr><td>风场预报头</td><td>${esc(m.model.forecast_checkpoint || '—')}</td></tr>
      <tr><td>预报时程</td><td>${(m.model.horizons || []).join(' / ')} 步 × ${m.model.step_minutes ?? '?'} min</td></tr>
      <tr><td>归一化参数</td><td>${esc(m.bounds_path || '未找到 bounds.json')}</td></tr>
      <tr><td>物理归因</td><td>${m.model.attribution ? '启用（不经过模型）' : '关闭'}</td></tr>
    </table>
    <div class="caveat">
      两个头装在<b>两个 checkpoint</b> 里（分两阶段训练：预报阶段的分类头从未训练，风险阶段的模型没有预报头），
      推理时各司其职。合并权重会让某一侧的编码器被另一侧的训练目标覆盖，结果无法解释。
    </div>
    ${m.bounds_warning ? `<div class="caveat">${esc(m.bounds_warning)}</div>` : ''}

    <h3>风场预报（唯一的"预测"功能）</h3>
    <p>预报头输出 <b>persistence + 修正</b>，修正分支的最后一层<b>初始化为 0</b>。所以训练起点
       <b>就是</b>"沿用上一观测"，"比 persistence 更差"在结构上不可达 —— 这条性质来自参数化，不是调参。</p>
    <table>
      <tr><td>技巧分（vs persistence）</td><td>
        ${Object.entries((m.model.forecast_skill || {}).skill_vs_persistence || {})
          .map(([k, v]) => `T+${k}: <b>${v === null ? '—' : ((v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%')}</b>`)
          .join(' · ')}</td></tr>
      <tr><td>MAE（m/s，模型 / persistence）</td><td>
        ${Object.keys((m.model.forecast_skill || {}).model_mae_ms || {})
          .map((k) => `T+${k}: ${(m.model.forecast_skill.model_mae_ms)[k]} / ${(m.model.forecast_skill.persistence_mae_ms)[k]}`)
          .join(' · ')}</td></tr>
    </table>
    <div class="caveat">
      <b>T+1 与 persistence 打平（差 1.4%）</b>—— 15 分钟的风自相关极高，这是物理上的硬边界，
      不是模型缺陷。<b>T+4 / T+8 有约 20% 正技巧</b>。<br>
      ⚠ <b>RMSE 在 T+4/T+8 比 persistence 差 2~8%</b>（MAE 大幅改善但尾部更重）。<br>
      技巧分为<b>离线验证值</b>（完整 Aero-Task test，n=105508，逐跑道）；本服务<b>不重算</b>，
      属外部事实而非服务端推导值。<br>
      预报时程的<b>能见度 / 云高沿用当前观测</b>（模型不预报它们），故其等级是混合量。
    </div>

    <h3>坏数据与缺测（本服务<b>不提供</b>插补）</h3>
    <div class="caveat">
      <b>先纠正一处曾经写错的话</b>：本面板以前写"缺测一律显式标注"，但代码里<b>既没有缺测检测、
      也没有任何警示</b> —— 那是承诺与实现不符。现在改成下面这两条如实的说明。
    </div>
    <table>
      <tr><td>已发布数据里有没有缺测</td><td><b>没有</b>。实测 1,372,800 个值里
        <b>0 个 NaN/Inf</b>、<b>0 个整步全零</b>，各通道取值范围全部物理合理 ——
        "缺测"在这份数据里<b>没有形态</b>（没有填充值、没有哨兵值），所以无法据此造一个检测器。</td></tr>
      <tr><td>那本服务做什么</td><td><b>输入体检 + 拒绝推理</b>：查到形状不符、非有限值、
        跑道数越界、METAR 无法反算物理量中的任意一条 → <b>不判级</b>（等级显示「未标注」）
        并在界面顶部闪红条。跳过判级而不是给一个看起来正常的等级。</td></tr>
    </table>
    <div class="caveat">
      <b>插补功能不可用，所以也不做。</b>AeroWF 论文把"传感器可靠性"列为动机之一，官方代码也带掩码重建
      解码器，但实测它输给一行 forward-fill（沿用上一个观测值）：50% 随机点掩码下重建 MSE 0.068
      vs forward-fill 0.0047 —— <b>差 14 倍</b>，物理通道差 30 倍。原因在架构：重建解码器的输入是
      <b>每条跑道的一个全局向量</b>（时间轴在编码器出口的全局平均池化处被抹掉），物理上无法插值。<br>
      所以：若接入真实 AWOS 后出现<b>持续</b>缺测，当前系统只能做到"发现异常就弃判"，
      <b>不能补数</b>；要补数需要给解码器接 skip connection（未做）。竞赛大纲里
      "用模型自带的插补能力做前置补全"这条<b>没有证据支持</b>。
    </div>

    <h3>实测时延与量化（<code>scripts/bench.py</code>）</h3>
    ${(() => {
      const bn = m.bench;
      if (!bn) return '<div class="caveat">未找到 <b>scripts/bench.json</b> —— 先跑一次 ' +
        '<code>python scripts/bench.py</code>，本面板会自动读它（界面不写死数字）。</div>';
      const p = bn.paths || {};
      const live = m.model || {};
      // ⚠ bench 是**离线脚本**测的，可能跑在另一个解释器/设备上。不比对就直接展示，
      // 等于拿"另一套配置的数字"冒充本进程的性能 —— 实测本机就是这样：
      // bench 在 py3.8+CUDA(11.3ms) 上测，而服务跑在 py3.13+CPU(39.6ms) 上。
      const mismatch = [];
      if (bn.torch && live.torch_version && bn.torch !== live.torch_version) {
        mismatch.push(`torch ${esc(bn.torch)} vs 本进程 ${esc(live.torch_version)}`);
      }
      if (Boolean(bn.cuda_available) !== Boolean(live.cuda_available)) {
        mismatch.push(bn.cuda_available ? 'bench 在 GPU 上测、本进程跑在 CPU'
                                        : 'bench 在 CPU 上测、本进程跑在 GPU');
      }
      const flag = mismatch.length
        ? `<div class="caveat" style="border-color:#4a3316">⚠ <b>下表不是本进程的实测值</b>：` +
          `${mismatch.join('；')}。<br>请以左侧「推理时延」面板里<b>本进程自己测</b>的数字为准。</div>`
        : '';
      const row = (k, v, note) => v && v.p50_ms !== undefined
        ? `<tr><td>${k}</td><td>p50 <b>${v.p50_ms}</b> · p95 ${v.p95_ms} · p99 ${v.p99_ms} ms` +
          `　<span class="dim">${note}</span></td></tr>` : '';
      const ag = bn.agreement_int8_vs_cpu_fp32 || {};
      const agc = bn.agreement_cpu_vs_cuda || {};
      return flag + `<table>
        ${row('CUDA fp32', p.cuda_fp32, `batch=1 · ${esc(bn.gpu || '')}`)}
        ${row('CPU fp32', p.cpu_fp32, 'batch=1')}
        ${row('CPU INT8', p.cpu_int8, 'PyTorch 动态量化')}
        <tr><td>批量摊薄</td><td>${p.cuda_fp32_batched
          ? p.cuda_fp32_batched.p50_ms_per_sample + ' ms/样本（batch=' + p.cuda_fp32_batched.batch + '）'
          : '—'}　<span class="dim">面板预热口径，不是在线时延</span></td></tr>
        <tr><td>测量条件</td><td>${esc((bn.conditions || {}).timing || '—')}
          <span class="dim">${esc(bn.cpu || '')} · torch ${esc(bn.torch || '')}</span></td></tr>
        <tr><td>权重体积</td><td>${(bn.weights_mb || {}).risk} MB + ${(bn.weights_mb || {}).forecast} MB
          · ${(bn.parameters || 0).toLocaleString()} 参数（两个头合计）</td></tr>
      </table>
      <div class="caveat">
        <b>ONNX INT8 在本机不可行</b>：pip 走代理（ProxyError），<code>onnx</code>/<code>onnxruntime</code>
        均无法安装。改用 PyTorch 动态量化，实测结果如上 ——
        <b>${esc((p.cpu_int8 || {}).verdict || '未测')}</b>：它只量化 <code>nn.Linear</code>，
        注意力矩阵与 LayerNorm 仍是 fp32，本模型是 transformer 主导，省下的不够抵掉量化/反量化开销；
        且预报头输出的是<b>小量级残差</b>，压到 int8 会毁掉修正量
        （max|Δ预报风速| ${ag.max_abs_delta_forecast_wind_ms ?? '—'} m/s，
        判定翻转 ${ag.flag_flips ?? '—'}/${ag.n ?? '—'}）。<br>
        <b>故本终端默认走 CUDA fp32</b>；量化若要继续做，需要一台能装 onnxruntime 的机器，
        并注意同一处 <code>nn.TransformerEncoder</code> 快速路径冲突（见 bench.py 里的注释）。
      </div>
      ${agc.max_abs_delta_p_adverse !== undefined ? `<div class="caveat">
        CPU 与 CUDA 数值等价性：max|ΔP(不利)| ${agc.max_abs_delta_p_adverse}，
        判定翻转 ${agc.flag_flips}/${agc.n}，max|Δ预报风速| ${agc.max_abs_delta_forecast_wind_ms} m/s
        —— 无 GPU 时可放心降到 CPU 跑。
      </div>` : ''}`;
    })()}

    <h3>实时流（作为卖点的部分）</h3>
    <p>点顶栏 <b>实时</b> 按钮进入。工作方式是：观测逐个 push 进
       <b>LiveStreamSource</b> 的 96 步环形缓冲 → 攒满后产出一个窗口 →
       经 AeroWF <b>真实推理</b> → 通过 <b>Server-Sent Events</b> 推给浏览器。</p>
    <div class="caveat">
      <b>这是"历史回放 · 调度压缩"，不是在线 AWOS 接入。</b>
      观测取自已发布的<b>真实采样帧</b>（全量数据为连续 15 分钟序列），
      推送节奏可切到 <b>1:1 真实（15 min/条）</b>，压缩倍率在顶栏与下表如实标出。<br>
      进入实时（或点 <b>⟲ 重放</b>）时，服务端从<b>当前正在看的那一帧</b>开始推，
      不是从数据集第 0 帧重新开始 —— 否则刚在看 7 月台风，一进实时却跳回 2 月。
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
       <span style="color:#8B98A5">请确认服务已启动：<br>
       python -m web --data-dir data/finetune --split test</span>
     </div>`;
});
