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
  initViewTabs();
  initCollapsibleTimeline();
  startRadarLoop();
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
  renderMethod();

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
  if (r.sampling) S.sampling = r.sampling;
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
  prefetchMethodRef();          // 取"对比帧"（12 h 前）的序列，到了再重画一次方法示意
}

/** 取方法示意的对比帧：同机场、当前帧往前 48 个 15 分钟步（= 12 h）。
 *
 * 为什么不用"上一帧"：数据步长 15 min、窗口重叠 95/96，相邻两帧几乎相同，
 * 距离恒接近 0，画出来没有信息量。拉开 12 h 才有"同一地点、天气不同"的对照意义 ——
 * 正是论文 Figure 1 里 Stormy I / Stormy II 的关系。
 * 为什么不写在 renderMethod 里：renderAll 是同步的，而取帧要走网络。
 */
let refFetching = null;
let refFrameKey = null;
let refSeries = null;
let refStamp = '';

async function prefetchMethodRef() {
  if (!S.frames.length || !S.frames[S.pos]) return;
  const key = S.icao + '#' + S.frames[S.pos].index;
  if (key === refFrameKey) return;                 // 同一帧不重复取
  refFrameKey = key;
  const refIdx = Math.max(0, S.pos - 48);
  if (refIdx === S.pos) { refSeries = null; return; }
  const abs = S.frames[refIdx].index;
  try {
    let snap = S.snapCache.get(abs);
    if (!snap) {
      snap = await api(`/api/snapshot?icao=${S.icao}&i=${abs}`);
      S.snapCache.set(abs, snap);
    }
    refSeries = del(((snap.history || {}).series || {}).wind_speed || []);
    refStamp = ((snap.history || {}).series || {}).start || '';
    // 期间用户可能又切了帧；只在仍是同一帧时重画
    if (S.frames[S.pos] && String(S.frames[S.pos].index) === key.split('#')[1]) {
      safeRender('method', renderMethod);
    }
  } catch (err) {
    refSeries = null;
  }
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
    // window-span（「窗口 … → …」小灰字）已从顶栏移除：窗口起止在时间轴上可见。
    $('chip-frame').textContent =
      `tick ${st.ticks ?? 0}　缓冲 ${st.buffered ?? 0}/${st.seq_len ?? 96}`;
    $('chip-frame').className = 'chip on';
  } else {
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
  // 只放现象名，不再加"天气"前缀 —— 名字本身已经带了（"天气良好"/"特殊天气"），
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
  safeRender('atcDecision', renderAtcDecision);
  safeRender('runwayRadar', renderRunwayRadar);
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
  safeRender('method', renderMethod);
  safeRender('liveInfo', renderLiveInfo);
}

// ------------------------------------------------------------------ ATC 跑道智能分配与雷达孪生

function renderAtcDecision() {
  const atc = S.snap ? S.snap.atc : null;
  if (!atc || atc.error) {
    if ($('atc-flow-val')) $('atc-flow-val').textContent = '未推导';
    if ($('atc-mode-badge')) $('atc-mode-badge').textContent = '常态运行';
    if ($('atc-summary')) $('atc-summary').textContent = atc && atc.error ? atc.error : '—';
    return;
  }

  // 1. 运行流向
  const flowVal = $('atc-flow-val');
  if (flowVal) flowVal.textContent = atc.recommended_flow || '常规运行流';

  // 2. 运行模式 Badge
  const now = atc.now || {};
  const badge = $('atc-mode-badge');
  if (badge) {
    badge.textContent = now.operational_mode_zh || '常态独立平行运行';
    badge.className = 'mode-badge ' + (now.operational_mode || '').toLowerCase();
  }

  // 3. 跑道大换向警示
  const warnBanner = $('atc-warning-banner');
  const warnText = $('atc-warning-text');
  if (warnBanner && warnText) {
    if (atc.runway_switch_warning) {
      warnBanner.hidden = false;
      warnText.textContent = atc.runway_switch_warning;
    } else {
      warnBanner.hidden = true;
    }
  }

  // 4. 主降跑道 (Arrival)
  const arr = now.best_arrival;
  if ($('atc-arr-rwy')) $('atc-arr-rwy').textContent = arr ? arr.designator : '—';
  if ($('atc-arr-wind')) {
    if (arr) {
      const hwText = (arr.headwind >= 0 ? `顶风 ${num(arr.headwind, 1)}` : `顺风 ${num(arr.tailwind, 1)}`) + ' m/s';
      const cwText = `侧风 ${num(arr.crosswind, 1)} m/s`;
      $('atc-arr-wind').textContent = `${hwText} · ${cwText}`;
    } else {
      $('atc-arr-wind').textContent = '—';
    }
  }
  if ($('atc-arr-status')) {
    if (arr) {
      $('atc-arr-status').textContent = arr.status_zh;
      $('atc-arr-status').className = 'atc-rwy-status status-' + arr.status.toLowerCase();
    } else {
      $('atc-arr-status').textContent = '—';
    }
  }

  // 5. 主起跑道 (Departure)
  const dep = now.best_departure;
  if ($('atc-dep-rwy')) $('atc-dep-rwy').textContent = dep ? dep.designator : '—';
  if ($('atc-dep-wind')) {
    if (dep) {
      const hwText = (dep.headwind >= 0 ? `顶风 ${num(dep.headwind, 1)}` : `顺风 ${num(dep.tailwind, 1)}`) + ' m/s';
      const cwText = `侧风 ${num(dep.crosswind, 1)} m/s`;
      $('atc-dep-wind').textContent = `${hwText} · ${cwText}`;
    } else {
      $('atc-dep-wind').textContent = '—';
    }
  }
  if ($('atc-dep-status')) {
    if (dep) {
      $('atc-dep-status').textContent = dep.status_zh;
      $('atc-dep-status').className = 'atc-rwy-status status-' + dep.status.toLowerCase();
    } else {
      $('atc-dep-status').textContent = '—';
    }
  }

  // 6. 空管简要指令
  if ($('atc-summary')) $('atc-summary').textContent = now.operational_summary || '气象运行条件良好。';

  // 6.1 跑道实时通行能力 (RAR)
  const cap = now.capacity;
  if (cap) {
    if ($('atc-cap-eff')) $('atc-cap-eff').textContent = cap.effective_hourly;
    if ($('atc-cap-nom')) $('atc-cap-nom').textContent = cap.nominal_hourly;
    const ratioPct = Math.round(cap.capacity_ratio * 100);
    if ($('atc-cap-ratio')) $('atc-cap-ratio').textContent = `${ratioPct}%`;
    const bar = $('atc-cap-bar');
    if (bar) {
      bar.style.width = `${Math.min(100, Math.max(0, ratioPct))}%`;
      bar.style.backgroundColor = ratioPct >= 80 ? '#10B981' : (ratioPct >= 50 ? '#F59E0B' : '#EF4444');
    }
    const capBadge = $('atc-cap-badge');
    if (capBadge) {
      capBadge.textContent = cap.status_zh.split(' ')[0] || '容量充裕';
      capBadge.style.color = ratioPct >= 80 ? '#10B981' : (ratioPct >= 50 ? '#F59E0B' : '#EF4444');
      capBadge.style.background = ratioPct >= 80 ? 'rgba(16, 185, 129, 0.15)' : (ratioPct >= 50 ? 'rgba(245, 158, 11, 0.15)' : 'rgba(239, 68, 68, 0.2)');
    }
    if ($('atc-cap-usable')) {
      $('atc-cap-usable').textContent = cap.usable_runways && cap.usable_runways.length > 0 ? cap.usable_runways.join(', ') : '无可用跑道';
    }
  }

  // 6.2 协同备降与盘旋决策推演 (Holding vs Diversion)
  const div = atc.diversion_advisory;
  if (div) {
    const divCard = $('atc-diversion-card');
    const divAction = $('atc-div-action');
    if (divAction) {
      divAction.textContent = div.action_zh.split(' ')[0] || '常态放行';
      divAction.style.color = div.suggested_action === 'NORMAL' ? '#10B981' : (div.suggested_action === 'HOLDING' ? '#F59E0B' : '#EF4444');
      divAction.style.background = div.suggested_action === 'NORMAL' ? 'rgba(16, 185, 129, 0.15)' : (div.suggested_action === 'HOLDING' ? 'rgba(245, 158, 11, 0.15)' : 'rgba(239, 68, 68, 0.2)');
    }
    if ($('atc-div-hub')) {
      $('atc-div-hub').textContent = `协同备降场: ${div.alternate_name_zh} (${div.primary_alternate}) · 直线航距 ${div.alternate_distance_km.toFixed(0)} km`;
    }
    if ($('atc-div-trend')) {
      $('atc-div-trend').textContent = div.clearing_trend_zh;
    }
    if (divCard) {
      attachTip(divCard, `<span class="t-src">空管协同推演依据</span><br>${esc(div.reasoning)}<br>协同备降场：${esc(div.alternate_name_zh)} (${div.primary_alternate}) · 直线航距 ${div.alternate_distance_km.toFixed(0)} km`);
    }
  }

  // 7. 跑道适航排名列表
  const evalList = $('atc-eval-list');
  if (evalList) {
    evalList.innerHTML = '';
    const evals = now.all_evaluations || [];
    evals.forEach((e) => {
      const row = document.createElement('div');
      row.className = 'atc-eval-row';
      const isArr = arr && arr.designator === e.designator;
      const isDep = dep && dep.designator === e.designator;
      const roleTag = isArr ? '<span class="role-tag arr">降</span>' : (isDep ? '<span class="role-tag dep">起</span>' : '');

      const scorePct = Math.max(0, Math.min(100, e.suitability_score));
      row.innerHTML = `
        <div class="eval-rwy">${roleTag}<b>${e.designator}</b> <span class="dim">(${e.heading_deg}°)</span></div>
        <div class="eval-bar-wrap">
          <div class="eval-bar bar-${e.status.toLowerCase()}" style="width:${scorePct}%"></div>
        </div>
        <div class="eval-metrics">
          <span class="${e.headwind >= 0 ? 'text-hw' : 'text-tw'}">${e.headwind >= 0 ? '+' : '-'}${Math.abs(e.headwind).toFixed(1)}m</span>
          <span class="text-cw">${e.crosswind.toFixed(1)}m</span>
          <span class="eval-status status-${e.status.toLowerCase()}">${e.status_zh}</span>
        </div>
      `;
      attachTip(row, `<span class="t-src">跑道端气动适航评分：${e.suitability_score} 分</span><br>${esc(e.reason)}<br>顶风/顺风: ${num(e.headwind, 2)} m/s<br>侧风分量: ${num(e.crosswind, 2)} m/s`);
      evalList.appendChild(row);
    });
  }
}

// ------------------------------------------------------------------ AeroTwin 空间雷达粒子流场引擎

const _particles = [];
const NUM_PARTICLES = 80;
let _radarAnimId = null;

function _initParticles(cx, cy, radius) {
  _particles.length = 0;
  for (let i = 0; i < NUM_PARTICLES; i++) {
    const r = Math.sqrt(Math.random()) * radius * 0.95;
    const theta = Math.random() * Math.PI * 2;
    _particles.push({
      x: cx + r * Math.cos(theta),
      y: cy + r * Math.sin(theta),
      age: Math.random() * 80,
      maxAge: 60 + Math.random() * 60,
      speed: 0.8 + Math.random() * 1.5,
      len: 8 + Math.random() * 16,
      opacity: 0.2 + Math.random() * 0.6,
    });
  }
}

function startRadarLoop() {
  if (_radarAnimId) cancelAnimationFrame(_radarAnimId);
  function loop() {
    renderRunwayRadar();
    _radarAnimId = requestAnimationFrame(loop);
  }
  _radarAnimId = requestAnimationFrame(loop);
}

function renderRunwayRadar() {
  const canvas = $('runway-radar-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const wrap = $('radar-canvas-wrap');
  const dpr = window.devicePixelRatio || 1;
  const w = wrap ? Math.max(wrap.clientWidth, 600) : 680;
  const h = wrap ? Math.max(wrap.clientHeight, 360) : 360;

  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h / 2;
  const radius = Math.min(cx, cy) - 26;

  if (_particles.length === 0) {
    _initParticles(cx, cy, radius);
  }

  const atc = S.snap ? S.snap.atc : null;
  const now = atc ? atc.now : null;
  const bestArr = now ? now.best_arrival : null;
  const bestDep = now ? now.best_departure : null;
  const evals = (now && now.all_evaluations) ? now.all_evaluations : [];
  const runways = (S.snap && S.snap.runways) ? S.snap.runways : [];
  const icao = S.snap ? S.snap.frame.icao : (S.icao || 'ZBAA');

  let windSpeed = 0;
  let windDir = 0;
  if (bestArr) {
    windSpeed = bestArr.wind_speed;
    windDir = bestArr.wind_dir;
  } else if (runways.length > 0 && runways[0].wind_speed != null) {
    windSpeed = runways[0].wind_speed;
    windDir = runways[0].wind_dir || 0;
  }

  // 1. Radar background glow & concentric range rings
  const bgGrad = ctx.createRadialGradient(cx, cy, 10, cx, cy, radius);
  bgGrad.addColorStop(0, 'rgba(14, 165, 233, 0.08)');
  bgGrad.addColorStop(0.7, 'rgba(15, 23, 42, 0.45)');
  bgGrad.addColorStop(1, 'rgba(5, 8, 17, 0.9)');
  ctx.fillStyle = bgGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
  ctx.lineWidth = 1;
  for (let r of [0.33, 0.66, 1.0]) {
    ctx.beginPath();
    ctx.arc(cx, cy, radius * r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Crosshairs
  ctx.beginPath();
  ctx.moveTo(cx - radius, cy); ctx.lineTo(cx + radius, cy);
  ctx.moveTo(cx, cy - radius); ctx.lineTo(cx, cy + radius);
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.1)';
  ctx.setLineDash([4, 6]);
  ctx.stroke();
  ctx.setLineDash([]);

  // 2. Rotating Radar Sweep Line
  const sweepAngle = ((Date.now() / 35) % 360) * Math.PI / 180;
  const sweepX = cx + Math.cos(sweepAngle) * radius;
  const sweepY = cy + Math.sin(sweepAngle) * radius;
  const sweepGrad = ctx.createLinearGradient(cx, cy, sweepX, sweepY);
  sweepGrad.addColorStop(0, 'rgba(56, 189, 248, 0)');
  sweepGrad.addColorStop(0.8, 'rgba(56, 189, 248, 0.18)');
  sweepGrad.addColorStop(1, 'rgba(0, 242, 254, 0.45)');
  ctx.strokeStyle = sweepGrad;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(sweepX, sweepY);
  ctx.stroke();

  // 3. Dynamic Wind Particle Flow
  if (windSpeed > 0.1) {
    // Meteorological wind from windDir, blowing towards (windDir + 180)
    // Canvas angle: (windDir - 90) + 180 = windDir + 90
    const flowRad = ((windDir + 180) - 90) * Math.PI / 180;
    const flowVx = Math.cos(flowRad);
    const flowVy = Math.sin(flowRad);
    const vScale = Math.min(4.5, 0.8 + windSpeed * 0.25);

    ctx.lineWidth = 1.5;
    for (let p of _particles) {
      p.x += flowVx * p.speed * vScale;
      p.y += flowVy * p.speed * vScale;
      p.age++;

      const dist = Math.hypot(p.x - cx, p.y - cy);
      if (dist > radius || p.age > p.maxAge) {
        // Respawn on the windward side arc
        const spawnAngle = ((windDir - 90) + (Math.random() - 0.5) * 120) * Math.PI / 180;
        const spawnDist = radius * (0.6 + Math.random() * 0.38);
        p.x = cx + Math.cos(spawnAngle) * spawnDist;
        p.y = cy + Math.sin(spawnAngle) * spawnDist;
        p.age = 0;
      }

      const fade = Math.sin((p.age / p.maxAge) * Math.PI);
      ctx.strokeStyle = `rgba(0, 242, 254, ${(p.opacity * fade * 0.6).toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x - flowVx * p.len, p.y - flowVy * p.len);
      ctx.stroke();
    }
  }

  // Compass Cardinal Labels (N, E, S, W)
  ctx.font = 'bold 11px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#00F2FE';
  ctx.fillText('N (360°)', cx, cy - radius + 14);
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.fillText('S (180°)', cx, cy + radius - 14);
  ctx.fillText('E (090°)', cx + radius - 26, cy);
  ctx.fillText('W (270°)', cx - radius + 26, cy);

  // 4. Fetch Runway Headings & Draw Real Airfield Geometry
  let stripConfigs = [];
  if (icao === 'ZBAA') {
    stripConfigs = [
      { heading: 180, ox: 60, oy: 0, len: radius * 1.4, wid: 18, nameA: '18L', nameB: '36R' },
      { heading: 180, ox: -60, oy: 0, len: radius * 1.4, wid: 18, nameA: '18R', nameB: '36L' },
      { heading: 10, ox: 15, oy: -20, len: radius * 1.3, wid: 15, nameA: '01', nameB: '19' },
    ];
  } else if (icao === 'ZBAD') {
    stripConfigs = [
      { heading: 10, ox: -75, oy: 0, len: radius * 1.4, wid: 18, nameA: '01L', nameB: '19R' },
      { heading: 170, ox: 12, oy: 0, len: radius * 1.4, wid: 18, nameA: '17L', nameB: '35R' },
      { heading: 170, ox: 75, oy: 0, len: radius * 1.4, wid: 18, nameA: '17R', nameB: '35L' },
      { heading: 110, ox: 0, oy: -35, len: radius * 1.25, wid: 16, nameA: '11L', nameB: '29R' },
    ];
  } else if (icao === 'ZSPD') {
    stripConfigs = [
      { heading: 160, ox: -95, oy: 0, len: radius * 1.35, wid: 16, nameA: '16L', nameB: '34R' },
      { heading: 160, ox: -35, oy: 0, len: radius * 1.35, wid: 16, nameA: '16R', nameB: '34L' },
      { heading: 170, ox: 35, oy: 0, len: radius * 1.35, wid: 16, nameA: '17L', nameB: '35R' },
      { heading: 170, ox: 95, oy: 0, len: radius * 1.35, wid: 16, nameA: '17R', nameB: '35L' },
    ];
  } else {
    stripConfigs = [
      { heading: 180, ox: -40, oy: 0, len: radius * 1.35, wid: 18, nameA: '18L', nameB: '36R' },
      { heading: 180, ox: 40, oy: 0, len: radius * 1.35, wid: 18, nameA: '18R', nameB: '36L' },
    ];
  }

  // Draw Runway Strips with glowing approach lights
  stripConfigs.forEach((cfg) => {
    ctx.save();
    ctx.translate(cx + cfg.ox, cy + cfg.oy);
    const rad = (cfg.heading - 90) * Math.PI / 180;
    ctx.rotate(rad);

    const halfLen = cfg.len / 2;
    const halfWid = cfg.wid / 2;

    const isArrA = bestArr && bestArr.designator === cfg.nameA;
    const isArrB = bestArr && bestArr.designator === cfg.nameB;
    const isDepA = bestDep && bestDep.designator === cfg.nameA;
    const isDepB = bestDep && bestDep.designator === cfg.nameB;

    // Runway Body Tarmac
    ctx.fillStyle = (isArrA || isArrB) ? 'rgba(16, 185, 129, 0.2)' : 'rgba(15, 23, 42, 0.9)';
    ctx.strokeStyle = (isArrA || isArrB) ? '#10B981' : ((isDepA || isDepB) ? '#00F2FE' : 'rgba(71, 85, 105, 0.8)');
    ctx.lineWidth = (isArrA || isArrB || isDepA || isDepB) ? 2.8 : 1.4;

    if (isArrA || isArrB) {
      ctx.shadowColor = '#10B981';
      ctx.shadowBlur = 14;
    } else if (isDepA || isDepB) {
      ctx.shadowColor = '#00F2FE';
      ctx.shadowBlur = 10;
    }

    ctx.fillRect(-halfLen, -halfWid, cfg.len, cfg.wid);
    ctx.strokeRect(-halfLen, -halfWid, cfg.len, cfg.wid);
    ctx.shadowBlur = 0;

    // Runway Centerline dashes
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.moveTo(-halfLen + 18, 0);
    ctx.lineTo(halfLen - 18, 0);
    ctx.stroke();
    ctx.setLineDash([]);

    // Threshold piano markings
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    for (let py = -halfWid + 3; py <= halfWid - 3; py += 3.5) {
      ctx.fillRect(-halfLen + 3, py, 7, 1.8);
      ctx.fillRect(halfLen - 10, py, 7, 1.8);
    }

    // Approach Lighting Cone (if Arrival)
    if (isArrA) {
      const coneGrad = ctx.createLinearGradient(-halfLen, 0, -halfLen - 60, 0);
      coneGrad.addColorStop(0, 'rgba(16, 185, 129, 0.45)');
      coneGrad.addColorStop(1, 'rgba(16, 185, 129, 0)');
      ctx.fillStyle = coneGrad;
      ctx.beginPath();
      ctx.moveTo(-halfLen, -halfWid);
      ctx.lineTo(-halfLen - 60, -halfWid * 2.5);
      ctx.lineTo(-halfLen - 60, halfWid * 2.5);
      ctx.lineTo(-halfLen, halfWid);
      ctx.closePath();
      ctx.fill();
    } else if (isArrB) {
      const coneGrad = ctx.createLinearGradient(halfLen, 0, halfLen + 60, 0);
      coneGrad.addColorStop(0, 'rgba(16, 185, 129, 0.45)');
      coneGrad.addColorStop(1, 'rgba(16, 185, 129, 0)');
      ctx.fillStyle = coneGrad;
      ctx.beginPath();
      ctx.moveTo(halfLen, -halfWid);
      ctx.lineTo(halfLen + 60, -halfWid * 2.5);
      ctx.lineTo(halfLen + 60, halfWid * 2.5);
      ctx.lineTo(halfLen, halfWid);
      ctx.closePath();
      ctx.fill();
    }

    // Runway Designator Badges
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    // End A
    ctx.save();
    ctx.translate(-halfLen - 16, 0);
    ctx.rotate(-rad);
    if (isArrA || isDepA) {
      ctx.fillStyle = isArrA ? '#10B981' : '#00F2FE';
      ctx.fillRect(-17, -10, 34, 20);
      ctx.fillStyle = '#050811';
    } else {
      ctx.fillStyle = '#E2E8F0';
    }
    ctx.fillText(cfg.nameA, 0, 0);
    ctx.restore();

    // End B
    ctx.save();
    ctx.translate(halfLen + 16, 0);
    ctx.rotate(-rad);
    if (isArrB || isDepB) {
      ctx.fillStyle = isArrB ? '#10B981' : '#00F2FE';
      ctx.fillRect(-17, -10, 34, 20);
      ctx.fillStyle = '#050811';
    } else {
      ctx.fillStyle = '#E2E8F0';
    }
    ctx.fillText(cfg.nameB, 0, 0);
    ctx.restore();

    ctx.restore();
  });

  // 5. Update Top HUD Telemetry Tags
  if ($('hud-wind')) $('hud-wind').textContent = `风场: ${num(windSpeed, 1)} m/s`;
  if ($('hud-dir')) $('hud-dir').textContent = `风向: ${num(windDir, 0)}°`;
  const maxCw = Math.max(...runways.map(r => r.abs_crosswind || 0), 0);
  if ($('hud-cross')) $('hud-cross').textContent = `侧风: ${num(maxCw, 1)} m/s`;

  // 6. Draw Giant Wind Vector Arrow
  if (windSpeed > 0.1) {
    const windRad = (windDir - 90) * Math.PI / 180;
    const arrowLen = Math.min(radius * 0.88, 55 + windSpeed * 8);
    const fromX = cx + Math.cos(windRad) * (radius - 8);
    const fromY = cy + Math.sin(windRad) * (radius - 8);
    const toX = fromX - Math.cos(windRad) * arrowLen;
    const toY = fromY - Math.sin(windRad) * arrowLen;

    ctx.save();
    ctx.strokeStyle = '#00F2FE';
    ctx.fillStyle = '#00F2FE';
    ctx.lineWidth = 3.5;
    ctx.shadowColor = '#00F2FE';
    ctx.shadowBlur = 12;

    ctx.beginPath();
    ctx.moveTo(fromX, fromY);
    ctx.lineTo(toX, toY);
    ctx.stroke();

    const headLen = 14;
    const arrowAngle = Math.atan2(toY - fromY, toX - fromX);
    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - headLen * Math.cos(arrowAngle - Math.PI / 6), toY - headLen * Math.sin(arrowAngle - Math.PI / 6));
    ctx.lineTo(toX - headLen * Math.cos(arrowAngle + Math.PI / 6), toY - headLen * Math.sin(arrowAngle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#050811';
    ctx.fillRect(fromX - 38, fromY - 20, 76, 18);
    ctx.strokeStyle = '#00F2FE';
    ctx.lineWidth = 1;
    ctx.strokeRect(fromX - 38, fromY - 20, 76, 18);
    ctx.fillStyle = '#00F2FE';
    ctx.fillText(`${num(windSpeed, 1)}m/s ${num(windDir, 0)}°`, fromX, fromY - 7);

    ctx.restore();
  }

  // Radar Legend in bottom-left corner
  ctx.font = '10.5px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
  ctx.fillText('● 绿色: 主降推荐 (迎风优先)', 14, h - 32);
  ctx.fillText('● 青色: 主起推荐 · 粒子: 动态气动流场', 14, h - 18);
  ctx.fillText('● 虚线: 跑道中线 · 锥体: 下滑进近通道', 14, h - 5);

  ctx.restore();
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

  // 触发原因（去重与精简展示，彻底过滤掉非致灾性的说明文本如 CAVOK）
  const rr = $('rule-reasons');
  rr.innerHTML = '';
  const rawReasons = (r.reasons || []).filter((t) => !t.includes('CAVOK') && !t.includes('无触发项'));
  const uniqueReasons = Array.from(new Set(rawReasons));

  if (uniqueReasons.length === 0) {
    const div = document.createElement('div');
    div.className = 'dim';
    div.textContent = '· 各项物理指标均在适航安全线内';
    rr.appendChild(div);
  } else {
    uniqueReasons.forEach((t) => {
      const div = document.createElement('div');
      const cleanText = t
        .replace(/≥\s*危险阈值\s*/g, '超危险线 ')
        .replace(/≥\s*受限阈值\s*/g, '超受限线 ')
        .replace(/<\s*危险阈值\s*/g, '低于危险线 ')
        .replace(/<\s*受限阈值\s*/g, '低于受限线 ');
      div.textContent = '· ' + cleanText;
      attachTip(div, `<span class="t-src">规则口径触发原因（物理量）</span><br>${esc(t)}`);
      rr.appendChild(div);
    });
  }

  // 运行限制 与 天气现象：并列展示
  $('dual-rule').textContent = r.name;
  $('dual-rule').style.color = levelColor(r.level);

  const ph = d.phenomenon || {};
  const pv = $('dual-phenomenon');
  pv.textContent = ph.label || '—';
  pv.style.color = phColor(ph.state);
  $('dual-phenomenon-note').textContent = ph.note || '';
  attachTip($('cell-phenomenon'),
    `<span class='t-src'>天气现象怎么来的</span><br>` +
    `现象名由<b>双轨气象诊断引擎</b>驱动：<br>` +
    `1. <b>METAR 报文优先</b>：实测报文含明确现象码时（如雨/雾/霾等），按民航标准词表展示；<br>` +
    `2. <b>物理反演诊断</b>：报文为良好或未详述，但遇跑道强侧风、阵风风切变、低能见度或模型预警时，基于多传感器物理量与跑道几何反演具体危害现象。<br>` +
    (ph.note ? `<span style='color:#38BDF8'>诊断依据</span>：${esc(ph.note)}<br>` : '') +
    `当前模型不利概率：${num(ph.p_adverse, 3)}（动态提示线 ${num(ph.p_hint, 2)}）。`);

  const v = $('verdict');
  if (v) {
    // 精简移除冗余说教文字，仅在需要时作极简状态展示
    v.style.display = 'none';
  }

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
  const online = s.online_p50_ms ?? s.p50_ms;
  const onlineP95 = s.online_p95_ms ?? s.p95_ms;

  const tip =
    `<b>在线推理口径 (batch=1 单帧流式)</b><br>` +
    `· 在线单帧 P50: <b>${num(online, 1)} ms</b> · P95: <b>${num(onlineP95, 1)} ms</b><br>` +
    `· 批处理预热摊薄 (batch=${S.latency.batch_size}): P50 ${num(s.p50_ms, 1)} ms<br>` +
    `· 推理硬件: ${dev}${b.cuda_available ? ' (CUDA加速)' : ' (CPU)'}<br>` +
    `· 计算环境: PyTorch ${esc(b.torch_version || '—')} · 参数量: ${(b.num_parameters || 0).toLocaleString()}`;

  el.innerHTML =
    `<div class="latency-clean-card" data-tip="${tip}">` +
      `<div class="lat-metric">` +
        `<span class="lat-val">${num(online, 1)}</span>` +
        `<span class="lat-unit">ms</span>` +
        `<span class="lat-badge">${dev} 加速</span>` +
      `</div>` +
      `<div class="lat-sub dim">单帧流式 P50 · P95 <b>${num(onlineP95, 1)}</b> ms</div>` +
    `</div>`;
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

/** 各预报时程的触发原因 —— 精炼展示，消除冗余重复文本。 */
function renderForecastReasons() {
  const host = $('forecast-reasons');
  if (!host) return;
  const fo = S.snap.forecast || {};
  const hs = fo.horizons || [];
  if (!hs.length) { host.innerHTML = ''; return; }

  const cleanReason = (h) => {
    const raw = (h.reasons || []);
    const filtered = raw.filter((r) => !r.includes('METAR 报 CAVOK'));
    if (filtered.length > 0) return filtered.join('；');
    return h.level === 0 ? '气象适航裕度充裕 · 无越限' : (raw[0] || '无越限项');
  };

  host.innerHTML = hs.map((h) =>
    `<div class="fz"><span class="fz-lb" style="color:${levelColor(h.level)}">` +
    `${esc(h.label)} ${esc(h.level_name)}</span>` +
    `<span class="fz-tx" data-tip="${esc((h.reasons || []).join('；'))}">` +
    `${esc(cleanReason(h))}</span></div>`).join('');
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
      // 跑道方位来源说明（不需要时把这一行整行删掉即可）
      `<span class='dim'>方位取自 config/runways.json：5° 取整值，磁差按 0 处理</span>`;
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
    chart(danger * 1.06, refs, '跑道侧风分量 vs 适航限制', true);

  attachTip(host.querySelector('svg'),
    `<span class="t-src">物理计算</span><br>每条跑道最后一个时间步的侧风分量绝对值。<br>` +
    `图表按 <b>0~危险阈值</b> 标准定标，清晰呈现各跑道离受限/危险运行红线的适航裕度。<br>` +
    `阈值来源：<b>RiskThresholds</b> 适航规范。`);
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

  // 动态更新折叠面板标题栏概要信息
  const sumBadge = $('tl-summary-badge');
  if (sumBadge && S.snap) {
    const curTs = S.snap.frame ? S.snap.frame.timestamp.slice(11, 16) : '—';
    const lvl = S.snap.decision ? S.snap.decision.rule.level : 0;
    const lvlName = (S.meta.risk_levels || [])[lvl] || '正常';
    sumBadge.innerHTML = `时步 <b>${S.pos + 1}</b>/${n} · ${curTs} · <span style="color:${levelColor(lvl)}">${lvlName}</span>`;
  }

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
  const datasetLabel = `数据集: AeroWF 标准测试集 (${d.split} split · ${(d.num_windows || 0).toLocaleString()} 窗口)`;
  const parts = [
    datasetLabel,
    `风险分布: 正常 ${dist['正常'] ?? '—'} / 受限 ${dist['受限'] ?? '—'} / 危险 ${dist['危险'] ?? '—'}`,
    `预报时程: ${(m.model.horizons || []).map((h) => 'T+' + h).join(' / ')}`,
    '口径标准: 物理阈值适航判定 · METAR 实测气象校验',
  ];
  $('footer').innerHTML = parts.map((p) => `<span>${p}</span>`).join('<span class="dim">│</span>');
}

function toggleDrawer(on) {
  $('drawer').hidden = !on;
  if (on) renderMethod();
}

/* ==================================================================
   方法示意 —— 按 AeroWF 论文 Figure 1 的两张分图重画，但**每个数字都是
   本帧真算的**：波形与频谱取自 /api/snapshot 的 history.series（96 个真实
   时间步），SoftDTW 距离与频谱 L1 距离在浏览器里当场算。切帧就重算，
   所以图随数据变，而不是贴一张论文图片。

   两组量对应图里的两个论点：
     · 时域形状对齐：两条真实风速波形的 SoftDTW（形状距离，对时间平移不敏感）
     · 频域谱匹配  ：两条真实幅度谱的 L1 距离
     · Uniform Shape：当前机场的有效跑道 vs 补零槽位（同心圆的实心/空心）
   ================================================================== */

/** SoftDTW：归一化可微 DTW 距离，越小越像，恒 ≥ 0（自比精确为 0）。
 *
 * soft-min 必须用**精确的 log-sum-exp**（先减去最大值再取对数），不能用
 * `m - γ·log(Σ exp(-(x-m)/γ))` 那种近似写法 —— 后者在 x 与 m 差距大时
 * 会算出一堆 0、且能给出**负距离**（实测自比 -0.063）。 */
function softmin3(a, b, c, gamma) {
  const m = Math.min(a, b, c);
  if (!isFinite(m)) return m;
  const acc = Math.exp(-(a - m) / gamma) + Math.exp(-(b - m) / gamma) + Math.exp(-(c - m) / gamma);
  return m - gamma * Math.log(acc);
}

function softDTW(a, b, gamma) {
  const g = gamma === undefined ? 0.12 : gamma;
  const n = a.length, m = b.length;
  if (!n || !m) return NaN;
  let prev = new Float64Array(m + 1).fill(Infinity);
  let cur = new Float64Array(m + 1).fill(Infinity);
  prev[0] = 0;
  for (let i = 1; i <= n; i++) {
    cur[0] = Infinity;
    for (let j = 1; j <= m; j++) {
      const cost = Math.abs(a[i - 1] - b[j - 1]);
      cur[j] = cost + softmin3(prev[j], prev[j - 1], cur[j - 1], g);
    }
    const t = prev; prev = cur; cur = t;
  }
  return Math.max(0, prev[m] / (n + m));   // 按路径长度归一化，便于跨帧比较
}

/** 就地 radix-2 FFT（n 必须是 2 的幂）。输入实部数组，返回幅度谱。 */
function fftMag(sig) {
  const n = sig.length;
  const re = Float64Array.from(sig);
  const im = new Float64Array(n);
  // 位反转置换
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const t = re[i]; re[i] = re[j]; re[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
  const half = n / 2;
  const mag = new Array(half);
  for (let i = 0; i < half; i++) mag[i] = Math.hypot(re[i], im[i]);
  return mag;
}

/** 把 96 点序列重采样成 n 点（供 radix-2 FFT 用）。 */
function resample96(seq, n) {
  const out = new Array(n);
  const L = seq.length;
  for (let i = 0; i < n; i++) {
    const x = i * (L - 1) / (n - 1);
    const i0 = Math.floor(x), i1 = Math.min(L - 1, i0 + 1), t = x - i0;
    out[i] = (seq[i0] || 0) * (1 - t) + (seq[i1] || 0) * t;
  }
  return out;
}

function del(arr) { return (arr && arr.length) ? arr.filter((v) => v !== null && v !== undefined) : []; }

/* ---- 填充值（sentinel）识别 ----------------------------------------------------
 * 实测：风速通道里**精确等于 2.0 m/s** 的点占约 33%（ZBAA/ZBAD 达 43%），
 * 而且成段出现：连续段长度中位 23 步、最长 50 步（一个窗口才 96 步）。
 * 真正的风不会连续几小时精确停在 2.000 —— 这是输入掉线时的填充值。
 *
 * 为什么必须处理：两条序列都含大段 2.0 时，DTW 可以零代价地把"常量对常量"
 * 匹配起来，距离恒趋 0，指标失去区分力（实测正是如此）。
 * 所以本面板：① 把填充段在图上**显式画出来**；② 距离只在**两侧都非填充**的
 * 最近连续段上计算；③ 有效点太少就直接显示 "—"，不给一个看着正常的数。
 */
const SENTINEL = 2.0;
const SENTINEL_TOL = 0.05;

function sentinelMask(seq) { return seq.map((v) => Math.abs(v - SENTINEL) <= SENTINEL_TOL); }

/** 最长的"两侧都有效"连续段，返回 [start, endExclusive]。 */
function longestValid(ma, mb) {
  let best = 0, bestLen = 0, i = 0;
  const n = Math.min(ma.length, mb.length);
  while (i < n) {
    if (!ma[i] && !mb[i]) {
      let j = i;
      while (j < n && !ma[j] && !mb[j]) j++;
      if (j - i > bestLen) { bestLen = j - i; best = i; }
      i = j;
    } else i++;
  }
  return [best, best + bestLen];
}

/** 填充段画成浅色底条（与论文图的配色无关，只表示"这里不是真风"）。 */
function fillRects(mask, w, h) {
  const n = mask.length;
  if (!n) return '';
  const xw = w / n;
  let out = '', i = 0;
  while (i < n) {
    if (mask[i]) {
      let j = i;
      while (j < n && mask[j]) j++;
      out += '<rect x="' + (i * xw).toFixed(1) + '" y="0" width="'
        + ((j - i) * xw).toFixed(1) + '" height="' + h + '" fill="#8B98A5" opacity="0.13"/>';
      i = j;
    } else i++;
  }
  return out;
}

/** 折线 / 面积的 path 数据（把数值序列映射到给定画布）。 */
function pathOf(seq, w, h, pad, hi, lo) {
  const n = seq.length;
  if (!n) return '';
  const span = (hi - lo) || 1;
  let d = '';
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * w;
    const y = pad + (1 - (seq[i] - lo) / span) * (h - 2 * pad);
    d += (i ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1);
  }
  return d;
}
function areaOf(seq, w, h) {
  const n = seq.length;
  if (!n) return '';
  return pathOf(seq, w, h, 0, 1, 0) + 'L' + w + ' ' + h + 'L0 ' + h + 'Z';
}

function renderMethod() {
  const root = $('method-root');
  if (!root || !S.snap) return;
  const ser = (S.snap.history && S.snap.history.series) || {};
  const tgt = del(ser.wind_speed || []);
  const stamps = ser.start || '';

  // 参考序列：同机场 12 h 前的真实风速序列（由 prefetchMethodRef 取回）。
  // 还没取到时退化为与本帧自身比较（距离 0），并在下方如实标注 —— 不编一个数字。
  const n = tgt.length;
  if (!n) { root.querySelectorAll('.m-val b').forEach((el) => { el.textContent = '—'; }); return; }

  let his = (refSeries && refSeries.length === n) ? refSeries : null;
  const hasRef = !!his;
  if (!hasRef) his = tgt;

  // ---- 填充段：先算掩码，图上画出来，距离上排除掉 ----
  const mT = sentinelMask(tgt), mH = sentinelMask(his);
  const [vs, ve] = longestValid(mT, mH);
  const valid = ve - vs;
  const fillPct = Math.round(100 * (mT.filter(Boolean).length + mH.filter(Boolean).length) / (2 * n));
  const w = 500, h = 86, pad = 14;

  const fills = $('m-fills');
  if (fills) fills.innerHTML = fillRects(mT, w, h) + fillRects(mH, w, h);
  const fnote = $('m-fill-note');
  if (fnote) fnote.textContent = fillPct > 0 ? ('灰带 = 填充值 2.0 m/s，占 ' + fillPct + '%') : '';

  // ---- 时域：SoftDTW（只在两侧都非填充的最近连续段上算）----
  const tgtV = tgt.slice(vs, ve), hisV = his.slice(vs, ve);
  const dNow = (valid >= 12) ? softDTW(tgtV, hisV) : NaN;
  const lo = Math.min(...tgt, ...his), hi = Math.max(...tgt, ...his);
  $('m-t-tgt-l').setAttribute('d', pathOf(tgt, w, h, pad, hi, lo));
  $('m-t-his-l').setAttribute('d', pathOf(his, w, h, pad, hi, lo));

  // ---- 频域：FFT 幅度谱 L1（同样只用有效段，先重采样到 2 的幂）----
  const N = 128;
  const st = resample96(valid >= 24 ? tgtV : tgt, N);
  const sh = resample96(valid >= 24 ? hisV : his, N);
  const mt = fftMag(st).slice(1), mh = fftMag(sh).slice(1);   // 去掉直流分量
  const norm = Math.max(...mt, ...mh) || 1;
  const nt = mt.map((v) => v / norm), nh = mh.map((v) => v / norm);
  let l1 = 0;
  for (let i = 0; i < nt.length; i++) l1 += Math.abs(nt[i] - nh[i]);
  $('m-s-tgt').setAttribute('d', areaOf(nt, 500, 70));
  $('m-s-his').setAttribute('d', areaOf(nh, 500, 70));

  // ---- 数值 ----
  const dtxt = $('m-dtw-skill');
  if (dtxt) dtxt.textContent = isFinite(dNow) ? dNow.toFixed(3) : '—';
  const dlb = $('m-dtw-label');
  if (dlb) dlb.textContent = '有效段 ' + valid + '/' + n + ' 步';
  const ltxt = $('m-spec-l1');
  if (ltxt) ltxt.textContent = valid >= 24 ? l1.toFixed(3) : '—';

  // ---- 图 2：Uniform Shape ----
  const real = S.snap.frame.num_runways || 0;
  const NMAX = 4;
  const circles = (filledUpTo) => {
    const pos = [[34, 22], [92, 22], [34, 56], [92, 56]];
    return pos.map(([cx, cy], i) => {
      const on = i < filledUpTo;
      return '<circle cx="' + cx + '" cy="' + cy + '" r="12" '
        + 'fill="' + (on ? '#4CAF50' : 'none') + '" '
        + 'stroke="' + (on ? '#4CAF50' : '#8B98A5') + '" stroke-width="1.6"/>';
    }).join('');
  };
  const na = $('m-nodes-a'), nb = $('m-nodes-b');
  if (na) na.innerHTML = circles(real);
  if (nb) nb.innerHTML = circles(NMAX);
  const si = $('m-shape-icao'); if (si) si.textContent = S.snap.frame.icao || '—';
  const sr = $('m-shape-real'); if (sr) sr.textContent = String(real);
  const sab = $('m-shape-a'); if (sab) sab.classList.toggle('is-ok', real === NMAX);

  const src = $('m-source');
  if (src) {
    const hasRef = !!(refSeries && refSeries.length);
    src.textContent = '本帧 ' + (S.snap.frame.icao || '') + ' · '
      + (stamps || S.snap.frame.timestamp || '')
      + '　对比 ' + (hasRef ? ('同机场 12 h 前 · ' + (refStamp || '—')) : '（参考帧尚未取到，暂以本帧自身对比）')
      + '　序列 ' + n + ' 步 × 15 min';
  }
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

// ------------------------------------------------------------------ 视图切换导览

function initViewTabs() {
  const tabs = document.querySelectorAll('.vtab');
  const grid = $('grid');
  if (!tabs.length || !grid) return;
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      const view = tab.getAttribute('data-view') || 'twin';
      grid.setAttribute('data-view', view);
      setTimeout(() => {
        renderRunwayRadar();
        if (typeof renderCrosswindChart === 'function') renderCrosswindChart();
        if (typeof renderTimeline === 'function') renderTimeline();
      }, 60);
    });
  });
}

// ------------------------------------------------------------------ 底部图表折叠处理 (Collapsible Panel)

function initCollapsibleTimeline() {
  const panel = $('panel-timeline');
  const btn = $('btn-collapse-tl');
  const chevron = $('tl-chevron');
  const body = $('tl-collapse-body');
  if (!panel || !btn || !body) return;

  let collapsed = false;

  const toggle = (force) => {
    collapsed = (typeof force === 'boolean') ? force : !collapsed;
    panel.classList.toggle('collapsed', collapsed);
    btn.setAttribute('aria-expanded', String(!collapsed));
    if (chevron) chevron.textContent = collapsed ? '▲' : '▼';

    if (collapsed) {
      body.style.maxHeight = '0px';
      body.style.opacity = '0';
      body.style.pointerEvents = 'none';
    } else {
      body.style.maxHeight = '450px';
      body.style.opacity = '1';
      body.style.pointerEvents = 'auto';
      setTimeout(() => {
        if (typeof renderTimeline === 'function') renderTimeline();
        if (typeof renderSeries === 'function') renderSeries();
      }, 150);
    }
  };

  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    toggle();
  });

  const head = $('tl-toggle-bar');
  if (head) {
    head.addEventListener('click', (e) => {
      if (e.target.closest('button') || e.target.closest('select')) return;
      toggle();
    });
  }
}
