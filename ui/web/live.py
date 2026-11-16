"""实时流推送 —— 把历史观测按到达节奏"喂"进 `LiveStreamSource`，经模型推理后推给浏览器。

## 为什么这样做

1. **观测是真的** —— 从数据集里取出真实观测步，逐个 push 进 `LiveStreamSource`
   的环形缓冲，凑满 96 步才产一个 `Window`。不插值、不编造。
2. **节奏可控** —— 全量数据是**连续 15 分钟序列**，所以 `--live-rate 900` 就是
   1:1 的真实节奏（15 分钟一条观测）；默认用压缩节奏（30 秒/帧）便于演示，
   压缩倍率原样标在界面上。
3. **窗口是真的在滑** —— 相邻帧正好 15 分钟相邻时，`observations_for()` 用真实
   重叠观测推进缓冲（数据实测窗口重叠 95/96 步），环形缓冲每 tick 整体前移一格。
   遇到采样间断则重置缓冲、窗口跳变；两种情况都是数据自身的真实行为，界面照实标注。

## 线程模型

`LiveFeed` 在后台线程里按节奏 tick；SSE 订阅者只从各自的 `queue.Queue` 取数据，
不碰 `DashboardState`。所有对状态的读写都在 `LiveFeed._lock` 内，
避免"推送线程"与"HTTP 线程"同时碰同一个 `LiveStreamSource`。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from model.adapter import LiveStreamSource

from .state import DashboardState

#: 默认节奏（秒/观测）。30 = 压缩 30 倍；900 = 1:1 真实 15 分钟节奏。
DEFAULT_RATE_S = 30.0
MIN_RATE_S = 0.15
#: 上限 = 900 s（15 分钟），即真实观测节奏，不再更长
MAX_RATE_S = 900.0
#: 真实数据集相邻窗口的间隔（秒）—— 用于判断节奏是否等价于真实流
TRUE_STEP_S = 15 * 60
#: SSE 队列上限；消费慢的客户端宁可丢旧帧，也不拖住推送线程
QUEUE_MAX = 32


class _Subscriber:
    """一个 SSE 订阅者 —— 独立队列，互不阻塞。"""

    def __init__(self) -> None:
        self.q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=QUEUE_MAX)
        self.dropped = 0

    def put(self, item: Optional[Dict[str, Any]]) -> None:
        try:
            self.q.put_nowait(item)
        except queue.Full:
            # 丢最旧的一帧，保证推送线程永不阻塞
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(item)
            except queue.Full:
                pass

    def close(self) -> None:
        self.put(None)


class LiveFeed:
    """实时流控制器：按节奏推进观测 → 推理 → 广播快照。

    Args:
        state: 看板状态（提供数据、归一化参数、模型、快照组装）
        rate_s: 每帧间隔（秒），越小越快
        loop: 播到末帧后是否回到首帧（演示用）
    """

    def __init__(self, state: DashboardState, icao: Optional[str] = None,
                 rate_s: float = DEFAULT_RATE_S, loop: bool = True,
                 initial_pos: int = 0):
        self.state = state
        self.rate_s = float(rate_s)
        self.loop = bool(loop)
        self.icao = icao or (state.airports()[0] if state.airports() else "")
        self._initial_pos = int(initial_pos or 0)

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._pause = threading.Event()

        self._subs: List[_Subscriber] = []
        self._pos = self._initial_pos
        self._live: Optional[LiveStreamSource] = None
        self._last_window = None
        self._last_pred = None
        #: 已入缓冲的最后一个观测时刻 —— 用来判断"哪些观测是新的"
        self._last_obs_ts: Optional[np.datetime64] = None

        self._started_at: Optional[float] = None
        self._ticks = 0
        self._compute_ms: Deque[float] = deque(maxlen=60)
        self._state = "idle"          # idle | warming | feeding | paused | done | error
        self._error = ""

    # ------------------------------------------------------------------ 查询

    @property
    def initial_pos(self) -> int:
        """初始帧位置（机场内序号），启动横幅与 /api/live/status 都用它。"""
        return self._initial_pos

    @property
    def rate_label(self) -> str:
        """节奏的人话说明 —— 区分「1:1 真实节奏」与「调度压缩」。"""
        s = self.rate_s
        if abs(s - TRUE_STEP_S) < 1.0:
            return "1:1 真实节奏（15 分钟一条观测）"
        comp = TRUE_STEP_S / max(s, 1e-6)
        if s >= 60:
            return f"调度压缩 {comp:.0f}×（{s / 60:g} 分钟/条观测）"
        return f"调度压缩 {comp:.0f}×（{s:g} 秒/条观测）"

    @property
    def status(self) -> Dict[str, Any]:
        with self._lock:
            cm = list(self._compute_ms)
            streams = self.state.find_runs(self.icao, min_len=1) if self.icao else []
            return {
                "mode": "live",
                "icao": self.icao,
                "state": self._state,
                "error": self._error,
                "rate_s": round(self.rate_s, 3),
                "rate_label": self.rate_label,
                "loop": self.loop,
                "ticks": self._ticks,
                "pos": self._pos,
                "initial_pos": self._initial_pos,
                "total_frames": len(self.state.frame_refs(self.icao)) if self.icao else 0,
                "subscribers": len(self._subs),
                # SSE 队列满时丢的是**最旧帧**。丢了多少必须可见 —— 否则慢客户端
                # 会以为自己看到的是全部。此前 dropped 只自增、从不外传。
                "dropped": sum(s.dropped for s in self._subs),
                "uptime_s": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
                "compute_ms": {
                    "last": round(cm[-1], 1) if cm else None,
                    "mean": round(sum(cm) / len(cm), 1) if cm else None,
                    "max": round(max(cm), 1) if cm else None,
                },
                "stream": self._live.describe() if self._live else None,
                "runs": streams[:5],
                "caveat": (
                    "观测取自数据集的真实采样帧；相邻帧间隔 15 分钟时即为真实 15 分钟流式节奏"
                    "（对应 --live-rate 900）。节奏被压缩时，帧间真实间隔原样显示在顶栏。"
                ),
            }

    # ------------------------------------------------------------------ 订阅

    def subscribe(self) -> _Subscriber:
        sub = _Subscriber()
        with self._lock:
            self._subs.append(sub)
            snapshot = self._last_payload() if self._last_window is not None else None
        if snapshot is not None:
            sub.put({"event": "snapshot", "data": snapshot})
        return sub

    def unsubscribe(self, sub: _Subscriber) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    def _broadcast(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            s.put(payload)

    # ------------------------------------------------------------------ 控制

    def start(self, icao: Optional[str] = None, rate_s: Optional[float] = None,
              from_pos: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            repositioned = from_pos is not None or (icao and icao != self.icao)
            if icao and icao != self.icao:
                self.icao = icao
                self._pos = 0
            if from_pos is not None:
                self._pos = int(from_pos)
            if repositioned:
                self._last_obs_ts = None
                self._last_window = None
                self._last_pred = None
                if self._live is not None:
                    self._live.reset()
            if rate_s is not None:
                self.rate_s = float(min(MAX_RATE_S, max(MIN_RATE_S, rate_s)))
            self._pause.clear()
            self._stop.clear()
            if self._thread is None or not self._thread.is_alive():
                # 线程刚起来、第一次 tick 还没跑完，若此处不置状态，
                # start() 返回的 status 会显示 "idle"，看起来像没启动成功。
                self._state = "warming"
                self._started_at = time.time()
                self._thread = threading.Thread(
                    target=self._run, name="aic-live-feed", daemon=True)
                self._thread.start()
            else:
                self._state = "feeding"
        return self.status

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            self._pause.set()
            if self._state == "feeding":
                self._state = "paused"
        return self.status

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            self._pause.clear()
        return self.start()

    def reset(self, from_pos: int = 0) -> Dict[str, Any]:
        """回到某帧重新开始 —— 会重建实时缓冲，过程会推给订阅者。"""
        with self._lock:
            self._pos = int(from_pos)
            self._last_obs_ts = None
            if self._live is not None:
                self._live.reset()
        self._broadcast({"event": "reset", "data": self.status})
        return self.status

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            for s in list(self._subs):
                s.close()
            self._subs.clear()
            self._state = "idle"

    # ------------------------------------------------------------------ 主循环

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self._pause.is_set():
                    time.sleep(0.05)
                    continue
                t0 = time.perf_counter()
                more = self._tick()
                cost_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._compute_ms.append(cost_ms)
                    self._ticks += 1
                if not more:
                    with self._lock:
                        self._state = "done"
                    break
                # 扣除本次计算耗时，保持节奏稳定
                remain = max(0.02, self.rate_s - cost_ms / 1000.0)
                self._stop.wait(remain)
        except Exception as exc:  # pragma: no cover - 后台线程兜底
            import traceback
            traceback.print_exc()
            with self._lock:
                self._state = "error"
                self._error = f"{type(exc).__name__}: {exc}"
            self._broadcast({"event": "error", "data": {"error": self._error}})

    def _tick(self) -> bool:
        """推进一帧。返回 False 表示流已结束。"""
        with self._lock:
            # 用轻量索引，不要 `state.frames()` —— 后者每 tick 会把几十万字段转 dict
            refs = self.state.frame_refs(self.icao)
            if not refs:
                self._state = "error"
                self._error = f"机场 {self.icao} 没有帧"
                return False

            if self._pos >= len(refs):
                if not self.loop:
                    return False
                self._pos = 0
                if self._live is not None:
                    self._live.reset()
                self._last_obs_ts = None

            pos = self._pos
            self._pos += 1

            # 跑道数与机场绑定，换机场必须**重建**实时缓冲。
            # `LiveStreamSource` 在构造时就固定了 icao 与 num_runways，复用它会把新机场的
            # 观测按旧机场的跑道数切片、并用旧机场的跑道方位算侧风 —— 数据静默错位。
            # （实测 ZBAA(3 跑道) → ZBAD(4 跑道) 后，快照仍报 3 条跑道且编号是 ZBAA 的。）
            num = self.state.window_at(self.icao, pos).num_runways
            if (self._live is None
                    or self._live.icao != self.icao
                    or self._live.num_runways != num):
                self._live = LiveStreamSource(
                    self.state.source,
                    num_runways=num,
                    icao=self.icao,     # 必须显式传：多机场载入时参照源[0] 不一定是本机场
                )
                self._last_obs_ts = None
                self._state = "warming"

            # 跨度大（非 15 分钟相邻）时缓冲必须重建，否则会把不相邻的观测拼成一个窗口
            refs = self.state.frame_refs(self.icao)
            if pos > 0 and not refs[pos].contiguous:
                self._live.reset()
                self._last_obs_ts = None

            # 真实观测入缓冲（不足 96 步时窗口为 None —— 这就是"攒帧"）
            #
            # 关键：**只推入尚未入缓冲的新观测**，而不是每 tick 把整窗 96 步重推一遍。
            # 相邻帧 15 分钟相邻时，第 pos 帧的观测里前 95 步已在缓冲中，
            # 只需推入最后 1 步 —— 这样环形缓冲才是"整体前移一步"，
            # 与真实 15 分钟一条观测的流式语义一致（数据实测窗口重叠 95 步）。
            obs = self.state.observations_for(self.icao, pos)
            if self._last_obs_ts is not None:
                obs = [o for o in obs if np.datetime64(o.timestamp) > self._last_obs_ts]
            if obs:
                self._last_obs_ts = np.datetime64(obs[-1].timestamp)
            window = self._live.push_many(obs)
            if window is None:
                self._state = "warming"
                return True

            pred = self.state.predictor.predict([window])[0]
            self._last_window, self._last_pred = window, pred
            self._state = "feeding"

        payload = self._last_payload()
        self._broadcast({"event": "snapshot", "data": payload})
        return True

    def _contiguous_run(self, pos: int) -> int:
        """从当前帧往前数，连续 15 分钟相邻的帧数（含自身）。

        这个数 ≥ 96 时，环形缓冲里 96 步全是**互不重叠的真实观测**，
        即"窗口完全由连续流攒成"；用它给界面一个可验证的滑动证据。
        """
        refs = self.state._frames.get(self.icao) or []
        if not (0 <= pos < len(refs)):
            return 0
        n = 1
        i = pos
        while i > 0 and refs[i].contiguous:
            n += 1
            i -= 1
        return n

    def _last_payload(self) -> Optional[Dict[str, Any]]:
        if self._last_window is None or self._last_pred is None:
            return None
        # 用内部 FrameRef（带 gap_min / contiguous），不是 frames() 的 dict 视图
        refs = self.state._frames.get(self.icao) or []
        pos = max(0, min(self._pos - 1, len(refs) - 1)) if refs else 0
        gap = refs[pos].gap_min if refs else 0
        stream = {
            "mode": "live",
            "state": self._state,
            "icao": self.icao,
            "rate_s": round(self.rate_s, 3),
            "rate_label": self.rate_label,
            # 本轮之前**连续** 15 分钟相邻的帧数 —— 用来判断"窗口是否真的在滑动"
            "contiguous_run": self._contiguous_run(pos),
            "ticks": self._ticks,
            "pos": self._pos,
            "total_frames": len(refs),
            "gap_min": gap,
            "contiguous": bool(refs[pos].contiguous) if refs else True,
            "buffered": self._live.buffered if self._live else 0,
            "seq_len": self._live.seq_len if self._live else 0,
            # 注意：这是"推入缓冲的观测步数"，不是产出的窗口数。
            # 相邻帧跳跃时一次 push 可能推入几十步，故它远大于 ticks。
            "steps_pushed": self._live.total_received if self._live else 0,
            "compute_ms": (round(list(self._compute_ms)[-1], 1)
                           if self._compute_ms else None),
            "caveat": "历史回放 · 调度压缩：观测取自真实采样帧，帧间真实间隔见 gap_min。",
        }
        return self.state.live_snapshot(self.icao, self._last_window, self._last_pred,
                                        total=len(refs), stream=stream, pos=pos)
