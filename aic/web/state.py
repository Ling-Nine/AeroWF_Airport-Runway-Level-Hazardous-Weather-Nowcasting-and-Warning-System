"""看板状态 —— 帧索引、预测缓存、快照构建。

本模块是「数据契约 → UI 组件」的唯一翻译层（映射表见 `docs/UI设计.md` §7）。
它只读 `Window` / `Prediction`，不做任何模型侧修改。

## 两条口径

```
模型口径  pred.level              <- 分类头输出（机场级）
规则口径  window.risk_level       <- RiskThresholds 业务阈值（机场级）
```

两者相等 → 高置信；分歧 → 提示人工复核。跑道级细节（哪条跑道侧风超限）
**全部来自物理计算**，不经过模型（见 `aic/inference/attribution.py`）。

## 为什么预测要缓存

AeroWF 单样本 CPU 前向 25~37 ms。若每次切帧都重算，400 帧的时间轴拖动会卡死。
故按机场一次性批量算好并缓存，`snapshot()` 只查表 + 计算派生曲线。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import RISK_DANGER, RISK_LEVELS, RISK_NORMAL, RISK_RESTRICTED, SystemConfig
from ..data.preprocess import ChannelMinMax
from ..data.risk_labels import RiskThresholds
from ..data.runway_heading import decompose_wind, runway_headings, wind_vector_to_dir
from ..data.schema import Window
from ..data.source import NpyWindowSource
from ..inference.predictor import Prediction
from ..system.risk import LEVEL_ACTION

WIND_X_COL, WIND_Y_COL = 1, 2

#: 等级 -> Web 十六进制色（`aic.system.risk.LEVEL_COLOR` 是 ANSI 转义，不能直接用于 Web）
LEVEL_HEX: Dict[int, str] = {
    RISK_NORMAL: "#35C759",
    RISK_RESTRICTED: "#FFB020",
    RISK_DANGER: "#FF4D4F",
}
#: 等级 -> 图标（颜色之外的第二重编码，色弱可读）
LEVEL_ICON: Dict[int, str] = {
    RISK_NORMAL: "●",
    RISK_RESTRICTED: "■",
    RISK_DANGER: "▲",
}

#: 采样间隔超过这个分钟数，视为"数据不连续"，时间轴画斜纹
GAP_THRESHOLD_MIN = 30


@dataclass
class FrameRef:
    """一帧的元信息 —— 时间轴一次性拿全部，避免逐帧请求。"""

    index: int                      # 数据源内序号（= /api/snapshot 的 i）
    timestamp: str
    rule_level: int                 # 规则口径等级
    risk_reasons: List[str] = field(default_factory=list)
    num_runways: int = 0
    gap_min: int = 0                # 与上一帧的间隔（分钟），0 = 首帧
    contiguous: bool = True         # 间隔 <= GAP_THRESHOLD_MIN
    danger_bookmark: bool = False   # 模型或规则判为危险 -> 书签
    #: 窗口级 METAR 物理量（每帧一个值，供时间轴画"能见度/云高"阶梯线）
    visibility_mi: Optional[float] = None
    cloud_height_ft: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "rule_level": self.rule_level,
            "rule_name": RISK_LEVELS[self.rule_level] if self.rule_level >= 0 else "未标注",
            "risk_reasons": list(self.risk_reasons),
            "num_runways": self.num_runways,
            "gap_min": self.gap_min,
            "contiguous": bool(self.contiguous),
            "danger_bookmark": bool(self.danger_bookmark),
            "visibility_mi": self.visibility_mi,
            "cloud_height_ft": self.cloud_height_ft,
        }


@dataclass
class Snapshot:
    """单帧全量快照 —— 前端一次 fetch 画完所有面板。"""

    frame: Dict[str, Any]
    decision: Dict[str, Any]
    runways: List[Dict[str, Any]]
    attribution: List[Dict[str, Any]]
    history: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame": self.frame,
            "decision": self.decision,
            "runways": self.runways,
            "attribution": self.attribution,
            "history": self.history,
        }


def _f(v: Any, nd: int = 3) -> Optional[float]:
    """安全转 float：NaN/Inf 一律给 None，避免 JSON 出现非法字面量。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, nd)


class DashboardState:
    """看板的全部状态。

    Args:
        data_dir / split / airports: 同 `NpyWindowSource`
        checkpoint: 权重路径；为空则随机初始化（**预测无意义，界面会显式标注**）
        bounds_path: 训练集落盘的 `bounds.json`。val/test 必须提供，否则归一化会泄漏。
        device: "auto" | "cpu" | "cuda"
        model_only_airports: 启动时预热预测的机场；None = 首次访问时惰性预热
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "test",
        airports: Optional[List[str]] = None,
        checkpoint: str = "",
        bounds_path: str = "",
        device: str = "auto",
        thresholds: Optional[RiskThresholds] = None,
        limit_per_airport: int = 0,
    ):
        self.data_dir = data_dir
        self.split = split
        self.checkpoint = checkpoint
        self.device = device
        self.thresholds = thresholds or RiskThresholds()

        # ---- 归一化参数：必须是训练集落盘的那份 ----
        self.bounds_path = bounds_path
        self.bounds_warning = ""
        if not self.bounds_path:
            if checkpoint:
                cand = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "bounds.json")
                if os.path.isfile(cand):
                    self.bounds_path = cand
            if not self.bounds_path:
                self.bounds_path = os.path.join("weights", "bounds.json")
        bounds = None
        if os.path.isfile(self.bounds_path):
            bounds = ChannelMinMax.load(self.bounds_path)
        elif split != "train":
            self.bounds_warning = (
                f"未找到 {self.bounds_path} —— 已在 {split!r} 上重新拟合归一化参数，"
                f"存在信息泄漏。请提供训练集落盘的 bounds.json。"
            )

        self.source = NpyWindowSource(
            data_dir, split=split, airports=airports, bounds=bounds,
        )

        # ---- 模型（惰性加载，避免 --describe 之类的轻量调用也要吃 torch）----
        self._predictor = None
        self.random_weights = not bool(checkpoint)

        # ---- 缓存 ----
        self._preds: Dict[str, List[Prediction]] = {}
        self._frames: Dict[str, List[FrameRef]] = {}
        self._windows: Dict[str, List[Window]] = {}
        self._latency: Dict[str, Dict[str, float]] = {}
        self._headings_cache: Dict[str, Any] = {}

        self._build_index()

        # 每机场截断（完整数据集单机场 test 就有 4066 帧，演示时常只取一段）
        self.limit_per_airport = int(limit_per_airport or 0)
        if self.limit_per_airport > 0:
            for icao in list(self._windows):
                self._windows[icao] = self._windows[icao][: self.limit_per_airport]
                self._frames[icao] = self._frames[icao][: self.limit_per_airport]

    # ------------------------------------------------------------------ 索引

    def _build_index(self) -> None:
        """按机场归集窗口，并算好时间轴需要的稀疏间隔标记。

        注意：帧序号 `FrameRef.index` 用的是**该机场内的顺序位置**，而不是
        `Window.index`。`Window.index` 是数据源内的全局序号（含其他机场的窗口），
        在载入多个机场时与机场内的位置不一致，直接拿来做 `/api/snapshot?i=` 与
        深链 `?i=` 会错位。
        """
        for w in self.source:
            self._windows.setdefault(w.icao, []).append(w)

        for icao, ws in self._windows.items():
            ws.sort(key=lambda x: x.timestamp)
            frames: List[FrameRef] = []
            prev_ts = None
            for ordinal, w in enumerate(ws):
                gap = 0
                if prev_ts is not None:
                    d = (w.timestamp - prev_ts) / np.timedelta64(1, "m")
                    gap = int(round(float(d)))
                frames.append(FrameRef(
                    index=ordinal,
                    timestamp=str(w.timestamp)[:16],
                    rule_level=w.risk_level,
                    risk_reasons=list(w.risk_reasons),
                    num_runways=w.num_runways,
                    gap_min=gap,
                    contiguous=(gap <= GAP_THRESHOLD_MIN) if prev_ts is not None else True,
                    # 规则口径的危险帧无需模型即可判定，先标上；模型口径的在预热后补
                    danger_bookmark=bool(w.risk_level == RISK_DANGER),
                    visibility_mi=_f(w.exo_continuous_physical.get("visibility"), 2),
                    cloud_height_ft=_f(w.exo_continuous_physical.get("cloud_height"), 0),
                ))
                prev_ts = w.timestamp
            self._frames[icao] = frames

    # ------------------------------------------------------------------ 模型

    @property
    def predictor(self):
        if self._predictor is None:
            from ..inference.predictor import TorchPredictor
            from ..models import AeroWF

            if self.checkpoint:
                model = AeroWF.load(self.checkpoint, map_location="cpu")
            else:
                import warnings
                warnings.warn("未提供 checkpoint，使用随机初始化模型 —— 预测结果无意义。",
                              stacklevel=2)
                model = AeroWF(self.source.model_config())
            self._predictor = TorchPredictor(
                model, device=self.device, thresholds=self.thresholds,
                top_k=SystemConfig().top_k_attribution,
            )
        return self._predictor

    def _ensure_preds(self, icao: str) -> None:
        """惰性预热：某机场第一次被访问时，一次性算完它全部帧。"""
        if icao in self._preds:
            return
        ws = self._windows.get(icao)
        if not ws:
            self._preds[icao] = []
            return
        out: List[Prediction] = []
        for i in range(0, len(ws), 16):
            out.extend(self.predictor.predict(ws[i: i + 16]))
        self._preds[icao] = out

        arr = np.array([p.latency_ms for p in out], dtype=float)
        self._latency[icao] = {
            "n": int(arr.size),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "mean_ms": round(float(arr.mean()), 2),
            "max_ms": round(float(arr.max()), 2),
        }
        # 危险书签：模型口径也参与（规则口径在建索引时已标上，只增不减）
        frames = self._frames[icao]
        for fr, p in zip(frames, out):
            if p.level == RISK_DANGER:
                fr.danger_bookmark = True

    # ------------------------------------------------------------------ 静态元信息

    def airports(self) -> List[str]:
        return sorted(self._windows.keys())

    def meta(self) -> Dict[str, Any]:
        desc = self.source.describe()
        pred_info: Dict[str, Any] = {}
        if not self.random_weights:
            try:
                pred_info = self.predictor.describe()
            except Exception as exc:  # pragma: no cover - 仅诊断用
                pred_info = {"error": str(exc)}

        return {
            "data": desc,
            "model": pred_info,
            "random_weights": self.random_weights,
            "checkpoint": self.checkpoint or None,
            "bounds_path": self.bounds_path if os.path.isfile(self.bounds_path) else None,
            "bounds_warning": self.bounds_warning,
            "airports": self.airports(),
            "risk_levels": RISK_LEVELS,
            "level_hex": {str(k): v for k, v in LEVEL_HEX.items()},
            "level_icon": {str(k): v for k, v in LEVEL_ICON.items()},
            "level_action": {str(k): v for k, v in LEVEL_ACTION.items()},
            "thresholds": self.thresholds.to_dict(),
            "gap_threshold_min": GAP_THRESHOLD_MIN,
            "runways": {icao: self._designators(icao) for icao in self.airports()},
            "caveats": [
                "模型输出为**机场级**风险；跑道级细节（侧风/顶风）来自物理计算，不经过模型。",
                f"样本采样间隔中位数约 7 小时，**不是连续 15 分钟序列**，时间轴已按实际采样点绘制。",
                "RiskThresholds 为占位值，上生产前须替换为机场实际运行标准并留存依据。",
                "跑道方位角磁差为 0，跑道下标与编号的对应关系为假定值，未按 AIP 核实。",
                "每个样本的 24h 曲线取自该窗口内部 96 个真实时间步，是连续的。",
            ],
        }

    def _designators(self, icao: str) -> List[Dict[str, Any]]:
        ws = self._windows.get(icao) or []
        if not ws:
            return []
        num = ws[0].num_runways
        try:
            hs = runway_headings(icao, num, warn_unverified=False)
        except (KeyError, ValueError):
            return [{"index": k, "designator": f"#{k}", "heading_true_deg": None,
                     "verified": False} for k in range(num)]
        return [{"index": h.index, "designator": h.designator,
                 "heading_true_deg": _f(h.heading_true_deg, 1),
                 "verified": bool(h.verified)} for h in hs]

    # ------------------------------------------------------------------ 帧列表

    def frames(self, icao: str) -> List[Dict[str, Any]]:
        frames = self._frames.get(icao, [])
        return [f.to_dict() for f in frames]

    def find_runs(self, icao: str, min_len: int = 2) -> List[Dict[str, Any]]:
        """找出采样最密的连续帧区段。

        已发布子集的采样是稀疏的（各机场 100 帧，间隔中位约 7 小时），
        但确实存在少量 15 分钟相邻的帧。实时演示优先用这些连续段，
        因为**只有相邻帧才真正体现"窗口滑动"**，其余情况窗口必须跳变。
        """
        refs = self._frames.get(icao) or []
        runs: List[List[int]] = []
        cur: List[int] = []
        for i, r in enumerate(refs):
            if not cur:
                cur = [i]
            elif r.contiguous:
                cur.append(i)
            else:
                runs.append(cur)
                cur = [i]
        if cur:
            runs.append(cur)

        out = []
        for run in runs:
            if len(run) < min_len:
                continue
            out.append({
                "start_pos": run[0],
                "end_pos": run[-1],
                "length": len(run),
                "start_index": refs[run[0]].index,
                "end_index": refs[run[-1]].index,
                "start_time": refs[run[0]].timestamp,
                "end_time": refs[run[-1]].timestamp,
                "step_min": refs[run[1]].gap_min if len(run) > 1 else 0,
                "danger_bookmarks": sum(1 for p in run if refs[p].danger_bookmark),
            })
        out.sort(key=lambda d: (-d["length"], d["start_pos"]))
        return out

    def observations_for(self, icao: str, pos: int) -> List[Any]:
        """重建某一帧的逐时刻观测序列，供 `LiveStreamSource` 攒帧。

        - 若前一帧与本帧是 15 分钟相邻，则本窗口的前 k 步来自前一帧的**真实**后段
          （因为前一帧的窗口也是 96 步的记录，重叠部分是同一批真实观测）；
        - 否则缓冲重置，只用本窗口自身连续的 96 步。

        两条路径用的都是**已发布的真实观测**，不做任何插值或编造。
        """
        from ..data.source import observations_from_window

        ws = self._windows.get(icao) or []
        refs = self._frames.get(icao) or []
        if not (0 <= pos < len(ws)):
            raise IndexError(f"帧位置越界：{pos}")

        w = ws[pos]
        T = w.runway_raw.shape[1]
        own = observations_from_window(w)          # 96 个真实时刻

        if pos == 0 or not refs[pos].contiguous:
            return own

        prev = ws[pos - 1]
        gap = refs[pos].gap_min or 15
        k = max(0, min(int(round(gap / 15)), T - 1))   # 本帧相对前帧滑动的步数
        if k == 0:
            return own

        prev_T = prev.runway_raw.shape[1]
        head = prev.runway_raw[:, prev_T - k:, :]      # 前一帧的最后 k 步（真实）
        merged = np.concatenate([head, w.runway_raw], axis=1)   # (N_max, k+T, C)
        merged = merged[:, -T:, :]                     # 取最近 T 步
        template = own[-1]
        out = []
        for t in range(T):
            # 时刻按真实时间基推进：timestamp 是窗口起点，第 t 步 = 起点 + t×15min
            ts = np.datetime64(w.timestamp) + np.timedelta64(t * 15, "m")
            out.append(type(template)(
                timestamp=ts,
                runway=merged[:, t, :].copy(),
                node_mask=template.node_mask.copy(),
                num_runways=template.num_runways,
                exo_categorical=dict(template.exo_categorical),
                exo_continuous=dict(template.exo_continuous),
                exo_continuous_physical=dict(template.exo_continuous_physical),
                weather_label=template.weather_label,
            ))
        return out

    def latency(self, icao: str) -> Dict[str, Any]:
        self._ensure_preds(icao)
        return {
            "airport": icao,
            "stats": self._latency.get(icao, {}),
            "backend": (self.predictor.describe() if not self.random_weights else {}),
            "batch_size": 16,
        }

    # ------------------------------------------------------------------ 快照

    def _headings(self, icao: str, num: int):
        """跑道方位角（带缓存）。

        `num` 非法（≤0）时**直接返回 None 且不写缓存** —— 否则一个错误的
        跑道数会把 `(icao, num)` 缓存成 None，之后正确的调用也拿到 None，
        表现为"跑道显示成 #0、顶风/侧风全是空"。
        """
        if not num or num <= 0:
            return None
        key = f"{icao}:{num}"
        if key not in self._headings_cache:
            try:
                self._headings_cache[key] = runway_headings(icao, num, warn_unverified=False)
            except (KeyError, ValueError):
                # 真实失败（跑道表缺失或跑道数不匹配）→ 缓存 None，避免反复抛异常
                self._headings_cache[key] = None
        return self._headings_cache[key]

    def snapshot(self, icao: str, i: int) -> Dict[str, Any]:
        """第 `i` 帧（数据源序号）的完整快照。"""
        ws = self._windows.get(icao) or []
        refs = self._frames.get(icao) or []
        if not ws:
            raise KeyError(f"没有机场 {icao} 的数据")
        pos = next((k for k, r in enumerate(refs) if r.index == i), None)
        if pos is None:
            raise KeyError(f"{icao} 没有序号 {i} 的帧")

        self._ensure_preds(icao)
        w = ws[pos]
        pred = self._preds[icao][pos]
        return self._assemble(icao, w, pred, pos=pos, total=len(refs),
                              gap_min=refs[pos].gap_min,
                              contiguous=refs[pos].contiguous,
                              prev_index=refs[pos - 1].index if pos > 0 else None,
                              next_index=refs[pos + 1].index if pos + 1 < len(refs) else None)

    def live_snapshot(self, icao: str, w: Window, pred: Prediction,
                      total: int, stream: Dict[str, Any], pos: int) -> Dict[str, Any]:
        """实时模式的快照 —— 与回放共用同一套组装逻辑，附带流状态。

        `pos` 必须显式传入（= 当前流到的机场内帧序号）。早先这里读的是 stream 里的
        一个键，键名重命名后取到默认值 0，导致**实时快照的帧序号恒为 0**，
        界面切回放时按序号对齐就永远落到第一帧。
        """
        snap = self._assemble(icao, w, pred, pos=pos,
                              total=total, gap_min=stream.get("gap_min", 0),
                              contiguous=bool(stream.get("contiguous", True)),
                              prev_index=None, next_index=None)
        snap["stream"] = stream
        snap["frame"]["mode"] = "live"
        return snap

    def _assemble(self, icao: str, w: Window, pred: Prediction, *,
                  pos: int, total: int, gap_min: int, contiguous: bool,
                  prev_index: Optional[int], next_index: Optional[int]) -> Dict[str, Any]:
        """把 (Window, Prediction) 组装成前端要的完整快照。回放与实时共用。

        快照的 `frame.index` 统一为**机场内序号**，与 `/api/frames` 的 `index` 一致，
        这样深链 `?i=` 与前一帧/后一帧导航不会因为多机场载入而错位。
        `Window.index` 是数据源内全局序号（含其他机场的偏移），放在 `window_index` 里备查。
        """
        runways = self._runway_rows(w)
        refs = self._frames.get(icao) or []
        history = self._history(w, refs, include_points=False)
        decision = self._decision(w, pred)
        attribution = self._attribution_items(pred, runways)

        frame = {
            "icao": icao,
            "index": pos,                 # 机场内序号，与 /api/frames 一致
            "window_index": w.index,      # 数据源内全局序号，仅供追溯
            "pos": pos,
            "total": total,
            "timestamp": str(w.timestamp)[:16],
            # timestamp 是窗口**起点**；这里同时给出区间两端，前端不再自己推算
            "window_start": self._window_bounds(w)["start"],
            "window_end": self._window_bounds(w)["end"],
            "forecast_target": str((w.timestamp + np.timedelta64(96 * 15, "m")))[:16],
            "num_runways": w.num_runways,
            "gap_min": gap_min,
            "contiguous": contiguous,
            "prev_index": prev_index,
            "next_index": next_index,
            "mode": "replay",
            "source": "AWOS 跑道观测（96 步 × 15 min = 24 h）+ METAR 例行报告",
        }
        return Snapshot(frame=frame, decision=decision,
                        runways=runways, attribution=attribution,
                        history=history).to_dict()

    # ---- 单帧派生 ----

    @staticmethod
    def _window_bounds(w: Window) -> Dict[str, str]:
        """窗口的时间区间。

        **`Window.timestamp` 是窗口的「起点」，不是终点** —— 这一点由数据本身确认：
        `hour_sin/hour_cos` 还原出的第 0 步时刻恰好等于 timestamp 的小时，
        数据集 README 也写明 `{split}_timestamps` 是 "Start timestamp of each sliding window"。

        96 步 × 15 分钟 => 起点到终点跨 95 × 15 = 23 h 45 min（96 个采样点覆盖的跨度）。
        早期版本把它当成终点（`ts - 95×15min`），界面上的时间区间因此整体偏了一天。
        """
        try:
            return {
                "start": str(w.timestamp)[:16],
                "end": str((w.timestamp + np.timedelta64(95 * 15, "m")))[:16],
            }
        except Exception:  # pragma: no cover
            return {"start": "", "end": ""}

    @staticmethod
    def _window_start(w: Window) -> str:
        """兼容旧调用：返回窗口起点。"""
        return DashboardState._window_bounds(w)["start"]

    def _runway_rows(self, w: Window) -> List[Dict[str, Any]]:
        """跑道风分解表 —— 纯物理计算，模型不参与。"""
        th = self.thresholds
        hs = self._headings(w.icao, w.num_runways)
        raw = w.runway_raw[: w.num_runways, -1, :]
        rows: List[Dict[str, Any]] = []
        for k in range(w.num_runways):
            wx, wy = float(raw[k, WIND_X_COL]), float(raw[k, WIND_Y_COL])
            speed = math.hypot(wx, wy)
            direction = wind_vector_to_dir(wx, wy)
            designator = hs[k].designator if hs else f"#{k}"
            heading = hs[k].heading_true_deg if hs else None
            row: Dict[str, Any] = {
                "index": k,
                "designator": designator,
                "heading_true_deg": _f(heading, 1),
                "wind_speed": _f(speed, 1),
                "wind_dir": _f(direction, 0),
                "headwind": None, "crosswind": None, "tailwind": None,
                "crosswind_ratio": None,
                "threshold_restricted": _f(th.crosswind_restricted_ms, 1),
                "threshold_danger": _f(th.crosswind_danger_ms, 1),
                "source": "物理计算（wind_x/wind_y 分解到跑道坐标系）",
                "verified": bool(hs[k].verified) if hs else False,
            }
            if heading is not None:
                d = decompose_wind(speed, direction, heading)
                ratio = d["abs_crosswind"] / max(th.crosswind_restricted_ms, 1e-6)
                row.update({
                    "headwind": _f(d["headwind"], 1),
                    "crosswind": _f(d["crosswind"], 1),
                    "tailwind": _f(d["tailwind"], 1),
                    "abs_crosswind": _f(d["abs_crosswind"], 1),
                    "crosswind_ratio": _f(ratio, 3),
                    "over_restricted": bool(ratio >= 1.0),
                    "over_danger": bool(d["abs_crosswind"] >= th.crosswind_danger_ms),
                })
            rows.append(row)
        return rows

    def _attribution_items(self, pred: Prediction,
                           runways: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """归因项 + 跑道编号（`Attribution.detail` 里已有人话说明，直接给前端）。"""
        by_idx = {r["index"]: r for r in runways}
        out: List[Dict[str, Any]] = []
        for a in pred.attribution:
            rs = by_idx.get(a.runway_index)
            out.append({
                "name": a.name,
                "value": _f(a.value, 1),
                "unit": a.unit,
                "severity": _f(a.severity, 3),
                "over": bool(a.severity >= 1.0),
                "runway_index": a.runway_index,
                "designator": rs["designator"] if rs else None,
                "detail": a.detail,
                "source": "物理归因（不经过模型，确定性计算）",
            })
        return out

    def _decision(self, w: Window, pred: Prediction) -> Dict[str, Any]:
        """决策层：模型口径 + 规则口径 + 一致性判定 + 建议动作。"""
        m, r = int(pred.level), int(w.risk_level)
        probs = [_f(p, 4) for p in np.asarray(pred.probs).ravel()]

        if r < 0:
            state, note = "unknown", "无规则标签，仅模型口径"
        elif m == r:
            state = "agree"
            note = "双口径一致，置信度可信" if m != RISK_DANGER else "双口径一致确认危险"
        elif m > r:
            state, note = "model_stricter", "模型比规则更严 —— 建议人工确认"
        else:
            state, note = "rule_stricter", "规则比模型更严 —— 建议人工确认"

        # 高置信：模型口径与规则口径一致，且最大概率 >= 0.85
        top = max(probs) if probs else 0.0
        confident = bool(state == "agree" and top >= 0.85)

        return {
            "model": {
                "level": m,
                "name": RISK_LEVELS[m],
                "confidence": _f(pred.confidence, 4),
                "probs": probs,
                "source": "AeroWF 分类头（机场级）",
            },
            "rule": {
                "level": r,
                "name": RISK_LEVELS[r] if r >= 0 else "未标注",
                "reasons": list(w.risk_reasons),
                "source": "RiskThresholds 业务阈值（物理量）",
            },
            "consistency": {"state": state, "note": note, "confident": confident},
            "action": LEVEL_ACTION.get(m, ""),
            "weather": {
                "weather_code_id": w.exo_categorical.get("weather_code_id"),
                "sky_condition": w.exo_categorical.get("sky_condition"),
                "has_gust": bool(w.exo_categorical.get("has_gust", 0)),
                "is_cavok": bool(w.exo_categorical.get("is_cavok", 0)),
                "visibility_mi": _f(w.exo_continuous_physical.get("visibility"), 2),
                "cloud_height_ft": _f(w.exo_continuous_physical.get("cloud_height"), 0),
                "source": "METAR 反标准化后的物理量（非模型输入值）",
            },
        }

    def _history(self, w: Window, refs: List[FrameRef],
                 include_points: bool = False) -> Dict[str, Any]:
        """时间轴 + 24h 物理曲线。

        `series` 是**该窗口内部 96 个真实时间步**（连续）；
        采样帧列表由 `/api/frames` 单独下发，快照默认不重复携带（省 ~60 KB/帧）。
        """
        num = w.num_runways
        raw = w.runway_raw[:num, :, :]
        hs = self._headings(w.icao, num)
        steps = raw.shape[1]

        wind_speed: List[float] = []
        crosswind: List[float] = []
        for t in range(steps):
            sp = [math.hypot(float(raw[k, t, WIND_X_COL]), float(raw[k, t, WIND_Y_COL]))
                  for k in range(num)]
            wind_speed.append(round(max(sp), 2) if sp else 0.0)
            if hs is None:
                continue
            cross = []
            for k in range(num):
                wx, wy = float(raw[k, t, WIND_X_COL]), float(raw[k, t, WIND_Y_COL])
                s = math.hypot(wx, wy)
                d = wind_vector_to_dir(wx, wy)
                cross.append(abs(s * math.sin(math.radians(
                    (d - hs[k].heading_true_deg) % 360.0))))
            crosswind.append(round(max(cross), 2) if cross else 0.0)

        th = self.thresholds
        return {
            "series": {
                "n": steps,
                "step_min": 15,
                "start": self._window_bounds(w)["start"],
                "end": self._window_bounds(w)["end"],
                "wind_speed": wind_speed,
                "crosswind": crosswind if len(crosswind) == steps else [],
                "source": "窗口内 96 个真实时间步（runway_raw → 跑道坐标系分解，逐跑道取最严）",
                "note": "这两条曲线是窗口内部连续观测（96 点 × 15 min）。",
            },
            "thresholds": {
                "wind_restricted": _f(th.wind_restricted_ms, 1),
                "wind_danger": _f(th.wind_danger_ms, 1),
                "crosswind_restricted": _f(th.crosswind_restricted_ms, 1),
                "crosswind_danger": _f(th.crosswind_danger_ms, 1),
                "vis_restricted": _f(th.vis_restricted_mi, 2),
                "vis_danger": _f(th.vis_danger_mi, 2),
                "ceiling_restricted": _f(th.ceiling_restricted_ft, 0),
                "ceiling_danger": _f(th.ceiling_danger_ft, 0),
            },
            "points": [r.to_dict() for r in refs] if include_points else None,
            "current_pos": next((k for k, r in enumerate(refs) if r.index == w.index), 0),
            "total": len(refs),
        }
