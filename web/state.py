"""看板状态 —— 帧索引、预测缓存、快照构建。

这是「数据契约 → UI 组件」的唯一翻译层。数据侧只读 `model.adapter` 的
`Window`，推理侧只读 `model.predict` 的 `Prediction`。

## 两个口径回答的是**两个不同的问题**

```
规则口径  PhysicalState -> rule_level()       "是否越过运行限制？"（侧风/风速/能见度/云高）
模型口径  risk.pth 分类头 -> P(不利天气)      "METAR 天气是否属不利类别？"（BR/RA/HZ）
```

它们**不是对同一问题的两次独立测量**，所以不能拿"是否一致"当置信度。实测就有一帧
规则判「受限」（17R/35L 侧风 9.4 m/s 越限）而模型判「无不利天气」（P=0.036）——
两者都对，只是问题不同。旧实现把"双口径一致"当高置信证据，那是概念错误，这里改掉了。

## 为什么预测要缓存

单样本 CPU 前向 ~9~16 ms。若每次切帧都重算，400 帧的时间轴拖动会卡死。
故按机场一次性批量算好并缓存，`snapshot()` 只查表 + 计算派生曲线。
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from model.adapter import (GOOD_WEATHER_ID, ChannelMinMax, NpyWindowSource, Window)
from model.predict import HorizonRisk, Prediction, TorchPredictor
from model.risk import (GOOD_WEATHER_LABEL, LEVEL_ACTION, RISK_DANGER, RISK_LEVELS,
                        RISK_NORMAL, RISK_RESTRICTED, UNKNOWN_PHENOMENON_LABEL,
                        RiskThresholds, phenomenon_label)
from model.runway import headings_for_icao, runway_wind_series

#: 等级 -> Web 十六进制色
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

#: 权重默认位置
DEFAULT_WEIGHTS = os.path.join("model", "airfm", "weights")


def _level_name(level: int) -> str:
    """等级名。

    ⚠ 必须挡住负数：`RISK_LEVELS[-1]` 在 Python 里是**负索引**，会取到最后一个元素
    "危险" —— 那会把「数据异常、未判级」显示成「危险」，恰好是最坏的方向。
    """
    return RISK_LEVELS[level] if 0 <= int(level) < len(RISK_LEVELS) else "未标注"


def _f(v: Any, nd: int = 3) -> Optional[float]:
    """安全转 float：NaN/Inf 一律给 None，避免 JSON 出现非法字面量。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, nd)


@dataclass
class FrameRef:
    """一帧的元信息 —— 时间轴一次性拿全部，避免逐帧请求。"""

    index: int
    timestamp: str
    rule_level: int
    risk_reasons: List[str] = field(default_factory=list)
    num_runways: int = 0
    gap_min: int = 0
    contiguous: bool = True
    danger_bookmark: bool = False
    visibility_mi: Optional[float] = None
    cloud_height_ft: Optional[float] = None
    weather_code_id: Optional[int] = None
    #: 模型口径的二值标记（预热后补）
    model_adverse: Optional[bool] = None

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
            "weather_code_id": self.weather_code_id,
            "model_adverse": self.model_adverse,
        }


class DashboardState:
    """看板的全部状态。"""

    def __init__(self, data_dir: str, split: str = "test",
                 airports: Optional[List[str]] = None,
                 checkpoint: str = "", forecast_checkpoint: str = "",
                 bounds_path: str = "", device: str = "auto",
                 thresholds: Optional[RiskThresholds] = None,
                 limit_per_airport: int = 0,
                 warm_airports: Optional[List[str]] = None):
        self.data_dir = data_dir
        self.split = split
        self.thresholds = thresholds or RiskThresholds()
        self.device = device
        self.limit_per_airport = int(limit_per_airport or 0)

        # ---- 归一化参数 ----
        self.bounds_path = bounds_path or os.path.join(DEFAULT_WEIGHTS, "bounds.json")
        bounds = ChannelMinMax.load(self.bounds_path) if os.path.isfile(self.bounds_path) else None
        self.bounds_warning = "" if bounds is not None else (
            f"未找到 {self.bounds_path} —— 预报输出无法反算成物理单位，服务不可用。"
        )

        self.source = NpyWindowSource(data_dir, split=split, airports=airports,
                                     bounds=bounds, limit_per_airport=self.limit_per_airport)

        # ---- 权重 ----
        self.checkpoint = checkpoint or os.path.join(DEFAULT_WEIGHTS, "risk.pth")
        self.forecast_checkpoint = forecast_checkpoint or os.path.join(
            DEFAULT_WEIGHTS, "forecast.pth")

        # ---- 惰性预测 ----
        self._predictor: Optional[TorchPredictor] = None
        self._preds: Dict[str, List[Prediction]] = {}
        self._latency: Dict[str, Dict[str, float]] = {}
        self._frames: Dict[str, List[FrameRef]] = {}
        self._windows: Dict[str, List[Window]] = {}

        self._build_index()
        for icao in (warm_airports or []):
            if icao in self._windows:
                self.ensure_preds(icao)

    # ------------------------------------------------------------------ 索引

    def _build_index(self) -> None:
        for w in self.source:
            self._windows.setdefault(w.icao, []).append(w)

        for icao, ws in self._windows.items():
            ws.sort(key=lambda x: x.timestamp)
            frames: List[FrameRef] = []
            prev = None
            for ordinal, w in enumerate(ws):
                gap = 0
                if prev is not None:
                    gap = int(round(float((w.timestamp - prev) / np.timedelta64(1, "m"))))
                frames.append(FrameRef(
                    index=ordinal,
                    timestamp=str(w.timestamp)[:16],
                    rule_level=w.risk_level,
                    risk_reasons=list(w.risk_reasons),
                    num_runways=w.num_runways,
                    gap_min=gap,
                    contiguous=(gap <= GAP_THRESHOLD_MIN) if prev is not None else True,
                    danger_bookmark=bool(w.risk_level == RISK_DANGER),
                    visibility_mi=_f(w.exo_continuous_physical.get("visibility"), 2),
                    cloud_height_ft=_f(w.exo_continuous_physical.get("cloud_height"), 0),
                    weather_code_id=w.exo_categorical.get("weather_code_id"),
                ))
                prev = w.timestamp
            self._frames[icao] = frames

    # ------------------------------------------------------------------ 模型

    @property
    def predictor(self) -> TorchPredictor:
        if self._predictor is None:
            self._predictor = TorchPredictor(
                self.checkpoint, self.forecast_checkpoint,
                bounds=self.source.bounds, thresholds=self.thresholds,
                device=self.device,
            )
        return self._predictor

    def ensure_preds(self, icao: str) -> None:
        """惰性预热：某机场第一次被访问时，一次性算完它全部帧。"""
        if icao in self._preds:
            return
        ws = self._windows.get(icao) or []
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

        # 上面那一组是 **batch=16 摊薄**后的值（面板预热与切帧查表的口径）。
        # 它不是"在线时延"—— 报在线时延必须用 batch=1。这里额外逐帧测少量样本，
        # 把两个口径都给出，避免把摊薄值当成单帧时延（实测差约 10 倍）。
        probe = ws[:min(12, len(ws))]
        online: List[float] = []
        for i, w in enumerate(probe):
            started = time.perf_counter()
            self.predictor.predict([w])
            if i:                      # 丢掉第一条（首次调用含惰性初始化开销）
                online.append((time.perf_counter() - started) * 1000.0)
        if online:
            a1 = np.asarray(online, dtype=float)
            self._latency[icao].update({
                "online_n": int(a1.size),
                "online_p50_ms": round(float(np.percentile(a1, 50)), 2),
                "online_p95_ms": round(float(np.percentile(a1, 95)), 2),
                "online_mean_ms": round(float(a1.mean()), 2),
            })
        for fr, p in zip(self._frames[icao], out):
            if p.now.level == RISK_DANGER or p.p_adverse >= 0.5:
                fr.danger_bookmark = True
            fr.model_adverse = bool(p.p_adverse >= 0.5)

    # ------------------------------------------------------------------ 元信息

    def airports(self) -> List[str]:
        return self.source.airports()

    def meta(self) -> Dict[str, Any]:
        desc = self.source.describe()
        try:
            model_info = self.predictor.describe()
        except Exception as exc:  # 仅诊断用；不要因此让整个看板起不来
            model_info = {"error": f"{type(exc).__name__}: {exc}"}

        return {
            "data": desc,
            "model": model_info,
            "checkpoint": self.checkpoint,
            "forecast_checkpoint": self.forecast_checkpoint,
            "bounds_path": self.bounds_path if os.path.isfile(self.bounds_path) else None,
            "bounds_warning": self.bounds_warning,
            "airports": self.airports(),
            "risk_levels": RISK_LEVELS,
            "level_hex": {str(k): v for k, v in LEVEL_HEX.items()},
            "level_icon": {str(k): v for k, v in LEVEL_ICON.items()},
            "level_action": {str(k): v for k, v in LEVEL_ACTION.items()},
            "thresholds": self.thresholds.to_dict(),
            "gap_threshold_min": GAP_THRESHOLD_MIN,
            "bench": self._bench(),
            "runways": {icao: self._designators(icao) for icao in self.airports()},
            "caveats": [
                "**运行限制**答的是「是否越过运行限制」（侧风/风速/能见度/云高，物理阈值，"
                "三档）；**天气现象**答的是「现在是什么天气」，**取自 METAR 实测报文**"
                "（雨/雾/霾…），不是模型预测。两者回答不同问题，不一致是正常的。",
                "天气现象名来自 METAR 报文；分类头（二分类）只当**旁证**：METAR 报良好而"
                "不利迹象偏高时显示「天气现象不明」，不猜现象名。",
                "模型输出为**机场级**（分类头把 N 条跑道聚合成一个机场表示）；跑道级细节全部来自**物理计算**。",
                "风场预报是**残差在 persistence 之上**：T+1 与「沿用上一观测」打平，"
                "T+4/T+8 有约 20% 正技巧（离线验证值，见模型面板）。",
                "预报时程的**能见度 / 云高沿用当前观测**（模型不预报它们），界面对此逐项标注。",
                "RiskThresholds 为**占位值**，上生产前须替换为机场实际运行标准并留存依据。",
                "跑道方位角磁差为 0，跑道下标与编号的对应关系为**假定值**，未按 AIP 核实。",
                "**插补不可用，故本服务不做插补**（实测输给 forward-fill 12~14 倍）。"
                "已发布数据实测**没有缺测**（1,372,800 个值里 0 个 NaN/Inf、0 个整步全零），"
                "所以本服务做的是**输入体检 + 拒绝判级**：形状 / 非有限值 / 跑道数越界 / METAR 无法反算，"
                "任一不通过就显示「未标注」并在顶部闪红条，而不是给一个看起来正常的等级。",
                "分类口径的**置信区间比 n 显示的窄得多**：发布数据的相邻窗口重叠 **95/96 步**"
                "（实测 `r[1][:-1] == r[0][1:]` 逐元素完全相等），target 只差 15 分钟，"
                "故**有效独立样本 ≈ n/96**。配对类的技巧比较不受影响，但 n 不能当独立样本去算置信区间。",
                self._sampling_caveat(),
            ],
        }

    def _bench(self) -> Optional[Dict[str, Any]]:
        """`scripts/bench.py` 的实测输出（若已跑过）。

        放在这里而不是写死在界面里，是为了守住"界面不出现写死的数字"这条设计基线：
        数字只有一处来源，且可复现。
        """
        path = os.path.join("scripts", "bench.json")
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    def _sampling_caveat(self) -> str:
        gaps = sorted(r.gap_min for frames in self._frames.values()
                      for r in frames if r.gap_min > 0)
        if not gaps:
            return "每个机场只有一个采样点，无法判断采样密度。"
        median = gaps[len(gaps) // 2]
        if median <= GAP_THRESHOLD_MIN:
            return f"相邻窗口间隔中位数 {median} 分钟，是连续滑窗。"
        return (f"相邻窗口间隔中位数 {median} 分钟（约 {median / 60:.1f} 小时）—— "
                f"这是**抽样子集**，不是连续 15 分钟序列；时间轴按实际采样点绘制。")

    def _designators(self, icao: str) -> List[Dict[str, Any]]:
        ws = self._windows.get(icao) or []
        if not ws:
            return []
        num = ws[0].num_runways
        hs = headings_for_icao(icao, num)
        if hs is None:
            return [{"index": k, "designator": f"#{k}", "heading_true_deg": None,
                     "verified": False} for k in range(num)]
        return [{"index": h.index, "designator": h.designator,
                 "heading_true_deg": _f(h.heading_true_deg, 1),
                 "verified": bool(h.verified)} for h in hs]

    # ------------------------------------------------------------------ 帧

    def frames(self, icao: str) -> List[Dict[str, Any]]:
        return [f.to_dict() for f in self._frames.get(icao, [])]

    def frame_refs(self, icao: str) -> List[FrameRef]:
        return self._frames.get(icao, [])

    def window_at(self, icao: str, pos: int) -> Window:
        ws = self._windows.get(icao)
        if not ws or not (0 <= pos < len(ws)):
            raise IndexError(f"{icao} 没有第 {pos} 个窗口（共 {len(ws or [])} 个）")
        return ws[pos]

    def find_runs(self, icao: str, min_len: int = 2) -> List[Dict[str, Any]]:
        """找出采样最密的连续帧区段（实时演示优先用这些段，只有相邻帧才真的在滑动）。"""
        refs = self._frames.get(icao) or []
        runs: List[List[int]] = []
        cur: List[int] = []
        for i, r in enumerate(refs):
            if not cur or r.contiguous:
                cur = cur + [i] if cur else [i]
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
                "start_pos": run[0], "end_pos": run[-1], "length": len(run),
                "start_index": refs[run[0]].index, "end_index": refs[run[-1]].index,
                "start_time": refs[run[0]].timestamp, "end_time": refs[run[-1]].timestamp,
                "step_min": refs[run[1]].gap_min if len(run) > 1 else 0,
                "danger_bookmarks": sum(1 for p in run if refs[p].danger_bookmark),
            })
        out.sort(key=lambda d: (-d["length"], d["start_pos"]))
        return out

    def observations_for(self, icao: str, pos: int) -> List[Any]:
        """重建某一帧的逐时刻观测序列，供实时流攒帧。

        相邻帧若正好 15 分钟相邻，本窗口前 k 步取**前一帧的真实后段**（发布数据实测
        窗口重叠 95/96 步，重叠部分是同一批真实观测）；否则只用本窗口自身 96 步。
        两条路径都是真实观测，不插值、不编造。
        """
        from model.adapter import observations_from_window

        ws = self._windows.get(icao) or []
        refs = self._frames.get(icao) or []
        if not (0 <= pos < len(ws)):
            raise IndexError(f"帧位置越界：{pos}")
        w = ws[pos]
        T = w.window_size
        own = observations_from_window(w)
        if pos == 0 or not refs[pos].contiguous:
            return own

        gap = refs[pos].gap_min or 15
        k = max(0, min(int(round(gap / 15)), T - 1))
        if k == 0:
            return own
        prev = ws[pos - 1]
        head = prev.runway_raw[:, -k:, :]                       # 前一帧最后 k 步（真实）
        merged = np.concatenate([head, w.runway_raw], axis=1)[:, -T:, :]
        template = own[-1]
        out = []
        for t in range(T):
            ts = np.datetime64(w.timestamp) + np.timedelta64(t * 15, "m")
            out.append(type(template)(
                timestamp=ts, runway=merged[:, t, :].copy(),
                node_mask=template.node_mask.copy(), num_runways=template.num_runways,
                exo_categorical=dict(template.exo_categorical),
                exo_continuous=dict(template.exo_continuous),
                exo_continuous_physical=dict(template.exo_continuous_physical),
                weather_label=template.weather_label,
            ))
        return out

    def latency(self, icao: str) -> Dict[str, Any]:
        self.ensure_preds(icao)
        return {
            "airport": icao,
            "stats": self._latency.get(icao, {}),
            "backend": self.predictor.describe(),
            "batch_size": 16,
        }

    # ------------------------------------------------------------------ 快照

    def snapshot(self, icao: str, i: int) -> Dict[str, Any]:
        ws = self._windows.get(icao) or []
        refs = self._frames.get(icao) or []
        if not ws:
            raise KeyError(f"没有机场 {icao} 的数据")
        pos = next((k for k, r in enumerate(refs) if r.index == i), None)
        if pos is None:
            raise KeyError(f"{icao} 没有序号 {i} 的帧")
        self.ensure_preds(icao)
        return self._assemble(
            icao, ws[pos], self._preds[icao][pos], pos=pos, total=len(refs),
            gap_min=refs[pos].gap_min, contiguous=refs[pos].contiguous,
            prev_index=refs[pos - 1].index if pos > 0 else None,
            next_index=refs[pos + 1].index if pos + 1 < len(refs) else None)

    def live_snapshot(self, icao: str, w: Window, pred: Prediction, total: int,
                      stream: Dict[str, Any], pos: int) -> Dict[str, Any]:
        snap = self._assemble(
            icao, w, pred, pos=pos, total=total, gap_min=stream.get("gap_min", 0),
            contiguous=bool(stream.get("contiguous", True)), prev_index=None, next_index=None)
        snap["stream"] = stream
        snap["frame"]["mode"] = "live"
        return snap

    # ---- 组装

    def _assemble(self, icao: str, w: Window, pred: Prediction, *, pos: int, total: int,
                  gap_min: int, contiguous: bool, prev_index: Optional[int],
                  next_index: Optional[int]) -> Dict[str, Any]:
        frame = {
            "icao": icao, "index": pos, "window_index": w.index, "pos": pos, "total": total,
            "timestamp": str(w.timestamp)[:16],
            "window_start": self._bounds(w)["start"], "window_end": self._bounds(w)["end"],
            "forecast_target": str(np.datetime64(w.timestamp) + np.timedelta64(96 * 15, "m"))[:16],
            "num_runways": w.num_runways, "gap_min": gap_min, "contiguous": contiguous,
            "prev_index": prev_index, "next_index": next_index, "mode": "replay",
            # 输入体检结果：ok=False 时界面必须显式警示，且此时模型未参与
            "data_quality": dict(w.data_quality or {"ok": True, "issues": []}),
            "source": "AWOS 跑道观测（96 步 × 15 min = 24 h）+ METAR 例行报告",
        }
        return {
            "frame": frame,
            "decision": self._decision(w, pred),
            "runways": self._runway_rows(w, pred.now),
            "forecast": self._forecast_rows(w, pred),
            "attribution": self._attribution_items(pred.now),
            "history": self._history(w),
        }

    @staticmethod
    def _bounds(w: Window) -> Dict[str, str]:
        """窗口时间区间。`timestamp` 是**起点**，96 个采样点跨 95×15 = 23h45m。"""
        try:
            return {"start": str(w.timestamp)[:16],
                    "end": str(np.datetime64(w.timestamp) + np.timedelta64(95 * 15, "m"))[:16]}
        except Exception:
            return {"start": "", "end": ""}

    def _decision(self, w: Window, pred: Prediction) -> Dict[str, Any]:
        """决策层：运行限制（规则口径·三档）+ 天气现象（METAR 实况），**并列而非互证**。"""
        now = pred.now
        return {
            "rule": {
                "level": int(now.level),
                "name": _level_name(now.level),
                "reasons": list(now.reasons),
                "source": "物理阈值（侧风/风速/能见度/云高）",
                "question": "是否越过运行限制",
            },
            "phenomenon": self._phenomenon(w, pred),
            "action": LEVEL_ACTION.get(now.level, ""),
            "weather": {
                "weather_code_id": w.exo_categorical.get("weather_code_id"),
                "sky_condition": w.exo_categorical.get("sky_condition"),
                "has_gust": bool(w.exo_categorical.get("has_gust", 0)),
                "is_cavok": bool(w.exo_categorical.get("is_cavok", 0)),
                "visibility_mi": _f(w.exo_continuous_physical.get("visibility"), 2),
                "cloud_height_ft": _f(w.exo_continuous_physical.get("cloud_height"), 0),
                "source": "METAR 反标准化后的物理量",
            },
        }

    def _phenomenon(self, w: Window, pred: Prediction) -> Dict[str, Any]:
        """天气现象的展示对象 —— **面向值班人员，不出现术语**。

        现象名取自 **METAR 报文里的天气码**（实测报告），不是模型预测：分类头是二分的，
        本来就分不出雨 / 雾 / 霾，硬让它猜等于编。分类头只当一条**旁证** ——
        METAR 报良好而不利迹象偏高时改说「天气现象不明」，不猜一个现象名。

        三态：
            normal   METAR 报良好且无不利迹象              -> 浅蓝
            adverse  METAR 报了具体现象（已翻成中文）        -> 橙
            unknown  报良好但另有不利迹象 / 天气码翻译不出     -> 橙（不明时不给安全色）
        """
        th = self.thresholds
        vocab = self.source.weather_vocab
        code = w.exo_categorical.get("weather_code_id")
        abbrev = vocab.get(int(code)) if code is not None else None
        p = pred.p_adverse
        code_says_good = (code is not None and int(code) == GOOD_WEATHER_ID)

        if not pred.data_ok:
            state, label = "unknown", UNKNOWN_PHENOMENON_LABEL
            note = "本帧数据异常，未判天气"
        elif not code_says_good and abbrev is not None:
            state, label = "adverse", phenomenon_label(code, vocab)
            note = f"METAR 报 {abbrev}"
        elif not code_says_good:
            # 天气码不在词表里：翻译不出来就说"不明"并带上原始码，不猜
            state, label = "unknown", phenomenon_label(code, vocab)
            note = f"天气码 {code} 不在词表内"
        elif p >= th.adverse_hint_p:
            state, label = "unknown", UNKNOWN_PHENOMENON_LABEL
            note = f"METAR 报良好，另有不利迹象 {p:.2f}"
        else:
            state, label = "normal", GOOD_WEATHER_LABEL
            note = "METAR 报良好"

        return {
            "state": state, "label": label, "note": note,
            "code": None if code is None else int(code), "abbrev": abbrev,
            "p_adverse": _f(p, 3), "p_hint": _f(th.adverse_hint_p, 2),
            "is_good_code": bool(code_says_good),
        }

    @staticmethod
    def _rw_dict(rw: Any) -> Dict[str, Any]:
        return {
            "index": rw.index, "designator": rw.designator,
            "heading_true_deg": _f(rw.heading_true_deg, 1),
            "wind_speed": _f(rw.wind_speed, 1), "wind_dir": _f(rw.wind_dir, 0),
            "headwind": _f(rw.headwind, 1), "tailwind": _f(rw.tailwind, 1),
            "crosswind": _f(rw.crosswind, 1), "abs_crosswind": _f(rw.abs_crosswind, 1),
            "verified": bool(rw.verified),
        }

    def _exceedance(self, rw: Any) -> Dict[str, Any]:
        """一条跑道的越限判定 —— **侧风与风速各自判定，再合并成一个格状态**。

        曾经只看侧风。风与跑道近乎对齐时侧风很小，于是 30 m/s 的顶风在跑道格上
        毫无标记（实测过这一帧：18L/36R 风 30.0、侧风仅 5.2 → 格子无警示），
        而风速其实早已超过危险阈值。危害里"大风"与"侧风"是两回事，都要看。

        `over_restricted` / `over_danger` 是合并后的结果，供格子着色使用；
        各自的子标志用来在 tooltip 里说清**是哪一项**越的限。
        """
        th = self.thresholds
        cw, wd = rw.abs_crosswind, rw.wind_speed
        out = {
            "crosswind_ratio": _f(rw.crosswind_ratio(th.crosswind_restricted_ms), 3),
            "wind_ratio": _f(wd / th.wind_restricted_ms if wd is not None else None, 3),
            "over_restricted_crosswind": bool(
                cw is not None and cw >= th.crosswind_restricted_ms),
            "over_danger_crosswind": bool(
                cw is not None and cw >= th.crosswind_danger_ms),
            "over_restricted_wind": bool(
                wd is not None and wd >= th.wind_restricted_ms),
            "over_danger_wind": bool(wd is not None and wd >= th.wind_danger_ms),
            "threshold_restricted": _f(th.crosswind_restricted_ms, 1),
            "threshold_danger": _f(th.crosswind_danger_ms, 1),
            "threshold_wind_restricted": _f(th.wind_restricted_ms, 1),
            "threshold_wind_danger": _f(th.wind_danger_ms, 1),
        }
        out["over_restricted"] = (out["over_restricted_crosswind"]
                                  or out["over_restricted_wind"])
        out["over_danger"] = out["over_danger_crosswind"] or out["over_danger_wind"]
        return out

    def _runway_rows(self, w: Window, now: HorizonRisk) -> List[Dict[str, Any]]:
        rows = []
        for rw in now.winds:
            d = self._rw_dict(rw)
            d.update(self._exceedance(rw))
            d["source"] = "物理计算（wind_x/wind_y 分解到跑道坐标系）"
            rows.append(d)
        return rows

    def _forecast_rows(self, w: Window, pred: Prediction) -> Dict[str, Any]:
        """预报面板的数据：每个时程、每条跑道的风况 + 判级 + 归因。"""
        horizons = []
        for hz in pred.forecast:
            rows = []
            for rw in hz.winds:
                d = self._rw_dict(rw)
                d.update(self._exceedance(rw))   # 与「此刻」用同一套侧风+风速判定
                rows.append(d)
            horizons.append({
                "horizon_steps": hz.horizon_steps, "minutes": hz.minutes,
                "label": hz.label, "level": hz.level, "level_name": _level_name(hz.level),
                "reasons": list(hz.reasons), "runways": rows,
                "exo_carried": bool(hz.exo_carried),
                "attribution": [self._attr_dict(a) for a in hz.attribution],
            })
        # 与此刻对比：风的变化量（让"预报了什么"看得见）
        now_by = {r["index"]: r for r in self._runway_rows(w, pred.now)}
        for hz in horizons:
            for r in hz["runways"]:
                base = now_by.get(r["index"]) or {}
                if r.get("wind_speed") is not None and base.get("wind_speed") is not None:
                    r["wind_speed_delta"] = _f(r["wind_speed"] - base["wind_speed"], 1)
                if (r.get("abs_crosswind") is not None
                        and base.get("abs_crosswind") is not None):
                    r["crosswind_delta"] = _f(r["abs_crosswind"] - base["abs_crosswind"], 1)
        return {"horizons": horizons, "exo_note": "预报时程的能见度/云高沿用当前观测"}

    @staticmethod
    def _attr_dict(a: Any) -> Dict[str, Any]:
        return {
            "name": a.name, "value": _f(a.value, 1), "unit": a.unit,
            "severity": _f(a.severity, 3), "over": bool(a.severity is not None
                                                       and a.severity >= 1.0),
            "runway_index": a.runway_index, "detail": a.detail,
            "threshold": _f(a.threshold, 2), "when": a.when,
            "source": "物理归因（不经过模型，确定性计算）",
        }

    def _attribution_items(self, now: HorizonRisk) -> List[Dict[str, Any]]:
        by_idx = {r.index: r for r in now.winds}
        out = []
        for a in now.attribution:
            d = self._attr_dict(a)
            rs = by_idx.get(a.runway_index)
            d["designator"] = rs.designator if rs else None
            out.append(d)
        return out

    def _history(self, w: Window) -> Dict[str, Any]:
        num = w.num_runways
        speeds, crosses = runway_wind_series(w.runway_raw, num, w.headings)
        th = self.thresholds
        # 这里曾有两个字段 `current_pos` / `total`：前端一次都没用过（grep 0 次），
        # 而且 `current_pos` 是**错的** —— 它拿 w.index（数据源内全局序号）去比
        # refs[].index（机场内序号），ZBAA 之后的机场恒失配、恒返回 0。直接删掉，
        # 不留"看起来有值但其实是错的"字段。
        return {
            "series": {
                "n": w.window_size, "step_min": 15,
                "start": self._bounds(w)["start"], "end": self._bounds(w)["end"],
                # 用 _f() 而不是裸 round：坏数据（NaN/Inf）必须变成 null，
                # 否则 json.dumps 会输出非法的 `NaN` 字面量，浏览器 JSON.parse 直接抛错 ——
                # 表现为"该机场整页取帧失败"，而服务端一声不吭。
                "wind_speed": [_f(x, 2) for x in speeds],
                "crosswind": [_f(x, 2) for x in crosses],
                "source": "窗口内 96 个真实时间步（runway_raw → 跑道坐标系分解，逐跑道取最严）",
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
        }


__all__ = ["DashboardState", "FrameRef", "LEVEL_HEX", "LEVEL_ICON"]
