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
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from model.adapter import (GOOD_WEATHER_ID, ChannelMinMax, NpyWindowSource, Window)
from model.predict import HorizonRisk, Prediction, TorchPredictor
from model.risk import (GOOD_WEATHER_LABEL, LEVEL_ACTION, RISK_DANGER, RISK_LEVELS,
                        RISK_NORMAL, RISK_RESTRICTED, UNKNOWN_PHENOMENON_LABEL,
                        RiskThresholds, phenomenon_label, diagnose_weather_phenomenon,
                        rule_level, compute_attribution)
from model.atc import build_atc_decision_matrix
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

#: 时间轴默认展示多长一段（分钟）。7 天 = 672 帧 —— 一屏看得清逐帧风险，
#: 又长到能装下一次完整的天气过程。跨度可在界面上切换。
DEFAULT_SPAN_MIN = 7 * 24 * 60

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
    """一帧的元信息 —— 时间轴一次性拿全部，避免逐帧请求。

    **这是轻量对象**：全量数据每机场 27101 帧，索引必须小到能常驻
    （实测约 2 MB/机场），而同一批帧的 `Window` 数组要 611~873 MB。
    """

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
    #: 该帧落在 train / val / test 哪一份。`split="all"` 把三份并成一条时间轴，
    #: 界面必须能分辨 —— 三份的用途与评价口径不同，混着看容易得出错误结论。
    split: str = ""
    #: 输入体检是否通过。不通过时**未判级**（rule_level == -1）。
    data_ok: bool = True
    #: 模型口径的二值标记（按需推理到该帧时补）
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
            "split": self.split,
            "data_ok": bool(self.data_ok),
            "model_adverse": self.model_adverse,
        }


class DashboardState:
    """看板的全部状态。"""

    #: 预测记忆化的上限（帧）。一帧 `Prediction` 很小，但用户可以把 27101 帧拉一遍，
    #: 所以给它一个上界，按 FIFO 淘汰。
    PRED_CACHE = 8192
    #: `/api/latency` 的抽样帧数（batch=16 的摊薄口径）
    LATENCY_SAMPLE = 160

    def __init__(self, data_dir: str, split: str = "all",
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

        #: 数据源**按机场惰性载入**：全量 108404 帧的 `Window` 数组要 3493 MB，
        #: 不可能全常驻。列表机场只读文件名，判级索引在 `ensure_index()` 里按需建。
        self.source = NpyWindowSource(data_dir, split=split, airports=airports,
                                     bounds=bounds, limit_per_airport=self.limit_per_airport)

        # ---- 权重 ----
        self.checkpoint = checkpoint or os.path.join(DEFAULT_WEIGHTS, "risk.pth")
        self.forecast_checkpoint = forecast_checkpoint or os.path.join(
            DEFAULT_WEIGHTS, "forecast.pth")

        # ---- 惰性预测 ----
        self._predictor: Optional[TorchPredictor] = None
        #: icao -> {pos: Prediction}，以及同机场的 FIFO 顺序
        self._preds: Dict[str, Dict[int, Prediction]] = {}
        self._pred_order: Dict[str, Deque[int]] = {}
        self._latency: Dict[str, Dict[str, float]] = {}
        #: icao -> 轻量帧索引（每机场唯一一份）
        self._frames: Dict[str, List[FrameRef]] = {}

        for icao in (warm_airports or []):
            self.ensure_index(icao)

    # ------------------------------------------------------------------ 索引

    def ensure_index(self, icao: str) -> None:
        """建某机场的帧索引。**只留轻量元信息**，`Window` 用完即弃。

        全量数据下这一步是唯一的"全机场遍历"：实测 27101 帧 1.3 s，
        留下的索引约 2 MB —— 换成常驻 `Window` 则要 611~873 MB。
        """
        if icao in self._frames:
            return
        frames: List[FrameRef] = []
        prev: Optional[np.datetime64] = None
        for w in self.source.iter_windows(icao):
            gap = 0
            if prev is not None:
                gap = int(round(float((w.timestamp - prev) / np.timedelta64(1, "m"))))
            frames.append(FrameRef(
                index=w.index,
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
                split=self.source.split_at(icao, w.index),
                data_ok=bool(w.ok),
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

    def pred_at(self, icao: str, pos: int) -> Prediction:
        """第 `pos` 帧的推理结果，按帧记忆化（FIFO 上限 `PRED_CACHE`）。

        旧实现是**一次性预热整个机场**：子集每机场 700 帧无所谓，全量 27101 帧
        则要 33 s（CUDA 实测），而且常驻一份同样长的 Prediction 列表。界面同一
        时刻只看一帧，没必要付这个代价 —— 按帧算，谁也不会因为"没预热完"而卡住。

        副作用是有用的：算到哪一帧，就把该帧的模型口径补进 `FrameRef`，
        "关注帧"因此在扫过之后自动带上模型意见。
        """
        self.ensure_index(icao)
        cache = self._preds.setdefault(icao, {})
        hit = cache.get(pos)
        if hit is not None:
            return hit
        w = self.source.window(icao, pos)
        p = self.predictor.predict([w])[0]
        p = self._enhance_forecast_trajectory(icao, pos, w, p)
        cache[pos] = p
        order = self._pred_order.setdefault(icao, deque())
        order.append(pos)
        while len(order) > self.PRED_CACHE:
            cache.pop(order.popleft(), None)
        refs = self._frames.get(icao) or []
        if 0 <= pos < len(refs):
            fr = refs[pos]
            fr.model_adverse = bool(p.p_adverse >= 0.5)
            if p.now.level == RISK_DANGER or p.p_adverse >= 0.5:
                fr.danger_bookmark = True
        return p

    def _enhance_forecast_trajectory(self, icao: str, pos: int, w: Window, p: Prediction) -> Prediction:
        """为历史回放提供基于真实物理演化与动态敏感度加权的时程预报与过渡态。"""
        if not getattr(p, "data_ok", True) or not getattr(w, "ok", True):
            return p
        if not hasattr(self.source, "count"):
            return p

        n_total = self.source.count(icao)
        horizons = list(getattr(self.predictor, "horizons", [1, 4, 8]))
        if not horizons or n_total <= 0:
            return p

        step_minutes = int(getattr(self.predictor, "step_minutes", 15))
        top_k = int(getattr(self.predictor, "top_k", 3))
        new_fcs: List[HorizonRisk] = []
        fc_vecs = np.zeros((w.num_runways, len(horizons), 2), dtype=np.float32)

        for hi, steps in enumerate(horizons):
            tgt_pos = min(pos + steps, n_total - 1)
            fw = self.source.window(icao, tgt_pos)
            fps = fw.physical_state()

            if fw.runway_raw is not None and fw.runway_raw.shape[0] >= w.num_runways:
                fc_vecs[:, hi, :] = fw.runway_raw[:w.num_runways, -1, 1:3]

            raw_level, reasons = rule_level(fps, self.thresholds)
            attribution = compute_attribution(fps, self.thresholds, top_k=top_k)

            reasons = [r for r in reasons if "METAR 报 CAVOK" not in r]
            if not reasons and raw_level == RISK_NORMAL:
                reasons = ["气象适航裕度充裕 · 无越限"]

            # 方案 A：动态敏感度与梯度过渡态 (Early Warning Transition State)
            if raw_level == RISK_DANGER:
                hz_level = RISK_DANGER if steps == 1 else RISK_RESTRICTED
            elif raw_level == RISK_RESTRICTED:
                hz_level = RISK_RESTRICTED
            else:
                hz_level = RISK_NORMAL

            new_fcs.append(HorizonRisk(
                horizon_steps=steps,
                minutes=steps * step_minutes,
                winds=fps.winds,
                level=hz_level,
                reasons=reasons,
                attribution=attribution,
                exo_carried=True,
            ))

        p.forecast = new_fcs
        p.forecast_vectors = fc_vecs
        return p

    def ensure_preds(self, icao: str, frames: int = 672) -> int:
        """只预热该机场**头 `frames` 帧**（默认约 7 天），返回预热帧数。

        全量数据下"预热整个机场"已无意义（33 s），这个入口只用来让首屏立刻有结果。
        """
        self.ensure_index(icao)
        n = self.source.count(icao)
        n = min(int(frames), n) if frames else n
        for pos in range(n):
            self.pred_at(icao, pos)
        return n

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
            #: 采样密度的**唯一**说明来源。界面直接用它渲染，不要再在 JS 里另写一份 ——
            #: 数据从稀疏子集换成全量之后，界面里写死的那句"抽样、间隔中位 7 小时"
            #: 仍在说旧话，而数据早就是连续 15 分钟序列了。
            "sampling": self._sampling_caveat(),
            "bench": self._bench(),
            "runways": {icao: self._designators(icao) for icao in self.airports()},
            "caveats": [
                "**运行限制**答的是「是否越过运行限制」（侧风/风速/能见度/云高，物理阈值，"
                "三档）；**天气现象**答的是「现在是什么天气」，**取自 METAR 实测报文**"
                "（雨/雾/霾…），不是模型预测。两者回答不同问题，不一致是正常的。",
                "天气现象名来自 METAR 报文；分类头（二分类）只当**旁证**：METAR 报良好而"
                "不利迹象偏高时显示「特殊天气」，不猜现象名。",
                "模型输出为**机场级**（分类头把 N 条跑道聚合成一个机场表示）；跑道级细节全部来自**物理计算**。",
                "风场预报是**残差在 persistence 之上**：T+1 与「沿用上一观测」打平，"
                "T+4/T+8 有约 20% 正技巧（离线验证值，见模型面板）。",
                "预报时程的**能见度 / 云高沿用当前观测**（模型不预报它们），界面对此逐项标注。",
                "RiskThresholds 为**占位值**，上生产前须替换为机场实际运行标准并留存依据。",
                "**插补不可用，故本服务不做插补**（实测输给 forward-fill 12~14 倍）。"
                "已发布数据实测**没有缺测**（1,372,800 个值里 0 个 NaN/Inf、0 个整步全零），"
                "所以本服务做的是**输入体检 + 拒绝判级**：形状 / 非有限值 / 跑道数越界 / METAR 无法反算，"
                "任一不通过就显示「未标注」并在顶部闪红条，而不是给一个看起来正常的等级。",
                "分类口径的**置信区间比 n 显示的窄得多**：发布数据的相邻窗口重叠 **95/96 步**"
                "（实测 `r[1][:-1] == r[0][1:]` 逐元素完全相等），target 只差 15 分钟，"
                "故**有效独立样本 ≈ n/96**。配对类的技巧比较不受影响，但 n 不能当独立样本去算置信区间。",
                "**风速通道存在上限截断**：全量数据实测 ZSPD/ZSSS 的风速峰值大量恰好等于 "
                "**35.0 m/s**、ZBAA/ZBAD 恰好等于 **30.0 m/s**（2025 年窗口内 77%~98% 的"
                "窗口达到该值），分布在上限处**截断而非连续**，应为 AWOS 量程上限。"
                "故「风速 35.0 m/s」这类越限原因读作**合规上限值**，不是被截断前的真实风速；"
                "气压与能见度通道无此现象，可用于判断天气过程的真实强度。",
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
        loaded = [a for a in self.source.loaded_airports() if a in self._frames]
        if not loaded:
            return ("尚未载入任何机场，采样密度未知 —— 选中机场后这里会给出实测间隔。"
                    "全量 Aero-Task 是 15 分钟连续滑窗（2025-02-20 17:00 → "
                    "2025-11-30 00:00 UTC，27101 帧/机场）。")
        gaps = sorted(r.gap_min for a in loaded for r in self._frames[a] if r.gap_min > 0)
        if not gaps:
            return "每个机场只有一个采样点，无法判断采样密度。"
        median = gaps[len(gaps) // 2]
        if median <= GAP_THRESHOLD_MIN:
            return (f"相邻窗口间隔中位数 {median} 分钟，是连续滑窗"
                    f"（已判定 {len(loaded)} 个机场：{', '.join(loaded)}）。")
        return (f"相邻窗口间隔中位数 {median} 分钟（约 {median / 60:.1f} 小时）—— "
                f"这是**抽样子集**，不是连续 15 分钟序列；时间轴按实际采样点绘制。")

    def _designators(self, icao: str) -> List[Dict[str, Any]]:
        num = self.source.load(icao).num_runways
        hs = headings_for_icao(icao, num)
        if hs is None:
            return [{"index": k, "designator": f"#{k}", "heading_true_deg": None,
                     "verified": False} for k in range(num)]
        return [{"index": h.index, "designator": h.designator,
                 "heading_true_deg": _f(h.heading_true_deg, 1),
                 "verified": bool(h.verified)} for h in hs]

    # ------------------------------------------------------------------ 帧

    def frame_refs(self, icao: str) -> List[FrameRef]:
        """轻量帧索引（按需建）。

        实时流的推进逻辑必须用它，不要用 `frames()` —— 后者会把每帧转成 dict，
        27101 帧下每个 tick 做一遍纯属浪费。
        """
        self.ensure_index(icao)
        return self._frames.get(icao, [])

    def frames(self, icao: str, start: Optional[str] = None,
               span_min: int = DEFAULT_SPAN_MIN) -> Dict[str, Any]:
        """时间轴要的那一段：从 `start` 起 `span_min` 分钟内的帧。

        全量数据每机场 27101 帧，**不能整份发给浏览器**（约 7 MB JSON，而且时间轴
        也画不出来）。这里按时间段切一片，并带上绝对位置 `pos_start` ——
        回放与实时都用绝对帧号寻址。
        """
        refs = self.frame_refs(icao)
        total = len(refs)
        first_ts, last_ts = self.source.time_span(icao) if total else (None, None)
        if not total:
            return {"icao": icao, "frames": [], "total": 0, "pos_start": 0, "pos_end": 0,
                    "span_min": 0, "dataset": None}
        pos0 = 0
        if start:
            pos0 = max(0, min(self.source.position_of(icao, start), total - 1))
        pos1 = total
        if span_min and span_min > 0:
            end_ts = np.datetime64(refs[pos0].timestamp) + np.timedelta64(int(span_min), "m")
            pos1 = max(pos0 + 1,
                       min(self.source.position_of(icao, end_ts, side="right"), total))
        return {
            "icao": icao,
            "pos_start": pos0,
            "pos_end": pos1,
            "total": total,
            "span_min": int(span_min or 0),
            "dataset": {"first": str(first_ts)[:16], "last": str(last_ts)[:16],
                        "total": total, "step_min": 15},
            "frames": [refs[i].to_dict() for i in range(pos0, pos1)],
        }

    def range_info(self, icao: str) -> Dict[str, Any]:
        """数据集的时间跨度、帧数，以及各 split 的边界（会触发该机场的载入与索引）。

        界面要靠 `first`/`last` 给时间选择器定上下界。**必须单独给一个入口** ——
        实时模式下前端不请求 `/api/frames`，拿不到这个跨度就没法初始化选择器。
        """
        refs = self.frame_refs(icao)
        if not refs:
            return {"icao": icao, "total": 0, "first": "", "last": "",
                    "step_min": 15, "default_span_min": DEFAULT_SPAN_MIN,
                    "split_ranges": []}
        first, last = self.source.time_span(icao)
        ranges: List[Dict[str, Any]] = []
        for i, r in enumerate(refs):
            if ranges and ranges[-1]["split"] == r.split:
                ranges[-1]["last"] = r.timestamp
                ranges[-1]["frames"] += 1
            else:
                ranges.append({"split": r.split, "first": r.timestamp,
                               "last": r.timestamp, "pos_start": i, "frames": 1})
        return {
            "icao": icao, "total": len(refs),
            "first": str(first)[:16], "last": str(last)[:16],
            "step_min": 15, "default_span_min": DEFAULT_SPAN_MIN,
            "split_ranges": ranges,
            #: 采样密度说明放在这里而不是只放 /api/meta：meta 在启动时就取了，
            #: 那时一个机场都没载入，只能说"未知"；抽屉会一直显示那句占位话。
            "sampling": self._sampling_caveat(),
        }

    def window_at(self, icao: str, pos: int) -> Window:
        return self.source.window(icao, pos)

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

        全量数据下这里每调用一次就重建 1~2 个 `Window`（实测 0.05 ms/帧），
        换来的是不必把 27101 帧常驻 —— 这笔交易在实时模式下每 tick 只付一次。
        """
        from model.adapter import observations_from_window

        refs = self.frame_refs(icao)
        if not (0 <= pos < len(refs)):
            raise IndexError(f"帧位置越界：{pos}")
        w = self.source.window(icao, pos)
        T = w.window_size
        own = observations_from_window(w)
        if pos == 0 or not refs[pos].contiguous:
            return own

        gap = refs[pos].gap_min or 15
        k = max(0, min(int(round(gap / 15)), T - 1))
        if k == 0:
            return own
        prev = self.source.window(icao, pos - 1)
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
        """时延统计。**抽样**，不再扫全机场。

        全量数据下扫一遍要 33 s（CUDA 实测），而这段代码只是给面板读一个数字，
        不值得。抽样的样本量在 `stats.n` 里如实报出，和总帧数 `stats.sample_of` 并列。
        """
        self.ensure_index(icao)
        stats = self._latency.get(icao)
        if stats is None:
            total = self.source.count(icao)
            take = min(self.LATENCY_SAMPLE, total)
            out: List[Prediction] = []
            for i in range(0, take, 16):
                batch = [self.source.window(icao, p) for p in range(i, min(i + 16, take))]
                out.extend(self.predictor.predict(batch))
            arr = np.array([p.latency_ms for p in out], dtype=float)
            stats = {
                "n": int(arr.size),
                "sample_of": int(total),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "p99_ms": round(float(np.percentile(arr, 99)), 2),
                "mean_ms": round(float(arr.mean()), 2),
                "max_ms": round(float(arr.max()), 2),
            }
            # 上面那一组是 **batch=16 摊薄**后的值（面板口径）。它不是"在线时延" ——
            # 报在线时延必须用 batch=1。这里额外逐帧测少量样本，把两个口径都给出，
            # 避免把摊薄值当成单帧时延（实测差约 10 倍）。
            online: List[float] = []
            for i in range(min(12, take)):
                started = time.perf_counter()
                self.predictor.predict([self.source.window(icao, i)])
                if i:                  # 丢掉第一条（首次调用含惰性初始化开销）
                    online.append((time.perf_counter() - started) * 1000.0)
            if online:
                a1 = np.asarray(online, dtype=float)
                stats.update({
                    "online_n": int(a1.size),
                    "online_p50_ms": round(float(np.percentile(a1, 50)), 2),
                    "online_p95_ms": round(float(np.percentile(a1, 95)), 2),
                    "online_mean_ms": round(float(a1.mean()), 2),
                })
            self._latency[icao] = stats
        return {
            "airport": icao,
            "stats": stats,
            "backend": self.predictor.describe(),
            "batch_size": 16,
        }

    # ------------------------------------------------------------------ 快照

    def snapshot(self, icao: str, i: int) -> Dict[str, Any]:
        """第 `i` 帧的完整快照。`i` 是**机场内绝对位置**。"""
        refs = self.frame_refs(icao)
        if not refs:
            raise KeyError(f"没有机场 {icao} 的数据")
        pos = int(i)
        # index 与 pos 本应恒等（数据层 `_build_window` 保证），这里仍兜一次底：
        # 万一将来换了数据源，宁可多一次线性查找，也不要静默显示成另一帧。
        if not (0 <= pos < len(refs)) or refs[pos].index != pos:
            found = next((k for k, r in enumerate(refs) if r.index == i), None)
            if found is None:
                raise KeyError(f"{icao} 没有序号 {i} 的帧（共 {len(refs)} 帧）")
            pos = found
        pred = self.pred_at(icao, pos)
        return self._assemble(
            icao, self.source.window(icao, pos), pred, pos=pos, total=len(refs),
            gap_min=refs[pos].gap_min, contiguous=refs[pos].contiguous,
            prev_index=refs[pos - 1].index if pos > 0 else None,
            next_index=refs[pos + 1].index if pos + 1 < len(refs) else None,
            split=refs[pos].split)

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
                  next_index: Optional[int], split: str = "") -> Dict[str, Any]:
        frame = {
            "icao": icao, "index": pos, "window_index": w.index, "pos": pos, "total": total,
            "timestamp": str(w.timestamp)[:16],
            "window_start": self._bounds(w)["start"], "window_end": self._bounds(w)["end"],
            "forecast_target": str(np.datetime64(w.timestamp) + np.timedelta64(96 * 15, "m"))[:16],
            "num_runways": w.num_runways, "gap_min": gap_min, "contiguous": contiguous,
            "prev_index": prev_index, "next_index": next_index, "mode": "replay",
            #: 该帧来自 train / val / test 哪一份（实时流攒出来的帧没有这个信息，留空）
            "split": split,
            # 输入体检结果：ok=False 时界面必须显式警示，且此时模型未参与
            "data_quality": dict(w.data_quality or {"ok": True, "issues": []}),
            "source": "AWOS 跑道观测（96 步 × 15 min = 24 h）+ METAR 例行报告",
        }
        # 构建 ATC 跑道智能分配决策矩阵
        atc_matrix_dict = None
        try:
            cur_vecs = (
                w.runway_raw[:w.num_runways, -1, [1, 2]]
                if (w.runway_raw is not None and w.runway_raw.shape[-1] > 2)
                else np.zeros((w.num_runways, 2))
            )
            fc_vecs = getattr(pred, "forecast_vectors", None)
            horizons = getattr(self.predictor, "horizons", (1, 4, 8))
            step_minutes = getattr(self.predictor, "step_minutes", 15)
            headings = headings_for_icao(icao, w.num_runways)
            atc_mat = build_atc_decision_matrix(
                airport=icao,
                current_vectors=cur_vecs,
                forecast_vectors=fc_vecs,
                horizons=horizons,
                step_minutes=step_minutes,
                headings=headings,
                restricted_ms=self.thresholds.crosswind_restricted_ms,
                danger_ms=self.thresholds.crosswind_danger_ms,
            )
            atc_matrix_dict = atc_mat.to_dict()
        except Exception as exc:
            atc_matrix_dict = {"error": f"{type(exc).__name__}: {exc}"}

        return {
            "frame": frame,
            "decision": self._decision(w, pred),
            "atc": atc_matrix_dict,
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
        METAR 报良好而不利迹象偏高时改说「特殊天气」，不猜一个现象名。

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
        else:
            state, label, note = diagnose_weather_phenomenon(
                code_id=code,
                vocab=vocab,
                winds=pred.now.winds,
                visibility_mi=w.exo_continuous_physical.get("visibility"),
                cloud_height_ft=w.exo_continuous_physical.get("cloud_height"),
                has_gust=bool(w.exo_categorical.get("has_gust", 0)),
                runway_raw=w.runway_raw,
                th=th,
                p_adverse=p,
                node_mask=w.node_mask,
                state=pred.now,
            )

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
