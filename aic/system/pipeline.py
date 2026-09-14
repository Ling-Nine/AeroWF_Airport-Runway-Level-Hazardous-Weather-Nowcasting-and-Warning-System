"""系统编排 —— 把数据源、模型、归因串成一条预警流水线。

    WindowSource  ->  WindowBatch  ->  Predictor  ->  Prediction
      (数据输入接口)                    (模型调用接口)      (+ 物理归因)

`WarningPipeline` 是唯一同时依赖两个接口的地方。它不知道数据是 .npy 还是实时流，
也不知道模型是 PyTorch 还是 ONNX —— 这两处的替换都不影响本模块。
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..config import SystemConfig
from ..data.schema import Window, WindowBatch
from ..data.source import WindowSource
from ..inference.predictor import Prediction, Predictor
from .risk import alert_transitions, format_prediction, render_timeline


class WarningPipeline:
    """预警流水线。

    Args:
        source: 数据输入接口
        predictor: 模型调用接口
        config: 系统配置
        batch_size: 每次前向的窗口数。批越大吞吐越高，但时延统计会被摊薄 ——
            报"在线时延"时请用 `batch_size=1`。
    """

    def __init__(
        self,
        source: WindowSource,
        predictor: Predictor,
        config: Optional[SystemConfig] = None,
        batch_size: int = 32,
    ):
        self.source = source
        self.predictor = predictor
        self.config = config or SystemConfig()
        self.batch_size = max(1, int(batch_size))

    # ------------------------------------------------------------------ 批量

    def run(
        self,
        limit: Optional[int] = None,
        airport: Optional[str] = None,
        windows: Optional[Sequence[Window]] = None,
    ) -> List[Prediction]:
        """对数据源（或指定的窗口子集）跑一遍预测。"""
        ws: List[Window] = []
        if windows is not None:
            ws = [w for w in windows if airport is None or w.icao == airport]
        else:
            for w in self.source:
                if airport is not None and w.icao != airport:
                    continue
                ws.append(w)
                if limit is not None and len(ws) >= limit:
                    break

        out: List[Prediction] = []
        for i in range(0, len(ws), self.batch_size):
            out.extend(self.predictor.predict(ws[i: i + self.batch_size]))
        return out

    # ------------------------------------------------------------------ 回放

    def replay(
        self,
        icao: str,
        start: Optional[np.datetime64] = None,
        end: Optional[np.datetime64] = None,
        limit: Optional[int] = None,
        batch_size: int = 1,
    ) -> List[Prediction]:
        """按时间顺序回放某机场的一段时间 —— 演示视频的主角。

        与 `run` 的区别：**严格按时间戳排序**，且默认逐条前向（batch=1），
        这样得到的时延就是真实的在线时延。

        Args:
            icao: 机场四字码
            start / end: 时间窗（含端点）。为 None 表示不限。
            limit: 最多回放多少个窗口
            batch_size: 回放批量，默认 1（在线时延口径）
        """
        ws = []
        for w in self.source:
            if w.icao != icao:
                continue
            if start is not None and w.timestamp < start:
                continue
            if end is not None and w.timestamp > end:
                continue
            ws.append(w)

        ws.sort(key=lambda w: w.timestamp)
        if limit is not None:
            ws = ws[:limit]

        out: List[Prediction] = []
        for i in range(0, len(ws), batch_size):
            out.extend(self.predictor.predict(ws[i: i + batch_size]))
        return out

    # ------------------------------------------------------------------ 呈现

    @staticmethod
    def render(preds: Sequence[Prediction], use_color: bool = True, show_timeline: bool = True) -> str:
        """终端渲染：逐条预警 + 风险时间轴 + 等级切换点。"""
        if not preds:
            return "(没有任何预测结果)"

        parts: List[str] = []
        if show_timeline:
            parts.append(render_timeline(preds))

        parts.append("=" * 78)
        for p in preds:
            parts.append(format_prediction(p, use_color=use_color))
            parts.append("-" * 78)

        trans = alert_transitions(preds)
        if trans:
            parts.append("等级切换：")
            for t in trans:
                parts.append(f"  {t['time']}  {t['from']} → {t['to']}"
                             f"  (置信度 {t['confidence']})  {t['trigger']}")
        return "\n".join(parts)

    # ------------------------------------------------------------------ 诊断

    def describe(self) -> Dict[str, Any]:
        """系统信息 —— 可直接放进可行性测试报告的"测试环境"一节。"""
        return {
            "data_source": self.source.describe(),
            "model": self.predictor.describe(),
            "pipeline": {
                "batch_size": self.batch_size,
                "risk_threshold": self.config.risk_threshold,
                "warn_threshold": self.config.warn_threshold,
                "top_k_attribution": self.config.top_k_attribution,
            },
        }

    def latency_stats(self, preds: Sequence[Prediction]) -> Dict[str, float]:
        """时延分位数（p50/p95/p99）—— 评分表里"应用成效"要的那组数。"""
        if not preds:
            return {}
        arr = np.array([p.latency_ms for p in preds], dtype=float)
        return {
            "n": int(arr.size),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(arr.mean()),
            "max_ms": float(arr.max()),
        }


def build_pipeline(
    data_dir: str,
    split: str = "train",
    checkpoint: Optional[str] = None,
    airports: Optional[Sequence[str]] = None,
    max_samples_per_airport: int = 0,
    device: str = "auto",
    batch_size: int = 32,
    config: Optional[SystemConfig] = None,
    bounds_path: Optional[str] = None,
) -> WarningPipeline:
    """一站式构建：数据源 + 模型 + 流水线。

    `checkpoint` 为空时用随机初始化模型 —— **仅用于打通链路**，
    此时的预测结果没有任何意义，切勿当作结果展示。

    `bounds_path` 指向训练时落盘的 `bounds.json`。**在 val/test 上跑时必须提供**，
    否则会在当前 split 上重新拟合归一化参数，把测试集信息泄漏进统计量。
    未提供时会尝试从 checkpoint 同目录下的 `bounds.json` 自动加载。
    """
    from ..data.preprocess import ChannelMinMax
    from ..data.source import NpyWindowSource
    from ..inference.predictor import TorchPredictor
    from ..models import AeroWF

    # 自动寻找同目录的 bounds.json
    if bounds_path is None and checkpoint:
        cand = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "bounds.json")
        if os.path.isfile(cand):
            bounds_path = cand

    bounds = None
    if bounds_path:
        bounds = ChannelMinMax.load(bounds_path)
    elif split != "train":
        warnings.warn(
            f"split={split!r} 但未提供 bounds.json —— 将在该 split 上重新拟合归一化参数，"
            f"造成信息泄漏。请用 --bounds 指向训练时落盘的 bounds.json。",
            stacklevel=2,
        )

    source = NpyWindowSource(
        data_dir,
        split=split,
        airports=airports,
        max_samples_per_airport=max_samples_per_airport,
        bounds=bounds,
    )

    if checkpoint:
        model = AeroWF.load(checkpoint, map_location="cpu")
    else:
        warnings.warn(
            "未提供 checkpoint，使用随机初始化模型 —— 预测结果无意义，仅用于联调。",
            stacklevel=2,
        )
        model = AeroWF(source.model_config())

    predictor = TorchPredictor(model, device=device)
    return WarningPipeline(source, predictor, config=config, batch_size=batch_size)
