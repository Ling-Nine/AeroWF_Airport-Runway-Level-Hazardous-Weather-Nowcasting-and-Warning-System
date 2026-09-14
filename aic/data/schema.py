"""数据契约 —— 系统各层之间传递的唯一结构。

设计原则：**数据层不依赖 torch**。这里只用 numpy 描述"一个窗口长什么样"，
把张量搬运交给推理层。这样数据源可以被独立测试，也可以被非 torch 的下游消费。

坐标约定（与数据集 README 一致）：

    N   跑道数（真实值，2~4）           N_max  补齐后的槽位数（= 4）
    T   时间步（96 步 × 15 分钟 = 24h） C      通道数（11）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from ..config import RISK_LEVELS


@dataclass
class Window:
    """一个滑窗样本 —— 系统的最小数据单元。

    `runway` 与 `runway_raw` 同时保留是刻意的：前者是模型输入（归一化后），
    后者是物理量（归因面板、风险标签、阈值复核都要用物理量）。若只留一个，
    就得在别处做反归一化，容易出错。
    """

    icao: str
    index: int                       # 在该数据源内的序号
    timestamp: np.datetime64
    num_runways: int                 # 真实跑道数

    runway: np.ndarray               # (N_max, T, C) float32，已归一化；padding 槽位为 0
    runway_raw: np.ndarray           # (N_max, T, C) float32，原始物理量
    node_mask: np.ndarray            # (N_max,) bool，True = 真实跑道

    exo_categorical: Dict[str, int] = field(default_factory=dict)
    exo_continuous: Dict[str, float] = field(default_factory=dict)
    #: 连续量的**物理量**（英里 / 英尺 / m/s）。模型输入用上面的标准化值，
    #: 而风险阈值判定与归因面板必须用这里的物理量。缺失时为空字典。
    exo_continuous_physical: Dict[str, float] = field(default_factory=dict)

    weather_label: int = -1          # 原始 21 类天气码（仅作参考，不作监督）
    risk_level: int = -1             # 本系统主任务标签：0 正常 / 1 受限 / 2 危险
    risk_reasons: List[str] = field(default_factory=list)

    @property
    def risk_name(self) -> str:
        return RISK_LEVELS[self.risk_level] if self.risk_level >= 0 else "未标注"

    @property
    def real_runway(self) -> np.ndarray:
        """只取真实跑道：(num_runways, T, C)，原始物理量。"""
        return self.runway_raw[: self.num_runways]

    @property
    def shape(self) -> tuple:
        return self.runway.shape

    def summary(self) -> Dict[str, Any]:
        return {
            "icao": self.icao,
            "timestamp": str(self.timestamp),
            "num_runways": self.num_runways,
            "shape": tuple(self.runway.shape),
            "weather_label": self.weather_label,
            "risk_level": self.risk_level,
            "risk_name": self.risk_name,
            "risk_reasons": list(self.risk_reasons),
        }


@dataclass
class WindowBatch:
    """一批窗口 —— 模型调用接口的输入单元。

    张量已按 `N_max` 对齐，可直接喂给 `AeroWF.encode`。
    """

    x: np.ndarray                       # (B, N_max, T, C) float32，归一化后
    node_mask: np.ndarray               # (B, N_max) bool
    exo_categorical: Dict[str, np.ndarray] = field(default_factory=dict)
    exo_continuous: Dict[str, np.ndarray] = field(default_factory=dict)
    windows: List[Window] = field(default_factory=list)

    @property
    def size(self) -> int:
        return int(self.x.shape[0])

    @classmethod
    def from_windows(cls, windows: List[Window]) -> "WindowBatch":
        if not windows:
            raise ValueError("windows 为空")
        x = np.stack([w.runway for w in windows], axis=0).astype(np.float32)
        node_mask = np.stack([w.node_mask for w in windows], axis=0).astype(bool)

        # 类别型 / 连续型变量按 (B,) 堆叠；缺某个键就用 0 填充
        cat_keys = sorted({k for w in windows for k in w.exo_categorical})
        cont_keys = sorted({k for w in windows for k in w.exo_continuous})
        exo_cat = {
            k: np.array([w.exo_categorical.get(k, 0) for w in windows], dtype=np.int64)
            for k in cat_keys
        }
        exo_cont = {
            k: np.array([w.exo_continuous.get(k, 0.0) for w in windows], dtype=np.float32)
            for k in cont_keys
        }
        return cls(x=x, node_mask=node_mask, exo_categorical=exo_cat,
                   exo_continuous=exo_cont, windows=list(windows))
