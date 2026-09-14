"""物理归因 —— 把模型的风险结论落到可解释的物理量上。

## 为什么需要它

模型只输出一个概率分布。塔台/签派要的是"**为什么**危险、**哪条跑道**危险"。
本模块用跑道坐标系把原始观测翻译成业务量（侧风、能见度、云高等），
按"相对阈值的严重度"排序，取前 k 项作为触发变量。

## 与模型的关系

**归因完全不经过模型**，是对同一份输入的确定性物理计算。这样有两个好处：

1. 模型换成任何后端（torch / ONNX），归因结果不变；
2. 归因可独立验证 —— 给定同样的观测，侧风该是多少就是多少。

## 取哪个时刻

窗口是**过去 24 小时**的观测（96 步 × 15 分钟）。预警的目标是窗口结束后的
T+1（15 分钟后），所以这里用**最后一个时间步**代表"当前风况"，
作为未来 15 分钟风险的最直接物理依据。
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ..config import RISK_DANGER, RISK_RESTRICTED
from ..data.risk_labels import SEVERE_WX_CODES, NOTABLE_WX_CODES, RiskThresholds
from ..data.runway_heading import decompose_wind, runway_headings, wind_vector_to_dir
from ..data.schema import Window
from .predictor import Attribution, Prediction, RunwayState

#: 跑道特征里风矢量所在列（见数据集 README）
WIND_X_COL, WIND_Y_COL = 1, 2


class PhysicsAttributor:
    """基于物理量的触发变量归因。"""

    def __init__(self, thresholds: Optional[RiskThresholds] = None, top_k: int = 3):
        self.thresholds = thresholds or RiskThresholds()
        self.top_k = int(top_k)
        self._heading_cache: dict = {}

    # ---------------------------------------------------------------- 朝向

    def _headings(self, icao: str, num_runways: int):
        key = (icao, num_runways)
        if key not in self._heading_cache:
            try:
                self._heading_cache[key] = runway_headings(
                    icao, num_runways, warn_unverified=False
                )
            except (KeyError, ValueError):
                self._heading_cache[key] = None
        return self._heading_cache[key]

    # ---------------------------------------------------------------- 主入口

    def attach(self, pred: Prediction, window: Window) -> None:
        """就地补全 `pred` 的跑道状态与归因项。"""
        runway_states, items = self.compute(window, pred.icao)
        pred.runway_states = runway_states

        # 只保留对风险有正贡献的项（严重度 >= 1 表示已越限），否则退化为"最接近阈值"的几项
        over = [a for a in items if a.severity >= 1.0]
        pred.attribution = (over or items)[: self.top_k]

    # ---------------------------------------------------------------- 计算

    def compute(self, window: Window, icao: Optional[str] = None):
        """返回 (跑道状态列表, 归因项列表)。归因项**按严重度降序**。"""
        icao = icao or window.icao
        th = self.thresholds
        num = window.num_runways
        raw = window.runway_raw
        phys = window.exo_continuous_physical

        runway_states: List[RunwayState] = []
        items: List[Attribution] = []

        # ---- 跑道级：风分解 ----
        headings = self._headings(icao, num)
        last = raw[:num, -1, :]                       # (num, C) 最后一个时间步
        wx, wy = last[:, WIND_X_COL], last[:, WIND_Y_COL]

        for k in range(num):
            speed = float(math.hypot(float(wx[k]), float(wy[k])))
            direction = wind_vector_to_dir(float(wx[k]), float(wy[k]))
            designator = headings[k].designator if headings else f"#{k}"
            heading_true = headings[k].heading_true_deg if headings else None

            if heading_true is None:
                runway_states.append(RunwayState(
                    index=k, designator=designator, wind_speed=speed,
                    wind_dir=direction, headwind=float("nan"),
                    crosswind=float("nan"), tailwind=float("nan"),
                ))
                continue

            d = decompose_wind(speed, direction, heading_true)
            runway_states.append(RunwayState(
                index=k, designator=designator, wind_speed=speed, wind_dir=direction,
                headwind=d["headwind"], crosswind=d["crosswind"], tailwind=d["tailwind"],
            ))

            # 侧风是运行限制量，按阈值算严重度
            items.append(Attribution(
                name="侧风",
                value=d["abs_crosswind"],
                unit=" m/s",
                severity=d["abs_crosswind"] / max(th.crosswind_restricted_ms, 1e-6),
                detail=(f"跑道 {designator} 方位 {heading_true:.0f}°，"
                        f"风 {direction:.0f}°/{speed:.1f} m/s，"
                        f"{'顺风' if d['headwind'] < 0 else '顶风'} {abs(d['headwind']):.1f} m/s"),
                runway_index=k,
            ))
            items.append(Attribution(
                name="风速",
                value=speed,
                unit=" m/s",
                severity=speed / max(th.wind_restricted_ms, 1e-6),
                detail=f"跑道 {designator} 总风速",
                runway_index=k,
            ))

        # ---- 机场级：能见度 / 云高 / 阵风 / 天气现象 ----
        vis = phys.get("visibility")
        if vis is not None and not math.isnan(vis):
            items.append(Attribution(
                name="能见度", value=float(vis), unit=" mi",
                severity=float(th.vis_restricted_mi) / max(float(vis), 1e-6),
                detail="越低越危险（严重度 = 阈值 / 实测）",
            ))

        ch = phys.get("cloud_height")
        if ch is not None and not math.isnan(ch):
            items.append(Attribution(
                name="云高", value=float(ch), unit=" ft",
                severity=float(th.ceiling_restricted_ft) / max(float(ch), 1e-6),
                detail="越低越危险（严重度 = 阈值 / 实测）",
            ))

        if window.exo_categorical.get("has_gust", 0):
            items.append(Attribution(
                name="阵风", value=1.0, unit="", severity=1.0,
                detail="METAR 报告存在阵风",
            ))

        code = int(window.exo_categorical.get("weather_code_id", 2))
        if code in SEVERE_WX_CODES:
            items.append(Attribution(
                name="危险天气现象", value=float(code), unit="",
                severity=float(RISK_DANGER),
                detail=f"天气码 {code}（雷暴/强降水/雪/尘暴等）",
            ))
        elif code in NOTABLE_WX_CODES:
            items.append(Attribution(
                name="需关注天气现象", value=float(code), unit="",
                severity=float(RISK_RESTRICTED),
                detail=f"天气码 {code}（雨/雾/霾等）",
            ))

        return runway_states, sorted(items, key=lambda a: a.severity, reverse=True)
