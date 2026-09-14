"""风险标签构建 —— 从 METAR 物理量映射到 正常 / 受限 / 危险 三级。

## 为什么不用 `weather_code_id` 直接当标签

已发布数据里 `num_weather_classes=21` 是**词表容量**，不代表 21 类都有样本。
实测全量数据只出现 `{2 晴好, 9 雨, 16 轻雾, 17 霾}`，2020 子集另含 `{12 雪, 15 雾}`。
用一个只有 4~6 个取值的类别码做监督，"危险"这一档在统计上不存在。

因此本模块按**业务阈值**构造标签：安全与否取决于能见度、云高、风、阵风等**连续物理量**
相对运行标准的关系，而不是天气现象的类别码。天气码只作为辅助触发条件。

## 阈值来源

下方 `RiskThresholds` 里的数值是**占位值**，用于打通往返链路。上生产前必须替换为
该机场的实际运行标准（低能见度运行程序、侧风限制、云底高要求等）并留存依据。
`RiskThresholds.to_dict()` 会把实际使用的阈值表导出，供评审复核。

## 单位

按数据集 README 与外测结果：`visibility` 单位为英里（实测 1.5~6.2），
`cloud_height` 单位为英尺（实测 1623~10000），风速单位为 m/s。
`gust_speed` 字段**恒为 0**，是无效字段，阵风信息须用 `has_gust`。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..config import RISK_DANGER, RISK_LEVELS, RISK_NORMAL, RISK_RESTRICTED

# ---- 全球天气词表分组（见 global_weather_config.json）----
#: 危险天气现象：雷暴、强降水、雪、冰丸、尘暴、飑
SEVERE_WX_CODES = frozenset({3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 20})
#: 需要关注的天气现象：雨、毛毛雨、雾、轻雾、霾、浮尘、沙
NOTABLE_WX_CODES = frozenset({9, 11, 15, 16, 17, 18, 19})
GOOD_WX_CODE = 2


@dataclass
class RiskThresholds:
    """风险分级阈值表（**占位值，须替换为机场实际运行标准**）。"""

    # 能见度（英里）
    vis_danger_mi: float = 0.5
    vis_restricted_mi: float = 3.0

    # 云高（英尺）
    ceiling_danger_ft: float = 200.0
    ceiling_restricted_ft: float = 1000.0

    # 侧风（m/s），需要跑道方位角才能算
    crosswind_danger_ms: float = 15.0
    crosswind_restricted_ms: float = 8.0

    # 风速（m/s）
    wind_danger_ms: float = 20.0
    wind_restricted_ms: float = 12.0

    # 天气现象码是否参与判定
    use_weather_code: bool = True
    # 出现阵风是否至少判为"受限"
    gust_at_least_restricted: bool = True
    # CAVOK 是否强制为"正常"（CAVOK 表示能见度/云高/天气均良好）
    cavok_force_normal: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"risk_levels": RISK_LEVELS, "thresholds": self.to_dict()},
                      f, ensure_ascii=False, indent=2)


@dataclass
class RiskDecision:
    """一次判定的结果，带触发原因（用于归因与复核）。"""

    level: int
    reasons: List[str] = field(default_factory=list)

    @property
    def level_name(self) -> str:
        return RISK_LEVELS[self.level]


def label_from_metar(
    *,
    visibility_mi: float,
    cloud_height_ft: float,
    weather_code_id: int,
    has_gust: bool = False,
    is_cavok: bool = False,
    wind_speed_ms: Optional[float] = None,
    abs_crosswind_ms: Optional[float] = None,
    thresholds: Optional[RiskThresholds] = None,
) -> RiskDecision:
    """按业务阈值判定单条跑道窗口的风险等级。

    判定顺序：先看是否触发"危险"，再看是否触发"受限"，否则为"正常"。
    所有触发条件都会记进 `reasons`，供归因面板与阈值复核使用。

    Args:
        visibility_mi: 能见度（英里）
        cloud_height_ft: 云高（英尺）
        weather_code_id: 全球天气词表编号
        has_gust: 是否报告阵风
        is_cavok: 是否 CAVOK
        wind_speed_ms: 风速（m/s），可选
        abs_crosswind_ms: 侧风分量绝对值（m/s），可选；需要跑道方位角才能算
        thresholds: 阈值表，默认用占位值
    """
    th = thresholds or RiskThresholds()
    danger: List[str] = []
    restricted: List[str] = []

    if th.cavok_force_normal and is_cavok:
        # CAVOK 表示能见度 ≥10km、无重要云、无重要天气，直接判正常
        return RiskDecision(RISK_NORMAL, ["CAVOK"])

    # ---- 能见度 ----
    if visibility_mi < th.vis_danger_mi:
        danger.append(f"能见度 {visibility_mi:.2f} mi < {th.vis_danger_mi} mi")
    elif visibility_mi < th.vis_restricted_mi:
        restricted.append(f"能见度 {visibility_mi:.2f} mi < {th.vis_restricted_mi} mi")

    # ---- 云高 ----
    if cloud_height_ft < th.ceiling_danger_ft:
        danger.append(f"云高 {cloud_height_ft:.0f} ft < {th.ceiling_danger_ft:.0f} ft")
    elif cloud_height_ft < th.ceiling_restricted_ft:
        restricted.append(f"云高 {cloud_height_ft:.0f} ft < {th.ceiling_restricted_ft:.0f} ft")

    # ---- 侧风（跑道坐标系，最贴近运行限制的量）----
    if abs_crosswind_ms is not None:
        if abs_crosswind_ms >= th.crosswind_danger_ms:
            danger.append(f"侧风 {abs_crosswind_ms:.1f} m/s ≥ {th.crosswind_danger_ms} m/s")
        elif abs_crosswind_ms >= th.crosswind_restricted_ms:
            restricted.append(f"侧风 {abs_crosswind_ms:.1f} m/s ≥ {th.crosswind_restricted_ms} m/s")

    # ---- 风速 ----
    if wind_speed_ms is not None:
        if wind_speed_ms >= th.wind_danger_ms:
            danger.append(f"风速 {wind_speed_ms:.1f} m/s ≥ {th.wind_danger_ms} m/s")
        elif wind_speed_ms >= th.wind_restricted_ms:
            restricted.append(f"风速 {wind_speed_ms:.1f} m/s ≥ {th.wind_restricted_ms} m/s")

    # ---- 天气现象码 ----
    if th.use_weather_code:
        if weather_code_id in SEVERE_WX_CODES:
            danger.append(f"危险天气现象（码 {weather_code_id}）")
        elif weather_code_id in NOTABLE_WX_CODES:
            restricted.append(f"需关注天气现象（码 {weather_code_id}）")

    # ---- 阵风 ----
    if th.gust_at_least_restricted and has_gust:
        restricted.append("报告阵风")

    if danger:
        return RiskDecision(RISK_DANGER, danger + restricted)
    if restricted:
        return RiskDecision(RISK_RESTRICTED, restricted)
    return RiskDecision(RISK_NORMAL, ["无触发条件"])


def label_distribution(labels: List[int]) -> Dict[str, Any]:
    """统计标签分布，用于"标签可复核"这一要求。"""
    total = len(labels)
    counts = {name: 0 for name in RISK_LEVELS}
    for lb in labels:
        counts[RISK_LEVELS[lb]] += 1
    return {
        "total": total,
        "counts": counts,
        "ratios": {k: (v / total if total else 0.0) for k, v in counts.items()},
    }


def cohen_kappa(a: List[int], b: List[int]) -> float:
    """两位标注者的一致性系数（用于专家标注复核）。

    Args:
        a, b: 两份等长的等级序列
    """
    if len(a) != len(b):
        raise ValueError("两份标注长度不一致")
    n = len(a)
    if n == 0:
        return float("nan")

    labels = sorted(set(a) | set(b))
    idx = {lb: i for i, lb in enumerate(labels)}
    k = len(labels)
    cm = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        cm[idx[x]][idx[y]] += 1

    po = sum(cm[i][i] for i in range(k)) / n
    row = [sum(cm[i][j] for j in range(k)) / n for i in range(k)]
    col = [sum(cm[i][j] for i in range(k)) / n for j in range(k)]
    pe = sum(row[i] * col[i] for i in range(k))
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)
