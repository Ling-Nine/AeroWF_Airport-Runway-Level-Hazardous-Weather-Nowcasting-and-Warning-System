"""运行风险规则层：三档等级 + 物理归因 —— 全部确定性计算，不经过模型。

## 为什么三档不走模型

AeroWF 的分类头是**二分类**（`<GOOD_WX>` vs 其余）。界面要的是三档
（正常 / 受限 / 危险），这个划分**只能由可核对的物理阈值给出**。模型只出
`P(不利天气)`，作为第二口径显示。

## 两条口径不独立，界面必须说清

实测：只用 METAR 的能见度就有 AUC 0.946，`metar_only` 到 0.9993 —— 因为
BR(雾)/HZ(霾)/FG(雾) 这三个类别**本来就是按能见度阈值定义的**。而本规则层
也用能见度阈值。所以"模型口径 vs 规则口径一致"**不是两个独立证据互相印证**，
而是同一份信息走了两条路。界面按"同一信息的两条路径"表述，不写成独立交叉验证。

## 阈值是占位值

下面的阈值取航空运行的常见量级（CAT I 最低标准、常见侧风限制等），**不是这四个
机场的实际运行标准**。上生产前必须替换为该机场的低能见度运行程序 / 侧风限制 /
云底高要求并留存依据 —— 界面已把这条写进免责声明。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

# ---------------------------------------------------------------- 等级

RISK_NORMAL = 0
RISK_RESTRICTED = 1
RISK_DANGER = 2

#: 等级名（下标即等级值；`-1` 表示无标签）
RISK_LEVELS: List[str] = ["正常", "受限", "危险"]

#: 等级 -> 建议动作
LEVEL_ACTION: Dict[int, str] = {
    RISK_NORMAL: "按计划运行",
    RISK_RESTRICTED: "缩减运行裕度 · 建议人工确认后放行",
    RISK_DANGER: "停止该跑道运行 / 改换跑道 · 需人工立即介入",
}

#: 归因项严重度 ≥ 这个值时进入面板（< 1 是"接近阈值"，提前预警）
ATTRIBUTION_FLOOR = 0.8


@dataclass
class RiskThresholds:
    """运行阈值（占位值，见模块文档）。"""

    vis_restricted_mi: float = 3.1        # ≈ 5 km，BR(雾) 区间上沿 / LVP 前兆
    vis_danger_mi: float = 0.93           # ≈ 1.5 km，低于 CAT I 最低标准
    ceiling_restricted_ft: float = 1500.0
    ceiling_danger_ft: float = 500.0
    crosswind_restricted_ms: float = 7.7  # ≈ 15 kt
    crosswind_danger_ms: float = 12.9     # ≈ 25 kt
    wind_restricted_ms: float = 15.0
    wind_danger_ms: float = 25.0
    cavok_force_normal: bool = True       # CAVOK 直接判正常
    gust_at_least_restricted: bool = True
    version: str = "v0 占位值"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- 物理状态输入


@dataclass
class PhysicalState:
    """判级所需的全部物理量。预报时程用同一结构，只换 `winds`。

    `winds` 来自 `model.runway.decompose_runways`（或预报风场分解后的结果）。
    """

    winds: List[Any] = field(default_factory=list)     # List[RunwayWind]
    visibility_mi: Optional[float] = None
    cloud_height_ft: Optional[float] = None
    has_gust: bool = False
    is_cavok: bool = False
    #: 该状态是"当前观测"还是"某预报时程"（界面据此加标注）
    horizon_steps: int = 0
    #: 预报时程下，能见度/云高用的是**当前观测值**（模型不预报它们）
    exo_carried_from_now: bool = False


@dataclass
class Attribution:
    """一条归因项 —— 严重度 = 实测 / 阈值，≥1 即越限。"""

    name: str
    value: Optional[float]
    unit: str
    severity: Optional[float]
    runway_index: int = -1
    detail: str = ""
    threshold: Optional[float] = None
    #: "now" 或 "T+H"
    when: str = "now"


# ---------------------------------------------------------------- 判级


def _worse(a: int, b: int) -> int:
    return a if a >= b else b


def rule_level(state: PhysicalState, th: Optional[RiskThresholds] = None):
    """物理量 -> (等级, 触发原因列表)。全部为可核对的确定性判断。"""
    th = th or RiskThresholds()
    level = RISK_NORMAL
    reasons: List[str] = []

    if state.is_cavok and th.cavok_force_normal:
        return RISK_NORMAL, ["CAVOK：能见度 / 云高 / 天气均良好"]

    if state.visibility_mi is not None:
        if state.visibility_mi < th.vis_danger_mi:
            level = _worse(level, RISK_DANGER)
            reasons.append(f"能见度 {state.visibility_mi:.2f} mi "
                           f"< 危险阈值 {th.vis_danger_mi} mi")
        elif state.visibility_mi < th.vis_restricted_mi:
            level = _worse(level, RISK_RESTRICTED)
            reasons.append(f"能见度 {state.visibility_mi:.2f} mi "
                           f"< 受限阈值 {th.vis_restricted_mi} mi")

    if state.cloud_height_ft is not None:
        if state.cloud_height_ft < th.ceiling_danger_ft:
            level = _worse(level, RISK_DANGER)
            reasons.append(f"云高 {state.cloud_height_ft:.0f} ft "
                           f"< 危险阈值 {th.ceiling_danger_ft:.0f} ft")
        elif state.cloud_height_ft < th.ceiling_restricted_ft:
            level = _worse(level, RISK_RESTRICTED)
            reasons.append(f"云高 {state.cloud_height_ft:.0f} ft "
                           f"< 受限阈值 {th.ceiling_restricted_ft:.0f} ft")

    for w in state.winds:
        tag = f"{w.designator} " if getattr(w, "designator", None) else ""
        if w.abs_crosswind is not None:
            if w.abs_crosswind >= th.crosswind_danger_ms:
                level = _worse(level, RISK_DANGER)
                reasons.append(f"{tag}侧风 {w.abs_crosswind:.1f} m/s "
                               f"≥ 危险阈值 {th.crosswind_danger_ms} m/s")
            elif w.abs_crosswind >= th.crosswind_restricted_ms:
                level = _worse(level, RISK_RESTRICTED)
                reasons.append(f"{tag}侧风 {w.abs_crosswind:.1f} m/s "
                               f"≥ 受限阈值 {th.crosswind_restricted_ms} m/s")
        if w.wind_speed is not None:
            if w.wind_speed >= th.wind_danger_ms:
                level = _worse(level, RISK_DANGER)
                reasons.append(f"{tag}风速 {w.wind_speed:.1f} m/s "
                               f"≥ 危险阈值 {th.wind_danger_ms} m/s")
            elif w.wind_speed >= th.wind_restricted_ms:
                level = _worse(level, RISK_RESTRICTED)
                reasons.append(f"{tag}风速 {w.wind_speed:.1f} m/s "
                               f"≥ 受限阈值 {th.wind_restricted_ms} m/s")

    if state.has_gust and th.gust_at_least_restricted:
        level = _worse(level, RISK_RESTRICTED)
        reasons.append("METAR 报有阵风（has_gust=1）")

    if not reasons:
        reasons.append("无触发项")
    return level, reasons


# ---------------------------------------------------------------- 归因


def _ratio(value: Optional[float], threshold: Optional[float]) -> Optional[float]:
    if value is None or not threshold:
        return None
    return float(value) / float(threshold)


def compute_attribution(state: PhysicalState, th: Optional[RiskThresholds] = None,
                        top_k: int = 6) -> List[Attribution]:
    """列出接近/越过阈值的物理量，按严重度降序。

    这是**确定性计算**：同一份输入永远给同一份输出，与模型后端无关。
    """
    th = th or RiskThresholds()
    when = "now" if state.horizon_steps == 0 else f"T+{state.horizon_steps}"
    suffix = "" if state.horizon_steps == 0 else "（预报）"
    items: List[Attribution] = []

    # 能见度 / 云高：预报时程下沿用当前观测（模型不预报它们）
    carried = "，取自**当前观测**（模型不预报能见度/云高）" if state.horizon_steps else ""
    if state.visibility_mi is not None:
        items.append(Attribution(
            name="能见度", value=state.visibility_mi, unit="mi",
            # 越低越危险，故严重度取阈值的倒数比
            severity=(th.vis_restricted_mi / state.visibility_mi
                      if state.visibility_mi > 0 else None),
            threshold=th.vis_restricted_mi,
            detail=f"受限阈值 {th.vis_restricted_mi} mi；实测 {state.visibility_mi:.2f} mi"
                   f"{carried}",
            when=when,
        ))
    if state.cloud_height_ft is not None:
        items.append(Attribution(
            name="云高", value=state.cloud_height_ft, unit="ft",
            severity=(th.ceiling_restricted_ft / state.cloud_height_ft
                      if state.cloud_height_ft > 0 else None),
            threshold=th.ceiling_restricted_ft,
            detail=f"受限阈值 {th.ceiling_restricted_ft:.0f} ft；"
                   f"实测 {state.cloud_height_ft:.0f} ft{carried}",
            when=when,
        ))

    for w in state.winds:
        idx = int(getattr(w, "index", -1))
        if getattr(w, "abs_crosswind", None) is not None:
            items.append(Attribution(
                name=f"侧风{suffix}", value=w.abs_crosswind, unit="m/s",
                severity=_ratio(w.abs_crosswind, th.crosswind_restricted_ms),
                threshold=th.crosswind_restricted_ms, runway_index=idx,
                detail=f"受限阈值 {th.crosswind_restricted_ms} m/s；"
                       f"跑道方位 {getattr(w, 'heading_true_deg', None) and round(w.heading_true_deg)}°",
                when=when,
            ))
        if getattr(w, "wind_speed", None) is not None:
            items.append(Attribution(
                name=f"风速{suffix}", value=w.wind_speed, unit="m/s",
                severity=_ratio(w.wind_speed, th.wind_restricted_ms),
                threshold=th.wind_restricted_ms, runway_index=idx,
                detail=f"受限阈值 {th.wind_restricted_ms} m/s", when=when,
            ))

    if state.has_gust:
        items.append(Attribution(
            name=f"阵风{suffix}", value=None, unit="",
            severity=1.0, runway_index=-1,
            detail="METAR 报有阵风（gust_speed 字段实测恒为 0，故只给布尔标记）",
            when=when,
        ))

    items = [a for a in items if a.severity is not None and a.severity >= ATTRIBUTION_FLOOR]
    items.sort(key=lambda a: -(a.severity or 0.0))
    return items[:top_k]


@dataclass
class SystemConfig:
    """终端侧配置。"""

    top_k_attribution: int = 6


__all__ = [
    "RISK_NORMAL", "RISK_RESTRICTED", "RISK_DANGER", "RISK_LEVELS", "LEVEL_ACTION",
    "ATTRIBUTION_FLOOR", "RiskThresholds", "PhysicalState", "Attribution",
    "SystemConfig", "rule_level", "compute_attribution",
]
