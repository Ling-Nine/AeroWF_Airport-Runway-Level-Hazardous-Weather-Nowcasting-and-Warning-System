"""运行风险规则层：三档等级 + 物理归因 —— 全部确定性计算，不经过模型。

## 为什么三档不走模型

AeroWF 的分类头是**二分类**（`<GOOD_WX>` vs 其余）。界面要的是三档
（正常 / 受限 / 危险），这个划分**只能由可核对的物理阈值给出**。模型只出
`P(不利天气)`，作为第二口径显示。

## 天气现象名从哪来（不是模型给的）

界面上的「天气现象」直接读 **METAR 报文里的天气码**（`weather_code_id`），那是**实测
报告**，不是预测。分类头是二分的，本来就分不出雨 / 雾 / 霾，硬让它猜等于编。

分类头剩下的作用是当一条**旁证**：METAR 报"良好"而不利迹象偏高时，界面显示
「天气现象不明」并给出这个数 —— 见 `RiskThresholds.adverse_hint_p`（不能用 0.5，
那个头的量程够不到）。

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

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence

# ---------------------------------------------------------------- 等级

RISK_NORMAL = 0
RISK_RESTRICTED = 1
RISK_DANGER = 2

#: 等级名（下标即等级值；`-1` 表示无标签）
RISK_LEVELS: List[str] = ["正常", "受限", "危险"]

#: 等级 -> 建议动作。
#: 等级是**机场级**结论（由逐跑道风况取最严得出），所以措辞指向"受影响跑道"
#: 而不是"该跑道"—— 具体是哪条跑道由归因面板给出。
LEVEL_ACTION: Dict[int, str] = {
    RISK_NORMAL: "按计划运行",
    RISK_RESTRICTED: "缩减运行裕度 · 建议人工确认后放行（受影响跑道见下方）",
    RISK_DANGER: "停用 / 改换受影响跑道 · 需人工立即介入（受影响跑道见下方）",
}

# ---------------------------------------------------------------- 天气现象

#: METAR 天气现象缩写 -> 中文名。**面向值班人员，不出现缩写与"分类头"之类的术语。**
#: 缩写取自数据自带的 `global_weather_map`（WMO/METAR 标准码），中文名用民航气象常用译法。
PHENOMENON_ZH: Dict[str, str] = {
    "+TSRA": "强雷雨", "TSRA": "雷雨", "TS": "雷暴",
    "+SHRA": "强阵雨", "SHRA": "阵雨",
    "+RA": "大雨", "RA": "雨", "DZ": "毛毛雨", "RASN": "雨夹雪",
    "SN": "雪", "SG": "米雪", "PL": "冰粒",
    "FG": "雾", "BR": "轻雾", "HZ": "霾",
    "DU": "浮尘", "SA": "扬沙", "DS": "沙尘暴", "SQ": "飑",
}

GOOD_WEATHER_LABEL = "天气良好"
UNKNOWN_PHENOMENON_LABEL = "天气现象不明"


def phenomenon_label(code_id: Optional[int], vocab: Optional[Dict[int, str]]) -> str:
    """天气码 -> 面向值班人员的中文名。

    `vocab` 是数据自带的 `id -> 缩写` 映射。查不到就明确说"不明"并带上原始码 ——
    **不猜**：宁可写"天气现象不明（码 7）"，也不要给一个可能错的现象名。

    注意这里用的是 **METAR 报文里的天气码**，即实测报告，**不是模型的预测**。
    """
    if code_id is None:
        return f"{UNKNOWN_PHENOMENON_LABEL}（无天气码）"
    abbrev = (vocab or {}).get(int(code_id))
    if abbrev is None:
        return f"{UNKNOWN_PHENOMENON_LABEL}（码 {int(code_id)}）"
    if abbrev == "<GOOD_WX>":
        return GOOD_WEATHER_LABEL
    if abbrev in ("<PAD>", "<UNK>"):
        return f"{UNKNOWN_PHENOMENON_LABEL}（{abbrev}）"
    return PHENOMENON_ZH.get(abbrev, f"{UNKNOWN_PHENOMENON_LABEL}（{abbrev}）")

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
    #: CAVOK 时是否**豁免能见度 / 云高两项**的判定（CAVOK 只覆盖这两项 + 天气，
    #: **不含风**）。字段名曾叫 `cavok_force_normal`，那个名字诱导出"直接判正常"的
    #: 全局短路实现，把强风也一起放过了 —— 故改名以写明它到底管什么。
    cavok_skips_vis_ceiling: bool = True
    gust_at_least_restricted: bool = True
    #: 「另有不利迹象」的判据：METAR 报良好、但不利迹象 ≥ 此值时提示"天气现象不明"。
    #: ⚠ **不能沿用 0.5**：这个分类头的输出量程远低于 0.5（实测 400 帧：中位 0.05、
    #: 最大 0.54），拿 0.5 当门槛会让 99% 的帧都显示"天气良好"，把信号全埋掉。
    #: 0.15 取自本项目在全量验证集上拟合的最优阈值（0.12）附近，属**占位值**。
    adverse_hint_p: float = 0.15
    version: str = "v0 占位值"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str) -> "RiskThresholds":
        """从 JSON 载入。字段名必须与 dataclass 一致 —— 拼错就报错，不静默忽略。

        这是**换机场的唯一入口**：跑道实际运行标准（低能见度运行程序、侧风限制、
        云底高要求）因机场而异，写死在代码里就无法部署到别的机场。
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise KeyError(f"{path} 里有未知阈值字段 {unknown}；可用字段：{sorted(known)}")
        missing = sorted(known - set(data))
        if missing:                       # 缺字段用默认值补，但要说出来（走 stderr）
            print(f"[thresholds] {path} 未给出 {missing}，沿用默认值", file=sys.stderr)
        return cls(**data)

    def save(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, ensure_ascii=False, indent=2)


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

    # CAVOK 是**一份 METAR 报文**：能见度 ≥ 10 km、无低于 5000 ft 的云、无显著天气。
    # 它**不包含风**。所以这里只豁免「能见度 / 云高」两项，绝不全局短路。
    #
    # 曾经这里写的是 `if cavok: return RISK_NORMAL, [...]` —— 全局早返回，把风、
    # 侧风、阵风全跳过了。实测后果：风速 30 m/s（≥ 危险阈值 25）被显示成「正常」，
    # 而同一帧的归因面板正确列出「风速越限」，两个面板当场自相矛盾；预报时程也被
    # 同样短路（格子标了越限、表头却写正常）。CAVOK 与强风完全可以同时成立。
    cavok = bool(state.is_cavok and th.cavok_skips_vis_ceiling)

    if not cavok:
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

    if cavok:
        # CAVOK 与强风可以同时成立（实测过 CAVOK + 30 m/s）。要说清它只管哪三项，
        # 否则"CAVOK 良好"和"风速越限"并列出现会让人以为哪边算错了。
        reasons.append("METAR 报 CAVOK：能见度 / 云高 / 天气良好"
                       + ("（CAVOK **不含风**，风况仍在上方单独判定）" if reasons else ""))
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
    "PHENOMENON_ZH", "GOOD_WEATHER_LABEL", "UNKNOWN_PHENOMENON_LABEL", "phenomenon_label",
]
