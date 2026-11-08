"""民航塔台空管 (ATC) 跑道动态分配与侧风规避决策引擎。

依据民航局 (CAAC) 与国际民航组织 (ICAO) 运行标准：
1. 飞机起降优先迎风 (Headwind > 0)；
2. 严限顺风 (Tailwind)：常规干跑道顺风分量上限通常为 10 kts (≈ 5.1 m/s)，超过严禁放行；
3. 侧风分量 (Crosswind)：
   - 常见机型 (如 A320/B737) 侧风受限阈值通常为 15 kts (≈ 7.7 m/s)；
   - 侧风严重超限阈值通常为 25 kts (≈ 12.9 m/s)，触发复飞与跑道关闭。

本模块根据模型预报的各时效风矢量 (T+0, T+1, T+4, T+8) 与跑道真实几何夹角，
自动推演双向跑道端适航评分，动态推荐最优进港/离港跑道并给出空管运行模式。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .runway import RUNWAY_TABLE, RunwayHeading, _component, headings_for_icao


#: 顺风绝对安全上限 (m/s)，超过 5.1 m/s (10 kts) 严禁起降
MAX_SAFE_TAILWIND_MS: float = 5.1

#: 顺风警示门限 (m/s)，超过 2.5 m/s (5 kts) 减分
WARN_TAILWIND_MS: float = 2.5

#: 侧风受限默认门限 (m/s)，≈ 15 kts
DEFAULT_CROSSWIND_RESTRICTED_MS: float = 7.7

#: 侧风危险默认门限 (m/s)，≈ 25 kts
DEFAULT_CROSSWIND_DANGER_MS: float = 12.9


@dataclass
class RunwayEndEvaluation:
    """单个跑道方向端点 (如 18L, 36R, 01, 19) 的气动受风与空管适航度评估。"""

    strip_index: int                 # 所在物理跑道在张量中的下标 (0..N-1)
    strip_name: str                  # 跑道物理编号 (如 "18L/36R")
    designator: str                  # 具体端点编号 (如 "18L" 或 "36R")
    heading_deg: float               # 该端进近真方位角 (0..360°)
    
    wind_speed: float                # 风速 (m/s)
    wind_dir: float                  # 风的来向角度 (0..360°)
    
    headwind: float                  # 顶风分量 (m/s, 正=顶风, 负=顺风)
    tailwind: float                  # 顺风分量 (m/s, >=0)
    crosswind: float                 # 侧风绝对分量 (m/s)
    crosswind_signed: float          # 侧风带符号分量 (m/s, 正=左侧风, 负=右侧风)
    
    is_tailwind_violated: bool       # 顺风是否严重超限 (> 5.1 m/s)
    is_crosswind_restricted: bool    # 侧风是否超过受限阈值
    is_crosswind_danger: bool        # 侧风是否超过危险阈值
    
    status: str                      # "OPTIMAL" | "AVAILABLE" | "RESTRICTED" | "PROHIBITED"
    status_zh: str                   # "最佳推荐" | "安全可用" | "侧风受限" | "禁止起降"
    suitability_score: float         # 适航综合得分 (越高越推荐)
    reason: str                      # 评价说明
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AtcHorizonDecision:
    """某一预报时效 (如 T+0 当前, T+1 15m, T+4 60m, T+8 120m) 的全机场决策态势。"""

    horizon_step: int                                 # 0, 1, 4, 8
    horizon_minutes: int                              # 0, 15, 60, 120
    airport: str                                      # "ZBAA", "ZBAD" ...
    
    operational_mode: str                             # "NORMAL_PARALLEL" | "CROSSWIND_MITIGATION" | "SINGLE_RUNWAY_OPS" | "SEVERE_SUSPEND"
    operational_mode_zh: str                          # 中文模式名
    operational_summary: str                          # 简短一句话空管决策指令
    
    best_arrival: Optional[RunwayEndEvaluation] = None        # 最佳进港跑道
    best_departure: Optional[RunwayEndEvaluation] = None      # 最佳离港跑道
    
    all_evaluations: List[RunwayEndEvaluation] = field(default_factory=list)
    crosswind_limit_ms: float = DEFAULT_CROSSWIND_RESTRICTED_MS
    crosswind_danger_ms: float = DEFAULT_CROSSWIND_DANGER_MS
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_step": self.horizon_step,
            "horizon_minutes": self.horizon_minutes,
            "airport": self.airport,
            "operational_mode": self.operational_mode,
            "operational_mode_zh": self.operational_mode_zh,
            "operational_summary": self.operational_summary,
            "best_arrival": self.best_arrival.to_dict() if self.best_arrival else None,
            "best_departure": self.best_departure.to_dict() if self.best_departure else None,
            "all_evaluations": [e.to_dict() for e in self.all_evaluations],
            "crosswind_limit_ms": self.crosswind_limit_ms,
            "crosswind_danger_ms": self.crosswind_danger_ms,
        }


@dataclass
class AtcDecisionMatrix:
    """机场全时效跑道智能分配矩阵 (含未来 2 小时跑道切换预警)。"""

    airport: str
    now: AtcHorizonDecision
    horizons: Dict[int, AtcHorizonDecision] = field(default_factory=dict)
    runway_switch_warning: Optional[str] = None       # 是否预警未来跑道大换向
    recommended_flow: str = ""                       # 推荐主运行方向 (如 "南向运行 (South Flow)")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "airport": self.airport,
            "now": self.now.to_dict(),
            "horizons": {str(k): v.to_dict() for k, v in self.horizons.items()},
            "runway_switch_warning": self.runway_switch_warning,
            "recommended_flow": self.recommended_flow,
        }


def _split_designator(strip_name: str, base_heading: float) -> Tuple[Tuple[str, float], Tuple[str, float]]:
    """将物理跑道 (如 "18L/36R") 拆分成两个互为相反方向的起降端点及其方位角。
    
    例如:
        "18L/36R", 180.0 -> ("18L", 180.0), ("36R", 360.0)
        "01/19", 10.0    -> ("01", 10.0),   ("19", 190.0)
    """
    parts = strip_name.split("/")
    if len(parts) == 2:
        name_a, name_b = parts[0].strip(), parts[1].strip()
    else:
        name_a = strip_name.strip()
        name_b = f"{name_a}-REV"
        
    heading_a = base_heading % 360.0
    heading_b = (base_heading + 180.0) % 360.0
    if heading_b == 0.0:
        heading_b = 360.0
    if heading_a == 0.0:
        heading_a = 360.0
        
    return (name_a, heading_a), (name_b, heading_b)


def evaluate_runway_end(
    strip_index: int,
    strip_name: str,
    designator: str,
    heading_deg: float,
    wind_x: float,
    wind_y: float,
    restricted_ms: float = DEFAULT_CROSSWIND_RESTRICTED_MS,
    danger_ms: float = DEFAULT_CROSSWIND_DANGER_MS,
) -> RunwayEndEvaluation:
    """根据具体跑道端航向与风矢量计算受风分解和适航评分。"""
    speed = math.hypot(wind_x, wind_y)
    direction = math.degrees(math.atan2(-wind_x, -wind_y)) % 360.0
    
    along, across = _component(wind_x, wind_y, heading_deg)
    headwind = along
    tailwind = max(0.0, -along)
    crosswind = abs(across)
    
    is_tailwind_violated = tailwind > MAX_SAFE_TAILWIND_MS
    is_crosswind_restricted = crosswind >= restricted_ms
    is_crosswind_danger = crosswind >= danger_ms
    
    # 适航综合评分逻辑：
    # 基础分 50，顶风加分 (最多+30)，侧风扣分 (每 m/s 扣 4 分)，顺风极严苛扣分
    score = 50.0 + min(30.0, max(-30.0, headwind * 3.5)) - (crosswind * 4.0)
    if tailwind > WARN_TAILWIND_MS:
        score -= (tailwind - WARN_TAILWIND_MS) * 15.0
        
    if is_tailwind_violated or is_crosswind_danger:
        score = -100.0 + headwind - crosswind
        status = "PROHIBITED"
        status_zh = "禁止起降"
        if is_tailwind_violated and is_crosswind_danger:
            reason = f"顺风 ({tailwind:.1f} m/s) 与侧风 ({crosswind:.1f} m/s) 均严重超限"
        elif is_tailwind_violated:
            reason = f"顺风超限 ({tailwind:.1f} m/s > {MAX_SAFE_TAILWIND_MS:.1f} m/s)"
        else:
            reason = f"侧风危险 ({crosswind:.1f} m/s >= {danger_ms:.1f} m/s)"
    elif is_crosswind_restricted:
        score -= 20.0
        status = "RESTRICTED"
        status_zh = "侧风受限"
        reason = f"侧风超标 ({crosswind:.1f} m/s >= {restricted_ms:.1f} m/s)，需减小放行间隔"
    elif score >= 60.0:
        status = "OPTIMAL"
        status_zh = "最佳推荐"
        reason = f"迎风条件优良 (顶风 {headwind:.1f} m/s，侧风 {crosswind:.1f} m/s)"
    else:
        status = "AVAILABLE"
        status_zh = "安全可用"
        reason = f"风况合规 (顶风 {headwind:.1f} m/s，侧风 {crosswind:.1f} m/s)"
        
    return RunwayEndEvaluation(
        strip_index=strip_index,
        strip_name=strip_name,
        designator=designator,
        heading_deg=heading_deg,
        wind_speed=round(speed, 2),
        wind_dir=round(direction, 1),
        headwind=round(headwind, 2),
        tailwind=round(tailwind, 2),
        crosswind=round(crosswind, 2),
        crosswind_signed=round(across, 2),
        is_tailwind_violated=is_tailwind_violated,
        is_crosswind_restricted=is_crosswind_restricted,
        is_crosswind_danger=is_crosswind_danger,
        status=status,
        status_zh=status_zh,
        suitability_score=round(score, 1),
        reason=reason,
    )


def compute_atc_horizon_decision(
    airport: str,
    horizon_step: int,
    horizon_minutes: int,
    wind_vectors: np.ndarray,
    headings: Optional[Sequence[Any]] = None,
    restricted_ms: float = DEFAULT_CROSSWIND_RESTRICTED_MS,
    danger_ms: float = DEFAULT_CROSSWIND_DANGER_MS,
) -> AtcHorizonDecision:
    """计算单个时效下的全机场跑道分配建议。
    
    `wind_vectors`: 形状为 (num_runways, 2) 的 [wind_x, wind_y] 数组。
    """
    evaluations: List[RunwayEndEvaluation] = []
    
    num_strips = len(wind_vectors)
    if headings is None:
        headings = headings_for_icao(airport, num_strips)
        
    for i in range(num_strips):
        wx, wy = float(wind_vectors[i][0]), float(wind_vectors[i][1])
        h = headings[i] if (headings and i < len(headings)) else None
        
        if h is None:
            # 缺方位角
            strip_name = f"RWY#{i}"
            base_heading = 0.0
        elif isinstance(h, RunwayHeading):
            strip_name = h.designator
            base_heading = h.heading_true_deg
        elif isinstance(h, (tuple, list)) and len(h) >= 2:
            strip_name = str(h[0])
            base_heading = float(h[1])
        elif hasattr(h, "designator"):
            strip_name = getattr(h, "designator")
            base_heading = getattr(h, "heading_true_deg", 0.0)
        else:
            strip_name = f"RWY#{i}"
            base_heading = 0.0
            
        (name_a, deg_a), (name_b, deg_b) = _split_designator(strip_name, base_heading)
        
        eval_a = evaluate_runway_end(i, strip_name, name_a, deg_a, wx, wy, restricted_ms, danger_ms)
        eval_b = evaluate_runway_end(i, strip_name, name_b, deg_b, wx, wy, restricted_ms, danger_ms)
        
        evaluations.append(eval_a)
        evaluations.append(eval_b)
        
    # 按综合适航得分降序排列
    sorted_evals = sorted(evaluations, key=lambda e: e.suitability_score, reverse=True)
    
    # 筛选可用进港与离港
    available = [e for e in sorted_evals if e.status in ("OPTIMAL", "AVAILABLE", "RESTRICTED")]
    
    best_arrival = sorted_evals[0] if sorted_evals else None
    
    # 离港倾向于顶风充沛且不与进港冲突的跑道端 (如果有平行跑道)
    best_departure = None
    if len(available) >= 2:
        # 寻找另一条物理跑道的端点
        for e in available[1:]:
            if best_arrival and e.strip_index != best_arrival.strip_index:
                # 尽量保持同向运行 (航向夹角 <= 90°)
                angle_diff = abs(e.heading_deg - best_arrival.heading_deg) % 360.0
                if angle_diff > 180.0:
                    angle_diff = 360.0 - angle_diff
                if angle_diff <= 90.0:
                    best_departure = e
                    break
        if best_departure is None:
            best_departure = available[1]
    elif len(available) == 1:
        best_departure = available[0]
    else:
        best_departure = sorted_evals[1] if len(sorted_evals) > 1 else None
        
    # 判定机场空管运行模式
    danger_count = sum(1 for e in evaluations if e.is_crosswind_danger)
    restricted_count = sum(1 for e in evaluations if e.is_crosswind_restricted)
    
    if len(available) == 0:
        op_mode = "SEVERE_SUSPEND"
        op_mode_zh = "大面积超限 / 建议备降"
        op_summary = f"所有跑道受强侧风或极端天气限制，建议立即启动复飞备降预案！"
    elif best_arrival and best_arrival.status == "RESTRICTED":
        op_mode = "SINGLE_RUNWAY_OPS"
        op_mode_zh = "减裕度单跑道运行"
        op_summary = f"建议主降跑道 {best_arrival.designator}，侧风接近极限 ({best_arrival.crosswind:.1f} m/s)，放行间隔拉大至 1.5 倍。"
    elif "01" in getattr(best_arrival, "designator", "") or "19" in getattr(best_arrival, "designator", ""):
        # 如 ZBAA 切到 01/19 交叉跑道
        op_mode = "CROSSWIND_MITIGATION"
        op_mode_zh = "侧风规避偏转运行"
        op_summary = f"平行主跑道侧风偏大，智能启用斜向跑道 {best_arrival.designator}，侧风已化解至安全裕度。"
    else:
        op_mode = "NORMAL_PARALLEL"
        op_mode_zh = "常态独立平行运行"
        if best_departure and best_departure != best_arrival:
            op_summary = f"推荐主降 {best_arrival.designator}、起飞 {best_departure.designator}，运行气动裕度良好。"
        elif best_arrival:
            op_summary = f"推荐起降跑道 {best_arrival.designator}，顶风良好，侧风极小。"
        else:
            op_summary = "常规运行。"
            
    return AtcHorizonDecision(
        horizon_step=horizon_step,
        horizon_minutes=horizon_minutes,
        airport=airport,
        operational_mode=op_mode,
        operational_mode_zh=op_mode_zh,
        operational_summary=op_summary,
        best_arrival=best_arrival,
        best_departure=best_departure,
        all_evaluations=sorted_evals,
        crosswind_limit_ms=restricted_ms,
        crosswind_danger_ms=danger_ms,
    )


def build_atc_decision_matrix(
    airport: str,
    current_vectors: np.ndarray,
    forecast_vectors: Optional[np.ndarray],   # (N, len(horizons), 2)
    horizons: Sequence[int],                  # (1, 4, 8)
    step_minutes: int,                        # 15
    headings: Optional[Sequence[Any]] = None,
    restricted_ms: float = DEFAULT_CROSSWIND_RESTRICTED_MS,
    danger_ms: float = DEFAULT_CROSSWIND_DANGER_MS,
) -> AtcDecisionMatrix:
    """构建涵盖当前 (T+0) 与未来全部预报时效的完整 ATC 跑道决策矩阵。"""
    if headings is None:
        headings = headings_for_icao(airport, len(current_vectors))

    now_dec = compute_atc_horizon_decision(
        airport=airport,
        horizon_step=0,
        horizon_minutes=0,
        wind_vectors=current_vectors,
        headings=headings,
        restricted_ms=restricted_ms,
        danger_ms=danger_ms,
    )
    
    horizon_map: Dict[int, AtcHorizonDecision] = {}
    if forecast_vectors is not None and len(horizons) > 0:
        for idx, h in enumerate(horizons):
            if idx < forecast_vectors.shape[1]:
                h_vectors = forecast_vectors[:, idx, :]  # (N, 2)
                h_minutes = h * step_minutes
                dec = compute_atc_horizon_decision(
                    airport=airport,
                    horizon_step=h,
                    horizon_minutes=h_minutes,
                    wind_vectors=h_vectors,
                    headings=headings,
                    restricted_ms=restricted_ms,
                    danger_ms=danger_ms,
                )
                horizon_map[h] = dec
                
    # 检查是否存在未来跑道轮换预警 (Runway Switch Warning)
    switch_warning = None
    if now_dec.best_arrival and horizon_map:
        now_arr = now_dec.best_arrival.designator
        for h, dec in sorted(horizon_map.items()):
            if dec.best_arrival and dec.best_arrival.designator != now_arr:
                # 检查两个端点是否相反 (180°大换向)
                if abs(dec.best_arrival.heading_deg - now_dec.best_arrival.heading_deg) >= 120.0:
                    switch_warning = (
                        f"⚠️ 预警：预计未来 {dec.horizon_minutes} 分钟内风向大角度偏转，"
                        f"主降跑道将由 {now_arr} 切换为 {dec.best_arrival.designator}，建议提前准备换向！"
                    )
                    break
                    
    # 确定运行流向名称
    if now_dec.best_arrival:
        hd = now_dec.best_arrival.heading_deg
        if 135.0 <= hd <= 225.0:
            flow = "南向运行 (South Flow)"
        elif 315.0 <= hd or hd <= 45.0:
            flow = "北向运行 (North Flow)"
        elif 45.0 < hd < 135.0:
            flow = "东向运行 (East Flow)"
        else:
            flow = "西向运行 (West Flow)"
    else:
        flow = "常规运行流"
        
    return AtcDecisionMatrix(
        airport=airport,
        now=now_dec,
        horizons=horizon_map,
        runway_switch_warning=switch_warning,
        recommended_flow=flow,
    )
