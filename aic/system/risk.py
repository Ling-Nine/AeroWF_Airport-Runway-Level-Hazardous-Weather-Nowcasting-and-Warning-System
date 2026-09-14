"""预警呈现 —— 把 Prediction 渲染成屏幕上的样子。

这一层只做**呈现**，不做任何计算，便于：
- 在终端里跑通演示（`scripts/demo.py`）；
- 后续把同样的数据结构喂给 Web 看板，两边共用同一份等级/配色/文案定义。
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..config import RISK_DANGER, RISK_LEVELS, RISK_NORMAL, RISK_RESTRICTED
from ..inference.predictor import Prediction

#: 等级 -> ANSI 颜色（终端）
LEVEL_COLOR: Dict[int, str] = {
    RISK_NORMAL: "\033[92m",      # 绿
    RISK_RESTRICTED: "\033[93m",  # 黄
    RISK_DANGER: "\033[91m",      # 红
}
RESET = "\033[0m"

#: 等级 -> 色块（看板/时间轴用）
LEVEL_BLOCK: Dict[int, str] = {
    RISK_NORMAL: "██░░",
    RISK_RESTRICTED: "███░",
    RISK_DANGER: "████",
}

#: 等级 -> 建议动作。文案刻意保持中性，实际阈值应由机场运行标准决定。
LEVEL_ACTION: Dict[int, str] = {
    RISK_NORMAL: "无需特别处置",
    RISK_RESTRICTED: "关注触发变量演变，准备备选跑道",
    RISK_DANGER: "建议评估放行/构型调整，通知相关席位",
}


def colorize(level: int, text: str, use_color: bool = True) -> str:
    if not use_color:
        return text
    return f"{LEVEL_COLOR.get(level, '')}{text}{RESET}"


def format_prediction(pred: Prediction, use_color: bool = True) -> str:
    """把单个预测渲染成多行文本。"""
    head = (
        f"[{pred.icao}] {str(pred.timestamp)[:16]}  "
        f"{colorize(pred.level, pred.level_name, use_color)}  "
        f"置信度 {pred.confidence:.2f}  "
        f"({', '.join(f'{RISK_LEVELS[i]}:{p:.2f}' for i, p in enumerate(pred.probs))})  "
        f"{pred.latency_ms:.1f} ms"
    )
    lines = [head]

    if pred.runway_states:
        lines.append("  跑道状态：")
        for rs in pred.runway_states:
            if rs.crosswind != rs.crosswind:  # NaN
                lines.append(f"    {rs.designator:<10} 风 {rs.wind_dir:.0f}°/{rs.wind_speed:.1f} m/s"
                             f"  (缺方位角，未做跑道分解)")
            else:
                lines.append(
                    f"    {rs.designator:<10} 风 {rs.wind_dir:5.0f}°/{rs.wind_speed:4.1f} m/s"
                    f"   顶风 {rs.headwind:6.1f}   侧风 {rs.crosswind:6.1f}   顺风 {rs.tailwind:6.1f}"
                )

    if pred.attribution:
        lines.append("  触发变量：")
        for a in pred.attribution:
            lines.append(f"    · {a.render()}")

    lines.append(f"  建议：{LEVEL_ACTION[pred.level]}")

    if pred.label_reasons:
        lines.append(f"  (阈值参考标签：{'; '.join(pred.label_reasons[:2])})")
    return "\n".join(lines)


def render_timeline(preds: Sequence[Prediction], bucket: int = 0) -> str:
    """把一串按时间排序的预测压成一条风险时间轴（回放用）。"""
    if not preds:
        return "(空)"
    blocks = "".join(LEVEL_BLOCK[p.level] for p in preds)
    n = len(preds)
    return (
        f"  风险时间轴  {str(preds[0].timestamp)[:16]} → {str(preds[-1].timestamp)[:16]}\n"
        f"  {blocks}\n"
        f"  样本数 {n}  危险 {sum(p.level == RISK_DANGER for p in preds)}  "
        f"受限 {sum(p.level == RISK_RESTRICTED for p in preds)}  "
        f"正常 {sum(p.level == RISK_NORMAL for p in preds)}"
    )


def alert_transitions(preds: Sequence[Prediction]) -> List[Dict[str, str]]:
    """找出等级发生变化的时刻 —— 视频里讲的"那条时间线"就是它。"""
    out: List[Dict[str, str]] = []
    prev = None
    for p in preds:
        if prev is None or p.level != prev.level:
            out.append({
                "time": str(p.timestamp)[:16],
                "from": "—" if prev is None else prev.level_name,
                "to": p.level_name,
                "confidence": f"{p.confidence:.2f}",
                "trigger": p.attribution[0].render() if p.attribution else "",
            })
        prev = p
    return out
