"""跑道几何与风矢分解 —— 论文未提供，本项目自建（竞赛大纲 S6 / S9 点名的增量）。

模型输出的是风矢量 `(wind_x, wind_y)`：x 向东、y 向北（由数据里风场的取值范围
与量级确认）。**运行决策要的是跑道坐标系下的分量**：顶风 / 顺风 / 侧风。这一步是
纯确定性三角变换，不经过模型 —— 换任何推理后端结果都不变。

## 三条已知的近似（界面必须一并显示）

1. **磁差一律取 0**：真方位 = 磁方位。国内机场磁差约 −5°~−7°，故侧风分量可能带
   数个百分点误差。填 `MAGVAR_DEG` 即可消除。
2. **张量下标 ↔ 跑道编号的对应关系是假定值**，未经 AIP 核实。
3. 跑道方位用的是**进近方向**（如 18L 对应 ~180°）。反向跑道（36R）方位差 180°，
   其顶风/顺风互换，但**侧风绝对值相同** —— 本模块只在同一时刻对同一跑道取一个
   方位（数据每个跑道只有一个风矢量），因此侧风结论不受这条影响。
4. `(wind_x, wind_y)` 被当作**风的去向矢量**（u 向东、v 向北）。这是从数据的量级
   与取值范围推断的，未与数据集文档核实；若实际是"来向"，则显示的风向差 180°、
   顶风/顺风互换。**判级只看 `|侧风|`，两种约定下完全相同**，故等级结论不受影响。
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: 磁差修正表（度）。当前恒为 0，即"真方位 = 磁方位"。
MAGVAR_DEG: Dict[str, float] = {}

#: 跑道表：icao -> [(编号, 真方位°)...]，顺序即张量里跑道的下标顺序。
#: ⚠ `verified=False`：方位取整到 5°，下标↔编号对应关系未按 AIP 核实。
#: 可用 `load_runway_table()` 从 JSON 覆盖 —— 这是换机场的唯一入口。
RUNWAY_TABLE: Dict[str, List[Tuple[str, float]]] = {
    "ZBAA": [("18L/36R", 180.0), ("18R/36L", 180.0), ("01/19", 10.0)],
    "ZBAD": [("01L/19R", 10.0), ("17L/35R", 170.0), ("17R/35L", 170.0), ("11L/29R", 110.0)],
    "ZSPD": [("16L/34R", 160.0), ("16R/34L", 160.0), ("17L/35R", 170.0), ("17R/35L", 170.0)],
    "ZSSS": [("18L/36R", 180.0), ("18R/36L", 180.0)],
}


def load_runway_table(path: str) -> None:
    """用 JSON 覆盖模块级的跑道表与磁差表。

        {
          "magvar_deg": {"ZBAA": -6.0},
          "runways": {"ZBAA": [["18L/36R", 180.0], ["18R/36L", 180.0], ["01/19", 10.0]]}
        }

    `runways` 里每个机场的**顺序就是张量里跑道的下标顺序**，条数必须与数据的跑道数一致；
    不一致时 `headings_for_icao` 返回 None（界面显示"缺方位角"），而**不是**按错的编号算侧风。
    """
    global RUNWAY_TABLE, MAGVAR_DEG
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    table = raw.get("runways") or {}
    if not table:
        raise KeyError(f"{path} 里没有 'runways' 段")
    RUNWAY_TABLE = {str(k).upper(): [(str(d), float(h)) for d, h in v]
                    for k, v in table.items()}
    MAGVAR_DEG = {str(k).upper(): float(v)
                  for k, v in (raw.get("magvar_deg") or {}).items()}
    print(f"[runways] 已从 {path} 覆盖跑道表："
          + " ".join(f"{k}({len(v)})" for k, v in sorted(RUNWAY_TABLE.items())),
          file=sys.stderr)      # stderr：stdout 留给 --meta-only 的纯 JSON，保证可管道


def save_runway_table(path: str) -> None:
    """把当前表落成 JSON，供按 AIP 核实后修改（`verified` 目前一律 false）。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({
            "magvar_deg": dict(MAGVAR_DEG),
            "_note": "顺序即张量内跑道下标；条数必须与数据的 num_runways 一致。"
                     "方位当前为 5° 取整的假定值，未按 AIP 核实；磁差默认 0。",
            "runways": {k: [[d, h] for d, h in v] for k, v in RUNWAY_TABLE.items()},
        }, fh, ensure_ascii=False, indent=2)


@dataclass(frozen=True)
class RunwayHeading:
    index: int
    designator: str
    heading_true_deg: float
    verified: bool = False


def headings_for_icao(icao: str, num_runways: int) -> Optional[List[RunwayHeading]]:
    """该机场的跑道方位表；表里没有或数量对不上则返回 None（界面显式标注缺方位角）。

    数量对不上时**不猜**：宁可不给方位（侧风列留空），也不要按错误的编号算侧风。
    """
    rows = RUNWAY_TABLE.get(icao.upper())
    if not rows or len(rows) != num_runways:
        return None
    magvar = MAGVAR_DEG.get(icao.upper(), 0.0)
    return [
        RunwayHeading(index=i, designator=name, heading_true_deg=(deg + magvar) % 360.0)
        for i, (name, deg) in enumerate(rows)
    ]


@dataclass
class RunwayWind:
    """单条跑道在某一时刻的风分解（全部为 m/s / 度）。"""

    index: int
    designator: str
    heading_true_deg: Optional[float]
    wind_speed: Optional[float]          # 风速（矢量模）
    wind_dir: Optional[float]            # 风向（气象习惯：风的来向，0=北，顺时针）
    headwind: Optional[float]            # 顶风分量，正=顶风
    tailwind: Optional[float]            # 顺风分量，正=顺风（= -headwind）
    crosswind: Optional[float]           # 侧风分量，带符号（左正/右负）
    abs_crosswind: Optional[float]
    verified: bool

    def crosswind_ratio(self, threshold: float) -> Optional[float]:
        """侧风严重度 = 实测 / 阈值，≥1 即越限。阈值缺失或无实测则 None。"""
        if self.abs_crosswind is None or not threshold:
            return None
        return float(self.abs_crosswind) / float(threshold)


def _component(wind_x: float, wind_y: float, heading_deg: float):
    """把风矢量分解到跑道坐标系。

    `wind_x/wind_y` 是**风的去向**分量（u 向东、v 向北），而顶风/侧风关心的是
    风相对跑道轴的作用，故先取风的来向：`toward = (-wind_x, -wind_y)`。
    约定：风从正前方吹来 → 顶风为正。
    """
    rad = math.radians(heading_deg)
    ux, uy = math.sin(rad), math.cos(rad)          # 跑道轴向（朝进近方向）
    tx, ty = -wind_x, -wind_y                      # 风的来向矢量
    along = tx * ux + ty * uy                      # 沿轴分量：正 = 顶风
    across = tx * uy - ty * ux                     # 垂直分量
    return along, across


def decompose_wind_vectors(
    vectors: np.ndarray,
    headings: Optional[Sequence[RunwayHeading]],
) -> List[RunwayWind]:
    """一组风矢量 `(num_runways, 2)` 的 `(wind_x, wind_y)` → 逐跑道分解。

    与 `decompose_runways` 共用同一份物理逻辑：预报头输出的是**风矢量**而不是
    窗口张量，所以要能从矢量直接进这条路径，保证"此刻"与"未来某时程"用同一套分解。
    """
    rows: List[RunwayWind] = []
    for i in range(len(vectors)):
        wind_x, wind_y = float(vectors[i][0]), float(vectors[i][1])
        speed = math.hypot(wind_x, wind_y)
        direction = math.degrees(math.atan2(-wind_x, -wind_y)) % 360.0
        h = headings[i] if (headings and i < len(headings)) else None
        if h is None:
            rows.append(RunwayWind(i, f"#{i}", None, speed, direction,
                                   None, None, None, None, False))
            continue
        along, across = _component(wind_x, wind_y, h.heading_true_deg)
        rows.append(RunwayWind(
            index=i, designator=h.designator, heading_true_deg=h.heading_true_deg,
            wind_speed=speed, wind_dir=direction,
            headwind=along, tailwind=-along, crosswind=across, abs_crosswind=abs(across),
            verified=h.verified,
        ))
    return rows


def decompose_runways(
    runway_raw: np.ndarray,
    num_runways: int,
    headings: Optional[Sequence[RunwayHeading]],
    step: int = -1,
) -> List[RunwayWind]:
    """(N, T, C) 的物理风场 → 每条跑道在 `step` 时刻的风分解。

    `step` 默认 −1（窗口最后一个时间步 = 此刻）。通道 1/2 是 `wind_x` / `wind_y`。
    """
    vectors = np.array([runway_raw[i, step, 1:3] for i in range(num_runways)],
                       dtype=np.float64)
    return decompose_wind_vectors(vectors, headings)


def runway_wind_series(
    runway_raw: np.ndarray,
    num_runways: int,
    headings: Optional[Sequence[RunwayHeading]],
) -> Tuple[List[float], List[float]]:
    """窗口内每个时间步的「最大风速」与「最大侧风」（逐跑道取最严）。

    返回两条长度 T 的曲线，供界面画 24h 连续观测。缺方位角时侧风一列返回 0，
    **不给假数**（界面据此标注"缺方位角"）。
    """
    T = runway_raw.shape[1]
    speeds: List[float] = []
    crosses: List[float] = []
    for t in range(T):
        if headings:
            winds = decompose_runways(runway_raw, num_runways, headings, step=t)
            speeds.append(max((w.wind_speed or 0.0) for w in winds))
            crosses.append(max((w.abs_crosswind or 0.0) for w in winds))
        else:
            speeds.append(max(float(np.hypot(runway_raw[i, t, 1], runway_raw[i, t, 2]))
                              for i in range(num_runways)))
            crosses.append(0.0)
    return speeds, crosses


__all__ = [
    "MAGVAR_DEG", "RUNWAY_TABLE", "RunwayHeading", "RunwayWind",
    "headings_for_icao", "decompose_runways", "decompose_wind_vectors",
    "runway_wind_series", "load_runway_table", "save_runway_table",
]
