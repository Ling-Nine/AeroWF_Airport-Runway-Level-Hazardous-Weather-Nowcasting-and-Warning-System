"""跑道方位角表 —— 跑道坐标系的基础。

## 为什么需要它

论文的输入风场是**全局坐标**的 `wind_x = speed·cos(dir)`、`wind_y = speed·sin(dir)`
（数据集 README「Runway features」表），而论文 Table 4 却单列了 `Crosswind MAE`
（侧风误差）作为评测指标。也就是说：**模型必须自己从数据里猜出每条跑道的朝向。**

本模块把这一步显式化，供三个用途：

1. **归因面板**：把风分解成 headwind / crosswind，才有物理可解释性；
2. **风险标签**：侧风分量是真实的运行限制量（业务阈值可以落在它上面）；
3. **跑道坐标系**：任何需要"相对跑道"的量都从这里取朝向。

## ⚠️ 两处必须人工核实的假设

**假设 1 —— 跑道编号到方位角的换算。**
跑道编号（如 `18L`）本身就约等于磁方位角 / 10，故此处用 `designator × 10` 作为
**磁方位角**。真方位角 = 磁方位角 + 磁差（`magvar_deg`）。本表 `magvar_deg` 一律
默认 0.0，**上生产前必须按航行资料汇编（AIP）填入实测磁差**；风向按 ICAO Annex 3
以真方位角发布，故不做磁差修正会引入约 5~7° 误差。

**假设 2 —— 张量里的跑道下标与跑道编号的对应关系。**
已发布数据只给了 `num_runways`，没有给"第 0 条跑道是哪条"。本表按下方 `RUNWAYS`
的顺序**假定**下标顺序一致。这个对应关系**未经核实**，可能与实际不符。

因此：`runway_headings()` 默认在对应关系未被显式确认时**只发警告不报错**，
并把 `verified=False` 带在返回值里。系统允许通过 `override` 参数直接注入
经过核实的方位角，绕过本表的假设。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import WIND_X_COL, WIND_Y_COL

#: 各机场跑道编号（按张量下标顺序的**假定**顺序）
RUNWAYS: Dict[str, List[str]] = {
    "ZBAA": ["18L/36R", "18R/36L", "01/19"],
    "ZBAD": ["17L/35R", "17R/35L", "11L/29R", "01/19"],
    "ZSPD": ["16L/34R", "16R/34L", "17L/35R", "17R/35L"],
    "ZSSS": ["18L/36R", "18R/36L"],
}

#: 磁差（度，真方位 = 磁方位 + magvar）。默认 0.0，需按 AIP 核实后填写。
MAGVAR_DEG: Dict[str, float] = {
    "ZBAA": 0.0,
    "ZBAD": 0.0,
    "ZSPD": 0.0,
    "ZSSS": 0.0,
}


@dataclass(frozen=True)
class RunwayHeading:
    """一条跑道的朝向信息。"""

    index: int
    designator: str
    heading_true_deg: float   # 真方位角，用于与 METAR 风向（真方位）相减
    verified: bool = False


def _primary_designator(designator: str) -> str:
    """取跑道编号中编号较小的一端（如 `18L/36R` -> `18L`）。"""
    return designator.split("/")[0].strip()


def designator_to_magnetic(designator: str) -> float:
    """跑道编号 -> 磁方位角（度）。

    取编号较小的一端：`18L/36R` -> `18L` -> 180.0。
    编号可能是 `01`~`36`，也可能带后缀 `L/C/R`。
    """
    head = _primary_designator(designator)
    digits = "".join(ch for ch in head if ch.isdigit())
    if not digits:
        raise ValueError(f"无法从跑道编号解析出角度：{designator!r}")
    number = int(digits)
    if not 1 <= number <= 36:
        raise ValueError(f"跑道编号超出 01~36：{designator!r}")
    return float(number * 10)


def runway_headings(
    icao: str,
    num_runways: int,
    *,
    magvar_deg: Optional[float] = None,
    override: Optional[Sequence[float]] = None,
    warn_unverified: bool = True,
) -> List[RunwayHeading]:
    """返回某机场全部跑道的真方位角。

    Args:
        icao: 机场四字码
        num_runways: 数据中该机场的跑道数（来自 npy 的 `num_runways` 字段）
        magvar_deg: 覆盖磁差；为 None 时取 `MAGVAR_DEG`
        override: 直接给出一组已核实的真方位角，绕过编号换算与下标假设
        warn_unverified: 是否对"未核实"发警告

    Returns:
        长度等于 `num_runways` 的列表
    """
    if override is not None:
        if len(override) != num_runways:
            raise ValueError(f"{icao} 需要 {num_runways} 个方位角，override 给了 {len(override)} 个")
        return [
            RunwayHeading(index=i, designator=f"#{i}", heading_true_deg=float(h), verified=True)
            for i, h in enumerate(override)
        ]

    icao = icao.upper()
    if icao not in RUNWAYS:
        raise KeyError(f"跑道表里没有 {icao}，请补充 RUNWAYS 或改用 override 传入方位角")

    designators = RUNWAYS[icao]
    if len(designators) != num_runways:
        raise ValueError(
            f"{icao} 跑道数不一致：数据里是 {num_runways} 条，跑道表里有 {len(designators)} 条。"
            f"说明张量下标顺序与跑道表的假定顺序不符，请用 override 显式传入方位角。"
        )

    magvar = MAGVAR_DEG.get(icao, 0.0) if magvar_deg is None else magvar_deg

    if warn_unverified and magvar == 0.0:
        warnings.warn(
            f"{icao} 的磁差为 0（未按 AIP 核实），风速方向换算会有约 5~7° 误差；"
            f"且跑道下标与编号的对应关系为假定值。上生产前请核实。",
            stacklevel=2,
        )

    return [
        RunwayHeading(
            index=i,
            designator=d,
            heading_true_deg=(designator_to_magnetic(d) + magvar) % 360.0,
            verified=False,
        )
        for i, d in enumerate(designators)
    ]


def decompose_wind(
    wind_speed: float,
    wind_dir_deg: float,
    heading_true_deg: float,
) -> Dict[str, float]:
    """把风分解为跑道坐标系下的分量。

    以"跑道朝向"为基准：

        headwind   = speed · cos(Δ)     正 = 逆风（顶风）
        crosswind  = speed · sin(Δ)     绝对值 = 侧风大小；符号表示来向（左/右）
        tailwind   = -headwind          正 = 顺风

    其中 Δ = wind_dir_deg − heading_true_deg。

    Args:
        wind_speed: 风速（m/s）
        wind_dir_deg: 风的来向（真方位角，度）—— 与 METAR 一致
        heading_true_deg: 跑道真方位角（度）

    Returns:
        {"headwind": ..., "crosswind": ..., "tailwind": ..., "abs_crosswind": ..., "delta_deg": ...}
    """
    delta = math.radians((wind_dir_deg - heading_true_deg) % 360.0)
    headwind = wind_speed * math.cos(delta)
    crosswind = wind_speed * math.sin(delta)
    return {
        "headwind": headwind,
        "crosswind": crosswind,
        "tailwind": -headwind,
        "abs_crosswind": abs(crosswind),
        "delta_deg": math.degrees(delta),
    }


def wind_vector_to_dir(wind_x: float, wind_y: float) -> float:
    """由 wind_x / wind_y 反解风向（度，0~360）。

    数据定义 wind_x = speed·cos(dir)、wind_y = speed·sin(dir)，故 dir = atan2(y, x)。
    """
    deg = math.degrees(math.atan2(wind_y, wind_x))
    return deg % 360.0


# --------------------------------------------------------------------- 统一入口
#
# 下方是本模块对外的「风 → 跑道坐标系」唯一实现。
# 数据源算标签、归因面板、看板画跑道表与时间轴，全部走这里 ——
# 早先这四处各写了一份内联的三角函数，只要特征列下标或角度约定改动任一处，
# 另外三处就会静默算错。


@dataclass(frozen=True)
class RunwayWind:
    """单条跑道在某一时刻的风分解结果。

    `heading_true_deg` 为 None 表示该机场缺方位角（跑道表未覆盖或跑道数不匹配），
    此时只给出总风速与风向，不做跑道分解 —— 而不是瞎猜一个朝向。
    """

    index: int
    designator: str
    heading_true_deg: Optional[float]
    wind_speed: float
    wind_dir: float
    headwind: Optional[float] = None
    crosswind: Optional[float] = None
    tailwind: Optional[float] = None
    #: 该跑道方位角是否已按 AIP 核实（见本模块顶部两处假设）
    verified: bool = False

    @property
    def usable(self) -> bool:
        """是否成功做了跑道坐标系分解。"""
        return self.heading_true_deg is not None

    @property
    def abs_crosswind(self) -> Optional[float]:
        return None if self.crosswind is None else abs(self.crosswind)

    def crosswind_ratio(self, threshold_ms: float) -> Optional[float]:
        """侧风相对阈值的倍数（>=1 表示越限）。无分解结果时为 None。"""
        c = self.abs_crosswind
        return None if c is None else c / max(threshold_ms, 1e-6)

    def speed_ratio(self, threshold_ms: float) -> float:
        return self.wind_speed / max(threshold_ms, 1e-6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "designator": self.designator,
            "heading_true_deg": self.heading_true_deg,
            "wind_speed": self.wind_speed,
            "wind_dir": self.wind_dir,
            "headwind": self.headwind,
            "crosswind": self.crosswind,
            "tailwind": self.tailwind,
            "usable": self.usable,
        }


def decompose_runways(
    runway_raw: np.ndarray,
    num_runways: int,
    headings: Optional[Sequence[RunwayHeading]],
    step: int = -1,
) -> List[RunwayWind]:
    """把某一时刻各跑道的风矢量分解到各自的跑道坐标系。

    Args:
        runway_raw: (N_max, T, C) 原始物理量
        num_runways: 真实跑道数
        headings: `runway_headings()` 的结果；None 表示无方位角
        step: 取哪个时间步，默认 -1（最后一步 = "当前"风况）

    Returns:
        长度 = num_runways 的列表；无方位角的跑道 `usable=False`
    """
    rows: List[RunwayWind] = []
    for k in range(num_runways):
        wx = float(runway_raw[k, step, WIND_X_COL])
        wy = float(runway_raw[k, step, WIND_Y_COL])
        speed = math.hypot(wx, wy)
        direction = wind_vector_to_dir(wx, wy)

        if headings is None or k >= len(headings):
            rows.append(RunwayWind(index=k, designator=f"#{k}",
                                   heading_true_deg=None,
                                   wind_speed=speed, wind_dir=direction))
            continue

        d = decompose_wind(speed, direction, headings[k].heading_true_deg)
        rows.append(RunwayWind(
            index=k,
            designator=headings[k].designator,
            heading_true_deg=headings[k].heading_true_deg,
            wind_speed=speed,
            wind_dir=direction,
            headwind=d["headwind"],
            crosswind=d["crosswind"],
            tailwind=d["tailwind"],
            verified=bool(headings[k].verified),
        ))
    return rows


def runway_wind_series(
    runway_raw: np.ndarray,
    num_runways: int,
    headings: Optional[Sequence[RunwayHeading]],
) -> Tuple[List[float], List[float]]:
    """逐时间步给出「各跑道中最大的风速」与「最大的侧风」。

    用于画窗口内 24 小时的曲线。返回 (wind_speed, crosswind)；
    无方位角时 crosswind 返回空列表（调用方据此决定是否画这条线）。
    """
    steps = runway_raw.shape[1]
    speeds: List[float] = []
    crosses: List[float] = []
    for t in range(steps):
        rows = decompose_runways(runway_raw, num_runways, headings, step=t)
        speeds.append(max((r.wind_speed for r in rows), default=0.0))
        cw = [r.abs_crosswind for r in rows if r.abs_crosswind is not None]
        if cw:
            crosses.append(max(cw))
    return speeds, crosses


@lru_cache(maxsize=128)
def headings_for_icao(icao: str, num_runways: int) -> Optional[Tuple[RunwayHeading, ...]]:
    """带缓存的方位角查询。表缺失或跑道数不匹配时返回 None（并缓存）。

    缓存的是失败结果本身，避免每次调用都抛一次异常再捕获 —— 早期实现在
    `(icao, num)` 上维护手工字典，且会因传入非法的跑道数把 None 写进缓存，
    导致之后正确的调用也拿到 None。这里用 `lru_cache` + 纯函数，语义清晰。
    """
    if not num_runways or num_runways <= 0:
        return None
    try:
        return tuple(runway_headings(icao, num_runways, warn_unverified=False))
    except (KeyError, ValueError):
        return None
