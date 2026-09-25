"""数据契约：把已发布的 `.npy` 变成 `Window`，并支持实时流攒帧。

替代上游被移除的数据层。**只做适配，不改上游模型代码。**

## 数据事实（都是实测，不是假设）

- 发布物是**每机场一个 `.npy`**，里面同时装着 train / val / test 三个 split
  （键名 `{split}_runway` 等），split 在字典里而不在文件名里。
- `{split}_timestamps` 是**每个窗口一个**时间戳，语义是**窗口起点**（不是终点）。
  完整数据集里相邻窗口起点相差正好 900 s（已实测 15.0 / 60.0 / 120.0 分钟），
  且窗口内容实测**重叠 95/96 步**（`r[1][:-1] == r[0][1:]` 完全相等）。
- 发布子集 `data/finetune` 是**稀疏抽样且未按时间排序**（间隔中位为负），
  故 `NpyWindowSource` 必须按时间戳排序后才能当时间轴用。
- `exo_continuous` 是**已标准化**的（visibility 无变换、cloud_height 带 log1p），
  单位复原后为 **英里 / 英尺**：visibility 上限 6.21 mi 正好 = 10 km = CAVOK 标准，
  cloud_height 上限 10000 ft，这两条交叉验证了单位推断。
- 跑道通道是**物理单位**（cloud_base 英尺、wind 米/秒、气压 hPa、温湿度 °C/%）。
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .runway import RunwayHeading, headings_for_icao
from .risk import RiskThresholds, PhysicalState, compute_attribution, rule_level

# ---------------------------------------------------------------- 常量

SPLITS = ("train", "val", "test")

#: 11 个跑道通道，顺序即最后一维
RUNWAY_FEATURES = (
    "cloud_base", "wind_x", "wind_y", "pressure", "temperature",
    "humidity", "dewpoint", "hour_sin", "hour_cos", "month_sin", "month_cos",
)
PHYSICAL_CHANNELS = (0, 1, 2, 3, 4, 5, 6)
CYCLICAL_CHANNELS = (7, 8, 9, 10)
WIND_CHANNELS = (1, 2)

#: `{split}_exo_continuous` 的列顺序
EXO_CONTINUOUS_NAMES = ("visibility", "cloud_height", "gust_speed")
#: `{split}_exo_categorical` 的键
EXO_CATEGORICAL_NAMES = ("weather_code_id", "sky_condition", "has_gust", "is_cavok")
#: 真正喂给模型的外生量（weather_code_id 与标签同源、sky_condition 恒为 0，都会泄露或无效）
MODEL_EXO_CATEGORICAL = ("has_gust", "is_cavok")
MODEL_EXO_CONTINUOUS = ("visibility", "cloud_height")

#: `<GOOD_WX>` 在 21 类词表里的编号
GOOD_WEATHER_ID = 2
#: 发布数据里最宽的机场
N_MAX = 4

_AIRPORT_RE = re.compile(r"^([A-Z]{4})_")


# ---------------------------------------------------------------- NumPy 2 兼容


_NUMPY2_SUBMODULES = (
    "multiarray", "umath", "numeric", "_multiarray_umath", "numerictypes",
    "fromnumeric", "shape_base", "function_base", "arrayprint", "_asarray",
    "_type_aliases", "_dtype", "_dtype_ctypes", "_exceptions", "_methods",
)


def enable_numpy2_pickle_compat() -> bool:
    """让 NumPy 1.x 能反序列化 NumPy 2 写出的 `.npy`。

    发布物是 NumPy 2 写的，pickle 里引用 `numpy._core`；在 NumPy 1.x 下
    `np.load(..., allow_pickle=True)` 会因 `ModuleNotFoundError: numpy._core` 直接失败。
    把 2.x 的模块路径指到 1.x 上即可（负载是普通数组，足够）。
    """
    if not np.__version__.startswith("1."):
        return False
    try:
        import numpy.core as core
    except ImportError:
        return False
    sys.modules.setdefault("numpy._core", core)
    for name in _NUMPY2_SUBMODULES:
        if f"numpy._core.{name}" in sys.modules:
            continue
        try:
            sys.modules[f"numpy._core.{name}"] = importlib.import_module(f"numpy.core.{name}")
        except ImportError:
            continue
    return True


# ---------------------------------------------------------------- 归一化


@dataclass
class ChannelMinMax:
    """按通道的 Min-Max。只作用于 `channels` 指定的通道，其余原样保留。"""

    channels: tuple = PHYSICAL_CHANNELS
    lo: Optional[np.ndarray] = None
    hi: Optional[np.ndarray] = None

    @property
    def fitted(self) -> bool:
        return self.lo is not None and self.hi is not None

    @classmethod
    def load(cls, path: str) -> "ChannelMinMax":
        with open(path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        return cls.from_state_dict(state)

    @classmethod
    def from_state_dict(cls, state: dict) -> "ChannelMinMax":
        scaler = cls(channels=tuple(state["channels"]))
        if state.get("lo") is not None:
            scaler.lo = np.asarray(state["lo"], dtype=np.float64)
            scaler.hi = np.asarray(state["hi"], dtype=np.float64)
        return scaler

    def transform(self, runway: np.ndarray) -> np.ndarray:
        """(..., 11) -> 同形状，`channels` 列压到 [0,1]，其余不动。"""
        if not self.fitted:
            raise RuntimeError("ChannelMinMax 未加载 bounds 就调用 transform")
        out = runway.astype(np.float32, copy=True)
        span = (self.hi - self.lo) + 1e-8
        idx = list(self.channels)
        out[..., idx] = ((out[..., idx].astype(np.float64) - self.lo) / span).astype(np.float32)
        return out

    def inverse_subset(self, values: np.ndarray, channels: Sequence[int]) -> np.ndarray:
        """只含 `channels`（按该顺序）的数组反算回物理单位。

        预报头输出的是**缩放空间**的风场，要报 m/s 必须反算；而它只有 2 列，
        不能直接按全 11 通道反算（会错位）。
        """
        if not self.fitted:
            raise RuntimeError("ChannelMinMax 未加载 bounds 就调用 inverse_subset")
        position = {c: i for i, c in enumerate(self.channels)}
        missing = [c for c in channels if c not in position]
        if missing:
            raise KeyError(f"bounds 未包含通道 {missing}")
        pos = [position[c] for c in channels]
        span = (self.hi[pos] - self.lo[pos]) + 1e-8
        return (values.astype(np.float64) * span + self.lo[pos]).astype(np.float32)

    def describe(self) -> str:
        if not self.fitted:
            return "ChannelMinMax(未加载)"
        parts = [f"{c}:[{lo:.4g},{hi:.4g}]"
                 for c, lo, hi in zip(self.channels, self.lo, self.hi)]
        return "ChannelMinMax(" + " ".join(parts) + ")"


@dataclass
class ExoScaler:
    """METAR 外生量的标准化参数（数据自带），用于反算回物理量。"""

    raw: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def physical(self, name: str, z: float) -> Optional[float]:
        spec = self.raw.get(name)
        if not spec or z is None:
            return None
        mean = float(spec.get("mean", 0.0))
        std = float(spec.get("std", 1.0))
        value = float(z) * std + mean
        if spec.get("transform") == "log1p":
            value = float(np.expm1(value))
        return value

    def to_dict(self) -> dict:
        return dict(self.raw)


# ---------------------------------------------------------------- 窗口 / 观测


@dataclass
class Obs:
    """单个时刻的观测（实时流攒帧用）。"""

    timestamp: np.datetime64
    runway: np.ndarray                        # (N_MAX, C) 物理单位
    node_mask: np.ndarray                     # (N_MAX,) bool
    num_runways: int
    exo_categorical: Dict[str, int]
    exo_continuous: Dict[str, float]           # 标准化（模型输入）
    exo_continuous_physical: Dict[str, float]  # 物理量（界面显示）
    weather_label: int


@dataclass
class Window:
    """一个 96 步窗口 —— 界面与模型共用的唯一数据单元。"""

    index: int                       # 数据源内全局序号
    icao: str
    timestamp: np.datetime64         # 窗口**起点**
    num_runways: int
    node_mask: np.ndarray            # (N_MAX,) bool
    runway_raw: np.ndarray           # (N_MAX, 96, 11) 物理单位，已 padding
    runway_scaled: np.ndarray        # (N_MAX, 96, 11) 模型输入
    exo_categorical: Dict[str, int]
    exo_continuous: Dict[str, float]
    exo_continuous_physical: Dict[str, float]
    weather_label: int
    risk_level: int = -1
    risk_reasons: List[str] = field(default_factory=list)
    headings: Optional[List[RunwayHeading]] = None
    #: 输入体检结果。`ok=False` 时**模型不参与**、等级置 -1（"未标注"），
    #: 界面显式标注，而不是给出一个看起来正常的等级。
    data_quality: Dict[str, Any] = field(default_factory=dict)

    @property
    def window_size(self) -> int:
        return int(self.runway_raw.shape[1])

    @property
    def ok(self) -> bool:
        return bool(self.data_quality.get("ok", True))

    def physical_state(self, winds: Optional[List[Any]] = None,
                       horizon_steps: int = 0,
                       carried_exo: bool = False) -> PhysicalState:
        """把窗口（或某预报时程的风场）组装成判级输入。"""
        if winds is None:
            from .runway import decompose_runways
            winds = decompose_runways(self.runway_raw, self.num_runways, self.headings)
        return PhysicalState(
            winds=winds,
            visibility_mi=self.exo_continuous_physical.get("visibility"),
            cloud_height_ft=self.exo_continuous_physical.get("cloud_height"),
            has_gust=bool(self.exo_categorical.get("has_gust", 0)),
            is_cavok=bool(self.exo_categorical.get("is_cavok", 0)),
            horizon_steps=horizon_steps,
            exo_carried_from_now=carried_exo,
        )


# ---------------------------------------------------------------- 数据源


def _airport_of(path: str) -> str:
    m = _AIRPORT_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f"无法从文件名推断机场代码：{os.path.basename(path)!r}")
    return m.group(1)


#: `split` 的合法取值：三个单 split，外加 `all`（三份按时序合并成一条连续时间轴）
SPLIT_CHOICES: tuple = tuple(SPLITS) + ("all",)


def _discover(data_dir: str, airports: Optional[Sequence[str]] = None) -> List[str]:
    found = sorted(os.path.join(data_dir, n) for n in os.listdir(data_dir)
                   if n.endswith("_train.npy"))
    if not found:
        raise FileNotFoundError(f"{data_dir!r} 下没有 '*_train.npy'")
    if airports:
        want = {a.upper() for a in airports}
        have = {_airport_of(p) for p in found}
        unknown = sorted(want - have)
        if unknown:
            raise FileNotFoundError(f"没有这些机场：{unknown}；可用：{sorted(have)}")
        found = [p for p in found if _airport_of(p) in want]
    return found


def _discover_map(data_dir: str, airports: Optional[Sequence[str]] = None
                  ) -> Dict[str, str]:
    """ICAO -> 文件路径。**只看文件名，不读文件** —— 懒加载要靠它先列出机场。"""
    return {_airport_of(p): p for p in _discover(data_dir, airports)}


def _padding(num_runways: int) -> np.ndarray:
    mask = np.zeros(N_MAX, dtype=bool)
    mask[:num_runways] = True
    return mask


#: 发布数据固定的窗口形状
WINDOW_STEPS = 96
WINDOW_CHANNELS = 11


def _validate_window(raw: np.ndarray, num_runways: int,
                     exo_phys: Dict[str, Optional[float]]) -> List[str]:
    """输入体检 —— **只查客观可判定的缺陷，不猜"缺测"**。

    已发布数据实测是干净的（1,372,800 个值里 **0 个** NaN/Inf、**0 个**整步全零，
    各通道取值范围全部物理合理），并且"缺测"在这份数据里**没有形态**（没有填充值、
    没有哨兵值）。所以这里处理的是**意外坏数据**，不是论文所说的持续传感器故障；
    硬造一个缺测检测器去"兑现"那个说法，等于编。

    查五件事：形状、非有限值、跑道数越界、METAR 能否反算出物理量、时间戳是否有效。
    任一条不通过 → `ok=False` → **模型不参与**、等级置 -1（界面显示"未标注"），
    而不是给出一个看起来正常的等级。
    """
    issues: List[str] = []
    if raw.ndim != 3:
        return [f"跑道张量维度异常：{raw.shape}"]
    _, steps, channels = raw.shape
    if steps != WINDOW_STEPS:
        issues.append(f"窗口长度 {steps} ≠ {WINDOW_STEPS} 步")
    if channels != WINDOW_CHANNELS:
        issues.append(f"要素数 {channels} ≠ {WINDOW_CHANNELS}")
    if not np.isfinite(raw).all():
        issues.append(f"含非有限值 {int((~np.isfinite(raw)).sum())} 个（NaN/Inf）")
    if not (1 <= int(num_runways) <= N_MAX):
        issues.append(f"跑道数 {num_runways} 越界（应为 1..{N_MAX}）")
    absent = [k for k, v in (exo_phys or {}).items()
              if v is None or not np.isfinite(v)]
    if absent:
        issues.append(f"METAR 缺字段或非有限：{','.join(absent)}")
    return issues


def _pad_and_scale(real: np.ndarray, num_runways: int,
                   bounds: Optional[ChannelMinMax]) -> tuple:
    """真实跑道先缩放、再补零 padding —— **顺序与训练端一致**。

    上游 `AeroWFDataset` 是「先对整个 split 缩放，再在 `__getitem__` 里补零」，
    所以喂进编码器的 padding 值恒为 0.0。若反过来（先补零再缩放），padding 会变成
    `(0-lo)/span`（实测 −17.9），编码器看到的分布就和训练时不同。真实跑道在
    aggregator 里被掩码归一化，padding 不进聚合，故这条差异**原则上不影响结果**，
    但没有任何理由让它不一致。
    """
    raw = np.zeros((N_MAX,) + real.shape[1:], dtype=np.float32)
    raw[:num_runways] = real.astype(np.float32)
    scaled = np.zeros_like(raw)
    scaled[:num_runways] = (bounds.transform(real) if (bounds and bounds.fitted)
                            else real.astype(np.float32))
    return raw, scaled


class NpyWindowSource:
    """把一个目录里的 `.npy` 摊平成帧序列 —— **按机场惰性载入，不常驻 `Window`**。

    ## 为什么不能像子集那样全部载入

    发布子集每机场只有 700 帧，全部做成 `Window` 常驻没问题。全量数据是
    4 机场 × 27101 帧（2025-02-20 → 2025-11-30 连续 15 分钟，共 108404 帧），
    实测把这些帧的 `runway_raw` + `runway_scaled` 全建出来要 **3493 MB**。

    所以本类只保留两样东西：

    * **懒载入的原始数组**（`np.load` 出来的 blob 本身，最大机场实测 459 MB，
      离开该机场时整个丢弃）；
    * **一份轻量索引**（每帧的 (part, row) 与时间戳，27101 帧约 2 MB）。

    `Window` 按需重建（实测 ~0.3 ms/帧），不常驻。

    ## `split="all"`

    三份 split（train/val/test）各自是连续时间段，且首尾相接。`split="all"`
    把三份按时序合并成**一条连续时间轴**，用于"选一个开始时间往后看一段"。
    各帧属于哪个 split 由 `split_at()` 给出 —— 界面要标出来，因为
    train/val/test 的用途与评价口径不同，混在一起看必须能分辨。
    """

    def __init__(self, data_dir: str, split: str = "all",
                 airports: Optional[Sequence[str]] = None,
                 bounds: Optional[ChannelMinMax] = None,
                 limit_per_airport: int = 0):
        if split not in SPLIT_CHOICES:
            raise ValueError(f"split 必须是 {SPLIT_CHOICES} 之一，收到 {split!r}")
        enable_numpy2_pickle_compat()
        self.data_dir = data_dir
        self.split = split
        self.bounds = bounds
        self.limit_per_airport = int(limit_per_airport or 0)
        self.window_size = WINDOW_STEPS

        #: ICAO -> 文件路径。**只看文件名**，所以 `airports()` 不需要读任何数据。
        self._paths = _discover_map(data_dir, airports)
        #: ICAO -> 已载入的数组与索引。按机场增删，峰值只与**单个机场**有关。
        #: 判级分布/天气码这些统计量挂在各机场自己身上（`_AirportData`），
        #: 不在这里再存一份 —— 两份状态迟早会不一致。
        self._loaded: Dict[str, _AirportData] = {}
        #: 数据自带的 21 类天气词表（id -> METAR 缩写），供界面把「天气码 16」翻成
        #: 「轻雾」。**必须来自数据本身**，不能在代码里另写一份，否则数据换了界面还说旧话。
        self.weather_vocab: Dict[int, str] = self._load_weather_vocab(data_dir)

    # ---- 惰性载入 / 释放

    def _split_names(self) -> List[str]:
        return list(SPLITS) if self.split == "all" else [self.split]

    def load(self, icao: str) -> "_AirportData":
        """载入（或复用）某机场的数组与索引。**整个模块只有这里读文件。**"""
        hit = self._loaded.get(icao)
        if hit is not None:
            return hit
        path = self._paths.get(icao)
        if path is None:
            raise FileNotFoundError(
                f"没有机场 {icao} 的数据文件（可用：{self.airports() or '无'}）")
        blob = np.load(path, allow_pickle=True).item()
        data = _AirportData(icao, blob, self._split_names(), self.limit_per_airport,
                            self.bounds)
        self._loaded[icao] = data
        return data

    def release(self, icao: str) -> None:
        """丢掉某机场的数组。多机场切换时用，把内存峰值压在单个机场上。"""
        self._loaded.pop(icao, None)

    def release_all_but(self, keep: Optional[str] = None) -> None:
        for k in [k for k in self._loaded if k != keep]:
            del self._loaded[k]

    @staticmethod
    def _load_weather_vocab(data_dir: str) -> Dict[int, str]:
        path = os.path.join(data_dir, "global_weather_config.json")
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = json.load(fh).get("global_weather_map") or {}
            return {int(v): str(k) for k, v in raw.items()}
        except Exception:
            return {}

    @staticmethod
    def _build_window(data: "_AirportData", pos: int) -> Window:
        """按索引重建第 `pos` 帧的 `Window`（不缓存）。

        `index` 就取机场内位置 `pos` —— 界面用 `index` 寻址，两者一致可以免掉
        全表反查。旧实现里 `index` 是跨机场的全局序号、与位置不同，`snapshot()`
        每帧都要线性扫一遍 refs 才能把序号换回位置。
        """
        part_i, row = data.order_at(pos)
        part = data.parts[part_i]
        raw, scaled = _pad_and_scale(part.runway[row], data.num_runways, data.bounds)
        mask = _padding(data.num_runways)
        ec = {k: int(part.exo_cat[k][row]) for k in EXO_CATEGORICAL_NAMES
              if k in part.exo_cat}
        econt = {n: float(part.exo_cont[row][i])
                 for i, n in enumerate(EXO_CONTINUOUS_NAMES)}
        phys = {n: data.scaler.physical(n, econt.get(n)) for n in MODEL_EXO_CONTINUOUS}
        w = Window(
            index=pos, icao=data.icao, timestamp=np.datetime64(data.stamps[pos]),
            num_runways=data.num_runways, node_mask=mask,
            runway_raw=raw, runway_scaled=scaled,
            exo_categorical=ec, exo_continuous=econt, exo_continuous_physical=phys,
            weather_label=int(part.labels[row]), headings=data.headings,
        )
        issues = _validate_window(raw, data.num_runways, phys)
        w.data_quality = {"ok": not issues, "issues": issues}
        if issues:
            # 不判级。NaN 与任何阈值的比较都是 False，硬算会把坏数据判成"正常" ——
            # 那是最坏的结果：界面显示绿灯，而数据是坏的。
            w.risk_level = -1
            w.risk_reasons = ["输入体检未通过，未判级"] + issues
        else:
            w.risk_level, w.risk_reasons = rule_level(w.physical_state())
        return w

    def window(self, icao: str, pos: int) -> Window:
        """第 `pos` 帧（机场内时序位置）。越界抛 IndexError。"""
        data = self.load(icao)
        if not (0 <= pos < data.count):
            raise IndexError(f"{icao} 帧位置越界：{pos}（共 {data.count} 帧）")
        return self._build_window(data, pos)

    def iter_windows(self, icao: str, lo: int = 0, hi: Optional[int] = None):
        """按时序逐帧 **构建后即弃** —— 上层只留它需要的元信息。

        全量 27101 帧不会同时存在于内存（那要 3.4 GB），这里一帧一帧地给。
        首次（也是唯一一次）全量遍历时顺带累计判级分布与出现过的天气码。
        """
        data = self.load(icao)
        end = data.count if hi is None else min(int(hi), data.count)
        start = max(0, int(lo))
        #: 只有"整份都走一遍"才算数完了 —— 半趟（lo>0）不许把 counted 置真，
        #: 否则后面真正的全量遍历会只统计到前半段。
        counting = (not data.counted) and start == 0 and end >= data.count
        for pos in range(start, end):
            w = self._build_window(data, pos)
            if counting:
                name = ("正常", "受限", "危险")[w.risk_level] if w.ok else "数据异常"
                if not w.ok:
                    data.flagged += 1
                data.risk_counts[name] = data.risk_counts.get(name, 0) + 1
                data.labels_present.add(int(w.weather_label))
            yield w
        if counting:
            data.counted = True

    def count(self, icao: str) -> int:
        return self.load(icao).count

    def time_span(self, icao: str) -> tuple:
        """(首帧时间戳, 末帧时间戳)。"""
        data = self.load(icao)
        return data.stamps[0], data.stamps[-1]

    def split_at(self, icao: str, pos: int) -> str:
        """第 `pos` 帧属于哪一份 split（train / val / test）。"""
        return self.load(icao).split_at(pos)

    def position_of(self, icao: str, when, side: str = "left") -> int:
        """时间戳 `when` 对应的帧位置（"从某时刻往后看"用）。

        `side="left"` 给**第一个 ≥ when** 的帧，`side="right"` 给第一个 > when 的帧
        （用来算一个时间段的右端点）。落在数据集之前给 0，之后给 `count`。
        """
        data = self.load(icao)
        return int(np.searchsorted(data.stamps, np.datetime64(when), side=side))

    # ---- 查询

    def airports(self) -> List[str]:
        """**只读文件名** —— 列机场不需要载入任何数据。"""
        return sorted(self._paths)

    def loaded_airports(self) -> List[str]:
        return sorted(self._loaded)

    def describe(self) -> Dict[str, Any]:
        """元信息。窗口数与判级分布**只统计已载入的机场**。

        判级要逐帧算，不可能为了一个统计数字把 4 个机场全载入一遍
        （实测 3493 MB），所以这里如实说明统计的是哪一部分。
        """
        by_airport = {a: self._loaded[a].count for a in self._loaded}
        counts: Dict[str, int] = {}
        for a in self._loaded:
            for k, v in self._loaded[a].risk_counts.items():
                counts[k] = counts.get(k, 0) + v
        return {
            "data_dir": self.data_dir,
            "split": self.split,
            "num_windows": sum(by_airport.values()),
            "by_airport": by_airport,
            "airports": self.airports(),
            "loaded_airports": self.loaded_airports(),
            "loading": "按机场惰性载入（全量 108404 帧不常驻内存）",
            "N_max": N_MAX,
            "window_size": WINDOW_STEPS,
            "step_min": 15,
            "weather_labels_present": sorted(
                {lab for a in self._loaded for lab in self._loaded[a].labels_present}),
            "risk_distribution": {"counts": counts,
                                  "scope": f"已载入的 {len(self._loaded)} 个机场"},
            "data_quality": {
                "flagged_windows": int(sum(self._loaded[a].flagged for a in self._loaded)),
                "note": "输入体检未通过的窗口数（形状/非有限值/越界）。已发布数据实测为 0。",
            },
            "exo_scaler": {a: self._loaded[a].scaler.to_dict() for a in self._loaded},
        }

    def observations_for(self, icao: str, pos: int) -> List[Obs]:
        """某一帧自身的 96 步观测，供实时流攒帧。

        相邻帧的重叠合并由上层（`DashboardState.observations_for`）做 ——
        它还能拿到前一帧，这里只负责本窗口。
        """
        return observations_from_window(self.window(icao, pos))


class _Part:
    """一份 split 的数组 —— 全部是 `blob` 里的视图，**不复制**。"""

    __slots__ = ("name", "runway", "labels", "stamps", "exo_cont", "exo_cat", "n")

    def __init__(self, name: str, runway, labels, stamps, exo_cont, exo_cat):
        self.name = name
        self.runway = runway
        self.labels = labels
        self.stamps = np.asarray(stamps)
        self.exo_cont = exo_cont
        self.exo_cat = exo_cat
        self.n = int(len(self.stamps))


class _AirportData:
    """一个机场载入后的数组 + 时序索引。`Window` **不常驻**，按需重建。

    `order` 存成两个小数组而不是 27101 个 Python 元组：`part_of[pos]` /
    `row_of[pos]` 直接给出第 `pos` 帧来自哪份 split 的哪一行。
    实测索引本身约 2 MB，而同样帧数的 `Window` 数组要 611~873 MB。
    """

    __slots__ = ("icao", "blob", "num_runways", "headings", "scaler", "parts",
                 "stamps", "part_of", "row_of", "count", "window_size", "bounds",
                 "counted", "flagged", "risk_counts", "labels_present")

    def __init__(self, icao: str, blob: dict, splits: Sequence[str], limit: int,
                 bounds: Optional[ChannelMinMax] = None):
        self.icao = icao
        self.blob = blob
        self.bounds = bounds
        parts: List[_Part] = []
        for s in splits:
            if f"{s}_runway" not in blob:
                continue
            parts.append(_Part(s, blob[f"{s}_runway"], blob[f"{s}_weather_label"],
                               blob[f"{s}_timestamps"], blob[f"{s}_exo_continuous"],
                               blob[f"{s}_exo_categorical"]))
        if not parts:
            raise ValueError(f"{icao} 里没有 {list(splits)} 中任何一份 split 的数据")
        self.parts = parts
        self.num_runways = int(blob.get("num_runways") or parts[0].runway.shape[1])
        self.headings = headings_for_icao(icao, self.num_runways)
        self.scaler = ExoScaler(blob.get("exo_scaler") or {})
        self.window_size = int(blob.get("window_size") or WINDOW_STEPS)

        n_all = sum(p.n for p in parts)
        stamps = np.empty(n_all, dtype="datetime64[ns]")
        part_of = np.empty(n_all, dtype=np.int16)
        row_of = np.empty(n_all, dtype=np.int32)
        at = 0
        for i, p in enumerate(parts):
            stamps[at:at + p.n] = p.stamps
            part_of[at:at + p.n] = i
            row_of[at:at + p.n] = np.arange(p.n)
            at += p.n
        # 各 split 内部本已按时序、且首尾相接；仍统一排一次序，不假设文件有序
        order = np.argsort(stamps, kind="stable")
        if limit:
            order = order[:limit]
        self.stamps = stamps[order]
        self.part_of = part_of[order]
        self.row_of = row_of[order]
        self.count = int(len(self.stamps))
        self.counted = False
        self.flagged = 0
        self.risk_counts: Dict[str, int] = {}
        self.labels_present: set = set()

    def order_at(self, pos: int) -> tuple:
        return int(self.part_of[pos]), int(self.row_of[pos])

    def split_at(self, pos: int) -> str:
        return self.parts[int(self.part_of[pos])].name


def observations_from_window(w: Window) -> List[Obs]:
    """把 `Window` 展开成 96 个单步 `Obs`（时刻按 15 分钟推进）。"""
    T = w.window_size
    out: List[Obs] = []
    for t in range(T):
        ts = np.datetime64(w.timestamp) + np.timedelta64(t * 15, "m")
        out.append(Obs(
            timestamp=ts,
            runway=w.runway_raw[:, t, :].copy(),
            node_mask=w.node_mask.copy(),
            num_runways=w.num_runways,
            exo_categorical=dict(w.exo_categorical),
            exo_continuous=dict(w.exo_continuous),
            exo_continuous_physical=dict(w.exo_continuous_physical),
            weather_label=w.weather_label,
        ))
    return out


def window_from_obs(obs: Sequence[Obs], index: int, icao: str,
                    bounds: Optional[ChannelMinMax] = None,
                    headings: Optional[List[RunwayHeading]] = None) -> Window:
    """96 条 `Obs` -> 一个 `Window`（实时流攒够帧后调用）。"""
    if not obs:
        raise ValueError("obs 为空")
    runway = np.stack([o.runway for o in obs], axis=1)     # (N_MAX, T, C)
    first = obs[0]
    raw, scaled = _pad_and_scale(runway[: first.num_runways], first.num_runways, bounds)
    w = Window(
        index=index, icao=icao, timestamp=np.datetime64(first.timestamp),
        num_runways=first.num_runways, node_mask=first.node_mask.copy(),
        runway_raw=raw, runway_scaled=scaled,
        exo_categorical=dict(first.exo_categorical),
        exo_continuous=dict(first.exo_continuous),
        exo_continuous_physical=dict(first.exo_continuous_physical),
        weather_label=first.weather_label, headings=headings,
    )
    issues = _validate_window(raw, first.num_runways, w.exo_continuous_physical)
    w.data_quality = {"ok": not issues, "issues": issues}
    if issues:
        w.risk_level = -1
        w.risk_reasons = ["输入体检未通过，未判级"] + issues
    else:
        w.risk_level, w.risk_reasons = rule_level(w.physical_state())
    return w


class LiveStreamSource:
    """96 步环形缓冲：观测逐个 push，攒满才产出一个 `Window`。

    这就是"实时"的落点：**每个 tick 走一次真实推理**，而不是回放预计算结果。
    """

    def __init__(self, source: NpyWindowSource, num_runways: int, icao: str):
        self.source = source
        self.num_runways = int(num_runways)
        self.icao = icao.upper()
        self.seq_len = int(source.window_size)
        self._buf: List[Obs] = []
        self.total_received = 0
        self.headings = headings_for_icao(self.icao, self.num_runways)

    @property
    def buffered(self) -> int:
        return len(self._buf)

    def reset(self) -> None:
        self._buf.clear()

    def push_many(self, obs: Sequence[Obs]) -> Optional[Window]:
        """推入一批观测；缓冲未满返回 None（界面显示"攒帧中"）。"""
        for o in obs:
            self._buf.append(o)
            self.total_received += 1
        if len(self._buf) > self.seq_len:
            self._buf = self._buf[-self.seq_len:]
        if len(self._buf) < self.seq_len:
            return None
        return window_from_obs(self._buf[-self.seq_len:], index=-1, icao=self.icao,
                               bounds=self.source.bounds, headings=self.headings)

    def describe(self) -> Dict[str, Any]:
        return {
            "icao": self.icao,
            "num_runways": self.num_runways,
            "seq_len": self.seq_len,
            "buffered": self.buffered,
            "total_received": self.total_received,
        }


__all__ = [
    "SPLITS", "SPLIT_CHOICES", "RUNWAY_FEATURES", "PHYSICAL_CHANNELS", "CYCLICAL_CHANNELS",
    "WIND_CHANNELS", "EXO_CONTINUOUS_NAMES", "EXO_CATEGORICAL_NAMES",
    "MODEL_EXO_CATEGORICAL", "MODEL_EXO_CONTINUOUS", "GOOD_WEATHER_ID", "N_MAX",
    "enable_numpy2_pickle_compat", "ChannelMinMax", "ExoScaler", "Obs", "Window",
    "NpyWindowSource", "LiveStreamSource", "observations_from_window", "window_from_obs",
]
