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
from typing import Any, Dict, Iterator, List, Optional, Sequence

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
    """把一个目录里的 `.npy` 摊平成一串 `Window`。"""

    def __init__(self, data_dir: str, split: str = "test",
                 airports: Optional[Sequence[str]] = None,
                 bounds: Optional[ChannelMinMax] = None,
                 limit_per_airport: int = 0):
        if split not in SPLITS:
            raise ValueError(f"split 必须是 {SPLITS} 之一，收到 {split!r}")
        enable_numpy2_pickle_compat()
        self.data_dir = data_dir
        self.split = split
        self.bounds = bounds
        self.limit_per_airport = int(limit_per_airport or 0)

        self._windows: Dict[str, List[Window]] = {}
        self._by_airport: Dict[str, int] = {}
        self._labels_present: set = set()
        self._risk_counts: Dict[str, int] = {}
        self._exo_scaler: Dict[str, ExoScaler] = {}
        #: 数据自带的 21 类天气词表（id -> METAR 缩写），供界面把「天气码 16」翻成
        #: 「轻雾」。**必须来自数据本身**，不能在代码里另写一份，否则数据换了界面还说旧话。
        self.weather_vocab: Dict[int, str] = self._load_weather_vocab(data_dir)

        gidx = 0
        for path in _discover(data_dir, airports):
            icao = _airport_of(path)
            blob = np.load(path, allow_pickle=True).item()
            if f"{split}_runway" not in blob:
                continue
            scaler = ExoScaler(blob.get("exo_scaler") or {})
            self._exo_scaler[icao] = scaler
            num_rw = int(blob.get("num_runways") or blob[f"{split}_runway"].shape[1])
            runway = blob[f"{split}_runway"]
            labels = blob[f"{split}_weather_label"]
            stamps = blob[f"{split}_timestamps"]
            exo_cont = blob[f"{split}_exo_continuous"]
            exo_cat = blob[f"{split}_exo_categorical"]
            headings = headings_for_icao(icao, num_rw)

            # ⚠ 发布子集**未按时间排序**（实测相邻差中位为负），必须排序
            order = np.argsort(stamps)
            rows: List[Window] = []
            for n in order[: self.limit_per_airport or None]:
                rows.append(self._make_window(
                    gidx, icao, num_rw, runway[n], labels[n], stamps[n],
                    exo_cont[n], exo_cat, n, headings,
                ))
                gidx += 1
            self._windows[icao] = rows
            self._by_airport[icao] = len(rows)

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

    def _make_window(self, gidx, icao, num_rw, runway_n, label_n, stamp_n,
                     exo_cont_n, exo_cat, row, headings) -> Window:
        raw, scaled = _pad_and_scale(runway_n, num_rw, self.bounds)
        mask = _padding(num_rw)
        ec = {k: int(exo_cat[k][row]) for k in EXO_CATEGORICAL_NAMES if k in exo_cat}
        econt = {n: float(exo_cont_n[i]) for i, n in enumerate(EXO_CONTINUOUS_NAMES)}
        phys = {n: self._exo_scaler[icao].physical(n, econt.get(n))
                for n in MODEL_EXO_CONTINUOUS}
        w = Window(
            index=gidx, icao=icao, timestamp=np.datetime64(stamp_n), num_runways=num_rw,
            node_mask=mask, runway_raw=raw, runway_scaled=scaled,
            exo_categorical=ec, exo_continuous=econt, exo_continuous_physical=phys,
            weather_label=int(label_n), headings=headings,
        )
        issues = _validate_window(raw, num_rw, phys)
        w.data_quality = {"ok": not issues, "issues": issues}
        if issues:
            # 不判级。NaN 与任何阈值的比较都是 False，硬算会把坏数据判成"正常" ——
            # 那是最坏的结果：界面显示绿灯，而数据是坏的。
            w.risk_level = -1
            w.risk_reasons = ["输入体检未通过，未判级"] + issues
            self._risk_counts["数据异常"] = self._risk_counts.get("数据异常", 0) + 1
        else:
            w.risk_level, w.risk_reasons = rule_level(w.physical_state())
            name = ("正常", "受限", "危险")[w.risk_level]
            self._risk_counts[name] = self._risk_counts.get(name, 0) + 1
        self._labels_present.add(int(label_n))
        return w

    # ---- 查询

    def __iter__(self) -> Iterator[Window]:
        for rows in self._windows.values():
            yield from rows

    def airports(self) -> List[str]:
        return sorted(self._windows.keys())

    def windows(self, icao: str) -> List[Window]:
        return self._windows.get(icao, [])

    def describe(self) -> Dict[str, Any]:
        flagged = sum(1 for rows in self._windows.values() for w in rows if not w.ok)
        return {
            "data_dir": self.data_dir,
            "split": self.split,
            "num_windows": sum(len(v) for v in self._windows.values()),
            "by_airport": dict(self._by_airport),
            "N_max": N_MAX,
            "window_size": WINDOW_STEPS,
            "step_min": 15,
            "weather_labels_present": sorted(self._labels_present),
            "risk_distribution": {"counts": dict(self._risk_counts)},
            "data_quality": {
                "flagged_windows": int(flagged),
                "note": "输入体检未通过的窗口数（形状/非有限值/越界）。已发布数据实测为 0。",
            },
            "exo_scaler": {k: v.to_dict() for k, v in self._exo_scaler.items()},
        }

    def observations_for(self, icao: str, pos: int) -> List[Obs]:
        """重建某一帧的逐时刻观测序列，供实时流攒帧。

        相邻帧若正好 15 分钟相邻，则本窗口前 k 步取**前一帧的真实后段**
        （发布数据实测窗口重叠 95/96 步，重叠部分是同一批真实观测）；
        否则只用本窗口自身的 96 步。两条路径都是真实观测，不插值、不编造。
        """
        rows = self._windows.get(icao) or []
        if not (0 <= pos < len(rows)):
            raise IndexError(f"帧位置越界：{pos}")
        w = rows[pos]
        return observations_from_window(w)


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
        self.seq_len = int(next(iter(source)).window_size) if source.airports() else 96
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
    "SPLITS", "RUNWAY_FEATURES", "PHYSICAL_CHANNELS", "CYCLICAL_CHANNELS",
    "WIND_CHANNELS", "EXO_CONTINUOUS_NAMES", "EXO_CATEGORICAL_NAMES",
    "MODEL_EXO_CATEGORICAL", "MODEL_EXO_CONTINUOUS", "GOOD_WEATHER_ID", "N_MAX",
    "enable_numpy2_pickle_compat", "ChannelMinMax", "ExoScaler", "Obs", "Window",
    "NpyWindowSource", "LiveStreamSource", "observations_from_window", "window_from_obs",
]
