"""数据输入接口 —— 系统的数据侧唯一入口。

## 接口

`WindowSource` 是抽象接口。系统其余部分只认它，不认具体存储格式。
新增数据来源（实时流、数据库、外部 API）只需再实现一个子类，
上层的 `Predictor` / 管线 / 看板都不需要改。

    source.exo_config            -> 外生变量词表配置（喂给模型）
    source.feature_names         -> 跑道通道名，顺序与张量一致
    source.N_max                 -> 补齐后的槽位数
    len(source) / source[i]      -> 取一个 Window
    iter(source)                 -> 批量遍历
    source.describe()            -> 规模与标签分布（可复核）

## 已实现的来源

`NpyWindowSource` 读取数据集发布的 `.npy`（每个文件是一个 dict，
train/val/test 三段可能都在同一个 `*_train.npy` 里）。

## 预留的来源

`LiveStreamSource` 是实时流接入的扩展点，目前未实现。
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence

import numpy as np

from ..config import EXO_CONTINUOUS, RUNWAY_FEATURES, AeroWFConfig
from .preprocess import ChannelMinMax, ExoScaler
from .risk_labels import RiskThresholds, label_distribution, label_from_metar
from .runway_heading import runway_headings, wind_vector_to_dir
from .schema import Window

#: 跑道特征里风矢量的列下标（见数据集 README）
WIND_X_COL, WIND_Y_COL = 1, 2


class WindowSource(ABC):
    """数据输入接口。"""

    # ------------------------------------------------------------------ 元信息

    @property
    @abstractmethod
    def exo_config(self) -> Dict[str, Any]:
        """外生变量词表配置，格式见 `ExogenousEncoder`。"""

    @property
    def feature_names(self) -> List[str]:
        return list(RUNWAY_FEATURES)

    @property
    def exo_continuous_names(self) -> List[str]:
        return list(EXO_CONTINUOUS)

    @property
    @abstractmethod
    def N_max(self) -> int:
        """补齐后的跑道槽位数。"""

    # ------------------------------------------------------------------ 取数

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> Window: ...

    def __iter__(self) -> Iterator[Window]:
        for i in range(len(self)):
            yield self[i]

    # ------------------------------------------------------------------ 诊断

    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """规模、机场分布、标签分布 —— 供可行性测试报告直接引用。"""

    def model_config(self, **overrides) -> AeroWFConfig:
        """由数据源推导出模型配置，保证输入通道/序列长/词表与数据一致。"""
        w = self[0]
        cfg = AeroWFConfig(
            input_channels=w.runway.shape[-1],
            seq_len=w.runway.shape[-2],
            N_max=self.N_max,
            exo_config=self.exo_config,
        )
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise AttributeError(f"AeroWFConfig 没有字段 {k}")
            setattr(cfg, k, v)
        return cfg


# --------------------------------------------------------------------- .npy 来源


class NpyWindowSource(WindowSource):
    """读取数据集发布的 `.npy` 文件。

    Args:
        data_dir: 数据目录。兼容两种布局：
            平铺 `<data_dir>/ZBAA_train.npy`、
            子目录 `<data_dir>/ZBAA/ZBAA_train.npy`
        split: "train" | "val" | "test"
        airports: 机场四字码列表；None 表示自动发现
        N_max: 补齐槽位数
        max_samples_per_airport: 每机场最多取几个样本（0 = 不限制），用于快速联调
        normalize: 是否做通道 Min-Max
        bounds: 复用已有的归一化 bounds。**验证/测试集必须传训练集的 bounds**，
            否则会信息泄漏。为 None 且 split != "train" 时会发出警告。
        thresholds: 风险分级阈值表
        fit_bounds: 是否在本源上拟合 bounds（仅训练集应为 True）
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        airports: Optional[Sequence[str]] = None,
        N_max: int = 4,
        max_samples_per_airport: int = 0,
        normalize: bool = True,
        bounds: Optional[ChannelMinMax] = None,
        thresholds: Optional[RiskThresholds] = None,
        fit_bounds: Optional[bool] = None,
        verbose: bool = False,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须是 train/val/test，收到 {split!r}")

        self.data_dir = data_dir
        self.split = split
        self._n_max = int(N_max)
        self.thresholds = thresholds or RiskThresholds()
        self.verbose = verbose
        self._max_per_airport = int(max_samples_per_airport or 0)

        self._windows: List[Window] = []
        self._exo_config: Dict[str, Any] = {}
        self.exo_scaler = ExoScaler()
        self._num_weather_classes = 0
        self._num_sky_classes = 0

        files = self._discover(data_dir, airports)
        if not files:
            raise FileNotFoundError(f"在 {data_dir!r} 下没有找到可用的 .npy 数据文件")

        raw: List[Dict[str, Any]] = []
        for icao, path, blob in files:
            payload = self._extract_split(blob, path, split)
            if payload is None:
                if verbose:
                    print(f"[skip] {icao}: {path} 中没有 {split} 段")
                continue
            raw.append({"icao": icao, "path": path, "blob": blob, "payload": payload})
            self._absorb_meta(blob)

        if not raw:
            raise ValueError(f"{data_dir!r} 中没有任何机场包含 {split} 段")

        # ---- 归一化 bounds：训练集自己拟合，验证/测试集复用 ----
        self.normalizer: Optional[ChannelMinMax] = None
        if normalize:
            if bounds is not None:
                self.normalizer = bounds
            else:
                if fit_bounds is None:
                    fit_bounds = (split == "train")
                if not fit_bounds:
                    import warnings
                    warnings.warn(
                        f"split={split!r} 未提供训练集的归一化 bounds，将在本 split 上拟合 —— "
                        f"这会把验证/测试集的信息泄漏进统计量。请显式传入 bounds。",
                        stacklevel=2,
                    )
                all_arrays, all_masks = [], []
                for r in raw:
                    p = r["payload"]
                    num = p["num_runways"]
                    for i in range(p["runway"].shape[0]):
                        all_arrays.append(p["runway"][i][:num])
                        all_masks.append(np.ones((num,), dtype=bool))
                self.normalizer = ChannelMinMax().fit(all_arrays, all_masks)

        # ---- 逐样本构造 Window ----
        for r in raw:
            self._build_windows(r)

    # ------------------------------------------------------------------ 发现

    @staticmethod
    def _discover(data_dir: str, airports: Optional[Sequence[str]]):
        out = []
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"数据目录不存在：{data_dir}")

        entries = sorted(os.listdir(data_dir))
        if airports is None:
            airports = sorted({
                e.split("_")[0] for e in entries if e.endswith(".npy")
            } | {
                e for e in entries if os.path.isdir(os.path.join(data_dir, e))
            })

        for icao in airports:
            for cand in (
                os.path.join(data_dir, f"{icao}_train.npy"),
                os.path.join(data_dir, icao, f"{icao}_train.npy"),
                *[os.path.join(data_dir, f"{icao}_{s}.npy") for s in ("val", "test")],
                *[os.path.join(data_dir, icao, f"{icao}_{s}.npy") for s in ("val", "test")],
            ):
                if os.path.isfile(cand):
                    blob = np.load(cand, allow_pickle=True).item()
                    out.append((icao, cand, blob))
                    break
        return out

    @staticmethod
    def _extract_split(blob: Dict[str, Any], path: str, split: str) -> Optional[Dict[str, Any]]:
        """从文件字典里取出指定 split。返回 None 表示该文件不含该 split。"""
        runway_key = f"{split}_runway"
        if runway_key not in blob:
            return None
        label_key = f"{split}_weather_label"
        payload = {
            "runway": np.asarray(blob[runway_key], dtype=np.float32),
            "exo_categorical": blob.get(f"{split}_exo_categorical", {}) or {},
            "exo_continuous": blob.get(f"{split}_exo_continuous"),
            "weather_label": np.asarray(blob.get(label_key, []), dtype=np.int64),
            "timestamps": np.asarray(blob.get(f"{split}_timestamps", [])),
            "num_runways": int(blob.get("num_runways", np.asarray(blob[runway_key]).shape[1])),
        }
        if payload["exo_continuous"] is None:
            raise KeyError(f"{path} 缺少 {split}_exo_continuous")
        payload["exo_continuous"] = np.asarray(payload["exo_continuous"], dtype=np.float32)
        return payload

    def _absorb_meta(self, blob: Dict[str, Any]) -> None:
        if not self._exo_config:
            cat_names = list(blob.get("exo_categorical_names", []))
            cont_names = list(blob.get("exo_continuous_names", EXO_CONTINUOUS))
            self._num_weather_classes = int(blob.get("num_weather_classes", 21))
            self._num_sky_classes = int(blob.get("num_sky_classes", 8))
            vocab = {
                "weather_code_id": self._num_weather_classes,
                "sky_condition": self._num_sky_classes,
                "has_gust": 2,
                "is_cavok": 2,
            }
            self._exo_config = {
                "categorical": {n: {"vocab_size": vocab.get(n, 2)} for n in cat_names},
                "continuous": cont_names,
            }
            # 连续量在文件里是**标准化值**，反变换参数存在 exo_scaler 里
            self.exo_scaler = ExoScaler(spec=blob.get("exo_scaler", {}) or {}, names=cont_names)

    # ------------------------------------------------------------------ 构造

    def _pad(self, runway: np.ndarray, num_runways: int):
        """(N, T, C) -> (N_max, T, C) + node_mask。zero-padding。"""
        N, T, C = runway.shape
        if N > self.N_max:
            raise ValueError(f"跑道数 {N} 超过 N_max={self.N_max}")
        out = np.zeros((self.N_max, T, C), dtype=np.float32)
        out[:N] = runway
        mask = np.zeros((self.N_max,), dtype=bool)
        mask[:N] = True
        return out, mask, num_runways

    def _build_windows(self, r: Dict[str, Any]) -> None:
        p = r["payload"]
        icao = r["icao"]
        num = p["num_runways"]
        raw_runway = p["runway"]
        n_samples = raw_runway.shape[0]

        if self.verbose:
            print(f"[load] {icao} {self.split}: {n_samples} 个样本, {num} 条跑道")

        n_take = n_samples
        if self._max_per_airport:
            n_take = min(n_samples, self._max_per_airport)

        try:
            headings = runway_headings(icao, num, warn_unverified=False)
        except (KeyError, ValueError):
            headings = None

        for i in range(n_take):
            arr, mask, _ = self._pad(raw_runway[i], num)
            normalized = self.normalizer.transform(arr) if self.normalizer else arr
            # 归一化会把 padding 的 0 映射成非 0（当某通道 x_min != 0 时），
            # 这里重新置零，保证虚拟跑道不携带任何信号。
            if self.normalizer is not None and num < self.N_max:
                normalized[num:] = 0.0

            exo_cat = {
                k: int(np.asarray(v[i]).item())
                for k, v in p["exo_categorical"].items()
            }
            cont_names = self._exo_config.get("continuous", EXO_CONTINUOUS)
            exo_cont = {
                name: float(p["exo_continuous"][i, j])
                for j, name in enumerate(cont_names)
                if j < p["exo_continuous"].shape[1]
            }
            # 模型输入用标准化值，标签与归因用物理量
            exo_cont_phys = {
                name: self.exo_scaler.inverse(name, val)
                for name, val in exo_cont.items()
            }

            ts = p["timestamps"][i] if len(p["timestamps"]) > i else np.datetime64("NaT")
            wlabel = int(p["weather_label"][i]) if len(p["weather_label"]) > i else -1

            risk_level, reasons = self._compute_risk(
                raw_runway[i], num, headings, exo_cat, exo_cont_phys
            )

            self._windows.append(Window(
                icao=icao,
                index=len(self._windows),
                timestamp=ts,
                num_runways=num,
                runway=normalized,
                runway_raw=arr,
                node_mask=mask,
                exo_categorical=exo_cat,
                exo_continuous=exo_cont,
                exo_continuous_physical=exo_cont_phys,
                weather_label=wlabel,
                risk_level=risk_level,
                risk_reasons=reasons,
            ))

    def _compute_risk(self, runway_one, num, headings, exo_cat, exo_cont):
        """窗口级风险：取各跑道中最严重的一个。"""
        wind_speed = None
        abs_crosswind = None
        if runway_one.ndim == 3:
            # 用最后一个时间步的风矢量代表"当前"风况
            last = runway_one[:num, -1, :]
            wx, wy = last[:, WIND_X_COL], last[:, WIND_Y_COL]
            speeds = np.sqrt(wx ** 2 + wy ** 2)
            wind_speed = float(np.max(speeds))
            if headings is not None:
                cross = []
                for k in range(min(num, len(headings))):
                    d = wind_vector_to_dir(float(wx[k]), float(wy[k]))
                    delta = math.radians((d - headings[k].heading_true_deg) % 360.0)
                    cross.append(abs(float(speeds[k]) * math.sin(delta)))
                if cross:
                    abs_crosswind = float(np.max(cross))

        decision = label_from_metar(
            visibility_mi=float(exo_cont.get("visibility", np.nan)),
            cloud_height_ft=float(exo_cont.get("cloud_height", np.nan)),
            weather_code_id=int(exo_cat.get("weather_code_id", 2)),
            has_gust=bool(exo_cat.get("has_gust", 0)),
            is_cavok=bool(exo_cat.get("is_cavok", 0)),
            wind_speed_ms=wind_speed,
            abs_crosswind_ms=abs_crosswind,
            thresholds=self.thresholds,
        )
        return decision.level, decision.reasons

    # ------------------------------------------------------------------ 接口实现

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> Window:
        return self._windows[idx]

    @property
    def N_max(self) -> int:
        return self._n_max

    @property
    def exo_config(self) -> Dict[str, Any]:
        return self._exo_config

    def describe(self) -> Dict[str, Any]:
        by_airport: Dict[str, int] = {}
        for w in self._windows:
            by_airport[w.icao] = by_airport.get(w.icao, 0) + 1
        labels = [w.risk_level for w in self._windows if w.risk_level >= 0]
        return {
            "source": "NpyWindowSource",
            "data_dir": self.data_dir,
            "split": self.split,
            "N_max": self.N_max,
            "num_windows": len(self._windows),
            "by_airport": by_airport,
            "num_weather_classes": self._num_weather_classes,
            "weather_labels_present": sorted({w.weather_label for w in self._windows}),
            "risk_distribution": label_distribution(labels) if labels else {},
            "normalized": self.normalizer is not None,
        }


# --------------------------------------------------------------------- 实时流


@dataclass(frozen=True)
class Observation:
    """**一个时刻**的观测 —— 实时流的最小到达单元。

    与 `Window` 的区别：`Window` 是 96 步的滑窗（模型输入），
    `Observation` 只是它的一步。实时接入时，观测按 15 分钟节奏到达，
    攒满 96 步才能形成一个可推理的窗口。

    Attributes:
        timestamp: 该时刻的时间戳
        runway: (N_max, C) 的**物理量**（不是归一化值）；padding 槽位填 0
        node_mask: (N_max,) bool，True = 真实跑道
        num_runways: 真实跑道数
        exo_categorical / exo_continuous: 同 `Window`
        exo_continuous_physical: 连续量的物理量（阈值与归因必须用这个）
        weather_label: 原始天气码（可选）
    """

    timestamp: np.datetime64
    runway: np.ndarray                       # (N_max, C) 物理量
    node_mask: np.ndarray                    # (N_max,) bool
    num_runways: int
    exo_categorical: Dict[str, int] = field(default_factory=dict)
    exo_continuous: Dict[str, float] = field(default_factory=dict)
    exo_continuous_physical: Dict[str, float] = field(default_factory=dict)
    weather_label: int = -1


class LiveStreamSource(WindowSource):
    """实时观测流接入点 —— **已实现**。

    实时系统的核心不是"模型跑得快"，而是"窗口怎么滑"。本类干三件事：

    1. **攒帧**：观测逐个 push 进定长环形缓冲；不足 `seq_len` 步时 `ready=False`，
       一个窗口都产不出来（这与训练/评估口径一致：一个窗口必须正好 96 步）；
    2. **滑窗**：缓冲满后，每来一个新观测就整体前移一步，产出**最新**的 `Window`；
    3. **复用**：归一化、padding、风险阈值判定全部复用 `NpyWindowSource` 的同一套
       逻辑（`ChannelMinMax` / `label_from_metar`），保证实时与离线口径完全一致 ——
       否则线上线下两个分布，模型表现会莫名其妙地漂。

    Args:
        dataset_source: 已构建的 `NpyWindowSource`，用于复用它的归一化参数、
            外生变量词表、跑道方位角与阈值。**实时源不应自己重新拟合归一化参数**。
        seq_len: 一个窗口需要多少步（默认取 `dataset_source[0]` 的时间步数）
        num_runways: 该机场的真实跑道数；None 表示由第一个观测推断
        maxlen: 环形缓冲容量上限（默认 seq_len；留大一点便于保留历史）

    Example:
        >>> live = LiveStreamSource(dataset_source=offline_src, num_runways=3)
        >>> for obs in observation_feed:
        ...     w = live.push(obs)
        ...     if w is not None:
        ...         pred = predictor.predict_one(w)
    """

    def __init__(
        self,
        dataset_source: NpyWindowSource,
        seq_len: Optional[int] = None,
        num_runways: Optional[int] = None,
        maxlen: Optional[int] = None,
        icao: Optional[str] = None,
    ):
        if not isinstance(dataset_source, NpyWindowSource):
            raise TypeError("dataset_source 必须是 NpyWindowSource（用于复用归一化参数与词表）")

        self._ref = dataset_source
        self._n_max = int(dataset_source.N_max)
        self._num_runways = int(num_runways) if num_runways else 0
        #: 本流所属机场。**必须显式给出**：参照数据源可能载入了多个机场，
        #: 若取 `dataset_source[0].icao`，多机场时会把所有流都标成第一个机场，
        #: 进而让跑道方位角、阈值口径全部错位。
        if icao is None:
            icao = dataset_source[0].icao
        self._icao = str(icao).upper()

        if seq_len is None:
            w0 = dataset_source[0]
            seq_len = int(w0.runway.shape[-2])
        self._seq_len = int(seq_len)
        self._maxlen = int(maxlen or self._seq_len)

        self._times: Deque[np.datetime64] = deque(maxlen=self._maxlen)
        self._steps: Deque[np.ndarray] = deque(maxlen=self._maxlen)          # (N_max, C) 物理量
        self._cat: Deque[Dict[str, int]] = deque(maxlen=self._maxlen)
        self._cont: Deque[Dict[str, float]] = deque(maxlen=self._maxlen)     # 标准化值
        self._cont_phys: Deque[Dict[str, float]] = deque(maxlen=self._maxlen)
        self._wlabel: Deque[int] = deque(maxlen=self._maxlen)
        self._total = 0          # 累计接收观测数（含被挤出缓冲的）

    # ------------------------------------------------------------------ 元信息

    @property
    def exo_config(self) -> Dict[str, Any]:
        return self._ref.exo_config

    @property
    def N_max(self) -> int:
        return self._n_max

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def num_runways(self) -> int:
        return self._num_runways

    @property
    def ready(self) -> bool:
        """缓冲是否已攒满一个窗口。"""
        return len(self._steps) >= self._seq_len

    @property
    def buffered(self) -> int:
        return len(self._steps)

    @property
    def total_received(self) -> int:
        return self._total

    def __len__(self) -> int:
        """实时源的长度 = 当前能产出的窗口数（未攒满时为 0）。"""
        return self._total - self._seq_len + 1 if self.ready else 0

    def reset(self) -> None:
        """清空缓冲（重新开始一段流时用）。"""
        for d in (self._times, self._steps, self._cat, self._cont, self._cont_phys, self._wlabel):
            d.clear()
        self._total = 0

    # ------------------------------------------------------------------ 推流

    def push(self, obs: Observation) -> Optional[Window]:
        """推入一个观测。返回**最新**的 `Window`；缓冲未满时返回 None。"""
        arr = np.asarray(obs.runway, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != self._n_max:
            raise ValueError(
                f"观测的跑道张量形状应为 (N_max={self._n_max}, C)，收到 {arr.shape}"
            )
        if self._num_runways == 0:
            self._num_runways = int(obs.num_runways)

        self._times.append(np.datetime64(obs.timestamp))
        self._steps.append(arr)
        self._cat.append(dict(obs.exo_categorical))
        self._cont.append(dict(obs.exo_continuous))
        self._cont_phys.append(dict(obs.exo_continuous_physical))
        self._wlabel.append(int(obs.weather_label))
        self._total += 1

        return self.latest_window()

    def push_many(self, observations: Sequence[Observation]) -> Optional[Window]:
        """批量推入（回填历史用）。返回最后一个观测产生的窗口。"""
        out = None
        for o in observations:
            out = self.push(o)
        return out

    # ------------------------------------------------------------------ 产窗

    def latest_window(self) -> Optional[Window]:
        """由当前缓冲里**最近 `seq_len` 步**构造一个 `Window`。

        完全复用离线路径：zero-padding → `ChannelMinMax.transform` → padding 槽位重新置零
        → `label_from_metar` 算规则口径等级。这样实时与离线的归一化、标签口径一致。
        """
        if not self.ready:
            return None

        steps = list(self._steps)[-self._seq_len:]
        runway_raw = np.stack(steps, axis=1)                     # (N_max, T, C)
        num = self._num_runways
        node_mask = np.zeros((self._n_max,), dtype=bool)
        node_mask[:num] = True

        normalized = (self._ref.normalizer.transform(runway_raw)
                      if self._ref.normalizer is not None else runway_raw)
        # 归一化会把 padding 的 0 映射成非 0，必须重新置零，否则虚拟跑道会污染聚合
        if self._ref.normalizer is not None and num < self._n_max:
            normalized[num:] = 0.0

        last_cat = self._cat[-1]
        last_cont = self._cont[-1]
        last_phys = self._cont_phys[-1]

        try:
            headings = runway_headings(self._ref_icao(), num, warn_unverified=False)
        except (KeyError, ValueError):
            headings = None

        risk_level, reasons = self._ref._compute_risk(
            runway_raw, num, headings, last_cat, last_phys
        )

        return Window(
            icao=self._ref_icao(),
            index=max(0, self._total - 1),
            timestamp=self._times[-1],
            num_runways=num,
            runway=normalized,
            runway_raw=runway_raw,
            node_mask=node_mask,
            exo_categorical=dict(last_cat),
            exo_continuous=dict(last_cont),
            exo_continuous_physical=dict(last_phys),
            weather_label=self._wlabel[-1],
            risk_level=risk_level,
            risk_reasons=reasons,
        )

    def _ref_icao(self) -> str:
        """实时源所属机场（构造时显式指定，避免多机场时被参照源的第一条窗口带偏）。"""
        return self._icao

    def __getitem__(self, idx: int) -> Window:
        if idx != 0:
            raise IndexError("实时源只暴露最新窗口（idx=0）")
        w = self.latest_window()
        if w is None:
            raise IndexError(f"缓冲未满（{self.buffered}/{self._seq_len} 步），暂无窗口")
        return w

    def describe(self) -> Dict[str, Any]:
        return {
            "source": "LiveStreamSource",
            "icao": self._ref_icao(),
            "seq_len": self._seq_len,
            "buffered": self.buffered,
            "ready": self.ready,
            "total_received": self._total,
            "windows_produced": len(self),
            "num_runways": self._num_runways,
            "latest_timestamp": str(self._times[-1])[:16] if self._times else None,
            "normalizer": self._ref.normalizer is not None,
            "note": "复用 NpyWindowSource 的归一化参数与阈值口径，保证线上线下一致。",
        }


def observations_from_window(w: Window) -> List[Observation]:
    """把一个离线 `Window` 拆成 `seq_len` 个逐时刻观测。

    用途：用真实历史数据驱动实时链路（回放模拟实时），
    这样"实时"演示用的是**真观测**，不是编造的数字。

    ⚠ **`Window.timestamp` 是窗口的「起点」**（数据已确认：`hour_sin/cos` 还原出的
    第 0 步时刻 == timestamp 的小时；数据集 README 亦写明是 "Start timestamp"）。
    故第 t 步的时刻 = `timestamp + t × 15min`。
    早期版本按"终点"倒推（`timestamp - (T-1-t)×15min`），会让观测时刻整体偏一天。
    """
    T = w.runway_raw.shape[1]
    step_min = 15
    out: List[Observation] = []
    for t in range(T):
        ts = np.datetime64(w.timestamp) + np.timedelta64(t * step_min, "m")
        out.append(Observation(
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

