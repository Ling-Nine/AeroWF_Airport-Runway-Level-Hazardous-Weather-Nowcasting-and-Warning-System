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
from typing import Any, Dict, Iterator, List, Optional, Sequence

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


# --------------------------------------------------------------------- 预留：实时流


class LiveStreamSource(WindowSource):
    """实时观测流接入点（**未实现**）。

    预定的接入方式：由外部推送的 AWOS/METAR 片段在本地攒满 `seq_len` 后，
    构造成与 `NpyWindowSource` 完全相同的 `Window` 对象。实现时只需复用
    `_pad` / `_compute_risk` 与同一套 `ChannelMinMax`，上层无需改动。

    之所以先留空：系统其余部分已经只依赖 `WindowSource` 抽象，
    接入实时流不会影响 `Predictor`、归因模块与看板。
    """

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "LiveStreamSource 尚未实现。请先用 NpyWindowSource 跑通链路；"
            "接入实时流时按本类的 docstring 复用 _pad / _compute_risk 即可。"
        )

    @property
    def exo_config(self) -> Dict[str, Any]:
        raise NotImplementedError

    @property
    def N_max(self) -> int:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Window:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        raise NotImplementedError
