"""预处理 —— 通道 Min-Max 归一化。

## 为什么必须有这一步

已发布数据里的跑道特征**未归一化**，其中 `cloud_base` 最大可达约 **2.1e4**，
而气压、温度等只有 1e2~1e3 量级。不做归一化时，一个输出全 0 的解码器其重建
MSE 就有约 **1.7e7** —— 重建损失会被单一通道完全主导，训练无法收敛。

## 口径

对齐数据集 README 与官方 loader 的描述：

    x_scaled = clip((x - x_min) / (x_max - x_min), 0, 1)

- bounds **只从训练集推导**，并复用到验证/测试集（否则测试集信息会泄漏进训练）；
- bounds 统计时**只计入真实跑道节点**，填充槽位（zero-padding）不参与，
  否则虚拟跑道会把最小值拉到 0，压缩真实数据的动态范围。

`ChannelMinMax` 的 bounds 可以落盘成 JSON，保证"所有方法共用同一套统计量"。
"""

from __future__ import annotations

import json
from typing import Iterable, Optional, Sequence

import numpy as np


class ChannelMinMax:
    """逐通道 Min-Max 归一化器。"""

    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.x_min: Optional[np.ndarray] = None
        self.x_max: Optional[np.ndarray] = None

    # ---------------------------------------------------------------- 拟合

    def fit(self, arrays: Sequence[np.ndarray], masks: Optional[Sequence[np.ndarray]] = None) -> "ChannelMinMax":
        """从若干窗口样本推导 bounds。

        Args:
            arrays: 每个元素形如 (N, T, C) 的跑道数组
            masks: 可选，与 arrays 等长；每个元素形如 (N,) 的 bool 掩码，
                   True 表示真实跑道。为 None 时全部节点计入统计。
        """
        if masks is not None and len(masks) != len(arrays):
            raise ValueError("arrays 与 masks 长度不一致")

        mins, maxs = [], []
        for i, arr in enumerate(arrays):
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim != 3:
                raise ValueError(f"第 {i} 个样本形状应为 (N, T, C)，实际 {a.shape}")
            if masks is not None:
                m = np.asarray(masks[i], dtype=bool)
                if m.shape[0] != a.shape[0]:
                    raise ValueError(f"第 {i} 个样本的掩码长度与跑道数不符")
                if m.sum() == 0:
                    continue
                a = a[m]
            # 在 (N, T) 上取极值，得到每通道一个值
            mins.append(a.reshape(-1, a.shape[-1]).min(axis=0))
            maxs.append(a.reshape(-1, a.shape[-1]).max(axis=0))

        if not mins:
            raise ValueError("没有任何可用于拟合的真实节点")

        self.x_min = np.min(np.stack(mins, axis=0), axis=0)
        self.x_max = np.max(np.stack(maxs, axis=0), axis=0)
        return self

    # ---------------------------------------------------------------- 变换

    def transform(self, x: np.ndarray) -> np.ndarray:
        """把 (N, T, C) 或 (B, N, T, C) 归一化到 [0, 1]。"""
        if self.x_min is None:
            raise RuntimeError("请先调用 fit() 或 load()")
        x = np.asarray(x, dtype=np.float32)
        span = np.maximum(self.x_max - self.x_min, self.eps).astype(np.float32)
        scaled = (x - self.x_min.astype(np.float32)) / span
        return np.clip(scaled, 0.0, 1.0)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """还原回原始量纲（用于把预测结果翻译回物理量）。"""
        if self.x_min is None:
            raise RuntimeError("请先调用 fit() 或 load()")
        x = np.asarray(x, dtype=np.float32)
        span = np.maximum(self.x_max - self.x_min, self.eps).astype(np.float32)
        return x * span + self.x_min.astype(np.float32)

    # ---------------------------------------------------------------- 存取

    def to_dict(self) -> dict:
        if self.x_min is None:
            raise RuntimeError("尚未拟合")
        return {"x_min": self.x_min.tolist(), "x_max": self.x_max.tolist(), "eps": self.eps}

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelMinMax":
        obj = cls(eps=d.get("eps", 1e-8))
        obj.x_min = np.asarray(d["x_min"], dtype=np.float64)
        obj.x_max = np.asarray(d["x_max"], dtype=np.float64)
        return obj

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ChannelMinMax":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def fit_from_source(source: Iterable) -> ChannelMinMax:
    """便捷入口：直接从数据源拟合（只读训练集）。"""
    arrays, masks = [], []
    for w in source:
        arrays.append(w.runway)
        masks.append(w.node_mask[: w.num_runways])
    return ChannelMinMax().fit(arrays, masks)


class ExoScaler:
    """METAR 连续量的反标准化器。

    ⚠️ **已发布数据里 `exo_continuous` 存的是标准化值，不是物理量。**

    实测（`subset/finetune`）：`visibility` 均值 ≈ -0.01、标准差 ≈ 1.01；`cloud_height`
    均值 ≈ -0.06、标准差 ≈ 1.11。也就是说这些列已经过 z-score。要拿到物理量必须反变换，
    参数在同文件 `exo_scaler` 字段里：

        visibility:   x = x_scaled · std + mean            （单位：英里）
        cloud_height: x = expm1(x_scaled · std + mean)     （transform = log1p，单位：英尺）

    模型输入用标准化值（与论文一致），而**风险阈值判定与归因面板必须用物理量**，
    否则"能见度 < 0.5 英里"这类业务阈值会被套在 z-score 上，得到荒谬的标签分布。
    """

    def __init__(self, spec: Optional[dict] = None, names: Optional[Sequence[str]] = None):
        self.spec: dict = spec or {}
        self.names: Sequence[str] = names or list(self.spec.keys())

    def inverse(self, name: str, value: float) -> float:
        """把单个标准化值还原为物理量。缺规格时原样返回。"""
        s = self.spec.get(name)
        if not s:
            return float(value)
        v = float(value) * float(s.get("std", 1.0)) + float(s.get("mean", 0.0))
        if s.get("transform") == "log1p":
            v = float(np.expm1(v))
        return v

    def inverse_array(self, values: np.ndarray) -> np.ndarray:
        """按列反变换，列顺序与本对象的 `names` 一致。"""
        arr = np.asarray(values, dtype=np.float64)
        arr = np.atleast_2d(arr)
        out = arr.copy()
        for j, name in enumerate(self.names[: arr.shape[1]]):
            s = self.spec.get(name)
            if not s:
                continue
            col = arr[:, j] * float(s.get("std", 1.0)) + float(s.get("mean", 0.0))
            if s.get("transform") == "log1p":
                col = np.expm1(col)
            out[:, j] = col
        return out

    def to_dict(self) -> dict:
        return {"spec": self.spec, "names": list(self.names)}

    @classmethod
    def from_dict(cls, d: dict) -> "ExoScaler":
        return cls(spec=d.get("spec", {}), names=d.get("names"))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "ExoScaler":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
