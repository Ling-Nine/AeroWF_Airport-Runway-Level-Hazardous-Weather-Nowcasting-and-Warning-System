"""模型调用接口 —— 系统的模型侧唯一入口。

## 接口

`Predictor` 是抽象接口。上层（管线、看板、回放）只认它，不认具体推理后端。
换 TensorRT / OpenVINO / ONNX Runtime 只需再实现一个子类。

    predictor.predict(windows) -> List[Prediction]

## 一个必须说清楚的设计点

AeroWF 的输出是**机场级**的：层次聚合器把 N 条跑道聚合成一个机场级表示，
再经融合与分类头给出**一个**风险等级。所以本接口返回的是"这个机场、这个时刻
有多危险"，**不是每条跑道各一个预测**。

跑道级的细节（哪条跑道侧风超限）来自 `attribution` 模块的**物理计算**，
不是模型输出。这样做是忠于论文结构的 —— 论文的 `classify()` 就是
`encode() -> fusion -> classifier`，每个样本一个标签。

若将来需要真正的**跑道级**预测，扩展点在 `Predictor` 子类里：
对每条跑道构造"只保留该跑道"的输入分别前向，但那是另一个模型语义，
需要重新训练与验证，不能直接套用现有权重。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import RISK_DANGER, RISK_LEVELS, RISK_NORMAL, RISK_RESTRICTED, SystemConfig
from ..data.risk_labels import RiskThresholds
from ..data.schema import Window, WindowBatch


@dataclass
class Attribution:
    """一个触发变量的归因项。"""

    name: str                 # 变量名，如 "侧风"
    value: float              # 物理量数值
    unit: str                 # 单位
    severity: float           # 相对阈值的严重度（>=1 表示已越限），用于排序
    detail: str = ""          # 人类可读的说明
    runway_index: int = -1    # 关联跑道（-1 表示机场级）

    def render(self) -> str:
        where = f"跑道#{self.runway_index} " if self.runway_index >= 0 else ""
        return f"{where}{self.name} {self.value:.1f}{self.unit} ({self.detail})"


@dataclass
class RunwayState:
    """单条跑道的物理状态（用于看板的跑道视图，非模型输出）。"""

    index: int
    designator: str
    wind_speed: float
    wind_dir: float
    headwind: float
    crosswind: float
    tailwind: float


@dataclass
class Prediction:
    """一次预测的完整结果。"""

    icao: str
    timestamp: Any
    level: int                              # 机场级风险等级
    probs: np.ndarray                       # (num_classes,)
    num_runways: int = 0
    confidence: float = 0.0
    runway_states: List[RunwayState] = field(default_factory=list)
    attribution: List[Attribution] = field(default_factory=list)
    latency_ms: float = 0.0
    label_reasons: List[str] = field(default_factory=list)   # 阈值参考标签的原因（若数据带标签）

    @property
    def level_name(self) -> str:
        return RISK_LEVELS[self.level]

    def summary(self) -> Dict[str, Any]:
        return {
            "icao": self.icao,
            "timestamp": str(self.timestamp),
            "level": self.level,
            "level_name": self.level_name,
            "confidence": round(self.confidence, 4),
            "probs": [round(float(p), 4) for p in self.probs],
            "num_runways": self.num_runways,
            "latency_ms": round(self.latency_ms, 3),
            "attribution": [a.render() for a in self.attribution],
        }


class Predictor(ABC):
    """模型调用接口。"""

    @abstractmethod
    def predict(self, windows: Sequence[Window]) -> List[Prediction]:
        """对一批窗口给出预警结果。"""

    def predict_one(self, window: Window) -> Prediction:
        return self.predict([window])[0]

    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """后端与运行环境信息，供测试报告引用。"""


# --------------------------------------------------------------------- torch 后端


class TorchPredictor(Predictor):
    """PyTorch 推理后端。

    Args:
        model: 已构建的 `AeroWF`（会被置为 eval 并移到 device）
        device: "cpu" / "cuda" / "auto"
        thresholds: 风险阈值表，用于归因时的严重度计算
        top_k: 归因面板保留几项
        compute_attribution: 是否做物理归因（关掉可只测纯推理时延）
    """

    def __init__(
        self,
        model,
        device: str = "auto",
        thresholds: Optional[RiskThresholds] = None,
        top_k: int = 3,
        compute_attribution: bool = True,
    ):
        import torch

        self.torch = torch
        self.thresholds = thresholds or RiskThresholds()
        self.top_k = int(top_k)
        self.compute_attribution = compute_attribution

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

        self._attributor = None
        if compute_attribution:
            from .attribution import PhysicsAttributor
            self._attributor = PhysicsAttributor(self.thresholds, top_k=self.top_k)

    # ------------------------------------------------------------ 构造入口

    @classmethod
    def from_checkpoint(cls, path: str, **kwargs) -> "TorchPredictor":
        """从权重文件加载。结构由文件内 config 决定。"""
        from ..models import AeroWF
        model = AeroWF.load(path, map_location="cpu")
        return cls(model, **kwargs)

    @classmethod
    def from_config(cls, cfg, **kwargs) -> "TorchPredictor":
        """随机初始化（**仅用于打通链路**，预测结果无意义）。"""
        from ..models import AeroWF
        model = AeroWF(cfg)
        model.eval()
        return cls(model, **kwargs)

    # ------------------------------------------------------------ 推理

    def predict(self, windows: Sequence[Window]) -> List[Prediction]:
        if not windows:
            return []
        windows = list(windows)
        batch = WindowBatch.from_windows(windows)

        torch = self.torch
        x = torch.from_numpy(batch.x).to(self.device)
        node_mask = torch.from_numpy(batch.node_mask).to(self.device)
        exo_cat = {k: torch.from_numpy(v).to(self.device) for k, v in batch.exo_categorical.items()}
        exo_cont = {k: torch.from_numpy(v).to(self.device) for k, v in batch.exo_continuous.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x, task="risk", exo_categorical=exo_cat,
                                exo_continuous=exo_cont, node_mask=node_mask)
            probs = torch.softmax(logits, dim=-1)
        # 同步 GPU，保证计到真实完成时间
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs_np = probs.detach().cpu().numpy()
        per_sample_ms = elapsed_ms / len(windows)

        out: List[Prediction] = []
        for i, w in enumerate(windows):
            p = probs_np[i]
            level = int(np.argmax(p))
            pred = Prediction(
                icao=w.icao,
                timestamp=w.timestamp,
                level=level,
                probs=p,
                num_runways=w.num_runways,
                confidence=float(p[level]),
                latency_ms=per_sample_ms,
                label_reasons=list(w.risk_reasons),
            )
            if self._attributor is not None:
                self._attributor.attach(pred, w)
            out.append(pred)
        return out

    def describe(self) -> Dict[str, Any]:
        n_params = sum(p.numel() for p in self.model.parameters())
        info = {
            "backend": "torch",
            "device": str(self.device),
            "torch_version": self.torch.__version__,
            "cuda_available": bool(self.torch.cuda.is_available()),
            "num_parameters": int(n_params),
            "attribution": self._attributor is not None,
        }
        if self.device.type == "cuda":
            info["gpu"] = self.torch.cuda.get_device_name(self.device)
        return info


# --------------------------------------------------------------------- ONNX 预留


class OnnxPredictor(Predictor):
    """ONNX Runtime 推理后端（**未实现**）。

    预定的实现方式：`export_onnx.py` 把 `AeroWF` 的风险分支导出为固定输入形状的
    计算图，本类用 `onnxruntime.InferenceSession` 加载并复用同一套 `Prediction`
    输出契约与 `PhysicsAttributor`。量化（INT8）在导出侧完成，本类不需要感知。

    之所以先留空：`TorchPredictor` 已经把输出契约稳定下来，
    接入 ONNX 不会影响管线、看板与评估脚本。
    """

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "OnnxPredictor 尚未实现。请先用 TorchPredictor 跑通链路；"
            "实现时复用 Prediction / PhysicsAttributor 即可，上层无需改动。"
        )

    def predict(self, windows: Sequence[Window]) -> List[Prediction]:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        raise NotImplementedError
