"""推理层：把 `Window` 变成界面能直接渲染的 `Prediction`。

## 一次前向同时出两件事

| 任务 | 权重 | 输出 |
|---|---|---|
| 运行风险 | `weights/risk.pth`（分类头） | `P(<GOOD_WX>)` / `P(不利天气)` |
| 风场预报 | `weights/forecast.pth`（预报头） | 每条跑道 T+1 / T+4 / T+8 的风矢量（m/s） |

**两个头装在两个 checkpoint 里**，因为它们是分两阶段训的：预报阶段的分类头从未训练，
风险阶段的模型没有预报头。故这里加载两个模型、各司其职，而不是合并权重 ——
合并会让某一侧的编码器被另一侧的训练目标覆盖，结果无法解释。

## 风场预报是"残差在 persistence 之上"

预报头输出 `persistence + 修正`，且修正分支初始化为 0。所以它**不可能比
persistence 差**（实测 T+1 差 1.4%、T+4 +20.1%、T+8 +19.5%）。这条性质来自结构，
不是调参调出来的。界面把技巧分一并显示，让使用者知道该信到什么程度。

## 预报时程的能见度 / 云高沿用当前观测

模型**只预报风场**，不预报能见度与云高。所以某个预报时程的"风险"是
「预报风场（新）+ 当前能见度/云高（沿用）」的混合，界面对此逐项标注。
不这么做就等于把"未来能见度"编出来。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .adapter import (MODEL_EXO_CATEGORICAL, MODEL_EXO_CONTINUOUS, N_MAX,
                      WIND_CHANNELS, ChannelMinMax, Window)
from .runway import RunwayWind, decompose_wind_vectors
from .risk import (RISK_LEVELS, Attribution, RiskThresholds, compute_attribution,
                   rule_level)

#: 离线验证的技巧分（模型 vs persistence），**来自完整数据集**而非本目录的演示子集。
#: 完整 Aero-Task test，n=105508，逐跑道；来源 `aerowf/evaluate_forecast.py` 的
#: `Results/forecast_resid/baselines.json`。演示子集上不重算，故这是外部事实，界面
#: 单独标注来源，不与服务端推导值混在一起。
OFFLINE_SKILL: Dict[int, float] = {1: -0.0137, 4: 0.2011, 8: 0.1946}
OFFLINE_PERSISTENCE_MAE: Dict[int, float] = {1: 1.136, 4: 1.781, 8: 2.198}
OFFLINE_MODEL_MAE: Dict[int, float] = {1: 1.152, 4: 1.423, 8: 1.770}


@dataclass
class HorizonRisk:
    """某个时程的风险判定 —— "此刻"与三个预报时程用同一个结构。"""

    horizon_steps: int                   # 0 = 此刻
    minutes: int
    winds: List[RunwayWind]              # m/s，已分解到跑道坐标系
    level: int
    reasons: List[str]
    attribution: List[Attribution]
    exo_carried: bool = False            # 能见度/云高是否沿用当前观测

    @property
    def label(self) -> str:
        return "此刻" if self.horizon_steps == 0 else f"T+{self.horizon_steps}"


@dataclass
class Prediction:
    """单个窗口的完整推理结果。"""

    probabilities: List[float]           # [P(<GOOD_WX>), P(不利天气)]
    now: HorizonRisk
    forecast: List[HorizonRisk]
    latency_ms: float = 0.0
    #: 输入体检是否通过。False 时**模型没有参与**，各时程等级均为 -1。
    data_ok: bool = True
    forecast_vectors: Optional[np.ndarray] = None

    @property
    def p_adverse(self) -> float:
        return float(self.probabilities[1])

    @property
    def confidence(self) -> float:
        return float(max(self.probabilities))

    @property
    def model_flag(self) -> str:
        """模型口径的**二值**结论（它是二分类头，给不了三档）。"""
        if not self.data_ok:
            return "数据异常 · 未推理"
        return "不利天气" if self.p_adverse >= 0.5 else "无不利天气"


def _checkpoint_config(path: str) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload.get("config")
    if not config:
        raise KeyError(f"{path} 里没有 config —— 无法确定模型结构")
    return payload, config


class TorchPredictor:
    """加载两个 checkpoint，批量推理并组装成 `Prediction`。"""

    def __init__(self, risk_checkpoint: str, forecast_checkpoint: str,
                 bounds: Optional[ChannelMinMax] = None,
                 thresholds: Optional[RiskThresholds] = None,
                 device: str = "auto", top_k: int = 6):
        try:
            from models.AirFM.unified_model import UnifiedSeries2Vec
        except ImportError:
            from .airfm.unified_model import UnifiedSeries2Vec

        self.thresholds = thresholds or RiskThresholds()
        self.top_k = int(top_k)
        self.bounds = bounds
        self.device = self._pick_device(device)

        self.risk_payload, self._risk_cfg = _checkpoint_config(risk_checkpoint)
        self.fc_payload, self._fc_cfg = _checkpoint_config(forecast_checkpoint)

        self.risk_model = UnifiedSeries2Vec(self._risk_cfg, num_classes=2)
        self.risk_model.load_state_dict(self.risk_payload["model_state_dict"])
        self.risk_model.to(self.device).eval()

        if os.path.abspath(risk_checkpoint) == os.path.abspath(forecast_checkpoint):
            self.fc_model = self.risk_model
            self.is_multitask_unified = hasattr(self.risk_model, "multitask_forward")
        else:
            # The standalone forecast checkpoint uses the original dashboard architecture.
            ForecastModel = UnifiedSeries2Vec
            if os.path.basename(forecast_checkpoint) == "forecast_legacy.pth":
                from .airfm.unified_model import UnifiedSeries2Vec as ForecastModel
            self.fc_model = ForecastModel(self._fc_cfg, num_classes=2)
            self.fc_model.load_state_dict(self.fc_payload["model_state_dict"])
            self.fc_model.to(self.device).eval()
            self.is_multitask_unified = False

        self.horizons = tuple(int(h) for h in (self._fc_cfg.get("forecast_horizons") or ()))
        if not self.horizons:
            raise ValueError("预报 checkpoint 里没有 forecast_horizons")
        step_seconds = int(self._fc_cfg.get("step_seconds") or 900)
        self.step_minutes = max(1, step_seconds // 60)

        self.risk_checkpoint = risk_checkpoint
        self.forecast_checkpoint = forecast_checkpoint
        if self.fc_model is self.risk_model:
            self._num_parameters = sum(p.numel() for p in self.risk_model.parameters())
        else:
            self._num_parameters = (
                sum(p.numel() for p in self.risk_model.parameters())
                + sum(p.numel() for p in self.fc_model.parameters())
            )

    @staticmethod
    def _pick_device(name: str) -> torch.device:
        if name and name != "auto":
            return torch.device(name)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ 推理

    def _tensors(self, windows: Sequence[Window]):
        x = torch.as_tensor(np.stack([w.runway_scaled for w in windows]),
                            dtype=torch.float32, device=self.device)
        node_mask = torch.as_tensor(np.stack([w.node_mask for w in windows]),
                                    dtype=torch.bool, device=self.device)
        exo_cat = {
            key: torch.as_tensor([int(w.exo_categorical.get(key, 0)) for w in windows],
                                 dtype=torch.long, device=self.device)
            for key in MODEL_EXO_CATEGORICAL
        }
        exo_cont = {
            name: torch.as_tensor([float(w.exo_continuous.get(name, 0.0)) for w in windows],
                                  dtype=torch.float32, device=self.device)
            for name in MODEL_EXO_CONTINUOUS
        }
        return x, node_mask, exo_cat, exo_cont

    def predict(self, windows: Sequence[Window]) -> List[Prediction]:
        if not windows:
            return []
        started = time.perf_counter()

        # 只为**通过输入体检**的窗口跑前向。坏数据（NaN/形状错/越界）不让模型碰 ——
        # 否则 NaN 会一路传到 softmax，得到的等级看起来正常但毫无意义。
        ok = [i for i, w in enumerate(windows) if w.ok]
        probs = np.full((len(windows), 2), np.nan)
        fc_ms = np.full((len(windows), N_MAX, len(self.horizons), 2), np.nan)
        if ok:
            sub = [windows[i] for i in ok]
            x, node_mask, exo_cat, exo_cont = self._tensors(sub)
            with torch.no_grad():
                if getattr(self, "is_multitask_unified", False):
                    logits, raw = self.risk_model.multitask_forward(
                        x, exo_categorical=exo_cat, exo_continuous=exo_cont, node_mask=node_mask
                    )
                else:
                    logits = self.risk_model(x, mode="classify", exo_categorical=exo_cat,
                                             exo_continuous=exo_cont, node_mask=node_mask)
                    raw = self.fc_model(x, mode="forecast", exo_categorical=exo_cat,
                                        exo_continuous=exo_cont, node_mask=node_mask)
                probs_ok = torch.softmax(logits, dim=-1).cpu().numpy()
                # 预报输出在缩放空间，报 m/s 必须逐通道反算
                fc_ok = self._to_ms(raw.cpu().numpy())
            probs[ok] = probs_ok
            fc_ms[ok] = fc_ok
        elapsed_ms = (time.perf_counter() - started) * 1000.0 / len(windows)

        out: List[Prediction] = []
        for i, w in enumerate(windows):
            if not w.ok:
                out.append(self._unjudged(w, elapsed_ms))
                continue
            now = self._horizon_risk(w, w.physical_state(), horizon_steps=0,
                                     exo_carried=False)
            fcs: List[HorizonRisk] = []
            for hi, steps in enumerate(self.horizons):
                winds = decompose_wind_vectors(fc_ms[i, : w.num_runways, hi, :], w.headings)
                state = w.physical_state(winds, horizon_steps=steps, carried_exo=True)
                fcs.append(self._horizon_risk(w, state, horizon_steps=steps,
                                              exo_carried=True))
            out.append(Prediction(probabilities=[float(probs[i][0]), float(probs[i][1])],
                                  now=now, forecast=fcs, latency_ms=elapsed_ms,
                                  forecast_vectors=fc_ms[i, : w.num_runways, :, :]))
        return out

    def _unjudged(self, w: Window, latency_ms: float) -> Prediction:
        """输入体检未通过时的结果：**明确弃判**，不猜。"""
        def blank(steps: int) -> HorizonRisk:
            return HorizonRisk(
                horizon_steps=steps, minutes=steps * self.step_minutes,
                winds=[], level=-1, reasons=list(w.risk_reasons),
                attribution=[], exo_carried=steps > 0)
        return Prediction(probabilities=[float("nan")] * 2, now=blank(0),
                          forecast=[blank(s) for s in self.horizons],
                          latency_ms=latency_ms, data_ok=False)

    def _to_ms(self, forecast_scaled: np.ndarray) -> np.ndarray:
        """(B, N, H, 2) 缩放空间 -> m/s。"""
        if self.bounds is None or not self.bounds.fitted:
            raise RuntimeError("缺少 bounds（归一化参数），无法把预报反算成 m/s")
        b, n, h, t = forecast_scaled.shape
        flat = forecast_scaled.reshape(-1, t).astype(np.float32)
        target_channels = getattr(self.fc_model.forecast_head, "target_channels", WIND_CHANNELS)
        phys = self.bounds.inverse_subset(flat, target_channels)
        phys = phys.reshape(b, n, h, t)
        if t == 2 and target_channels == WIND_CHANNELS:
            return phys
        # If multi-target forecast (e.g. all physical channels), extract wind channels (1, 2)
        idx_u = target_channels.index(1) if 1 in target_channels else 0
        idx_v = target_channels.index(2) if 2 in target_channels else (1 if t > 1 else 0)
        return phys[..., [idx_u, idx_v]]

    def _horizon_risk(self, w: Window, state, horizon_steps: int,
                      exo_carried: bool) -> HorizonRisk:
        level, reasons = rule_level(state, self.thresholds)
        attribution = compute_attribution(state, self.thresholds, top_k=self.top_k)
        return HorizonRisk(
            horizon_steps=horizon_steps,
            minutes=horizon_steps * self.step_minutes,
            winds=state.winds, level=level, reasons=reasons,
            attribution=attribution, exo_carried=exo_carried,
        )

    # ------------------------------------------------------------------ 元信息

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": "torch",
            "device": str(self.device),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "num_parameters": int(self._num_parameters),
            "risk_checkpoint": os.path.basename(self.risk_checkpoint),
            "forecast_checkpoint": os.path.basename(self.forecast_checkpoint),
            "horizons": list(self.horizons),
            "step_minutes": self.step_minutes,
            "attribution": True,
            "forecast_skill": {
                "note": "离线验证值，来自完整 Aero-Task test（n=105508，逐跑道）；"
                        "演示子集上不重算，故为外部事实而非服务端推导值。",
                "skill_vs_persistence": {str(h): OFFLINE_SKILL.get(h) for h in self.horizons},
                "persistence_mae_ms": {str(h): OFFLINE_PERSISTENCE_MAE.get(h)
                                       for h in self.horizons},
                "model_mae_ms": {str(h): OFFLINE_MODEL_MAE.get(h) for h in self.horizons},
                "caveat": "T+1 与 persistence 打平（差 1.4%）；T+4/T+8 有约 20% 正技巧。"
                          "RMSE 在 T+4/T+8 比 persistence 差 2~8%（尾部更重）。",
            },
        }


__all__ = ["OFFLINE_SKILL", "HorizonRisk", "Prediction", "TorchPredictor"]
