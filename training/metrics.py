"""Metrics and losses that the upstream code does not provide.

Three gaps this fills:

* **Focal Loss** -- the paper says it applies Focal Loss uniformly across all
  evaluated models to handle class imbalance, but the repository has none (plain
  ``CrossEntropyLoss`` only). The paper also gives no ``alpha``/``gamma``, so the
  original Focal Loss defaults are used and recorded in the run config.
* **CSI** -- the paper's Eq. 12 metric for the rare-event classification task.
* **Forecast metrics** -- per-horizon MAE/RMSE, converted back to physical units,
  which the paper reports but the repository never computes.

Also provides channel-group reconstruction error, so an aggregate MSE can be read
against the channels it is actually dominated by.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: Defaults from the original Focal Loss paper; the AeroWF paper omits them.
FOCAL_DEFAULTS = {"alpha": 0.25, "gamma": 2.0}


class FocalLoss(nn.Module):
    """Focal loss (Lin et al.).

    ``alpha`` may be a scalar or a per-class sequence. ``gamma=0`` reduces this
    to (weighted) cross-entropy, which is a useful A/B control.
    """

    def __init__(self, alpha=FOCAL_DEFAULTS["alpha"], gamma=FOCAL_DEFAULTS["gamma"],
                 reduction: str = "mean"):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"unknown reduction {reduction!r}")
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """``logits`` (B, C), ``targets`` (B,) long."""
        targets = targets.long().view(-1)
        log_pt = F.log_softmax(logits, dim=-1)
        log_pt_t = log_pt.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt_t = log_pt_t.exp()

        loss = -(1.0 - pt_t).pow(self.gamma) * log_pt_t

        alpha = self.alpha
        if alpha.numel() > 1:
            alpha = alpha.to(logits.device)[targets]
        loss = loss * alpha

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class SoftCSILoss(nn.Module):
    """可微临界成功指数损失 (Differentiable Soft Critical Success Index Loss).

    将离散的 CSI = Hits / (Hits + FalseAlarms + Misses) 通过连续 Softmax 概率松弛化，
    使反向传播能直接面向民航气象金标准指标 CSI 进行梯度优化，突破极端长尾不平衡瓶颈。
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """``logits`` (B, C), ``targets`` (B,) long."""
        targets_f = (targets.long().view(-1) == 1).float()
        probs = F.softmax(logits, dim=-1)[:, 1].view(-1)  # 预测不利天气 P(Adverse)

        hits = (probs * targets_f).sum()
        total_pred = probs.sum()
        total_true = targets_f.sum()

        # Hits + FalseAlarms + Misses = (sum probs) + (sum targets) - Hits
        denominator = total_pred + total_true - hits + self.eps
        soft_csi = hits / denominator
        return 1.0 - soft_csi


class CompoundCSILoss(nn.Module):
    """复合损失: Focal Loss (分类置信度与难样本聚焦) + Soft-CSI (致灾威胁分数直接最大化)."""

    def __init__(self, alpha=FOCAL_DEFAULTS["alpha"], gamma=FOCAL_DEFAULTS["gamma"],
                 lambda_csi: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, reduction=reduction)
        self.soft_csi = SoftCSILoss()
        self.lambda_csi = float(lambda_csi)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_focal = self.focal(logits, targets)
        loss_csi = self.soft_csi(logits, targets)
        return loss_focal + self.lambda_csi * loss_csi


def csi(y_true, y_pred, positive: int = 1) -> float:
    """Critical Success Index = Hits / (Hits + FalseAlarms + Misses).

    The paper's Eq. 12. Ignores true negatives, which is what makes it usable on
    a 96%-majority dataset where accuracy is not. Returns NaN if the positive
    class never appears in either the truth or the prediction.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    hits = int(((y_true == positive) & (y_pred == positive)).sum())
    false_alarms = int(((y_true != positive) & (y_pred == positive)).sum())
    misses = int(((y_true == positive) & (y_pred != positive)).sum())
    denominator = hits + false_alarms + misses
    return float(hits) / denominator if denominator else float("nan")


def majority_f1_macro(y_true, positive: int = 1) -> float:
    """Macro F1 of the constant "always predict the majority class" rule.

    Not 0.5 in general. Predicting everything negative scores F1=1 on the
    negative class and F1=0 on the positive class, so macro F1 is
    ``0.5 * 2p / (1 + p) = p / (1 + p)`` where ``p`` is the negative prevalence.
    On this dataset's test split (p = 0.9144) that is 0.4777 -- which is exactly
    what a majority-collapsed classifier scores, so it is the number a real model
    has to beat.
    """
    y_true = np.asarray(y_true).reshape(-1)
    prevalence = float((y_true == positive).mean())
    if prevalence == 0:
        return 1.0
    p = 1.0 - prevalence
    return float(p / (1.0 + p))


def classification_report(y_true, probability, threshold: float = 0.5,
                          positive: int = 1) -> dict:
    """Binary metrics at one threshold, plus the constant-predictor reference."""
    from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

    y_true = np.asarray(y_true).reshape(-1)
    predicted = (np.asarray(probability).reshape(-1) >= threshold).astype(int)
    prevalence = float((y_true == positive).mean())

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "f1_macro": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "f1_positive": float(f1_score(y_true, predicted, pos_label=positive, zero_division=0)),
        "precision_positive": float(precision_score(y_true, predicted, pos_label=positive, zero_division=0)),
        "recall_positive": float(recall_score(y_true, predicted, pos_label=positive, zero_division=0)),
        "csi": csi(y_true, predicted, positive=positive),
        "positive_rate": prevalence,
        "majority_accuracy": float(max(prevalence, 1 - prevalence)),
        "majority_f1_macro": majority_f1_macro(y_true, positive=positive),
    }


def best_threshold(y_true, probability, positive: int = 1) -> tuple[float, float]:
    """Threshold maximising the POSITIVE-class F1, and that F1.

    Reads sklearn's ``precision_recall_curve``, which is a one-class curve, so this is
    NOT the macro-F1 optimum -- on an imbalanced split the two are far apart. It used
    to be reported under the name ``f1_macro_at_best_threshold``, which was simply
    false; use :func:`best_macro_threshold` when the report is a macro one.
    """
    from sklearn.metrics import precision_recall_curve

    y_true = np.asarray(y_true).reshape(-1)
    probability = np.asarray(probability).reshape(-1)
    precision, recall, thresholds = precision_recall_curve(y_true, probability, pos_label=positive)
    if thresholds.size == 0:
        return 0.5, float("nan")
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    index = int(np.nanargmax(f1))
    return float(thresholds[index]), float(f1[index])


def best_macro_threshold(y_true, probability, positive: int = 1,
                         grid: int = 400) -> tuple[float, float]:
    """Threshold maximising MACRO F1, and that F1.

    ``best_threshold`` cannot be used for this: it maximises the positive class alone.
    On the Aero-Task test split the two optima sit at ~0.046 and ~0.14 respectively,
    which is the difference between reporting a macro F1 of 0.478 and of 0.635.
    """
    y_true = np.asarray(y_true).reshape(-1)
    probability = np.asarray(probability).reshape(-1)
    if y_true.min() == y_true.max():
        return float("nan"), float("nan")

    def f1(tp: int, fp: int, fn: int) -> float:
        denominator = 2 * tp + fp + fn
        return 2 * tp / denominator if denominator else 0.0

    lo, hi = np.quantile(probability, [0.0005, 0.9995])
    best_t, best_macro = float(lo), -1.0
    is_positive = y_true == positive
    for threshold in np.linspace(lo, hi, grid):
        predicted = probability >= threshold
        tp = int((predicted & is_positive).sum())
        fp = int((predicted & ~is_positive).sum())
        fn = int((~predicted & is_positive).sum())
        tn = int((~predicted & ~is_positive).sum())
        macro = (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2
        if macro > best_macro:
            best_macro, best_t = macro, float(threshold)
    return best_t, best_macro


def horizon_metrics(pred, target, scaler, channels, node_mask=None,
                    horizons=None) -> list[dict]:
    """Per-horizon MAE / RMSE in physical units.

    Predictions are produced on scaled channels, so they are inverted through
    ``scaler`` before the error is measured -- an MAE in m/s is what an aviation
    reader can judge, and it is the only way to compare against any published
    number, none of which state their scaling.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} differ")
    if pred.ndim != 4:
        raise ValueError(f"expected (B, N, H, C) arrays, got {pred.shape}")

    num_horizons = pred.shape[2]
    if horizons is None:
        horizons = list(range(1, num_horizons + 1))
    if len(horizons) != num_horizons:
        raise ValueError(f"{len(horizons)} horizons given for {num_horizons} predicted")

    if node_mask is not None:
        node_mask = np.asarray(node_mask, dtype=bool)
        if node_mask.shape != pred.shape[:2]:
            raise ValueError(f"node_mask {node_mask.shape} does not match pred[:2] {pred.shape[:2]}")
        pred, target = pred[node_mask], target[node_mask]
    else:
        # Collapse (B, N) into one axis so the horizon index below addresses the
        # horizon axis in both branches -- indexing (B, N, H, C) with [:, k, :]
        # would silently select runway k instead.
        pred = pred.reshape(-1, pred.shape[2], pred.shape[3])
        target = target.reshape(-1, target.shape[2], target.shape[3])

    results = []
    scaler_fitted = scaler is not None and getattr(scaler, "fitted", False)
    for index, horizon in enumerate(horizons):
        if scaler_fitted:
            pred_h = scaler.inverse_subset(pred[:, index, :], channels)
            target_h = scaler.inverse_subset(target[:, index, :], channels)
        else:
            # With scaling disabled the inputs were never normalised, so the
            # predictions are already in the raw data units and must NOT be
            # inverse-transformed. (Previously this raised and the whole
            # evaluation was skipped.)
            pred_h, target_h = pred[:, index, :], target[:, index, :]
        error = pred_h - target_h
        results.append({
            "horizon": int(horizon),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "n": int(error.size),
            "units": "raw data units (no scaling applied)" if not scaler_fitted else "m/s",
        })
    return results


def channel_group_rmse(pred, target, groups: dict, mask=None) -> dict:
    """RMSE per channel group, so an aggregate number can be interpreted.

    ``pred``/``target`` are ``(..., C, T)`` -- the layout ``masked_mse_loss``
    uses. ``mask`` broadcasts over the last two axes. The cyclical time-encoding
    channels are deterministic functions of the timestamp; reporting them
    separately keeps them from silently dominating a single aggregate figure.
    """
    pred = torch.as_tensor(pred, dtype=torch.float64)
    target = torch.as_tensor(target, dtype=torch.float64)
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ")
    if pred.ndim < 2:
        raise ValueError(f"expected channel and time axes, got {tuple(pred.shape)}")

    squared = (pred - target) ** 2
    if mask is not None:
        mask = torch.as_tensor(mask, dtype=torch.float64)
        squared = squared * mask

    results: dict = {}
    for name, channels in groups.items():
        channels = list(channels)
        selected = squared[..., channels, :]
        if mask is not None:
            selected_mask = torch.as_tensor(mask, dtype=torch.float64)[..., channels, :]
            count = selected_mask.sum()
        else:
            count = torch.tensor(float(selected.numel()))
        results[name] = float(torch.sqrt(selected.sum() / count.clamp(min=1)))
    return results


class ThermodynamicConsistencyLoss(nn.Module):
    """Differentiable thermodynamic consistency loss for multi-variable aerodrome forecast.

    Penalizes physically impossible atmospheric predictions:
    1. Dewpoint > Temperature (violates saturation vapor pressure / condensation physics: T_dew <= T).
    2. Cloud base height < 0 (negative ceiling is unphysical).
    3. Relative humidity outside [0, 1] (or [0, 100]%).
    """

    CHANNEL_NAMES = {
        0: "cloud_base",
        1: "wind_x",
        2: "wind_y",
        3: "pressure",
        4: "temperature",
        5: "humidity",
        6: "dewpoint",
    }

    def __init__(self, target_channels, bounds_lo=None, bounds_hi=None, reduction="mean"):
        super().__init__()
        self.target_channels = tuple(int(c) for c in target_channels)
        self.reduction = reduction
        self.idx_cloud = self.target_channels.index(0) if 0 in self.target_channels else None
        self.idx_temp = self.target_channels.index(4) if 4 in self.target_channels else None
        self.idx_rh = self.target_channels.index(5) if 5 in self.target_channels else None
        self.idx_dew = self.target_channels.index(6) if 6 in self.target_channels else None

        if bounds_lo is not None and bounds_hi is not None:
            self.register_buffer("bounds_lo", torch.as_tensor(bounds_lo, dtype=torch.float32))
            self.register_buffer("bounds_hi", torch.as_tensor(bounds_hi, dtype=torch.float32))
        else:
            self.bounds_lo = None
            self.bounds_hi = None

    def forward(self, pred: torch.Tensor, node_mask: torch.Tensor | None = None) -> torch.Tensor:
        """pred: (B, N, H, num_targets) in scaled [0, 1] space.
        node_mask: (B, N) bool.
        """
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        valid_mask = node_mask.float().unsqueeze(-1) if node_mask is not None else None

        # 1. Cloud base height >= 0
        if self.idx_cloud is not None:
            cloud = pred[..., self.idx_cloud]
            cloud_viol = F.relu(-cloud).pow(2)
            if valid_mask is not None:
                cloud_viol = cloud_viol * valid_mask
                loss = loss + cloud_viol.sum() / valid_mask.sum().clamp(min=1)
            else:
                loss = loss + cloud_viol.mean()

        # 2. Relative humidity in [0, 1]
        if self.idx_rh is not None:
            rh = pred[..., self.idx_rh]
            rh_viol = (F.relu(-rh) + F.relu(rh - 1.0)).pow(2)
            if valid_mask is not None:
                rh_viol = rh_viol * valid_mask
                loss = loss + rh_viol.sum() / valid_mask.sum().clamp(min=1)
            else:
                loss = loss + rh_viol.mean()

        # 3. Thermodynamic Dew Point Law: T_dew <= T
        if self.idx_temp is not None and self.idx_dew is not None:
            t = pred[..., self.idx_temp]
            td = pred[..., self.idx_dew]
            if self.bounds_lo is not None and self.bounds_hi is not None:
                span_t = self.bounds_hi[4] - self.bounds_lo[4]
                t_phys = t * span_t + self.bounds_lo[4]
                span_td = self.bounds_hi[6] - self.bounds_lo[6]
                td_phys = td * span_td + self.bounds_lo[6]
                dew_viol = F.relu(td_phys - t_phys).pow(2)
            else:
                dew_viol = F.relu(td - t).pow(2)

            if valid_mask is not None:
                dew_viol = dew_viol * valid_mask
                loss = loss + dew_viol.sum() / valid_mask.sum().clamp(min=1)
            else:
                loss = loss + dew_viol.mean()

        return loss


def per_factor_horizon_metrics(pred, target, scaler, channels, node_mask=None,
                               horizons=None) -> list[dict]:
    """Breakdown MAE / RMSE and physical consistency metrics per variable and horizon."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError(f"expected matching (B, N, H, C) arrays, got {pred.shape}")

    num_horizons = pred.shape[2]
    if horizons is None:
        horizons = list(range(1, num_horizons + 1))

    if node_mask is not None:
        node_mask = np.asarray(node_mask, dtype=bool)
        pred, target = pred[node_mask], target[node_mask]
    else:
        pred = pred.reshape(-1, pred.shape[2], pred.shape[3])
        target = target.reshape(-1, target.shape[2], target.shape[3])

    scaler_fitted = scaler is not None and getattr(scaler, "fitted", False)
    factor_names = {
        0: ("cloud_base", "m"),
        1: ("wind_x", "m/s"),
        2: ("wind_y", "m/s"),
        3: ("pressure", "hPa"),
        4: ("temperature", "°C"),
        5: ("humidity", "%"),
        6: ("dewpoint", "°C"),
    }

    results = []
    for h_idx, horizon in enumerate(horizons):
        if scaler_fitted:
            pred_h = scaler.inverse_subset(pred[:, h_idx, :], channels)
            target_h = scaler.inverse_subset(target[:, h_idx, :], channels)
        else:
            pred_h, target_h = pred[:, h_idx, :], target[:, h_idx, :]

        row: dict = {"horizon": int(horizon), "factors": {}}
        for c_idx, ch in enumerate(channels):
            name, unit = factor_names.get(int(ch), (f"channel_{ch}", "unit"))
            err = pred_h[:, c_idx] - target_h[:, c_idx]
            row["factors"][name] = {
                "channel": int(ch),
                "mae": float(np.abs(err).mean()),
                "rmse": float(np.sqrt((err ** 2).mean())),
                "unit": unit,
            }

        # Thermodynamic violation rate (if both T and T_dew present)
        if 4 in channels and 6 in channels:
            idx_t = list(channels).index(4)
            idx_td = list(channels).index(6)
            viol = np.maximum(0.0, pred_h[:, idx_td] - pred_h[:, idx_t])
            row["thermo_violation_rate"] = float((viol > 0.05).mean())
            row["thermo_violation_max_degC"] = float(viol.max())
            row["thermo_violation_mean_degC"] = float(viol.mean())

        results.append(row)
    return results


__all__ = [
    "CompoundCSILoss",
    "FOCAL_DEFAULTS",
    "FocalLoss",
    "SoftCSILoss",
    "ThermodynamicConsistencyLoss",
    "best_macro_threshold",
    "best_threshold",
    "channel_group_rmse",
    "classification_report",
    "csi",
    "horizon_metrics",
    "majority_f1_macro",
    "per_factor_horizon_metrics",
]
