"""评估指标。

刻意把 CSI 和 FAR 放在同一个模块里，因为竞赛与业务都要求**成对报告**：

    CSI = Hits / (Hits + FalseAlarm + Miss)

CSI 忽略真负例，**可以靠"多报警"刷高**。单独报 CSI 是不可信的，
必须同时报 FAR（误报率）与正常类召回。本模块的 `classification_report`
默认把这几项一起算出来，避免只挑对自己有利的那一个。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """行 = 真值，列 = 预测。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """逐类的 precision / recall / f1 / support。"""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    support = cm.sum(axis=1).astype(float)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def csi_for_class(cm: np.ndarray, cls: int) -> float:
    """某个类的 CSI（临界成功指数）。"""
    tp = cm[cls, cls]
    fp = cm[:, cls].sum() - tp
    fn = cm[cls, :].sum() - tp
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else float("nan")


def far_for_class(cm: np.ndarray, cls: int) -> float:
    """某个类的 FAR（误报率）= 误报 / (命中 + 误报)。"""
    tp = cm[cls, cls]
    fp = cm[:, cls].sum() - tp
    return float(fp / (tp + fp)) if (tp + fp) > 0 else float("nan")


def pod_for_class(cm: np.ndarray, cls: int) -> float:
    """某个类的 POD（命中率 / 召回）= 命中 / (命中 + 漏报)。"""
    tp = cm[cls, cls]
    fn = cm[cls, :].sum() - tp
    return float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """置信度校准误差（top-1 口径）。

    Args:
        probs: (N, C) 每类概率
        y_true: (N,) 真实类别
    """
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true).ravel()
    if probs.ndim != 2 or probs.shape[0] != y_true.size or y_true.size == 0:
        return float("nan")

    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / y_true.size) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probs: Optional[np.ndarray] = None,
    num_classes: int = 3,
    class_names: Optional[Sequence[str]] = None,
    danger_class: int = 2,
) -> Dict[str, Any]:
    """完整的分类报告：准确率、宏 F1、逐类 PRF、CSI/FAR/POD、可选的 ECE。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    names = list(class_names) if class_names else [str(i) for i in range(num_classes)]

    cm = confusion_matrix(y_true, y_pred, num_classes)
    prf = per_class_prf(cm)

    report: Dict[str, Any] = {
        "n": int(y_true.size),
        "accuracy": float((y_true == y_pred).mean()) if y_true.size else float("nan"),
        "f1_macro": float(np.nanmean(prf["f1"])) if y_true.size else float("nan"),
        "per_class": {
            names[i]: {
                "precision": float(prf["precision"][i]),
                "recall": float(prf["recall"][i]),
                "f1": float(prf["f1"][i]),
                "support": int(prf["support"][i]),
                "csi": csi_for_class(cm, i),
                "far": far_for_class(cm, i),
                "pod": pod_for_class(cm, i),
            }
            for i in range(num_classes)
        },
        "danger_csi": csi_for_class(cm, danger_class),
        "danger_far": far_for_class(cm, danger_class),
        "normal_recall": float(prf["recall"][0]),
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }
    if probs is not None:
        report["ece"] = expected_calibration_error(probs, y_true)
    return report


def format_report(report: Dict[str, Any]) -> str:
    """把报告渲染成一段可读文本。"""
    lines = [
        f"样本数 {report['n']}  准确率 {report['accuracy']:.4f}  宏F1 {report['f1_macro']:.4f}",
        f"{'类别':<8}{'精确率':>10}{'召回率':>10}{'F1':>10}{'CSI':>10}{'FAR':>10}{'样本':>8}",
    ]
    for name, m in report["per_class"].items():
        lines.append(
            f"{name:<8}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}"
            f"{m['csi']:>10.4f}{m['far']:>10.4f}{m['support']:>8}"
        )
    if "ece" in report:
        lines.append(f"ECE（校准误差） {report['ece']:.4f}")
    lines.append(
        f"⚠️ CSI 可与 FAR 一同报告才有意义：危险类 CSI={report['danger_csi']:.4f}，"
        f"FAR={report['danger_far']:.4f}，正常类召回={report['normal_recall']:.4f}"
    )
    return "\n".join(lines)
