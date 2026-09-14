"""任务头。

三个下游任务共用同一条编码主干（`AeroWF.encode`），只替换头部：

    RiskHead        跑道级风险分级（正常 / 受限 / 危险）—— 系统主任务
    ForecastHead    跑道级风场临近预报（T+1..T+h）
    ImputationHead  传感器缺失插补（整通道 / 随机）

头部被刻意设计得很轻——模型的容量在双流编码器与层次聚合器里，
头部越简单，越能把性能差异归因到表征质量上。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RiskHead(nn.Module):
    """风险分级头：融合表征 -> 每个风险等级一个 logit。"""

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, in_dim) -> logits: (B, num_classes)"""
        return self.net(features)


class ForecastHead(nn.Module):
    """临近预报头：融合表征 -> 未来 h 步的若干通道。"""

    def __init__(self, in_dim: int, horizon: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, horizon * out_channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, in_dim) -> (B, horizon, out_channels)"""
        B = features.shape[0]
        out = self.net(features)
        return out.view(B, self.horizon, self.out_channels)


class ImputationHead(nn.Module):
    """插补头：融合表征 -> 重建整条跑道序列。"""

    def __init__(self, in_dim: int, out_len: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.out_len = out_len
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, out_len * out_channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, in_dim) -> (B, out_len, out_channels)"""
        B = features.shape[0]
        out = self.net(features)
        return out.view(B, self.out_len, self.out_channels)
