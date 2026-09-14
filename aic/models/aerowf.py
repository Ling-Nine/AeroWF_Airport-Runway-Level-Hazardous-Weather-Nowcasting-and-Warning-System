"""AeroWF 主干：把论文的四个组件组装成可推理的模型。

组装方式严格对齐原论文代码 `UnifiedSeries2Vec.encode()`：

    x (B,N,T,C)
      -> 展平为 (B*N, C, T)
      -> 加 METAR 外生嵌入（宏观上下文注入）
      -> 时域 Transformer 编码流 / 频域 FreTS 编码流（并行）
      -> 全局平均池化 -> 每个跑道一个 rep_size 向量
      -> 结构自适应层次聚合器（掩码归一化聚合 + 上下文广播，双流共享权重）
      -> 机场级表示 rep_T / rep_F
      -> 门控/残差融合 -> 统一表征
      -> 任务头

与原实现的两点差异（均为工程性，不影响前向计算）：

1. **只保留推理链路**。原 `UnifiedSeries2Vec` 混装了掩码重建解码器、对比学习
   投影头、物理距离计算器等预训练组件；本系统不做预训练，故不装配。
2. **任务头可插拔**。原实现把分类器写死在 `__init__` 里，本实现把头部独立成
   `heads.py`，便于同一主干挂多个下游任务。

层次聚合器在时域流与频域流上**共享权重**（论文 §4.2.3），这一点已保留。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import AeroWFConfig
from .blocks import (
    DualStreamFusion,
    ExogenousEncoder,
    FreTSEncoder,
    SimpleHierarchicalGNN,
    TransformerEncoder,
)
from .heads import ForecastHead, ImputationHead, RiskHead


class AeroWF(nn.Module):
    """AeroWF 主干 + 可插拔任务头。"""

    def __init__(self, cfg: AeroWFConfig):
        super().__init__()
        self.cfg = cfg

        c = cfg.input_channels
        t = cfg.seq_len

        # ---- 双流编码器 ----
        self.encoder_T = TransformerEncoder(
            channel_size=c,
            emb_size=cfg.emb_size,
            rep_size=cfg.rep_size,
            num_heads=cfg.encoder_num_heads,
            num_layers=cfg.encoder_num_layers,
            dim_ff=cfg.encoder_dim_ff,
            dropout=cfg.dropout,
            kernel_size=cfg.kernel_size,
        )
        self.encoder_F = FreTSEncoder(
            channel_size=c,
            emb_size=cfg.emb_size,
            rep_size=cfg.rep_size,
            seq_len=t,
            num_layers=cfg.frets_num_layers,
            dropout=cfg.dropout,
            kernel_size=cfg.kernel_size,
        )

        self.gap_T = nn.AdaptiveAvgPool1d(1)
        self.gap_F = nn.AdaptiveAvgPool1d(1)

        # ---- 宏观上下文注入（METAR）----
        self.use_exogenous = bool(cfg.exo_config)
        if self.use_exogenous:
            self.exo_encoder = ExogenousEncoder(
                exo_config=cfg.exo_config,
                input_channels=c,
                seq_len=t,
                dropout=cfg.dropout,
            )

        # ---- 结构自适应层次聚合器 ----
        self.hierarchical = SimpleHierarchicalGNN(
            feature_dim=cfg.rep_size,
            hidden_dim=cfg.gnn_hidden,
            dropout=cfg.dropout,
            N_max=cfg.N_max,
        )

        # ---- 双流融合 ----
        self.fusion = DualStreamFusion(
            rep_size=cfg.rep_size,
            fusion_type=cfg.fusion_type,
            dropout=cfg.dropout,
            use_frequency=True,
        )

        # ---- 任务头 ----
        self.risk_head = RiskHead(self.fusion.output_dim, cfg.num_risk_classes, cfg.dropout)
        self.forecast_head = ForecastHead(
            self.fusion.output_dim, cfg.num_forecast_steps, out_channels=2, dropout=cfg.dropout
        )
        self.imputation_head = ImputationHead(
            self.fusion.output_dim, out_len=t, out_channels=c, dropout=cfg.dropout
        )

    # ------------------------------------------------------------------ 编码

    def encode(
        self,
        x: torch.Tensor,
        exo_categorical: Optional[Dict[str, torch.Tensor]] = None,
        exo_continuous: Optional[Dict[str, torch.Tensor]] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """双流编码。

        Args:
            x: (B, N, T, C) 跑道观测，已做通道标准化与 zero-padding
            exo_categorical: {变量名: (B,)} 类别型 METAR 变量
            exo_continuous: {变量名: (B,)} 连续型 METAR 变量
            node_mask: (B, N) bool，True = 真实跑道，False = 填充的虚拟跑道

        Returns:
            rep_T, rep_F: 各 (B, rep_size) 的机场级表示
        """
        if x.dim() != 4:
            raise ValueError(f"x 应为 (B, N, T, C)，实际 {tuple(x.shape)}")

        B, N, T, C = x.shape
        N = min(N, self.cfg.N_max)
        x_flat = x[:, :N, :, :].reshape(B * N, T, C).permute(0, 2, 1)  # (B*N, C, T)

        # 宏观上下文注入：METAR 嵌入按跑道广播后加性融合
        if self.use_exogenous and (exo_categorical is not None or exo_continuous is not None):
            exo_embed = self.exo_encoder(exo_categorical, exo_continuous)  # (B, C, T)
            if exo_embed is not None:
                exo_embed = exo_embed.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, C, T)
                x_flat = x_flat + exo_embed

        # 双流并行编码 + 时间维池化
        z_T = self.gap_T(self.encoder_T(x_flat)).squeeze(-1)   # (B*N, rep_size)
        z_F = self.gap_F(self.encoder_F(x_flat)).squeeze(-1)

        z_T_nodes = z_T.view(B, N, self.cfg.rep_size)
        z_F_nodes = z_F.view(B, N, self.cfg.rep_size)

        if node_mask is not None:
            node_mask = node_mask[:, :N]

        # 层次聚合：聚合器只返回机场级表示，其节点级输出本系统不用
        _, global_T = self.hierarchical(z_T_nodes, node_mask=node_mask)
        _, global_F = self.hierarchical(z_F_nodes, node_mask=node_mask)

        return global_T, global_F

    def fuse(self, rep_T: torch.Tensor, rep_F: torch.Tensor) -> torch.Tensor:
        """双流融合 -> 统一表征 (B, fusion.output_dim)。"""
        return self.fusion(rep_T, rep_F)

    # ------------------------------------------------------------------ 任务

    def forward(
        self,
        x: torch.Tensor,
        task: str = "risk",
        exo_categorical: Optional[Dict[str, torch.Tensor]] = None,
        exo_continuous: Optional[Dict[str, torch.Tensor]] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """统一前向入口。

        Args:
            task: "risk" | "forecast" | "impute" | "represent"
        """
        rep_T, rep_F = self.encode(x, exo_categorical, exo_continuous, node_mask)
        features = self.fuse(rep_T, rep_F)

        if task == "represent":
            return features
        if task == "risk":
            return self.risk_head(features)
        if task == "forecast":
            return self.forecast_head(features)
        if task == "impute":
            return self.imputation_head(features)
        raise ValueError(f"未知任务：{task}")

    # ------------------------------------------------------------ 存取

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        """保存权重，并写入结构指纹，便于加载时快速定位不匹配。"""
        payload = {
            "state_dict": self.state_dict(),
            "config": self.cfg.to_dict(),
            "fingerprint": self.cfg.fingerprint(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "AeroWF":
        """从权重文件重建模型（结构由文件内的 config 决定，无需外部传参）。"""
        payload = torch.load(path, map_location=map_location, weights_only=False)
        if "config" not in payload:
            raise ValueError(f"{path} 不是本系统保存的权重（缺少 config 字段）")
        cfg = AeroWFConfig(**{k: v for k, v in payload["config"].items()})
        model = cls(cfg)
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"权重与模型结构不匹配：missing={list(missing)} unexpected={list(unexpected)}"
            )
        model.eval()
        return model
