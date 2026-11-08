"""
TimeXer Cross-Attention Module for Endogenous-Exogenous Interaction

Reference:
- NeurIPS 2024: TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables (Wang et al., Tsinghua)
- GitHub: https://github.com/thuml/TimeXer

Concept:
In meteorology and aerodrome forecasting, exogenous variables (METAR reports: weather codes, cloud ceiling,
visibility, gusts) provide critical macroscopic atmospheric context. Rather than adding exogenous variables directly
to sensor measurements (which corrupts reconstruction in pre-training) or only concatenating at the final linear layer
(which starves the temporal representation of context), TimeXer employs Cross-Attention:
- Queries (Q): Endogenous temporal tokens from the runway sensors H_endo
- Keys (K) & Values (V): Global exogenous prompt tokens from METAR reports H_exo
- Gated Residual Output:
    H_mod = H_endo + gamma * MultiHeadAttention(Q=H_endo, K=H_exo, V=H_exo)
    H_out = H_mod + gamma * FFN(H_mod)
where gamma is initialized to 0.0, guaranteeing strict mathematical identity baseline at step 0.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeXerCrossAttention(nn.Module):
    """
    TimeXer-style Cross-Attention module for cross-modal exogenous modulation.

    Args:
        d_model: Dimension of the endogenous temporal representation (rep_size)
        exo_dim: Dimension of exogenous tokens (embed_dim from ExogenousEncoder)
        num_heads: Number of attention heads (default 4)
        dropout: Dropout rate (default 0.1)
        init_gamma: Initial value for residual gate (default 0.0 for step-0 equivalence)
    """

    def __init__(self, d_model: int, exo_dim: int, num_heads: int = 4,
                 dropout: float = 0.1, init_gamma: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.exo_dim = exo_dim
        self.num_heads = num_heads

        # Multi-head Cross-Attention: Q has dimension d_model, K and V have dimension exo_dim
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            kdim=exo_dim,
            vdim=exo_dim,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Feedforward sub-layer (TimeXer architecture)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm_ffn = nn.LayerNorm(d_model)

        # Learnable gating parameter gamma, initialized to 0.0 so at step 0 it is an exact identity mapping
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

    def forward(self, h_endo: torch.Tensor, h_exo: torch.Tensor, N: int = 1) -> torch.Tensor:
        """
        Forward pass of TimeXer cross-attention.

        Args:
            h_endo: Endogenous temporal features from encoder_T,
                    shape (B * N, d_model, T) or (B * N, T, d_model)
            h_exo: Exogenous tokens from ExogenousEncoder, shape (B, M, exo_dim)
            N: Number of runways per airport (batch expansion factor)

        Returns:
            Modulated endogenous features with same shape as h_endo.
        """
        is_channel_first = (h_endo.dim() == 3 and h_endo.shape[1] == self.d_model and h_endo.shape[2] != self.d_model)
        if is_channel_first:
            # (B * N, d_model, T) -> (B * N, T, d_model)
            x_endo = h_endo.permute(0, 2, 1)
        else:
            x_endo = h_endo

        BN, T_len, D = x_endo.shape
        B = BN // N if N > 0 else BN

        # Expand h_exo from (B, M, exo_dim) to (B * N, M, exo_dim) to match runway batch
        if N > 1:
            x_exo = h_exo.unsqueeze(1).expand(-1, N, -1, -1).reshape(BN, -1, self.exo_dim)
        else:
            x_exo = h_exo

        # Cross-Attention: Q from endogenous time steps, K, V from exogenous tokens
        attn_out, _ = self.cross_attn(query=x_endo, key=x_exo, value=x_exo)

        # Gated residual connection: when gamma=0, exactly equals x_endo without distortion
        x_mod = x_endo + self.gamma * self.norm(self.dropout(attn_out))
        x_out = x_mod + self.gamma * self.norm_ffn(self.ffn(x_mod))

        if is_channel_first:
            x_out = x_out.permute(0, 2, 1)

        return x_out
