"""论文架构模块（移植）。

本包内的模块**逐字移植**自 AeroWF 原作者开源代码
（https://github.com/MKC-Lab/AeroWF ，MIT License），仅调整文件组织，
未修改任何计算逻辑。移植范围限定为推理所需的架构组件：

    positional_encoding.py    <- models/AirFM/encoders/positional_encoding.py
    transformer_encoder.py    <- models/AirFM/encoders/transformer_encoder.py
    frets_encoder.py          <- models/AirFM/encoders/frets_encoder.py
    exogenous_encoder.py      <- models/AirFM/encoders/exogenous_encoder.py
    hierarchical.py           <- models/AirFM/HierarchicalGNN.py
    fusion.py                 <- models/AirFM/fusion/dual_stream_fusion.py

未移植的部分（训练器、物理距离、掩码重建、SoftDTW）不属于本系统推理链路。
"""

from .exogenous_encoder import ExogenousEncoder
from .frets_encoder import FreTSEncoder
from .fusion import AttentionFusion, DualStreamFusion
from .hierarchical import HierarchicalGNN, SimpleHierarchicalGNN
from .positional_encoding import LearnablePositionalEncoding, PositionalEncoding
from .transformer_encoder import LightweightTransformerEncoder, TransformerEncoder

__all__ = [
    "ExogenousEncoder",
    "FreTSEncoder",
    "DualStreamFusion",
    "AttentionFusion",
    "SimpleHierarchicalGNN",
    "HierarchicalGNN",
    "TransformerEncoder",
    "LightweightTransformerEncoder",
    "PositionalEncoding",
    "LearnablePositionalEncoding",
]
