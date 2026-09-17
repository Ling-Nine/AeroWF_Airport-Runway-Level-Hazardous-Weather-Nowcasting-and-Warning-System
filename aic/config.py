"""AeroWF 系统配置。

默认值取自论文代码 `utils/args.py`，与论文 §5.2 描述基本一致
（论文写 d_model=256，代码默认 emb_size=128，此处以代码为准）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


# 跑道特征顺序，见数据集 README「Runway features」表
RUNWAY_FEATURES: List[str] = [
    "cloud_base", "wind_x", "wind_y", "pressure", "temperature",
    "humidity", "dewpoint", "hour_sin", "hour_cos", "month_sin", "month_cos",
]

# 风矢量的列下标。由 RUNWAY_FEATURES 推导而非写死数字，
# 保证特征表一旦调整，所有消费方自动跟着走。
WIND_X_COL: int = RUNWAY_FEATURES.index("wind_x")
WIND_Y_COL: int = RUNWAY_FEATURES.index("wind_y")

# METAR 连续量顺序，见数据集 README「Exogenous features」表
EXO_CONTINUOUS: List[str] = ["visibility", "cloud_height", "gust_speed"]

# 风险等级
RISK_LEVELS: List[str] = ["正常", "受限", "危险"]
RISK_NORMAL, RISK_RESTRICTED, RISK_DANGER = 0, 1, 2


@dataclass
class AeroWFConfig:
    """AeroWF 模型超参。"""

    # 数据形状
    input_channels: int = 11
    seq_len: int = 96          # 15 分钟 × 96 = 24 小时
    N_max: int = 4             # 最大跑道数（数据中为 2~4）

    # 编码器
    emb_size: int = 128
    rep_size: int = 256
    num_heads: int = 8
    dim_ff: int = 256
    dropout: float = 0.2
    encoder_num_heads: int = 4
    encoder_num_layers: int = 3
    encoder_dim_ff: int = 512
    frets_num_layers: int = 2
    kernel_size: int = 8

    # 层次聚合器
    gnn_hidden: int = 128

    # 融合
    fusion_type: str = "residual_add"   # concat | residual_add | weighted_add | gated

    # 任务头
    num_risk_classes: int = len(RISK_LEVELS)
    num_forecast_steps: int = 8         # T+1..T+8（现只用 T+1）

    exo_config: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> Dict[str, Any]:
        """用于 checkpoint 元信息比对，避免结构不匹配时才报错。"""
        keep = [
            "input_channels", "seq_len", "N_max", "emb_size", "rep_size",
            "num_heads", "dim_ff", "dropout", "encoder_num_heads",
            "encoder_num_layers", "encoder_dim_ff", "frets_num_layers",
            "kernel_size", "gnn_hidden", "fusion_type", "num_risk_classes",
        ]
        return {k: getattr(self, k) for k in keep}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig:
    """数据源配置。"""

    data_dir: str = "subset/finetune"
    split: str = "train"
    airports: List[str] = field(default_factory=lambda: ["ZBAA", "ZBAD", "ZSPD", "ZSSS"])
    N_max: int = 4
    max_samples_per_airport: int = 0     # 0 = 不限制
    normalize: bool = True
    bounds_path: str = ""                # 归一化 bounds 的落盘位置（供验证/测试集复用）


@dataclass
class SystemConfig:
    """系统运行配置。"""

    checkpoint: str = ""                 # 模型权重路径；为空则使用随机初始化（仅用于联调）
    device: str = "auto"                 # auto | cpu | cuda
    risk_threshold: float = 0.5          # 判定为危险的概率阈值
    warn_threshold: float = 0.3          # 判定为受限的概率阈值
    top_k_attribution: int = 3           # 归因面板展示几个触发变量
