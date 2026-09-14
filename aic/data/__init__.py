"""数据层：数据契约、数据源接口、预处理、标签与跑道几何。"""

from .preprocess import ChannelMinMax, ExoScaler, fit_from_source
from .risk_labels import (
    RiskDecision,
    RiskThresholds,
    cohen_kappa,
    label_distribution,
    label_from_metar,
)
from .runway_heading import (
    RunwayHeading,
    decompose_wind,
    runway_headings,
    wind_vector_to_dir,
)
from .schema import Window, WindowBatch
from .source import LiveStreamSource, NpyWindowSource, WindowSource

__all__ = [
    "Window",
    "WindowBatch",
    "WindowSource",
    "NpyWindowSource",
    "LiveStreamSource",
    "ChannelMinMax",
    "ExoScaler",
    "fit_from_source",
    "RiskThresholds",
    "RiskDecision",
    "label_from_metar",
    "label_distribution",
    "cohen_kappa",
    "RunwayHeading",
    "runway_headings",
    "decompose_wind",
    "wind_vector_to_dir",
]
