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
    RunwayWind,
    decompose_runways,
    decompose_wind,
    headings_for_icao,
    runway_headings,
    runway_wind_series,
    wind_vector_to_dir,
)
from .schema import Window, WindowBatch
from .source import (
    LiveStreamSource,
    NpyWindowSource,
    Observation,
    WindowSource,
    compute_window_risk,
    observations_from_window,
    pad_runways,
)

__all__ = [
    "Window",
    "WindowBatch",
    "WindowSource",
    "NpyWindowSource",
    "LiveStreamSource",
    "Observation",
    "pad_runways",
    "compute_window_risk",
    "observations_from_window",
    "ChannelMinMax",
    "ExoScaler",
    "fit_from_source",
    "RiskThresholds",
    "RiskDecision",
    "label_from_metar",
    "label_distribution",
    "cohen_kappa",
    "RunwayHeading",
    "RunwayWind",
    "runway_headings",
    "headings_for_icao",
    "decompose_wind",
    "decompose_runways",
    "runway_wind_series",
    "wind_vector_to_dir",
]
