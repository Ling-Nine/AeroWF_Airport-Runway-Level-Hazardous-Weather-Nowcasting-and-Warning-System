"""Reader for the published AeroWF dataset.

Layout quirk worth knowing: the released artifacts are one ``<AIRPORT>_train.npy``
per airport, but a single file holds *all three* splits under ``{split}_*`` keys
(``train_runway`` / ``val_runway`` / ``test_runway``, ...). The split is in the
dict, not in the filename.

Runway values are raw physical units. The dataset README states the artifacts
preserve the variables "before runtime Min-Max scaling", so normalisation is the
caller's job -- see :mod:`aerowf.data.scaling`.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np

SPLITS = ("train", "val", "test")

#: The 11 runway channels, in the order they appear on the last axis.
RUNWAY_FEATURES = (
    "cloud_base",
    "wind_x",
    "wind_y",
    "pressure",
    "temperature",
    "humidity",
    "dewpoint",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
)

#: Channels holding raw physical quantities -- these are the ones Min-Max scaling
#: should touch. Channels 7..10 are already bounded cyclical encodings.
PHYSICAL_CHANNELS = (0, 1, 2, 3, 4, 5, 6)
CYCLICAL_CHANNELS = (7, 8, 9, 10)

#: ``{split}_exo_continuous`` columns, in order.
EXO_CONTINUOUS = ("visibility", "cloud_height", "gust_speed")

#: Keys of the ``{split}_exo_categorical`` dict.
EXO_CATEGORICAL = ("weather_code_id", "sky_condition", "has_gust", "is_cavok")

#: ``wind_x`` / ``wind_y`` -- the forecasting target.
WIND_CHANNELS = (1, 2)

#: ``weather_code_id`` of calm weather in ``global_weather_config.json``.
GOOD_WEATHER_ID = 2

#: Size of the weather vocabulary in ``global_weather_config.json``.
NUM_WEATHER_CLASSES = 21

_AIRPORT_RE = re.compile(r"^([A-Z]{4})_")


@dataclass
class WindowSplit:
    """One split of one airport."""

    runway: np.ndarray                  # (N, R, T, C) float32, raw physical units
    exo_categorical: dict[str, np.ndarray]  # name -> (N,) int64
    exo_continuous: np.ndarray          # (N, 3) float32, already standardised
    weather_label: np.ndarray           # (N,) int64, ids into global_weather_config
    timestamps: np.ndarray              # (N,) datetime64[ns], window start times

    def __len__(self) -> int:
        return self.runway.shape[0]


@dataclass
class AirportData:
    """Everything in one published airport file."""

    airport: str
    num_runways: int
    window_size: int
    stride: int
    num_sky_classes: int
    num_weather_classes: int
    graph_structure: dict = field(repr=False)
    exo_scaler: dict = field(repr=False)
    splits: dict[str, WindowSplit] = field(repr=False)

    def split(self, name: str) -> WindowSplit:
        if name not in self.splits:
            raise KeyError(f"{self.airport} has no '{name}' split (have {sorted(self.splits)})")
        return self.splits[name]


def airport_of(path: str) -> str:
    """``.../ZBAD_train.npy`` -> ``ZBAD``."""
    match = _AIRPORT_RE.match(os.path.basename(path))
    if not match:
        raise ValueError(f"cannot infer airport code from filename: {os.path.basename(path)!r}")
    return match.group(1)


_NUMPY2_SUBMODULES = (
    "multiarray", "umath", "numeric", "_multiarray_umath", "numerictypes",
    "fromnumeric", "shape_base", "function_base", "arrayprint", "_asarray",
    "_type_aliases", "_dtype", "_dtype_ctypes", "_exceptions", "_methods",
)


def enable_numpy2_pickle_compat() -> bool:
    """Let NumPy 1.x unpickle the published NumPy 2.x artifacts.

    The released files were written with NumPy 2, so their pickles reference
    ``numpy._core``; under NumPy 1.x that path does not exist and
    ``np.load(..., allow_pickle=True)`` dies with ``ModuleNotFoundError:
    numpy._core``. Pointing the 2.x module paths at the 1.x ones is sufficient
    for the plain-array payloads these files hold.

    This matters because the CUDA-capable interpreter on this machine is the
    Python 3.8 / NumPy 1.x one, while the Python 3.13 one has NumPy 2 but a
    CPU-only torch.

    Returns True if a shim was installed.
    """
    if not np.__version__.startswith("1."):
        return False
    try:
        import numpy.core as core
    except ImportError:
        return False

    sys.modules.setdefault("numpy._core", core)
    for name in _NUMPY2_SUBMODULES:
        if f"numpy._core.{name}" in sys.modules:
            continue
        try:
            sys.modules[f"numpy._core.{name}"] = importlib.import_module(f"numpy.core.{name}")
        except ImportError:
            continue
    return True


def load_airport(path: str, airport: str | None = None) -> AirportData:
    """Load one published ``.npy`` into an :class:`AirportData`."""
    enable_numpy2_pickle_compat()
    blob = np.load(path, allow_pickle=True).item()
    if not isinstance(blob, dict):
        raise TypeError(f"{path} did not hold a dict (got {type(blob).__name__})")

    airport = airport or airport_of(path)

    splits: dict[str, WindowSplit] = {}
    for name in SPLITS:
        runway = blob.get(f"{name}_runway")
        if runway is None:
            continue
        label = blob.get(f"{name}_weather_label")
        if label is None:
            raise KeyError(f"{path} is missing '{name}_weather_label'")
        splits[name] = WindowSplit(
            runway=np.ascontiguousarray(runway, dtype=np.float32),
            exo_categorical={
                key: np.asarray(blob[f"{name}_exo_categorical"][key], dtype=np.int64)
                for key in EXO_CATEGORICAL
                if key in blob.get(f"{name}_exo_categorical", {})
            },
            exo_continuous=np.asarray(blob[f"{name}_exo_continuous"], dtype=np.float32),
            weather_label=np.asarray(label, dtype=np.int64),
            timestamps=np.asarray(blob[f"{name}_timestamps"]),
        )

    if not splits:
        raise KeyError(f"{path} contained no recognised splits")

    runway_shape = next(iter(splits.values())).runway.shape
    return AirportData(
        airport=airport,
        num_runways=int(blob.get("num_runways", runway_shape[1])),
        window_size=int(blob.get("window_size", runway_shape[2])),
        stride=int(blob.get("stride", 0)),
        num_sky_classes=int(blob.get("num_sky_classes", 0)),
        num_weather_classes=int(blob.get("num_weather_classes", NUM_WEATHER_CLASSES)),
        graph_structure=blob.get("graph_structure", {}),
        exo_scaler=blob.get("exo_scaler", {}),
        splits=splits,
    )


def load_weather_vocab(path: str) -> dict[str, int]:
    """Load ``global_weather_config.json`` -> the ``<CODE>`` -> id mapping."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)["global_weather_map"]


def discover(data_dir: str, airports: list[str] | None = None) -> list[str]:
    """Return the published ``*_train.npy`` paths under *data_dir*.

    Accepts either a flat directory of airport files or a HuggingFace snapshot
    tree (``snapshots/<sha>/processed/``), picking the first layout that yields
    at least one file.
    """
    candidates = [
        data_dir,
        os.path.join(data_dir, "processed"),
    ]
    snapshots = os.path.join(data_dir, "snapshots")
    if os.path.isdir(snapshots):
        for sha in sorted(os.listdir(snapshots)):
            candidates.append(os.path.join(snapshots, sha, "processed"))

    for directory in candidates:
        if not os.path.isdir(directory):
            continue
        found = sorted(
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith("_train.npy")
        )
        if not found:
            continue
        if airports:
            available = {airport_of(path) for path in found}
            wanted = {code.upper() for code in airports}
            unknown = sorted(wanted - available)
            if unknown:
                # Naming the filter is the whole point: otherwise this looks like
                # a missing-file error even though the directory is full of files.
                raise FileNotFoundError(
                    f"airport(s) {unknown} not found in {directory!r}; "
                    f"available there: {sorted(available)}"
                )
            found = [path for path in found if airport_of(path) in wanted]
        return found

    raise FileNotFoundError(
        f"no '*_train.npy' found under {data_dir!r} "
        f"(looked in the directory itself, 'processed/', and 'snapshots/*/processed/')"
    )
