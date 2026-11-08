"""Label construction.

The published data ships a 21-class weather label. The paper describes a
three-way Normal/Restricted/Dangerous target, but the released subset cannot
support it: only 5 of the 21 classes ever occur, and none of them is hazardous
(no thunderstorm, squall, heavy rain or snow). See ``docs``/memory for the full
distribution.

We therefore follow the upstream code's own convention -- it reads ``label_2``
before ``label_21`` -- and emit a **binary** target:

    0  good weather   (``<GOOD_WX>``)
    1  adverse weather (everything else: BR / RA / HZ / FG)

``label_21`` remains available for experiments via ``label_mode="weather"``.
"""

from __future__ import annotations

import numpy as np

from .schema import GOOD_WEATHER_ID

LABEL_MODES = ("binary", "weather")

ADVERSE_LABEL = 1
GOOD_LABEL = 0


def to_binary(weather_label: np.ndarray, good_id: int = GOOD_WEATHER_ID) -> np.ndarray:
    """``(N,)`` 21-class ids -> ``(N,)`` {0 good, 1 adverse}."""
    return (np.asarray(weather_label) != good_id).astype(np.int64)


def build(weather_label: np.ndarray, mode: str = "binary") -> tuple[str, np.ndarray]:
    """Return ``(batch_key, labels)`` for the requested mode.

    The batch key matters: ``UnifiedTrainer._parse_batch`` prefers ``label_2``
    when both are present, so exactly one of the two may be emitted.
    """
    if mode == "binary":
        return "label_2", to_binary(weather_label)
    if mode == "weather":
        return "label_21", np.asarray(weather_label, dtype=np.int64)
    raise ValueError(f"unknown label_mode {mode!r}; expected one of {LABEL_MODES}")


def class_counts(labels: np.ndarray, vocab: dict[str, int] | None = None) -> dict:
    """Histogram for logging, with class names when a vocab is supplied."""
    ids, counts = np.unique(np.asarray(labels), return_counts=True)
    inverse = {} if vocab is None else {v: k for k, v in vocab.items()}
    return {
        inverse.get(int(i), int(i)): int(c)
        for i, c in zip(ids, counts)
    }


__all__ = ["LABEL_MODES", "ADVERSE_LABEL", "GOOD_LABEL", "to_binary", "build", "class_counts"]
