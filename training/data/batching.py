"""Pad variable-cardinality runway sets to a fixed ``N_max`` with a validity mask.

Airports carry 2-4 runways (ZBAA 3, ZBAD 4, ZSPD 4, ZSSS 2), so batches that mix
airports need a common node count. Padding positions are marked ``False`` in the
mask; the model's hierarchical aggregator excludes them from both numerator and
denominator (``sum(f * mask) / mask.sum().clamp(min=1)``).
"""

from __future__ import annotations

import numpy as np

#: Widest airport in the released data.
N_MAX = 4


def pad_runways(runway: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    """``(..., N, T, C)`` -> ``(..., n_max, T, C)``, zero-filling missing runways."""
    n = runway.shape[-3]
    if n > n_max:
        raise ValueError(f"sample has {n} runways, which exceeds N_max={n_max}")
    if n == n_max:
        return runway
    pad_shape = runway.shape[:-3] + (n_max - n,) + runway.shape[-2:]
    padding = np.zeros(pad_shape, dtype=runway.dtype)
    return np.concatenate([runway, padding], axis=-3)


def node_mask(num_runways: int, n_max: int = N_MAX) -> np.ndarray:
    """``(n_max,)`` bool mask, ``True`` for real runways."""
    if num_runways > n_max:
        raise ValueError(f"num_runways={num_runways} exceeds N_max={n_max}")
    mask = np.zeros(n_max, dtype=bool)
    mask[:num_runways] = True
    return mask


__all__ = ["N_MAX", "pad_runways", "node_mask"]
