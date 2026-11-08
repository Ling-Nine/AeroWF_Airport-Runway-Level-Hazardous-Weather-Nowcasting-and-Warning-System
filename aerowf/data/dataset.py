"""Torch Dataset emitting the dict batch format ``UnifiedTrainer._parse_batch`` accepts.

The dict form is used deliberately. The tuple forms are lossy: the length-5
tuple is bound as ``(X, labels, idx, exo_cat, exo_cont)`` so a node mask passed
there would be silently reinterpreted as ``idx``, and there is no length-4 form
at all. Only the dict form carries ``runway_mask`` + both exogenous dicts
unambiguously.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

from .batching import N_MAX, node_mask, pad_runways
from .labels import build as build_labels
from .schema import EXO_CONTINUOUS, WindowSplit


class AeroWFDataset(torch.utils.data.Dataset):
    """One airport split, optionally scaled, padded and label-mapped.

    Scaling happens once up front on the whole split rather than per item, so a
    long training run does not redo the arithmetic for every epoch.
    """

    def __init__(
        self,
        split: WindowSplit,
        airport: str,
        scaler=None,
        n_max: int = N_MAX,
        label_mode: str = "binary",
        exo_categorical_keys: Iterable[str] = (),
        exo_continuous_names: Iterable[str] = (),
        scale: bool = True,
    ) -> None:
        self.airport = airport
        self.n_max = n_max

        runway = split.runway
        if scale:
            if scaler is None:
                raise ValueError("scale=True requires a fitted scaler")
            runway = scaler.transform(runway)
        self.runway = runway

        self.runway_mask = node_mask(runway.shape[1], n_max)

        wanted_cat = tuple(exo_categorical_keys)
        self.exo_categorical = {
            key: split.exo_categorical[key]
            for key in wanted_cat
            if key in split.exo_categorical
        }
        missing = [key for key in wanted_cat if key not in split.exo_categorical]
        if missing:
            raise KeyError(f"{airport}: exo categorical keys absent from data: {missing}")

        wanted_cont = tuple(exo_continuous_names)
        self.exo_continuous = {
            name: split.exo_continuous[:, index]
            for index, name in enumerate(EXO_CONTINUOUS)
            if name in wanted_cont
        }
        unknown_cont = [name for name in wanted_cont if name not in EXO_CONTINUOUS]
        if unknown_cont:
            raise KeyError(f"{airport}: unknown exo continuous names: {unknown_cont}")

        self.label_key, self.labels = build_labels(split.weather_label, label_mode)
        self.timestamps = split.timestamps

    def __len__(self) -> int:
        return self.runway.shape[0]

    def __getitem__(self, index: int) -> dict:
        x = pad_runways(self.runway[index], self.n_max)

        batch: dict = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "runway_mask": torch.from_numpy(self.runway_mask),
            self.label_key: int(self.labels[index]),
            "airport": self.airport,
            "timestamp": str(self.timestamps[index]),
        }

        if self.exo_categorical:
            batch["exo_categorical"] = {
                key: int(values[index]) for key, values in self.exo_categorical.items()
            }
        if self.exo_continuous:
            # np.float32, not float: torch's default_collate promotes plain Python
            # floats to float64, which then collides with the float32 model weights.
            batch["exo_continuous"] = {
                name: np.float32(values[index])
                for name, values in self.exo_continuous.items()
            }
        return batch


__all__ = ["AeroWFDataset"]
