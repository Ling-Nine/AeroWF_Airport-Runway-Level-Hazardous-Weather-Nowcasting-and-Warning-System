"""Past-window -> future-wind pairs for the runway wind forecast task.

The released windows are contiguous at a fixed 15-minute stride, so window ``i``
step ``k`` is exactly series position ``i + k``. The paper defines the horizon
relative to the **end** of the 24-hour input window (T+1 / T+4 / T+8 steps =
15 min / 1 h / 2 h), so the target for horizon ``H`` sits at series position
``i + 95 + H`` -- which is precisely **step 95 of window ``i + H``**.

That means no raw series is needed: the future is already inside a later window.
Samples whose target would fall past the end of their split are dropped, so the
forecast dataset is shorter than the input split by ``max(H)`` windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .batching import N_MAX, pad_runways
from .dataset import AeroWFDataset
from .loaders import (
    SAFE_EXO_CATEGORICAL,
    SAFE_EXO_CONTINUOUS,
    channel_variance,
    fit_scaler,
    infer_exo_vocab_sizes,
    infer_step_seconds,
    load_airports,
)
from .scaling import ChannelMinMax, channel_group
from .schema import PHYSICAL_CHANNELS, WIND_CHANNELS

#: Default horizons, in 15-minute steps beyond the input window (paper's T+1/T+4/T+8).
DEFAULT_HORIZONS = (1, 4, 8)

#: Physical units of the reported wind MAE/RMSE, per the dataset README.
WIND_UNIT = "m/s"


def _contiguous_prefix(split, limit: int | None):
    """Take the first ``limit`` windows of a split, keeping them adjacent.

    Forecast targets are defined by window *position*, so the retained windows
    must stay evenly spaced -- the shared ``_limit_split`` helper subsamples
    evenly across the timeline, which is right for classification (it surfaces
    rare weather) and wrong here.
    """
    if limit is None or limit >= len(split):
        return split
    return type(split)(
        runway=split.runway[:limit],
        exo_categorical={key: values[:limit] for key, values in split.exo_categorical.items()},
        exo_continuous=split.exo_continuous[:limit],
        weather_label=split.weather_label[:limit],
        timestamps=split.timestamps[:limit],
    )


class AeroWFForecastDataset(AeroWFDataset):
    """Input window ``i`` plus the wind at window ``i + H``'s last step, per horizon."""

    def __init__(self, *args, horizons=DEFAULT_HORIZONS, target_channels=WIND_CHANNELS,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.horizons = tuple(int(h) for h in horizons)
        if isinstance(target_channels, str):
            if target_channels == "all_physical":
                target_channels = PHYSICAL_CHANNELS
            elif target_channels == "wind":
                target_channels = WIND_CHANNELS
            else:
                target_channels = tuple(int(c.strip()) for c in target_channels.split(",") if c.strip())
        self.target_channels = tuple(int(c) for c in target_channels)
        if not self.horizons:
            raise ValueError("horizons must not be empty")
        # runway is (samples, runways, time, channels).
        self.window_length = self.runway.shape[2]
        if max(self.horizons) >= self.window_length:
            # 'step 95 of window i+H' is meaningless if the target step is past
            # the window's own extent.
            raise ValueError(
                f"max horizon {max(self.horizons)} must be < window length {self.window_length}"
            )

        # The whole target construction rests on window i+k being series position
        # i+k, which holds only while the windows advance by a constant step. A
        # non-contiguous split (e.g. a subsampled `--limit`) silently turns
        # 'T+1 (15 min)' into however far apart the retained windows happen to be,
        # so refuse rather than report a mislabelled horizon.
        steps = np.diff(self.timestamps.astype("datetime64[s]").astype("int64"))
        distinct = np.unique(steps) if len(steps) else np.array([], dtype=np.int64)
        if distinct.size > 1:
            raise ValueError(
                f"{self.airport}: forecast targets need evenly spaced windows, but the "
                f"timestamps advance by {distinct[:6].tolist()} seconds. Do not "
                f"subsample this split -- pass a contiguous slice instead."
            )
        self.step_seconds = int(distinct[0]) if distinct.size else None
        self.count = max(0, len(self.runway) - max(self.horizons))

    def __len__(self) -> int:
        return self.count

    def _target(self, index: int) -> np.ndarray:
        """``(R, H, len(target_channels))`` target, in the scaled space."""
        parts = [
            self.runway[index + horizon][:, -1, list(self.target_channels)]
            for horizon in self.horizons
        ]
        return np.stack(parts, axis=1)

    def __getitem__(self, index: int) -> dict:
        batch = super().__getitem__(index)
        target = pad_runways(self._target(index), self.n_max)
        batch['forecast_target'] = torch.from_numpy(np.ascontiguousarray(target))
        batch['horizon_steps'] = list(self.horizons)
        return batch


@dataclass
class ForecastLoaderBundle:
    train: DataLoader
    val: DataLoader | None
    test: DataLoader | None
    airports: list[str]
    horizons: tuple[int, ...]
    target_channels: tuple[int, ...]
    step_seconds: int | None
    scaler: ChannelMinMax
    n_max: int
    window_size: int
    num_channels: int
    exo_categorical_sizes: dict = field(default_factory=dict)
    exo_continuous_names: tuple[str, ...] = ()
    #: Kept for interface parity with LoaderBundle: the forecast task reports
    #: MAE/RMSE, not reconstruction MSE, so these are informational only.
    channel_variance: list[float] = field(default_factory=list)
    mse_floor: float | None = None
    sizes: dict[str, int] = field(default_factory=dict)


def build_forecast_loaders(
    data_dir: str,
    airports: list[str] | None = None,
    horizons=DEFAULT_HORIZONS,
    target_channels=WIND_CHANNELS,
    batch_size: int = 96,
    n_max: int = N_MAX,
    label_mode: str = "binary",
    exo_categorical_keys: tuple[str, ...] = SAFE_EXO_CATEGORICAL,
    exo_continuous_names: tuple[str, ...] = SAFE_EXO_CONTINUOUS,
    num_workers: int = 0,
    scale: bool = True,
    scale_channels: str = "physical",
    limit: int | None = None,
    train_fraction: float | None = None,
    seed: int = 1234,
    verbose: bool = True,
) -> ForecastLoaderBundle:
    if isinstance(target_channels, str):
        if target_channels == "all_physical":
            target_channels = PHYSICAL_CHANNELS
        elif target_channels == "wind":
            target_channels = WIND_CHANNELS
        else:
            target_channels = tuple(int(c.strip()) for c in target_channels.split(",") if c.strip())
    target_channels = tuple(int(c) for c in target_channels)

    loaded = load_airports(data_dir, airports)
    scaler = fit_scaler(loaded, channel_group(scale_channels)) if scale else ChannelMinMax()
    horizons = tuple(int(h) for h in horizons)
    step_seconds = infer_step_seconds(loaded)
    exo_sizes = infer_exo_vocab_sizes(loaded, tuple(exo_categorical_keys))
    variances = channel_variance(loaded, scaler, scale)

    if verbose:
        readable = ", ".join(
            f"T+{h} ({h * (step_seconds or 0) // 60} min)" for h in horizons
        )
        print(f"[forecast] horizons: {readable}")
        print(f"[forecast] target channels: {list(target_channels)} "
              f"(wind_x/wind_y, reported in {WIND_UNIT})")
        print(f"[forecast] samples dropped per split: {max(horizons)} (no target available)")

    generator = torch.Generator().manual_seed(seed)
    loaders: dict[str, DataLoader | None] = {}
    sizes: dict[str, int] = {}
    for split in ("train", "val", "test"):
        # Few-shot (paper Sec 5.5) shrinks only the target airport's training
        # split; val/test keep the full held-out data.
        split_limit = limit
        if split == "train" and train_fraction is not None:
            reference = min(
                len(airport.split("train")) for airport in loaded if "train" in airport.splits
            )
            split_limit = max(1, int(round(reference * train_fraction)))
            if verbose:
                print(f"[forecast] few-shot: train limited to {train_fraction:.0%} "
                      f"-> {split_limit} of {reference} windows per airport")
        datasets = []
        for airport in loaded:
            if split not in airport.splits:
                continue
            window_split = _contiguous_prefix(airport.split(split), split_limit)
            datasets.append(
                AeroWFForecastDataset(
                    split=window_split,
                    airport=airport.airport,
                    scaler=scaler,
                    n_max=n_max,
                    label_mode=label_mode,
                    exo_categorical_keys=tuple(exo_categorical_keys),
                    exo_continuous_names=tuple(exo_continuous_names),
                    scale=scale,
                    horizons=horizons,
                    target_channels=target_channels,
                )
            )
        if not datasets:
            loaders[split] = None
            continue
        combined = ConcatDataset(datasets)
        sizes[split] = len(combined)
        loaders[split] = DataLoader(
            combined,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            drop_last=False,
            generator=generator if split == "train" else None,
        )

    if verbose:
        print("[forecast] sizes: " + " ".join(f"{k}={v}" for k, v in sizes.items()))

    return ForecastLoaderBundle(
        train=loaders["train"],
        val=loaders["val"],
        test=loaders["test"],
        airports=[a.airport for a in loaded],
        horizons=horizons,
        target_channels=tuple(target_channels),
        step_seconds=step_seconds,
        scaler=scaler,
        n_max=n_max,
        window_size=loaded[0].window_size,
        num_channels=loaded[0].split("train").runway.shape[-1],
        exo_categorical_sizes=exo_sizes,
        exo_continuous_names=tuple(exo_continuous_names),
        channel_variance=variances,
        mse_floor=float(np.mean(variances)) if variances else None,
        sizes=sizes,
    )


__all__ = [
    "DEFAULT_HORIZONS",
    "WIND_UNIT",
    "AeroWFForecastDataset",
    "ForecastLoaderBundle",
    "build_forecast_loaders",
]
