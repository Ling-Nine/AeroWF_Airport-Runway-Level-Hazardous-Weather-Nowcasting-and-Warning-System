"""Assemble train/val/test loaders over one or more airports.

The published files are read once, a single global Min-Max scaler is fitted on
the pooled training splits, and every split is wrapped in :class:`AeroWFDataset`.
The resulting loaders yield the dict batch format the trainer expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .batching import N_MAX
from .dataset import AeroWFDataset
from .scaling import ChannelMinMax, channel_group, describe
from .schema import PHYSICAL_CHANNELS, AirportData, discover, load_airport

#: Exogenous inputs that are neither the label in disguise nor dead constants.
#:
#: ``weather_code_id`` is dropped because it is *identical* to ``weather_label``
#: (verified), so feeding it would leak the target. ``sky_condition`` and
#: ``gust_speed`` are dropped because they are constant zero in the released
#: files -- zero information, and an embedding over them would just add noise.
SAFE_EXO_CATEGORICAL = ("has_gust", "is_cavok")
SAFE_EXO_CONTINUOUS = ("visibility", "cloud_height")


@dataclass
class LoaderBundle:
    """Loaders plus the facts needed to rebuild a model around them."""

    train: DataLoader
    val: DataLoader | None
    test: DataLoader | None
    airports: list[str]
    num_runways: dict[str, int]
    window_size: int
    num_channels: int
    n_max: int
    scaler: ChannelMinMax
    label_mode: str
    exo_categorical_keys: tuple[str, ...]
    exo_continuous_names: tuple[str, ...]
    exo_categorical_sizes: dict[str, int] = field(default_factory=dict)
    step_seconds: int | None = None
    sizes: dict[str, int] = field(default_factory=dict)
    #: Per-channel variance of the scaled training data, i.e. the MSE of
    #: predicting each channel's mean. Any reconstruction MSE has to be read
    #: against this floor to mean anything.
    channel_variance: list[float] = field(default_factory=list)
    mse_floor: float | None = None


def load_airports(
    data_dir: str,
    airports: list[str] | None = None,
) -> list[AirportData]:
    paths = discover(data_dir, airports)
    return [load_airport(path) for path in paths]


def fit_scaler(loaded: list[AirportData], channels: tuple[int, ...] | None = None) -> ChannelMinMax:
    """Fit one global channel scaler on the pooled train splits."""
    trains = [airport.split("train").runway for airport in loaded]
    return ChannelMinMax(channels=channels or channel_group("physical")).fit_many(trains)


def channel_variance(
    loaded: list[AirportData],
    scaler: ChannelMinMax | None,
    scale: bool,
) -> list[float]:
    """Per-channel variance of the training data as the model will see it."""
    total = None
    count = 0
    for airport in loaded:
        runway = airport.split("train").runway
        if scale and scaler is not None and scaler.fitted:
            runway = scaler.transform(runway)
        flat = runway.reshape(-1, runway.shape[-1]).astype(np.float64)
        total = flat.sum(0) if total is None else total + flat.sum(0)
        count += flat.shape[0]
    if total is None or count == 0:
        return []
    means = total / count
    sq_total = np.zeros_like(means)
    for airport in loaded:
        runway = airport.split("train").runway
        if scale and scaler is not None and scaler.fitted:
            runway = scaler.transform(runway)
        flat = runway.reshape(-1, runway.shape[-1]).astype(np.float64)
        sq_total += ((flat - means) ** 2).sum(0)
    return (sq_total / count).tolist()


def infer_exo_vocab_sizes(
    loaded: list[AirportData], keys: tuple[str, ...]
) -> dict[str, int]:
    """Smallest embedding table that covers the observed ids, per categorical key.

    Derived from the data rather than hard-coded, so a config can never disagree
    with the tensors it will actually be fed. A key present in no airport gets
    size 1 (a single embedding row, i.e. a bias -- harmless, and it keeps the
    model's ``use_exogenous`` path well-formed).
    """
    sizes: dict[str, int] = {}
    for key in keys:
        highest = -1
        for airport in loaded:
            for split in airport.splits.values():
                values = split.exo_categorical.get(key)
                if values is not None and len(values):
                    highest = max(highest, int(values.max()))
        sizes[key] = highest + 1
    return sizes


def infer_step_seconds(loaded: list[AirportData]) -> int | None:
    """Seconds between consecutive windows, measured from timestamps.

    The dict's own ``stride`` field says ``1`` and the README calls the window
    "one-minute observations"; both are wrong for the released files, whose
    timestamps advance in exact 900 s steps. Measuring is the only reliable way.
    """
    steps: set[int] = set()
    for airport in loaded:
        stamps = airport.split("train").timestamps
        if len(stamps) < 2:
            continue
        deltas = np.diff(stamps.astype("datetime64[s]").astype("int64"))
        steps.update(int(delta) for delta in deltas if delta > 0)
    return steps.pop() if len(steps) == 1 else None


def _limit_split(split, limit: int | None):
    """Take an evenly spaced subset that spans the whole split.

    Truncating to the first N rows would take a contiguous early slice of the
    timeline, which for this data means an all-``<GOOD_WX>`` sample -- rare
    weather is clustered, and downstream steps such as the linear probe need at
    least two classes present.
    """
    if limit is None or limit >= len(split):
        return split
    index = np.unique(np.linspace(0, len(split) - 1, limit).astype(np.int64))
    return type(split)(
        runway=split.runway[index],
        exo_categorical={key: values[index] for key, values in split.exo_categorical.items()},
        exo_continuous=split.exo_continuous[index],
        weather_label=split.weather_label[index],
        timestamps=split.timestamps[index],
    )


def _make_split_dataset(
    loaded: list[AirportData],
    split: str,
    scaler: ChannelMinMax,
    n_max: int,
    label_mode: str,
    exo_categorical_keys: tuple[str, ...],
    exo_continuous_names: tuple[str, ...],
    scale: bool,
    limit: int | None,
) -> ConcatDataset | None:
    datasets = []
    for airport in loaded:
        if split not in airport.splits:
            continue
        window_split = _limit_split(airport.split(split), limit)
        datasets.append(
            AeroWFDataset(
                split=window_split,
                airport=airport.airport,
                scaler=scaler,
                n_max=n_max,
                label_mode=label_mode,
                exo_categorical_keys=exo_categorical_keys,
                exo_continuous_names=exo_continuous_names,
                scale=scale,
            )
        )
    if not datasets:
        return None
    return ConcatDataset(datasets)


def build_loaders(
    data_dir: str,
    airports: list[str] | None = None,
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
) -> LoaderBundle:
    loaded = load_airports(data_dir, airports)
    scaler = (
        fit_scaler(loaded, channel_group(scale_channels)) if scale else ChannelMinMax()
    )
    step_seconds = infer_step_seconds(loaded)
    exo_sizes = infer_exo_vocab_sizes(loaded, tuple(exo_categorical_keys))
    variances = channel_variance(loaded, scaler, scale)
    mse_floor = float(np.mean(variances)) if variances else None

    if verbose:
        codes = ", ".join(f"{a.airport}(N={a.num_runways})" for a in loaded)
        print(f"[data] airports: {codes}")
        step_note = (
            f"{step_seconds}s ({step_seconds // 60} min) measured from timestamps"
            if step_seconds else "unknown"
        )
        span = loaded[0].window_size * step_seconds if step_seconds else None
        span_note = f" -> {span // 3600}h window" if span else ""
        print(f"[data] window={loaded[0].window_size} steps, step={step_note}{span_note}")
        print(f"[data] N_max={n_max} label_mode={label_mode}")
        print(f"[data] exo categorical {exo_sizes or '{}'}, continuous {list(exo_continuous_names)}")
        if scale:
            print(f"[data] scaler({scale_channels}): {describe(scaler)}")
        if mse_floor is not None:
            physical = [variances[c] for c in PHYSICAL_CHANNELS]
            print(f"[data] variance floor: all channels {mse_floor:.4f}, "
                  f"physical 0-6 {float(np.mean(physical)):.4f} "
                  f"(a reconstruction MSE must be read against this)")
        if limit is not None:
            print(f"[data] limit={limit} samples per airport split")

    generator = torch.Generator().manual_seed(seed)
    loaders: dict[str, DataLoader | None] = {}
    sizes: dict[str, int] = {}
    for split in ("train", "val", "test"):
        # `train_fraction` implements the paper's few-shot protocol (Sec 5.5),
        # which fine-tunes on a fraction of the target airport's *training* data
        # while evaluating on the full held-out split -- so it must not shrink
        # val/test the way `limit` does.
        split_limit = limit
        if split == "train" and train_fraction is not None:
            reference = min(
                len(airport.split("train")) for airport in loaded if "train" in airport.splits
            )
            split_limit = max(1, int(round(reference * train_fraction)))
            if verbose:
                print(f"[data] few-shot: train limited to {train_fraction:.0%} "
                      f"-> {split_limit} of {reference} windows per airport")
        dataset = _make_split_dataset(
            loaded, split, scaler, n_max, label_mode,
            tuple(exo_categorical_keys), tuple(exo_continuous_names),
            scale, split_limit,
        )
        if dataset is None:
            loaders[split] = None
            continue
        sizes[split] = len(dataset)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            drop_last=False,
            generator=generator if split == "train" else None,
        )

    if verbose:
        print("[data] sizes: " + " ".join(f"{k}={v}" for k, v in sizes.items()))

    return LoaderBundle(
        train=loaders["train"],
        val=loaders["val"],
        test=loaders["test"],
        airports=[a.airport for a in loaded],
        num_runways={a.airport: a.num_runways for a in loaded},
        window_size=loaded[0].window_size,
        num_channels=loaded[0].split("train").runway.shape[-1],
        n_max=n_max,
        scaler=scaler,
        label_mode=label_mode,
        exo_categorical_keys=tuple(exo_categorical_keys),
        exo_continuous_names=tuple(exo_continuous_names),
        exo_categorical_sizes=exo_sizes,
        step_seconds=step_seconds,
        sizes=sizes,
        channel_variance=variances,
        mse_floor=mse_floor,
    )


def inspect_split(data_dir: str, airports: list[str] | None = None) -> None:
    """Print the label mix per airport/split -- useful when picking a val set."""
    from .labels import class_counts
    from .schema import load_weather_vocab
    import os

    vocab = None
    config_path = os.path.join(data_dir, "global_weather_config.json")
    if os.path.exists(config_path):
        vocab = load_weather_vocab(config_path)

    for airport in load_airports(data_dir, airports):
        for name in ("train", "val", "test"):
            if name not in airport.splits:
                continue
            labels = airport.split(name).weather_label
            counts = class_counts(labels, vocab)
            pretty = " ".join(f"{k}:{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
            print(f"[labels] {airport.airport} {name:5s} n={len(labels):6d}  {pretty}")


__all__ = [
    "LoaderBundle",
    "SAFE_EXO_CATEGORICAL",
    "SAFE_EXO_CONTINUOUS",
    "build_loaders",
    "channel_variance",
    "fit_scaler",
    "infer_exo_vocab_sizes",
    "infer_step_seconds",
    "inspect_split",
    "load_airports",
]
