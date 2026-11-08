"""Per-channel Min-Max scaling for runway features.

The published artifacts are raw physical units, so they must be scaled before
they go into the model. Statistics are fitted on the **train split only** and
reused for val/test.

Only :data:`~aerowf.data.schema.PHYSICAL_CHANNELS` (0-6) are rescaled. Channels
7-10 are ``sin``/``cos`` cyclical encodings that are already bounded, and
rescaling them would destroy their periodic meaning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import CYCLICAL_CHANNELS, PHYSICAL_CHANNELS, RUNWAY_FEATURES

_EPS = 1e-8

#: Which channels the scaler touches.
SCALE_GROUPS = {
    # Only the raw physical quantities, leaving the already-bounded cyclical
    # encodings alone -- what the dataset README describes.
    "physical": PHYSICAL_CHANNELS,
    # Every channel onto [0, 1]. Puts the cyclical encodings on the same footing
    # as the rest, so the reconstruction loss is not 70% dominated by channels
    # that are deterministic functions of the timestamp.
    "all": tuple(range(len(RUNWAY_FEATURES))),
}


def channel_group(name: str) -> tuple[int, ...]:
    try:
        return SCALE_GROUPS[name]
    except KeyError:
        raise ValueError(
            f"unknown scale group {name!r}; expected one of {sorted(SCALE_GROUPS)}"
        ) from None


@dataclass
class ChannelMinMax:
    """Min-Max scaler over a fixed subset of channels."""

    channels: tuple[int, ...] = PHYSICAL_CHANNELS
    lo: np.ndarray | None = None  # (len(channels),)
    hi: np.ndarray | None = None  # (len(channels),)

    @property
    def fitted(self) -> bool:
        return self.lo is not None and self.hi is not None

    def fit(self, runway: np.ndarray) -> "ChannelMinMax":
        """Fit on a ``(N, R, T, C)`` train tensor."""
        return self.fit_many([runway])

    def fit_many(self, tensors) -> "ChannelMinMax":
        """Fit across several train tensors without concatenating them in memory.

        Used for joint multi-airport fitting: the per-airport extremes are folded
        together, which is what a single global Min-Max over the pooled training
        set would give.
        """
        lo: np.ndarray | None = None
        hi: np.ndarray | None = None
        for runway in tensors:
            block = runway[..., list(self.channels)]
            tensor_lo = block.min(axis=(0, 1, 2)).astype(np.float64)
            tensor_hi = block.max(axis=(0, 1, 2)).astype(np.float64)
            lo = tensor_lo if lo is None else np.minimum(lo, tensor_lo)
            hi = tensor_hi if hi is None else np.maximum(hi, tensor_hi)
        if lo is None:
            raise ValueError("fit_many received no tensors")
        self.lo, self.hi = lo, hi
        return self

    def transform(self, runway: np.ndarray, copy: bool = True) -> np.ndarray:
        """Scale the fitted channels to ``[0, 1]``; leave the rest untouched."""
        if not self.fitted:
            raise RuntimeError("ChannelMinMax.transform called before fit()")
        out = runway.astype(np.float32, copy=copy)
        span = (self.hi - self.lo) + _EPS
        out[..., list(self.channels)] = (
            (out[..., list(self.channels)].astype(np.float64) - self.lo) / span
        ).astype(np.float32)
        return out

    def inverse_subset(self, values: np.ndarray, channels) -> np.ndarray:
        """Invert values whose last axis holds *only* ``channels``, in that order.

        Needed for targets that carry a few channels (e.g. the wind pair) rather
        than the full 11, where :meth:`inverse` would mis-index the channel axis.
        """
        if not self.fitted:
            raise RuntimeError("ChannelMinMax.inverse_subset called before fit()")
        channels = tuple(channels)
        index = {channel: position for position, channel in enumerate(self.channels)}
        missing = [channel for channel in channels if channel not in index]
        if missing:
            raise KeyError(f"scaler was not fitted on channels {missing}")
        positions = [index[channel] for channel in channels]
        span = (self.hi[positions] - self.lo[positions]) + _EPS
        return (values.astype(np.float64) * span + self.lo[positions]).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "channels": list(self.channels),
            "lo": None if self.lo is None else self.lo.tolist(),
            "hi": None if self.hi is None else self.hi.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ChannelMinMax":
        scaler = cls(channels=tuple(state["channels"]))
        if state["lo"] is not None:
            scaler.lo = np.asarray(state["lo"], dtype=np.float64)
            scaler.hi = np.asarray(state["hi"], dtype=np.float64)
        return scaler


def describe(scaler: ChannelMinMax) -> str:
    """One-line summary for logs."""
    if not scaler.fitted:
        return "ChannelMinMax(unfitted)"
    parts = [
        f"{ch}:[{lo:.4g},{hi:.4g}]"
        for ch, lo, hi in zip(scaler.channels, scaler.lo, scaler.hi)
    ]
    return "ChannelMinMax(" + " ".join(parts) + ")"


__all__ = [
    "ChannelMinMax",
    "SCALE_GROUPS",
    "channel_group",
    "describe",
    "CYCLICAL_CHANNELS",
    "PHYSICAL_CHANNELS",
]
