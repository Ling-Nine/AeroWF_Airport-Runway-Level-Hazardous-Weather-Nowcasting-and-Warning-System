"""The paper's sensor-reliability (imputation) evaluation protocol.

Section 5.2 defines two scenarios, and Table 3 evaluates four settings:

    Rand 25% / Rand 50% / Rand 75%   point masking at a fixed ratio
    Feature                          whole feature channels dropped (sensor failure)

Both are *evaluation* protocols, distinct from the hybrid mask used during
pre-training. They are driven here without touching the model code, because
``masked_recon_forward`` reads ``self.mask_ratio`` / ``self.random_mask_strategy``
/ ``self.causal_prob`` at call time and can return its intermediate tensors via
``return_all=True``:

* point masking  -> override ``mask_ratio`` and force the random branch
  (``causal_prob=1.0`` -- the parameter is misnamed upstream, it actually holds
  the *random* probability; see the project notes)
* feature masking -> zero the chosen channels in the input and set
  ``mask_ratio=0.0``, which yields an empty temporal mask

Errors are measured on the scaled channels, which is the only space in which an
aggregate MSE is meaningful here -- the dataset README preserves raw physical
units, and the paper never states its normalisation. ``mse_floor`` from the
loader should always be reported beside these numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .data.schema import CYCLICAL_CHANNELS, PHYSICAL_CHANNELS

#: Setting name -> (kind, value). Mirrors the paper's Table 3 rows.
IMPUTATION_SETTINGS: dict[str, tuple[str, float]] = {
    "rand25": ("point", 0.25),
    "rand50": ("point", 0.50),
    "rand75": ("point", 0.75),
    "feature": ("feature", 0.0),
}

#: Channels reported separately so an aggregate is never read in isolation.
DEFAULT_GROUPS: dict[str, tuple[int, ...]] = {
    "all": tuple(range(11)),
    "physical": tuple(PHYSICAL_CHANNELS),
    "cyclical": tuple(CYCLICAL_CHANNELS),
}


@dataclass
class _Accumulator:
    squared: float = 0.0
    count: float = 0.0
    groups: dict = field(default_factory=dict)

    def add(self, squared_map: torch.Tensor, weight: torch.Tensor,
            groups: dict[str, tuple[int, ...]]) -> None:
        self.squared += float((squared_map * weight).sum())
        self.count += float(weight.sum())
        for name, channels in groups.items():
            selected = (squared_map * weight)[..., list(channels), :]
            group_weight = weight[..., list(channels), :]
            bucket = self.groups.setdefault(name, [0.0, 0.0])
            bucket[0] += float(selected.sum())
            bucket[1] += float(group_weight.sum())

    @property
    def mse(self) -> float:
        return self.squared / self.count if self.count else float("nan")

    @property
    def rmse(self) -> float:
        return float(np.sqrt(self.mse)) if self.count else float("nan")

    def group_metrics(self) -> dict:
        out = {}
        for name, (squared, count) in self.groups.items():
            mse = squared / count if count else float("nan")
            out[name] = {"mse": mse, "rmse": float(np.sqrt(mse)) if count else float("nan")}
        return out


def _parse_batch_tensors(model, batch, device):
    """Pull the model inputs out of a dict batch (same keys the trainer uses)."""
    x = batch["x"].to(device)
    node_mask = batch.get("runway_mask")
    if node_mask is not None:
        node_mask = node_mask.to(device)
    exo_cat = batch.get("exo_categorical")
    exo_cont = batch.get("exo_continuous")
    if isinstance(exo_cat, dict):
        exo_cat = {k: v.to(device) for k, v in exo_cat.items()}
    if isinstance(exo_cont, dict):
        exo_cont = {k: v.to(device) for k, v in exo_cont.items()}
    return x, node_mask, exo_cat, exo_cont


def _run(model, x_input, node_mask, exo_cat, exo_cont, mask_ratio):
    """Run one reconstruction pass with a temporarily overridden mask ratio."""
    saved = (model.mask_ratio, model.causal_prob, model.random_mask_strategy)
    model.mask_ratio = mask_ratio
    model.causal_prob = 1.0            # force the random branch
    model.random_mask_strategy = "random"
    try:
        with torch.no_grad():
            _, _, outputs = model(
                x_input, mode="masked_recon", return_all=True,
                exo_categorical=exo_cat, exo_continuous=exo_cont, node_mask=node_mask,
            )
    finally:
        model.mask_ratio, model.causal_prob, model.random_mask_strategy = saved
    return outputs


def evaluate_imputation(
    model,
    loader,
    device=None,
    settings=(("rand25", "point", 0.25), ("rand50", "point", 0.50),
              ("rand75", "point", 0.75), ("feature", "feature", 0.0)),
    feature_channels=PHYSICAL_CHANNELS,
    groups: dict | None = None,
    max_batches: int | None = None,
) -> list[dict]:
    """Evaluate the paper's imputation protocol and return one row per setting.

    ``feature_channels`` selects which channels 'feature' masking drops; the paper
    does not say which, so this is recorded in the result.
    """
    groups = dict(groups or DEFAULT_GROUPS)
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    results: list[dict] = []

    for name, kind, value in settings:
        acc = _Accumulator()
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            x, node_mask, exo_cat, exo_cont = _parse_batch_tensors(model, batch, device)
            batch_size, nodes, steps, channels = x.shape

            if kind == "point":
                # outputs['original'] is the *unmasked* input, so this is a true target.
                x_input = x
                weight_pattern = None
                outputs = _run(model, x_input, node_mask, exo_cat, exo_cont, value)
                temporal = outputs["mask"].repeat_interleave(nodes, dim=0)      # (B*N, T)
                weight_pattern = temporal.unsqueeze(1).expand(-1, channels, -1)
            elif kind == "feature":
                dropped = list(feature_channels)
                x_input = x.clone()
                x_input[..., dropped] = 0.0
                outputs = _run(model, x_input, node_mask, exo_cat, exo_cont, 0.0)
                weight_pattern = torch.zeros(
                    batch_size * nodes, channels, steps, device=device, dtype=torch.float32
                )
                weight_pattern[:, dropped, :] = 1.0
            else:
                raise ValueError(f"unknown imputation kind {kind!r}")

            target = outputs["original"]          # (B*N, C, T), true (unmasked) values
            recon = outputs["reconstructed"]
            squared = (recon - target) ** 2

            weight = weight_pattern.clone()
            if node_mask is not None:
                weight = weight * node_mask.view(-1, 1, 1).float()

            acc.add(squared, weight, groups)

        results.append({
            "setting": name,
            "kind": kind,
            "value": value,
            "mse": acc.mse,
            "rmse": acc.rmse,
            "measured_count": int(acc.count),
            "groups": acc.group_metrics(),
        })

    return results


def group_names() -> list[str]:
    return list(DEFAULT_GROUPS)


__all__ = ["IMPUTATION_SETTINGS", "DEFAULT_GROUPS", "evaluate_imputation", "group_names"]
