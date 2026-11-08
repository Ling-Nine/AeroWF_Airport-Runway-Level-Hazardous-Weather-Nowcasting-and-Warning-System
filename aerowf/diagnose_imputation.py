"""Verify the imputation protocol and give its numbers something to beat.

Two things the reported Table-3 rows cannot show on their own:

* **Was the requested mask ratio actually applied?** The settings are driven by
  temporarily overriding ``model.mask_ratio``, so if the override does not reach
  the forward pass the three rows would be identical rather than degrading -- the
  reported rand25/rand50/rand75 are suspiciously flat. This prints the masked
  fraction the model reports back.
* **How strong is a trivial imputer?** Random point masking over a smooth time
  series is well solved by forward-fill (hold the last observed value) or by the
  per-channel mean of the observed steps. The model's MSE is only meaningful
  against those, the same way it has to be read against ``mse_floor``.

Usage:
    py -3.8 aerowf/diagnose_imputation.py \
        --run-dir Results/overnight/imputation \
        --checkpoint Results/overnight/pretrain/checkpoints/best_model.pth \
        --task-dir datasets--1yunyi--AeroWF/snapshots/<sha>/processed
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.data.loaders import build_loaders
from aerowf.data.schema import CYCLICAL_CHANNELS, PHYSICAL_CHANNELS
from aerowf.imputation import _parse_batch_tensors, _run

RATIOS = (0.25, 0.50, 0.75)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="Results/overnight/imputation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-batches", type=int, default=None)
    return p.parse_args(argv)


def forward_fill(series: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Hold the last observed value across masked steps. ``(T, C)`` series, ``(T,)`` bool mask.

    Leading masked steps have nothing to the left, so they take the first observed
    value -- the standard convention, and it keeps the baseline usable when the
    mask happens to start with a gap.
    """
    observed = np.flatnonzero(~mask)
    if observed.size == 0:
        return series.copy()
    index = np.searchsorted(observed, np.arange(series.shape[0]), side="right") - 1
    return series[observed[np.clip(index, 0, observed.size - 1)]]


def observed_mean(series: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel mean over the observed steps; zero for a fully masked channel."""
    observed = ~mask
    if not observed.any():
        return np.zeros(series.shape[1], dtype=series.dtype)
    return series[observed].mean(axis=0)


def main(argv=None) -> int:
    args = parse_args(argv)
    with open(os.path.join(args.run_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    bundle = build_loaders(data_dir=args.task_dir, airports=None,
                           batch_size=args.batch_size, label_mode="binary",
                           num_workers=0, scale=True, scale_channels="physical",
                           verbose=False)
    from models.AirFM.unified_model import UnifiedSeries2Vec
    model = UnifiedSeries2Vec(config, num_classes=config["num_labels"]).to(device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload.get("model_state_dict", payload))
    print(f"[diag] checkpoint = {args.checkpoint}\n[diag] device = {device}")
    print(f"[diag] test split windows = {bundle.sizes.get('test')}  "
          f"mse_floor = {bundle.mse_floor:.4f}\n")

    groups = {"physical": PHYSICAL_CHANNELS, "cyclical": CYCLICAL_CHANNELS}
    tallies = {r: {"model": 0.0, "fill": 0.0, "mean": 0.0, "n": 0.0,
                   "masked": 0.0, "total": 0.0,
                   "model_g": {k: 0.0 for k in groups},
                   "fill_g": {k: 0.0 for k in groups},
                   "n_g": {k: 0.0 for k in groups}} for r in RATIOS}

    model.eval()
    for batch_index, batch in enumerate(bundle.test):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        x, node_mask, exo_cat, exo_cont = _parse_batch_tensors(model, batch, device)
        batch_size, nodes, steps, channels = x.shape
        for ratio in RATIOS:
            outputs = _run(model, x, node_mask, exo_cat, exo_cont, ratio)
            target = outputs["original"]          # (B*N, C, T) clean values
            recon = outputs["reconstructed"]
            temporal = outputs["mask"].repeat_interleave(nodes, dim=0)   # (B*N, T)
            weight = temporal.unsqueeze(1).expand(-1, channels, -1)      # (B*N, C, T)
            if node_mask is not None:
                weight = weight * node_mask.view(-1, 1, 1).float()

            squared = ((recon - target) ** 2)
            tally = tallies[ratio]
            tally["model"] += float((squared * weight).sum())
            tally["n"] += float(weight.sum())
            tally["masked"] += float(temporal.float().sum()) * nodes
            tally["total"] += float(temporal.numel()) * nodes
            for name, chans in groups.items():
                selector = list(chans)
                tally["model_g"][name] += float((squared * weight)[..., selector, :].sum())
                tally["n_g"][name] += float(weight[..., selector, :].sum())

        # Trivial baselines, evaluated on exactly the masked entries of the 50% run.
        # The (batch, node) axes are already flattened into axis 0 of `original`,
        # so index that axis directly rather than treating axis 1 as runways.
        outputs = _run(model, x, node_mask, exo_cat, exo_cont, 0.50)
        target = outputs["original"].cpu().numpy()                       # (B*N, C, T)
        temporal = (outputs["mask"].repeat_interleave(nodes, dim=0).cpu().numpy() > 0.5)
        # `runway_mask` is (B, N) with the same N_max entries on every row, so a flat
        # reshape puts it in the same (B*N,) order that `original` uses.
        valid = (node_mask.reshape(-1).cpu().numpy() if node_mask is not None
                 else np.ones(target.shape[0], dtype=bool))
        tally = tallies[0.50]
        for index in range(target.shape[0]):
            if not valid[index] or not temporal[index].any():
                continue
            mask = temporal[index]                                       # (T,)
            series = target[index].T                                     # (T, C)
            filled = forward_fill(series, mask)
            mean_filled = np.tile(observed_mean(series, mask), (series.shape[0], 1))
            tally["fill"] += float(((filled[mask] - series[mask]) ** 2).sum())
            tally["mean"] += float(((mean_filled[mask] - series[mask]) ** 2).sum())
            for name, chans in groups.items():
                selector = list(chans)
                tally["fill_g"][name] += float(
                    ((filled[mask][:, selector] - series[mask][:, selector]) ** 2).sum())

    print(f"  {'setting':>8} {'applied mask':>13} {'model MSE':>10} "
          f"{'forward-fill':>13} {'obs-mean':>10}   (test, scaled space)")
    for ratio in RATIOS:
        tally = tallies[ratio]
        applied = tally["masked"] / tally["total"] if tally["total"] else float("nan")
        model_mse = tally["model"] / tally["n"] if tally["n"] else float("nan")
        line = (f"  {f'{ratio:.0%}':>8} {applied:13.4f} {model_mse:10.4f}")
        if ratio == 0.50:
            count = tally["n"]
            fill = tally["fill"] / count if count else float("nan")
            mean = tally["mean"] / count if count else float("nan")
            line += f" {fill:13.4f} {mean:10.4f}"
        print(line)

    print(f"\n  requested vs applied mask fraction: if column 2 does not track column 1, "
          f"the mask_ratio override is not reaching the forward pass.")
    print(f"\n  per-channel-group MSE at 50% (model / forward-fill):")
    for name in ("physical", "cyclical"):
        tally = tallies[0.50]
        count = tally["n_g"][name]
        model_mse = tally["model_g"][name] / count if count else float("nan")
        fill_mse = tally["fill_g"][name] / count if count else float("nan")
        print(f"    {name:>9} {model_mse:10.4f} / {fill_mse:10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
