"""Give the wind-forecast numbers a reference point.

The forecast stage reports MAE/RMSE in m/s with nothing to compare against, so
"T+1 MAE 1.81 m/s" cannot be judged. The horizon is defined relative to the end
of the 24-hour input window, so two trivial predictors are available from the
input alone and both are strong here:

* **persistence** -- carry the last observed wind forward. At 15 min to 2 h on a
  15-minute series this is the standard benchmark any forecast must beat.
* **climatology** -- predict the training mean, i.e. the no-skill floor.

Reports all three side by side, per horizon, pooled and per airport.

Usage:
    py -3.8 aerowf/evaluate_forecast.py \
        --run-dir Results/overnight/forecast \
        --task-dir datasets--1yunyi--AeroWF/snapshots/<sha>/processed \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.data.forecast import build_forecast_loaders
from aerowf.data.schema import WIND_CHANNELS
from aerowf.metrics import horizon_metrics
from aerowf.train import _collect_forecast


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="Results/overnight/forecast")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--task-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def train_channel_means(loader, node_axis=1):
    """Per-channel mean of the scaled training inputs, over real runways only."""
    total = None
    count = 0.0
    for batch in loader:
        x = batch["x"]
        mask = batch.get("runway_mask")
        weight = (mask.unsqueeze(-1).unsqueeze(-1).float() if mask is not None
                  else torch.ones(x.shape[0], x.shape[1], 1, 1))
        weighted = x * weight
        flat = weighted.sum(dim=(0, 1, 2))
        total = flat if total is None else total + flat
        count += float(weight.sum()) * x.shape[2]
    return (total / count).numpy()


def collect_with_baselines(model, loader, device, wind_channels, climatology):
    """One test pass returning model / persistence / climatology predictions."""
    chunks = {"model": [], "persistence": [], "climatology": [],
              "target": [], "mask": [], "airport": []}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            node_mask = batch.get("runway_mask")
            node_mask = node_mask.to(device) if node_mask is not None else None
            exo_cat = batch.get("exo_categorical")
            exo_cont = batch.get("exo_continuous")
            exo_cat = {k: v.to(device) for k, v in exo_cat.items()} if isinstance(exo_cat, dict) else exo_cat
            exo_cont = {k: v.to(device) for k, v in exo_cont.items()} if isinstance(exo_cont, dict) else exo_cont

            pred = model(x, mode="forecast", exo_categorical=exo_cat,
                         exo_continuous=exo_cont, node_mask=node_mask)
            target = batch["forecast_target"].to(device)
            horizons = pred.shape[2]

            # Persistence: the last step of the input window, repeated per horizon.
            last = x[:, :, -1, list(wind_channels)]                 # (B, N, C)
            persistence = last.unsqueeze(2).expand(-1, -1, horizons, -1)

            # Climatology: the training mean, broadcast.
            climatology = torch.as_tensor(climatology, dtype=x.dtype, device=device)
            clima = climatology[list(wind_channels)].view(1, 1, 1, -1)
            clima = clima.expand_as(target)

            chunks["model"].append(pred.cpu().numpy())
            chunks["persistence"].append(persistence.cpu().numpy())
            chunks["climatology"].append(clima.cpu().numpy())
            chunks["target"].append(target.cpu().numpy())
            chunks["mask"].append(batch["runway_mask"].numpy())
            chunks["airport"].extend(batch["airport"])
    return {key: np.concatenate(value) if key != "airport" else value
            for key, value in chunks.items()}


def report(label, collected, rows_slice, scaler, channels, horizons, node_mask=None):
    out = {}
    for name in ("model", "persistence", "climatology"):
        prediction = collected[name][rows_slice]
        target = collected["target"][rows_slice]
        mask = (collected["mask"][rows_slice] if node_mask is None else node_mask[rows_slice])
        out[name] = horizon_metrics(prediction, target, scaler, channels, mask,
                                    horizons=horizons)
    units = out["model"][0]["units"]
    print(f"\n  {label}   (m/s, real runways only)")
    print(f"    {'horizon':>9} {'model MAE':>11} {'persist MAE':>12} {'clim MAE':>10} "
          f"{'model RMSE':>11} {'persist RMSE':>13} {'skill vs persist':>17}")
    for index, row in enumerate(out["model"]):
        persist = out["persistence"][index]["mae"]
        # The standard skill score: 1 - model/persistence, positive means better.
        skill = 1.0 - row["mae"] / persist if persist else float("nan")
        print(f"    {'T+' + str(row['horizon']):>9} {row['mae']:11.4f} {persist:12.4f} "
              f"{out['climatology'][index]['mae']:10.4f} {row['rmse']:11.4f} "
              f"{out['persistence'][index]['rmse']:13.4f} {skill:17.4f}")
    print(f"    units: {units}, n per horizon: {out['model'][0]['n']}")
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "checkpoints", "best_model.pth")
    with open(os.path.join(args.run_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    horizons = tuple(config.get("forecast_horizons", (1, 4, 8)))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    bundle = build_forecast_loaders(data_dir=args.task_dir, airports=None,
                                    horizons=horizons, batch_size=args.batch_size,
                                    label_mode="binary", num_workers=0, scale=True,
                                    scale_channels="physical", verbose=False)
    print(f"[eval] checkpoint = {checkpoint}")
    print(f"[eval] horizons   = {horizons}  step = {bundle.step_seconds}s")
    print(f"[eval] test windows = {bundle.sizes.get('test')}  airports = {bundle.airports}")

    from models.AirFM.unified_model import UnifiedSeries2Vec
    model = UnifiedSeries2Vec(config, num_classes=config["num_labels"]).to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload.get("model_state_dict", payload))

    print("[eval] accumulating the training climatology...")
    climatology = train_channel_means(bundle.train)

    collected = collect_with_baselines(model, bundle.test, device,
                                       bundle.target_channels, climatology)
    airports = np.asarray(collected["airport"])
    # Each airport's forecast dataset drops max(horizon) trailing windows.
    per_airport = {code: int((airports == code).sum()) for code in bundle.airports}

    print("\n" + "=" * 96)
    print("WIND FORECAST vs TRIVIAL BASELINES")
    print("=" * 96)
    report_out = {"pooled": report("pooled", collected, slice(None), bundle.scaler,
                                  bundle.target_channels, horizons)}
    start = 0
    for code in bundle.airports:
        stop = start + per_airport[code]
        report_out[code] = report(code, collected, slice(start, stop), bundle.scaler,
                                  bundle.target_channels, horizons)
        start = stop

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report_out, handle, indent=2)
        print(f"\n[eval] report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
