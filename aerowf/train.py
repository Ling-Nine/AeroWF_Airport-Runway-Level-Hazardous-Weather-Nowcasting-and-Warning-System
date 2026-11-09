"""Training entry point.

Orchestrates ``UnifiedSeries2Vec`` + ``UnifiedTrainer`` directly instead of going
through ``models.unified_runner.unified_train``, for two reasons:

* ``unified_runner`` infers ``num_labels`` from ``max(labels)`` of a *single*
  batch, so the classifier head silently gets the wrong width whenever that batch
  misses a class.
* its tuple-loader branch only forwards ``(X, labels)``, dropping the node mask
  and both exogenous dicts, which is what disabled variable-cardinality handling
  and METAR injection.

Task types:
    unified_pretrain  masked reconstruction + metric alignment
    masked_recon     masked reconstruction only, then the paper's imputation
                     protocol (Rand 25/50/75 + feature masking)
    supervised       binary Good-vs-Adverse classification with Focal Loss
    forecast         runway-level wind at T+1/T+4/T+8 steps (15 min / 1 h / 2 h)

Usage:
    py aerowf/train.py --data-dir <processed dir> --task-type forecast --epochs 2 --limit 512
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.config import NUM_CLASSES_BINARY, build_config, describe_config, pick_device
from aerowf.data.forecast import DEFAULT_HORIZONS, build_forecast_loaders
from aerowf.data.loaders import build_loaders
from aerowf.metrics import (
    FOCAL_DEFAULTS,
    FocalLoss,
    CompoundCSILoss,
    SoftCSILoss,
    ThermodynamicConsistencyLoss,
    best_macro_threshold,
    best_threshold,
    classification_report,
    horizon_metrics,
    per_factor_horizon_metrics,
)
from aerowf.imputation import evaluate_imputation

TASK_TYPES = ("unified_pretrain", "masked_recon", "supervised", "forecast", "multitask")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroWF training pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default="data/finetune",
                        help="directory holding the published *_train.npy files")
    parser.add_argument("--airports", default="ZBAA,ZBAD,ZSPD,ZSSS",
                        help="comma-separated airport codes; 'all' for every file found")
    parser.add_argument("--task-type", default="unified_pretrain", choices=TASK_TYPES)
    parser.add_argument("--label-mode", default="binary", choices=["binary", "weather"],
                        help="'binary' = GOOD_WX vs anything else; 'weather' = raw 21-class id")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=10,
                        help="safety-checkpoint interval in epochs; the final epoch is always "
                             "saved. Lower it for unattended runs so a crash costs less")
    parser.add_argument("--log-file", default=None,
                        help="write the trainer's INFO log here (per-epoch loss/val lines are "
                             "logger output and are otherwise lost)")
    parser.add_argument("--mask-ratio", type=float, default=0.4,
                        help="pre-training mask ratio (paper states 40%% in 5.2, 25%% in A.1)")

    parser.add_argument("--forecast-horizons", default=",".join(map(str, DEFAULT_HORIZONS)),
                        help="comma-separated horizons in 15-minute steps beyond the input window")
    parser.add_argument("--forecast-channels", default="wind",
                        help="'wind' (channels 1,2), 'all_physical' (0-6), or comma-separated indices")
    parser.add_argument("--forecast-channel-coupling", action="store_true",
                        help="enable multi-channel feature interaction layer in forecast head")
    parser.add_argument("--use-thermo-loss", action="store_true",
                        help="enable thermodynamic consistency loss (T_dew <= T, cloud_base >= 0, RH in [0, 1])")
    parser.add_argument("--lambda-thermo", type=float, default=0.1,
                        help="weight for thermodynamic consistency loss (default: 0.1)")
    parser.add_argument("--enforce-physics", action="store_true",
                        help="apply physical projection during inference/forward pass")
    parser.add_argument("--focal-alpha", default=str(FOCAL_DEFAULTS["alpha"]),
                        help="Focal Loss alpha; a single float, or one value per class "
                             "e.g. '0.75,0.25'. The paper gives no value. Note a single "
                             "scalar only rescales the loss uniformly -- rebalancing the "
                             "96/4 split needs a per-class pair")
    parser.add_argument("--focal-gamma", type=float, default=FOCAL_DEFAULTS["gamma"],
                        help="Focal Loss gamma; the AeroWF paper does not state one")
    parser.add_argument("--no-focal", action="store_true",
                        help="use plain cross-entropy instead of Focal Loss")
    parser.add_argument("--use-soft-csi", action="store_true",
                        help="enable differentiable Soft-CSI compound objective for rare hazards")
    parser.add_argument("--lambda-csi", type=float, default=1.0,
                        help="weight for Soft-CSI loss in compound objective (default: 1.0)")
    parser.add_argument("--lambda-forecast", type=float, default=1.0,
                        help="weight for physical forecast loss in multitask joint training (default: 1.0)")

    parser.add_argument("--out-dir", default="Results/aerowf")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps; auto-detected if omitted")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap samples per airport split (smoke runs)")
    parser.add_argument("--train-fraction", type=float, default=None,
                        help="use only this fraction of each airport's TRAIN split, leaving "
                             "val/test full. This is the paper's few-shot protocol (Sec 5.5: "
                             "10%%/30%%/60%% of the unseen target airport's data)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-scale", action="store_true",
                        help="disable the Min-Max scaler (data goes in as raw physical units)")
    parser.add_argument("--scale-channels", default="physical", choices=["physical", "all"],
                        help="'physical' scales channels 0-6 and leaves the bounded cyclical "
                             "encodings alone; 'all' puts every channel on [0,1]")
    parser.add_argument("--no-exo", action="store_true", help="disable METAR injection entirely")
    parser.add_argument("--use-timexer", action="store_true",
                        help="enable TimeXer-style (NeurIPS 2024) cross-attention for METAR exogenous modulation")
    parser.add_argument("--no-frequency", action="store_true",
                        help="ablation 'w/o Freq': drop the spectral branch (Table 4 reports it as "
                             "the single most damaging removal for forecasting)")
    parser.add_argument("--no-hierarchy", action="store_true",
                        help="ablation 'w/o Hier': replace the hierarchical aggregator with plain "
                             "global average pooling")
    parser.add_argument("--use-heading-gat", action="store_true",
                        help="enable Heading-Aware Runway Graph Attention (HA-GAT) with runway orientation prior")
    parser.add_argument("--finetune-from", default=None,
                        help="checkpoint to warm-start the weights from (e.g. a pre-trained "
                             "best_model.pth), without restoring the optimizer or epoch")
    parser.add_argument("--resume", default=None,
                        help="checkpoint to CONTINUE a run from: restores model, optimizer, "
                             "scheduler, epoch and best metric. Pass the same --epochs as the "
                             "original run so the LR schedule stays consistent")
    return parser.parse_args(argv)


def _parse_horizons(text: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in str(text).replace(" ", "").split(",") if part)
    if not values:
        raise ValueError("--forecast-horizons must list at least one horizon")
    return values


def _parse_forecast_channels(text: str) -> tuple[int, ...]:
    raw = str(text).strip().lower()
    if raw == "all_physical":
        return (0, 1, 2, 3, 4, 5, 6)
    if raw == "wind":
        return (1, 2)
    values = tuple(int(p.strip()) for p in raw.split(",") if p.strip())
    if not values:
        raise ValueError("--forecast-channels must list at least one channel index")
    return values


def _parse_alpha(text: str):
    """Single float or a per-class list, e.g. '0.25' or '0.75,0.25'."""
    parts = [part for part in str(text).replace(" ", "").split(",") if part]
    if not parts:
        raise SystemExit("--focal-alpha must not be empty")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise SystemExit(
            f"--focal-alpha expects floats like '0.25' or '0.75,0.25', got {text!r}"
        ) from None
    return values[0] if len(values) == 1 else values


def _loader_kwargs(args) -> dict:
    kwargs = {
        "data_dir": args.data_dir,
        "airports": None if args.airports.lower() == "all"
        else [code.strip().upper() for code in args.airports.split(",") if code.strip()],
        "batch_size": args.batch_size,
        "label_mode": args.label_mode,
        "num_workers": args.num_workers,
        "scale": not args.no_scale,
        "scale_channels": args.scale_channels,
        "limit": args.limit,
        "train_fraction": args.train_fraction,
        "seed": args.seed,
    }
    if args.no_exo:
        kwargs["exo_categorical_keys"] = ()
        kwargs["exo_continuous_names"] = ()
    return kwargs


def _collect_forecast(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the forecast head over a loader, returning predictions, targets, mask."""
    predictions, targets, masks = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            node_mask = batch.get("runway_mask")
            if node_mask is not None:
                node_mask = node_mask.to(device)
            exo_cat, exo_cont = batch.get("exo_categorical"), batch.get("exo_continuous")
            if isinstance(exo_cat, dict):
                exo_cat = {k: v.to(device) for k, v in exo_cat.items()}
            if isinstance(exo_cont, dict):
                exo_cont = {k: v.to(device) for k, v in exo_cont.items()}
            heading_angles = batch.get("runway_headings")
            if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
                heading_angles = heading_angles.to(device)
            pred = model(x, mode="forecast", exo_categorical=exo_cat,
                         exo_continuous=exo_cont, node_mask=node_mask,
                         heading_angles=heading_angles)
            predictions.append(pred.cpu().numpy())
            targets.append(batch["forecast_target"].numpy())
            masks.append((node_mask if node_mask is not None
                          else torch.ones(x.shape[:2], dtype=torch.bool)).cpu().numpy())
    return (np.concatenate(predictions), np.concatenate(targets), np.concatenate(masks))


def _collect_classification(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted probability of the positive class, and the labels."""
    probabilities, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            node_mask = batch.get("runway_mask")
            if node_mask is not None:
                node_mask = node_mask.to(device)
            exo_cat, exo_cont = batch.get("exo_categorical"), batch.get("exo_continuous")
            if isinstance(exo_cat, dict):
                exo_cat = {k: v.to(device) for k, v in exo_cat.items()}
            if isinstance(exo_cont, dict):
                exo_cont = {k: v.to(device) for k, v in exo_cont.items()}
            heading_angles = batch.get("runway_headings")
            if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
                heading_angles = heading_angles.to(device)
            logits = model(x, mode="classify", exo_categorical=exo_cat,
                           exo_continuous=exo_cont, node_mask=node_mask,
                           heading_angles=heading_angles)
            probabilities.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            key = "label_2" if "label_2" in batch else "label_21"
            labels.append(batch[key].numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def main(argv=None) -> int:
    args = parse_args(argv)
    horizons = _parse_horizons(args.forecast_horizons)

    if args.log_file:
        log_path = os.path.abspath(args.log_file)
        directory = os.path.dirname(log_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # The trainer reports per-epoch train/val lines through `logging`, which
        # is not configured by default -- without this, an unattended run leaves
        # no record of the loss curve beyond TensorBoard.
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[
                logging.FileHandler(log_path, encoding="utf-8"),
                logging.StreamHandler(sys.stdout),
            ],
            force=True,
        )
        print(f"[log] trainer log -> {log_path}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    is_forecast = args.task_type == "forecast"
    is_multitask = args.task_type == "multitask"
    if args.task_type in ("supervised", "multitask") and args.label_mode == "weather":
        # _collect_classification reports binary metrics (probability of class 1
        # vs the label), which is meaningless against 21-class ids -- sklearn
        # raises "Target is multiclass but average='binary'".
        raise SystemExit(
            f"--task-type {args.task_type} only supports --label-mode binary; 21-class "
            "evaluation is not implemented. Use binary (the paper's coarse grouping) "
            "or add a multiclass report."
        )
    common = _loader_kwargs(args)

    if is_forecast or is_multitask:
        target_channels = _parse_forecast_channels(args.forecast_channels)
        bundle = build_forecast_loaders(horizons=horizons, target_channels=target_channels, **common)
    else:
        bundle = build_loaders(**common)

    overrides = {
        "epochs": args.epochs,
        "lr": args.lr,
        "patience": args.patience,
        "mask_ratio": args.mask_ratio,
        "save_every": args.save_every,
    }
    if is_forecast or is_multitask:
        overrides["forecast_horizons"] = list(horizons)
        overrides["forecast_channels"] = list(target_channels)
        overrides["forecast_targets"] = len(target_channels)
        overrides["forecast_channel_coupling"] = args.forecast_channel_coupling
        overrides["enforce_physics"] = args.enforce_physics
        overrides["lambda_forecast"] = args.lambda_forecast
    if args.task_type == "supervised":
        # On a 96% majority, val_accuracy has no discriminative power.
        overrides["select_metric"] = "val_f1"
    elif is_multitask:
        overrides["select_metric"] = "val_loss"
    # Ablation switches, mirroring the paper's Table 4 architecture ablations.
    if args.no_frequency:
        overrides["use_frequency"] = False
    if args.no_hierarchy:
        overrides["use_hierarchy"] = False
    if args.use_heading_gat:
        overrides["use_heading_gat"] = True
    if args.use_timexer:
        overrides["use_timexer"] = True

    config = build_config(
        bundle,
        task_type=args.task_type,
        num_classes=NUM_CLASSES_BINARY if args.label_mode == "binary" else 21,
        output_dir=args.out_dir,
        device=args.device,
        seed=args.seed,
        overrides=overrides,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device(args.device)
    config["device"] = str(device)

    print("=" * 78)
    print(f"AeroWF training  |  task={args.task_type}  label_mode={args.label_mode}")
    print("=" * 78)
    print(describe_config(config))
    if is_forecast:
        step = getattr(bundle, "step_seconds", None) or 0
        print(f"  {'forecast horizons':22s} = " + ", ".join(
            f"T+{h} step ({h * step // 60} min)" for h in horizons))
    print("=" * 78)

    from models.AirFM.unified_model import UnifiedSeries2Vec
    from models.AirFM.unified_trainer import UnifiedTrainer

    model = UnifiedSeries2Vec(config, num_classes=config["num_labels"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UnifiedSeries2Vec  parameters={n_params:,}")
    print(f"[model] exo injection: {'ON' if config.get('exo_config') else 'OFF'}")
    if is_forecast:
        print(f"[model] forecast head: horizons={horizons} "
              f"streams={model.forecast_head.num_streams}")

    # `weights_only=False`: these are our own checkpoints and they carry a config
    # dict alongside the tensors, which the restricted unpickler rejects.
    if args.finetune_from:
        paths = [p.strip() for p in args.finetune_from.split(",") if p.strip()]
        for p in paths:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload)
            # Drop tensors whose shape no longer matches (e.g. a head widened by a fix)
            # rather than letting load_state_dict raise on the size mismatch. Everything
            # else -- notably the encoders -- still loads, which is what makes a
            # head-only change fine-tunable without re-running pre-training.
            current = model.state_dict()
            filtered, shape_changed = {}, []
            for key, value in state.items():
                if key not in current:
                    continue
                if tuple(current[key].shape) == tuple(value.shape):
                    filtered[key] = value
                else:
                    shape_changed.append(key)
            result = model.load_state_dict(filtered, strict=False)
            print(f"[model] warm-start from {p}: loaded={len(filtered)} "
                  f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)} "
                  f"shape_changed={len(shape_changed)}")
            if shape_changed:
                print(f"[model]   re-initialised (shape changed): {shape_changed}")

    trainer = UnifiedTrainer(model, config, device=device)

    if args.task_type in ("supervised", "multitask"):
        alpha = _parse_alpha(args.focal_alpha)
        if args.no_focal:
            trainer.criterion = nn.CrossEntropyLoss()
            print("[loss] plain CrossEntropyLoss (--no-focal)")
        elif args.use_soft_csi:
            trainer.criterion = CompoundCSILoss(alpha=alpha, gamma=args.focal_gamma, lambda_csi=args.lambda_csi)
            config["focal_alpha"] = alpha
            config["focal_gamma"] = args.focal_gamma
            config["lambda_csi"] = args.lambda_csi
            print(f"[loss] CompoundCSILoss(alpha={alpha}, gamma={args.focal_gamma}, lambda_csi={args.lambda_csi}) "
                  f"-- Differentiable Soft-CSI + Focal Loss compound optimization!")
        else:
            trainer.criterion = FocalLoss(alpha=alpha, gamma=args.focal_gamma)
            config["focal_alpha"] = alpha
            config["focal_gamma"] = args.focal_gamma
            print(f"[loss] FocalLoss(alpha={alpha}, gamma={args.focal_gamma}) "
                  f"-- the paper states Focal Loss but gives no alpha/gamma; these are ours")

    if (is_forecast or is_multitask) and args.use_thermo_loss:
        bounds_lo = getattr(bundle.scaler, "lo", None) if getattr(bundle.scaler, "fitted", False) else None
        bounds_hi = getattr(bundle.scaler, "hi", None) if getattr(bundle.scaler, "fitted", False) else None
        trainer.thermo_criterion = ThermodynamicConsistencyLoss(
            target_channels=target_channels,
            bounds_lo=bounds_lo,
            bounds_hi=bounds_hi,
        )
        trainer.lambda_thermo = args.lambda_thermo
        print(f"[loss] ThermodynamicConsistencyLoss(lambda={args.lambda_thermo}) "
              f"-- Enforcing atmospheric thermodynamic invariants (T_dew <= T, cloud >= 0, RH in [0, 1])")

    start_epoch = 0
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(payload["model_state_dict"])
        except RuntimeError as exc:
            raise SystemExit(
                f"--resume checkpoint does not match this task's model:\n{exc}\n"
                f"Cross-task resuming does not work (the heads differ). Use "
                f"--finetune-from to warm-start weights across tasks instead."
            ) from None
        if payload.get("optimizer_state_dict"):
            trainer.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if payload.get("scheduler_state_dict"):
            trainer.scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("best_metric") is not None:
            trainer.best_metric = payload["best_metric"]
        start_epoch = int(payload.get("epoch", -1)) + 1
        remaining = config["epochs"] - start_epoch
        print(f"[resume] continuing from {args.resume} at epoch {start_epoch} "
              f"(restored best {trainer.select_metric}={trainer.best_metric:.6f})")
        if remaining <= 0:
            print(f"[resume] nothing to do: the checkpoint is already at epoch "
                  f"{start_epoch - 1} of --epochs {config['epochs']}. "
                  f"Raise --epochs above {config['epochs']} to keep training.")
            return 0
        print(f"[resume] {remaining} epoch(s) left")

    started = time.time()
    # test_loader is None so the trainer skips its own final evaluation: for
    # pretrain modes that path fits the linear probe on the test set itself.
    history = trainer.train(
        bundle.train, bundle.val, None,
        num_epochs=config["epochs"],
        start_epoch=start_epoch,
    )
    elapsed = time.time() - started

    metrics: dict = {
        "task_type": args.task_type,
        "label_mode": args.label_mode,
        "airports": bundle.airports,
        "window_size": bundle.window_size,
        "step_seconds": bundle.step_seconds,
        "n_max": bundle.n_max,
        "parameters": n_params,
        "device": str(device),
        "epochs_requested": config["epochs"],
        "seconds": round(elapsed, 1),
        "loader_sizes": bundle.sizes,
        "scale_channels": args.scale_channels,
        "limit": args.limit,
        "train_fraction": args.train_fraction,
        "mse_floor": bundle.mse_floor,
        "channel_variance": bundle.channel_variance,
    }
    if is_forecast:
        metrics["forecast_horizons"] = list(horizons)

    print("\n" + "=" * 78)
    print("Post-training evaluation")
    print("=" * 78)

    checkpoint_name = "best_model.pth"
    if os.path.exists(os.path.join(config["save_dir"], checkpoint_name)):
        try:
            trainer.load_checkpoint(checkpoint_name)
            print(f"  [eval] loaded {checkpoint_name}")
        except Exception as exc:
            print(f"  [eval] could not load {checkpoint_name}: {type(exc).__name__}: {exc}")
    else:
        print(f"  [eval] no {checkpoint_name}; evaluating the final epoch instead")

    post: dict = {}
    try:
        if args.task_type in ("forecast", "multitask") and bundle.test is not None:
            pred, target, mask = _collect_forecast(model, bundle.test, device)
            rows = horizon_metrics(pred, target, bundle.scaler,
                                   bundle.target_channels, mask, horizons=horizons)
            units = rows[0].get("units", "m/s") if rows else "m/s"
            print(f"  {'horizon':>10} {'MAE':>12} {'RMSE':>12} {'n':>10}   units: {units}")
            for row in rows:
                print(f"  {'T+' + str(row['horizon']):>10} {row['mae']:12.4f} "
                      f"{row['rmse']:12.4f} {row['n']:10d}")
            post["horizons"] = rows
            metrics["forecast"] = rows

            if len(bundle.target_channels) > 2:
                print("\n  " + "-" * 70)
                print("  [All-Factor Joint Forecast Breakdown per Horizon]")
                factor_rows = per_factor_horizon_metrics(
                    pred, target, bundle.scaler, bundle.target_channels, mask, horizons=horizons
                )
                post["factor_breakdown"] = factor_rows
                metrics["factor_breakdown"] = factor_rows
                for f_row in factor_rows:
                    h = f_row["horizon"]
                    print(f"  Horizon T+{h}:")
                    for fname, fstats in f_row["factors"].items():
                        print(f"    {fname:14s} MAE: {fstats['mae']:8.3f} {fstats['unit']:5s} | RMSE: {fstats['rmse']:8.3f} {fstats['unit']:5s}")
                    if "thermo_violation_rate" in f_row:
                        print(f"    Thermodynamic violation (T_dew > T): {f_row['thermo_violation_rate']*100:.2f}% (max: {f_row['thermo_violation_max_degC']:.2f} °C)")
                print("  " + "-" * 70)

        if args.task_type in ("supervised", "multitask") and bundle.test is not None:
            probability, labels = _collect_classification(model, bundle.test, device)
            # 0.5 is not a property of this data. The head is badly miscalibrated (mean
            # probability ~0.03), so at 0.5 almost nothing fires and the report reads as
            # "the model is at chance" when it is not. Fit the decision threshold on VAL
            # and apply it to test -- the honest protocol -- and keep the 0.5 numbers
            # beside it so nothing is hidden.
            report = classification_report(labels, probability, threshold=0.5)
            report["threshold_rule"] = "0.5"
            if bundle.val is not None:
                val_probability, val_labels = _collect_classification(model, bundle.val, device)
                fitted, val_f1 = best_macro_threshold(val_labels, val_probability)
                if np.isfinite(fitted):
                    at_fitted = classification_report(labels, probability, threshold=fitted)
                    report["val_fitted_threshold"] = float(fitted)
                    report["val_f1_macro_at_fitted_threshold"] = float(val_f1)
                    for key in ("accuracy", "f1_macro", "f1_positive", "recall_positive",
                                "precision_positive", "csi"):
                        report[f"{key}_at_val_threshold"] = at_fitted[key]
            # ``best_threshold`` maximises the POSITIVE-class F1 only; its output used to
            # be filed under ``f1_macro_at_best_threshold``, which was false. Both optima
            # are reported, each under its own name.
            positive_threshold, f1_positive = best_threshold(labels, probability)
            report["best_positive_threshold"] = positive_threshold
            report["f1_positive_at_best_positive_threshold"] = f1_positive
            macro_threshold, macro_f1 = best_macro_threshold(labels, probability)
            report["best_macro_threshold"] = macro_threshold
            report["f1_macro_at_best_macro_threshold"] = macro_f1
            for key, value in report.items():
                print(f"  {key:44s} = {value:.4f}" if isinstance(value, float)
                      else f"  {key:44s} = {value}")
            post["classification"] = report
            metrics["classification"] = report

        elif args.task_type == "masked_recon" and bundle.test is not None:
            rows = evaluate_imputation(model, bundle.test, device=device)
            # Everything here is in the SCALED space the model sees. The two
            # right-hand columns are channel GROUPS, not physical units -- the
            # paper's aggregate MSE has no stated normalisation, so an aggregate
            # cannot be converted to m/s at all.
            print(f"  {'setting':>9} {'MSE':>10} {'RMSE':>10} "
                  f"{'RMSE(phys ch)':>14} {'RMSE(cyc ch)':>13}")
            for row in rows:
                print(f"  {row['setting']:>9} {row['mse']:10.4f} {row['rmse']:10.4f} "
                      f"{row['groups']['physical']['rmse']:14.4f} "
                      f"{row['groups']['cyclical']['rmse']:13.4f}")
            print("  (scaled space; 'phys ch' = channels 0-6, 'cyc ch' = channels 7-10)")
            if bundle.mse_floor:
                print(f"  (mean-predictor MSE floor in the SCALED space the model sees "
                      f"= {bundle.mse_floor:.4f}; lower is better, and the floor is what a "
                      f"constant predictor scores)")
            post["imputation"] = rows
            metrics["imputation"] = rows

        elif args.task_type == "unified_pretrain" and bundle.test is not None:
            linear = dict(trainer.evaluate_linear_probe(bundle.test, bundle.train))
            for key, value in linear.items():
                print(f"  {key:28s} = {value:.4f}" if isinstance(value, float)
                      else f"  {key:28s} = {value}")
            post["linear_probe"] = linear
            metrics["linear_probe"] = linear
    except Exception as exc:  # a readout, not the deliverable
        print(f"  [eval] skipped: {type(exc).__name__}: {exc}")

    if isinstance(history, dict):
        final = {k: float(v) for k, v in history.items()
                 if isinstance(v, (int, float)) and not k.startswith("test_")}
        if final:
            metrics["final_epoch"] = final

    best = getattr(trainer, "best_metric", None)
    if isinstance(best, (int, float)) and np.isfinite(best):
        metrics["best_val_metric"] = float(best)
        print(f"\n  best {trainer.select_metric} "
              f"({'higher' if trainer.select_higher_is_better else 'lower'} is better) = {best:.6f}")

    for name, payload in {
        "config.json": config,
        "metrics.json": metrics,
        "scaler.json": bundle.scaler.state_dict(),
    }.items():
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        print(f"[save] {path}")

    checkpoint = os.path.join(config["save_dir"], checkpoint_name)
    print(f"[save] {checkpoint}" if os.path.exists(checkpoint)
          else f"[warn] no checkpoint at {checkpoint}")

    print(f"\nDone in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
