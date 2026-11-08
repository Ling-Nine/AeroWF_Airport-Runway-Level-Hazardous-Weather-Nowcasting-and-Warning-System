"""Assemble the config dict that ``UnifiedSeries2Vec`` and ``UnifiedTrainer`` read.

Two things are deliberate here:

1. **Every hyper-parameter is written explicitly.** The model's own constructor
   defaults disagree with ``utils/args.py`` (``mask_ratio`` 0.15 vs 0.4, masking
   strategies ``block``/``last`` vs ``random``/``random_future``, ``fusion_type``
   ``concat`` vs ``residual_add``). Leaving any of them to fall through would
   silently train a different model than the published entry point describes.

2. **``num_labels`` is set from the task, not inferred.** ``unified_runner``
   derives it from ``max(labels)`` of a single batch, which under-counts whenever
   that batch happens to miss the highest class. We bypass that path entirely.
"""

from __future__ import annotations

import os

import torch

from .data.loaders import LoaderBundle

#: Mirrors ``utils/args.py`` so runs stay comparable with the published entry point.
MODEL_DEFAULTS: dict = {
    "emb_size": 128,
    "rep_size": 256,
    "num_heads": 8,
    "dim_ff": 256,
    "dropout": 0.2,
    "encoder_num_heads": 4,
    "encoder_num_layers": 3,
    "encoder_dim_ff": 512,
    "frets_num_layers": 2,
    "use_simple_gnn": True,
    "gnn_hidden": 128,
    "gnn_layers": 2,
    "fusion_type": "residual_add",
    "use_masked_recon": True,
    "mask_ratio": 0.4,
    # The paper describes pre-training masking as "Random Masking (discrete
    # segments)" toggled against "Causal Masking (hides future segments)"
    # (Sec 4.3.1), and Appendix A.1 names the pair random + block. `block` is
    # contiguous segments, which both statements support, so it is used here --
    # a deliberate departure from utils/args.py, which ships point-wise 'random'.
    "random_mask_strategy": "block",
    # random_future = mask from a random start to the end, i.e. "hides future
    # segments"; `last` would mask a fixed tail instead.
    "causal_mask_strategy": "random_future",
    "causal_prob": 0.5,
    "lambda_recon": 1.0,
    "lambda_contrast": 1.0,
}

TRAINER_DEFAULTS: dict = {
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "optimizer": "AdamW",
    "min_lr": 1e-6,
    "warmup_epochs": 5,
    "epochs": 100,
    "patience": 10,
    "min_delta": 1e-4,
    "grad_clip": 3.0,
}

#: Task types the upstream step functions actually implement (plus `forecast`,
#: which lives in the forecast head added on top of them).
#: ``pretrain`` is accepted as an alias but the model redirects it to
#: ``unified_pretrain``, so it is not listed separately.
TASK_TYPES = ("unified_pretrain", "masked_recon", "supervised", "forecast", "multitask")

#: Binary target size, matching ``aerowf.data.labels``.
NUM_CLASSES_BINARY = 2


def build_exo_config(
    sizes: dict[str, int],
    continuous_names,
) -> dict | None:
    """``{'categorical': {name: {'vocab_size': n}}, 'continuous': [names]}``.

    ``exogenous_encoder`` requires ``vocab_size`` per categorical key -- it reads
    ``cfg['vocab_size']`` directly and KeyErrors otherwise, never inferring from
    the tensor. Returns ``None`` when there is nothing to inject, which makes the
    model skip the exogenous path entirely.
    """
    categorical = {
        key: {"vocab_size": int(size)} for key, size in sizes.items() if size > 0
    }
    continuous = list(continuous_names)
    if not categorical and not continuous:
        return None
    return {"categorical": categorical, "continuous": continuous}


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_config(
    bundle: LoaderBundle,
    task_type: str = "unified_pretrain",
    num_classes: int = NUM_CLASSES_BINARY,
    output_dir: str = "Results",
    device: str | None = None,
    seed: int = 1234,
    overrides: dict | None = None,
) -> dict:
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of {TASK_TYPES}, got {task_type!r}")

    config: dict = {}
    config.update(MODEL_DEFAULTS)
    config.update(TRAINER_DEFAULTS)

    config.update(
        {
            "task_type": task_type,
            # The trainer dispatches its per-task step on `training_mode`, and the
            # model dispatches its forward on `task_type`; both must be set.
            "training_mode": task_type,
            "Model_Type": ["AirFM"],
            # Length-4 shape selects the model's multi-node path.
            "Data_shape": (1, bundle.n_max, bundle.window_size, bundle.num_channels),
            "num_nodes": bundle.n_max,
            "N_max": bundle.n_max,
            "num_labels": num_classes,
            "num_classes": num_classes,
            "exo_config": build_exo_config(
                bundle.exo_categorical_sizes, bundle.exo_continuous_names
            ),
            "save_dir": os.path.join(output_dir, "checkpoints"),
            "output_dir": output_dir,
            "device": str(pick_device(device)),
            "seed": seed,
            "batch_size": bundle.train.batch_size,
            "num_workers": bundle.train.num_workers,
            "airports": list(bundle.airports),
            "step_seconds": bundle.step_seconds,
        }
    )

    if overrides:
        config.update(overrides)
    return config


def describe_config(config: dict) -> str:
    """Compact multi-line summary for the run header."""
    interesting = (
        "task_type", "training_mode", "num_labels", "Data_shape", "N_max",
        "emb_size", "rep_size", "num_heads", "encoder_num_layers",
        "fusion_type", "mask_ratio", "random_mask_strategy",
        "causal_mask_strategy", "causal_prob",
        "lambda_recon", "lambda_contrast",
        "epochs", "batch_size", "lr", "weight_decay", "patience", "seed",
        "device", "save_dir", "airports",
    )
    lines = [f"  {key:22s} = {config.get(key, '<unset>')}" for key in interesting]
    exo = config.get("exo_config")
    if exo:
        cat = ", ".join(f"{k}({v['vocab_size']})" for k, v in exo["categorical"].items())
        lines.append(f"  {'exo categorical':22s} = {cat or '-'}")
        lines.append(f"  {'exo continuous':22s} = {', '.join(exo['continuous']) or '-'}")
    else:
        lines.append(f"  {'exo_config':22s} = None (METAR injection disabled)")
    return "\n".join(lines)


__all__ = [
    "MODEL_DEFAULTS",
    "TRAINER_DEFAULTS",
    "TASK_TYPES",
    "NUM_CLASSES_BINARY",
    "build_config",
    "build_exo_config",
    "describe_config",
    "pick_device",
]
