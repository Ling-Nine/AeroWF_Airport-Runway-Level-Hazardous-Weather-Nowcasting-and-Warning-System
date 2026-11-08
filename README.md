# AeroWF: Geometric-Aware Spectral-Temporal Dual-Stream Learning for Airport Weather Forecasting

## Overview

AeroWF is a novel geometric-aware spectral-temporal dual-stream learning framework designed for accurate and reliable aerodrome weather forecasting. The framework addresses the challenges of multi-scale dynamics and structural heterogeneity inherent in airport meteorological data, which involves variable numbers of runways, high-frequency sensor streams, and low-frequency environmental contexts.

## Key Contributions

1. **Macroscopic Context Injection**: A module that explicitly grounds transient, micro-scale sensor observations within slow-varying, macro-scale meteorological reports (METAR), ensuring physical consistency across temporal scales.

2. **Spectral-Temporal Dual-Stream Encoder**: Disentangles transient temporal patterns and global spectral periodicities through:
   - A transformer-based temporal branch for capturing temporal dynamics
   - A complex-valued frequency-domain branch for capturing spectral periodicities

3. **Structure-Adaptive Hierarchical Aggregator**: Unifies variable-cardinality runway observations through bidirectional interaction, without relying on predefined topological assumptions.

4. **Geometric-Consistent Pre-training**: Combines hybrid masked reconstruction with intrinsic metric alignment, ensuring learned representations preserve both local fidelity and the underlying manifold structure of weather evolution.

## Model Architecture

AeroWF comprises four main components:

1. **Temporal Branch**: Transformer-based encoder capturing short-term dynamics in sensor observations
2. **Spectral Branch**: Complex-valued FFT-based encoder (FreTS) capturing long-term periodicities
3. **Context Injection**: METAR integration module for cross-scale consistency
4. **Hierarchical Aggregator**: Structure-adaptive GNN unifying variable-cardinality runway data

The dual-stream design allows the model to learn disentangled representations of transient and periodic patterns, which are then fused for downstream tasks.

The implementation lives in `models/AirFM/` (`unified_model.py` is the main entry class,
`UnifiedSeries2Vec`; `encoders/` holds the temporal, FreTS, positional and METAR encoders;
`fusion/` holds the dual-stream fusion).

## Dataset

Two releases of the same four-airport dataset are used, both under
`datasets--1yunyi--AeroWF/snapshots/<revision>/`:

| Release | Directory | Airports | Windows / airport (train / val / test) | Windows total | Runways | Timesteps | Features |
|---|---|---|---|---|---|---|---|
| **Aero-Pre2020** (pre-training) | `processed_2020/` | ZBAA, ZSPD, ZSSS | 32,638 / 6,994 / 6,994 | 139,878 | 2-4 | 96 | 11 |
| **Aero-Task** (downstream) | `processed/` | ZBAA, ZBAD, ZSPD, ZSSS | 18,970 / 4,065 / 4,066 | 108,404 | 2-4 | 96 | 11 |

Combined: **248,282 windows**, 4 airports, 11 runway channels, 15-minute sampling
(96 steps = a 24-hour input window).

- Runway cardinality is genuinely variable and preserved per airport: ZSSS 2, ZBAA 3,
  ZBAD 4, ZSPD 4.
- ZBAD appears only in Aero-Task; it is deliberately absent from Aero-Pre2020 so that
  it can serve as the unseen airport for the few-shot transfer protocol.

**Data format**: one `<AIRPORT>_train.npy` per airport, but it is a pickled dict holding
**all three splits** — `{train,val,test}_runway` of shape `(N, num_runways, 96, 11)`, plus
`{split}_exo_categorical`, `{split}_exo_continuous`, `{split}_weather_label`,
`{split}_timestamps`, and the metadata keys (`num_runways`, `window_size`, `stride`,
`runway_feature_names`, `class_weights`, `graph_structure`, ...). The split is in the dict,
not the filename. Runway values are raw physical units (pre-Min-Max), so normalisation is
the caller's job.

A small per-airport subset ships in `subset/` (500 train / 100 val / 100 test windows per
airport) for fast smoke tests: `subset/finetune/` covers the 4 downstream airports and
`subset/pre_train/` the 3 pre-training airports.

## Project Structure

```
AeroWF/
├── run.bat                                 # One-command full training run
├── aerowf/                                 # Local experimental harness
│   ├── config.py                           # Builds the config dict the model/trainer read
│   ├── train.py                            # Training entry point (single stage)
│   ├── run_overnight.py                    # Unattended multi-stage run (paper protocol)
│   ├── two_stage.py                        # Paper Sec 5.1 two-stage protocol, one command
│   ├── imputation.py                       # Paper Sec 5.2 sensor-reliability protocol
│   ├── metrics.py                          # Focal Loss, CSI, per-horizon forecast metrics
│   ├── fewshot.py                          # Paper Sec 5.5 few-shot transfer to ZBAD
│   ├── evaluate_forecast.py                # Persistence / climatology reference points
│   ├── evaluate_supervised.py              # Per-airport, per-class breakdown
│   ├── gates.py                            # Read-only diagnostic gates
│   ├── gates.json                          # Gate results
│   ├── diagnose_imputation.py              # One-off imputation diagnostic
│   └── data/                               # Dataset -> batch-contract adapter layer
│       ├── schema.py                       # Reader for the released .npy artifacts
│       ├── loaders.py                      # Per-airport loaders + subset/split handling
│       ├── dataset.py                      # torch Dataset over the window contract
│       ├── batching.py                     # Variable-cardinality collate
│       ├── forecast.py                     # Forecast windows + horizons
│       ├── labels.py                       # Binary Good-vs-Adverse target
│       └── scaling.py                      # Channel-wise Min-Max scaler
├── models/
│   ├── AirFM/                              # AeroWF model implementation
│   │   ├── unified_model.py                # Main model (UnifiedSeries2Vec)
│   │   ├── unified_trainer.py              # Trainer class (training / eval loop)
│   │   ├── HierarchicalGNN.py              # Hierarchical aggregator
│   │   ├── Attention.py                    # Attention modules
│   │   ├── fft_filter.py                   # FFT utilities
│   │   ├── loss.py                         # Loss functions
│   │   ├── masked.py                       # Masking utilities
│   │   ├── physics_distance.py             # Distance metrics
│   │   ├── soft_dtw_cuda.py                # Soft-DTW implementation
│   │   ├── encoders/
│   │   │   ├── exogenous_encoder.py        # METAR encoder
│   │   │   ├── frets_encoder.py            # Spectral branch
│   │   │   ├── positional_encoding.py      # Positional embeddings
│   │   │   └── transformer_encoder.py      # Temporal branch
│   │   └── fusion/
│   │       └── dual_stream_fusion.py       # Fusion strategies
│   ├── model_factory.py                    # Upstream leftover (see note below)
│   ├── optimizers.py                       # Upstream leftover
│   └── unified_runner.py                   # Upstream leftover
├── utils/                                  # Upstream leftover (args, analysis, helpers)
├── main.py                                 # Upstream leftover entry point
├── subset/                                 # Small per-airport subset
│   ├── finetune/                           # 4 downstream airports
│   └── pre_train/                          # 3 pre-training airports
├── datasets--1yunyi--AeroWF/               # HuggingFace dataset cache
│   ├── blobs/
│   ├── refs/
│   └── snapshots/<revision>/
│       ├── processed/                      # Aero-Task (4 airports)
│       └── processed_2020/                 # Aero-Pre2020 (3 airports)
├── Results/                                # Training output root
├── README.md                               # This file
├── README-zh.md                            # Chinese translation
└── .gitignore
```

**Note on the upstream leftovers.** `main.py`, `utils/`,
`models/model_factory.py`, `models/optimizers.py` and `models/unified_runner.py` are the
original repository's files, kept for reference. They are **not** part of the current
pipeline: `main.py` imports `Dataset.multi_airport_dataset`, which does not exist in this
tree, so it cannot run. `aerowf/train.py` deliberately drives `UnifiedSeries2Vec` +
`UnifiedTrainer` directly instead of `unified_runner.unified_train` (the latter infers the
classifier width from `max(labels)` of a single batch, and its tuple-loader branch drops
the node mask and both exogenous dicts).

## Installation

Requires **Python 3.8** with a CUDA build of PyTorch (the runs in `Results/` were produced
with `py -3.8` on CUDA).

```bash
pip install torch torchvision torchaudio
pip install numpy scipy scikit-learn numba tqdm tensorboard
```

Imports actually exercised by the live code path (`aerowf/` + `models/AirFM/`): `torch`,
`numpy`, `scipy` (`scipy.signal`), `scikit-learn`, `numba` (the Soft-DTW CUDA kernel),
`tqdm` and `torch.utils.tensorboard`.

## Quick Start

### 1. Full training run (paper protocol)

The paper's two-stage protocol and its downstream tasks run as one unattended command.
`run.bat` wraps it with the paths of the checked-in dataset:

```bash
py -3.8 aerowf/run_overnight.py --pre-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed_2020" --task-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed" --device cuda
```

Stages, in order: `pretrain` (unified pre-training on Aero-Pre2020) → `imputation`
(the paper's Rand 25/50/75% + Feature protocol) → `forecast` → `supervised` (binary
Good-vs-Adverse with Focal Loss) → `impute_adapt`. Each stage runs in its own subprocess
with its own log, is skipped if its `metrics.json` already exists, and resumes from its
latest checkpoint if interrupted. Add `--dry-run` to print the plan without training, or
`--summarize-only` to rebuild `summary.md`.

### 2. A single stage

```bash
py -3.8 aerowf/train.py --data-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed" --task-type supervised --epochs 20 --device cuda
```

`--task-type` is one of `unified_pretrain`, `masked_recon`, `forecast`, `supervised`. Useful flags: `--finetune-from <ckpt>` (warm-start on weights only),
`--resume <ckpt>`, `--limit N`, `--no-exo` (disable METAR injection),
`--airports ZBAA,ZBAD,ZSPD,ZSSS`, `--out-dir Results/<run>`.

### 3. Evaluation and diagnostics

```bash
py -3.8 aerowf/evaluate_forecast.py   --run-dir Results/forecast_resid --task-dir <task-dir> --device cuda
py -3.8 aerowf/evaluate_supervised.py --run-dir Results/fixrun        --task-dir <task-dir> --device cuda
py -3.8 aerowf/gates.py               --run-dir Results/overnight     --task-dir <task-dir> --device cuda
py -3.8 aerowf/fewshot.py             --pre-dir <pre-dir> --task-dir <task-dir> --target ZBAD
```

`--run-dir` points at a finished run directory (the scripts pick up its `checkpoints/`
and `config.json`); `--checkpoint` overrides the checkpoint explicitly.
`evaluate_forecast.py` reports persistence and climatology baselines alongside the model,
which is what makes the forecast MAE/RMSE numbers interpretable. `gates.py` is read-only
over existing checkpoints and writes `aerowf/gates.json`.

`aerowf/imputation.py` is the paper's Sec 5.2 protocol as a library
(`evaluate_imputation`), not a CLI script — it is driven as stage 2 of
`run_overnight.py`.

## Training Outputs (`Results/`)

Every run writes `<out-dir>/checkpoints/{best_model.pth,checkpoint_epoch_*.pth}` plus
`config.json`, `metrics.json` and `scaler.json` alongside it.

| Directory | Contents |
|---|---|
| `Results/overnight/` | Full paper-protocol run: the five stages above, each with its own `metrics.json`, plus `logs/*.log` and `summary.md` |
| `Results/forecast_resid/` | Forecast-only retrain of the head as a residual on persistence (early-stopped at epoch 15 of 30) |
| `Results/fixrun/`, `Results/fixrun_noexo/` | Supervised fine-tune pair, with and without METAR injection |
| `Results/fixnoexo_800/`, `Results/fixnoexo_3000/` | Small-sample supervised runs (window counts in each `config.json` → `loader_sizes`) |
| `Results/thresh_eval/` | Threshold-fitting evaluation; no checkpoint |

## Performance

Measured numbers live in the runs under `Results/`: each stage's `metrics.json` holds its
own table, `Results/forecast_resid/baselines.json` and `Results/overnight/summary.md` hold
the reference points, and `aerowf/gates.json` holds the diagnostic gate results.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

We thank the four major international airport hubs (ZBAA, ZBAD, ZSPD, ZSSS) for providing the meteorological data used in this research.
