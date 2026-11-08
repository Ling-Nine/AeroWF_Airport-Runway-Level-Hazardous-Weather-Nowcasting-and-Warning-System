"""Unattended full training run: paper's two-stage protocol, several downstream tasks.

Runs as a sequence of isolated stages, each in its own subprocess with its own log
file, so one stage crashing does not take the night down with it. A stage whose
``metrics.json`` already exists is skipped, and a stage interrupted mid-run is
resumed from its latest safety checkpoint -- re-running the same command just
continues.

Stages (default order):
    1 pretrain      unified_pretrain on Aero-Pre2020 (ZBAA/ZSPD/ZSSS; ZBAD held out)
    2 imputation    the paper's Rand 25/50/75% + Feature protocol, run on the
                    PRE-TRAINED weights (--epochs 0) -- this is the imputation
                    column of the paper's Table 3
    3 forecast      Aero-Task, warm-started from stage 1
    4 supervised    Aero-Task, binary Good-vs-Adverse with Focal Loss, warm-started
    5 impute_adapt  masked_recon adaptation on Aero-Task + the protocol again

Everything lands under --out-dir:
    <out>/<stage>/            checkpoints, config.json, metrics.json, scaler.json
    <out>/logs/<stage>.log    stdout + the trainer's per-epoch lines
    <out>/logs/master.log     stage boundaries, durations, exit codes
    <out>/summary.md          written at the end (or by --summarize-only)

Usage (run under the CUDA interpreter):
    py -3.8 aerowf/run_overnight.py --pre-dir <.../processed_2020> \
        --task-dir <.../processed> --device cuda

    py -3.8 aerowf/run_overnight.py ... --dry-run     # print the plan + estimate
    py -3.8 aerowf/run_overnight.py ... --summarize-only
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train.py")

#: Measured on an RTX 4060 Laptop (batch 32, GPU): minutes per epoch.
MINUTES_PER_EPOCH = {
    "pretrain": 8.2,        # pre2020 97,914 samples, includes the SoftDTW prior
    "forecast": 2.4,
    "supervised": 2.7,
    "impute_adapt": 3.6,
    "imputation": 0.5,      # evaluation only, no training
}

DEFAULT_STAGES = ("pretrain", "imputation", "forecast", "supervised", "impute_adapt")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AeroWF unattended full training run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pre-dir", required=True, help="Aero-Pre2020 directory")
    p.add_argument("--task-dir", required=True, help="Aero-Task directory")
    p.add_argument("--out-dir", default="Results/overnight")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32,
                   help="32 matches the paper's Table 5 and keeps the O(B^2) SoftDTW cost low")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES),
                   help="comma-separated subset to run, in order")
    p.add_argument("--force", action="store_true",
                   help="re-run stages that already produced metrics.json")
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    p.add_argument("--summarize-only", action="store_true",
                   help="skip training, just (re)write summary.md from existing results")

    # Epoch budgets, sized so the default plan lands near 8.5 hours.
    p.add_argument("--epochs-pretrain", type=int, default=40)
    p.add_argument("--epochs-forecast", type=int, default=30)
    p.add_argument("--epochs-supervised", type=int, default=20)
    p.add_argument("--epochs-impute-adapt", type=int, default=10)

    p.add_argument("--save-every", type=int, default=2,
                   help="safety-checkpoint interval; 2 keeps crash losses to ~17 min "
                        "on the pretrain stage")
    p.add_argument("--limit", type=int, default=None,
                   help="cap samples per split -- for smoke-testing this driver, not for real runs")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--no-scale", action="store_true",
                   help="disable the Min-Max scaler (only if the run space allows raw units)")
    p.add_argument("--scale-channels", default="physical", choices=["physical", "all"])
    p.add_argument("--focal-alpha", default="0.75,0.25",
                   help="per-class Focal alpha; the 96/4 split needs a per-class pair, "
                        "a scalar only rescales the loss")
    return p.parse_args(argv)


def estimate(stages, args) -> float:
    """Rough minutes for the requested plan, from the measured per-epoch costs."""
    budget = {
        "pretrain": args.epochs_pretrain,
        "forecast": args.epochs_forecast,
        "supervised": args.epochs_supervised,
        "impute_adapt": args.epochs_impute_adapt,
        "imputation": 1,
    }
    return sum(MINUTES_PER_EPOCH[s] * budget.get(s, 1) for s in stages)


def latest_checkpoint(stage_dir: str) -> str | None:
    """Newest of checkpoint_epoch_N.pth / best_model.pth, or None."""
    candidates = glob.glob(os.path.join(stage_dir, "checkpoints", "checkpoint_epoch_*.pth"))

    def epoch_of(path):
        match = re.search(r"checkpoint_epoch_(\d+)\.pth$", path)
        return int(match.group(1)) if match else -1

    if candidates:
        return max(candidates, key=epoch_of)
    best = os.path.join(stage_dir, "checkpoints", "best_model.pth")
    return best if os.path.exists(best) else None


def build_stage_args(stage, args, out_dir, pretrain_ckpt) -> list[str]:
    common = [
        "--batch-size", str(args.batch_size),
        "--seed", str(args.seed),
        "--device", args.device,
        "--save-every", str(args.save_every),
        "--patience", str(args.patience),
    ]
    if args.no_scale:
        common.append("--no-scale")
    common += ["--scale-channels", args.scale_channels]
    if args.limit is not None:
        common += ["--limit", str(args.limit)]

    if stage == "pretrain":
        return [
            "--data-dir", args.pre_dir, "--airports", "all",
            "--task-type", "unified_pretrain",
            "--epochs", str(args.epochs_pretrain),
            "--out-dir", out_dir,
            *common,
        ]

    warm = ["--finetune-from", pretrain_ckpt] if pretrain_ckpt else []

    if stage == "imputation":
        # Evaluate the PRE-TRAINED weights, no training (numba/SoftDTW untouched).
        return [
            "--data-dir", args.task_dir, "--airports", "all",
            "--task-type", "masked_recon", "--epochs", "0",
            "--out-dir", out_dir, *warm, *common,
        ]
    if stage == "forecast":
        return [
            "--data-dir", args.task_dir, "--airports", "all",
            "--task-type", "forecast", "--epochs", str(args.epochs_forecast),
            "--out-dir", out_dir, *warm, *common,
        ]
    if stage == "supervised":
        return [
            "--data-dir", args.task_dir, "--airports", "all",
            "--task-type", "supervised", "--epochs", str(args.epochs_supervised),
            "--focal-alpha", args.focal_alpha,
            "--out-dir", out_dir, *warm, *common,
        ]
    if stage == "impute_adapt":
        return [
            "--data-dir", args.task_dir, "--airports", "all",
            "--task-type", "masked_recon", "--epochs", str(args.epochs_impute_adapt),
            "--out-dir", out_dir, *warm, *common,
        ]
    raise ValueError(f"unknown stage {stage!r}")


def summarize(out_dir: str, stages) -> str:
    """Write summary.md from each stage's artifacts; return the markdown."""
    lines = [
        f"# AeroWF overnight run",
        f"",
        f"Generated: {_dt.datetime.now().isoformat(timespec='seconds')}",
        f"",
    ]
    for stage in stages:
        stage_dir = os.path.join(out_dir, stage)
        metrics_path = os.path.join(stage_dir, "metrics.json")
        lines.append(f"## {stage}")
        lines.append("")
        if not os.path.exists(metrics_path):
            lines.append("_no metrics.json -- stage did not finish_")
            lines.append("")
            continue
        with open(metrics_path, "r", encoding="utf-8") as handle:
            m = json.load(handle)
        params = m.get("parameters")
        params_note = f"  params: {params:,}" if isinstance(params, int) else ""
        lines.append(f"- task: `{m.get('task_type')}`  device: `{m.get('device')}`{params_note}")
        lines.append(f"- epochs requested: {m.get('epochs_requested')}  "
                     f"wall time: {m.get('seconds')}s  loaders: {m.get('loader_sizes')}")
        if m.get("train_fraction") is not None:
            lines.append(f"- train_fraction: {m['train_fraction']}")
        if m.get("mse_floor") is not None:
            lines.append(f"- mean-predictor MSE floor (scaled space) = {m['mse_floor']:.4f} "
                         f"-- any reconstruction MSE is only meaningful against this")

        if m.get("forecast"):
            lines.append("")
            lines.append("| horizon | MAE | RMSE | n | units |")
            lines.append("|---|---|---|---|---|")
            for row in m["forecast"]:
                lines.append(f"| T+{row['horizon']} | {row['mae']:.4f} | {row['rmse']:.4f} "
                             f"| {row['n']} | {row.get('units', '')} |")
        if m.get("imputation"):
            lines.append("")
            lines.append("| setting | MSE | RMSE | RMSE(phys ch) | RMSE(cyc ch) |")
            lines.append("|---|---|---|---|---|")
            for row in m["imputation"]:
                g = row["groups"]
                lines.append(f"| {row['setting']} | {row['mse']:.4f} | {row['rmse']:.4f} "
                             f"| {g['physical']['rmse']:.4f} | {g['cyclical']['rmse']:.4f} |")
        if m.get("classification"):
            lines.append("")
            for key, value in m["classification"].items():
                shown = f"{value:.4f}" if isinstance(value, float) else value
                lines.append(f"- {key}: {shown}")
        if m.get("linear_probe"):
            lines.append("")
            lines.append(f"- linear probe: {m['linear_probe']}")
        if m.get("best_val_metric") is not None:
            lines.append(f"- best val metric: {m['best_val_metric']:.6f}")
        lines.append("")

    text = "\n".join(lines)
    path = os.path.join(out_dir, "summary.md")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for stage in stages:
        if stage not in DEFAULT_STAGES:
            raise SystemExit(f"unknown stage {stage!r}; choose from {DEFAULT_STAGES}")

    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    master = open(os.path.join(log_dir, "master.log"), "a", encoding="utf-8")

    def note(message: str) -> None:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} {message}"
        print(line, flush=True)
        master.write(line + "\n")
        master.flush()

    note("=" * 74)
    note(f"run_overnight start  stages={stages}  device={args.device}")
    note(f"  pre-dir={args.pre_dir}")
    note(f"  task-dir={args.task_dir}")
    note(f"  out-dir={args.out_dir}  batch={args.batch_size}  save_every={args.save_every}")
    note(f"  estimated wall time: {estimate(stages, args) / 60:.1f} h "
         f"(from measured per-epoch costs; ignore any stage already cached)")
    note("=" * 74)

    if args.summarize_only or args.dry_run:
        if args.summarize_only:
            note(f"summary -> {summarize(args.out_dir, stages)}")
        master.close()
        return 0

    pre_stage = os.path.join(args.out_dir, "pretrain")
    pretrain_ckpt = os.path.join(pre_stage, "checkpoints", "best_model.pth")

    failures = []
    try:
        for stage in stages:
            stage_dir = os.path.join(args.out_dir, stage)
            stage_log = os.path.join(log_dir, f"{stage}.log")
            metrics_path = os.path.join(stage_dir, "metrics.json")

            if os.path.exists(metrics_path) and not args.force:
                note(f"[{stage}] cached (metrics.json exists) -- skipping")
                continue

            if stage != "pretrain" and not os.path.exists(pretrain_ckpt):
                note(f"[{stage}] WARNING: no pre-training checkpoint at {pretrain_ckpt}; "
                     f"running WITHOUT the paper's warm start")

            warm_ckpt = pretrain_ckpt if os.path.exists(pretrain_ckpt) else None
            stage_argv = build_stage_args(stage, args, stage_dir, warm_ckpt)

            resume = None if args.force else latest_checkpoint(stage_dir)
            if resume and not os.path.exists(os.path.join(stage_dir, "metrics.json")):
                # Resuming: keep the same total --epochs so the LR schedule lines up.
                stage_argv += ["--resume", resume]
                note(f"[{stage}] resuming from {os.path.basename(resume)}")

            stage_argv += ["--log-file", stage_log]

            note(f"[{stage}] start  -> {stage_log}")
            started = time.time()
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            with open(stage_log, "a", encoding="utf-8") as handle:
                handle.write(f"\n{'=' * 70}\n{_dt.datetime.now()} stage={stage} "
                             f"argv={stage_argv}\n{'=' * 70}\n")
                handle.flush()
                completed = subprocess.run(
                    [sys.executable, TRAIN, *stage_argv],
                    stdout=handle, stderr=subprocess.STDOUT, env=env,
                )
            elapsed = time.time() - started
            status = "ok" if completed.returncode == 0 else f"FAILED rc={completed.returncode}"
            if completed.returncode != 0:
                failures.append(stage)
            note(f"[{stage}] {status}  {elapsed / 60:.1f} min")
    except KeyboardInterrupt:
        note("interrupted by user; re-run the same command to continue from the "
             "latest safety checkpoint")
        failures.append("interrupted")
    finally:
        try:
            path = summarize(args.out_dir, stages)
            note(f"summary -> {path}")
        except Exception as exc:
            note(f"could not write summary: {type(exc).__name__}: {exc}")
        note(f"run_overnight done  failures={failures or 'none'}")
        master.close()

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
