"""Paper Sec 5.5 few-shot transfer to an unseen airport, as one command.

Protocol, quoted from the paper:

    "The model was pre-trained on source airports (ZBAA, ZSPD, ZSSS) and
     transferred to a completely unseen target airport (ZBAD). We benchmark
     AeroWF against strong baselines, fine-tuning them on 10%, 30%, and 60% of
     the target data."   -- and the reported metric is RMSE at Horizon 8.

So the target airport must be **completely absent from pre-training** (its absence
from Aero-Pre2020 is why the dataset ships only three airports there), and the
adaptation stage sees only a fraction of the target's *training* windows while
evaluating on the full held-out split.

This driver runs stage 1 once and then the ratio sweep, printing the H=8 RMSE
table the paper's Figure 3 shows.

Usage:
    py aerowf/fewshot.py --pre-dir <.../processed_2020> --task-dir <.../processed> \
        --target ZBAD --ratios 0.1,0.3,0.6 --epochs-pretrain 2 --epochs-task 2 --limit 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.train import main as train_main

#: The paper's sweep.
DEFAULT_RATIOS = (0.10, 0.30, 0.60)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroWF few-shot transfer to an unseen airport (paper Sec 5.5)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pre-dir", required=True,
                        help="Aero-Pre2020 directory (ZBAA/ZSPD/ZSSS; target must be absent)")
    parser.add_argument("--task-dir", required=True, help="directory holding the target airport")
    parser.add_argument("--target", default="ZBAD",
                        help="unseen target airport; must NOT appear in --pre-dir")
    parser.add_argument("--ratios", default=",".join(str(r) for r in DEFAULT_RATIOS),
                        help="fractions of the target's train split to fine-tune on")
    parser.add_argument("--task-type", default="forecast", choices=("forecast", "supervised"))
    parser.add_argument("--horizon", type=int, default=8,
                        help="horizon reported in the table (the paper reports H=8)")
    parser.add_argument("--out-dir", default="Results/fewshot")
    parser.add_argument("--epochs-pretrain", type=int, default=100)
    parser.add_argument("--epochs-task", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-pretrain", action="store_true")
    # Unknown flags pass through to aerowf/train.py (ablation switches,
    # --scale-channels, ...); train.py parses strictly so typos still error.
    return parser.parse_known_args(argv)


def _common(args, extra) -> list[str]:
    flags = ["--batch-size", str(args.batch_size), "--seed", str(args.seed)]
    if args.device:
        flags += ["--device", args.device]
    if args.limit is not None:
        flags += ["--limit", str(args.limit)]
    return flags + list(extra)


def _read_horizon_rmse(out_dir: str, horizon: int) -> float | None:
    metrics_path = os.path.join(out_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    rows = metrics.get("forecast")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if int(row.get("horizon", -1)) == horizon:
            return float(row["rmse"])
    return None


def main(argv=None) -> int:
    args, extra = parse_args(argv)
    ratios = [float(part) for part in str(args.ratios).split(",") if part.strip()]
    target = args.target.strip().upper()

    # Guard the core requirement: the target must be genuinely unseen.
    if os.path.isdir(args.pre_dir):
        present = sorted(
            name for name in os.listdir(args.pre_dir) if name.startswith(target)
        )
        if present:
            print(f"[fewshot] ABORT: target {target} is present in --pre-dir "
                  f"({present}). The unseen-airport protocol requires its absence.")
            return 1

    pretrain_out = os.path.join(args.out_dir, "pretrain")
    pretrain_ckpt = os.path.join(pretrain_out, "checkpoints", "best_model.pth")

    print("#" * 78)
    print(f"# Stage 1: pre-train on source airports (target {target} absent from the data)")
    print("#" * 78)
    if args.skip_pretrain and os.path.exists(pretrain_ckpt):
        print(f"[fewshot] reusing stage-1 checkpoint: {pretrain_ckpt}")
    else:
        status = train_main([
            "--data-dir", args.pre_dir, "--airports", "all",
            "--task-type", "unified_pretrain",
            "--epochs", str(args.epochs_pretrain),
            "--out-dir", pretrain_out, *_common(args, extra),
        ])
        if status != 0 or not os.path.exists(pretrain_ckpt):
            print("[fewshot] stage 1 failed to produce a checkpoint; aborting.")
            return 1

    print()
    print("#" * 78)
    print(f"# Stage 2: fine-tune on {target} only, at {ratios} of its train split")
    print("#" * 78)
    results: list[tuple[float, float | None]] = []
    for ratio in ratios:
        run_dir = os.path.join(args.out_dir, f"{target}_{int(ratio * 100):02d}pct")
        print()
        print(f"--- ratio {ratio:.0%} -> {run_dir} ---")
        status = train_main([
            "--data-dir", args.task_dir,
            "--airports", target,                     # <-- evaluation airport only
            "--task-type", args.task_type,
            "--epochs", str(args.epochs_task),
            "--train-fraction", str(ratio),           # <-- target train split only
            "--out-dir", run_dir,
            "--finetune-from", pretrain_ckpt,
            *_common(args, extra),
        ])
        if status != 0:
            return status
        results.append((ratio, _read_horizon_rmse(run_dir, args.horizon)))

    print()
    print("=" * 62)
    print(f"Few-shot transfer to unseen {target}  "
          f"|  {args.task_type} RMSE at H={args.horizon}")
    print("=" * 62)
    print(f"  {'target train data':>18} {'RMSE':>12}")
    for ratio, rmse in results:
        shown = f"{rmse:.4f}" if rmse is not None else "n/a"
        print(f"  {ratio:>17.0%} {shown:>12}")
    print()
    print("Paper Figure 3 reference (AeroWF): ~1.0575 at the 60% ratio. Numbers are only")
    print("comparable if the scaling and evaluation window match, which the paper does not state.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
