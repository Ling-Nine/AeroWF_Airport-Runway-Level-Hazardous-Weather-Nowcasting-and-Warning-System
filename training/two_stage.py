"""Paper Sec 5.1 two-stage protocol, as one command.

Stage 1  **Geometric-consistent pre-training** on Aero-Pre2020
         (ZBAA / ZSPD / ZSSS, 2020). ZBAD is deliberately excluded so it can act
         as an unseen airport.
Stage 2  **Downstream adaptation** to Aero-Task (all four airports, 2025),
         warm-started from stage 1's best checkpoint.

Stage 2 deliberately uses `--finetune-from` (weights only) rather than `--resume`:
the task head and the classifier width differ between stages, so only the encoder
weights carry over, and the optimizer/LR schedule must start fresh.

Pre-training batch size defaults to 32 rather than 96 because the SoftDTW
alignment prior costs O(B^2) pair evaluations per batch (~1.06 ms per pair here,
so ~5.4 s/batch at B=96 versus ~0.6 s/batch at B=32). Table 5 of the paper reports
batch 32, so the cheaper setting is also the paper-supported one.

Usage:
    py aerowf/two_stage.py --pre-dir <.../processed_2020> --task-dir <.../processed> \
        --task-type forecast --epochs-pretrain 2 --epochs-task 2 --limit 300
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.train import main as train_main

#: Tasks that make sense for the adaptation stage (pre-training is stage 1's job).
DOWNSTREAM_TASKS = ("supervised", "forecast", "masked_recon")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroWF two-stage pre-train -> adapt pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pre-dir", required=True,
                        help="Aero-Pre2020 directory (ZBAA/ZSPD/ZSSS; no ZBAD)")
    parser.add_argument("--task-dir", required=True,
                        help="Aero-Task directory (all four airports)")
    parser.add_argument("--task-type", default="forecast", choices=DOWNSTREAM_TASKS,
                        help="stage-2 task")
    parser.add_argument("--out-dir", default="Results/two_stage")
    parser.add_argument("--epochs-pretrain", type=int, default=100)
    parser.add_argument("--epochs-task", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="used for both stages; 32 matches the paper's Table 5 and keeps "
                             "the O(B^2) SoftDTW cost at ~0.6 s/batch")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke runs")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-pretrain", action="store_true",
                        help="reuse an existing stage-1 checkpoint instead of retraining")
    # Unknown flags pass through to aerowf/train.py, so the drivers stay
    # composable with its ablation switches (--no-frequency, --no-exo, ...) and
    # with --scale-channels. train.py parses strictly, so a typo still errors.
    return parser.parse_known_args(argv)


def _common(args, extra) -> list[str]:
    flags = ["--batch-size", str(args.batch_size), "--seed", str(args.seed)]
    if args.device:
        flags += ["--device", args.device]
    if args.limit is not None:
        flags += ["--limit", str(args.limit)]
    return flags + list(extra)


def main(argv=None) -> int:
    args, extra = parse_args(argv)

    pretrain_out = os.path.join(args.out_dir, "pretrain")
    task_out = os.path.join(args.out_dir, "task")
    pretrain_ckpt = os.path.join(pretrain_out, "checkpoints", "best_model.pth")

    print("#" * 78)
    print("# Stage 1 / 2  pre-train on Aero-Pre2020  (no ZBAD -> unseen-airport transfer)")
    print("#" * 78)
    if args.skip_pretrain and os.path.exists(pretrain_ckpt):
        print(f"[two-stage] reusing stage-1 checkpoint: {pretrain_ckpt}")
    else:
        status = train_main([
            "--data-dir", args.pre_dir,
            "--airports", "all",
            "--task-type", "unified_pretrain",
            "--epochs", str(args.epochs_pretrain),
            "--out-dir", pretrain_out,
            *_common(args, extra),
        ])
        if status != 0:
            return status
        if not os.path.exists(pretrain_ckpt):
            print(f"[two-stage] stage 1 produced no checkpoint at {pretrain_ckpt}; "
                  f"stage 2 would be trained from scratch. Aborting.")
            return 1

    print()
    print("#" * 78)
    print(f"# Stage 2 / 2  adapt to Aero-Task  (task={args.task_type}, "
          f"warm-started from stage 1)")
    print("#" * 78)
    return train_main([
        "--data-dir", args.task_dir,
        "--airports", "all",
        "--task-type", args.task_type,
        "--epochs", str(args.epochs_task),
        "--out-dir", task_out,
        "--finetune-from", pretrain_ckpt,
        *_common(args, extra),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
