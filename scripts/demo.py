"""演示入口 —— 跑道级危险天气临近预警系统。

三种用法：

1. 快速联调（随机权重，只看链路是否通）：

       python scripts/demo.py --data_dir subset/finetune --limit 5

2. 用训练好的权重出预警：

       python scripts/demo.py --data_dir subset/finetune \\
           --checkpoint weights/risk_best.pth --airport ZBAA --limit 20

3. 回放一段时间（演示视频的主线）：

       python scripts/demo.py --data_dir subset/finetune \\
           --checkpoint weights/risk_best.pth --replay ZBAA --limit 40

加 `--json` 输出机器可读结果，加 `--no-color` 关闭终端配色。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aic.config import SystemConfig
from aic.system import WarningPipeline, build_pipeline


def parse_args():
    p = argparse.ArgumentParser(description="跑道级危险天气临近预警系统 · 演示入口")
    p.add_argument("--data_dir", required=True, help="数据目录（含 *.npy）")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--checkpoint", default="", help="模型权重；留空则随机初始化（仅联调）")
    p.add_argument("--airport", default="", help="只看某个机场，如 ZBAA")
    p.add_argument("--limit", type=int, default=5, help="最多展示多少条")
    p.add_argument("--batch_size", type=int, default=1, help="前向批大小；在线时延口径用 1")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--max_samples_per_airport", type=int, default=0)
    p.add_argument("--bounds", default="",
                   help="训练时落盘的 bounds.json；val/test 上评估时必填，避免归一化泄漏")
    p.add_argument("--replay", default="", help="回放模式：指定机场四字码，按时间顺序输出")
    p.add_argument("--replay_start", default="", help="回放起始时刻，如 2025-10-27T20:00")
    p.add_argument("--replay_end", default="", help="回放结束时刻，如 2025-10-28T06:00")
    p.add_argument("--json", action="store_true", help="输出 JSON 而非终端渲染")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--describe", action="store_true", help="只打印数据源/模型信息")
    return p.parse_args()


def main():
    args = parse_args()
    airport = args.airport or None

    pipeline = build_pipeline(
        data_dir=args.data_dir,
        split=args.split,
        checkpoint=args.checkpoint or None,
        airports=[airport] if airport else None,
        max_samples_per_airport=args.max_samples_per_airport,
        device=args.device,
        batch_size=args.batch_size,
        config=SystemConfig(checkpoint=args.checkpoint or ""),
        bounds_path=args.bounds or None,
    )

    if args.describe:
        print(json.dumps(pipeline.describe(), ensure_ascii=False, indent=2))
        return

    if args.replay:
        import numpy as _np
        start = _np.datetime64(args.replay_start) if args.replay_start else None
        end = _np.datetime64(args.replay_end) if args.replay_end else None
        preds = pipeline.replay(args.replay, start=start, end=end,
                                limit=args.limit, batch_size=args.batch_size)
    else:
        preds = pipeline.run(limit=args.limit, airport=airport)

    if not preds:
        print("没有任何预测结果 —— 检查 --airport / --split / --data_dir 是否匹配。")
        return

    if args.json:
        print(json.dumps(
            {
                "predictions": [p.summary() for p in preds],
                "latency": pipeline.latency_stats(preds),
            },
            ensure_ascii=False, indent=2,
        ))
        return

    print(WarningPipeline.render(preds, use_color=not args.no_color))
    print()
    stats = pipeline.latency_stats(preds)
    print("端到端时延： " + "  ".join(
        f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()
    ))

    if not args.checkpoint:
        print()
        warnings.warn(
            "本次使用随机初始化权重，以上等级与概率无任何意义。"
            "请先跑 scripts/train.py 产出权重后加 --checkpoint 重跑。",
            stacklevel=1,
        )


if __name__ == "__main__":
    main()
