"""训练耗时校准 —— 只跑几个训练步，实测本机吞吐，外推完整训练时间。

**不训练、不写任何权重、不改任何数据。** 目的只有一个：让"预计要跑多久"这个
数字是实测出来的，而不是拍脑袋估的。

    python scripts/bench_train.py --data_dir <数据目录> --steps 8 --batch_size 16

输出：每步耗时、每样本耗时、单轮（或全程）预计耗时。自动区分 CPU / GPU。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

import numpy as np  # noqa: E402


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} 秒"
    if seconds < 5400:
        return f"{seconds/60:.1f} 分钟"
    return f"{seconds/3600:.1f} 小时"


def main() -> int:
    ap = argparse.ArgumentParser(description="实测训练吞吐并外推总耗时")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--steps", type=int, default=8, help="实测多少个训练步（越大越准）")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20, help="用于外推总时长")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_samples_per_airport", type=int, default=0)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from aic.config import RISK_LEVELS
    from aic.data import NpyWindowSource
    from aic.models import AeroWF

    if args.batch_size < 2:
        ap.error("--batch_size 至少为 2（编码器里有 BatchNorm1d）")

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    print("=" * 74)
    print("  训练耗时校准（只测速，不训练、不落盘）")
    print("=" * 74)
    print(f"  设备        {device}")
    if device.type == "cuda":
        print(f"  GPU         {torch.cuda.get_device_name(0)}")
    print(f"  批大小      {args.batch_size}   实测步数 {args.steps}")

    t0 = time.perf_counter()
    train_src = NpyWindowSource(args.data_dir, split="train", N_max=4,
                                max_samples_per_airport=args.max_samples_per_airport)
    n_train = len(train_src)
    load_s = time.perf_counter() - t0
    print(f"  训练样本    {n_train}  （载入耗时 {human(load_s)}）")

    cfg = train_src.model_config()
    model = AeroWF(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数        {n_params:,}（{n_params/1e6:.2f}M）")

    cat_keys = sorted(train_src.exo_config.get("categorical", {}).keys())
    cont_keys = list(train_src.exo_config.get("continuous", []))

    def collate(batch):
        xs, masks, cats, conts, ys = zip(*batch)
        return (
            torch.stack(xs, 0), torch.stack(masks, 0),
            {k: torch.stack([c[i] for c in cats], 0) for i, k in enumerate(cat_keys)},
            {k: torch.stack([c[i] for c in conts], 0) for i, k in enumerate(cont_keys)},
            torch.stack(ys, 0),
        )

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return n_train

        def __getitem__(self, i):
            w = train_src[i]
            return (
                torch.from_numpy(w.runway), torch.from_numpy(w.node_mask),
                torch.tensor([int(w.exo_categorical.get(k, 0)) for k in cat_keys], dtype=torch.long),
                torch.tensor([float(w.exo_continuous.get(k, 0.0)) for k in cont_keys], dtype=torch.float32),
                torch.tensor(int(w.risk_level), dtype=torch.long),
            )

    loader = DataLoader(DS(), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    crit = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    print(f"\n  热身 1 步（不计入统计）…")
    model.train()
    it = iter(loader)
    x, m, cat, cont, y = next(it)
    logits = model(x.to(device), task="risk",
                   exo_categorical={k: v.to(device) for k, v in cat.items()},
                   exo_continuous={k: v.to(device) for k, v in cont.items()},
                   node_mask=m.to(device))
    loss = crit(logits, y.to(device))
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()

    print(f"  实测 {args.steps} 步…")
    times = []
    for _ in range(args.steps):
        x, m, cat, cont, y = next(it)
        t = time.perf_counter()
        logits = model(x.to(device), task="risk",
                       exo_categorical={k: v.to(device) for k, v in cat.items()},
                       exo_continuous={k: v.to(device) for k, v in cont.items()},
                       node_mask=m.to(device))
        loss = crit(logits, y.to(device))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)

    arr = np.array(times)
    step_s = float(np.median(arr))
    per_sample_ms = step_s / args.batch_size * 1000
    steps_per_epoch = int(np.ceil(n_train / args.batch_size))
    epoch_s = step_s * steps_per_epoch
    # 训练之后每轮还要跑一次验证
    val_src = NpyWindowSource(args.data_dir, split="val", N_max=4,
                              max_samples_per_airport=args.max_samples_per_airport,
                              bounds=train_src.normalizer)
    val_steps = int(np.ceil(len(val_src) / args.batch_size))
    val_s = step_s * val_steps * 0.45      # 前向 only，比训练步便宜
    total_s = (epoch_s + val_s) * args.epochs

    print("\n" + "=" * 74)
    print("  实测结果")
    print("=" * 74)
    print(f"  单步中位耗时     {step_s*1000:.0f} ms   （min {arr.min()*1000:.0f} / max {arr.max()*1000:.0f} ms）")
    print(f"  每样本           {per_sample_ms:.1f} ms")
    print(f"  每轮步数         {steps_per_epoch} 训练 + {val_steps} 验证")
    print(f"  单轮预计         {human(epoch_s + val_s)}")
    print(f"  {args.epochs} 轮预计       {human(total_s)}")
    print(f"\n  验证集样本       {len(val_src)}")
    print("  ⚠ 首次运行会有额外开销：数据载入、bounds 拟合、首轮稍慢。")
    print("  ⚠ 训练脚本支持断点续训（--resume），中断了可以接着跑，不会白费。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
