"""从**训练集**拟合归一化 bounds 并落盘。

口径（见 `aic/data/preprocess.py`）：bounds 只能从训练集推导，再复用到 val/test，
否则测试集信息会泄漏进统计量。完整数据集每个机场文件里同时含 train/val/test 三段，
本脚本**只读 train 段**，逐机场求极值后汇总。

    python scripts/fit_bounds.py --data_dir <数据集>/processed --out weights/bounds_full.json
    python scripts/fit_bounds.py --data_dir subset/finetune --out weights/bounds_subset.json

内存友好：逐个文件读、只保留 (R, T, C) 的真实跑道切片，算完即释放。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

import numpy as np  # noqa: E402

from aic.config import RUNWAY_FEATURES  # noqa: E402
from aic.data.preprocess import ChannelMinMax  # noqa: E402


def fit_one(path: str) -> tuple:
    """返回 (x_min, x_max, 统计信息)。只统计真实跑道节点。"""
    blob = np.load(path, allow_pickle=True).item()
    key = "train_runway"
    if key not in blob:
        raise KeyError(f"{path} 里没有 {key}")
    runway = np.asarray(blob[key], dtype=np.float64)      # (N, R, T, C)
    num = int(blob.get("num_runways", runway.shape[1]))
    a = runway[:, :num, :, :]                             # 只取真实跑道
    info = {
        "file": os.path.basename(path),
        "samples": int(a.shape[0]),
        "runways": num,
        "steps": int(a.shape[2]),
        "channels": int(a.shape[3]),
    }
    flat = a.reshape(-1, a.shape[-1])
    mn, mx = flat.min(axis=0), flat.max(axis=0)
    del blob, runway, a, flat
    return mn, mx, info


def main() -> int:
    p = argparse.ArgumentParser(description="从训练集拟合通道 Min-Max bounds")
    p.add_argument("--data_dir", required=True, help="含 <ICAO>_train.npy 的目录")
    p.add_argument("--out", required=True, help="输出 JSON 路径")
    p.add_argument("--airports", default="", help="逗号分隔；默认自动发现")
    args = p.parse_args()

    entries = sorted(e for e in os.listdir(args.data_dir) if e.endswith("_train.npy"))
    airports = ([a.strip().upper() for a in args.airports.split(",") if a.strip()]
                or sorted({e.split("_")[0] for e in entries}))
    if not airports:
        print(f"在 {args.data_dir} 下没找到 *_train.npy")
        return 1

    mins, maxs, infos = [], [], []
    for icao in airports:
        path = os.path.join(args.data_dir, f"{icao}_train.npy")
        if not os.path.isfile(path):
            print(f"[跳过] {icao}: 没有 {path}")
            continue
        mn, mx, info = fit_one(path)
        mins.append(mn)
        maxs.append(mx)
        infos.append({"icao": icao, **info})
        print(f"[拟合] {icao}: {info['samples']} 样本 × {info['runways']} 跑道")

    if not mins:
        print("没有任何可拟合的文件")
        return 1

    x_min = np.min(np.stack(mins, axis=0), axis=0)
    x_max = np.max(np.stack(maxs, axis=0), axis=0)

    cm = ChannelMinMax()
    cm.x_min, cm.x_max = x_min, x_max
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    cm.save(args.out)

    print(f"\n=== 各通道 bounds（来自 {len(infos)} 个机场的 train 段）===")
    width = max(len(n) for n in RUNWAY_FEATURES)
    for j, name in enumerate(RUNWAY_FEATURES):
        print(f"  {name:<{width}}  [{x_min[j]:>14.4f}, {x_max[j]:>14.4f}]  span={x_max[j]-x_min[j]:.4f}")
    print(f"\n已写入 {args.out}")

    # 与已有 bounds 对比（若存在），便于发现口径漂移
    ref = os.path.join("weights", "bounds.json")
    if os.path.isfile(ref) and os.path.abspath(ref) != os.path.abspath(args.out):
        old = ChannelMinMax.load(ref)
        print(f"\n=== 与 {ref} 的差异（有差异说明统计样本不同，不是错误）===")
        for j, name in enumerate(RUNWAY_FEATURES):
            d_lo = float(x_min[j] - old.x_min[j])
            d_hi = float(x_max[j] - old.x_max[j])
            flag = "  ← 差异较大" if (abs(d_lo) > 0.05 * max(1e-9, old.x_max[j] - old.x_min[j])
                                      or abs(d_hi) > 0.05 * max(1e-9, old.x_max[j] - old.x_min[j])) else ""
            print(f"  {name:<{width}}  Δmin={d_lo:+12.3f}  Δmax={d_hi:+12.3f}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
