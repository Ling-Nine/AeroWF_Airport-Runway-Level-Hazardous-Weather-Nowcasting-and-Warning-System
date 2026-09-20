"""One-click TEST evaluation that reuses the exact training path.

It imports `RiskWindowDataset`, `make_collate`, and `evaluate` from
`scripts/train.py`, then runs only forward evaluation on the requested split
using a saved checkpoint. No training, no new inference abstraction.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from aic.data import ChannelMinMax, NpyWindowSource
from aic.eval import format_report
from aic.models import AeroWF


def _load_train_module():
    path = ROOT / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("aic_train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.datetime64):
        return str(obj)
    return str(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a saved AeroWF risk checkpoint")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--bounds", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max_samples_per_airport", type=int, default=0)
    args = ap.parse_args()

    checkpoint = str(Path(args.checkpoint).resolve())
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"checkpoint 不存在：{checkpoint}")

    bounds = ChannelMinMax.load(args.bounds) if args.bounds else None
    if args.split != "train" and bounds is None:
        print("WARNING: 未提供训练集 bounds，验证/测试集将自行拟合，存在信息泄漏。", file=sys.stderr)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    print("=" * 78)
    print("加载测试数据")
    print("=" * 78)
    source = NpyWindowSource(
        args.data_dir,
        split=args.split,
        N_max=4,
        max_samples_per_airport=args.max_samples_per_airport,
        normalize=True,
        bounds=bounds,
        verbose=True,
    )

    print()
    print("加载模型")
    model = AeroWF.load(checkpoint, map_location="cpu").to(device)
    model.eval()

    train_module = _load_train_module()
    cat_keys = sorted(source.exo_config.get("categorical", {}).keys())
    cont_keys = list(source.exo_config.get("continuous", []))
    dataset = train_module.RiskWindowDataset(source)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=train_module.make_collate(cat_keys, cont_keys),
    )

    print(f"[eval] split={args.split}  device={device}  batch_size={args.batch_size}")
    print(f"[eval] checkpoint={checkpoint}")
    print(f"[eval] bounds={args.bounds or '(none)'}")

    started = time.perf_counter()
    report = train_module.evaluate(model, loader, device, model.cfg.num_risk_classes)
    elapsed = time.perf_counter() - started

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": args.split,
        "data_dir": str(Path(args.data_dir).resolve()),
        "checkpoint": checkpoint,
        "bounds": str(Path(args.bounds).resolve()) if args.bounds else None,
        "batch_size": int(args.batch_size),
        "device": str(device),
        "num_samples": int(report["n"]),
        "elapsed_seconds": round(float(elapsed), 3),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "source": source.describe(),
        "model": {
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
            "fingerprint": model.cfg.fingerprint(),
        },
        "report": report,
    }

    print("\n" + "=" * 78)
    print(format_report(report))
    print("=" * 78)

    out_path = Path(args.out) if args.out else (ROOT / "validation_results" / "test_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_jsonable),
        encoding="utf-8",
    )
    print(f"\n[result] {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())