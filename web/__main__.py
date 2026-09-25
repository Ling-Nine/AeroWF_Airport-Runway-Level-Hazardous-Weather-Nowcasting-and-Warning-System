"""看板服务入口。

    python -m web --data-dir data/finetune --split test

解释器：本机 `python` = 3.8.10 + torch 2.1.0+cu118 + CUDA，与训练端用的 `py -3.8`
是**同一个**。`py`（不带版本号）指向 3.13 且没有 torch，故一律用 `python -m web`。

权重默认取 `model/airfm/weights/`：`risk.pth`（分类头）+ `forecast.pth`（预报头）。
两个头分装在两个 checkpoint 里（分两阶段训练），推理时各司其职。
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

# 允许 `python web/__main__.py` 与 `python -m web` 两种调用方式
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.risk import RiskThresholds  # noqa: E402  (需在上面 sys.path 之后)

DEFAULT_WEIGHTS = os.path.join("model", "airfm", "weights")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m web",
                                description="AIC · 跑道级危险天气临近预警看板")
    p.add_argument("--data-dir", default="data/finetune", help="数据目录（含 *.npy）")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--checkpoint", default=os.path.join(DEFAULT_WEIGHTS, "risk.pth"),
                   help="风险分类头权重")
    p.add_argument("--forecast-checkpoint",
                   default=os.path.join(DEFAULT_WEIGHTS, "forecast.pth"),
                   help="风场预报头权重")
    p.add_argument("--bounds", default=os.path.join(DEFAULT_WEIGHTS, "bounds.json"),
                   help="训练集落盘的归一化参数（缺了预报无法反算成 m/s）")
    p.add_argument("--airports", default="", help="只看某些机场，逗号分隔，如 ZBAA,ZSPD")
    p.add_argument("--limit", type=int, default=0, help="每机场最多载入几个窗口（0=全部）")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--warm", action="store_true", help="启动时预热全部机场的预测")
    p.add_argument("--quiet", action="store_true", help="不打印启动横幅")
    p.add_argument("--meta-only", action="store_true", help="只打印元信息后退出（自检用）")
    p.add_argument("--no-live", action="store_true", help="关闭实时推送（只保留历史回放）")
    p.add_argument("--live-rate", type=float, default=3.0,
                   help="实时流每条观测的间隔（秒），也是服务端默认节奏。"
                        "3 = 压缩 300×（默认）；900 = 1:1 真实 15 分钟节奏；范围 0.15~900")
    p.add_argument("--live-icao", default="", help="实时流默认机场，默认第一个")
    p.add_argument("--live-from", type=int, default=0, help="实时流从第几帧开始")
    p.add_argument("--no-loop", action="store_true", help="实时流播到末帧后停止（默认循环）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    try:                       # 终端中文输出：PowerShell 默认 GBK 会乱码
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:          # pragma: no cover
        pass

    args = parse_args(argv)
    warnings.filterwarnings("ignore")

    from .server import serve
    from .state import DashboardState

    airports = [a.strip().upper() for a in args.airports.split(",") if a.strip()] or None

    state = DashboardState(
        data_dir=args.data_dir,
        split=args.split,
        airports=airports,
        checkpoint=args.checkpoint,
        forecast_checkpoint=args.forecast_checkpoint,
        bounds_path=args.bounds,
        device=args.device,
        thresholds=RiskThresholds(),
        limit_per_airport=args.limit,
    )

    if args.meta_only:
        import json
        print(json.dumps(state.meta(), ensure_ascii=False, indent=2, default=str))
        return 0

    if args.warm:
        for icao in state.airports():
            print(f"预热 {icao} … {len(state.frames(icao))} 帧")
            state.ensure_preds(icao)

    feed = None
    if not args.no_live:
        from .live import LiveFeed
        feed = LiveFeed(state, icao=(args.live_icao.upper() or None),
                        rate_s=args.live_rate, loop=not args.no_loop,
                        initial_pos=args.live_from)

    serve(state, host=args.host, port=args.port, quiet=args.quiet, feed=feed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
