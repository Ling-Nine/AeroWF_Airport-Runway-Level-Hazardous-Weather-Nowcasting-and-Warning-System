"""看板服务入口。

    python -m aic.web --data_dir subset/finetune --split test \\
        --checkpoint weights/risk_best.pth --port 8848

联调（随机权重，界面会显式标注"无意义"）：

    python -m aic.web --data_dir subset/finetune --split val --limit 40

⚠ 本机 `py` 是 3.14（无 torch），请用 `python`（3.11.9 + torch 2.14.0+cpu）。
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m aic.web",
                                description="AIC · 跑道级危险天气临近预警看板")
    p.add_argument("--data_dir", default="subset/finetune", help="数据目录（含 *.npy）")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--checkpoint", default="weights/risk_best.pth",
                   help="权重；留空则随机初始化（仅联调，界面会标注无意义）")
    p.add_argument("--bounds", default="",
                   help="训练集落盘的 bounds.json；留空则从 checkpoint 同目录自动寻找")
    p.add_argument("--airports", default="", help="只看某些机场，逗号分隔，如 ZBAA,ZSPD")
    p.add_argument("--limit", type=int, default=0, help="每机场最多载入几个窗口（0=全部）")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--warm", action="store_true", help="启动时预热全部机场的预测")
    p.add_argument("--quiet", action="store_true", help="不打印启动横幅（脚本调用用）")
    p.add_argument("--meta-only", action="store_true", help="只打印元信息后退出（自检用）")
    p.add_argument("--no-live", action="store_true", help="关闭实时推送（只保留历史回放）")
    # --live-rate 是"启动模式开关"：给了它，服务端默认节奏就取这个值，
    # 不管前端是直接进实时还是后来才点【实时】。之所以独立成一个参数，
    # 是因为"默认启动 → 在界面里点实时"是最常见的用法，那时没有任何
    # 其他开关能带上节奏，只能靠这个默认值。
    p.add_argument("--live-rate", type=float, default=3.0,
                   help="实时流每条观测的间隔（秒），也是服务端默认节奏。"
                        "3 = 压缩 300×（默认，肉眼可见地变）；"
                        "900 = 1:1 真实 15 分钟节奏；范围 0.15~900")
    p.add_argument("--live-icao", default="", help="实时流默认机场，默认第一个")
    p.add_argument("--live-from", type=int, default=0,
                   help="实时流从第几帧开始（机场内序号，配合危险帧坐标用）")
    p.add_argument("--no-loop", action="store_true", help="实时流播到末帧后停止（默认循环）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    # 终端中文输出：PowerShell 默认 GBK 会乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

    args = parse_args(argv)
    warnings.filterwarnings("ignore", message=".*bounds.*")

    from .server import serve
    from .state import DashboardState

    airports = [a.strip().upper() for a in args.airports.split(",") if a.strip()] or None

    state = DashboardState(
        data_dir=args.data_dir,
        split=args.split,
        airports=airports,
        checkpoint=args.checkpoint,
        bounds_path=args.bounds,
        device=args.device,
    )
    if args.limit:
        # 只保留前 N 帧/机场的轻量视图（联调用）
        for icao in state.airports():
            state._windows[icao] = state._windows[icao][: args.limit]
            state._frames[icao] = state._frames[icao][: args.limit]
        state._preds.clear()

    if args.meta_only:
        import json
        print(json.dumps(state.meta(), ensure_ascii=False, indent=2))
        return 0

    if args.warm:
        for icao in state.airports():
            n = len(state.frames(icao))
            print(f"预热 {icao} … {n} 帧")
            state._ensure_preds(icao)

    feed = None
    if not args.no_live:
        from .live import LiveFeed
        feed = LiveFeed(
            state,
            icao=(args.live_icao.upper() or None),
            rate_s=args.live_rate,
            loop=not args.no_loop,
            initial_pos=args.live_from,
        )

    serve(state, host=args.host, port=args.port, quiet=args.quiet, feed=feed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
