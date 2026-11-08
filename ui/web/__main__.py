"""看板服务入口。

    python -m web --data-dir data/finetune --split test

解释器：本机 `python`（3.8.10 + torch 2.1.0+cu118，**有 CUDA**）与 `py`（3.13.4 +
torch 2.9.0+**cpu**）**都能跑**，结论一致，只差时延（在线 p50 11.3 vs 39.6 ms）。
`py -3.8` 与训练端同一个解释器。界面上的时延由本进程自测，不会张冠李戴。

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
from model.runway import load_runway_table, save_runway_table  # noqa: E402

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WEIGHTS = os.path.join(ROOT_DIR, "weights") if os.path.isdir(os.path.join(ROOT_DIR, "weights")) else os.path.join("model", "airfm", "weights")
DEFAULT_CONFIGS = os.path.join(ROOT_DIR, "configs") if os.path.isdir(os.path.join(ROOT_DIR, "configs")) else "configs"


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m web",
                                description="AIC · 跑道级危险天气临近预警看板")
    p.add_argument("--data-dir", default="data/finetune", help="数据目录（含 *.npy）")
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"],
                   help="all = 三份按时序合并成一条连续时间轴（默认，用于按开始时间往后看）")
    p.add_argument("--checkpoint", default=os.path.join(DEFAULT_WEIGHTS, "risk.pth"),
                   help="风险分类头权重")
    p.add_argument("--forecast-checkpoint",
                   default=os.path.join(DEFAULT_WEIGHTS, "forecast.pth"),
                   help="风场预报头权重")
    p.add_argument("--bounds", default=os.path.join(DEFAULT_WEIGHTS, "bounds.json"),
                   help="训练集落盘的归一化参数（缺了预报无法反算成 m/s）")
    p.add_argument("--thresholds", default=os.path.join(DEFAULT_CONFIGS, "thresholds.json"),
                   help="运行阈值 JSON（换机场的唯一入口；缺文件则用内置默认值）")
    p.add_argument("--runways", default=os.path.join(DEFAULT_CONFIGS, "runways.json"),
                   help="跑道方位表 JSON（同上）")
    p.add_argument("--airports", default="", help="只看某些机场，逗号分隔，如 ZBAA,ZSPD")
    p.add_argument("--limit", type=int, default=0, help="每机场最多载入几个窗口（0=全部）")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--warm", action="store_true",
                   help="启动时预热各机场**前若干帧**（全量数据下预热整个机场要 33 s，已无意义）")
    p.add_argument("--warm-frames", type=int, default=672,
                   help="--warm 每个机场预热多少帧（默认 672 = 7 天）")
    p.add_argument("--quiet", action="store_true", help="不打印启动横幅")
    p.add_argument("--meta-only", action="store_true", help="只打印元信息后退出（自检用）")
    p.add_argument("--no-live", action="store_true", help="关闭实时推送（只保留历史回放）")
    p.add_argument("--live-rate", type=float, default=3.0,
                   help="实时流每条观测的间隔（秒），也是服务端默认节奏。"
                        "3 = 压缩 300×（默认）；900 = 1:1 真实 15 分钟节奏；范围 0.15~900")
    p.add_argument("--live-icao", default="", help="实时流默认机场，默认第一个")
    p.add_argument("--live-from", type=int, default=0, help="实时流从第几帧开始")
    p.add_argument("--no-loop", action="store_true", help="实时流播到末帧后停止（默认循环）")
    p.add_argument("--dump-config", action="store_true",
                   help="把当前阈值与跑道表落成 JSON 模板后退出；改完用 "
                        "--thresholds / --runways 载入（这是部署到某机场的唯一入口）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    try:                       # 终端中文输出：PowerShell 默认 GBK 会乱码
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:          # pragma: no cover
        pass

    args = parse_args(argv)
    warnings.filterwarnings("ignore")

    # 落模板 / 载配置 —— 这是部署到某个具体机场的唯一入口，不必改代码
    if args.dump_config:
        RiskThresholds().save(args.thresholds)
        save_runway_table(args.runways)
        print(f"[dump] 已写出阈值模板 {args.thresholds} 与跑道表模板 {args.runways}")
        print("       按该机场的实际运行标准改完后，默认路径下会自动载入；"
              "也可用 --thresholds/--runways 指定别的文件。")
        return 0

    # 这些是诊断信息，一律走 stderr —— stdout 要留给 `--meta-only` 的纯 JSON，
    # 否则 `python main.py --meta-only | jq` 会被日志行打断。
    if os.path.isfile(args.runways):
        load_runway_table(args.runways)
    else:
        print(f"[runways] 未找到 {args.runways} —— 用内置假定表"
              f"（跑 `python main.py --dump-config` 可生成模板）", file=sys.stderr)

    thresholds = RiskThresholds()
    if os.path.isfile(args.thresholds):
        thresholds = RiskThresholds.load(args.thresholds)
        print(f"[thresholds] 已载入 {args.thresholds}（{thresholds.version}）", file=sys.stderr)
    else:
        print(f"[thresholds] 未找到 {args.thresholds} —— 用内置占位阈值，"
              f"上生产前必须替换（跑 `python main.py --dump-config` 生成模板）",
              file=sys.stderr)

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
        thresholds=thresholds,
        limit_per_airport=args.limit,
    )

    if args.meta_only:
        import json
        print(json.dumps(state.meta(), ensure_ascii=False, indent=2, default=str))
        return 0

    if args.warm:
        for icao in state.airports():
            info = state.range_info(icao)
            n = state.ensure_preds(icao, frames=args.warm_frames)
            print(f"预热 {icao} … 载入索引 {info['total']} 帧，算好前 {n} 帧")

    feed = None
    if not args.no_live:
        from .live import LiveFeed
        feed = LiveFeed(state, icao=(args.live_icao.upper() or None),
                        rate_s=args.live_rate, loop=not args.no_loop,
                        initial_pos=args.live_from)

    return serve(state, host=args.host, port=args.port, quiet=args.quiet, feed=feed)


if __name__ == "__main__":
    raise SystemExit(main())
