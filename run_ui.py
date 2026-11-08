"""AeroWF 跑道级危险天气临近预警终端 —— 统一启动入口。

使用方法:
    python run_ui.py                    # 默认加载 weights/ 权重与 configs/ 规则配置
    python run_ui.py --port 8848 --warm # 指定端口并预热
    python run_ui.py --meta-only        # 仅打印模型与数据元信息（自检）

设计原则:
    应用层纯粹负责推理、风场几何解算、状态机与 Web 渲染；
    不包含任何模型训练逻辑，严格通过 weights/ 目录与训练端解耦交互。
"""

from __future__ import annotations

import os
import sys

# 注入项目根目录与 UI 目录到 sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
UI_DIR = os.path.join(ROOT_DIR, "ui")
if UI_DIR not in sys.path:
    sys.path.insert(0, UI_DIR)

from ui.web.__main__ import main as web_main  # noqa: E402


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # 若未指定各参数，自动补齐为根目录规范路径
    default_map = {
        "--checkpoint": os.path.join(ROOT_DIR, "weights", "risk.pth"),
        "--forecast-checkpoint": os.path.join(ROOT_DIR, "weights", "forecast.pth"),
        "--bounds": os.path.join(ROOT_DIR, "weights", "bounds.json"),
        "--thresholds": os.path.join(ROOT_DIR, "configs", "thresholds.json"),
        "--runways": os.path.join(ROOT_DIR, "configs", "runways.json"),
    }

    # 数据集默认路径候选
    data_candidates = [
        os.path.join(ROOT_DIR, "UI部分代码", "AIC_AEROWF", "data", "finetune"),
        os.path.join(ROOT_DIR, "data", "finetune"),
        os.path.join(ROOT_DIR, "subset", "finetune"),
    ]
    data_default = next((d for d in data_candidates if os.path.isdir(d)), None)
    if data_default:
        default_map["--data-dir"] = data_default

    new_argv = list(argv)
    for flag, val in default_map.items():
        if flag not in new_argv and os.path.exists(val):
            new_argv.extend([flag, val])

    return web_main(new_argv)


if __name__ == "__main__":
    raise SystemExit(main())
