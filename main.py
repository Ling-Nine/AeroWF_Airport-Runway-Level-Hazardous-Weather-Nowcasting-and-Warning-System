"""AIC · 跑道级危险天气临近预警终端 —— 启动入口。

    python main.py                        # 默认 data/finetune, test split, 自动选设备
    python main.py --port 9000 --warm     # 启动时预热全部机场
    python main.py --meta-only            # 只打印数据/模型元信息后退出（自检）

等价于 `python -m web`；本文件只是让"打开就能跑"少一步记忆。

解释器：用 `python`（本机 = 3.8.10 + torch 2.1.0+cu118 + CUDA），与训练端一致。
`py`（不带版本号）指向 3.13 且没有 torch。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from web.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
