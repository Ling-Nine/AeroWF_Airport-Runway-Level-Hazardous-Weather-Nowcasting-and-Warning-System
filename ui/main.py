"""AIC · 跑道级危险天气临近预警终端 —— 启动入口。

    python main.py                        # 默认 data/finetune, test split, 自动选设备
    python main.py --port 9000 --warm     # 启动时预热全部机场
    python main.py --meta-only            # 只打印数据/模型元信息后退出（自检）

等价于 `python -m web`；本文件只是让"打开就能跑"少一步记忆。

解释器（本机两个都能跑，已实测）：

| 解释器 | torch | CUDA |
|---|---|---|
| `python` / `py -3.8`（3.8.10） | 2.1.0+cu118 | **有** |
| `py`（不带版本号，3.13.4） | 2.9.0+cpu | 无 |

两条路径**结论一致**（CPU 与 CUDA 的 P(不利) 只差 1e-4、判定无翻转），差别只在时延：
本机实测在线 p50 —— 3.8/CUDA **11.3 ms**、3.13/CPU **39.6 ms**。
界面上的时延由**本进程自己测**，所以永远反映真实运行配置，不会拿另一套配置的数字顶替。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from web.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
