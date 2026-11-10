"""看板 Web 层 —— 把预警流水线的输出变成浏览器能吃的 JSON。

- **零新依赖**：只用 Python 标准库 `http.server`（演示环境要求断网可跑，本机也没有
  fastapi/flask）。
- **模型代码只读**：`model/airfm/` 是上游推理闭包的原样拷贝，本包只消费它，不修改。
- **输出惰性缓存**：按 (split, icao) 缓存预测，切帧是纯内存查表。绝不能每帧重算 ——
  单样本 9~16 ms × 400 帧会卡成幻灯片。

启动（本机 3.8.10+cu118 与 3.13.4+cpu 两个解释器都能跑，结论一致、只差时延；
界面上的时延由本进程自测）：

    python -m web --data-dir data/finetune --split test
"""

from __future__ import annotations

import os
import sys

_UI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _UI_DIR not in sys.path:
    sys.path.insert(0, _UI_DIR)

from .state import DashboardState, FrameRef

__all__ = ["DashboardState", "FrameRef"]
