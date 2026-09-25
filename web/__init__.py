"""看板 Web 层 —— 把预警流水线的输出变成浏览器能吃的 JSON。

- **零新依赖**：只用 Python 标准库 `http.server`（演示环境要求断网可跑，本机也没有
  fastapi/flask）。
- **模型代码只读**：`model/airfm/` 是上游推理闭包的原样拷贝，本包只消费它，不修改。
- **输出惰性缓存**：按 (split, icao) 缓存预测，切帧是纯内存查表。绝不能每帧重算 ——
  单样本 9~16 ms × 400 帧会卡成幻灯片。

启动（`python` = 3.8.10 + torch 2.1.0+cu118 + CUDA，与本机 `py -3.8` 是同一个解释器）：

    python -m web --data-dir data/finetune --split test
"""

from .state import DashboardState, FrameRef

__all__ = ["DashboardState", "FrameRef"]
