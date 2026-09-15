"""看板 Web 层 —— 把预警流水线的输出变成浏览器能吃的 JSON。

设计约束（见 `docs/UI设计.md` §8）：

- **零新依赖**：只用 Python 标准库 `http.server`。本机实测没有 fastapi/flask，
  断网环境下 pip 不可靠。
- **核心代码零改动**：只新增本包，不碰 `models/` `data/` `inference/` `system/`。
- **模型输出惰性缓存**：按 (split, icao) 缓存预测，切帧是纯内存查表。
  绝不能每帧重算 —— 单样本 25~37 ms × 400 帧会卡成幻灯片。

启动：

    python -m aic.web --data_dir subset/finetune --split test \\
        --checkpoint weights/risk_best.pth --port 8848
"""

from .state import DashboardState, FrameRef, Snapshot

__all__ = ["DashboardState", "FrameRef", "Snapshot"]
