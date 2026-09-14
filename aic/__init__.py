"""AIC 跑道级危险天气临近预警系统。

分层：

    aic.data        数据输入接口（数据契约 + 数据源 + 预处理 + 标签/几何）
    aic.models      AeroWF 模型（论文架构 + 可插拔任务头）
    aic.inference   模型调用接口（Predictor + 归因）
    aic.system      系统编排（源头 -> 预测 -> 预警）
"""

__version__ = "0.1.0"
