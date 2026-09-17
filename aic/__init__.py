"""AIC 跑道级危险天气临近预警系统。

分层：

    aic.data        数据输入接口（数据契约 + 数据源 + 预处理 + 标签/几何）
    aic.models      AeroWF 模型（论文架构 + 可插拔任务头）
    aic.inference   模型调用接口（Predictor + 归因）
    aic.system      系统编排（源头 -> 预测 -> 预警）
"""

__version__ = "0.1.0"

# ---- numpy 1.x 环境读取 numpy 2.x 数据的兼容层 ----
# 必须在任何 np.load 之前生效：本机唯一能上 GPU 的两个解释器（sd.webui / ComfyUI）
# 带的都是 numpy 1.26，读不了本项目的 .npy。见 aic/compat_numpy.py 的说明。
try:
    from . import compat_numpy as _compat_numpy

    _compat_numpy.apply()
    del _compat_numpy
except Exception:  # pragma: no cover - 兼容层绝不能影响正常导入
    pass

