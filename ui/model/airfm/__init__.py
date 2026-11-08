"""AeroWF 推理侧代码（从上游仓库裁剪）。

这里只保留**推理闭包**：`UnifiedSeries2Vec` 及其 import 图。上游的
`unified_trainer.py` / `soft_dtw_cuda.py` / `fft_filter.py` / `Attention.py` /
`loss.py` 一律未搬入 —— 它们只被训练路径引用，且分别会拖入 numba / scipy /
einops（本机 einops 未安装）。因此本包只需要 torch + numpy。

上游：https://github.com/MKC-Lab/AeroWF （MIT）
"""
