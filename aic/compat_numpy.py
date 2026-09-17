"""numpy 2.x 数据在 numpy 1.x 环境里的读取兼容层。

## 为什么需要它

本项目的 `.npy` 文件是 **numpy 2.x** 序列化的：pickle 流里引用了
`numpy._core.multiarray._reconstruct`。用 **numpy 1.26** 去 `np.load` 会直接失败：

    ModuleNotFoundError: No module named 'numpy._core'

而本机唯一能上 GPU 的两个解释器（`D:\\sd.webui\\system\\python`、ComfyUI 自带）
带的都是 numpy 1.26 —— 于是出现"能上卡但读不了数据"的死结。

## 怎么绕过

numpy 1.26 **认识** `numpy.core.multiarray._reconstruct`，
只是没有 `numpy._core` 这个名字。本模块把 `numpy._core.*` 别名挂到
`numpy.core.*` 上，再打开 numpy 2.0 的兼容开关 `_CopyMode`，
pickle 就能正常反序列化：

    import aic.compat_numpy   # 必须在使用 np.load 之前导入
    np.load("xxx.npy", allow_pickle=True)

数值结果与 numpy 2.x 完全一致（同一份二进制数据，只是换了读取路径）。

## 注意

- 只在 numpy < 2 时生效；numpy 2.x 上导入是空操作。
- 必须在**任何 `np.load` 之前**导入。`aic/__init__.py` 已经自动做了这件事，
  所以正常 `import aic.xxx` 就够了；直接裸用 `numpy.load` 的脚本需要显式导入。
"""

from __future__ import annotations

import sys

import numpy as np

_APPLIED = False


def apply() -> bool:
    """挂上兼容别名。返回是否做了改动（numpy 2.x 上返回 False）。"""
    global _APPLIED
    if _APPLIED:
        return True
    if int(np.__version__.split(".")[0]) >= 2:
        return False       # numpy 2.x 原生支持，无需处理

    try:
        import numpy.core as _core
        import numpy.core.multiarray as _ma
        import numpy.core.numeric as _num
        import numpy.core.umath as _um
    except ImportError:    # pragma: no cover
        return False

    aliases = {
        "numpy._core": _core,
        "numpy._core.multiarray": _ma,
        "numpy._core.numeric": _num,
        "numpy._core.umath": _um,
    }
    for name, mod in aliases.items():
        sys.modules.setdefault(name, mod)

    # numpy 2.0 的 _CopyMode 枚举：老数据里若带这个引用也能解析
    if not hasattr(_ma, "_CopyMode"):
        import enum

        class _CopyMode(enum.Enum):
            ALWAYS = True
            IF_NEEDED = False
            NEVER = 2

            def __bool__(self):
                return self is not _CopyMode.NEVER

        _ma._CopyMode = _CopyMode

    _APPLIED = True
    return True


def describe() -> str:
    if int(np.__version__.split(".")[0]) >= 2:
        return f"numpy {np.__version__}（原生支持，无需兼容层）"
    return f"numpy {np.__version__} → 已挂 numpy._core 别名（{'生效' if _APPLIED else '未生效'}）"
