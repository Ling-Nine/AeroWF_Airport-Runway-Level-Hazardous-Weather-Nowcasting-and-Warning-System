#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "========================================================"
echo " 启动 AeroWF 模型训练流水线 (生产端)"
echo "========================================================"

if [ -n "$AEROWF_PYTHON" ] && [ -x "$AEROWF_PYTHON" ]; then
    PY_EXE="$AEROWF_PYTHON"
elif [ -x "$DIR/.venv/bin/python" ]; then
    PY_EXE="$DIR/.venv/bin/python"
elif [ -x "$DIR/venv/bin/python" ]; then
    PY_EXE="$DIR/venv/bin/python"
elif [ -n "$CONDA_PREFIX" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    PY_EXE="$CONDA_PREFIX/bin/python"
elif [ -n "$VIRTUAL_ENV" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PY_EXE="$VIRTUAL_ENV/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY_EXE="python3"
else
    echo "[错误] 未检测到可用的 Python 运行环境！"
    exit 1
fi

echo "[环境] 正在使用 Python 解释器: $PY_EXE"
echo "--------------------------------------------------------"

"$PY_EXE" training/train.py "$@"
