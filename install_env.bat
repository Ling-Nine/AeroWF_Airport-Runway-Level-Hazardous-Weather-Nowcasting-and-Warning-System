@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ========================================================
echo  AeroWF 专属虚拟环境一键配置程序 (.venv)
echo ========================================================

:: 检查基础 Python
where python >nul 2>&1
if errorlevel 1 (
    echo [错误] 系统中未找到 Python，请先安装 Python 3.9 ~ 3.11 并添加到系统 PATH。
    pause
    exit /b 1
)

echo [1/3] 正在创建项目专属虚拟环境 .venv ...
python -m venv "%~dp0.venv"
if errorlevel 1 (
    echo [错误] 虚拟环境创建失败。
    pause
    exit /b 1
)

echo [2/3] 正在升级 pip ...
"%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] 正在安装核心依赖 (如需特定 CUDA PyTorch 请根据官网说明安装) ...
"%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"

echo.
echo ========================================================
echo [成功] AeroWF 专属虚拟环境配置完成！
echo 之后直接运行 run_train.bat 或 run_ui.bat 即可自动调用此环境。
echo ========================================================
pause
