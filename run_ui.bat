@echo off
chcp 65001 >nul

echo ========================================================
echo  启动 AIC 机场跑道级危险天气临近预警系统
echo  (纯应用端推理与看板服务，零训练依赖)
echo ========================================================

set PY_EXE=

REM 1. 检查 AEROWF_PYTHON 环境变量
if defined AEROWF_PYTHON if exist "%AEROWF_PYTHON%" set PY_EXE=%AEROWF_PYTHON%
if defined PY_EXE goto :found

REM 2. 检查项目本地专属虚拟环境 (.venv 或 venv)
if exist "%~dp0.venv\Scripts\python.exe" set PY_EXE=%~dp0.venv\Scripts\python.exe
if defined PY_EXE goto :found
if exist "%~dp0venv\Scripts\python.exe" set PY_EXE=%~dp0venv\Scripts\python.exe
if defined PY_EXE goto :found

REM 3. 检查当前已激活的 Conda 或虚拟环境
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set PY_EXE=%CONDA_PREFIX%\python.exe
if defined PY_EXE goto :found
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set PY_EXE=%VIRTUAL_ENV%\Scripts\python.exe
if defined PY_EXE goto :found

REM 4. 备选路径兜底 (兼顾开发机当前环境)
if exist "D:\Aimage\ComfyUI-aki-v3\python\python.exe" set PY_EXE=D:\Aimage\ComfyUI-aki-v3\python\python.exe
if defined PY_EXE goto :found

REM 5. 检查系统全局 python
where python >nul 2>&1
if not errorlevel 1 set PY_EXE=python
if defined PY_EXE goto :found

echo [错误] 未检测到可用的 Python 运行环境！
echo 推荐解决方案：
echo  1. 运行 install_env.bat 自动创建项目专属虚拟环境；
echo  2. 或先激活您的 Conda/Python 环境后再运行此脚本；
echo  3. 或通过 set AEROWF_PYTHON=您的Python路径 指定解释器。
pause
exit /b 1

:found
echo [环境] 正在使用 Python 解释器: %PY_EXE%
echo --------------------------------------------------------

"%PY_EXE%" run_ui.py --port 8848 %*
