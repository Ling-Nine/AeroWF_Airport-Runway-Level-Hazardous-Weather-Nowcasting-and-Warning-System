@echo off
chcp 65001 >nul
echo ========================================================
echo  启动 AIC 机场跑道级危险天气临近预警系统
echo  (纯应用端推理与看板服务，零训练依赖)
echo ========================================================

"D:\Aimage\ComfyUI-aki-v3\python\python.exe" run_ui.py --port 8848 %*
