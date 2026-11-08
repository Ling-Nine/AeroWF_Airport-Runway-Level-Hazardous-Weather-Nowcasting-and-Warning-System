@echo off
chcp 65001 >nul
echo ========================================================
echo  启动 AeroWF 模型训练流水线 (生产端)
echo ========================================================

"D:\Aimage\ComfyUI-aki-v3\python\python.exe" training/train.py %*
