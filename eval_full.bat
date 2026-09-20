@echo off
REM One-click TEST evaluation for the AIC AeroWF risk model.
REM It reuses the exact training code path from scripts\train.py.
REM Defaults: CUDA + sd.webui Python + weights\full\risk_best.pth.
setlocal
cd /d "%~dp0"

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "scripts\eval_full.ps1" %*
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\eval_full.ps1" %*
)

pause
