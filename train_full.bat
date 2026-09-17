@echo off
REM One-click manual TRAINING launcher (full dataset). See scripts\train_full.ps1.
REM Prefer PowerShell 7 (pwsh) if present, else fall back to Windows PowerShell.
REM NOTE: keep this file ASCII-only. Chinese comments get mangled when cmd.exe
REM       reads a UTF-8 .bat under the GBK codepage, which breaks ^ continuations.
setlocal
cd /d "%~dp0"

REM Steps performed by the launcher:
REM   1) measure real training throughput and estimate total time (no training)
REM   2) fit normalization bounds on the TRAIN split only
REM   3) train, with resumable checkpoints (Ctrl+C is safe)
REM
REM Common invocations:
REM   train_full.bat                 full dataset, 20 epochs -> weights\full\
REM   train_full.bat -Check          dry run: env + speed + time estimate only
REM   train_full.bat -Resume         continue an interrupted run
REM   train_full.bat -Epochs 30      more epochs
REM   train_full.bat -SkipCalib -SkipBound   skip steps 1 and 2
REM   train_full.bat -Help           all options

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "scripts\train_full.ps1" %*
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\train_full.ps1" %*
)
