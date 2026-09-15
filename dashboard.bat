@echo off
REM One-click launcher for the AIC dashboard (see scripts\run_dashboard.ps1 for options).
REM Prefer PowerShell 7 (pwsh) if present, else fall back to Windows PowerShell.
REM NOTE: keep this file ASCII-only. Chinese comments get mangled when cmd.exe
REM       reads a UTF-8 .bat under the GBK codepage, which breaks ^ continuations.
setlocal
cd /d "%~dp0"

REM Live-streaming cadence defaults to 3 seconds per observation (compressed 300x
REM vs the real 15-minute interval). That default lives in run_dashboard.ps1, NOT
REM here -- passing -LiveRate from this file only works when -Mode live is given,
REM so a plain launch (then clicking "实时" in the UI) would silently fall back to
REM the server's own 30s default.
REM
REM Override it yourself any time, e.g.
REM     dashboard.bat -LiveRate 900    real 1:1 cadence (one observation per 15 min)
REM     dashboard.bat -LiveRate 30     compressed 30x
REM     dashboard.bat -Mode live       start straight in live mode
REM     dashboard.bat -Check           environment check only, no server

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "scripts\run_dashboard.ps1" %*
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\run_dashboard.ps1" %*
)
