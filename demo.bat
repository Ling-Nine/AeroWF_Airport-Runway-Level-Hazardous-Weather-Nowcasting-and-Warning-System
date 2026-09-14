@echo off
REM Replay a real risk event (test split, ZBAD; the model never saw this period).
REM Event: 2025-10-27 23:00, crosswind 22.6 m/s + wind speed 30.0 m/s.
REM NOTE: keep this file ASCII-only. Chinese comments get mangled when cmd.exe
REM       reads a UTF-8 .bat under the GBK codepage, which breaks the ^ continuations.
cd /d "%~dp0"
py scripts\demo.py ^
  --data_dir subset/finetune ^
  --split test ^
  --checkpoint weights/risk_best.pth ^
  --replay ZBAD ^
  --replay_start 2025-10-27T20:00 ^
  --replay_end 2025-10-29T12:00 ^
  --limit 10
pause
