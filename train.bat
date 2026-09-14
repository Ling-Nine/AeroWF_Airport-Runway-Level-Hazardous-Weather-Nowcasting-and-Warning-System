@echo off
REM Train the runway-level risk model.
REM subset: 2000 train / 400 val samples. ~82 s/epoch on CPU, ~27 min for 20 epochs.
REM With a GPU, set --device cuda.
REM NOTE: keep this file ASCII-only (see demo.bat for why).
cd /d "%~dp0"
py scripts\train.py ^
  --data_dir subset/finetune ^
  --epochs 20 ^
  --batch_size 16 ^
  --device auto ^
  --out_dir weights
pause
