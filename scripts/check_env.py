"""环境诊断 —— 一次看清"哪个解释器能上 GPU、能不能读这份数据"。

本机有三种互相冲突的环境，本脚本用**列成一张表**的方式把它们讲清楚：

    · C:\\Program Files\\Python311        numpy 2.4 能读数据，但 torch 是 +cpu 版
    · D:\\sd.webui\\system\\python       torch 2.8+cu128 能上卡，但 numpy 1.26 读不了数据
    · D:\\Aimage\\ComfyUI-aki-v3\\python  torch 2.7+cu128 能上卡，同上

    python scripts/check_env.py

加 `--full` 会顺便实测各环境在完整数据集上的训练吞吐，给出总耗时估算。
加 `--data_dir <路径>` 指定要测试的数据目录。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: 本机已知的候选解释器（存在才检测）
CANDIDATES = [
    ("当前解释器", sys.executable),
    ("python (PATH)", "python"),
    ("py -3.11", r"C:\Program Files\Python311\python.exe"),
    ("py -3.13", r"C:\Program Files\Python313\python.exe"),
    ("sd.webui", r"D:\sd.webui\system\python\python.exe"),
    ("ComfyUI", r"D:\Aimage\ComfyUI-aki-v3\python\python.exe"),
]

PROBE = r'''
import sys, os, json, tempfile
sys.path.insert(0, r"__ROOT__")
out = {"python": sys.version.split()[0]}
try:
    import numpy; out["numpy"] = numpy.__version__
except Exception as e:
    out["numpy"] = "NO(%s)" % type(e).__name__
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    if out["cuda"]:
        out["gpu"] = torch.cuda.get_device_name(0)
        out["cc"] = "%d.%d" % torch.cuda.get_device_capability(0)
except Exception as e:
    out["torch"] = "NO(%s)" % type(e).__name__
# 关键：本兼容层能不能救回 numpy 1.x 环境
try:
    import aic
    from aic.compat_numpy import describe
    out["compat"] = describe()
except Exception as e:
    out["compat"] = "import failed: %s" % e
# 能不能真读这份数据
try:
    from aic.data.source import NpyWindowSource
    src = NpyWindowSource(r"__DATA__", split="test", airports=["ZBAA"])
    out["read"] = "OK(%d)" % len(src)
except Exception as e:
    out["read"] = "FAIL: %s" % str(e)[:60]
# ---- 跨 torch 版本存取权重（GPU 环境训练 → CPU 环境看板）----
if out.get("torch", "").startswith("NO") is False:
    try:
        import torch as _t
        from aic.config import AeroWFConfig
        from aic.models import AeroWF
        cfg = AeroWFConfig(input_channels=11, seq_len=96, N_max=4)
        m = AeroWF(cfg)
        path = os.path.join(tempfile.gettempdir(), "aic_xver_%s.pth" % out["python"])
        m.save(path)
        m2 = AeroWF.load(path, map_location="cpu")
        same = all(_t.equal(a, b) for a, b in
                   zip(m.state_dict().values(), m2.state_dict().values()))
        out["ckpt"] = "OK(%s, 参数一致=%s)" % (_t.__version__, same)
        os.remove(path)
    except Exception as e:
        out["ckpt"] = "FAIL: %s" % str(e)[:60]
print("@@RESULT@@" + json.dumps(out, ensure_ascii=False))
'''


def probe(label: str, exe: str, data: str):
    if os.sep in exe and not os.path.isfile(exe):
        return None
    code = PROBE.replace("__ROOT__", HERE).replace("__DATA__", data)
    try:
        p = subprocess.run([exe, "-c", code], capture_output=True, text=True,
                           timeout=300, encoding="utf-8", errors="replace")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    for line in (p.stdout or "").splitlines():
        if line.startswith("@@RESULT@@"):
            import json
            return json.loads(line[len("@@RESULT@@"):])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="环境诊断：哪个解释器能上 GPU / 能读数据")
    ap.add_argument("--data_dir", default="", help="要测试读取的数据目录")
    ap.add_argument("--full", action="store_true", help="顺便实测训练吞吐（较慢）")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

    data = args.data_dir
    if not data:
        cand = os.path.join(os.path.dirname(HERE), "datasets--1yunyi--AeroWF",
                            "snapshots")
        if os.path.isdir(cand):
            for rev in sorted(os.listdir(cand)):
                inner = os.path.join(cand, rev, "processed")
                if os.path.isfile(os.path.join(inner, "ZBAA_train.npy")):
                    data = inner
                    break
        if not data:
            data = os.path.join(HERE, "subset", "finetune")

    print("=" * 100)
    print("  环境诊断")
    print("=" * 100)
    print(f"  数据目录   {data}")
    print()

    rows = []
    seen = set()
    for label, exe in CANDIDATES:
        key = os.path.abspath(exe) if os.sep in exe else exe
        if key in seen:
            continue
        seen.add(key)
        r = probe(label, exe, data)
        if r:
            r["label"] = label
            r["exe"] = exe
            rows.append(r)

    hdr = f"  {'环境':<14}{'Python':<9}{'numpy':<9}{'torch':<22}{'CUDA':<7}{'读数据':<12}{'权重存取':<22}"
    print(hdr)
    print("  " + "-" * 96)
    for r in rows:
        cuda = "YES" if r.get("cuda") else ("-" if "torch" in r else "?")
        print(f"  {r['label']:<14}{r['python']:<9}{str(r.get('numpy','-')):<9}"
              f"{str(r.get('torch','-')):<22}{cuda:<7}"
              f"{str(r.get('read','-'))[:10]:<12}{str(r.get('ckpt','-'))[:20]:<22}")
    print()
    gpus = [r for r in rows if r.get("gpu")]
    if gpus:
        print(f"  GPU: {gpus[0].get('gpu')}  计算能力 {gpus[0].get('cc','?')}")

    print()
    print("  兼容层状态（决定 numpy 1.x 环境能否读 numpy 2.x 数据）:")
    for r in rows:
        print(f"    {r['label']:<14} {r.get('compat','-')}")

    usable = [r for r in rows if r.get("cuda") and str(r.get("read", "")).startswith("OK")]
    print()
    if usable:
        best = usable[0]
        print(f"  ✅ 可用 GPU 环境：{best['label']}  ({best['exe']})")
        print(f"     torch {best['torch']}  ·  {best.get('gpu')}  ·  能读数据")
        print()
        print("     训练命令：")
        print(f'       .\\train_full.bat -Device cuda -Python "{best["exe"]}"')
    else:
        print("  x 没有找到「既能上 GPU 又能读数据」的环境。")
        print("    若某个环境 CUDA=YES 但读数据 FAIL，检查 aic/compat_numpy.py 是否生效。")

    if args.full:
        print()
        print("=" * 100)
        print("  训练吞吐实测")
        print("=" * 100)
        target = (usable[0]["exe"] if usable else sys.executable)
        for r in rows:
            dev = "cuda" if r.get("cuda") else "cpu"
            if r["exe"] != target and dev == "cpu":
                continue
            print(f"\n  --- {r['label']}  设备={dev} ---")
            subprocess.run([r["exe"], os.path.join(HERE, "scripts", "bench_train.py"),
                            "--data_dir", data, "--steps", "8", "--batch_size",
                            "32" if dev == "cuda" else "16",
                            "--epochs", str(args.epochs), "--device", dev])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
