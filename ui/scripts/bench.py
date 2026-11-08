"""实测单样本推理时延与量化收益 —— 竞赛大纲 S8 / UI设计.md 的硬要求。

大纲原话：**不要直接引用论文的 3.99 ms**（论文未给测量条件），要用自己的实测值并写明
条件。本脚本产出可复现的数字，条件全部打印出来。

三条路径都测，因为它们的适用场景不同：

    CUDA fp32    在线演示（本机 RTX，本终端默认路径）
    CPU  fp32    无 GPU 的现场机器
    CPU  INT8    PyTorch 动态量化，边缘设备用

## 为什么是 PyTorch 动态量化而不是 ONNX INT8

`docs/UI设计.md` 与开发计划都写了 ONNX INT8，但**本机装不了 onnxruntime**
（pip 走代理，`ProxyError`，`onnx`/`onnxruntime` 均不可安装）。`torch.ao.quantization`
可用，故走原生动态量化。它只量化 `nn.Linear`，激活在运行时量化 —— 对 CPU 有效，
对 CUDA 无效（PyTorch 的量化算子不支持 CUDA）。这条限制必须写进材料。

用法：

    python scripts/bench.py                       # 全部路径
    python scripts/bench.py --skip-cpu-int8        # 只测 CUDA
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.adapter import ChannelMinMax, NpyWindowSource  # noqa: E402
from model.predict import TorchPredictor  # noqa: E402

WEIGHTS = os.path.join("model", "airfm", "weights")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/finetune")
    p.add_argument("--split", default="test")
    p.add_argument("--airports", default="ZBAA")
    p.add_argument("--n", type=int, default=60, help="计时样本数（batch=1 逐条）")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--batch", type=int, default=16, help="批量路径的 batch")
    p.add_argument("--skip-cpu-int8", action="store_true")
    p.add_argument("--out", default="scripts/bench.json")
    return p.parse_args(argv)


def _time_batch1(predictor, windows, warmup, n):
    """逐条 batch=1 计时 —— 这才是"在线时延"。"""
    for w in windows[:warmup]:
        predictor.predict([w])
    ts = []
    for w in windows[:n]:
        t0 = time.perf_counter()
        predictor.predict([w])
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts)
    return {
        "n": int(a.size), "batch": 1,
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "max_ms": round(float(a.max()), 2),
    }


def _time_batched(predictor, windows, batch, warmup, n):
    """批量摊薄时延 —— 面板预热用的口径，不能当在线时延报。"""
    chunks = [windows[i:i + batch] for i in range(0, min(len(windows), n), batch)]
    for c in chunks[:2]:
        predictor.predict(c)
    ts = []
    for c in chunks:
        t0 = time.perf_counter()
        predictor.predict(c)
        ts.append((time.perf_counter() - t0) * 1000.0 / len(c))
    a = np.asarray(ts)
    return {
        "n": int(a.size), "batch": batch,
        "p50_ms_per_sample": round(float(np.percentile(a, 50)), 2),
        "mean_ms_per_sample": round(float(a.mean()), 2),
    }


def _to_cpu(predictor):
    predictor.risk_model.to("cpu")
    predictor.fc_model.to("cpu")
    predictor.device = torch.device("cpu")
    return predictor


def _kill_mha_fastpath(module) -> int:
    """让 `TransformerEncoderLayer` 的 sparsity fast path 主动失败。

    torch 2.1 的快速路径会把 `self_attn` 的权重放进一个 `tensor_args` 元组逐个取
    `.device`，而动态量化后其中一项已不是 Tensor，于是抛
    `AttributeError: 'function' object has no attribute 'device'`。
    把 `norm2.eps` 改得与 `norm1.eps` 不同即可让那个 gate 命中
    （`"norm1.eps is not equal to norm2.eps"`），走普通路径。
    LayerNorm eps 1e-5 → 1e-6，数值影响可忽略。
    """
    count = 0
    for m in module.modules():
        if isinstance(m, torch.nn.TransformerEncoderLayer):
            m.norm2.eps = 1e-6
            count += 1
    return count


def _quantize(predictor):
    """动态 INT8：只量化 Linear，激活运行时量化。"""
    q = copy.deepcopy(predictor)
    _kill_mha_fastpath(q.risk_model)
    _kill_mha_fastpath(q.fc_model)
    q.risk_model = torch.quantization.quantize_dynamic(
        q.risk_model.cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)
    q.fc_model = torch.quantization.quantize_dynamic(
        q.fc_model.cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)
    q.device = torch.device("cpu")
    return q


def _agreement(fp32_preds, other_preds, label):
    """量化后是否还给出同样的结论 —— 不给一致性就等于没验证。"""
    dp = float(np.max(np.abs(
        np.array([p.p_adverse for p in fp32_preds]) -
        np.array([p.p_adverse for p in other_preds]))))
    flips = sum(1 for a, b in zip(fp32_preds, other_preds) if a.model_flag != b.model_flag)
    dw = 0.0
    for a, b in zip(fp32_preds, other_preds):
        for ha, hb in zip(a.forecast, b.forecast):
            for ra, rb in zip(ha.winds, hb.winds):
                if ra.wind_speed is not None and rb.wind_speed is not None:
                    dw = max(dw, abs(ra.wind_speed - rb.wind_speed))
    return {"label": label, "max_abs_delta_p_adverse": round(dp, 4),
            "flag_flips": flips, "n": int(len(fp32_preds)),
            "max_abs_delta_forecast_wind_ms": round(dw, 3)}


def main(argv=None) -> int:
    args = parse_args(argv)
    bounds = ChannelMinMax.load(os.path.join(WEIGHTS, "bounds.json"))
    src = NpyWindowSource(args.data_dir, split=args.split,
                          airports=[args.airports], bounds=bounds)
    ws = src.windows(args.airports.upper())
    if len(ws) < args.n:
        print(f"[bench] 只有 {len(ws)} 个窗口，把 --n 降到 {len(ws)}")
        args.n = len(ws)

    # CPU fp32 先建一次：既拿参数总量，也是后面 CPU 那条路的基准
    cpu = _to_cpu(TorchPredictor(os.path.join(WEIGHTS, "risk.pth"),
                                 os.path.join(WEIGHTS, "forecast.pth"),
                                 bounds=bounds, device="cpu"))
    n_params = (sum(p.numel() for p in cpu.risk_model.parameters())
                + sum(p.numel() for p in cpu.fc_model.parameters()))
    risk_mb = os.path.getsize(os.path.join(WEIGHTS, "risk.pth")) / 1e6
    fc_mb = os.path.getsize(os.path.join(WEIGHTS, "forecast.pth")) / 1e6

    print("=" * 74)
    print("单样本推理时延实测")
    print("=" * 74)
    print(f"  模型   risk.pth {risk_mb:.1f} MB + forecast.pth {fc_mb:.1f} MB"
          f"（{n_params:,} 参数，两个头合计）")
    print(f"  数据   {args.data_dir} split={args.split} 机场={args.airports} 窗口={len(ws)}")
    print(f"  计时   逐条 batch=1 × {args.n}（预热 {args.warmup}）—— 这就是「在线时延」")
    print(f"  精度   INT8 为 PyTorch 动态量化（只量化 nn.Linear），非 ONNX")
    print("=" * 74)

    import platform
    results = {
        "host": platform.node(),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "parameters": int(n_params),
        "weights_mb": {"risk": round(risk_mb, 1), "forecast": round(fc_mb, 1)},
        "data": {"dir": args.data_dir, "split": args.split,
                 "airport": args.airports, "windows": len(ws)},
        "conditions": {"timing": f"batch=1, {args.n} samples, {args.warmup} warmup",
                       "note": "batch>1 的摊薄时延不能当在线时延报"},
        "paths": {},
    }

    # ---- CUDA fp32 ----
    if torch.cuda.is_available():
        pr = TorchPredictor(os.path.join(WEIGHTS, "risk.pth"),
                            os.path.join(WEIGHTS, "forecast.pth"),
                            bounds=bounds, device="cuda")
        base = pr.predict(ws[:args.n])
        results["paths"]["cuda_fp32"] = _time_batch1(pr, ws, args.warmup, args.n)
        results["paths"]["cuda_fp32_batched"] = _time_batched(pr, ws, args.batch, args.warmup, args.n)
        print(f"  CUDA fp32   p50 {results['paths']['cuda_fp32']['p50_ms']:>7} ms · "
              f"p95 {results['paths']['cuda_fp32']['p95_ms']:>7} ms · "
              f"p99 {results['paths']['cuda_fp32']['p99_ms']:>7} ms   [{results['paths']['cuda_fp32']['max_ms']} max]")
        print(f"             批量 {args.batch} 摊薄 "
              f"{results['paths']['cuda_fp32_batched']['p50_ms_per_sample']} ms/样本 "
              f"（面板预热口径，不是在线时延）")
        del pr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        base = None
        print("  （无 CUDA）")

    # ---- CPU fp32 ----
    results["paths"]["cpu_fp32"] = _time_batch1(cpu, ws, args.warmup, args.n)
    print(f"  CPU  fp32   p50 {results['paths']['cpu_fp32']['p50_ms']:>7} ms · "
          f"p95 {results['paths']['cpu_fp32']['p95_ms']:>7} ms · "
          f"p99 {results['paths']['cpu_fp32']['p99_ms']:>7} ms")
    if base is not None:
        results["agreement_cpu_vs_cuda"] = _agreement(base, cpu.predict(ws[:args.n]), "cpu_fp32")
        print(f"              与 CUDA 一致性：{results['agreement_cpu_vs_cuda']}")
    cpu_ref = cpu.predict(ws[:args.n])

    # ---- CPU INT8 ----
    if not args.skip_cpu_int8:
        try:
            qi = _quantize(TorchPredictor(os.path.join(WEIGHTS, "risk.pth"),
                                          os.path.join(WEIGHTS, "forecast.pth"),
                                          bounds=bounds, device="cpu"))
            results["paths"]["cpu_int8"] = _time_batch1(qi, ws, args.warmup, args.n)
            sp = results["paths"]["cpu_fp32"]["p50_ms"] / max(
                results["paths"]["cpu_int8"]["p50_ms"], 1e-6)
            ag = results["agreement_int8_vs_cpu_fp32"] = _agreement(
                cpu_ref, qi.predict(ws[:args.n]), "cpu_int8")
            print(f"  CPU  INT8   p50 {results['paths']['cpu_int8']['p50_ms']:>7} ms · "
                  f"p95 {results['paths']['cpu_int8']['p95_ms']:>7} ms · "
                  f"p99 {results['paths']['cpu_int8']['p99_ms']:>7} ms   "
                  f"→ 相对 CPU fp32 加速 {sp:.2f}×")
            print(f"              与 CPU fp32 一致性：{ag['label']} "
                  f"max|ΔP|={ag['max_abs_delta_p_adverse']} "
                  f"翻转={ag['flag_flips']}/{ag['n']} "
                  f"max|Δ风速|={ag['max_abs_delta_forecast_wind_ms']} m/s")
            # 量化是否划算：既要更快，也要结论一致 —— 只看速度会推出错的结论
            faster = sp > 1.15
            consistent = (ag["flag_flips"] == 0
                          and ag["max_abs_delta_forecast_wind_ms"] < 0.1
                          and ag["max_abs_delta_p_adverse"] < 0.05)
            reasons = ([] if faster else ["没有更快"])
            if not consistent:
                reasons.append("结论不一致（预报风速偏差过大）")
            verdict = ("划算：更快且结论一致" if not reasons
                       else "不划算：" + "；".join(reasons))
            results["paths"]["cpu_int8"]["speedup_vs_cpu_fp32"] = round(sp, 2)
            results["paths"]["cpu_int8"]["verdict"] = verdict
            print(f"              判定：{verdict}")
            print(f"              仅量化 nn.Linear；注意力矩阵与 LayerNorm 仍是 fp32，"
                  f"且本机 CUDA 上无效（PyTorch 量化算子不支持 CUDA）")
        except Exception as exc:
            results["paths"]["cpu_int8"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  CPU  INT8   失败：{type(exc).__name__}: {exc}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("=" * 74)
    print(f"  → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
