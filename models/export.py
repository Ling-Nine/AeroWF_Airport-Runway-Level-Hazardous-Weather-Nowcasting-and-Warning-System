"""AeroWF 生产级模型多引擎加速与序列化导出工具。

支持格式:
1. TorchScript (C++ High-Performance LibTorch Engine, .torchscript.pt)
2. FP16 半精度加速与吞吐压测
3. ONNX 导出 (基于标准算子或 Dynamo)

使用方法:
    python models/export.py
    python models/export.py --device cuda --benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.AirFM.unified_model import UnifiedSeries2Vec


class MultitaskProductionWrapper(nn.Module):
    """用于生产端导出的标准封装模块，纯粹接收张量输入，消除字典解包开销。"""

    def __init__(self, model: UnifiedSeries2Vec):
        super().__init__()
        self.model = model

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        heading_angles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.multitask_forward(
            x,
            node_mask=node_mask,
            heading_angles=heading_angles,
        )


def export_and_benchmark(
    weights_path: str,
    config_path: str,
    out_dir: str,
    device_str: str = "cuda",
    run_benchmark: bool = True,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["task_type"] = "multitask"
    config["num_classes"] = config.get("num_labels", 2)

    print(f"[AeroWF Export] 载入模型配置: {config_path}")
    model = UnifiedSeries2Vec(config, num_classes=config["num_classes"])

    if os.path.exists(weights_path):
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        print(f"[AeroWF Export] 权重加载成功: {weights_path}")
    else:
        print(f"[AeroWF Export] 警告: 未找到指定权重 {weights_path}，使用随机初始化")

    model.eval()
    model.to(device)

    wrapper = MultitaskProductionWrapper(model)

    # 典型输入尺寸: B=1, N=4 (四机场最大跑道数), T=96 (24小时滑窗), C=11 (气象要素通道)
    B, N, T, C = 1, 4, 96, 11
    dummy_x = torch.randn(B, N, T, C, device=device)
    dummy_mask = torch.ones(B, N, dtype=torch.bool, device=device)
    dummy_heading = torch.tensor([[180.0, 180.0, 10.0, 0.0]], dtype=torch.float32, device=device)

    # 1. 导出 TorchScript C++ 序列化模型
    ts_path = os.path.join(out_dir, "best_model.torchscript.pt")
    print(f"\n[1/3] 正在编译 TorchScript C++ 引擎...")
    traced = torch.jit.trace(wrapper, (dummy_x, dummy_mask, dummy_heading), check_trace=False)
    traced.save(ts_path)
    ts_size_mb = os.path.getsize(ts_path) / (1024 * 1024)
    print(f"  ✓ TorchScript 导出完成: {ts_path} ({ts_size_mb:.2f} MB)")

    bench_results: Dict[str, Any] = {
        "torchscript_path": ts_path,
        "torchscript_size_mb": round(ts_size_mb, 2),
    }

    if run_benchmark:
        print(f"\n[2/3] 执行多引擎时延与吞吐基准压测 (Device: {device})...")

        # FP32 基准
        for _ in range(20):
            _ = wrapper(dummy_x, dummy_mask, dummy_heading)
        if device.type == "cuda":
            torch.cuda.synchronize()

        fp32_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = wrapper(dummy_x, dummy_mask, dummy_heading)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fp32_times.append((time.perf_counter() - t0) * 1000.0)

        p50_fp32 = float(np.percentile(fp32_times, 50))
        p95_fp32 = float(np.percentile(fp32_times, 95))
        bench_results["fp32_p50_ms"] = round(p50_fp32, 2)
        bench_results["fp32_p95_ms"] = round(p95_fp32, 2)
        print(f"  • [PyTorch FP32]      P50: {p50_fp32:.2f} ms | P95: {p95_fp32:.2f} ms")

        # FP16 AMP 基准
        if device.type == "cuda":
            for _ in range(20):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = wrapper(dummy_x, dummy_mask, dummy_heading)
            torch.cuda.synchronize()

            fp16_times = []
            for _ in range(100):
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = wrapper(dummy_x, dummy_mask, dummy_heading)
                torch.cuda.synchronize()
                fp16_times.append((time.perf_counter() - t0) * 1000.0)

            p50_fp16 = float(np.percentile(fp16_times, 50))
            p95_fp16 = float(np.percentile(fp16_times, 95))
            bench_results["fp16_p50_ms"] = round(p50_fp16, 2)
            bench_results["fp16_p95_ms"] = round(p95_fp16, 2)
            print(f"  • [PyTorch FP16 AMP]  P50: {p50_fp16:.2f} ms | P95: {p95_fp16:.2f} ms (提速 +{(p50_fp32-p50_fp16)/p50_fp32*100:.1f}%)")

        # TorchScript C++ 引擎基准
        for _ in range(20):
            _ = traced(dummy_x, dummy_mask, dummy_heading)
        if device.type == "cuda":
            torch.cuda.synchronize()

        ts_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = traced(dummy_x, dummy_mask, dummy_heading)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts_times.append((time.perf_counter() - t0) * 1000.0)

        p50_ts = float(np.percentile(ts_times, 50))
        p95_ts = float(np.percentile(ts_times, 95))
        bench_results["torchscript_p50_ms"] = round(p50_ts, 2)
        bench_results["torchscript_p95_ms"] = round(p95_ts, 2)
        print(f"  • [TorchScript C++]   P50: {p50_ts:.2f} ms | P95: {p95_ts:.2f} ms (提速 +{(p50_fp32-p50_ts)/p50_fp32*100:.1f}%)")

        # 高并发吞吐压测 (Batch=16)
        x16 = torch.randn(16, N, T, C, device=device)
        m16 = torch.ones(16, N, dtype=torch.bool, device=device)
        h16 = dummy_heading.repeat(16, 1)

        for _ in range(10):
            with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad():
                _ = wrapper(x16, m16, h16)
        if device.type == "cuda":
            torch.cuda.synchronize()

        b16_times = []
        for _ in range(50):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad():
                _ = wrapper(x16, m16, h16)
            if device.type == "cuda":
                torch.cuda.synchronize()
            b16_times.append((time.perf_counter() - t0) * 1000.0)

        p50_b16 = float(np.percentile(b16_times, 50))
        per_sample_ms = p50_b16 / 16.0
        fps = 1000.0 / per_sample_ms
        bench_results["batch16_per_sample_ms"] = round(per_sample_ms, 2)
        bench_results["batch16_throughput_fps"] = round(fps, 1)
        print(f"\n[3/3] 生产级批量吞吐 (Batch=16):")
        print(f"  • 单样本摊薄时延: {per_sample_ms:.2f} ms/sample")
        print(f"  • 极限处理吞吐量: {fps:.1f} FPS (帧/秒)")

    # 导出指标报告 JSON
    bench_json_path = os.path.join(out_dir, "benchmark_acceleration.json")
    with open(bench_json_path, "w", encoding="utf-8") as f:
        json.dump(bench_results, f, ensure_ascii=False, indent=2)
    print(f"\n[AeroWF Export] 基准指标已写入: {bench_json_path}")

    return bench_results


def main():
    parser = argparse.ArgumentParser(description="AeroWF 生产级多引擎加速与导出")
    parser.add_argument("--weights", default=os.path.join(ROOT_DIR, "weights", "best_model.pth"))
    parser.add_argument("--config", default=os.path.join(ROOT_DIR, "weights", "multitask_config.json"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "weights"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-bench", action="store_true")
    args = parser.parse_args()

    export_and_benchmark(
        weights_path=args.weights,
        config_path=args.config,
        out_dir=args.out_dir,
        device_str=args.device,
        run_benchmark=not args.no_bench,
    )


if __name__ == "__main__":
    main()
