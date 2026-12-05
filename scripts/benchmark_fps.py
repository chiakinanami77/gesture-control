"""
本地量化评测脚本（用于大作业文档的“对比实验与量化指标”章节）：
1. 评测 ONNX 模型在本机上的平均推理延迟（ms）与吞吐 FPS
2. 量化对比 NoFilter / EMAFilter / OneEuroFilter 在模拟抖动轨迹上的平滑效果（标准差与跟踪延迟）
"""

import argparse
import os
import sys
import time

import numpy as np
import yaml

# 将项目根目录加入模块搜索路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detector import ONNXGestureDetector
from src.smoother import EMAFilter, NoFilter, OneEuroFilter


def benchmark_onnx(model_path: str, class_names: dict, input_size: int, runs: int = 100) -> None:
    if not os.path.exists(model_path):
        print(f"[Skip] 未找到 {model_path}，跳过 ONNX 推理测速。")
        return

    detector = ONNXGestureDetector(model_path, class_names, input_size=input_size)
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    # 预热 10 帧
    for _ in range(10):
        detector.detect(dummy_frame)

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.detect(dummy_frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms
    print("\n=== ONNX 推理性能评测 ===")
    print(f"后端 Provider : {detector.active_provider}")
    print(f"输入分辨率    : {input_size}x{input_size}")
    print(f"平均延迟      : {mean_ms:.2f} ms")
    print(f"P95 延迟      : {p95_ms:.2f} ms")
    print(f"理论推理 FPS  : {fps:.1f} FPS")


def benchmark_smoothers() -> None:
    """
    构造 30 FPS 下的合成光标轨迹：
    前半段静止悬停（叠加高斯检测抖动，测防抖能力），后半段快速直线移动（测跟手延迟）。
    """
    rng = np.random.default_rng(42)
    fps = 30.0
    dt = 1.0 / fps
    n_static = 90
    n_move = 60

    true_x = np.concatenate([np.full(n_static, 500.0), np.linspace(500.0, 1400.0, n_move)])
    true_y = np.concatenate([np.full(n_static, 400.0), np.linspace(400.0, 700.0, n_move)])
    noisy_x = true_x + rng.normal(0, 6.0, size=len(true_x))
    noisy_y = true_y + rng.normal(0, 6.0, size=len(true_y))

    filters = {
        "NoFilter (Baseline)": NoFilter(),
        "EMA (alpha=0.35)": EMAFilter(alpha=0.35),
        "OneEuroFilter": OneEuroFilter(min_cutoff=1.2, beta=0.008),
    }

    print("\n=== 光标平滑滤波器对比评测（可直接用于报告表格） ===")
    print(f"{'Filter':<22} | {'Static Jitter Std (px)':<22} | {'Move Lag RMSE (px)':<18}")
    print("-" * 68)
    for name, flt in filters.items():
        out_x, out_y = [], []
        for i in range(len(true_x)):
            fx, fy = flt.update(float(noisy_x[i]), float(noisy_y[i]), i * dt)
            out_x.append(fx)
            out_y.append(fy)
        out_x = np.array(out_x)
        out_y = np.array(out_y)

        # 静止段抖动标准差（越小越稳）
        static_jitter = np.sqrt(np.var(out_x[:n_static]) + np.var(out_y[:n_static]))
        # 移动段跟踪误差 RMSE（越小越跟手）
        move_rmse = np.sqrt(
            np.mean((out_x[n_static:] - true_x[n_static:]) ** 2 + (out_y[n_static:] - true_y[n_static:]) ** 2)
        )
        print(f"{name:<22} | {static_jitter:<22.2f} | {move_rmse:<18.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.v2.yaml")
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    class_names = {int(k): str(v) for k, v in cfg["classes"].items()}
    benchmark_onnx(
        cfg["model"]["path"],
        class_names,
        int(cfg["model"].get("input_size", 640)),
        runs=args.runs,
    )
    benchmark_smoothers()


if __name__ == "__main__":
    main()
