# -*- coding: utf-8 -*-
"""
ex1_vram_estimator.py
---------------------------------------------------
LLM 显存估算练习脚本

功能：
1) 估算总显存：Total ≈ Weights + KV Cache + Runtime Overhead
2) 支持分别设置：权重精度(weight precision) 与 KV 精度(kv precision)
3) 支持用 hidden_size 或 (heads, head_dim) 进行 KV 计算
4) 扫描不同的 seq_len / batch_size 输出对比表
5) 判断是否能放入常见 GPU 显存（16/24/48/80/96/128GB）

公式：
- Weights(GB) = Params * bytes_per_param / 1024^3
- KV(GB) = 2 * L * S * B * hidden_size * bytes_per_elem / 1024^3
  说明：2 表示存 K 和 V； hidden_size = heads * head_dim
- Runtime Overhead ≈ overhead_ratio * (W + KV) ，默认 20%

示例（Llama类 7B, L=32, H=32, D=128, FP16, S=2048, B=4）：
  python ex1_vram_estimator.py --params-b 7 --layers 32 --heads 32 --head-dim 128 \
      --w-precision fp16 --kv-precision fp16 --seq-len 2048 --batch 4
"""

import argparse
from typing import Optional, List, Tuple

BYTES_MAP = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

COMMON_GPUS_GB = [16, 24, 40, 48, 80, 96, 128]

def gb(x_bytes: float) -> float:
    """Bytes -> GB (1024^3)"""
    return x_bytes / (1024 ** 3)

def fmt(x: float) -> str:
    return f"{x:,.2f}"

def validate_args(args: argparse.Namespace) -> None:
    if args.hidden_size is None and (args.heads is None or args.head_dim is None):
        raise ValueError("必须提供 --hidden-size 或 (--heads 与 --head-dim) 之一，用于计算 KV。")
    if args.w_precision.lower() not in BYTES_MAP:
        raise ValueError(f"--w-precision 无效：{args.w_precision}，可选：{list(BYTES_MAP.keys())}")
    if args.kv_precision.lower() not in BYTES_MAP:
        raise ValueError(f"--kv-precision 无效：{args.kv_precision}，可选：{list(BYTES_MAP.keys())}")
    if args.params_b <= 0 or args.layers <= 0 or args.seq_len <= 0 or args.batch <= 0:
        raise ValueError("参数 --params-b / --layers / --seq-len / --batch 必须为正数。")
    if not (0.0 <= args.overhead_ratio <= 1.0):
        raise ValueError("--overhead-ratio 需在 [0,1] 区间，如 0.2 表示 20% 运行开销。")

def effective_hidden_size(args: argparse.Namespace) -> int:
    if args.hidden_size is not None:
        return int(args.hidden_size)
    # heads * head_dim
    return int(args.heads) * int(args.head_dim)

def estimate_weights_gb(params_b: float, w_precision: str) -> float:
    bytes_per_param = BYTES_MAP[w_precision.lower()]
    return gb(params_b * 1e9 * bytes_per_param)

def estimate_kv_gb(layers: int, seq_len: int, batch: int, hidden_size: int, kv_precision: str) -> float:
    bytes_per_elem = BYTES_MAP[kv_precision.lower()]
    # 2 * L * S * B * hidden_size * bytes
    return gb(2.0 * layers * seq_len * batch * hidden_size * bytes_per_elem)

def estimate_total(params_b: float,
                   layers: int,
                   seq_len: int,
                   batch: int,
                   w_precision: str,
                   kv_precision: str,
                   hidden_size: int,
                   overhead_ratio: float = 0.2) -> Tuple[float, float, float, float]:
    """返回 (W, KV, R, Total)，单位 GB"""
    w_gb = estimate_weights_gb(params_b, w_precision)
    kv_gb = estimate_kv_gb(layers, seq_len, batch, hidden_size, kv_precision)
    r_gb = overhead_ratio * (w_gb + kv_gb)
    total_gb = w_gb + kv_gb + r_gb
    return w_gb, kv_gb, r_gb, total_gb

def print_header(title: str):
    print("=" * 80)
    print(title)
    print("=" * 80)

def print_summary(params_b: float, layers: int, hidden_size: int, w_prec: str, kv_prec: str,
                  seq_len: int, batch: int, overhead_ratio: float,
                  w_gb: float, kv_gb: float, r_gb: float, total_gb: float) -> None:
    print_header("配置摘要")
    print(f"- 参数量 Params:           {params_b} B")
    print(f"- 层数 Layers:             {layers}")
    print(f"- Hidden Size:             {hidden_size}")
    print(f"- 权重精度 Weight Prec:    {w_prec}  (bytes/param={BYTES_MAP[w_prec.lower()]})")
    print(f"- KV精度 KV Prec:          {kv_prec} (bytes/elem={BYTES_MAP[kv_prec.lower()]})")
    print(f"- 上下文长度 Seq Len:      {seq_len}")
    print(f"- 并发批量 Batch:          {batch}")
    print(f"- 运行开销比例 Overhead:   {overhead_ratio*100:.0f}%")
    print()
    print_header("显存估算（GB）")
    print(f"- 权重 Weights:            {fmt(w_gb)} GB")
    print(f"- KV Cache:                {fmt(kv_gb)} GB")
    print(f"- 运行开销 Overhead:       {fmt(r_gb)} GB")
    print(f"=> 总计 Total:             {fmt(total_gb)} GB")
    print()

    print_header("常见 GPU 容量适配（是否可放入单卡）")
    for cap in COMMON_GPUS_GB:
        ok = "✅ 适配" if total_gb <= cap * 0.98 else "❌ 超出"
        print(f"- {cap} GB : {ok}")
    print()

def sweep_table(params_b: float, layers: int, hidden_size: int,
                w_prec: str, kv_prec: str,
                seq_list: List[int], batch_list: List[int],
                overhead_ratio: float) -> None:
    print_header("扫表（SeqLen × Batch）总显存 / GB")
    # 表头
    header = "SeqLen\\Batch | " + " | ".join([f"{b:>6d}" for b in batch_list])
    print(header)
    print("-" * len(header))
    for s in seq_list:
        row_vals = []
        for b in batch_list:
            _, _, _, tot = estimate_total(
                params_b=params_b, layers=layers, seq_len=s, batch=b,
                w_precision=w_prec, kv_precision=kv_prec,
                hidden_size=hidden_size, overhead_ratio=overhead_ratio
            )
            row_vals.append(f"{tot:>6.1f}")
        print(f"{s:>12d} | " + " | ".join(row_vals))
    print()

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LLM 显存估算练习脚本（权重/缓存/运行开销）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # 基本参数
    p.add_argument("--params-b", type=float, default=7.0, help="模型参数量（十亿为单位），如 7 表示 7B")
    p.add_argument("--layers", type=int, default=32, help="Transformer 层数 L")
    # hidden_size 或 heads+head_dim 二选一
    p.add_argument("--hidden-size", type=int, default=None, help="模型隐藏维度（等于 heads * head_dim）")
    p.add_argument("--heads", type=int, default=None, help="注意力头数 H")
    p.add_argument("--head-dim", type=int, default=None, help="每头维度 D")

    # 精度
    p.add_argument("--w-precision", type=str, default="fp16", choices=list(BYTES_MAP.keys()), help="权重精度")
    p.add_argument("--kv-precision", type=str, default="fp16", choices=list(BYTES_MAP.keys()), help="KV 精度")

    # 运行参数
    p.add_argument("--seq-len", type=int, default=2048, help="上下文长度 S")
    p.add_argument("--batch", type=int, default=4, help="并发批量 B")
    p.add_argument("--overhead-ratio", type=float, default=0.2, help="运行开销比例（例如 0.2 表示 20%）")

    # 扫表
    p.add_argument("--sweep-seq", type=str, default="1024,2048,4096", help="扫表：逗号分隔序列长度列表")
    p.add_argument("--sweep-batch", type=str, default="1,2,4,8", help="扫表：逗号分隔批量列表")

    return p

def main():
    args = build_argparser().parse_args()
    validate_args(args)
    hsz = effective_hidden_size(args)

    # 计算主配置
    w_gb, kv_gb, r_gb, total_gb = estimate_total(
        params_b=args.params_b,
        layers=args.layers,
        seq_len=args.seq_len,
        batch=args.batch,
        w_precision=args.w_precision,
        kv_precision=args.kv_precision,
        hidden_size=hsz,
        overhead_ratio=args.overhead_ratio
    )

    # 输出摘要与结果
    print_summary(
        params_b=args.params_b, layers=args.layers, hidden_size=hsz,
        w_prec=args.w_precision, kv_prec=args.kv_precision,
        seq_len=args.seq_len, batch=args.batch, overhead_ratio=args.overhead_ratio,
        w_gb=w_gb, kv_gb=kv_gb, r_gb=r_gb, total_gb=total_gb
    )

    # 扫表
    seq_list = [int(x) for x in args.sweep_seq.split(",") if x.strip()]
    batch_list = [int(x) for x in args.sweep_batch.split(",") if x.strip()]
    sweep_table(
        params_b=args.params_b, layers=args.layers, hidden_size=hsz,
        w_prec=args.w_precision, kv_prec=args.kv_precision,
        seq_list=seq_list, batch_list=batch_list,
        overhead_ratio=args.overhead_ratio
    )

    # 备注提示
    print_header("提示")
    print("- 若仅已知 hidden_size，可直接用 --hidden-size 指定，无需 --heads 与 --head-dim。")
    print("- 若已知 (heads, head_dim)，可用两者的乘积作为 hidden_size（两种写法等价）。")
    print("- 可用 --w-precision 与 --kv-precision 分别指定权重与缓存精度（常见为 fp16/bf16）。")
    print("- 运行开销（Overhead）含 CUDA 缓存、临时张量与碎片，默认 20%，可用 --overhead-ratio 调整。")
    print("- 扫表输出用于观察 S/B 对显存的线性影响，便于确定并发与上下文上限。")
    print("=" * 80)

if __name__ == "__main__":
    main()
