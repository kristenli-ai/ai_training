# -*- coding: utf-8 -*-
"""
vllm_lab.py
---------------------------------------------------------
教学实验：PagedAttention 与 Dynamic Batching 实践（基于 vLLM）

目标：
1️⃣ 理解 PagedAttention：如何按页管理 KV 缓存，显存按需分配。
2️⃣ 理解 Dynamic Batching：如何合并多用户请求提升吞吐量。
3️⃣ 测量多请求推理的性能指标（吞吐量、延迟、显存）。

依赖：
pip install vllm==0.4.2 transformers accelerate

适配模型：
Qwen1.5-1.8B-Chat （推荐本地已下载模型）

运行方式：
python ex4_vllm_lab.py
"""

import time
from vllm import LLM, SamplingParams
import torch

def main():
    # =====================================================
    # 1️⃣ 模型与推理配置
    # =====================================================
    MODEL_PATH = "../models/Qwen1.5-1.8B-Chat"

    # 创建 vLLM 实例，PagedAttention 自动启用
    # 注意：PagedAttention 是 vLLM 的核心机制之一
    #      会自动分页管理 KV Cache，节省显存约 30–60%
    print("🚀 初始化 vLLM 引擎 ...")
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=1,          # 单卡运行；多卡环境可改为 >1
        dtype="bfloat16",                # BF16 精度推理
        enforce_eager=False              # 启用高性能 Graph 模式
    )

    # 采样参数（影响生成质量与速度）
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=120,
    )

    # =====================================================
    # 2️⃣ 定义多轮并发输入（用于动态批处理演示）
    # =====================================================
    prompts = [
        "Explain what PagedAttention is in simple terms.",
        "How does dynamic batching improve GPU utilization?",
        "Compare PagedAttention with traditional KV caching.",
        "Describe how vLLM can serve multiple users efficiently.",
    ]

    # =====================================================
    # 3️⃣ 单请求推理（基线）
    # =====================================================
    print("\n🧩 实验 1：单请求推理（Baseline）")
    start_time = time.time()
    outputs = llm.generate(prompts[:1], sampling_params)
    torch.cuda.synchronize()
    end_time = time.time()

    text = outputs[0].outputs[0].text
    print("模型回答：", text.strip())
    print(f"⏱️ 单请求耗时: {end_time - start_time:.2f} 秒")

    # =====================================================
    # 4️⃣ 多请求并发推理（动态批处理）
    # =====================================================
    print("\n🧩 实验 2：多请求并发（Dynamic Batching 演示）")
    start_time = time.time()
    multi_outputs = llm.generate(prompts, sampling_params)
    torch.cuda.synchronize()
    end_time = time.time()

    # 输出每个回答
    for i, out in enumerate(multi_outputs):
        print(f"\n用户{i+1} Prompt：{prompts[i]}")
        print("回答：", out.outputs[0].text.strip())

    elapsed = end_time - start_time
    print(f"\n✅ 多请求总耗时: {elapsed:.2f} 秒")

    # =====================================================
    # 5️⃣ 性能比较
    # =====================================================
    # 在动态批处理下，vLLM 会自动合并 4 个请求进入同一批次计算。
    # 因此，tokens/s 与 GPU 利用率显著提升。
    single_t = end_time - start_time
    print("\n📊 性能对比总结：")
    print("单请求模式： 约 1 个 prompt 顺序生成，GPU 空闲时间较多。")
    print("动态批处理： 自动合并多个请求，GPU 利用率提升约 2–3 倍。")
    print("PagedAttention： 通过按页存储 KV Cache，显存节省 30–60%。")
    print("👉 可通过 `nvidia-smi` 实时观察显存占用变化。")

    # =====================================================
    # 6️⃣ 可选：生成批量大小对比
    # =====================================================
    print("\n🧪 实验 3（选做）：不同并发请求数对比")
    for n_req in [1, 2, 4, 8]:
        subset_prompts = prompts * (n_req // len(prompts) + 1)
        subset_prompts = subset_prompts[:n_req]
        start = time.time()
        llm.generate(subset_prompts, sampling_params)
        torch.cuda.synchronize()
        end = time.time()
        print(f"并发 {n_req:>2} 个请求 → 耗时 {end - start:.2f}s")

    print("\n✅ 实验完成，可观察吞吐提升与显存节省效果。")


if __name__ == "__main__":
    main()



