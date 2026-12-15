# -*- coding: utf-8 -*-
"""
ex3_inference.py
--------------------------------------------------
Qwen1.5-1.8B-Chat 单卡 / 多卡 通用推理脚本
可直接用于课堂演示或实际部署。
--------------------------------------------------
单卡运行:
  python ex3_inference.py \
    --model ../models/Qwen1.5-1.8B-Chat \
    --dtype bf16

多卡运行 (示例 2-way Tensor + 2-way Pipeline):
  deepspeed --num_gpus=4 ex3_inference.py \
    --model ../models/Qwen1.5-1.8B-Chat \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 2 \
    --dtype bf16
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse, time

def main():
    # -------------------------------------------------
    # 1️⃣ 参数设置
    # -------------------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="../models/Qwen1.5-1.8B-Chat",
                        help="模型路径或 Hugging Face 名称")
    parser.add_argument("--dtype", type=str, default="bf16",
                        help="精度类型: fp16 / bf16 / fp32")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="张量并行数（多卡用）")
    parser.add_argument("--pipeline-parallel-size", type=int, default=1,
                        help="流水线并行数（多卡用）")
    parser.add_argument("--prompt", type=str,
                        default="Explain how tensor and pipeline parallelism work together.",
                        help="输入提示词")
    args = parser.parse_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map.get(args.dtype.lower(), torch.bfloat16)

    print(f"🚀 Loading model from {args.model}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # -------------------------------------------------
    # 2️⃣ 加载模型（自动支持单卡/多卡）
    # -------------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto"   # 单卡: 全加载；多卡: 自动分布
    )
    t1 = time.time()
    print(f"✅ Model loaded in {t1 - t0:.2f}s")

    # -------------------------------------------------
    # 3️⃣ 准备输入 Prompt
    # -------------------------------------------------
    prompt = args.prompt
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # -------------------------------------------------
    # 4️⃣ 执行推理
    # -------------------------------------------------
    print("💬 Generating response ...")
    torch.cuda.synchronize()
    t_start = time.time()
    outputs = model.generate(**inputs, max_new_tokens=120)
    torch.cuda.synchronize()
    t_end = time.time()

    # -------------------------------------------------
    # 5️⃣ 输出结果与性能指标
    # -------------------------------------------------
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n================= Model Output =================")
    print(result)
    print("================================================")
    print(f"🕒 Inference time: {t_end - t_start:.2f}s")
    print(f"📉 Max GPU memory used: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

if __name__ == "__main__":
    main()
