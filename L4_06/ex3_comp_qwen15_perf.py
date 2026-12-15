# -*- coding: utf-8 -*-
"""
compare_qwen15_perf_v2.py
---------------------------------------------------------
🎯 功能：
    自动比较 Qwen1.5-1.8B-Chat 模型在 FP16 与 INT4 (GPTQ) 下的性能差异。
    包含加载时间、显存占用、推理速度、模型体积等指标。
    支持离线环境、非标准 CUDA 环境。

🧠 改进特性：
    ✅ 不依赖 GPUtil
    ✅ 支持 local_files_only
    ✅ 使用 torch.cuda.memory_allocated 精确测显存
    ✅ 修正方向符号
    ✅ 自动生成简要总结报告
"""

import os
import time
import torch
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM

# 尝试导入 auto_gptq
try:
    from auto_gptq import AutoGPTQForCausalLM
    has_gptq = True
except ImportError:
    has_gptq = False
    print("⚠️ 未检测到 auto_gptq，将跳过 INT4 模型对比。\n")


# ======================================================
# 🧩 工具函数
# ======================================================
def get_gpu_memory_mb():
    """返回当前显存占用 (MB)"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / 1024 ** 2
    return 0.0


def get_file_size_gb(path):
    """计算模型目录总大小 (GB)"""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024 ** 3)


def run_inference(model, tokenizer, prompt, max_new_tokens=256):
    """执行推理并返回文本、耗时、速度"""
    messages = [
        {"role": "system", "content": "你是一个知识渊博的中文助手，回答要简洁准确。"},
        {"role": "user", "content": prompt}
    ]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)

    print("🧠 正在进行推理 ...")
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    end = time.time()

    gen_ids = outputs[0][inputs.input_ids.shape[-1]:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    duration = end - start
    speed = len(gen_ids) / duration if duration > 0 else 0

    print(f"⚡ 推理耗时 {duration:.2f}s, 平均 {speed:.1f} tok/s\n")
    return gen_text, duration, speed


# ======================================================
# 🧩 模型测试
# ======================================================
def test_model(model_path, model_type="fp16"):
    print(f"\n🔹 正在测试模型: {model_type.upper()} ({model_path})")

    gpu_before = get_gpu_memory_mb()
    start_load = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True,
        local_files_only=True
    )

    if model_type == "int4" and has_gptq:
        model = AutoGPTQForCausalLM.from_quantized(
            model_path,
            device_map="auto",
            use_safetensors=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True
        )

    end_load = time.time()
    gpu_after = get_gpu_memory_mb()

    prompt = "请简要说明大语言模型的基本原理和两个典型应用。"
    text, infer_time, speed = run_inference(model, tokenizer, prompt)

    return {
        "model_type": model_type.upper(),
        "path": model_path,
        "load_time": end_load - start_load,
        "gpu_used": max(0.0, gpu_after - gpu_before),
        "model_size_gb": get_file_size_gb(model_path),
        "infer_time": infer_time,
        "speed": speed,
        "device": str(model.device)
    }


# ======================================================
# 🧩 报告输出
# ======================================================
def compare_results(fp16_res, int4_res):
    print("\n================ 模型量化性能对比报告 ================")
    print(f"{'指标':<22}{'FP16':>12}{'INT4':>12}{'变化比例':>12}")
    print("-" * 60)

    def fmt_change(a, b, higher_is_better=False):
        if a == 0:
            return "-"
        ratio = (b - a) / a * 100
        arrow = "↑" if (ratio > 0 and higher_is_better) or (ratio < 0 and not higher_is_better) else "↓"
        return f"{arrow}{abs(ratio):.1f}%"

    print(f"{'加载时间 (s)':<22}{fp16_res['load_time']:>12.2f}{int4_res['load_time']:>12.2f}{fmt_change(fp16_res['load_time'], int4_res['load_time'], False):>12}")
    print(f"{'显存占用 (MB)':<22}{fp16_res['gpu_used']:>12.0f}{int4_res['gpu_used']:>12.0f}{fmt_change(fp16_res['gpu_used'], int4_res['gpu_used'], False):>12}")
    print(f"{'推理耗时 (s)':<22}{fp16_res['infer_time']:>12.2f}{int4_res['infer_time']:>12.2f}{fmt_change(fp16_res['infer_time'], int4_res['infer_time'], False):>12}")
    print(f"{'推理速度 (tok/s)':<22}{fp16_res['speed']:>12.1f}{int4_res['speed']:>12.1f}{fmt_change(fp16_res['speed'], int4_res['speed'], True):>12}")
    print(f"{'模型体积 (GB)':<22}{fp16_res['model_size_gb']:>12.2f}{int4_res['model_size_gb']:>12.2f}{fmt_change(fp16_res['model_size_gb'], int4_res['model_size_gb'], False):>12}")
    print("-" * 60)
    print(f"FP16 设备: {fp16_res['device']} | INT4 设备: {int4_res['device']}")

    # ⏱️ 自动生成总结报告
    mem_diff = fp16_res["gpu_used"] - int4_res["gpu_used"]
    mem_saving = (mem_diff / fp16_res["gpu_used"] * 100) if fp16_res["gpu_used"] > 0 else 0
    speed_ratio = (int4_res["speed"] / fp16_res["speed"] - 1) * 100

    print("\n📊 自动总结：")
    if speed_ratio >= 0:
        print(f"🚀 INT4 推理速度提升 {speed_ratio:.1f}%，显存节省约 {mem_saving:.1f}% ，模型体积减少约 {(1 - int4_res['model_size_gb'] / fp16_res['model_size_gb']) * 100:.1f}%。")
    else:
        print(f"🐢 INT4 推理速度下降 {abs(speed_ratio):.1f}%，但显存节省约 {mem_saving:.1f}% ，模型体积减少约 {(1 - int4_res['model_size_gb'] / fp16_res['model_size_gb']) * 100:.1f}%。")

    print("✅ 报告生成完成\n")


# ======================================================
# 🧩 主程序入口
# ======================================================
def main():
    model_fp16 = "../models/Qwen1.5-1.8B-Chat"
    model_int4 = "../models/Qwen1.5-mini-4L-GPTQ-4bit"

    res_fp16 = test_model(model_fp16, "fp16")

    if has_gptq and os.path.exists(model_int4):
        res_int4 = test_model(model_int4, "int4")
        compare_results(res_fp16, res_int4)
    else:
        print("⚠️ 未检测到 auto_gptq 或量化模型目录，跳过 INT4 对比。")
        print("FP16 性能结果：", res_fp16)


if __name__ == "__main__":
    main()
