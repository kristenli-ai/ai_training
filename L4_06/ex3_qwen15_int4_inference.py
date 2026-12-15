# -*- coding: utf-8 -*-
"""
Qwen1.5-1.8B-Chat INT4 量化模型性能测试（AutoGPTQ）
---------------------------------------------------------
🎯 功能目标：
  1. 从本地路径加载 AutoGPTQ 量化模型（INT4）
  2. 输出加载时间、显存占用、系统内存占用
  3. 执行中文推理并计算生成速度 (tok/s)
  4. 适合作为第 5 讲「量化后模型性能评估」实操演示脚本

依赖安装：
    pip install torch transformers auto-gptq accelerate psutil GPUtil
"""

# ======================================================
# 📦 导入依赖
# ======================================================
import time
import torch
import psutil
#import GPUtil
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM


# ======================================================
# 🧩 工具函数：资源监控
# ======================================================
def show_resources(tag=""):
    if torch.cuda.is_available():
        mem = torch.cuda.mem_get_info()
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        used = (total - mem[0] / 1024**2)
        print(f"[{tag}] 🧠 GPU显存: {used:.1f}MB / {total:.1f}MB")
    else:
        print(f"[{tag}] ⚠️ 未检测到GPU")


# ======================================================
# 🧩 模型加载函数
# ======================================================
def load_quantized_model(model_path="../models/Qwen1.5-1.8B-Chat-GPTQ-4bit"):
    """
    从本地加载 AutoGPTQ 量化模型。
    支持：
      - local_files_only=True 仅加载本地文件
      - use_safetensors=True 安全高效权重格式
    """
    print(f"🔹 正在从本地路径加载量化模型: {model_path}")
    t0 = time.time()

    # 加载分词器（仅本地）
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)

    # 加载量化模型（AutoGPTQ）
    model = AutoGPTQForCausalLM.from_quantized(
        model_path,
        device_map="auto",            # 自动放入 GPU
        use_safetensors=True,         # 使用 safetensors
        torch_dtype=torch.float16,    # 保持半精度激活层
        trust_remote_code=True,       # 信任模型自定义代码
        disable_exllama=True,         # 关闭 Exllama kernel（兼容性更好）
        local_files_only=True         # 只加载本地模型
    )

    load_time = time.time() - t0
    print(f"✅ 模型加载完成，用时 {load_time:.2f} 秒")

    # 尝试统计参数量
    try:
        num_params = sum(p.numel() for p in model.parameters())
        num_params_billion = num_params / 1e9
        print(f"🪐 模型参数量（近似）: {num_params_billion:.2f} 亿 ({num_params:,})")
    except Exception:
        num_params = 0
        print("⚠️ 无法直接统计量化参数数量（INT4 权重压缩格式）")

    show_resources("加载后")
    return tokenizer, model, load_time, num_params


# ======================================================
# 🧩 推理测试函数
# ======================================================
def run_inference(tokenizer, model, prompt, max_new_tokens=256):
    """执行中文推理并计算生成速度"""
    # 构建标准 Chat 模板
    messages = [
        {"role": "system", "content": "你是一个知识渊博的中文助手，回答要简洁准确。"},
        {"role": "user", "content": prompt}
    ]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)

    print("🧠 正在进行 INT4 推理 ...")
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

    # 解码输出
    gen_ids = outputs[0][inputs.input_ids.shape[-1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    total_time = end - start
    speed = gen_ids.shape[0] / total_time if total_time > 0 else 0

    print("\n==================== 模型回答 ====================")
    print(text)
    print("==================================================\n")
    print(f"⚡ 生成 {gen_ids.shape[0]} tokens 用时 {total_time:.2f} 秒，平均 {speed:.1f} tok/s")

    show_resources("推理后")

    return text, total_time, speed


# ======================================================
# 🧩 主程序入口
# ======================================================
def main():
    """主流程：加载 → 推理 → 输出报告"""
    model_path = "../models/Qwen1.5-mini-4L-GPTQ-4bit"
    prompt = "请用简洁的语言介绍一下大语言模型的基本原理和两个典型应用。"

    # 加载模型
    tokenizer, model, load_time, num_params = load_quantized_model(model_path)

    # 执行推理
    text, infer_time, tok_speed = run_inference(tokenizer, model, prompt)

    # 性能汇总
    print("\n==================== 性能汇总报告 ====================")
    print(f"📦 模型路径: {model_path}")
    print(f"🪐 参数数量(近似): {num_params:,}")
    print(f"⏱️ 加载耗时: {load_time:.2f} 秒")
    print(f"⚡ 推理耗时: {infer_time:.2f} 秒")
    print(f"🚀 平均生成速度: {tok_speed:.1f} tok/s")
    print("======================================================\n")


# ======================================================
# 🚀 程序执行入口
# ======================================================
if __name__ == "__main__":
    main()
