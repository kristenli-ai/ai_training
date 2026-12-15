# -*- coding: utf-8 -*-
"""
Qwen1.5-1.8B-Chat 纯 PyTorch PTQ精度量化 + 性能对比版
----------------------------------------------------------
功能：
1️⃣ 不依赖 bitsandbytes；
2️⃣ 对 Linear 层执行伪量化；
3️⃣ 对比量化前后：
    • 推理时间
    • 显存占用
    • 输出文本相似度（精度变化）
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

# ============================
# 1️⃣ 参数设置
# ============================
MODEL_IN = "../models/Qwen1.5-1.8B-Chat"
MODEL_OUT = "../models/Qwen1.5-1.8B-Hybrid-PyTorchINT8"
PROMPT = "请解释大模型混合精度量化的原理和好处。"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(MODEL_OUT, exist_ok=True)

# ============================
# 2️⃣ 定义伪量化函数
# ============================
def fake_quantize_tensor(tensor, num_bits=8):
    """简化的伪量化：将张量值离散化到 INT8 范围"""
    qmin = - (2 ** (num_bits - 1))
    qmax = (2 ** (num_bits - 1)) - 1
    scale = tensor.abs().max() / qmax if tensor.abs().max() > 0 else 1.0
    quantized = torch.clamp(torch.round(tensor / scale), qmin, qmax) * scale
    return quantized

# ============================
# 3️⃣ 定义混合量化函数
# ============================
def apply_hybrid_quantization(model):
    """
    对 Linear 层执行伪量化，保留 LayerNorm / Embedding / LMHead。
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(skip in name.lower() for skip in ["lm_head", "norm", "embed"]):
                continue
            with torch.no_grad():
                module.weight.data = fake_quantize_tensor(module.weight.data)
                if module.bias is not None:
                    module.bias.data = fake_quantize_tensor(module.bias.data)
    return model

# ============================
# 4️⃣ 定义推理函数（统计时间+显存）
# ============================
def benchmark_inference(model, tokenizer, prompt, device, label="模型"):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.time()
    with torch.inference_mode():
        gen_tokens = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            temperature=0.7,
            eos_token_id=tokenizer.eos_token_id
        )
    end = time.time()

    output = tokenizer.decode(gen_tokens[0], skip_special_tokens=True)
    mem = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
    elapsed = end - start

    print(f"⏱️ {label} 推理耗时: {elapsed:.2f}s, 峰值显存: {mem:.1f} MB")
    return output, elapsed, mem

# ============================
# 5️⃣ 加载模型
# ============================
print("🔹 加载 Qwen1.5-1.8B-Chat 模型 (FP16 baseline)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_IN, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_IN,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()
print("✅ 模型加载完成")

# ============================
# 6️⃣ 基线模型推理
# ============================
print("\n🚀 [阶段1] FP16 原始模型推理中...")
output_fp16, t_fp16, m_fp16 = benchmark_inference(model, tokenizer, PROMPT, DEVICE, "FP16模型")

# ============================
# 7️⃣ 应用混合量化并推理
# ============================
print("\n🚀 [阶段2] 应用 PyTorch 混合量化...")
t0 = time.time()
model_q = apply_hybrid_quantization(model)
t1 = time.time()
print(f"✅ 量化完成，用时 {t1 - t0:.2f}s")

print("\n🧠 [阶段3] 量化后模型推理中...")
output_q, t_q, m_q = benchmark_inference(model_q, tokenizer, PROMPT, DEVICE, "Hybrid量化模型")

# ============================
# 8️⃣ 输出结果对比
# ============================
print("\n—— 模型输出对比 ——")
print(f"[FP16 模型输出] {output_fp16[:200]}...")
print(f"[Hybrid 模型输出] {output_q[:200]}...")

# ============================
# 9️⃣ 精度相似度评估（余弦相似度）
# ============================
def cosine_similarity(a, b):
    """简易文本余弦相似度（基于 token embedding 平均值）"""
    with torch.no_grad():
        ta = tokenizer(a, return_tensors="pt").to(DEVICE)
        tb = tokenizer(b, return_tensors="pt").to(DEVICE)
        ea = model_q.model.embed_tokens(ta["input_ids"]).mean(dim=1)
        eb = model_q.model.embed_tokens(tb["input_ids"]).mean(dim=1)
        return F.cosine_similarity(ea, eb).item()

sim = cosine_similarity(output_fp16, output_q)
print(f"\n📊 精度相似度（余弦相似度）: {sim:.4f}")

# ============================
# 🔚 最终性能报告
# ============================
print("\n📈 —— 性能对比报告 ——")
print(f"推理时间: FP16={t_fp16:.2f}s → Hybrid={t_q:.2f}s")
print(f"显存占用: FP16={m_fp16:.1f}MB → Hybrid={m_q:.1f}MB")
print(f"输出相似度: {sim:.4f}")

# ============================
# 🔄 保存量化模型
# ============================
print(f"\n💾 保存混合量化模型到 {MODEL_OUT}")
model_q.save_pretrained(MODEL_OUT)
tokenizer.save_pretrained(MODEL_OUT)
print("🎉 完成：模型可直接用于混合精度推理。")
