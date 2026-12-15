# -*- coding: utf-8 -*-
"""
Qwen1.5-1.8B-Chat 模型 4-bit 量化（最终稳定增强版，4条校准样本）
---------------------------------------------------------
✅ 功能说明：
  - 自动检测量化成功与否（避免 save_quantized 报错）
  - GPU / CPU 自适应运行
  - 支持新版 AutoGPTQ：必须带 attention_mask
  - 自动打印显存与运行总耗时
  - 推理验证阶段防止 device=None 报错
  - 自动屏蔽 ExLlama 内核警告
"""

# ======================================================
# 导入依赖库
# ======================================================
import os
import shutil
import time
import torch
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

# ======================================================
# 1️⃣ 基本参数设置
# ======================================================
MODEL_DIR = "../models/Qwen1.5-1.8B-Chat"          # 原始模型目录
#MODEL_DIR = "../models/Qwen1.5-mini-4L"             # ⚙️ 建议先用裁剪版调试
SAVE_DIR  = "../models/Qwen1.5-mini-4L-GPTQ-4bit"   # 输出路径

BITS = 4
GROUP_SIZE = 128
DESC_ACT = False

# 自动检测设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"▶ 当前设备: {device}")
if torch.cuda.is_available():
    print(f"💡 GPU 名称: {torch.cuda.get_device_name(0)}")
    print(f"💾 总显存: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB\n")

# ======================================================
# 2️⃣ 准备输出目录
# ======================================================
print("🧹 清理旧量化目录...")
shutil.rmtree(SAVE_DIR, ignore_errors=True)
os.makedirs(SAVE_DIR, exist_ok=True)
print("✅ 输出目录准备完成。\n")

# ======================================================
# 3️⃣ 加载分词器与校准样本
# ======================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ✅ 四条校准样本，覆盖中英双语 + 技术/常识/推理场景
calib_texts = [
    "请简要说明人工智能的基本概念和主要应用领域。",
    "Describe the architecture and key components of a Transformer model.",
    "Explain why model quantization is essential for deploying large language models efficiently.",
    "请总结深度学习模型在语音识别和自然语言处理中的应用场景。"
]

examples = []
for text in calib_texts:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    # ✅ AutoGPTQ 新版要求 attention_mask
    examples.append({
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device)
    })
print(f"✅ 已准备 {len(examples)} 条校准样本。\n")

# ======================================================
# 4️⃣ 配置量化参数
# ======================================================
quantize_config = BaseQuantizeConfig(
    bits=BITS,
    group_size=GROUP_SIZE,
    desc_act=DESC_ACT,
    sym=False,
    true_sequential=True,
    damp_percent=0.01,
)
print(f"⚙️ 量化配置: bits={BITS}, group_size={GROUP_SIZE}, desc_act={DESC_ACT}\n")

# ======================================================
# 5️⃣ 执行量化
# ======================================================
print("🚀 正在加载模型 ...")
start_time = time.time()

model = AutoGPTQForCausalLM.from_pretrained(
    MODEL_DIR,
    quantize_config,
    trust_remote_code=True,
    use_safetensors=True
).to(device)

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"📊 当前显存占用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

print("🧠 开始执行 GPTQ 量化 ...（可能需要几分钟）")
model.quantize(examples)

# ======================================================
# 6️⃣ 检查量化结果
# ======================================================
is_quantized = getattr(model, "quantized", False)
if not is_quantized:
    print("❌ 检测到模型未量化成功，请检查显存或样本格式。")
    print("💡 建议措施：减少校准样本长度，或改用更小模型调试。")
    exit(1)
print("✅ 模型量化成功！\n")

# ======================================================
# 7️⃣ 保存模型
# ======================================================
print(f"💾 正在保存量化模型到 {SAVE_DIR}")
try:
    model.save_quantized(SAVE_DIR, use_safetensors=True)
except Exception as e:
    print(f"❌ 保存量化模型失败: {e}")
    exit(1)
tokenizer.save_pretrained(SAVE_DIR)

elapsed = time.time() - start_time
print(f"✅ 保存完成，阶段耗时 {elapsed:.1f} 秒。\n")

# ======================================================
# 8️⃣ 推理验证
# ======================================================
# ======================================================
# 8️⃣ 推理验证（兼容修正版）
# ======================================================
# ======================================================
# 8️⃣ 推理验证（用聊天模板 + 稳定采样参数）
# ======================================================
print("🧩 正在加载量化模型进行验证 ...")

device = "cuda:0" if torch.cuda.is_available() else "cpu"
quant_model = AutoGPTQForCausalLM.from_quantized(
    SAVE_DIR,
    device=device,
    trust_remote_code=True,
    use_safetensors=True,
    disable_exllama=True,
    disable_exllamav2=True
)

# ✅ 强制 eval + no_grad，避免不必要噪声
quant_model.eval()

# ✅ 用聊天模板组织对话
messages = [
    {"role": "system", "content": "你是一个专业且简洁的中文助手。"},
    {"role": "user", "content": "请简要说明大语言模型量化的意义。"}
]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True  # 在结尾加assistant起始标记
)

inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = quant_model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,            # ✅ 先设为确定性输出
        temperature=1.0,            # 与 do_sample=False 时无效，但保留占位
        top_p=1.0,                  # 同上
        repetition_penalty=1.05,    # 轻微抑制复读
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )

print("\n================= 模型输出 =================")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
print("============================================")

# ======================================================
# 9️⃣ 打印总耗时
# ======================================================
total_time = time.time() - start_time
print(f"⏱️ 总运行时间: {total_time:.2f} 秒")
print("🎉 全流程成功完成！")
