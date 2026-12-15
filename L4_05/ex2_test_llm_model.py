# -*- coding: utf-8 -*-
"""
功能：
1️⃣ 自动检测是否使用 GPU；
2️⃣ 读取测试数据（input/reference），跳过空行或错误行；
3️⃣ 批量推理并显示进度条；
4️⃣ 输出 predictions.txt（仅模型回答部分）与 references.txt。
"""

import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# 1. 加载模型
# ============================================================
model_path = "./qwen-merged-model"  # 本地合并后模型目录
print(f"🔹 正在加载模型：{model_path}")

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 加载模型（优先使用 GPU）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)

# ============================================================
# 2. 检查是否使用 GPU
# ============================================================
if torch.cuda.is_available():
    num_devices = torch.cuda.device_count()
    print(f"✅ 检测到 GPU 设备数量: {num_devices}")
    for i in range(num_devices):
        print(f"   🧠 GPU{i}: {torch.cuda.get_device_name(i)}")
    print(f"🚀 当前模型已加载至: {model.device} (FP16 模式)\n")
else:
    print("⚠️ 未检测到 GPU，当前使用 CPU 推理（速度较慢）\n")

# ============================================================
# 3. 输入与输出文件
# ============================================================
input_file = "ex2_test_data.jsonl"
output_file = "ex2_predictions.txt"
reference_file = "ex2_references.txt"

# ============================================================
# 4. 安全读取输入文件
# ============================================================
data = []
with open(input_file, "r", encoding="utf-8") as fin:
    for i, line in enumerate(fin, 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            if "input" in record and "reference" in record:
                data.append(record)
            else:
                print(f"⚠️ 第 {i} 行缺少 'input' 或 'reference' 字段，已跳过。")
        except json.JSONDecodeError as e:
            print(f"⚠️ 第 {i} 行 JSON 格式错误: {e}")

if not data:
    raise ValueError("❌ 未读取到有效样本，请检查 ex2_test_data.jsonl 文件格式。")

print(f"📂 已加载有效测试样本 {len(data)} 条。\n")

# ============================================================
# 5. 模型推理函数 —— 只保留 assistant 回复部分
# ============================================================
def generate_response(user_input):
    """生成模型回答，仅保留助手输出部分"""
    messages = [
        {"role": "system", "content": "你是一个专业的中文AI助手。"},
        {"role": "user", "content": user_input}
    ]

    # 构造 prompt
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # 模型生成
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True,
        repetition_penalty=1.1
    )

    # ✅ 只解码新增生成的 tokens（去掉 system/user）
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # ✅ 清理可能出现的标签和前缀
    response = response.replace("system", "").replace("user", "").replace("assistant", "")
    response = response.replace("System:", "").replace("User:", "").replace("Assistant:", "")
    response = response.replace("你是一个专业的中文AI助手。", "")
    response = response.strip()

    # ✅ 若仍有多余行，只取最后一句（防止输出多段对话）
    if "\n" in response:
        lines = [x.strip() for x in response.split("\n") if x.strip()]
        response = lines[-1]

    return response.strip()

# ============================================================
# 6. 批量推理与进度显示
# ============================================================
with open(output_file, "w", encoding="utf-8") as fout, \
     open(reference_file, "w", encoding="utf-8") as fref:

    for example in tqdm(data, desc="🚀 模型推理中", unit="样本", ncols=100):
        user_input = example["input"]
        reference = example["reference"]

        try:
            prediction = generate_response(user_input)
        except Exception as e:
            prediction = f"[生成失败]: {e}"

        fout.write(prediction + "\n")
        fref.write(reference.strip() + "\n")

print(f"\n✅ 模型输出已保存到: {output_file}")
print(f"✅ 参考答案已保存到: {reference_file}")
print("🎉 全部样本推理完成！")

