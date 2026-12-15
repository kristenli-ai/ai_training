# -*- coding: utf-8 -*-
"""
功能：
------------------------------------------------------------
从 medical_longtext_input_20.jsonl 读取医学文本，
调用本地 Qwen 模型（../models/Qwen1.5-1.8B-Chat），
自动生成 ChatML 格式问答语料（user/assistant），
仅保留真实问题句，支持离线运行并显示进度。

依赖安装：
pip install transformers accelerate torch tqdm
------------------------------------------------------------
"""

import re
import json
from tqdm import tqdm                                      # ✅ 用于显示进度条
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# ============================================================
# 1️⃣ 模型加载部分
# ============================================================
# 使用本地模型（路径位于上一级目录）
model_name = "../models/Qwen1.5-1.8B-Chat"

print(f"🔹 正在加载本地模型：{model_name}")

# 加载分词器（本地模式）
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    local_files_only=True          # ✅ 确保完全离线
)

# 加载模型（自动检测 GPU/CPU）
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",             # 自动分配设备（GPU/CPU）
    torch_dtype="auto",            # 自动选择精度（fp16/bf16/fp32）
    trust_remote_code=True,
    local_files_only=True          # ✅ 不联网
)

# 创建 pipeline 简化推理接口
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

print("✅ 模型加载完成，可离线生成问答语料。\n")

# ============================================================
# 2️⃣ 文本切分函数
# ============================================================
def split_text(text, max_len=200):
    """
    将长文本按中文标点（。！？）切分为若干短段，
    避免输入过长导致截断。
    """
    sentences = re.split(r'([。！？\?])', text)
    sentences = ["".join(x) for x in zip(sentences[0::2], sentences[1::2])]
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) < max_len:
            current += s
        else:
            chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks


# ============================================================
# 3️⃣ 自动生成问题函数（增强版）
# ============================================================
def generate_questions(text, n=2):
    """
    使用 Qwen 模型为一段医学文本生成 n 个自然问题。
    自动过滤掉非问句（如“请为下面生成…”）。
    """
    # 构造 Prompt
    prompt = f"请为下面这段医学科普文字生成 {n} 个不同的用户提问：\n{text}\n问题："

    # 模型生成结果
    result = generator(
        prompt,
        max_new_tokens=128,         # 控制输出长度
        do_sample=True,             # 启用随机采样
        temperature=0.7             # 控制生成多样性
    )[0]["generated_text"]

    # 提取可能的问题文本
    questions = re.split(r"[：:\n]", result)
    # 去掉杂乱的符号或短句
    questions = [q.strip(" 。，！？:：") for q in questions if len(q.strip()) > 4]

    # ✅ 仅保留“像问题”的句子（包含问号、什么、如何、为什么等）
    questions = [q for q in questions if re.search(r"[？\?]|什么|如何|为什么|怎样|哪些|是否", q)]

    # 若模型输出太怪，可在此打印调试
    # print("RAW:", result, "\nFILTERED:", questions)

    # 返回前 n 个问题
    return questions[:n]


# ============================================================
# 4️⃣ 长文本 → 问答样本
# ============================================================
def longtext_to_dialogues(text, id_start=0, n_q=2):
    """
    将长文本切分为若干段，每段生成 n 个 user/assistant 对。
    """
    dialogues = []
    chunks = split_text(text)
    idx = id_start

    for c in chunks:
        qs = generate_questions(c, n=n_q)
        for q in qs:
            dialogues.append({
                "id": str(idx),
                "messages": [
                    {"role": "user", "content": q},        # 用户问题
                    {"role": "assistant", "content": c}    # 医学文本（回答）
                ]
            })
            idx += 1
    return dialogues


# ============================================================
# 5️⃣ 主程序入口
# ============================================================
if __name__ == "__main__":
    input_file = "ex4_medical_longtext_input_20.jsonl"     # 输入文件
    output_file = "ex4_medical_dialogues_chatml.jsonl"     # 输出文件

    all_dialogues = []                                 # 存放所有问答

    # 读取输入医学文本
    with open(input_file, "r", encoding="utf-8") as fin:
        records = [json.loads(line.strip()) for line in fin if line.strip()]

    print(f"📚 共读取 {len(records)} 段医学文本，开始生成问答语料。\n")

    # tqdm 进度条显示
    for record in tqdm(records, desc="🚀 正在生成问答样本", ncols=100, unit="段"):
        text = record["text"]               # 医学文本
        id_start = record["id"] * 10        # 每段编号递增 10
        dialogues = longtext_to_dialogues(text, id_start=id_start, n_q=2)
        all_dialogues.extend(dialogues)

    # 写出结果
    with open(output_file, "w", encoding="utf-8") as fout:
        for d in all_dialogues:
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 输出统计结果
    print(f"\n✅ 已成功生成医学问答语料，共 {len(all_dialogues)} 条。")
    print(f"📂 输出文件：{output_file}")
    print("🎉 离线问答生成完成！")
