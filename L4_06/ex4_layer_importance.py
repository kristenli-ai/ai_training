# -*- coding: utf-8 -*-                # 指定Python源文件编码为UTF-8，确保中文注释或字符串不会出错
"""
Qwen1.5-1.8B-Chat 层重要性分析 + 混合精度白名单生成
-----------------------------------------------------
目标：
1. 分析各层权重对输出影响的重要性（ΔLoss）
2. 自动选出前10%层作为FP16保留层
3. 输出 keep_in_fp16.json，可用于 GPTQ / AWQ / SmoothQuant

依赖：
torch==2.4.1
transformers==4.50.0
"""

import torch                           # 导入PyTorch，用于深度学习模型的计算
import torch.nn as nn                  # 导入神经网络模块，方便识别和操作层
import json                            # 用于保存FP16层名单为JSON文件
import csv                             # 用于输出层重要性分析结果为CSV
import os                              # 进行文件路径处理和文件夹创建
import time                            # 用于计时或记录时间
from transformers import AutoTokenizer, AutoModelForCausalLM  # 从transformers库导入Tokenizer和语言模型类
from tqdm import tqdm                  # 进度条库，用于显示处理进度

# ====================================================
# 🔧 基本设置
# ====================================================
MODEL_PATH = "../models/Qwen1.5-1.8B-Chat"   # 模型路径
OUTPUT_CSV = "layer_importance_qwen15.csv"   # 层重要性结果输出文件
OUTPUT_JSON = "keep_in_fp16_qwen15.json"     # FP16白名单输出文件

TOP_RATIO = 0.1   # 选前10%的层为FP16
MAX_LAYERS = 40   # FP16层最大数量
MIN_LAYERS = 5    # FP16层最少数量
MAX_NEW_TOKENS = 50   # 最大生成token数（备用参数）

# 示例输入文本，用于计算loss
SAMPLE_TEXTS = [
    "介绍一下人工智能在制造业的应用。",
    "What are the advantages of model quantization?",
    "请解释量化后的大模型如何加速推理。",
    "Describe the architecture of the Qwen1.5 model.",
]

# 判断是否有GPU可用，优先使用cuda
device = "cuda" if torch.cuda.is_available() else "cpu"

# ====================================================
# 🚀 Step 1. 加载模型与分词器
# ====================================================
print(f"🔹 正在加载模型: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)   # 加载分词器
model = AutoModelForCausalLM.from_pretrained(      # 加载语言模型
    MODEL_PATH,
    torch_dtype=torch.float16,                     # 使用半精度加载模型
    device_map="auto",                             # 自动分配设备（GPU/CPU）
    trust_remote_code=True                         # 允许加载带自定义代码的模型
).eval()                                           # 设置为评估模式，禁用dropout

# ====================================================
# 🚀 Step 2. 计算原始基线Loss
# ====================================================
def compute_loss(model, tokenizer, texts):
    """计算给定文本在模型下的平均Loss"""
    losses = []                                   # 存储每个样本文本的loss
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)   # 编码文本并转到模型设备
        with torch.inference_mode():              # 关闭梯度计算，加速推理
            outputs = model(**inputs, labels=inputs["input_ids"])  # 计算自回归loss
            loss = outputs.loss.item()            # 取出标量loss值
            losses.append(loss)
    return sum(losses) / len(losses)              # 返回平均loss

print("⚙️ 正在计算原始模型平均Loss...")
base_loss = compute_loss(model, tokenizer, SAMPLE_TEXTS)   # 计算基线loss
print(f"✅ 基线Loss: {base_loss:.4f}")                    # 输出结果

# ====================================================
# 🚀 Step 3. 逐层分析 ΔLoss
# ====================================================
layer_names = []                                   # 存储所有线性层名称
for name, module in model.named_modules():         # 遍历模型中的所有模块
    if isinstance(module, nn.Linear):              # 只选择Linear层（适合量化分析）
        layer_names.append(name)

print(f"🔍 共检测到 {len(layer_names)} 个可量化层。")

results = []                                       # 存储每层ΔLoss结果
for name in tqdm(layer_names, desc="层敏感性分析"):  # 使用tqdm显示进度条
    layer = dict(model.named_modules())[name]      # 通过名字取出层对象
    orig_weight = layer.weight.data.clone()        # 备份原始权重
    
    # 模拟量化误差 (加噪音)
    noise = torch.randn_like(orig_weight) * 0.01   # 生成标准正态噪声并放大0.01倍
    layer.weight.data = orig_weight + noise        # 将噪声加到权重上，模拟误差
    
    loss_with_noise = compute_loss(model, tokenizer, SAMPLE_TEXTS)  # 计算加噪后的loss
    delta = loss_with_noise - base_loss            # ΔLoss = 加噪loss - 原始loss
    results.append({"layer_name": name, "delta_loss": round(delta, 6)})  # 记录层名与变化量

    # 恢复原始权重
    layer.weight.data = orig_weight

# ====================================================
# 🚀 Step 4. 保存结果
# ====================================================
results.sort(key=lambda x: x["delta_loss"], reverse=True)  # 按ΔLoss降序排序（重要层在前）
os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)  # 确保输出目录存在
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:  # 写入CSV文件
    writer = csv.DictWriter(f, fieldnames=["layer_name", "delta_loss"])
    writer.writeheader()
    writer.writerows(results)

print(f"💾 层重要性分析已保存至 {OUTPUT_CSV}")

# ====================================================
# 🚀 Step 5. 生成 FP16 保留白名单
# ====================================================
n = len(results)                                   # 层总数
top_n = max(MIN_LAYERS, int(n * TOP_RATIO))        # 选取至少 MIN_LAYERS 层
top_n = min(top_n, MAX_LAYERS)                     # 不能超过 MAX_LAYERS
keep_layers = [r["layer_name"] for r in results[:top_n]]  # 取前top_n层作为FP16层

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:  # 保存为JSON文件
    json.dump(keep_layers, f, ensure_ascii=False, indent=2)

print(f"✅ 生成 {len(keep_layers)} 个 FP16 保留层，保存至 {OUTPUT_JSON}")

# 打印前10个结果示例
print("\n示例（前10层）：")
for name in keep_layers[:10]:
    print(" -", name)

print("\n🎯 可在 AWQ/GPTQ/SmoothQuant 中作为 keep_in_fp16 使用。")
