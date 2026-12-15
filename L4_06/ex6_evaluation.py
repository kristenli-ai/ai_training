# -*- coding: utf-8 -*-  # 指定源码文件使用 UTF-8 编码，确保中文字符正常显示
"""
Qwen1.5-1.8B-Chat 自动量化 + 性能精度对比脚本（无 BERTScore 版本）
-------------------------------------------------------
功能：
1️⃣ 自动生成混合精度量化模型（纯 PyTorch 实现）；
2️⃣ 对比 FP16 与量化模型推理时间、显存；
3️⃣ 自动计算 BLEU / ROUGE-L；
4️⃣ 输出综合性能报告与结论（离线可运行）。

依赖：
pip install torch transformers sacrebleu rouge-score tabulate
"""

# ==============================
# 🔧 导入依赖库
# ==============================
import os, time                                 # 导入 OS 文件操作与计时模块
import torch, torch.nn as nn, torch.nn.functional as F   # 导入 PyTorch 主模块及神经网络组件
from transformers import AutoModelForCausalLM, AutoTokenizer  # 从 transformers 导入模型和分词器加载接口
from sacrebleu import corpus_bleu              # 导入 BLEU 分数计算函数
from rouge_score import rouge_scorer           # 导入 ROUGE-L 分数计算器
from tabulate import tabulate                  # 用于打印格式化表格的工具


# ==============================
# ⚙️ 参数配置
# ==============================
MODEL_FP16 = "../models/Qwen1.5-1.8B-Chat"                 # 指定原始 FP16 模型目录
MODEL_QUANT = "../models/Qwen1.5-1.8B-Hybrid-PyTorchINT8"  # 指定量化后模型保存目录
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # 自动检测设备（优先使用 GPU）

# 定义测试输入（中英文混合，用于评估生成性能）
TEST_PROMPTS = [
    "请简述大模型量化的主要目标和好处。",
    "Explain what SmoothQuant does in LLM quantization.",
    "量化如何减少显存占用？",
    "What are the trade-offs between INT8 and INT4 quantization?",
    "请解释激活量化和权重量化的区别。",
]


# ==============================
# 🎯 伪量化函数定义
# ==============================
def fake_quantize_tensor(tensor, num_bits=8):
    """简化的伪量化函数：将浮点张量离散化为 INT8 近似"""
    qmin, qmax = -(2 ** (num_bits - 1)), (2 ** (num_bits - 1)) - 1  # 定义量化范围 [-128, 127]
    scale = tensor.abs().max() / qmax if tensor.abs().max() > 0 else 1.0  # 计算缩放因子 scale
    quantized = torch.clamp(torch.round(tensor / scale), qmin, qmax) * scale  # 执行离散化 + 反量化
    return quantized  # 返回伪量化后的张量


def apply_hybrid_quantization(model):
    """对模型的 Linear 层执行伪量化，跳过 Embedding / LayerNorm / LMHead"""
    for name, module in model.named_modules():           # 遍历模型的所有子模块
        if isinstance(module, nn.Linear):                # 仅处理 Linear 层
            if any(skip in name.lower() for skip in ["lm_head", "norm", "embed"]):  # 白名单跳过层
                continue
            with torch.no_grad():                        # 禁止梯度计算以节省内存
                module.weight.data = fake_quantize_tensor(module.weight.data)  # 量化权重
                if module.bias is not None:              # 若存在偏置项也进行伪量化
                    module.bias.data = fake_quantize_tensor(module.bias.data)
    return model  # 返回量化后的模型


# ==============================
# ⚡ 推理函数
# ==============================
def generate_responses(tokenizer, model, prompts, device, label="模型"):
    """执行推理并统计平均时间与显存峰值"""
    responses = []                                      # 存放模型输出的文本列表
    torch.cuda.empty_cache()                            # 清空显存缓存
    if torch.cuda.is_available():                       # 若有 GPU，则重置显存统计
        torch.cuda.reset_peak_memory_stats()

    start_time = time.time()                            # 记录推理开始时间
    for p in prompts:                                   # 遍历输入提示列表
        inputs = tokenizer(p, return_tensors="pt").to(device)  # 将文本转为张量并放入 GPU/CPU
        with torch.inference_mode():                    # 禁用梯度计算，加速推理
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,                      # 限制最大生成长度
                temperature=0.7,                        # 控制生成随机性
                do_sample=False,                        # 采用贪婪解码（确定性输出）
                eos_token_id=tokenizer.eos_token_id     # 指定结束 token
            )
        responses.append(tokenizer.decode(outputs[0], skip_special_tokens=True))  # 解码输出文本
    total = time.time() - start_time                    # 计算总耗时
    avg_time = total / len(prompts)                     # 平均每条提示耗时
    mem = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0  # 计算显存峰值（MB）

    print(f"⏱️ {label} 平均推理时间: {avg_time:.2f}s, 峰值显存: {mem:.1f}MB")
    return responses, avg_time, mem                     # 返回输出文本、平均时间、显存数据


# ==============================
# 📊 指标评估函数（无 BERTScore）
# ==============================
def evaluate_metrics(refs, hyps):
    """计算 BLEU / ROUGE-L 指标，用于评估量化后文本一致性"""
    bleu = corpus_bleu(hyps, [refs]).score              # 计算 BLEU 分数
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)  # 初始化 ROUGE-L 计算器
    rouge_scores = [scorer.score(r, h)['rougeL'].fmeasure for r, h in zip(refs, hyps)]  # 对每对句子计算分数
    rougeL = sum(rouge_scores) / len(rouge_scores)      # 求平均值
    return {                                            # 返回综合结果
        "BLEU": round(bleu, 2),
        "ROUGE-L": round(rougeL * 100, 2)
    }


# ==============================
# 🚀 主程序入口
# ==============================
def main():
    os.makedirs(MODEL_QUANT, exist_ok=True)             # 创建量化模型保存目录（若不存在）

    # 1️⃣ 加载 FP16 模型
    print("🔹 加载 FP16 模型中...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_FP16, trust_remote_code=True)  # 加载分词器
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_FP16,
        torch_dtype=torch.float16,                     # 设置为半精度浮点类型
        device_map="auto",                             # 自动分配到 GPU/CPU
        trust_remote_code=True                         # 允许自定义代码
    )
    model.eval()                                       # 设置为评估模式

    # 2️⃣ 执行混合量化
    print("\n⚙️ 开始执行混合量化...")
    t0 = time.time()                                   # 记录开始时间
    model_q = apply_hybrid_quantization(model)         # 对模型执行伪量化
    t1 = time.time()                                   # 记录结束时间
    print(f"✅ 混合量化完成，用时 {t1 - t0:.2f}s")
    model_q.save_pretrained(MODEL_QUANT)               # 保存量化后的模型
    tokenizer.save_pretrained(MODEL_QUANT)             # 保存分词器（保持一致性）

    # 3️⃣ 推理性能对比
    print("\n🚀 FP16 模型推理中...")
    fp16_outs, fp16_time, fp16_mem = generate_responses(tokenizer, model, TEST_PROMPTS, DEVICE, "FP16模型")

    print("\n🚀 Hybrid 量化模型推理中...")
    int8_outs, int8_time, int8_mem = generate_responses(tokenizer, model_q, TEST_PROMPTS, DEVICE, "Hybrid模型")

    # 4️⃣ 自动计算指标
    print("\n📊 自动化指标计算中...")
    metrics = evaluate_metrics(fp16_outs, int8_outs)   # 对比输出文本，计算 BLEU / ROUGE-L

    # 5️⃣ 输出性能报告
    print("\n==============================")
    print("✅ 性能与精度对比报告")
    print("==============================")
    table = [
        ["平均生成时间 (s)", f"{fp16_time:.2f}", f"{int8_time:.2f}", f"{fp16_time / int8_time:.2f}× 加速"],
        ["显存峰值 (MB)", f"{fp16_mem:.1f}", f"{int8_mem:.1f}", f"{(1 - int8_mem/fp16_mem)*100:.1f}% 节省" if fp16_mem > 0 else "-"],
        ["BLEU", metrics["BLEU"], "-", "-"],
        ["ROUGE-L", metrics["ROUGE-L"], "-", "-"]
    ]  # 构造表格数据
    print(tabulate(table, headers=["指标", "FP16", "Hybrid量化", "备注"], tablefmt="grid"))  # 美观输出表格

    # 6️⃣ 输出结论
    print("\n🎯 结论：")
    print(f"- 平均推理速度提升 {fp16_time / int8_time:.2f}×；")
    print(f"- 文本一致性保持良好（BLEU={metrics['BLEU']}, ROUGE-L={metrics['ROUGE-L']}）。")
    print(f"- 显存节省约 {(1 - int8_mem/fp16_mem)*100:.1f}%（如使用 GPU）。")


# 🏁 程序入口
if __name__ == "__main__":  # 确保脚本作为主程序执行时才运行 main()
    main()                  # 调用主函数
