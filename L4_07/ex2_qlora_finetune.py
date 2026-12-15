# -*- coding: utf-8 -*-                        # 指定源码文件编码，支持中文注释
"""
ex2_qlora_finetune.py
---------------------
QLoRA 微调实践示例 (4bit + LoRA Adapter)
适用于 Qwen、Baichuan、LLaMA 等 Hugging Face 格式模型。

✅ 功能概览：
- 使用 bitsandbytes 加载 4bit 量化模型 (NF4)
- 注入 LoRA 低秩适配层，仅训练 LoRA 参数
- 演示单卡低显存微调流程，兼容16GB以上消费级/专业级GPU
- 输出微调后生成样例与参数统计
- 修复原代码中未启用4bit量化的兼容问题

依赖：
    pip install transformers peft bitsandbytes accelerate datasets

推荐：GPU >= 16GB (24GB 可流畅跑7B模型)，CUDA>=11.8
"""

# ============ 导入基础库 ============
import os                   # 处理文件路径与目录创建
import json                 # 保存配置或元信息
import math                 # 用于数值计算
import time                 # 计时
import random               # 随机种子
import argparse             # 命令行参数解析
import torch                # PyTorch 主库
import torch.nn as nn       # 神经网络模块
from datasets import Dataset, load_dataset               # 支持本地/远程数据集加载
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # 4bit训练适配关键接口
from transformers import (                      # Hugging Face Transformers 核心组件
    AutoTokenizer,                              # 加载分词器
    AutoModelForCausalLM,                       # 加载因果语言模型
    BitsAndBytesConfig,                         # 4bit量化配置
    TrainingArguments,                          # 训练参数类
    Trainer,                                    # 高层训练器接口
    DataCollatorForLanguageModeling,            # 数据批次整理器（语言建模任务）
)

# ======================================================
# 1️⃣ 环境设置：固定随机种子以保证可重复性
# ======================================================
def set_seed(seed: int = 42):
    random.seed(seed)                 # Python 随机数
    torch.manual_seed(seed)           # CPU 随机数
    torch.cuda.manual_seed_all(seed)  # GPU 随机数（多GPU一致）
    torch.backends.cudnn.deterministic = True  # 保证CUDA计算可复现
    torch.backends.cudnn.benchmark = False

# ======================================================
# 2️⃣ 构建示例数据集（可直接替换为本地JSONL语料）
# ======================================================
def build_toy_dataset():
    data = [   # 五个量化领域问答样例，用于演示微调过程
        {"prompt": "解释量化感知训练 (QAT) 的原理", "response": "QAT 在训练中模拟量化误差，使模型学会适应低精度计算。"},
        {"prompt": "QLoRA 相比传统 LoRA 有何优势？", "response": "QLoRA 在4bit量化权重上训练，显存占用仅为原来的1/4，同时几乎不损失微调效果。"},
        {"prompt": "简述 SmoothQuant 与 AWQ 的主要区别", "response": "SmoothQuant 通过迁移权重平滑激活分布；AWQ 按激活重要性调整权重量化范围，减少截断误差。"},
        {"prompt": "量化模型的评估指标有哪些？", "response": "包括困惑度PPL、生成质量指标BLEU/ROUGE/BERTScore、显存占用和推理延迟四大类。"},
        {"prompt": "INT4 量化的主要挑战是什么？", "response": "主要是激活范围分布不均导致的截断误差，以及极低比特下的泛化能力下降问题。"},
    ]
    dataset = Dataset.from_list(data)   # 转换为 Hugging Face Dataset 对象
    return dataset

# ======================================================
# 3️⃣ QLoRA 核心配置（LoRA + 4bit量化配置）
# ======================================================
def get_qlora_config():
    return LoraConfig(
        r=8,                      # LoRA 低秩矩阵维度，显存充足可上调至32/64
        lora_alpha=16,            # LoRA 缩放系数，通常设为r的2倍
        # 覆盖所有线性层，效果远好于仅q/v层，是工业级QLoRA的标准配置
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,        # dropout防止过拟合
        bias="none",              # 不训练偏置参数，减少冗余计算
        task_type="CAUSAL_LM",    # 任务类型：因果语言建模
    )

def get_bnb_config():
    return BitsAndBytesConfig(           # bitsandbytes 的4bit量化配置
        load_in_4bit=True,               # 强制启用4bit量化
        bnb_4bit_use_double_quant=True,  # 双重量化进一步压缩显存
        bnb_4bit_quant_type="nf4",       # NF4量化方案（Normal Float 4），适配大语言模型分布
        bnb_4bit_compute_dtype=torch.bfloat16,  # 计算使用bfloat16精度，避免溢出
    )

# ======================================================
# 4️⃣ 文本预处理函数：拼接Prompt与Response并分词
# ======================================================
def tokenize_function(example, tokenizer, max_length):
    # 统一指令微调格式，兼容主流开源模型对话模板
    text = f"用户：{example['prompt']}\n助手：{example['response']}<|endoftext|>"
    tokenized = tokenizer(                # 调用HF分词器
        text,
        truncation=True,                  # 超出部分截断
        max_length=max_length,            # 最大长度
        padding="max_length",             # 固定长度padding
    )
    tokenized["labels"] = tokenized["input_ids"].copy()  # 语言建模任务，输入即标签
    # 将padding部分的标签设为-100，交叉熵损失自动忽略填充位
    tokenized["labels"] = [ -100 if token == tokenizer.pad_token_id else token for token in tokenized["labels"] ]
    return tokenized

# ======================================================
# 5️⃣ 主训练流程
# ======================================================
def train_qlora(args):
    set_seed(args.seed)                                 # 固定随机种子
    os.makedirs(args.output_dir, exist_ok=True)         # 创建输出目录

    print(f"🔹 加载4bit量化模型：{args.model_name_or_path}")

    # 核心修改：传入bnb_config启用真实4bit量化加载，替代原FP16加载
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=get_bnb_config(),
        device_map="auto",                              # 自动分配设备
        trust_remote_code=True,                         # 允许加载自定义模型代码
        use_cache=False,                                # 训练时关闭KV缓存，兼容梯度检查点
    )

    # 4bit量化模型训练必须执行的适配步骤，修复梯度计算兼容性
    model = prepare_model_for_kbit_training(model)

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:                     # 若无pad_token则设置为eos_token
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"                    # 右padding适配因果语言模型训练

    print("🔧 注入 LoRA Adapter ...")
    lora_config = get_qlora_config()                    # 获取LoRA配置
    model = get_peft_model(model, lora_config)          # 注入LoRA层
    model.print_trainable_parameters()                  # 打印可训练参数比例，通常<0.5%

    # 构造示例数据集，也可替换为本地JSONL加载：dataset = load_dataset("json", data_files="./data/train.jsonl")
    dataset = build_toy_dataset()
    # 分词并映射
    tokenized_dataset = dataset.map(lambda x: tokenize_function(x, tokenizer, args.max_length), batched=False)
    # 划分训练集与测试集
    split = tokenized_dataset.train_test_split(test_size=0.2)
    train_dataset, eval_dataset = split["train"], split["test"]

    # Data collator 用于动态生成输入批次
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 训练参数定义，针对QLoRA做显存优化
    training_args = TrainingArguments(
        output_dir=args.output_dir,                   # 输出目录
        overwrite_output_dir=True,                    # 允许覆盖旧结果
        num_train_epochs=args.epochs,                 # 训练轮数
        per_device_train_batch_size=args.batch_size,  # 每卡批大小
        gradient_accumulation_steps=4,                # 梯度累积步数，等效扩大有效batch
        learning_rate=args.lr,                        # 学习率，QLoRA推荐2e-4
        bf16=True,                                    # 优先启用BF16混合精度，比FP16更稳定
        fp16=False,
        logging_steps=10,                             # 日志间隔
        save_steps=50,                                # 保存间隔
        evaluation_strategy="epoch",                  # 每个epoch结束后执行评估
        save_total_limit=2,                           # 保留最近2个checkpoint
        report_to="none",                             # 关闭wandb等第三方报告
        optim="paged_adamw_8bit",                    # 使用分页8bit优化器，大幅降低优化器显存占用
        gradient_checkpointing=True,                  # 开启梯度检查点，进一步节省激活显存
    )

    # 使用HF Trainer统一训练流程
    trainer = Trainer(
        model=model,                                  # 目标模型
        args=training_args,                           # 训练配置
        train_dataset=train_dataset,                  # 训练集
        eval_dataset=eval_dataset,                    # 测试集
        tokenizer=tokenizer,                          # 分词器
        data_collator=collator,                       # 批处理器
    )

    print("🚀 开始 QLoRA 微调 ...")
    trainer.train()                                   # 启动训练过程
    print("✅ 训练完成。")

    print("💾 保存微调LoRA权重 ...")
    model.save_pretrained(args.output_dir)            # 仅保存LoRA权重，体积仅几十MB
    tokenizer.save_pretrained(args.output_dir)        # 保存tokenizer

    # ===================== 推理演示 =====================
    model.eval()                                      # 切换到推理模式
    prompts = [
        "用户：请解释什么是 QLoRA。\n助手：",
        "用户：INT4 量化的优点有哪些？\n助手：",
    ]
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to("cuda")   # 输入转tensor
        with torch.no_grad():                                   # 关闭梯度
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,                              # 最多生成64字
                do_sample=True,                                 # 启用采样
                top_p=0.9, temperature=0.7,                     # 控制多样性
                pad_token_id=tokenizer.eos_token_id,            # 填充结束符
            )
        print("\n🧩 Prompt:", p)
        print("🤖 Output:", tokenizer.decode(outputs[0], skip_special_tokens=True))

    # ===================== 保存元信息 =====================
    meta = {
        "method": "QLoRA",
        "quantization": "4bit (NF4 + double quant)",  # 记录量化策略
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dataset_size": len(dataset),
        "notes": "Standard industrial QLoRA fine-tuning implementation",
    }
    # 保存训练元信息
    with open(os.path.join(args.output_dir, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"✅ 训练元信息已保存到：{args.output_dir}/training_meta.json")


# ======================================================
# 6️⃣ 参数解析
# ======================================================
def parse_args():
    parser = argparse.ArgumentParser()                # 初始化命令行解析器
    parser.add_argument("--model_name_or_path", type=str, required=True, help="原始HF模型本地路径或模型库名称")
    parser.add_argument("--output_dir", type=str, default="./qlora-output", help="LoRA权重保存目录")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=1, help="每卡批大小")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    parser.add_argument("--max_length", type=int, default=512, help="最大序列长度")
    parser.add_argument("--seed", type=int, default=42)       # 随机种子
    return parser.parse_args()                               # 返回解析结果


# ======================================================
# 程序主入口
# ======================================================
if __name__ == "__main__":
    args = parse_args()             # 从命令行读取参数
    train_qlora(args)               # 启动训练流程
