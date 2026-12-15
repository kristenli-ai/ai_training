# -*- coding: utf-8 -*-
"""
ex4_joint_qat_qlora_train_fp16.py
---------------------------------
联合训练：QAT（激活伪量化） + QLoRA（4bit 主干 + 低秩适配器）
适配 AMD ROCm / CUDA，完整实现 QLoRA + QAT 协同训练链路。

✅ 功能要点
- 模型主干：4bit 量化冻结（NF4），不参与梯度更新；
- 适配器：QLoRA 注入，仅训练低秩矩阵参数；
- QAT：对注意力/FFN 子层输入做激活伪量化 (FakeQuant + STE)，模拟 INT8 推理分布；
- 显存友好：主干显存占用大幅降低，可在 16GB 级显卡完成 7B-13B 级模型联合训练。

依赖：
    pip install torch transformers peft accelerate datasets bitsandbytes
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random, argparse, json
from typing import List, Tuple
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.tuners.lora.layer import Linear as LoRALinear


# ======================================================
# 1️⃣ 实用函数
# ======================================================
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def print_trainable_parameters(model):
    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"🧮 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


# ======================================================
# 2️⃣ FakeQuant + STE (激活 + 权重伪量化兼容)
# ======================================================
class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        scale = torch.clamp(scale, min=1e-8)
        q = torch.clamp(torch.round(x / scale), -127, 127)
        return q * scale
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

def calc_scale_tensorwise(x, eps=1e-8):
    max_abs = x.detach().abs().amax()
    return torch.clamp(max_abs / 127.0, min=eps)

class QActWrapper(nn.Module):
    """对输入激活进行INT8伪量化，适配QLoRA主干层"""
    def __init__(self, submodule: nn.Module):
        super().__init__()
        self.sub = submodule
    def forward(self, x, *args, **kwargs):
        scale = calc_scale_tensorwise(x)
        x_q = FakeQuantSTE.apply(x, scale)
        return self.sub(x_q, *args, **kwargs)


# ======================================================
# 3️⃣ QAT 选择逻辑
# ======================================================
ATTN_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj"]
FFN_KEYS  = ["up_proj", "gate_proj", "down_proj", "w1", "w2", "w3"]

def should_wrap(name: str, qat_targets: List[str]) -> bool:
    lname = name.lower()
    want_attn = "attn" in qat_targets
    want_ffn  = "ffn" in qat_targets
    if want_attn and any(k in lname for k in ATTN_KEYS): return True
    if want_ffn and any(k in lname for k in FFN_KEYS): return True
    return False

def get_parent_by_name(model, name) -> Tuple[nn.Module, str]:
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        if not hasattr(parent, p): return None, None
        parent = getattr(parent, p)
    return parent, parts[-1]

def wrap_for_qat_after_qlora(model, qat_targets):
    """适配QLoRA结构：仅对4bit主干层的输入激活做伪量化，不触碰LoRA分支"""
    replaced = []
    for name, module in list(model.named_modules()):
        # 跳过LoRA自身层，避免二次量化冲突
        if "lora_" in name.lower():
            continue
        # 对QLoRA主干线性层包裹激活伪量化
        if isinstance(module, nn.Linear) and should_wrap(name, qat_targets):
            parent, key = get_parent_by_name(model, name)
            if parent and isinstance(getattr(parent, key), nn.Module):
                setattr(parent, key, QActWrapper(getattr(parent, key)))
                replaced.append(name)
    print(f"🔧 已包裹 QAT 激活伪量化子层: {len(replaced)} 层")
    for n in replaced[:20]:
        print("  •", n)
    if len(replaced) > 20: print("  • ... (省略)")


# ======================================================
# 4️⃣ 数据集构建
# ======================================================
def build_dataset():
    data = [
        {"prompt": "解释 QAT + QLoRA 联合训练的核心优势", "response": "QLoRA 把主干压缩到4bit大幅省显存，QAT 模拟推理端低比特激活分布，让微调后模型离线量化精度损失更小。"},
        {"prompt": "QLoRA 为什么选择 NF4 量化类型？", "response": "NF4 是针对大模型权重正态分布设计的4bit量化格式，比普通FP4量化误差更小，微调后恢复精度更快。"},
        {"prompt": "QAT 阶段为什么用 STE 直通估计器？", "response": "伪量化操作本身不可导，STE 直接把上游梯度回传给输入，既保证前向量化仿真，又能让低秩适配器正常更新。"},
        {"prompt": "QLoRA 训练后怎么导出可部署权重？", "response": "先合并LoRA权重到主干，再对合并后模型执行PTQ，即可得到适配vLLM/TensorRT-LLM的INT4/INT8部署模型。"}
    ]
    return Dataset.from_list(data)

def tokenize_function(ex, tokenizer, max_length):
    text = f"用户：{ex['prompt']}\n助手：{ex['response']}"
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=max_length)
    enc["labels"] = enc["input_ids"].copy()
    return enc


# ======================================================
# 5️⃣ QLoRA 4bit 量化配置
# ======================================================
def get_qlora_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


# ======================================================
# 6️⃣ 主流程
# ======================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--output_dir", default="./joint-qlora-qat-out")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qat_targets", type=str, default="attn,ffn")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"🔹 加载 4bit QLoRA 主干模型：{args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=get_qlora_4bit_config(),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # QLoRA 官方适配步骤，修复 4bit 层梯度流
    model = prepare_model_for_kbit_training(model)

    print("🔧 注入 QLoRA 适配器 ...")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_cfg)
    print_trainable_parameters(model)

    # 对QLoRA主干层包裹激活伪量化
    qat_targets = [s.strip().lower() for s in args.qat_targets.split(",")]
    wrap_for_qat_after_qlora(model, qat_targets)

    # 数据准备
    raw = build_dataset()
    tokenized = raw.map(lambda x: tokenize_function(x, tokenizer, args.max_length))
    split = tokenized.train_test_split(0.2, seed=args.seed)
    train_ds, eval_ds = split["train"], split["test"]
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 训练配置
    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=5,
        save_steps=50,
        evaluation_strategy="epoch",
        save_total_limit=2,
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    print("🚀 启动 QLoRA + QAT 联合训练 ...")
    trainer.train()
    print("✅ 训练完成，保存模型中 ...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 简单推理测试
    prompts = [
        "用户：一句话总结 QAT+QLoRA 联合训练的作用。\n助手：",
        "用户：16GB 消费级显卡能跑通 7B 级模型联合训练吗？\n助手："
    ]
    model.eval()
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=64, do_sample=True,
                temperature=0.7, top_p=0.9
            )
        print("\n🧪 Prompt:", p)
        print("🤖 Output:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
