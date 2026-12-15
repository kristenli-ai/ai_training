# -*- coding: utf-8 -*-  # 指定文件编码为 UTF-8，防止中文注释乱码
"""
ex1_qat_train.py
----------------
量化感知训练 (QAT) 微调示例（Transformer 通用，演示版）

✅ 核心思路：
  在训练阶段对 Linear 的权重与激活做“伪量化”(fake quantization)，
  并在反向传播中使用 Straight-Through Estimator (STE) 近似梯度，
  让模型“学会”在低精度下工作，从而降低量化带来的精度损失。

✅ 适用场景：
  - 想快速演示 QAT 原理与流程（无需安装额外量化库）
  - 已有本地 HuggingFace 格式模型（建议先用小模型演示）

依赖：
  pip install torch transformers datasets accelerate
"""

# ----------------------------
# 基础导入
# ----------------------------
import os, math, json, time, random, argparse           # 系统工具库：路径、数学、时间、参数解析
from dataclasses import dataclass                       # dataclass 用于简洁定义数据结构
from typing import List                                 # 类型提示支持
import torch, torch.nn as nn                            # PyTorch 主库和神经网络模块
from torch.utils.data import Dataset, DataLoader         # 数据集与数据加载接口
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          get_linear_schedule_with_warmup)  # 导入HuggingFace模型与学习率调度器

# ======================================================
# 1️⃣ 实用工具函数
# ======================================================
def set_seed(seed: int = 42):
    """设置随机种子，保证实验可复现"""
    random.seed(seed)                     # Python 随机种子
    torch.manual_seed(seed)               # CPU 随机种子
    torch.cuda.manual_seed_all(seed)      # GPU 随机种子（多卡一致）

def pretty_size(num_bytes: int) -> str:
    """将字节数格式化为易读形式（B/KB/MB/GB）"""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f}{unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f}PB"

# ======================================================
# 2️⃣ 伪量化 + 直通梯度 (STE)
# ======================================================
class FakeQuantSTE(torch.autograd.Function):
    """定义自定义的 Autograd 函数用于伪量化 + 梯度直通"""
    @staticmethod
    def forward(ctx, x, scale):
        scale = torch.clamp(scale, min=1e-8)            # 防止 scale 过小导致除零
        q = torch.clamp(torch.round(x / scale), -127, 127)  # 将数值量化到 [-127,127]
        y = q * scale                                   # 再反量化回浮点范围
        return y

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None                        # 梯度直通：STE 近似梯度=1

def calc_channelwise_scale(x: torch.Tensor, per_channel: bool = True, eps: float = 1e-8):
    """计算每通道或全局的量化比例 scale"""
    if per_channel and x.dim() >= 2:                     # 对权重采用逐通道 scale
        max_abs = x.detach().abs().amax(dim=-1, keepdim=True)
        scale = max_abs / 127.0
    else:                                                # 对激活采用全局 scale
        max_abs = x.detach().abs().amax()
        scale = max_abs / 127.0
    return torch.clamp(scale, min=eps)                  # 防止过小导致数值不稳定

# ======================================================
# 3️⃣ 定义量化版线性层 (QLinear)
# ======================================================
class QLinear(nn.Module):
    """模拟量化线性层：训练中对权重/激活执行伪量化"""
    def __init__(self, in_features, out_features, bias=True, quantize_activation=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))  # 定义权重
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None  # 定义偏置
        self.quantize_activation = quantize_activation                      # 控制是否量化激活
        self.reset_parameters()                                             # 参数初始化

    def reset_parameters(self):
        """初始化参数"""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))              # 权重初始化
        if self.bias is not None:
            bound = 1 / math.sqrt(self.weight.size(1))
            nn.init.uniform_(self.bias, -bound, bound)                     # 偏置初始化

    def forward(self, x):
        """前向传播：执行伪量化 + 线性计算"""
        w_scale = calc_channelwise_scale(self.weight, per_channel=True)     # 权重逐通道量化
        w_q = FakeQuantSTE.apply(self.weight, w_scale)                      # 伪量化权重
        if self.quantize_activation:                                        # 是否量化激活
            a_scale = calc_channelwise_scale(x, per_channel=False)
            x = FakeQuantSTE.apply(x, a_scale)
        out = torch.nn.functional.linear(x, w_q, self.bias)                 # 执行线性变换
        return out

# ======================================================
# 4️⃣ 替换模型中的 Linear → QLinear
# ======================================================
SENSITIVE_MODULE_KEYWORDS = ["lm_head", "embed_tokens", "embeddings", "layernorm", "norm"]  # 不量化模块名单

def is_sensitive_module_name(name: str) -> bool:
    """判断模块是否属于敏感层（不量化）"""
    lname = name.lower()
    return any(k in lname for k in SENSITIVE_MODULE_KEYWORDS)

def replace_linear_with_qlinear(module: nn.Module, prefix: str = ""):
    """递归替换模型中的 Linear 层为 QLinear"""
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and not is_sensitive_module_name(full_name):
            qlin = QLinear(child.in_features, child.out_features, bias=(child.bias is not None))  # 构建QLinear
            with torch.no_grad():                            # 拷贝原参数
                qlin.weight.copy_(child.weight)
                if child.bias is not None:
                    qlin.bias.copy_(child.bias)
            setattr(module, name, qlin)                       # 替换原层
        else:
            replace_linear_with_qlinear(child, prefix=full_name)  # 递归处理子模块

# ======================================================
# 5️⃣ 简易数据集定义（教学用）
# ======================================================
@dataclass
class ToyRecord:
    """定义单条指令-回答数据结构"""
    instruction: str
    output: str

class ToySftDataset(Dataset):
    """基于指令-回答的简易 SFT 数据集"""
    def __init__(self, records: List[ToyRecord], tokenizer, max_len: int = 256):
        self.records = records
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        prompt = f"用户：{r.instruction}\n助手："     # 对话模板
        target = r.output
        text = prompt + target

        enc = self.tok(text, truncation=True, max_length=self.max_len, return_tensors="pt")  # 编码输入
        input_ids = enc["input_ids"][0]
        attn_mask = enc["attention_mask"][0]

        with self.tok.as_target_tokenizer():  # 编码目标输出
            tgt_ids = self.tok(target, truncation=True, max_length=self.max_len, return_tensors="pt")["input_ids"][0]
        labels = input_ids.clone()
        labels[:] = -100                       # 屏蔽非回答部分
        ans_len = min(len(tgt_ids), len(labels))
        labels[-ans_len:] = tgt_ids[-ans_len:] # 仅计算回答段的loss
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

def collate_fn(batch, pad_id: int):
    """批量 padding 对齐"""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        seqs = [b[k] for b in batch]
        pad_value = pad_id if k != "labels" else -100
        out[k] = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad_value)
    return out

# ======================================================
# 6️⃣ 训练主流程
# ======================================================
def train_qat(args):
    """执行量化感知训练主流程"""
    set_seed(args.seed)  # 固定随机种子

    print(f"🔹 加载模型：{args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if args.fp16 else torch.float32,  # FP16 or FP32
        low_cpu_mem_usage=True,
        device_map="auto" if args.auto_device_map else None,        # 自动分配GPU
        trust_remote_code=True,
    )

    param_bytes = sum(p.numel() for p in model.parameters()) * (2 if args.fp16 else 4)  # 估算模型大小
    print(f"📦 模型占用约：{pretty_size(param_bytes)}")

    print("🔧 注入伪量化层 (Linear → QLinear)...")
    replace_linear_with_qlinear(model)         # 替换线性层
    model.train()                              # 切换为训练模式

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.auto_device_map:
        model.to(device)

    # 构造教学样本
    toy_data = [
        ToyRecord("解释大模型量化的作用，并举两个实际收益", "量化可减少显存并提升推理速度。例如 INT8 可节省约50%显存；INT4 能进一步压缩并加速。"),
        ToyRecord("什么是SmoothQuant？", "它通过缩放矩阵平衡激活与权重的数值范围，降低激活极值，提升低比特量化的稳定性。"),
        ToyRecord("AWQ的核心思想是什么？", "基于激活分布评估通道重要性，为关键通道分配更大量化范围，从而保持精度。"),
        ToyRecord("什么是QAT？", "在训练阶段模拟量化误差，使用直通估计保持梯度，从而让模型适应低精度计算。"),
        ToyRecord("给出量化部署的三个工程指标", "显存占用、推理延迟、吞吐量。"),
    ]
    train_ds = ToySftDataset(toy_data, tokenizer, max_len=args.max_len)
    dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda x: collate_fn(x, tokenizer.pad_token_id or tokenizer.eos_token_id))

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)      # 优化器
    total_steps = args.epochs * len(dl)
    scheduler = get_linear_schedule_with_warmup(optim, total_steps // 10, total_steps)  # 学习率调度器

    print(f"🚀 训练开始：epochs={args.epochs}, lr={args.lr}")
    global_step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        running = 0.0
        for step, batch in enumerate(dl):
            for k in batch:
                batch[k] = batch[k].to(device)
            out = model(**batch)                     # 前向计算
            loss = out.loss                          # 获取 loss
            loss.backward()                          # 反向传播
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防止梯度爆炸
            optim.step(); scheduler.step(); model.zero_grad()         # 参数更新

            running += loss.item(); global_step += 1
            if global_step % args.log_every == 0:
                avg = running / args.log_every
                ppl = math.exp(avg) if avg < 20 else float("inf")
                print(f"step {global_step:04d} | loss {avg:.4f} | ppl {ppl:.2f}")
                running = 0.0
    print(f"✅ 训练完成，耗时 {time.time() - t0:.1f}s")

    # -----------------------------
    # 简单测试生成
    # -----------------------------
    model.eval()
    prompts = [
        "用户：请用一句话解释量化感知训练（QAT）的意义。\n助手：",
        "用户：AWQ 如何在 INT4 下保持较高精度？\n助手：",
    ]
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(**enc, max_new_tokens=64, do_sample=True,
                                     top_p=0.9, temperature=0.8,
                                     pad_token_id=tokenizer.eos_token_id)
        print("\n📝 Prompt:", p)
        print("🤖 Output:", tokenizer.decode(out_ids[0], skip_special_tokens=True))

    # 保存模型与元信息
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"💾 保存模型至：{args.output_dir}")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        meta = {
            "qat": True,
            "dtype": "fp16" if args.fp16 else "fp32",
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "notes": "QAT demo with fake quantization + STE on Linear layers",
        }
        with open(os.path.join(args.output_dir, "training_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("✅ 保存完成。")

# ======================================================
# 7️⃣ 参数解析入口
# ======================================================
def parse_args():
    """命令行参数解析"""
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True, help="本地HF模型路径")
    p.add_argument("--output_dir", type=str, default="", help="保存QAT后模型路径")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--fp16", action="store_true", help="使用FP16节省显存")
    p.add_argument("--auto_device_map", action="store_true", help="自动分配device map")
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

# 主程序入口
if __name__ == "__main__":
    args = parse_args()       # 解析命令行参数
    train_qat(args)           # 执行训练流程
