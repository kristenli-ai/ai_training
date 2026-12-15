# -*- coding: utf-8 -*-                          # 指定文件编码为UTF-8，确保中文注释与字符串不出错
"""
ex3_qkd_distillation_fp16.py
---------------------------------------
量化知识蒸馏 (QKD)：教师 (FP16) → 学生 (FP16 + LoRA)
不依赖 bitsandbytes，兼容 AMD ROCm 环境。

原理：
- 教师模型提供软标签 (logits)
- 学生模型通过 LoRA 层学习教师分布
- 总损失：Loss = α * CrossEntropy + β * KL(teacher || student) * T^2
"""

# ==================== 导入依赖库 ====================
import os                                          # 文件路径处理
import json                                        # 用于保存训练元信息
import torch                                       # PyTorch 主框架
import torch.nn.functional as F                    # 提供常用损失函数（softmax、KL等）
from transformers import (                         # 从Transformers导入核心组件
    AutoTokenizer, AutoModelForCausalLM,           # 自动加载tokenizer与语言模型
    Trainer, TrainingArguments,                    # 训练器与训练参数
    DataCollatorForLanguageModeling                # 数据整理器（批次padding）
)
from peft import LoraConfig, get_peft_model        # PEFT库用于注入LoRA结构
from datasets import Dataset                       # 构造小型样例数据集
import random, argparse                            # 随机与命令行参数解析

# ======================================================
# 1️⃣ 随机种子设置，确保结果可复现
# ======================================================
def set_seed(seed=42):
    random.seed(seed)                              # Python 随机数固定
    torch.manual_seed(seed)                        # CPU 随机数固定
    torch.cuda.manual_seed_all(seed)               # GPU 随机数固定

# ======================================================
# 2️⃣ 构建教学数据集（模拟问答）
# ======================================================
def build_dataset():
    """构建教学用示例数据"""
    data = [                                       # 每条样本含“prompt”和“response”
        {"prompt": "解释知识蒸馏的原理", "response": "知识蒸馏通过教师模型的概率分布指导学生模型学习，以保持性能。"},
        {"prompt": "什么是 QLoRA？", "response": "QLoRA 是在4bit量化权重上进行LoRA微调的方法，显存占用更低。"},
        {"prompt": "量化蒸馏的作用是什么？", "response": "教师模型的指导可以弥补低比特学生模型精度损失。"},
        {"prompt": "为什么要在低比特模型上用KD？", "response": "KD帮助学生学习教师分布，使低精度模型更稳定、更准确。"},
    ]
    return Dataset.from_list(data)                 # 转换为HF标准Dataset对象

# ======================================================
# 3️⃣ Tokenization 阶段
# ======================================================
def tokenize_fn(ex, tokenizer, max_length=512):
    """将prompt和response拼接后进行tokenize"""
    text = f"系统：你是大模型蒸馏专家。\n用户：{ex['prompt']}\n助手：{ex['response']}"  # 格式化对话文本
    enc = tokenizer(text, truncation=True, max_length=max_length, padding="max_length")  # 分词并截断填充
    enc["labels"] = enc["input_ids"].copy()         # 将input_ids复制为labels用于训练监督信号
    ans_start = text.find("助手：")                 # 找到回答部分起始位置
    enc["answer_mask"] = [1 if i >= ans_start else 0 for i in range(len(enc["input_ids"]))]  # 标记哪些token属于回答区
    return enc

# ======================================================
# 4️⃣ 教师与学生模型加载函数
# ======================================================
def build_teacher(path):
    """加载教师模型（FP16 推理模式）"""
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16,            # 半精度加载
        device_map="auto", trust_remote_code=True   # 自动分配GPU设备
    )
    model.eval()                                   # 设置为推理模式
    for p in model.parameters():                   # 冻结所有权重
        p.requires_grad = False
    return model

def build_student(path):
    """加载学生模型 + 注入LoRA结构"""
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    lora_cfg = LoraConfig(                         # 定义LoRA配置参数
        r=8,                                       # 秩（低秩矩阵的秩）
        lora_alpha=16,                             # LoRA缩放系数
        lora_dropout=0.05,                         # dropout比例
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # 只在注意力层注入LoRA
        bias="none",                               # 不修改bias参数
        task_type="CAUSAL_LM",                     # 因果语言建模任务
    )
    model = get_peft_model(model, lora_cfg)        # 将LoRA模块注入模型
    model.print_trainable_parameters()             # 打印可训练参数比例
    return model

# ======================================================
# 5️⃣ 自定义 Trainer：加入知识蒸馏 (KD)
# ======================================================
class KDTrainer(Trainer):
    """继承Trainer类，添加蒸馏损失"""
    def __init__(self, teacher_model=None, alpha=1.0, beta=1.0, temperature=2.0, **kwargs):
        super().__init__(**kwargs)
        self.teacher_model = teacher_model          # 教师模型引用
        self.alpha = alpha                          # CE损失权重
        self.beta = beta                            # 蒸馏损失权重
        self.temperature = temperature              # 温度参数T

    @torch.no_grad()
    def _teacher_logits(self, inputs):
        """教师模型的前向计算（禁梯度）"""
        return self.teacher_model(**inputs).logits  # 返回logits（未归一化概率）

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """计算总损失：交叉熵 + 蒸馏KL"""
        outputs = model(**inputs)                   # 学生模型前向计算
        student_logits = outputs.logits             # 学生输出的logits
        loss_ce = outputs.loss                      # 基本CE损失

        with torch.no_grad():                       # 禁止教师计算梯度
            teacher_logits = self._teacher_logits(inputs)

        T = self.temperature                        # 获取温度参数
        s_logp = F.log_softmax(student_logits / T, dim=-1)   # 学生log softmax
        t_prob = F.softmax(teacher_logits / T, dim=-1)       # 教师softmax
        loss_kd = F.kl_div(s_logp, t_prob, reduction="batchmean") * (T * T)  # KL散度损失

        loss = self.alpha * loss_ce + self.beta * loss_kd    # 综合损失
        return (loss, outputs) if return_outputs else loss   # 返回loss或(loss,outputs)

# ======================================================
# 6️⃣ 推理演示函数
# ======================================================
SYSTEM_PROMPT = "系统：你是大模型量化与蒸馏专家。\n"  # 全局系统提示

def demo_inference(model, tokenizer):
    """蒸馏后推理演示"""
    model.eval()                                   # 设为推理模式
    bad_words = ["量子密钥分发", "化学", "物理蒸馏", "蒸发", "汽化"]  # 禁止生成的词
    bad_ids = [tokenizer.encode(w, add_special_tokens=False) for w in bad_words if w]

    # 预设两个测试prompt
    prompts = [
        SYSTEM_PROMPT + "用户：请解释量化蒸馏 (QKD) 的作用。\n助手：",
        SYSTEM_PROMPT + "用户：为什么要在低比特学生上使用 KD？\n助手：",
    ]

    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(model.device)  # 编码输入
        input_len = inputs["input_ids"].shape[1]                     # 记录输入长度
        with torch.no_grad():                                        # 禁止梯度计算
            out_ids = model.generate(
                **inputs,
                max_new_tokens=128,                                  # 最大生成长度
                do_sample=True, temperature=0.2, top_p=0.9,          # 采样参数
                repetition_penalty=1.05,                             # 重复惩罚
                bad_words_ids=bad_ids if len(bad_ids) > 0 else None, # 过滤禁词
                pad_token_id=tokenizer.eos_token_id,                 # 填充符
                eos_token_id=tokenizer.eos_token_id,                 # 终止符
            )

        gen_only = out_ids[0, input_len:]                            # 截取新生成token
        text = tokenizer.decode(gen_only, skip_special_tokens=True)  # 解码输出
        print("\n🧩 Prompt:", p.split('用户：', 1)[1][:50])           # 打印输入
        print("🤖 Student:", text.strip())                           # 打印输出

# ======================================================
# 7️⃣ 主函数入口
# ======================================================
def main():
    parser = argparse.ArgumentParser()                              # 命令行参数解析器
    parser.add_argument("--teacher_path", required=True)            # 教师模型路径
    parser.add_argument("--student_path", required=True)            # 学生模型路径
    parser.add_argument("--output_dir", default="./qkd_fp16_out")   # 输出目录
    parser.add_argument("--epochs", type=int, default=1)            # 训练轮次
    parser.add_argument("--batch_size", type=int, default=1)        # 批大小
    parser.add_argument("--lr", type=float, default=1e-4)           # 学习率
    parser.add_argument("--alpha", type=float, default=1.0)         # CE权重
    parser.add_argument("--beta", type=float, default=1.0)          # KD权重
    parser.add_argument("--temperature", type=float, default=2.0)   # 蒸馏温度
    args = parser.parse_args()

    set_seed()                                                      # 固定随机种子
    os.makedirs(args.output_dir, exist_ok=True)                     # 创建输出目录

    print(f"🔹 加载教师模型 (FP16)：{args.teacher_path}")
    teacher = build_teacher(args.teacher_path)                      # 构建教师模型

    print(f"🔹 加载学生模型 (FP16 + LoRA)：{args.student_path}")
    student = build_student(args.student_path)                      # 构建学生模型

    tokenizer = AutoTokenizer.from_pretrained(args.student_path, trust_remote_code=True)
    if tokenizer.pad_token is None:                                 # 若无pad_token则设置为eos
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset()                                       # 生成样例数据
    ds_token = dataset.map(lambda x: tokenize_fn(x, tokenizer))     # token化
    split = ds_token.train_test_split(0.2)                          # 8:2划分训练/验证集
    train_ds, eval_ds = split["train"], split["test"]
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)  # 数据整理器

    training_args = TrainingArguments(
        output_dir=args.output_dir,                                 # 模型保存路径
        num_train_epochs=args.epochs,                               # 训练轮数
        per_device_train_batch_size=args.batch_size,                # 每设备批大小
        learning_rate=args.lr,                                      # 学习率
        fp16=True,                                                  # 启用半精度训练
        logging_steps=5,                                            # 日志间隔
        save_steps=50,                                              # 保存间隔
        report_to="none",                                           # 不上传到wandb
    )

    trainer = KDTrainer(                                            # 初始化蒸馏Trainer
        model=student,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        teacher_model=teacher,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
    )

    print("🚀 开始蒸馏训练 ...")
    trainer.train()                                                 # 执行训练
    print("✅ 训练完成。")
    print(f"💾 保存 LoRA 适配器与元信息到： {args.output_dir}")
    student.save_pretrained(args.output_dir)                        # 保存LoRA权重
    tokenizer.save_pretrained(args.output_dir)                      # 保存tokenizer

    # 保存元信息JSON
    meta = {
        "method": "QKD (FP16 Teacher → FP16+LoRA Student)",
        "alpha": args.alpha,
        "beta": args.beta,
        "temperature": args.temperature,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
    }
    with open(os.path.join(args.output_dir, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("✅ 训练元信息已保存。")

    demo_inference(student, tokenizer)                              # 执行推理演示

# ======================================================
# 8️⃣ 程序入口
# ======================================================
if __name__ == "__main__":
    main()                                                          # 调用主函数
