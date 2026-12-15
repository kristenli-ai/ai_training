# -*- coding: utf-8 -*-   # 指定源代码文件使用 UTF-8 编码，保证中文注释和日志输出不乱码
"""
Qwen1.5-1.8B-Chat 纯 PyTorch+transformers QAT精度量化训练
----------------------------------------------------------
功能：
分为两个内容
1️⃣ 不依赖 torchao；直接采用pytorch。原始 Linear：权重对称 per-channel 伪量化 + 激活非对称 per-tensor 伪量化。
2️⃣ 依赖 torchao直接运行

"""

from datasets import load_dataset   # 从 HuggingFace datasets 库加载数据集
from transformers import (          # 从 transformers 库导入训练和模型相关的类
    AutoTokenizer,                  # 自动加载分词器
    AutoModelForCausalLM,           # 自动加载因果语言模型（Causal LM）
    TrainingArguments,              # 训练参数配置类
    Trainer,                        # 训练主类
    DataCollatorForLanguageModeling,# 数据整理器（用于 padding 和批处理）
    TrainerCallback                 # Trainer 的回调基类（自定义日志等功能）
)
import torch                        # 导入 PyTorch
import logging                      # 日志库
import sys                          # 系统输入输出
import torch.nn as nn
import torch.nn.functional as F
# ----------------------------
# 0. 配置日志记录（写入文件 + 控制台）
# ----------------------------
logfile = "train.log"               # 指定日志文件名
logging.basicConfig(                # 配置日志系统
    level=logging.INFO,             # 设置日志级别为 INFO
    format="%(asctime)s - %(levelname)s - %(message)s",  # 设置日志输出格式
    handlers=[                      # 定义日志输出目标
        logging.FileHandler(logfile, encoding="utf-8"),  # 日志写入文件
        logging.StreamHandler(sys.stdout)                # 日志输出到控制台
    ]
)
logger = logging.getLogger(__name__)  # 获取当前模块的日志记录器

# ----------------------------
# 1. 加载数据集（ChatML 格式）
# ----------------------------
dataset = load_dataset("json", data_files="ex4_meddata_10000.jsonl", split="train")  # 加载 JSONL 格式数据
dataset = dataset.select(range(min(100, len(dataset))))  # 只保留前 100 条数据
dataset = dataset.train_test_split(test_size=0.1, seed=42)  # 划分 90% 训练集 + 10% 验证集

# ----------------------------
# 2. 加载模型和分词器
# ----------------------------
model_path = "../models/Qwen1.5-1.8B-Chat"  # 指定本地模型路径
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)  # 加载分词器
model = AutoModelForCausalLM.from_pretrained(  # 加载基座因果语言模型
    model_path,
    device_map="auto",          # 自动选择设备（GPU/CPU）
    #torch_dtype=torch.float16,  # 使用半精度 float16，节省显存
    trust_remote_code=True      # 允许加载模型自定义代码
)



# ----------------------------
# 4. 数据预处理 (ChatML 格式)
# ----------------------------
def preprocess(example):
    messages = example["messages"]   # 取出一条数据中的 messages 对话内容

    # 使用 ChatML 模板生成完整输入字符串
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,              # 输出字符串而不是 tokens
        add_generation_prompt=False # 训练时不加生成提示
    )

    # 分词 + 截断 + 填充
    tokenized = tokenizer(
        prompt,
        truncation=True,             # 超过最大长度时截断
        max_length=512,              # 限制最大长度为 512
        padding="max_length"         # 不足时 padding 到最大长度
    )

    input_ids = tokenized["input_ids"]   # 输入 token IDs

    # 默认标签全为 -100（不计算 loss）
    labels = [-100] * len(input_ids)

    # 只训练最后一条 assistant 回复
    assistant_content = messages[-1]["content"]       # 取最后一条回答内容
    sep_index = prompt.rfind(assistant_content)       # 找到最后回复在字符串中的位置
    cutoff_ids = tokenizer(                          # 对分隔前的部分再次分词
        prompt[:sep_index],
        truncation=True,
        max_length=512,
        #padding="max_length"
    )["input_ids"]

    cutoff = len(cutoff_ids)   # 得到 assistant 回复起始位置
    if cutoff < len(input_ids):
        labels[cutoff:] = input_ids[cutoff:]   # 从 assistant 回复部分开始保留标签

    tokenized["labels"] = labels   # 设置标签
    return tokenized

# 对整个数据集应用预处理
tokenized_dataset = dataset.map(preprocess)

# ----------------------------
# 5. 训练参数（日志 + TensorBoard）
# ----------------------------
training_args = TrainingArguments(
    output_dir="./lora-5000",       # 保存模型的目录
    per_device_train_batch_size=2,  # 每个 GPU 的训练 batch size
    per_device_eval_batch_size=2,   # 每个 GPU 的验证 batch size
    gradient_accumulation_steps=4,  # 梯度累积步数（等效大 batch）
    eval_strategy="steps",          # 每隔固定步数评估一次
    eval_steps=50,                  # 每 50 步评估一次
    save_strategy="steps",          # 每隔固定步数保存一次
    save_steps=100,                 # 每 100 步保存一次模型
    learning_rate=2e-4,             # 学习率
    num_train_epochs=1,             # 训练轮数（一个 epoch = 全数据走一遍）
    logging_steps=10,               # 每 10 步记录日志
    #fp16=True,                      # 使用混合精度训练
    save_total_limit=2,             # 最多保留 2 个 checkpoint
    report_to=["tensorboard"],      # 输出到 TensorBoard
    logging_dir="./logs",           # TensorBoard 日志目录
    label_names=["labels"]          # 指定标签名
)

# ----------------------------
# 6. Data Collator
# ----------------------------
data_collator = DataCollatorForLanguageModeling(  # 创建数据整理器
    tokenizer=tokenizer,
    mlm=False  # 不使用 Masked LM，只做因果语言建模
)

# ----------------------------
# 7. 自定义 Callback：记录 Train Loss + Eval Loss + 显存
# ----------------------------
class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        """每个 step 结束时记录训练 loss 和显存"""
        if torch.cuda.is_available():
            mem_alloc = torch.cuda.memory_allocated() / 1024**2   # 已分配显存（MB）
            mem_reserved = torch.cuda.memory_reserved() / 1024**2 # 已保留显存（MB）

            # 读取训练 loss（避免 log_history 为空时报错）
            if len(state.log_history) > 0 and "loss" in state.log_history[-1]:
                loss_value = state.log_history[-1]["loss"]
            else:
                loss_value = "N/A"

            # 记录日志：步数、训练损失、显存使用
            logger.info(
                f"Step {state.global_step} - Train loss={loss_value} "
                f"- memory_allocated={mem_alloc:.2f}MB memory_reserved={mem_reserved:.2f}MB"
            )

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """在 eval_steps 触发时记录验证集 loss"""
        if metrics is not None and "eval_loss" in metrics:
            eval_loss = metrics["eval_loss"]
            logger.info(
                f"Step {state.global_step} - Eval loss={eval_loss:.4f}"
            )
# ============================================================
# 4. 兜底方案：手写伪量化（不依赖 torchao 特定版本）
# ============================================================
class FakeQuantLinear(nn.Module):
    """
    包装原始 Linear：权重对称 per-channel 伪量化 + 激活非对称 per-tensor 伪量化。
    """
    def __init__(self, linear: nn.Linear, weight_bits=4, act_bits=8):
        super().__init__()
        self.linear = linear
        self.w_bits = weight_bits
        self.a_bits = act_bits
        
        # 1. 初始化量化参数（weight 和 bias 通过 @property 直接代理到 self.linear，避免重复注册参数导致共享张量报错）
        out_features = self.linear.out_features
        # w_scale: [out_features, 1] for per-channel
        self.w_scale = nn.Parameter(torch.ones(out_features, 1))
        
        # a_scale & a_zero: 标量 (0-dim tensor) for per-tensor
        # 使用标量可以避免大多数广播形状不匹配的问题
        self.a_scale = nn.Parameter(torch.tensor(1.0))
        self.a_zero = nn.Parameter(torch.tensor(0.0))
        
        self._params_initialized = False

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    @staticmethod
    def _fake_quant_sym(x, num_bits, scale):
        """对称伪量化 (Per-Channel)"""
        qmax = 2 ** (num_bits - 1) - 1
        # scale shape: [out, 1], x shape: [out, in] -> 广播正常
        x_q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
        return x_q * scale

    @staticmethod
    def _fake_quant_asym(x, num_bits, scale, zero):
        """非对称伪量化 (Per-Tensor)"""
        qmin, qmax = 0, 2 ** num_bits - 1
        # scale 和 zero 现在是标量，与任何形状的 x 广播都不会出错
        x_q = torch.clamp(torch.round(x / scale) + zero, qmin, qmax)
        return (x_q - zero) * scale

    def _init_w_params(self):
        w = self.linear.weight.detach()
        reduce_dims = [d for d in range(w.dim()) if d != 0]
        abs_max = w.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
        scale = abs_max / (2 ** (self.w_bits - 1) - 1)
        with torch.no_grad():
            self.w_scale.data.copy_(scale)

    def _init_a_params(self, x):
        min_val = x.detach().min()
        max_val = x.detach().max()
        scale = ((max_val - min_val) / (2 ** self.a_bits - 1)).clamp(min=1e-8)
        zero = torch.clamp(
            -torch.round(min_val / scale), 0, 2 ** self.a_bits - 1
        )
        with torch.no_grad():
            # 关键：使用 squeeze() 确保存入的是标量 (0-dim)
            self.a_scale.data.copy_(scale.squeeze())
            self.a_zero.data.copy_(zero.squeeze())

    def forward(self, x):
        if not self._params_initialized:
            self._init_w_params()
            self._init_a_params(x)
            self._params_initialized = True

        # 激活伪量化
        x_q = self._fake_quant_asym(x, self.a_bits, self.a_scale, self.a_zero)
        
        # 权重伪量化
        w = self.linear.weight
        w_q = self._fake_quant_sym(w, self.w_bits, self.w_scale)
        
        return F.linear(x_q, w_q, self.linear.bias)




def apply_manual_qat(model, weight_bits=4, act_bits=8):
    """递归替换所有 Linear 为 FakeQuantLinear（跳过 LoRA 自身的 adapter 层）"""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and "lora" not in name:
            setattr(model, name, FakeQuantLinear(module, weight_bits, act_bits))
        else:
            apply_manual_qat(module, weight_bits, act_bits)
    return model

# ============================================================
# 3. 插入伪量化（QAT 核心）
# ============================================================
def apply_qat(model):
    """
    使用 TorchAO 的 QAT API 在目标 Linear 层插入伪量化。
    若 torchao 版本不兼容，退回自定义 FakeQuantize 方案（见第 4 节）。
    """
    print("[3] Applying QAT fake-quantization to linear layers")
    try:
        from torchao.quantization.qat import QATConfig, int4_weight_int8_dynamic_activation
        from torchao.quantization import quantize_

        # TorchAO 提供的组合配置：INT4 权重 + INT8 动态激活
        qat_config = QATConfig(
            activation_config=int4_weight_int8_dynamic_activation,
            # group_size 控制分组的粒度
            group_size=GROUP_SIZE,
        )
        # 在模型上就地插入伪量化节点（prepare 阶段）
        quantize_(model, qat_config)
        print("  -> TorchAO QAT inserted successfully")
    except Exception as e:
        print(f"  -> TorchAO QAT API unavailable ({e}), falling back to manual FakeQuantize")
        model = apply_manual_qat(model)
    return model

model = apply_qat(model)

# ----------------------------
# 8. Trainer
# ----------------------------
trainer = Trainer(
    model=model,                                # 要训练的模型
    args=training_args,                         # 训练参数
    train_dataset=tokenized_dataset["train"],   # 训练集
    eval_dataset=tokenized_dataset["test"],     # 验证集
    #processing_class=tokenizer,                 # 分词器
    data_collator=data_collator,                # 数据整理器
    callbacks=[MemoryCallback]                  # 注册自定义回调
)

# ----------------------------
# 9. 启动训练
# ----------------------------
trainer.train()   # 开始训练过程


# ============================================================
# 7. 转换为真正量化模型并保存
# ============================================================
def convert_and_save(model, tokenizer):
    print("[7] Convert to quantized model and save")
    model.eval()   # 关键：convert 前必须 eval，固化量化参数

    # TorchAO 路径：把伪量化转为真实量化
    try:
        from torchao.quantization import convert
        model = convert(model)
        print("  -> torchao convert done")
    except Exception as e:
        print(f"  -> torchao convert unavailable ({e}), keep fake-quant weights")
        # 兜底：手动把伪量化的权重固化为整数近似值
        for module in model.modules():
            if isinstance(module, FakeQuantLinear):
                w = module.linear.weight.data
                w_q = module._fake_quant_sym(w, module.w_bits, module.w_scale)
                module.linear.weight.data.copy_(w_q)


    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"  -> saved to {OUTPUT_DIR}")
convert_and_save(model, tokenizer)
