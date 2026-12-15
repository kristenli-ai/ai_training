# -*- coding: utf-8 -*-   # 指定源代码文件使用 UTF-8 编码，保证中文注释和日志输出不乱码
from datasets import load_dataset   # 从 HuggingFace datasets 库加载数据集
from transformers import (          # 从 transformers 库导入训练和模型相关的类
    AutoTokenizer,                  # 自动加载分词器
    AutoModelForCausalLM,           # 自动加载因果语言模型（Causal LM）
    TrainingArguments,              # 训练参数配置类
    Trainer,                        # 训练主类
    DataCollatorForLanguageModeling,# 数据整理器（用于 padding 和批处理）
    TrainerCallback                 # Trainer 的回调基类（自定义日志等功能）
)
from peft import PromptEncoderConfig, PromptEncoderReparameterizationType, get_peft_model, PeftModel   # 从 peft 库导入 PromptEncoder相关模块
import torch                        # 导入 PyTorch
import logging                      # 日志库
import sys                          # 系统输入输出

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
dataset = dataset.train_test_split(test_size=0.1, seed=42)  # 划分 90% 训练集 + 10% 验证集

# ----------------------------
# 2. 加载模型和分词器
# ----------------------------
model_path = "../models/Qwen1.5-1.8B-Chat"  # 指定本地模型路径
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)  # 加载分词器
model = AutoModelForCausalLM.from_pretrained(  # 加载基座因果语言模型
    model_path,
    device_map="auto",          # 自动选择设备（GPU/CPU）
    torch_dtype=torch.float16,  # 使用半精度 float16，节省显存
    trust_remote_code=True      # 允许加载模型自定义代码
)

# 3. 提示编码器配置参数
peft_config = PromptEncoderConfig(task_type="CAUSAL_LM",  #任务类型：CAUSAL_LM因果语言建模，如 GPT
                                  num_virtual_tokens=20,  #虚拟提示 token 的数量，即要插入到输入序列中的可学习向量个数。通常设为 10–30，太少信息不足，太多可能过拟合或增加计算负担
                                  encoder_hidden_size=128, #编码器内部隐藏层的维度大小。通常设为 128 或 256，远小于主模型隐藏层（如 768/1024），用于控制编码器容量
                                  encoder_reparameterization_type=PromptEncoderReparameterizationType.MLP,#编码器类型，决定如何将虚拟 token 映射为最终提示向量
                                  encoder_dropout=0.1, #编码器中使用的 Dropout 概率，用于防止过拟合
                                  )
model = get_peft_model(model, peft_config)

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
        padding="max_length"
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
    output_dir="./prompttuning",       # 保存模型的目录
    per_device_train_batch_size=4,  # 每个 GPU 的训练 batch size
    per_device_eval_batch_size=4,   # 每个 GPU 的验证 batch size
    gradient_accumulation_steps=4,  # 梯度累积步数（等效大 batch）
    eval_strategy="steps",          # 每隔固定步数评估一次
    eval_steps=50,                  # 每 50 步评估一次
    save_strategy="steps",          # 每隔固定步数保存一次
    save_steps=100,                 # 每 100 步保存一次模型
    learning_rate=2e-4,             # 学习率
    num_train_epochs=1,             # 训练轮数（一个 epoch = 全数据走一遍）
    logging_steps=10,               # 每 10 步记录日志
    fp16=True,                      # 使用混合精度训练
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

# ----------------------------
# 8. Trainer
# ----------------------------
trainer = Trainer(
    model=model,                                # 要训练的模型
    args=training_args,                         # 训练参数
    train_dataset=tokenized_dataset["train"],   # 训练集
    eval_dataset=tokenized_dataset["test"],     # 验证集
    processing_class=tokenizer,                 # 分词器
    data_collator=data_collator,                # 数据整理器
    callbacks=[MemoryCallback]                  # 注册自定义回调
)

# ----------------------------
# 9. 启动训练
# ----------------------------
trainer.train()   # 开始训练过程

# ----------------------------
# 10. 保存 prompttuning
# ----------------------------
model.save_pretrained("./prompttuning")   # 保存 prompttuning 适配器权重

# ----------------------------
# 11. 推理测试
# ----------------------------
base_model = AutoModelForCausalLM.from_pretrained(  # 重新加载基座模型
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
prompttuning_model = PeftModel.from_pretrained(base_model, "./prompttuning")  # 加载 prompttuning 权重

# 构造测试对话
messages = [
    {"role": "system", "content": "你是一个专业医生助手。"},
    {"role": "user", "content": "我头痛两天，还有点恶心"}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # 构造输入
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")   # 转成张量并放到 GPU

# 生成回答
outputs = prompttuning_model.generate(**inputs, max_new_tokens=100)
logger.info("prompttuning 模型回答: " + tokenizer.decode(outputs[0], skip_special_tokens=True))  # 输出模型回答
