from transformers import AutoModelForCausalLM     # 导入 HuggingFace 的因果语言模型类
from peft import LoraConfig, get_peft_model       # 导入 LoRA 配置类和应用函数
import torch                                      # 导入 PyTorch

# 1. 加载基座模型
model_path = "../models/Qwen1.5-1.8B"   # 参数: 模型路径 (本地存放的预训练 Qwen 模型)
base_model = AutoModelForCausalLM.from_pretrained(
    model_path,               # 参数: 模型权重文件所在路径
    device_map="auto",        # 参数: 自动把模型切分并放置到可用 GPU/CPU 上
    torch_dtype=torch.float16,# 参数: 使用半精度 (FP16)，节省显存
    trust_remote_code=True    # 参数: 允许加载模型 repo 里自定义代码 (必要时开启)
)

# 2. 定义函数: 统计并打印模型信息
def show_model_info(model, title="模型结构", file_path="model_info.txt"):
    """
    参数:
        model: 已加载的模型对象
        title: str, 打印时的标题 (默认 "模型结构")
        file_path: str, 保存日志的文件路径 (默认 "model_info.txt")
    """
    total_params = sum(p.numel() for p in model.parameters())  # 统计总参数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # 统计可训练参数量

    # 构建要打印的内容
    lines = []
    lines.append("="*80)
    lines.append(f"{title}")                                        # 打印标题
    lines.append(f"总参数量: {total_params/1e6:.2f} M")            # 总参数 (百万为单位)
    lines.append(f"可训练参数量: {trainable_params/1e6:.2f} M")    # 可训练参数
    lines.append("="*80)

    # 遍历所有模块，只打印叶子层（最底层）
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # 参数: 只统计叶子层
            param_count = sum(p.numel() for p in module.parameters())              # 参数量
            trainable_count = sum(p.numel() for p in module.parameters() if p.requires_grad)  # 可训练参数量
            if trainable_count > 0:  # 参数: 只显示含可训练参数的层
                lines.append(
                    f"{name:50s} | {module.__class__.__name__:20s} | "
                    f"参数量: {param_count/1e3:8.1f} K | "        # 参数量 (千为单位)
                    f"可训练: {trainable_count/1e3:8.1f} K"      # 可训练参数量
                )
    lines.append("\n")

    # 打印到控制台
    for l in lines:
        print(l)

    # 保存到文件 (追加模式)
    with open(file_path, "a", encoding="utf-8") as f:
        for l in lines:
            f.write(l + "\n")


# 3. 打印基座模型结构 (LoRA 之前)
show_model_info(base_model, "基座模型（LoRA 之前）")   # 参数: 模型对象 + 标题

# 4. 配置 LoRA
lora_config = LoraConfig(
    r=8,                            # 参数: LoRA rank (低秩分解维度)，越大越精细，显存需求更高
    lora_alpha=16,                  # 参数: LoRA 缩放因子 (控制更新幅度)，常用值 16/32
    target_modules=["q_proj", "v_proj"],  # 参数: 指定在哪些层注入 LoRA (Qwen 常用 Q/V 投影层)
    lora_dropout=0.05,              # 参数: Dropout 比例 (防止过拟合)，常用 0.05 ~ 0.1
    bias="none",                    # 参数: 是否训练 bias (可选 "none", "all", "lora_only")
    task_type="CAUSAL_LM"           # 参数: 任务类型，这里是因果语言建模
)

# 5. 应用 LoRA
lora_model = get_peft_model(base_model, lora_config)  # 参数: 基座模型 + LoRA 配置

# 6. 打印 LoRA 模型结构 (LoRA 之后)
show_model_info(lora_model, "LoRA 模型（应用后）")   # 参数: LoRA 模型对象 + 标题
