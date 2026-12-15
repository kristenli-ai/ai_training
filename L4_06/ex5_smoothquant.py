# -*- coding: utf-8 -*-                             # 指定 Python 源文件使用 UTF-8 编码，防止中文注释乱码
"""
ex4_smoothquant.py
--------------------------------------
✅ 版本：纯 CPU 量化 + 自动检测后端
✅ 功能说明：
   - 自动检测 CPU 类型 (Intel / 非 Intel)
   - 全程使用 CPU 执行 SmoothQuant (INT8) 静态量化
   - 对比 FP32 与 INT8 模型的推理性能
   - 自动保存量化后模型与分词器
"""

# ======================================================
# 导入依赖库
# ======================================================
import torch, os, time, psutil, gc, platform          # 导入常用系统库与性能监控库
from transformers import AutoTokenizer, AutoModelForCausalLM  # 导入 Hugging Face 模型与分词器接口
from neural_compressor.config import PostTrainingQuantConfig   # 导入 Neural Compressor 的量化配置类
from optimum.intel.neural_compressor import INCQuantizer        # 导入量化器接口（模型量化核心组件）
from optimum.intel import INCModelForCausalLM                   # 导入量化后模型加载接口
from datasets import Dataset                                   # 用于构建 Hugging Face Dataset 校准样本

torch.set_grad_enabled(False)                      # 关闭梯度计算，加快推理速度并减少内存占用
torch.set_num_threads(os.cpu_count())              # 设置 PyTorch 使用所有 CPU 核心进行计算

# ======================================================
# 1️⃣ 模型路径设置
# ======================================================
MODEL_NAME = "../models/Qwen1.5-1.8B-Chat"          # 原始模型路径（FP32 模型目录）
OUTPUT_DIR = "../models/Qwen1.5-1.8B-SmoothQuant-INT8"  # 量化后模型保存路径
os.makedirs(OUTPUT_DIR, exist_ok=True)               # 如果输出目录不存在，则自动创建

print(f"🔹 模型路径: {MODEL_NAME}")                  # 打印原始模型路径
print(f"🔹 输出目录: {OUTPUT_DIR}")                  # 打印量化模型输出目录

# ======================================================
# 2️⃣ 加载原始模型
# ======================================================
print("🔹 正在加载原始 FP32 模型与分词器 (CPU 模式)...")  # 提示开始加载模型
tokenizer = AutoTokenizer.from_pretrained(           # 从模型目录加载分词器
    MODEL_NAME, trust_remote_code=True)              # 允许加载模型自定义代码（Qwen 类模型需要）
model_fp32 = AutoModelForCausalLM.from_pretrained(   # 从模型目录加载原始模型（FP32 精度）
    MODEL_NAME,
    torch_dtype=torch.float32,                       # 指定使用 FP32 精度
    device_map="cpu",                                # 全部加载到 CPU 上
    trust_remote_code=True                           # 允许模型自定义代码
)
print("✅ 模型加载完成。")                             # 打印加载成功提示

# ======================================================
# 3️⃣ 准备校准样本
# ======================================================
texts = [                                             # 定义校准样本（少量即可用于量化校准）
    "人工智能正在改变世界的各个行业。",
    "量化技术能提升推理速度并降低显存占用。",
    "Qwen 是阿里开源的高性能中文大模型。",
    "SmoothQuant 通过激活平衡减少量化误差。",
    "优化计算效率的同时保持模型精度是关键目标。",
    "CPU 校准在当前版本中更稳定可靠。"
]
dataset = Dataset.from_dict({"text": texts})          # 将文本列表转换为 Hugging Face Dataset 对象

def preprocess(examples):                             # 定义预处理函数，将文本转换为 token 序列
    encoded = tokenizer(
        examples["text"],                             # 输入字段名为 "text"
        padding="max_length",                         # 按最大长度填充
        truncation=True,                              # 超长部分截断
        max_length=128,                               # 最大长度 128
    )
    return {                                          # 返回模型输入字段
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"]
    }

dataset = dataset.map(preprocess, batched=True, remove_columns=["text"])  # 应用预处理函数并移除原始文本列
print(f"✅ 校准样本准备完成，共 {len(dataset)} 条。")             # 打印校准数据数量

# ======================================================
# 4️⃣ 自动检测 CPU 类型并设置后端
# ======================================================
cpu_name = platform.processor().lower()               # 读取当前 CPU 名称（如 intel、amd、arm）
backend = "ipex" if "intel" in cpu_name else "default" # 如果是 Intel CPU 则用 ipex，否则用 default 后端
print(f"🧩 检测到 CPU 类型: {cpu_name or '未知'} → 使用 backend='{backend}'")  # 打印选择的后端类型

# 创建 SmoothQuant 配置对象
quant_config = PostTrainingQuantConfig(
    approach="static",                                # 静态量化模式（需要校准数据）
    backend=backend,                                  # 根据 CPU 类型选择后端
    recipes={                                         # SmoothQuant 参数设置
        "smooth_quant": True,                         # 启用 SmoothQuant
        "smooth_quant_args": {"alpha": 0.5, "folding": True}  # alpha=0.5 平衡参数
    },
    calibration_sampling_size=[len(dataset)],         # 校准样本数量
    device="cpu"                                      # 在 CPU 上执行量化
)

# ======================================================
# 5️⃣ 执行 SmoothQuant
# ======================================================
print("🚀 开始执行 SmoothQuant (CPU 模式)...")          # 提示开始量化
start_time = time.time()                              # 记录量化开始时间

quantizer = INCQuantizer.from_pretrained(model_fp32, task="text-generation")  # 从原始模型构建量化器对象
quantizer.quantize(                                   # 执行量化过程
    calibration_dataset=dataset,                      # 提供校准数据集
    save_directory=OUTPUT_DIR,                        # 指定输出保存路径
    quantization_config=quant_config,                 # 使用上面定义的量化配置
)

end_time = time.time()                                # 记录量化结束时间
print(f"✅ SmoothQuant 量化完成，耗时 {end_time - start_time:.1f} 秒。")  # 打印量化耗时

tokenizer.save_pretrained(OUTPUT_DIR)                 # 保存分词器以便后续加载
print(f"✅ 模型与分词器已保存到: {OUTPUT_DIR}")          # 提示保存完成

# ======================================================
# 6️⃣ 加载量化模型
# ======================================================
print("🔹 正在加载量化模型 (INT8)...")                 # 提示加载量化模型
quantized_model = INCModelForCausalLM.from_pretrained(OUTPUT_DIR)  # 加载量化后模型
print("✅ 量化模型加载完成。")                         # 打印成功加载提示

# ======================================================
# 7️⃣ 定义推理函数
# ======================================================
def test_inference(model, name="模型"):               # 定义推理性能测试函数
    """CPU 推理性能测试"""
    p = psutil.Process(os.getpid())                   # 获取当前 Python 进程对象
    gc.collect()                                      # 手动清理缓存，避免测量误差

    inputs = tokenizer("人工智能在医疗领域的应用包括", return_tensors="pt")  # 准备测试输入文本
    start_rss = p.memory_info().rss / 1024**2         # 记录推理前的内存占用（MB）
    start = time.time()                               # 记录推理开始时间
    with torch.inference_mode():                      # 禁用梯度计算，提升性能
        out = model.generate(**inputs, max_new_tokens=40)  # 执行文本生成（最大生成 40 token）
    dur = time.time() - start                         # 计算推理耗时
    end_rss = p.memory_info().rss / 1024**2           # 记录推理后的内存占用（MB）
    text = tokenizer.decode(out[0], skip_special_tokens=True)  # 将生成的 token 序列解码为文本
    print(f"\n📊 {name}：")                            # 打印模型名称
    print(f"  ⏱️ 推理耗时: {dur:.2f} 秒")               # 打印耗时
    print(f"  🧠 内存使用增量: {end_rss - start_rss:.1f} MB")  # 打印内存变化
    print(f"  💬 输出示例: {text[:80]}...")             # 打印生成文本片段（前 80 字符）

# ======================================================
# 8️⃣ 执行性能对比
# ======================================================
print("\n🔍 开始推理性能对比 (CPU)...")               # 提示开始性能对比
test_inference(model_fp32, "原始 FP32 模型 (CPU)")     # 测试原始模型推理性能
test_inference(quantized_model, "SmoothQuant INT8 模型 (CPU)")  # 测试量化后模型推理性能

print("\n✅ SmoothQuant 全 CPU 量化 + 自动后端检测 完成！")   # 打印总结信息
