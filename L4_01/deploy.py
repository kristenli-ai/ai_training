

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# 从 Hugging Face Transformers 导入：自回归语言模型类、分词器类和 pipeline 工具

model_path = "../models/qwen/Qwen1.5-1.8B"
# 指定本地模型路径（需要事先下载好 Qwen1.5-1.8B 模型文件）

tokenizer = AutoTokenizer.from_pretrained(model_path)
# 加载分词器（负责把文字转成模型能理解的 token）

model = AutoModelForCausalLM.from_pretrained(
    model_path,           # 模型路径
    device_map="auto",    # 自动分配设备（GPU/CPU）
    torch_dtype="auto"    # 自动选择数据精度（float16/bfloat16/float32）
)
# 加载模型本体（自回归语言模型）

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
# 创建一个文本生成 pipeline，用于简化调用接口


prompt = "你是一位人工智能专家，请解释一下人工智能的基本概念。"

# 定义输入提示语（模型的输入问题）

outputs = generator(prompt, max_new_tokens=200, temperature=0.7, do_sample=True)
# 调用模型生成：最多 200 个新 token，使用采样（温度 0.7，控制随机性）

print(outputs[0]["generated_text"])
# 打印生成结果中的文本部分
