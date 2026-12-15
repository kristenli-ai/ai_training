from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 本地模型路径
model_path = "../models/qwen/Qwen1.5-1.8B"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 加载模型（推荐 float16 节省显存）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,  # 自动用半精度，节省显存
    trust_remote_code=True
)

# 输入测试
inputs = tokenizer("患者：咳嗽三天，还有点发烧", return_tensors="pt") #.to("cuda")
outputs = model.generate(**inputs, max_new_tokens=50)

# 解码输出
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
