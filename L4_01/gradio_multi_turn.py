import gradio as gr                   # 导入 Gradio，用于快速搭建 Web 聊天界面
import torch                          # 导入 PyTorch，用于张量和模型加载
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline  
# 从 transformers 导入分词器、语言模型类和 pipeline 工具

# 指定本地模型路径（替换成你实际的模型目录）
model_path = "/root/.cache/modelscope/hub/models/qwen/Qwen1.5-1.8B"

# ===== 加载分词器 =====
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)  
# 加载分词器，负责把文本转为 token；trust_remote_code=True 允许执行模型自定义代码
tokenizer.pad_token = tokenizer.eos_token  
# 设置 pad_token 为 eos_token，避免 pipeline 报错

# ===== 加载模型（兼容不同版本 transformers）=====

model = AutoModelForCausalLM.from_pretrained(
    model_path,                   # 模型路径
    device_map="auto",            # 自动分配 GPU/CPU
    torch_dtype="auto",           # 自动选择精度（需要 transformers >= 4.37）
    trust_remote_code=True        # 允许执行模型自定义代码
)

# ===== 创建 pipeline =====
pipe = pipeline(
    "text-generation",                # 指定任务类型：文本生成
    model=model,                      # 使用加载的模型
    tokenizer=tokenizer,              # 使用加载的分词器
    return_full_text=False            # 只返回生成的新内容，不带输入提示词
)

# ===== 定义聊天函数 =====
def chat_fn(message, history):
    # 只保留最近 5 轮对话，避免上下文过长导致显存爆炸
    history = history[-5:]

    # 构造对话上下文
    conversation = ""
    for user, bot in history:  
        conversation += f"用户: {user}\n助手: {bot}\n"   # 拼接历史对话
    conversation += f"用户: {message}\n助手:"            # 拼接当前输入

    # 调用模型生成回复
    result = pipe(
        conversation,                 # 输入完整上下文
        max_new_tokens=200,           # 最多生成 200 个 token
        do_sample=True,               # 启用采样（更有随机性）
        temperature=0.7,              # 设置温度，控制生成多样性
        pad_token_id=tokenizer.eos_token_id  # 避免 pad 报错
    )

    # 兼容不同 transformers 版本的输出
    full_output = result[0].get("generated_text", result[0].get("text", "")).strip()

    # 提取助手的回答部分（去掉前缀）
    reply = full_output.split("助手:")[-1].strip() if "助手:" in full_output else full_output

    return reply  # 返回助手回复

# ===== 创建 Gradio 界面 =====
demo = gr.ChatInterface(
    fn=chat_fn,                       # 绑定聊天函数
    title="💬 Chatbot (多轮对话记忆版)"   # 界面标题
)

# ===== 启动 Gradio 服务 =====
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",        # 允许外部访问
        server_port=7862              # 监听端口 7862
    )
