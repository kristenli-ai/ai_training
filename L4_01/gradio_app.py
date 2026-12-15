import gradio as gr  
# 导入 Gradio 库，用于快速搭建 Web 聊天界面

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline  
# 从 transformers 库导入：分词器类、语言模型类 和 pipeline 工具

model_path = "../models/qwen/Qwen1.5-1.8B"  
# 指定本地模型路径（需替换为实际模型所在目录）

# ===== 加载模型和分词器 =====
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)  
# 加载分词器（负责把文本转为 token）
# trust_remote_code=True 表示允许执行模型仓库中自带的自定义代码（比如特殊 tokenizer 逻辑）

model = AutoModelForCausalLM.from_pretrained(
    model_path,            # 模型路径
    device_map="auto",     # 自动选择设备（GPU 优先，如果没有则用 CPU）
    torch_dtype="auto",    # 自动选择合适的数据精度（需要较新版本 transformers）
    trust_remote_code=True # 允许加载模型自带的实现（比如 Qwen 的特殊定义）
)  
# 加载语言模型（CausalLM，自回归语言模型）

# ===== 初始化 pipeline =====
pipe = pipeline(
    "text-generation",     # 指定任务类型：文本生成
    model=model,           # 使用刚刚加载的模型
    tokenizer=tokenizer,   # 使用加载的分词器
    return_full_text=False # 只返回生成的新内容，不附带原始输入
)

# ===== 单轮对话函数 =====
def chat_fn(message, history):
    """
    message: str, 当前用户输入的文本
    history: list, 历史对话（ChatInterface 会传入，但此处忽略不用）
    """
    # 调用 pipeline 生成回复
    result = pipe(
        message,                    # 用户输入作为 prompt
        max_new_tokens=200,         # 最多生成 200 个新 token
        do_sample=True,             # 启用采样（结果更有多样性）
        temperature=0.7,            # 控制采样随机性，越高越随机
        pad_token_id=tokenizer.eos_token_id # 避免 padding 报错
    )

    reply = result[0]["generated_text"].strip()  
    # 从结果中取出生成文本，并去掉首尾空格
    return reply  # 返回给 Gradio 界面显示

# ===== Gradio 聊天界面 =====
demo = gr.ChatInterface(
    fn=chat_fn,                           # 绑定聊天函数
    title="💬 Qwen1.5-1.8B 单轮对话 Chatbot"  # 界面标题
)

if __name__ == "__main__":  
    demo.launch(server_name="0.0.0.0", server_port=7862)  
    # 启动 Gradio 服务，监听所有网络接口（允许外部访问），端口 7862
