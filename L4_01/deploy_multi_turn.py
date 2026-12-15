
'''
# yiyaoli@hotmail.com, yiyaoli, yiyaoli123@

pip install modelscope

modelscope download --model qwen/Qwen1.5-1.8B --local_dir ./models/qwen/Qwen1.5-1.8B

#mv config.json ./qwen/Qwen1.5-1.8B

pip install torch transformers accelerate

'''

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
model_path = "../models/qwen/Qwen1.5-1.8B"


import sys
# 导入 sys 模块，用于控制标准输入输出的配置
sys.stdin.reconfigure(encoding='utf-8')
# 将标准输入设置为 UTF-8 编码，确保能正确读取中文输入
# sys.stdout.reconfigure(encoding='utf-8')
# 将标准输出设置为 UTF-8 编码，确保能正确打印中文

# 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(model_path)
# 加载分词器（把文字转为 token 序列）
model = AutoModelForCausalLM.from_pretrained(
model_path,           # 模型文件路径
device_map="auto",    # 自动选择运行设备（GPU/CPU）
torch_dtype="auto"          # 自动选择数据类型（float16/float32/bfloat16）
)
# 加载模型本体（自回归语言模型）

# 使用 text-generation pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
# 创建文本生成 pipeline，简化调用接口

# 保存对话历史
history = []
# 初始化对话历史为空列表

MAX_TURNS = 5  # 限制历史轮数
# 只保存最近 5 轮对话，避免上下文过长

def chat(user_input):
    # 定义聊天函数，接收用户输入并返回模型输出
    global history
    # 使用全局变量 history
    history.append(f"用户: {user_input}")
    # 将用户输入追加到历史记录

    # 只保留最近 MAX_TURNS*2 条（用户+AI 各一条，共 2 条算一轮） if len(history) > MAX_TURNS * 2:
    history = history[-MAX_TURNS*2:]

    # 拼接上下文为 prompt，最后加上 AI: 作为生成起点
    prompt = "\n".join(history) + "\nAI:"

    outputs = generator(
        prompt,
        max_new_tokens=200, temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id  # 避免因 pad_token 缺失报错 
    )

    # 只取最后一次 AI 回复（按 "AI:" 切分，取最后一段）
    response = outputs[0]["generated_text"].split("AI:")[-1].strip()

    # 把 AI 回复也加入历史
    history.append(f"AI: {response}")
    return response  # 返回回复内容


if __name__ == "__main__":
    # 主程序入口
    print("欢迎使用聊天机器人！（输入 exit 退出）\n")
    # 打印欢迎语
    while True:
        # 循环进行对话
        try:
            user_input = input("You: ")
        # 读取用户输入
        except EOFError:
            break  # 如果读取失败则退出循环

        # 如果用户输入 exit/quit/退出，就结束对话
        if user_input.lower() in ["exit", "quit", "退出"]:
            print("AI: 再见！")
            break

        # 调用 chat 函数生成回复
        response = chat(user_input)
        print("AI:", response)
        # 输出 AI 的回复
