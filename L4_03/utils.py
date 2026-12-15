import torch


chat_data = [
    {"text": "<user>你好</user><bot>你好！请问有什么可以帮您？</bot>"},
    {"text": "<user>你是谁？</user><bot>我是一个由GPT模型训练的中文智能助手。</bot>"},
    {"text": "<user>你能做什么？</user><bot>我可以回答问题、写作、翻译和聊天。</bot>"},
    {"text": "<user>今天天气怎么样？</user><bot>抱歉，我无法查询实时天气，建议查看天气预报网站。</bot>"},
    {"text": "<user>讲个笑话</user><bot>为什么程序员喜欢下雨天？因为可以在家 debug！</bot>"},
]

# ------------------------------------------------------------------
# 调用你微调后的中文 GPT 模型，根据用户输入的提示（prompt）生成对话回复
# ------------------------------------------------------------------
def chat(model, tokenizer, prompt, max_new_tokens=50):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.convert_tokens_to_ids("</bot>"),
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,  # 贪心解码，最保守
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def chat_instruction(tokenizer, model, instruction, input_text=""):
    """
    简单预测函数
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt = f"<sl>指令：{instruction}\n输入：{input_text}\n输出：" if input_text else f"<sl>指令：{instruction}\n输出："
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    #print(inputs["input_ids"])
    #print(tokenizer.pad_token_id)
    #print(tokenizer.eos_token_id)
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)