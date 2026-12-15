import requests  
# 导入 requests 库，用于发送 HTTP 请求

url = "http://localhost:8000/v1/completions"  
# 设置接口地址，这里调用 completions 路径（传统文本补全模式）

prompt = "写一首关于春天的现代诗"  
# 定义 prompt（传统模式只用字符串，不需要 messages）

response = requests.post(url, json={  
    "model": "Qwen1.5-1.8B",  # 指定要调用的模型
    "prompt": prompt,                 # 输入文本 prompt
    "max_tokens": 200,                # 限制最多生成 200 个新 token
    "temperature": 0.7                # 设置采样温度
})  
# 发送 POST 请求到 completions 接口，携带 JSON 参数

print(response.json())  
# 打印接口返回的 JSON 响应内容
