import requests
import json

def chat_with_ollama(prompt: str, model: str = "deepseek-r1:1.5b") -> str:
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False  # 关闭流式响应，获取完整结果
    }
    response = requests.post(url, json=payload)
    if response.status_code == 200:  #确定输出结构正确
        result = response.json()
        return result["message"]["content"]
    else:
        raise Exception(f"请求失败: {response.text}")

# 使用示例
answer = chat_with_ollama("你好！你能介绍一下自己吗？")
print(answer)
