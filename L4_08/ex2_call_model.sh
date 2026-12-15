curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-mini-chat",
    "prompt": "介绍一下大模型显存优化。",
    "max_tokens": 512,
    "temperature": 0.7
  }'
