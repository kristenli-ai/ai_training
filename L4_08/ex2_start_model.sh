python -m vllm.entrypoints.openai.api_server \
  --model ../models/Qwen1.5-1.8B-Chat \
  --served-model-name qwen-mini-chat \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-num-batched-tokens 32768
