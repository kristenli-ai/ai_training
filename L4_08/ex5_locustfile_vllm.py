import time
import json
import os
from locust import HttpUser, task, between, events
from locust.runners import MasterRunner

# ====================== 配置项（可通过环境变量覆盖）======================
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")  # 你部署的模型名
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))                 # 单请求最大输出token
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
API_KEY = os.getenv("VLLM_API_KEY", "")                          # vLLM开启--api-key时填写

# 模拟真实流量：不同长度prompt混合（权重可调整）
PROMPTS = [
    # 短问题（权重5，占比约5/9，日常对话场景）
    {
        "weight": 5,
        "messages": [{"role": "user", "content": "请用两句话解释什么是大语言模型"}]
    },
    # 中等问题（权重3，占比3/9，写作/问答场景）
    {
        "weight": 3,
        "messages": [{"role": "user", "content": "写一份300字的产品周报，包含本周进展、问题和下周计划，风格正式"}]
    },
    # 长上下文（权重1，占比1/9，长文本场景）
    {
        "weight": 1,
        "messages": [{"role": "user", "content": "请总结以下内容的核心要点：" + "大模型性能优化是工程领域的核心课题。" * 50}]
    }
]


class VLLMUser(HttpUser):
    # 真实用户场景：发完请求后等待1-3秒再发下一个；极限压测可改为 constant(0)
    wait_time = between(1, 3)
    # 连接超时30s，读超时120s（适配长输出场景）
    timeout = 120

    def on_start(self):
        """压测启动前初始化：构造请求头、预热服务"""
        self.headers = {"Content-Type": "application/json"}
        if API_KEY:
            self.headers["Authorization"] = f"Bearer {API_KEY}"

        # 预热：发一个短请求，避免第一个请求的冷启动影响统计
        if not isinstance(self.environment.runner, MasterRunner):
            try:
                self.client.post(
                    "/v1/chat/completions",
                    headers=self.headers,
                    json={
                        "model": MODEL_NAME,
                        "messages": [{"role": "user", "content": "你好"}],
                        "max_tokens": 10,
                        "stream": False
                    },
                    timeout=10
                )
            except Exception:
                pass

    def _send_stream_request(self, messages):
        """核心方法：发送流式请求并计算大模型指标"""
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "stream": True,
            "stream_options": {"include_usage": True}  # 关键：让vLLM返回精确token计数
        }

        t_start = time.time()
        ttft = None                  # 首字延迟 Time To First Token
        completion_tokens = 0
        prompt_tokens = 0
        first_content_received = False

        try:
            with self.client.post(
                "/v1/chat/completions",
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=self.timeout,
                catch_response=True  # 手动标记请求成功/失败
            ) as resp:
                # 先检查HTTP状态码
                if resp.status_code != 200:
                    resp.failure(f"HTTP错误: {resp.status_code}")
                    return

                # 逐行解析SSE流式响应
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.strip():
                        continue
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # 记录首字时间（第一个内容块到达的时刻）
                    if not first_content_received:
                        choices = chunk.get("choices", [])
                        if choices and len(choices) > 0:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:  # 第一个有实际内容的块
                                ttft = time.time() - t_start
                                first_content_received = True

                    # 提取vLLM返回的精确token计数（最后一个chunk带usage）
                    usage = chunk.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", 0)
                        completion_tokens = usage.get("completion_tokens", 0)

                # 响应结束后校验完整性
                total_time = time.time() - t_start
                if not first_content_received or completion_tokens == 0:
                    resp.failure("未收到有效输出内容")
                    return

                # 计算TPOT（逐token延迟：首字后平均每个token的生成时间）
                # 第一个token由prefill产生，剩余completion_tokens-1个是decode阶段
                tpot = (total_time - ttft) / max(completion_tokens - 1, 1) * 1000  # 转毫秒
                ttft_ms = ttft * 1000
                total_time_ms = total_time * 1000

                # 上报指标给Locust统计（Web UI/CSV结果中可见）
                events.request.fire(
                    request_type="LLM",
                    name="TTFT(首字延迟)",
                    response_time=ttft_ms,
                    response_length=0,
                    exception=None
                )
                events.request.fire(
                    request_type="LLM",
                    name="TPOT(逐字延迟)",
                    response_time=tpot,
                    response_length=0,
                    exception=None
                )
                events.request.fire(
                    request_type="LLM",
                    name="总耗时",
                    response_time=total_time_ms,
                    response_length=completion_tokens,
                    exception=None
                )

                resp.success()
                # 可选：控制台打印单次请求指标
                # print(f"TTFT: {ttft_ms:.0f}ms | TPOT: {tpot:.0f}ms | tokens: {completion_tokens}")

        except Exception as e:
            resp.failure(f"请求异常: {str(e)}")

    # ---------------------- 压测任务（按权重分配流量）----------------------
    @task(PROMPTS[0]["weight"])
    def short_prompt(self):
        self._send_stream_request(PROMPTS[0]["messages"])

    @task(PROMPTS[1]["weight"])
    def medium_prompt(self):
        self._send_stream_request(PROMPTS[1]["messages"])

    @task(PROMPTS[2]["weight"])
    def long_prompt(self):
        self._send_stream_request(PROMPTS[2]["messages"])


# ====================== 压测启动事件（可选）======================
@events.init.add_listener
def on_locust_init(environment, **kwargs):
    if isinstance(environment.runner, MasterRunner):
        print("="*60)
        print("vLLM 压测脚本已加载，启动后访问 http://localhost:8089")
        print(f"目标模型: {MODEL_NAME} | 单请求最大输出: {MAX_TOKENS} tokens")
        print("核心统计指标：TTFT(首字延迟)、TPOT(逐字延迟)、总耗时")
        print("="*60)
