from peft import PromptEncoderConfig, PromptEncoderReparameterizationType, get_peft_model, PeftModel   # 从 peft 库导入 PromptEncoder相关模块
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)
import torch
import time
import gc
import argparse

###运行方式： python test_lora.py --model_type base/pt --mode train/test
def print_gpu_stats(tag):
    """打印当前显存状态和自上次重置以来的峰值"""
    if not torch.cuda.is_available():
        print(f"[{tag}] CUDA不可用")
        return

    allocated = torch.cuda.memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2

    print(f"--- {tag} ---")
    print(f"  当前已分配 (Allocated): {allocated:.2f} MB")
    print(f"  当前缓存保留 (Reserved): {reserved:.2f} MB")
    print(f"  阶段峰值占用 (Peak):    {peak:.2f} MB")
    print("-" * 30)


def clean_gpu():
    """彻底清理GPU显存缓存并重置统计"""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def parse_args():
    """解析命令行输入参数"""
    parser = argparse.ArgumentParser(description="大模型 Base/prompttuning 显存与性能对比测试")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "test"],
        required=True,
        help="运行模式：train 训练模式（包含前向+反向传播），test 测试模式（仅前向推理）"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["base", "pt"],
        required=True,
        help="模型类型：base 全参模型，prompttuning 低秩适配模型"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="../models/Qwen1.5-1.8B-Chat",
        help="本地大模型路径"
    )
    parser.add_argument(
        "--loop_num",
        type=int,
        default=100,
        help="循环执行次数，用于统计平均耗时"
    )
    return parser.parse_args()


def prepare_dummy_data(tokenizer, seq_len=512):
    """生成固定长度的测试输入数据，避免数据加载干扰显存统计"""
    sentence = "这是一包湿巾，可以用来擦手，擦脸。这是一个电脑，可以用来看电影。"
    tokens = tokenizer(
        sentence,
        truncation=True,
        max_length=seq_len,
        padding="max_length",
        return_tensors="pt"
    )

    # 构造 labels，仅对部分位置计算损失，避免全序列计算带来的额外开销
    input_ids_list = tokens["input_ids"].squeeze(0).tolist()
    labels = [-100] * len(input_ids_list)
    # 取后半段作为预测目标，前半段设为-100不计算损失
    labels[len(labels) // 2:] = input_ids_list[len(labels) // 2:]
    tokens["labels"] = torch.tensor([labels])

    return tokens


if __name__ == "__main__":
    # 解析参数并打印配置
    args = parse_args()
    print(f"当前运行配置：模式={args.mode}, 模型类型={args.model_type}, 循环次数={args.loop_num}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # 加载分词器与测试数据
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokens = prepare_dummy_data(tokenizer)
    tokens = {k: v.to(device) for k, v in tokens.items()}


    # 加载模型
    if args.model_type == "base":
        print("\n>>> 加载 Base 全参模型 <<<")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
    else:  # lora
        print("\n>>> 加载 prompttuning 模型 <<<")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        # 冻结主干参数，注入LoRA
        for param in model.parameters():
            param.requires_grad = False
        # 3. 提示编码器配置参数
        peft_config = PromptEncoderConfig(task_type="CAUSAL_LM",  # 任务类型：CAUSAL_LM因果语言建模，如 GPT
                                          num_virtual_tokens=20,
                                          # 虚拟提示 token 的数量，即要插入到输入序列中的可学习向量个数。通常设为 10–30，太少信息不足，太多可能过拟合或增加计算负担
                                          encoder_hidden_size=128,
                                          # 编码器内部隐藏层的维度大小。通常设为 128 或 256，远小于主模型隐藏层（如 768/1024），用于控制编码器容量
                                          encoder_reparameterization_type=PromptEncoderReparameterizationType.MLP,
                                          # 编码器类型，决定如何将虚拟 token 映射为最终提示向量
                                          encoder_dropout=0.1,  # 编码器中使用的 Dropout 概率，用于防止过拟合
                                          )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()  # 打印可训练参数占比，验证LoRA生效

    model = model.to(device)


    # 预热：触发CUDA上下文初始化，避免首次运行的冷启动误差
    print("\n>>> 执行预热循环 <<<")
    with torch.no_grad() if args.mode == "test" else torch.enable_grad():
        for _ in range(10):
            _ = model(**tokens)


    # 正式性能与显存统计
    if args.mode == "test":
        print("\n>>> 执行测试模式（仅前向推理）<<<")
        start_time = time.time()
        with torch.no_grad():
            for _ in range(args.loop_num):
                _ = model(**tokens)
        forward_time = time.time() - start_time
        print(f"前向推理总耗时: {forward_time:.4f} s, 平均单次耗时: {forward_time / args.loop_num * 1000:.2f} ms")
        print_gpu_stats("测试模式运行结束")
    else:  # train
        print("\n>>> 执行训练模式（前向+反向传播）<<<")
        # 初始化优化器
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-4
        )

        # 先单独统计前向耗时
        start_time = time.time()
        for _ in range(args.loop_num):
            _ = model(**tokens)
        forward_time = time.time() - start_time
        print(f"前向传播总耗时: {forward_time:.4f} s, 平均单次耗时: {forward_time / args.loop_num * 1000:.2f} ms")

        # 重置显存统计，专门统计反向传播的峰值
        clean_gpu()
        start_time = time.time()
        for _ in range(args.loop_num):
            result = model(**tokens)
            loss = result.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        backward_time = time.time() - start_time
        pure_backward_time = backward_time - forward_time
        print(f"反向传播总耗时(含前向): {backward_time:.4f} s")
        print(
            f"纯反向传播耗时(扣除前向): {pure_backward_time:.4f} s, 平均单次耗时: {pure_backward_time / args.loop_num * 1000:.2f} ms")
        print_gpu_stats("训练模式运行结束")


