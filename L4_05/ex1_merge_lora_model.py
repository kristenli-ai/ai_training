# -*- coding: utf-8 -*-
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def merge_lora_and_base(base_model_path, lora_model_path, save_path):
    """
    合并 LoRA 权重到基座模型，并保存成完整模型
    :param base_model_path: 基座模型路径（如 Qwen1.5-1.8B）
    :param lora_model_path: LoRA 适配器路径
    :param save_path: 合并后模型保存目录
    """
    print("🔹 加载基座模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    print("🔹 加载 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, lora_model_path)

    print("🔹 合并 LoRA 到基座模型...")
    model = model.merge_and_unload()  # 把 LoRA 权重合并到原始权重，并卸载 LoRA 结构

    print("🔹 保存合并后的模型...")
    model.save_pretrained(save_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(save_path)

    print(f"✅ 模型已保存到: {save_path}")


if __name__ == "__main__":
    base_model_path = "../models/Qwen1.5-1.8B-Chat"   # 基座模型路径
    lora_model_path = "./lora-adapter"                # LoRA 适配器路径
    save_path = "./qwen-merged-model"                 # 输出目录

    merge_lora_and_base(base_model_path, lora_model_path, save_path)
