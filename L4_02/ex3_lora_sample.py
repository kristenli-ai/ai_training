import math
import torch
import torch.nn as nn
from typing import Optional

class LoRALinear(nn.Module):
    """
    手写 LoRA 线性层:
      y = x @ W^T + scale * ( (x @ A^T) @ B^T ) + bias
    其中:
      - W 冻结 (requires_grad=False)
      - A/B 为可训练低秩矩阵, 形状分别为 (r, in_features) 与 (out_features, r)
      - scale = lora_alpha / r
    支持:
      - lora_dropout: 训练时对输入做dropout
      - merge_weights()/unmerge_weights(): 合并/分离 LoRA 到 W (推理导出)
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        bias: bool = True,
        init_scale: float = 0.01,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scale = (lora_alpha / r) if r > 0 else 0.0
        self.merged = False  # 是否已将 LoRA 合并进 W

        factory_kwargs = {"device": device, "dtype": dtype}

        # 原始权重 W 与可选 bias —— 冻结 W
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory_kwargs), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        # Kaiming/ Xavier 等常用初始化之一
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # LoRA 低秩支路: 仅当 r > 0 时启用
        if r > 0:
            self.A = nn.Parameter(torch.empty(r, in_features, **factory_kwargs))
            self.B = nn.Parameter(torch.empty(out_features, r, **factory_kwargs))
            # 常见做法: A 小尺度随机, B 零初始(让初始等价于不插 LoRA)
            nn.init.uniform_(self.A, -init_scale, init_scale)
            nn.init.zeros_(self.B)

            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
        else:
            # r = 0 退化为普通 Linear (冻结)
            self.register_parameter("A", None)
            self.register_parameter("B", None)
            self.lora_dropout = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向:
          base = x @ W^T (+ bias)
          if r>0: update = scale * ((dropout(x) @ A^T) @ B^T)
          y = base + update
        """
        base = torch.nn.functional.linear(x, self.weight, self.bias)

        if self.r > 0 and not self.merged:
            x_d = self.lora_dropout(x)
            # x @ A^T -> [batch, r]
            lora_inter = torch.matmul(x_d, self.A.t())
            # (xA^T) @ B^T -> [batch, out_features]
            lora_update = torch.matmul(lora_inter, self.B.t())
            return base + self.scale * lora_update
        else:
            # 已合并或 r == 0
            return base

    @torch.no_grad()
    def merge_weights(self):
        """
        将 LoRA 等效增量合并进 W (推理友好)：
          W <- W + scale * (B @ A)
        调用后 self.merged = True，前向就不再走支路。
        """
        if self.r == 0 or self.merged:
            return
        # B @ A -> [out_features, in_features]
        delta = torch.matmul(self.B, self.A) * self.scale
        self.weight.add_(delta)
        self.merged = True

    @torch.no_grad()
    def unmerge_weights(self):
        """
        反合并（训练恢复）：
          W <- W - scale * (B @ A)
        """
        if self.r == 0 or not self.merged:
            return
        delta = torch.matmul(self.B, self.A) * self.scale
        self.weight.sub_(delta)
        self.merged = False


# ====================== 使用示例 ======================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 构建 LoRA 线性层
    layer = LoRALinear(in_features=768, out_features=768, r=8, lora_alpha=16, lora_dropout=0.05, bias=True).to(device)

    # 2) 仅 A、B 可训练，W 冻结
    trainable = {n: p.requires_grad for n, p in layer.named_parameters()}
    print("可训练参数:", [n for n, t in trainable.items() if t])  # 期望只包含 ['A','B','bias'(可选)]

    # 3) 前向测试
    x = torch.randn(4, 768, device=device)
    y = layer(x)
    print("输出形状:", y.shape)

    # 4) 合并/反合并示例
    layer.merge_weights()     # 将 LoRA 增量合并进 W, 适合推理导出
    y_merged = layer(x)
    layer.unmerge_weights()   # 恢复到训练态
    y_unmerged = layer(x)
    # 两次输出应数值接近
    print("merged 与 unmerged 最大误差:", (y_merged - y_unmerged).abs().max().item())
