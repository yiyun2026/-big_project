"""一个可逐层阅读的 decoder-only Transformer，不调用预训练模型。"""

import torch
from torch import nn
from torch.nn import functional as F


class CausalAttention(nn.Module):
    """多头自注意力：位置 t 只能使用 0..t 的信息。"""

    def __init__(self, width, heads):
        """建立 Q/K/V 投影，头维度为 width / heads。"""
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        """由 SDPA 的 is_causal=True 强制下三角掩码。"""
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [item.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
                   for item in (q, k, v)]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.out(attended.transpose(1, 2).contiguous().view(batch, length, width))


class Block(nn.Module):
    """Pre-LN 残差块，使用 GELU 前馈网络。"""

    def __init__(self, config):
        """分别建立注意力与 FFN；教学项目省略 dropout。"""
        super().__init__()
        width = config["d_model"]
        self.norm1 = nn.LayerNorm(width)
        self.attention = CausalAttention(width, config["heads"])
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, config["ffn_dim"]), nn.GELU(),
                                 nn.Linear(config["ffn_dim"], width))

    def forward(self, x):
        """先注意力再前馈，每个子层使用独立残差。"""
        x = x + self.attention(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class TinyLM(nn.Module):
    """字符嵌入、可学习位置嵌入和绑定输出权重的微型语言模型。"""

    def __init__(self, config, vocab_size):
        """模型始终位于 CPU，所有浮点参数均为 float32。"""
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config["d_model"])
        self.position = nn.Embedding(config["context"], config["d_model"])
        self.blocks = nn.ModuleList([Block(config) for _ in range(config["layers"])])
        self.norm = nn.LayerNorm(config["d_model"])
        self.head = nn.Linear(config["d_model"], vocab_size, bias=False)
        self.apply(self._init_weights)
        # 同一 Parameter 共享存储，参数统计不重复计数。
        self.head.weight = self.embedding.weight
        self.to(device="cpu", dtype=torch.float32)

    @staticmethod
    def _init_weights(module):
        """小幅随机初始化，避免绑定 head 后初始 logit 过大。"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        """返回每个位置预测下一个 token 的 logits，不在此处做 shift。"""
        if ids.device.type != "cpu" or ids.ndim != 2:
            raise ValueError("输入必须是 CPU 上的 [batch, length] token ID")
        if not 1 <= ids.shape[1] <= self.config["context"]:
            raise ValueError("输入长度超过 context 或为零")
        positions = torch.arange(ids.shape[1], device="cpu")
        x = self.embedding(ids) + self.position(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def parameter_count(self):
        """返回实际唯一参数数量，避免根据假设词表估算。"""
        return sum(parameter.numel() for parameter in self.parameters())
