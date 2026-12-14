import torch
import torch.nn as nn

from config import Config


class MiniGPT(nn.Module):

    def __init__(self, vocab_size, config: Config):
        super().__init__()

        self.config = config

        # Token 嵌入层
        self.token_embedding = nn.Embedding(
            vocab_size, config.d_model
        )

        # 可学习的位置嵌入层
        self.position_embedding = nn.Embedding(
            config.block_size, config.d_model
        )

        self.dropout = nn.Dropout(config.dropout)

        # 定义单个 Transformer Block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        # 堆叠多个 Transformer Block
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False
        )

        # 将特征映射到词表空间
        self.lm_head = nn.Linear(
            config.d_model, vocab_size
        )

        # 构建因果注意力掩码
        mask = torch.triu(
            torch.ones(
                config.block_size,
                config.block_size,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # 注册为非训练缓冲区
        self.register_buffer(
            "causal_mask", mask, persistent=False
        )

        # 独立初始化各层参数
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):

        # 初始化线性层和嵌入层
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # 初始化注意力的 QKV 投影参数
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(
                module.in_proj_weight, mean=0.0, std=0.02
            )

            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

    def forward(self, token_ids):

        # 获取 Batch 大小和序列长度
        B, L = token_ids.shape

        if L > self.config.block_size:
            raise ValueError("Sequence is too long")

        # 构建位置索引
        positions = torch.arange(
            L, device=token_ids.device
        )

        # Token 特征与位置特征相加
        x = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )

        x = self.dropout(x)

        # 截取当前序列对应的掩码
        mask = self.causal_mask[:L, :L]

        # 执行 Transformer 计算
        x = self.transformer(x, mask=mask)

        # 预测下一个 Token
        logits = self.lm_head(x)

        return logits