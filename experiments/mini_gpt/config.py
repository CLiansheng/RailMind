from dataclasses import dataclass


@dataclass
class Config:

    # 数据配置
    block_size: int = 128
    stride: int = 64
    batch_size: int = 64

    # 模型配置
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1

    # 训练配置
    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    seed: int = 42