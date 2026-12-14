from dataclasses import dataclass


@dataclass
class Config:

    # 实验配置
    experiment_name: str = "E0_baseline"
    seed: int = 42

    # 训练超参数
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 0.001
    num_workers: int = 0

    # 优化器配置
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0

    # 模型配置
    dropout: float = 0.0
    normalization: str = "none"

    # 学习率调度
    scheduler: str = "none"

    # 早停配置，0表示关闭
    patience: int = 0