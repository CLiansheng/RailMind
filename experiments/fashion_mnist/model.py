import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self, dropout=0.0, normalization="none"):
        super().__init__()

        # 构建完整网络
        self.network = nn.Sequential(
            nn.Flatten(),

            *self.build_block(784, 256, dropout, normalization),

            *self.build_block(256, 128, dropout, normalization),

            nn.Linear(128, 10)
        )

    @staticmethod
    def build_block(in_dim, out_dim, dropout, normalization):

        # 全连接层
        layers = [nn.Linear(in_dim, out_dim)]

        # 根据配置选择归一化方式
        if normalization == "bn":
            layers.append(nn.BatchNorm1d(out_dim))

        elif normalization == "ln":
            layers.append(nn.LayerNorm(out_dim))

        elif normalization != "none":
            raise ValueError(
                f"Unsupported normalization: {normalization}"
            )

        # 添加激活函数'
        layers.append(nn.ReLU())

        # 根据配置添加 Dropout
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        return layers

    def forward(self, x):

        # 前向传播
        return self.network(x)