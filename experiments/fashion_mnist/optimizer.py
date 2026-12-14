import torch


def build_optimizer(model, config):

    # SGD 优化器
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )

    # Adam 优化器
    elif config.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

    # AdamW 优化器
    elif config.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

    # 不支持的优化器
    else:
        raise ValueError(
            f"Unsupported optimizer: {config.optimizer}"
        )