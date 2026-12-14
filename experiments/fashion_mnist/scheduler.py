import torch


def build_scheduler(optimizer, config):

    # 不使用学习率调度
    if config.scheduler == "none":
        return None

    # 阶梯式学习率衰减
    elif config.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=3,
            gamma=0.5
        )

    # 余弦退火
    elif config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=1e-6
        )

    # 验证损失停滞时降低学习率
    elif config.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )

    else:
        raise ValueError(
            f"Unsupported scheduler: {config.scheduler}"
        )