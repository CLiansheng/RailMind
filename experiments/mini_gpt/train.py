import math
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from dataclasses import asdict
from tqdm import tqdm

from config import Config
from data import get_dataloaders
from model import MiniGPT


def build_scheduler(optimizer, total_steps):

    # 前5%的步数用于预热
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_lambda(step):

        # Warmup阶段
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        # 计算余弦衰减进度
        progress = (
            (step - warmup_steps)
            / max(1, total_steps - warmup_steps - 1)
        )

        progress = min(progress, 1.0)

        # Cosine阶段，最低为原学习率的10%
        return 0.1 + 0.9 * (
            1 + math.cos(math.pi * progress)
        ) / 2

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda
    )

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scheduler=None
):

    # 根据是否传入优化器判断训练模式
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_tokens = 0

    desc = "Training" if training else "Evaluating"

    for x, y in tqdm(loader, desc=desc):

        # 将数据移动到GPU
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        # 仅在训练模式下记录梯度
        with torch.set_grad_enabled(training):

            # 前向传播
            logits = model(x)

            # 计算Token级交叉熵
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

            if training:

                # 反向传播
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )

                # 更新模型参数
                optimizer.step()

                # 更新学习率
                if scheduler is not None:
                    scheduler.step()

        # 按Token数量统计损失
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    # 计算平均损失与困惑度
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return avg_loss, perplexity

if __name__ == "__main__":

    # 加载配置
    config = Config()

    # 设置随机种子
    torch.manual_seed(config.seed)

    # 自动选择设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # 加载文本数据
    train_loader, val_loader, tokenizer = get_dataloaders(
        block_size=config.block_size,
        batch_size=config.batch_size,
        stride=config.stride,
        seed=config.seed
    )

    # 构建语言模型
    model = MiniGPT(
        tokenizer.vocab_size, config
    ).to(device)

    # 统计模型参数量
    params = sum(p.numel() for p in model.parameters())

    print("Vocab size:", tokenizer.vocab_size)
    print("Parameters:", params)

    # 定义交叉熵损失
    criterion = nn.CrossEntropyLoss()

    # 定义AdamW优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # 计算总训练步数
    total_steps = len(train_loader) * config.epochs

    # 创建学习率调度器
    scheduler = build_scheduler(
        optimizer, total_steps
    )

    # 创建输出目录
    root = Path(__file__).resolve().parent

    checkpoint_dir = root / "checkpoints"
    output_dir = root / "outputs"

    checkpoint_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # 初始化实验记录
    best_loss = float("inf")
    history = []

    for epoch in range(config.epochs):

        # 训练模型
        train_loss, train_ppl = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scheduler
        )

        # 验证模型
        val_loss, val_ppl = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        # 输出训练指标
        print(f"\nEpoch [{epoch + 1}/{config.epochs}]")

        print(
            f"Train Loss: {train_loss:.4f} "
            f"PPL: {train_ppl:.2f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} "
            f"PPL: {val_ppl:.2f}"
        )

        # 记录实验结果
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "next_lr": optimizer.param_groups[0]["lr"]
        })

        # 保存CSV日志
        pd.DataFrame(history).to_csv(
            output_dir / "history.csv",
            index=False
        )

        # 保存验证损失最低的模型
        if val_loss < best_loss:

            best_loss = val_loss

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": asdict(config),
                "vocab_size": tokenizer.vocab_size,
                "tokenizer_chars": tokenizer.chars[1:],
                "val_loss": val_loss,
                "val_ppl": val_ppl
            }

            torch.save(
                checkpoint,
                checkpoint_dir / "best_model.pth"
            )

            print("Best model saved!")

    print("\nTraining completed!")    