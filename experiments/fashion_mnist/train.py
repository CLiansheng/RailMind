import torch
import torch.nn as nn
from tqdm import tqdm
from data import get_dataloaders
from model import MLP
from evaluate import evaluate
from pathlib import Path
from utils import save_history, plot_history
from config import Config
from dataclasses import asdict
import json
from optimizer import build_optimizer
from scheduler import build_scheduler

# 自动选择训练设备
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

def train_one_epoch(model, loader, criterion, optimizer, device):

    # 切换到训练模式
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # 遍历所有批次
    for images, labels in tqdm(loader, desc="Training"):

        # 将数据移动到训练设备
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 清空历史梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新模型参数
        optimizer.step()

        # 统计损失
        total_loss += loss.item() * labels.size(0)

        # 获取预测类别
        predictions = outputs.argmax(dim=1)

        # 统计正确数量和样本总数
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

    # 计算整轮平均损失和准确率
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy

def run_experiment(config):

    # 设置随机种子
    torch.manual_seed(config.seed)

    # 获取训练超参数
    batch_size = config.batch_size
    epochs = config.epochs
    learning_rate = config.learning_rate

    # 根据配置加载数据
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed
    )

    # 根据配置构建模型
    model = MLP(
        dropout=config.dropout,
        normalization=config.normalization
    ).to(device)

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 根据配置创建优化器
    optimizer = build_optimizer(model, config)
    # 创建学习率调度器
    scheduler = build_scheduler(optimizer, config)
    print("Optimizer:", type(optimizer).__name__)
    # 创建独立实验目录
    run_dir = Path("runs") / config.experiment_name
    # 防止重复实验覆盖已有结果
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = run_dir / "checkpoints"
    output_dir = run_dir / "outputs"

    # 创建目录
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    # 保存当前实验的全部配置
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            asdict(config),
            f,
            indent=4,
            ensure_ascii=False
        )
    # 保存每轮训练记录
    history = []
    # 记录最佳验证准确率
    best_acc = -1.0
    # 记录连续未改善的轮数
    counter = 0
    # 多轮训练
    for epoch in range(epochs):

        # 获取当前轮实际使用的学习率
        current_lr = optimizer.param_groups[0]["lr"]

        # 训练
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # 验证
        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        # 输出当前训练指标
        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print(f"Learning Rate: {current_lr:.8f}")

        print(
            f"Train Loss: {train_loss:.4f} "
            f"Accuracy: {train_acc:.2%}"
        )

        print(
            f"Val Loss: {val_loss:.4f} "
            f"Accuracy: {val_acc:.2%}"
        )

        # 记录实验日志
        history.append({
            "epoch": epoch + 1,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

        save_history(history, output_dir)

        # 调整下一轮的学习率
        if scheduler is not None:

            if config.scheduler == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # 判断模型是否取得改善
        if val_acc > best_acc:

            best_acc = val_acc
            counter = 0

            # 保存完整检查点
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": (
                    scheduler.state_dict()
                    if scheduler is not None
                    else None
                ),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "config": asdict(config)
            }

            torch.save(
                checkpoint,
                checkpoint_dir / "best_model.pth"
            )

            print(f"Best model saved: {best_acc:.2%}")

        else:
            # 验证准确率未改善
            counter += 1

        # 判断是否触发早停
        if config.patience > 0 and counter >= config.patience:

            print(f"Early stopping at epoch {epoch + 1}")

            break
    # 绘制完整实验曲线
    plot_history(history, output_dir=output_dir)

    print("Training completed!")
    print(f"Results saved to {output_dir}")