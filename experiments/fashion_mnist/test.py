import argparse
import torch
import torch.nn as nn

from model import MLP
from data import get_dataloaders
from evaluate import evaluate


if __name__ == "__main__":

    # 获取模型权重路径
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    # 自动选择设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 加载检查点
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )

    # 获取模型配置
    config = checkpoint.get("config", {})

    # 恢复模型结构
    model = MLP(
        dropout=config.get("dropout", 0.0),
        normalization=config.get("normalization", "none")
    ).to(device)

    # 加载模型权重
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 加载测试集
    _, _, test_loader = get_dataloaders(
        batch_size=config.get("batch_size", 64),
        num_workers=config.get("num_workers", 0),
        seed=config.get("seed", 42)
    )

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 执行最终测试
    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    # 输出最终结果
    print(f"Best Epoch: {checkpoint['epoch']}")
    print(f"Best Val Acc: {checkpoint['val_acc']:.2%}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")