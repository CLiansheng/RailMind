from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def save_history(history, output_dir="outputs"):

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 将训练记录转换为表格
    df = pd.DataFrame(history)

    # 保存为 CSV 文件
    df.to_csv(
        output_dir / "history.csv",
        index=False
    )

def plot_history(history, output_dir="outputs"):

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(history)

    # 创建两个子图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 绘制 Loss 曲线
    axes[0].plot(df["epoch"], df["train_loss"],
                 label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"],
                 label="Val Loss")

    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # 绘制 Accuracy 曲线
    axes[1].plot(df["epoch"], df["train_acc"],
                 label="Train Accuracy")
    axes[1].plot(df["epoch"], df["val_acc"],
                 label="Val Accuracy")

    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    # 调整布局并保存图片
    plt.tight_layout()
    fig.savefig(output_dir / "curves.png", dpi=300)

    # 释放绘图资源
    plt.close(fig)