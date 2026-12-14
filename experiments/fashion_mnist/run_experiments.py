import pandas as pd
from pathlib import Path

from config import Config
from train import run_experiment


# 定义所有对照实验
experiments = [

    # SGD + Momentum
    Config(
        experiment_name="E1_sgd_momentum",
        optimizer="sgd",
        learning_rate=0.01,
        momentum=0.9
    ),

    # AdamW 对照组
    Config(
        experiment_name="E2_adamw",
        optimizer="adamw"
    ),

    # 权重衰减
    Config(
        experiment_name="E3_weight_decay",
        optimizer="adamw",
        weight_decay=0.01
    ),

    # 学习率调度
    Config(
        experiment_name="E4_scheduler",
        optimizer="adamw",
        scheduler="cosine"
    ),

    # Dropout 正则化
    Config(
        experiment_name="E5_dropout",
        optimizer="adamw",
        dropout=0.3
    ),

    # BatchNorm
    Config(
        experiment_name="E6_batchnorm",
        optimizer="adamw",
        normalization="bn"
    ),

    # LayerNorm
    Config(
        experiment_name="E7_layernorm",
        optimizer="adamw",
        normalization="ln"
    )
]

def summarize_experiments(names):

    results = []

    for name in names:

        # 读取对应实验的训练日志
        path = Path("runs") / name / "outputs/history.csv"
        df = pd.read_csv(path)

        # 获取验证准确率最高的一轮
        best = df.loc[df["val_acc"].idxmax()]

        # 汇总实验指标
        results.append({
            "experiment": name,
            "best_epoch": int(best["epoch"]),
            "train_loss": best["train_loss"],
            "val_loss": best["val_loss"],
            "train_acc": best["train_acc"],
            "val_acc": best["val_acc"],
            "acc_gap": best["train_acc"] - best["val_acc"]
        })

    # 按验证准确率降序排列
    summary = pd.DataFrame(results)
    summary = summary.sort_values(
        "val_acc", ascending=False
    )

    # 保存汇总结果
    summary.to_csv("runs/summary.csv", index=False)

    print(summary.to_string(index=False))

if __name__ == "__main__":

    completed = ["E0_baseline"]

    # 依次执行所有实验
    for config in experiments:

        print("\n" + "=" * 60)
        print(f"Running: {config.experiment_name}")
        print("=" * 60)

        run_dir = Path("runs") / config.experiment_name
        history_path = run_dir / "outputs/history.csv"
        checkpoint_path = run_dir / "checkpoints/best_model.pth"

        # 跳过已经完整训练的实验
        if (
            history_path.exists()
            and checkpoint_path.exists()
            and len(pd.read_csv(history_path)) == config.epochs
        ):
            print("Experiment already completed.")

        else:
            run_experiment(config)

        completed.append(config.experiment_name)

        # 每完成一组实验就更新汇总结果
        summarize_experiments(completed)