from config import Config
from train import run_experiment
from run_experiments import experiments, summarize_experiments


if __name__ == "__main__":

    # 最终组合实验配置
    config = Config(
        experiment_name="E8_combined",
        optimizer="adamw",
        learning_rate=0.001,
        weight_decay=0.01,
        normalization="bn",
        scheduler="cosine",
        dropout=0.0,
        patience=3,
        epochs=10
    )

    # 执行组合优化实验
    run_experiment(config)

    # 获取所有实验名称
    names = ["E0_baseline"]

    names.extend(
        exp.experiment_name for exp in experiments
    )

    names.append(config.experiment_name)

    # 汇总全部实验结果
    summarize_experiments(names)