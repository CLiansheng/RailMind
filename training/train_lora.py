import json

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed
)

from peft import (
    LoraConfig,
    get_peft_model
)

from app.core.config import ROOT_DIR

from training.dataset import (
    SFTDataset,
    SFTDataCollator
)


# 基础模型路径
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# 微调数据目录
DATA_DIR = ROOT_DIR / "data" / "sft"

# 训练结果目录
OUTPUT_DIR = ROOT_DIR / "outputs" / "lora"

# 最终Adapter保存目录
ADAPTER_DIR = OUTPUT_DIR / "best_adapter"

# 最大训练序列长度
MAX_LENGTH = 1024

# 随机种子
SEED = 42


def train():

    # 固定随机种子
    set_seed(SEED)

    # 检查CUDA环境
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境无法使用CUDA")

    print("GPU:", torch.cuda.get_device_name(0))

    # 自动选择混合精度
    use_bf16 = torch.cuda.is_bf16_supported()

    dtype = (
        torch.bfloat16
        if use_bf16
        else torch.float16
    )

    print("训练精度:", dtype)

    # 加载本地Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    # 设置Padding Token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # 构建训练集
    train_dataset = SFTDataset(
        DATA_DIR / "train.jsonl",
        tokenizer,
        MAX_LENGTH
    )

    # 构建验证集
    val_dataset = SFTDataset(
        DATA_DIR / "validation.jsonl",
        tokenizer,
        MAX_LENGTH
    )

    # 检查第一条样本的监督内容
    sample = train_dataset[0]

    supervised_ids = [
        token_id
        for token_id in sample["labels"]
        if token_id != -100
    ]

    print("\n实际参与监督的答案：")
    print(tokenizer.decode(supervised_ids))

    # 初始化动态Padding模块
    collator = SFTDataCollator(tokenizer)

    # 加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        local_files_only=True
    )

    # 训练时关闭KV Cache
    model.config.use_cache = False

    # 定义LoRA配置
    lora_config = LoraConfig(

        r=8,
        lora_alpha=16,
        lora_dropout=0.05,

        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],

        bias="none",
        task_type="CAUSAL_LM"
    )

    # 自动冻结原始权重并注入LoRA
    model = get_peft_model(
        model,
        lora_config
    )

    # 查看实际可训练参数
    model.print_trainable_parameters()

    # 定义训练参数
    training_args = TrainingArguments(

        output_dir=str(OUTPUT_DIR),

        # 训练轮数
        num_train_epochs=3,

        # Batch Size
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,

        # 梯度累积
        gradient_accumulation_steps=8,

        # 优化器配置
        learning_rate=2e-4,
        weight_decay=0.01,
        optim="adamw_torch",

        # 学习率调度
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,

        # 梯度裁剪
        max_grad_norm=1.0,

        # 混合精度训练
        bf16=use_bf16,
        fp16=not use_bf16,

        # 梯度检查点，降低显存开销
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        # 日志配置
        logging_steps=1,
        logging_first_step=True,

        # 每轮训练后进行验证
        eval_strategy="epoch",

        # 每轮保存检查点
        save_strategy="epoch",
        save_total_limit=2,

        # 训练结束后恢复最佳模型
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # 验证阶段只计算Loss
        prediction_loss_only=True,

        # Windows环境配置
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],

        # 不使用第三方日志平台
        report_to="none",

        seed=SEED,
        data_seed=SEED
    )

    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator
    )

    # 重置显存峰值统计
    torch.cuda.reset_peak_memory_stats()

    # 正式开始训练
    train_result = trainer.train()

    # 获取最终验证结果
    eval_result = trainer.evaluate()

    # 保存最佳LoRA Adapter
    trainer.save_model(str(ADAPTER_DIR))

    # 保存对应Tokenizer
    tokenizer.save_pretrained(ADAPTER_DIR)

    # 获取PyTorch峰值显存
    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024 ** 3
    )

    # 保存完整训练记录
    summary = {
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_result,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "peak_memory_gib": peak_memory,
        "log_history": trainer.state.log_history
    }

    with open(
        OUTPUT_DIR / "training_log.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== LoRA训练完成 =====")
    print("验证结果:", eval_result)
    print(f"峰值显存：{peak_memory:.2f} GiB")
    print("模型保存路径:", ADAPTER_DIR)


if __name__ == "__main__":

    train()