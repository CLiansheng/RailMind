import json

import torch
from torch.utils.data import Dataset


class SFTDataset(Dataset):

    def __init__(
        self,
        file_path,
        tokenizer,
        max_length=1024
    ):

        self.samples = []
        skipped = 0

        # 逐行读取JSONL数据
        with open(file_path, "r", encoding="utf-8") as f:

            for line in f:

                if not line.strip():
                    continue

                record = json.loads(line)
                messages = record["messages"]

                # 编码训练样本
                sample = self.encode_sample(
                    messages,
                    tokenizer,
                    max_length
                )

                if sample is None:
                    skipped += 1
                    continue

                self.samples.append(sample)

        print(f"数据文件：{file_path}")
        print(f"有效样本：{len(self.samples)}")
        print(f"超长样本：{skipped}")

        if not self.samples:
            raise ValueError("没有有效训练样本")

    @staticmethod
    def encode_sample(
        messages,
        tokenizer,
        max_length
    ):

        # 检查最后一条消息是否为标准答案
        if messages[-1]["role"] != "assistant":
            raise ValueError("最后一条消息必须是assistant")

        # 仅构建提示词部分
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        # 构建包含标准答案的完整文本
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        # 分别进行Token编码
        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False
        )["input_ids"]

        input_ids = tokenizer(
            full_text,
            add_special_tokens=False
        )["input_ids"]

        prompt_length = len(prompt_ids)

        # 检查回答起始位置是否正确
        if input_ids[:prompt_length] != prompt_ids:
            raise ValueError("Prompt与完整序列不匹配")

        # 保留答案结束标记，去除模板末尾换行
        answer_ids = input_ids[prompt_length:]

        eos_id = tokenizer.eos_token_id

        if eos_id not in answer_ids:
            raise ValueError("标准答案缺少EOS")

        eos_position = answer_ids.index(eos_id)

        input_ids = input_ids[
            :prompt_length + eos_position + 1
        ]

        # 跳过超长样本，避免截断标准答案
        if len(input_ids) > max_length:
            return None

        # Prompt部分不计算Loss
        labels = (
            [-100] * prompt_length
            + input_ids[prompt_length:]
        )

        # 所有真实Token均参与注意力计算
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class SFTDataCollator:

    def __init__(self, tokenizer):

        # 保存Padding对应的Token ID
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):

        # 获取当前Batch的最大长度
        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": []
        }

        for item in features:

            pad_length = (
                max_length - len(item["input_ids"])
            )

            # 填充输入Token
            batch["input_ids"].append(
                item["input_ids"]
                + [self.pad_token_id] * pad_length
            )

            # 屏蔽Padding位置
            batch["attention_mask"].append(
                item["attention_mask"]
                + [0] * pad_length
            )

            # Padding位置不计算Loss
            batch["labels"].append(
                item["labels"]
                + [-100] * pad_length
            )

        # 转换为PyTorch张量
        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in batch.items()
        }