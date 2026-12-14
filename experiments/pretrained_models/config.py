import torch
from dataclasses import dataclass


@dataclass
class Config:

    # 预训练模型名称
    bert_model: str = "google-bert/bert-base-chinese"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # 自动选择计算设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 文本处理配置
    max_length: int = 512

    # 大模型生成配置
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9