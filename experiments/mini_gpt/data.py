import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer


class TextDataset(Dataset):

    def __init__(self, token_ids, block_size, stride=64):

        # 保存完整的 Token 序列
        self.data = torch.tensor(
            token_ids, dtype=torch.long
        )

        # 序列长度与滑动步长
        self.block_size = block_size
        self.stride = stride

    def __len__(self):

        # 计算能够构建的完整样本数量
        return max(
            0,
            (len(self.data) - self.block_size - 1)
            // self.stride + 1
        )

    def __getitem__(self, index):

        # 计算窗口起始位置
        start = index * self.stride
        end = start + self.block_size

        # 构建输入序列
        x = self.data[start:end]

        # 构建错位标签
        y = self.data[start + 1:end + 1]

        return x, y

def get_dataloaders(
    block_size=128,
    batch_size=64,
    stride=64,
    seed=42
):

    # 读取原始文本
    path = Path(__file__).resolve().parent / "data/input.txt"
    text = path.read_text(encoding="utf-8")

    # 按顺序划分训练集和验证集
    split = int(len(text) * 0.9)

    train_text = text[:split]
    val_text = text[split:]

    # 仅使用训练文本构建词表
    tokenizer = CharTokenizer(train_text)

    # 将文本转换为 Token ID
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    # 构建数据集
    train_dataset = TextDataset(
        train_ids, block_size, stride
    )

    val_dataset = TextDataset(
        val_ids, block_size, stride
    )

    # 固定训练集打乱顺序的随机种子
    generator = torch.Generator().manual_seed(seed)

    # 构建训练加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    # 构建验证加载器
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, tokenizer    