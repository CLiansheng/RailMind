import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_dataloaders(batch_size=64, num_workers=0, seed=42):

    # 图像预处理
    transform = transforms.ToTensor()

    # 加载原始训练集
    train_dataset = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    # 加载测试集
    test_dataset = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # 划分训练集和验证集
    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        train_dataset,
        [54000, 6000],
        generator=generator
    )

    # DataLoader 公共配置
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available()
    }

    # 构建数据加载器
    train_loader = DataLoader(
        train_dataset, shuffle=True, **kwargs
    )

    val_loader = DataLoader(
        val_dataset, shuffle=False, **kwargs
    )

    test_loader = DataLoader(
        test_dataset, shuffle=False, **kwargs
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":

    # 测试数据加载函数
    train_loader, val_loader, test_loader = get_dataloaders()

    images, labels = next(iter(train_loader))

    print(images.shape)
    print(labels.shape)