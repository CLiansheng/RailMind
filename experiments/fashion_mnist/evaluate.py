import torch
from tqdm import tqdm


def evaluate(model, loader, criterion, device):

    # 切换到评估模式
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # 关闭梯度计算
    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Evaluating"):

            # 将数据移动到指定设备
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 前向传播
            outputs = model(images)

            # 计算损失
            loss = criterion(outputs, labels)

            # 获取预测类别
            predictions = outputs.argmax(dim=1)

            # 统计评估指标
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    # 计算平均损失与准确率
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy