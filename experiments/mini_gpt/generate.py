import argparse
import torch

from pathlib import Path
from config import Config
from model import MiniGPT
from tokenizer import CharTokenizer

def sample_token(
    logits,
    temperature=0.8,
    top_k=30,
    top_p=0.9
):

    # 禁止生成未知字符
    logits = logits.clone()
    logits[:, 0] = float("-inf")

    # 贪心解码
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    # 温度缩放
    logits = logits / temperature

    # Top-K过滤
    if top_k > 0:

        k = min(top_k, logits.size(-1))

        values, _ = torch.topk(logits, k)

        logits = logits.masked_fill(
            logits < values[:, -1:],
            float("-inf")
        )

    # Top-P过滤
    if top_p < 1.0:

        # 按分数从高到低排序
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True, dim=-1
        )

        # 计算累计概率
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = probs.cumsum(dim=-1)

        # 标记超过阈值的位置
        remove = cumulative_probs > top_p

        # 保留首次达到阈值的Token
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False

        # 过滤候选
        sorted_logits = sorted_logits.masked_fill(
            remove, float("-inf")
        )

        # 还原原始Token顺序
        logits = logits.scatter(
            -1, sorted_indices, sorted_logits
        )

    # 计算最终概率并采样
    probs = torch.softmax(logits, dim=-1)

    return torch.multinomial(
        probs, num_samples=1
    )

@torch.inference_mode()
def generate(
    model,
    token_ids,
    max_new_tokens=300,
    temperature=0.8,
    top_k=30,
    top_p=0.9
):

    # 切换至推理模式
    model.eval()

    for _ in range(max_new_tokens):

        # 仅保留模型支持的上下文长度
        context = token_ids[:, -model.config.block_size:]

        # 前向传播
        logits = model(context)

        # 获取最后一个位置的预测结果
        logits = logits[:, -1, :]

        # 采样下一个Token
        next_token = sample_token(
            logits,
            temperature,
            top_k,
            top_p
        )

        # 将新Token拼接到已有序列
        token_ids = torch.cat(
            [token_ids, next_token],
            dim=1
        )

    return token_ids

if __name__ == "__main__":

    # 命令行参数
    parser = argparse.ArgumentParser()

    parser.add_argument("--prompt", type=str, default="ROMEO:")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # 检查生成参数
    if (
        not args.prompt
        or args.temperature < 0
        or args.top_k < 0
        or not 0 < args.top_p <= 1
        or args.max_new_tokens < 0
    ):
        parser.error("Invalid generation arguments")

    # 设置随机种子
    torch.manual_seed(args.seed)

    # 选择推理设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 加载最佳模型
    root = Path(__file__).resolve().parent

    checkpoint = torch.load(
        root / "checkpoints/best_model.pth",
        map_location=device,
        weights_only=True
    )

    # 恢复模型配置
    config = Config(**checkpoint["config"])

    # 恢复Tokenizer词表
    tokenizer = CharTokenizer(
        checkpoint["tokenizer_chars"]
    )

    # 恢复模型结构和参数
    model = MiniGPT(
        tokenizer.vocab_size, config
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 将输入文本转换为Token IDs
    token_ids = torch.tensor(
        [tokenizer.encode(args.prompt)],
        dtype=torch.long,
        device=device
    )

    # 执行文本生成
    output = generate(
        model,
        token_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p
    )

    # 将Token IDs还原为文本
    text = tokenizer.decode(output[0].tolist())

    print("\nGenerated Text:\n")
    print(text)
