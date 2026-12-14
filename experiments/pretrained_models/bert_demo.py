import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from config import Config

config = Config()

# 加载预训练分词器
tokenizer = AutoTokenizer.from_pretrained(
    config.bert_model
)

# 加载带有MLM预测头的BERT
model = AutoModelForMaskedLM.from_pretrained(
    config.bert_model
).to(config.device)

# 切换至推理模式
model.eval()

def tokenize_text(texts):

    # 批量分词并转换成张量
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=config.max_length,
        return_tensors="pt"
    )

    # 移动至指定设备
    return inputs.to(config.device)

@torch.inference_mode()
def extract_features(texts):

    # 文本分词
    inputs = tokenize_text(texts)

    # 仅调用BERT主体
    outputs = model.base_model(**inputs)

    # 获取所有Token的特征
    features = outputs.last_hidden_state

    # CLS Pooling
    cls_features = features[:, 0, :]

    # Mean Pooling，排除Padding
    mask = inputs["attention_mask"].unsqueeze(-1)

    mean_features = (
        (features * mask).sum(dim=1)
        / mask.sum(dim=1).clamp(min=1)
    )

    return features, cls_features, mean_features    

@torch.inference_mode()
def predict_mask(text, top_k=5):

    # 文本分词
    inputs = tokenize_text(text)

    # 找到MASK的位置
    mask_positions = (
        inputs["input_ids"][0]
        == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[0]

    # 本实验只预测一个MASK
    if mask_positions.numel() != 1:
        raise ValueError("文本必须包含一个[MASK]")

    # 获取词表预测分数
    outputs = model(**inputs)

    # 提取MASK位置的Logits
    logits = outputs.logits[0, mask_positions[0]]

    # 转换为概率
    probs = torch.softmax(logits, dim=-1)

    # 获取概率最高的K个Token
    scores, token_ids = torch.topk(probs, top_k)

    results = []

    for score, token_id in zip(scores, token_ids):

        # 将Token ID转换为文本
        token = tokenizer.decode([token_id.item()])

        results.append({
            "token": token,
            "probability": score.item()
        })

    return results

if __name__ == "__main__":

    texts = [
        "我喜欢人工智能",
        "高铁是一种交通工具"
    ]

    # 实验一：查看分词结果
    inputs = tokenize_text(texts)

    print("\n===== Tokenizer =====")

    print("Tokens:")
    print(tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0].tolist()
    ))

    print("Input IDs:")
    print(inputs["input_ids"])

    print("Attention Mask:")
    print(inputs["attention_mask"])

    # 实验二：文本特征提取
    features, cls_features, mean_features = (
        extract_features(texts)
    )

    print("\n===== BERT Features =====")

    print("Token Features:", features.shape)
    print("CLS Features:", cls_features.shape)
    print("Mean Features:", mean_features.shape)

    # 实验三：MLM预测
    print("\n===== Mask Prediction =====")

    text = "中国的首都是[MASK]京。"

    print("Input:", text)

    for result in predict_mask(text):

        print(
            result["token"],
            f'{result["probability"]:.4f}'
        )
