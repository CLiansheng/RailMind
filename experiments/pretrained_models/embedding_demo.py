import torch
from sentence_transformers import SentenceTransformer
from config import Config

config = Config()

# 加载预训练Embedding模型
model = SentenceTransformer(
    config.embedding_model,
    device=config.device
)

# 设置最大输入长度
model.max_seq_length = config.max_length

model.eval()

def encode_texts(texts, is_query=False):

    # 为检索问题添加指令前缀
    if is_query:
        texts = [
            "为这个句子生成表示以用于检索相关文章：" + text
            for text in texts
        ]

    # 批量生成归一化语义向量
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False
    )

    return embeddings

def search(query, documents, doc_embeddings, top_k=3):

    # 将用户问题转换为语义向量
    query_embedding = encode_texts(
        [query],
        is_query=True
    )

    # 通过矩阵乘法计算余弦相似度
    scores = (
        query_embedding @ doc_embeddings.T
    ).squeeze(0)

    # 获取相似度最高的K个文档
    values, indices = torch.topk(
        scores,
        k=min(top_k, len(documents))
    )

    results = []

    for score, index in zip(values, indices):

        results.append({
            "document": documents[index.item()],
            "score": score.item()
        })

    return results

if __name__ == "__main__":

    # 模拟铁路知识库
    documents = [
        "高速铁路列车采用再生制动和空气制动系统。",
        "高铁车站提供候车和检票服务。",
        "列车通过制动装置降低运行速度并安全停车。",
        "人工智能可以用于图像识别。"
    ]

    # 提前计算知识库向量
    doc_embeddings = encode_texts(documents)

    print("Document Embeddings:")
    print(doc_embeddings.shape)

    # 模拟用户提问
    query = "高铁列车是如何进行制动的？"

    results = search(
        query,
        documents,
        doc_embeddings,
        top_k=3
    )

    print("\nQuery:", query)
    print("\n===== Retrieval Results =====")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank {rank}")
        print("Document:", result["document"])
        print(f'Score: {result["score"]:.4f}')