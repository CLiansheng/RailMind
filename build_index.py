from collections import Counter

from app.core.config import ROOT_DIR
from app.ingestion.loader import DocumentLoader
from app.ingestion.cleaner import DocumentCleaner
from app.ingestion.splitter import DocumentSplitter
from app.retrieval.retriever import Retriever


# 原始文档目录
DOCUMENT_DIR = ROOT_DIR / "data" / "documents"

# 正式知识库保存目录
INDEX_DIR = ROOT_DIR / "data" / "indexes" / "railway"


def check_token_lengths(chunks, retriever):

    # 输入：非空的文本片段列表和已初始化的检索器；无返回值，超长时抛出异常。
    # 复用实际生成向量的 BGE 分词器和长度上限，避免检查口径与入库模型不一致。
    tokenizer = retriever.embedding.model.tokenizer

    max_length = retriever.embedding.model.max_seq_length

    lengths = []

    for chunk in chunks:

        # 包含特殊 Token 且禁止截断，才能发现原本会被模型截掉的内容。
        # input_ids 是一条片段的 Token ID 序列，长度为该片段的实际 Token 数。
        inputs = tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )

        length = len(inputs["input_ids"])
        lengths.append(length)

        # 防止Embedding丢失部分文本
        if length > max_length:
            raise ValueError(
                f"Chunk超过模型长度限制："
                f"{chunk['chunk_id']}，"
                f"Token数量：{length}"
            )

    print("最大Token长度:", max(lengths))
    print("平均Token长度:", round(
        sum(lengths) / len(lengths), 2
    ))

    print("Token长度检查：通过")


def build_index():

    # 离线建库入口：PDF 页面 -> 清洗页面 -> 文本片段 -> 向量与元数据索引。
    # 返回已建好的 Retriever，供下方示例检索使用。
    # 初始化各个模块
    loader = DocumentLoader()
    cleaner = DocumentCleaner()

    # 350 和 50 的单位是字符而非 Token；重叠用于缓解切分边界的信息丢失。
    splitter = DocumentSplitter(
        chunk_size=350,
        chunk_overlap=50
    )

    # 1. 读取PDF文档
    print("\n===== 加载文档 =====")

    # 每个元素对应一个有效页面，包含 text、source、page 等元数据。
    documents = loader.load_directory(DOCUMENT_DIR)

    print("有效页面数量:", len(documents))

    # 2. 清洗文档
    print("\n===== 文档清洗 =====")

    documents = cleaner.clean_documents(documents)

    print("清洗后页面数量:", len(documents))

    # 3. 文档切分
    print("\n===== 文档切分 =====")

    # 每个片段继承页面元数据，并获得页内序号与 chunk_id，便于检索和追溯。
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("没有可入库的文本片段")

    print("Chunk总数量:", len(chunks))

    # 统计每份文件产生的Chunk数量
    counts = Counter(
        chunk["source"] for chunk in chunks
    )

    for source, count in counts.items():
        print(f"{source}: {count}个Chunk")

    # 查看第一个文本片段
    print("\nChunk示例:")
    print(chunks[0])

    # 4. 初始化检索器
    print("\n===== 初始化Embedding模型 =====")

    # 默认创建 BGE 文本向量模型和与其输出维度匹配的 FAISS 向量存储。
    retriever = Retriever()

    # 5. 检查Token长度
    print("\n===== Token长度检查 =====")

    check_token_lengths(chunks, retriever)

    # 6. 构建向量知识库
    print("\n===== 构建FAISS索引 =====")

    # N 个片段编码为形状 [N, D] 的向量；D 由实际 Embedding 模型决定。
    # 向量与原始片段按顺序一起存储，以便检索结果还原文本及来源。
    retriever.add_documents(chunks)

    print("向量数量:", retriever.store.size)

    # 检查向量和文档数量是否一致
    assert retriever.store.size == len(chunks)

    # 7. 保存知识库
    retriever.save(INDEX_DIR)

    print("知识库保存位置:", INDEX_DIR)
    print("\n===== 知识库构建完成 =====")

    return retriever


def test_retrieval(retriever):

    # 输入：已构建的检索器；打印一条固定查询的前 3 个稠密检索结果，不返回结果。
    # 这是建库后的示例检查，不包含在线链路的 BM25、融合与重排序。
    print("\n===== 真实知识库检索测试 =====")

    question = "铁路旅客运输安全检查有哪些规定？"

    results = retriever.retrieve(
        question,
        top_k=3
    )

    print("用户问题:", question)

    for rank, result in enumerate(results, start=1):

        print(f"\n排名: {rank}")
        print("来源:", result["source"])
        print("页码:", result["page"])
        print(f"相似度: {result['score']:.4f}")
        print("内容:", result["text"])


if __name__ == "__main__":

    # 构建真实知识库
    retriever = build_index()

    # 验证实际检索效果
    test_retrieval(retriever)
