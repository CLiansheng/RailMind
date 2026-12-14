import numpy as np

from app.core.config import ROOT_DIR
from app.retrieval.retriever import Retriever


# 测试索引保存路径
INDEX_DIR = ROOT_DIR / "data" / "indexes" / "test"

# 模拟铁路知识库
DOCUMENTS = [
    {
        "text": "高速列车采用再生制动和空气制动系统。",
        "source": "列车制动技术",
        "page": 1
    },
    {
        "text": "动车组通过牵引电机反向发电实现减速。",
        "source": "动车组技术",
        "page": 2
    },
    {
        "text": "铁路车站负责列车运行计划与调度管理。",
        "source": "车站管理",
        "page": 3
    },
    {
        "text": "铁路信号系统用于保障列车运行安全。",
        "source": "铁路信号技术",
        "page": 4
    },
    {
        "text": "动车组牵引系统将电能转换为机械能。",
        "source": "列车牵引技术",
        "page": 5
    },
    {
        "text": "今天的天气晴朗，适合外出旅游。",
        "source": "普通文本",
        "page": 6
    }
]

def test_embedding(retriever):

    print("\n===== Embedding 测试 =====")

    texts = [doc["text"] for doc in DOCUMENTS]

    # 生成文档向量
    vectors = retriever.embedding.encode_documents(texts)

    # 生成查询向量
    query = retriever.embedding.encode_query(
        "高铁如何减速？"
    )

    print("文档向量形状:", vectors.shape)
    print("查询向量形状:", query.shape)
    print("向量数据类型:", vectors.dtype)

    # 验证向量形状与类型
    assert vectors.shape == (6, 512)
    assert query.shape == (1, 512)
    assert vectors.dtype == np.float32

    # 检查L2归一化
    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)

    print("Embedding测试：通过")

def test_build(retriever):

    print("\n===== 知识库构建测试 =====")

    # 添加所有文档
    retriever.add_documents(DOCUMENTS)

    print("向量数量:", retriever.store.size)
    print("文档数量:", len(retriever.store.documents))

    # 检查向量与文档数量
    assert retriever.store.size == len(DOCUMENTS)

    assert len(retriever.store.documents) == len(DOCUMENTS)

    print("知识库构建：通过")    

def test_retrieve(retriever):

    print("\n===== Top-K 检索测试 =====")

    question = "高铁如何减速？"

    # 检索前三条相关文档
    results = retriever.retrieve(
        question,
        top_k=3
    )

    print("查询:", question)

    for rank, result in enumerate(results, start=1):

        print(f"\n排名: {rank}")
        print("内容:", result["text"])
        print("来源:", result["source"])
        print("页码:", result["page"])
        print(f"相似度: {result['score']:.4f}")

    # 检查返回数量
    assert len(results) == 3

    # 检查相似度降序排列
    scores = [result["score"] for result in results]

    assert scores == sorted(scores, reverse=True)

    print("\nTop-K检索：通过")    

def test_filter(retriever):

    print("\n===== 相似度过滤测试 =====")

    # 不限制相似度
    all_results = retriever.retrieve(
        "高铁如何减速？",
        top_k=6
    )

    # 设置相似度阈值
    filtered_results = retriever.retrieve(
        "高铁如何减速？",
        top_k=6,
        min_score=0.6
    )

    print("过滤前:", len(all_results))
    print("过滤后:", len(filtered_results))

    # 检查过滤结果是否正确
    expected = [
        result for result in all_results
        if result["score"] >= 0.6
    ]

    assert [r["id"] for r in filtered_results] == [
        r["id"] for r in expected
    ]

    print("相似度过滤：通过")    

def test_persistence(retriever):

    print("\n===== 索引持久化测试 =====")

    question = "铁路车站如何调度？"

    # 保存前的检索结果
    before = retriever.retrieve(question, top_k=3)

    # 保存知识库
    retriever.save(INDEX_DIR)

    print("索引保存成功")

    # 重新加载，复用已有Embedding模型
    loaded = Retriever.load(
        INDEX_DIR,
        embedding=retriever.embedding
    )

    # 加载后的检索结果
    after = loaded.retrieve(question, top_k=3)

    # 检查向量数量
    assert loaded.store.size == retriever.store.size

    # 检查文档编号
    assert [r["id"] for r in before] == [
        r["id"] for r in after
    ]

    # 检查相似度
    assert np.allclose(
        [r["score"] for r in before],
        [r["score"] for r in after]
    )

    # 检查原始文档及元数据
    assert loaded.store.documents == retriever.store.documents

    print("索引重新加载：通过")
    print("保存前后检索结果一致：通过")    

def test_metrics(retriever):

    print("\n===== 检索效果评估 =====")

    # 查询与对应的相关文档ID
    cases = [
        ("高铁如何减速？", {0, 1}),
        ("车站如何安排列车运行？", {2}),
        ("铁路信号有什么作用？", {3}),
        ("牵引系统有什么功能？", {4})
    ]

    recalls = []
    reciprocal_ranks = []

    for query, relevant_ids in cases:

        results = retriever.retrieve(query, top_k=3)

        ids = [result["id"] for result in results]

        # 计算Recall@3
        recall = (
            len(set(ids) & relevant_ids)
            / len(relevant_ids)
        )

        # 计算倒数排名
        rr = 0.0

        for rank, doc_id in enumerate(ids, start=1):

            if doc_id in relevant_ids:
                rr = 1.0 / rank
                break

        recalls.append(recall)
        reciprocal_ranks.append(rr)

        print(f"\n查询: {query}")
        print("检索ID:", ids)
        print(f"Recall@3: {recall:.4f}")
        print(f"RR@3: {rr:.4f}")

    print(f"\n平均Recall@3: {np.mean(recalls):.4f}")
    print(f"MRR@3: {np.mean(reciprocal_ranks):.4f}")    

if __name__ == "__main__":

    # 初始化检索器
    retriever = Retriever()

    # 依次执行所有测试
    test_embedding(retriever)

    test_build(retriever)

    test_retrieve(retriever)

    test_filter(retriever)

    test_persistence(retriever)

    test_metrics(retriever)

    print("\n===== 全部测试执行完毕 =====")    