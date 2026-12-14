import csv
import json

from time import perf_counter
from statistics import mean

from app.core.config import ROOT_DIR
from app.rag.pipeline import RAGPipeline


# 实验结果保存目录
OUTPUT_DIR = ROOT_DIR / "outputs" / "rag"

# 测试问题与预期来源
CASES = [
    (
        "铁路安全管理有哪些基本要求？",
        "铁路安全管理条例"
    ),
    (
        "铁路旅客办理退票有哪些规定？",
        "铁路旅客运输规程"
    ),
    (
        "铁路设备质量安全如何进行监督管理？",
        "铁路设备质量安全监督管理办法"
    ),
    (
        "铁路旅客运输安全检查有哪些规定？",
        "铁路旅客运输安全检查管理办法"
    ),
    (
        "铁路技术标准如何制定和管理？",
        "铁路技术标准管理办法"
    )
]

def retrieve(rag, query, experiment):

    # E0：纯稠密检索
    if experiment == "E0_dense":

        return rag.dense.retrieve(
            query,
            top_k=3
        )

    # E1：纯稀疏检索
    if experiment == "E1_sparse":

        return rag.hybrid.sparse_retriever.retrieve(
            query,
            top_k=3
        )

    # E2：混合检索与RRF
    if experiment == "E2_hybrid":

        return rag.hybrid.retrieve(
            query,
            top_k=3,
            candidate_k=20
        )

    # E3：混合检索与重排序
    if experiment == "E3_rerank":

        candidates = rag.hybrid.retrieve(
            query,
            top_k=10,
            candidate_k=20
        )

        return rag.reranker.rerank(
            query,
            candidates,
            top_k=3
        )

    raise ValueError("未知实验类型")

def evaluate(results, expected_source):

    # 查找预期来源首次出现的位置
    for rank, doc in enumerate(results, start=1):

        if expected_source in doc["source"]:

            return 1.0, 1.0 / rank

    return 0.0, 0.0

def test_ablation(rag):

    print("\n===== 检索消融实验 =====")

    experiments = [
        "E0_dense",
        "E1_sparse",
        "E2_hybrid",
        "E3_rerank"
    ]

    summary = []
    details = []

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for experiment in experiments:

        print(f"\n===== {experiment} =====")

        hits = []
        rrs = []
        latencies = []

        # 预热模型，不计入实验耗时
        retrieve(
            rag,
            "铁路运输管理",
            experiment
        )

        for query, expected_source in CASES:

            # 记录检索耗时
            start = perf_counter()

            results = retrieve(
                rag, query, experiment
            )

            latency = perf_counter() - start

            # 计算评价指标
            hit, rr = evaluate(
                results,
                expected_source
            )

            hits.append(hit)
            rrs.append(rr)
            latencies.append(latency)

            print("\n问题:", query)
            print("Hit@3:", hit)
            print("RR@3:", round(rr, 4))
            print(f"耗时: {latency:.4f}s")

            # 输出检索来源
            for rank, doc in enumerate(
                results, start=1
            ):

                print(
                    f"Top{rank}: "
                    f"{doc['source']} "
                    f"第{doc['page']}页"
                )

            # 保存完整检索结果
            details.append({
                "experiment": experiment,
                "query": query,
                "expected_source": expected_source,
                "hit": hit,
                "rr": rr,
                "latency": latency,
                "documents": results
            })

        # 汇总当前实验指标
        summary.append({
            "experiment": experiment,
            "source_hit_at_3": mean(hits),
            "source_mrr_at_3": mean(rrs),
            "avg_latency": mean(latencies)
        })

    # 保存实验汇总CSV
    with open(
        OUTPUT_DIR / "ablation_summary.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    # 保存完整检索记录
    with open(
        OUTPUT_DIR / "ablation_details.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            details,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== 实验汇总 =====")

    for result in summary:
        print(result)


def test_rag(rag):

    print("\n===== 完整RAG问答测试 =====")

    session_id = "rag_test"

    questions = [
        "铁路旅客运输安全检查有哪些规定？",
        "那旅客不配合检查怎么办？"
    ]

    records = []

    for question in questions:

        # 执行完整RAG流程
        result = rag.ask(
            question,
            session_id=session_id
        )

        print("\n用户问题:", question)

        print(
            "改写问题:",
            result["rewritten_query"]
        )

        print("\n模型回答:")
        print(result["answer"])

        print("\n参考资料:")

        # 输出传入模型的资料
        for doc in result["sources"]:

            print(
                f"[{doc['citation_id']}] "
                f"{doc['source']} "
                f"第{doc['page']}页"
            )

            print(doc["text"])

        print("\n实际引用:")

        # 输出回答中实际引用的资料
        for doc in result["cited_sources"]:

            print(
                f"[{doc['citation_id']}] "
                f"{doc['source']}"
            )

        print(
            "无效引用:",
            result["invalid_citations"]
        )

        print("输入Token:", result["input_tokens"])
        print("Token用量:", result["usage"])
        print("警告信息:", result["warnings"])

        print(
            f"总耗时: {result['latency']:.4f}s"
        )

        # 检查基础运行结果
        assert result["answer"].strip()
        assert result["input_tokens"] <= 2048

        records.append(result)

    # 保存完整问答记录
    with open(
        OUTPUT_DIR / "rag_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== RAG问答测试执行完毕 =====")        

if __name__ == "__main__":

    print("正在初始化RailMind...")

    # 所有模型和索引只初始化一次
    rag = RAGPipeline()

    try:

        # 执行四组检索对照实验
        test_ablation(rag)

        # 执行完整多轮RAG问答测试
        test_rag(rag)

        print("\n===== 全部实验执行完毕 =====")

    finally:

        # 释放HTTP客户端资源
        rag.close()