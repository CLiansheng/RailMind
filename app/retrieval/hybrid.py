from app.retrieval.retriever import Retriever
from app.retrieval.bm25 import BM25Retriever


class HybridRetriever:

    def __init__(
        self,
        dense_retriever: Retriever,
        rrf_k: int = 60
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k必须大于0")

        # 稠密检索器
        self.dense_retriever = dense_retriever

        # 使用相同文档构建稀疏检索器
        self.sparse_retriever = BM25Retriever(
            dense_retriever.store.documents
        )

        # RRF平滑常数
        self.rrf_k = rrf_k

    def fuse(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int
    ) -> list[dict]:

        # 保存融合后的文档
        merged = {}

        # 遍历两种检索结果
        for name, results in [
            ("dense", dense_results),
            ("sparse", sparse_results)
        ]:

            for rank, doc in enumerate(
                results, start=1
            ):

                doc_id = doc["id"]

                # 第一次遇到该文档
                if doc_id not in merged:

                    merged[doc_id] = {
                        **doc,
                        "dense_score": None,
                        "sparse_score": None,
                        "dense_rank": None,
                        "sparse_rank": None,
                        "rrf_score": 0.0
                    }

                item = merged[doc_id]

                # 保存原始检索分数与排名
                item[f"{name}_score"] = doc["score"]
                item[f"{name}_rank"] = rank

                # 累加RRF分数
                item["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

        # 按融合分数降序排列
        results = sorted(
            merged.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        # 将score统一设置为融合分数
        for result in results:
            result["score"] = result["rrf_score"]

        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20
    ) -> list[dict]:

        # 检查输入参数
        if not query.strip():
            raise ValueError("查询不能为空")

        if top_k <= 0 or candidate_k < top_k:
            raise ValueError("检索数量设置不正确")

        # 执行稠密检索
        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=candidate_k
        )

        # 执行稀疏检索
        sparse_results = self.sparse_retriever.retrieve(
            query,
            top_k=candidate_k
        )

        # RRF结果融合
        return self.fuse(
            dense_results,
            sparse_results,
            top_k
        )