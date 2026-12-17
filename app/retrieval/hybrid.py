from app.retrieval.retriever import Retriever
from app.retrieval.bm25 import BM25Retriever


class HybridRetriever:

    # 混合召回：对同一问题分别执行稠密检索和 BM25，再按 RRF 排名分数融合。
    # 不生成回答、不调用重排序模型；本文件只处理片段字典与排名，无模型张量。
    def __init__(
        self,
        dense_retriever: Retriever,
        rrf_k: int = 60
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k必须大于0")

        # 稠密检索器
        self.dense_retriever = dense_retriever

        # 共用同一片段列表及顺序，使两路返回的 id 指向同一个 chunk。
        # BM25 在此初始化统计；之后若追加/修改知识库，需重新构建相应统计以保持一致。
        self.sparse_retriever = BM25Retriever(
            dense_retriever.store.documents
        )

        # RRF 平滑常数，不是返回数量；越大，各名次贡献的相对差距越小。
        self.rrf_k = rrf_k

    def fuse(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int
    ) -> list[dict]:

        # 输入两路已按相关性排序的结果；输出至多 top_k 个去重后的片段。
        # RRF(d) = sum(1 / (rrf_k + rank_r(d)))，只累计片段实际出现的检索列表。
        # 两路等权融合，使用排名而不是直接相加数值尺度不同的原始分数。
        # merged 以位置编号 id 去重，不按文本相似度去重，也不拼接片段正文。
        merged = {}

        # 遍历两种检索结果
        for name, results in [
            ("dense", dense_results),
            ("sparse", sparse_results)
        ]:

            # 每一路独立从第 1 名计数；不是把两路列表连起来后统一编号。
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

                # item 指向 merged 中的同一个字典，下面修改会保留在融合结果中。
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

        # 此后 score 表示 RRF 分数，不再是余弦或 BM25 分数；原分数仍保留在独立字段。
        for result in results:
            result["score"] = result["rrf_score"]

        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20
    ) -> list[dict]:

        # candidate_k：每一路最多召回多少条；top_k：融合后最多输出多少条。
        # 两路并集最多 2*candidate_k 条（重复、空结果或文档不足会减少），再截取 top_k。
        # 检查输入参数
        if not query.strip():
            raise ValueError("查询不能为空")

        if top_k <= 0 or candidate_k < top_k:
            raise ValueError("检索数量设置不正确")

        # 两路使用同一个 query，独立检索各自的完整语料；代码按顺序调用，并非并发。
        # 稠密分支先编码问题，再通过 FAISS 找候选。
        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=candidate_k
        )

        # BM25 分支对问题分词并打分，不是只在前面稠密分支的候选中检索。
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
