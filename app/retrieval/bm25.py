import jieba
import numpy as np

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, documents: list[dict]):

        # 保存原始文档
        self.documents = documents

        # 对所有文档进行中文分词
        self.corpus = [
            self.tokenize(doc["text"])
            for doc in documents
        ]

        # 构建BM25索引
        self.index = (
            BM25Okapi(self.corpus)
            if any(self.corpus)
            else None
        )

    @staticmethod
    def tokenize(text: str) -> list[str]:

        # 中文分词并过滤标点、空白字符
        return [
            word.strip().lower()
            for word in jieba.lcut(text)
            if any(ch.isalnum() for ch in word)
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        # 检查检索数量
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 对用户问题进行分词
        tokens = self.tokenize(query)

        if self.index is None or not tokens:
            return []

        # 计算查询与所有文档的BM25分数
        scores = self.index.get_scores(tokens)

        # 按分数从高到低排序
        indices = np.argsort(-scores)

        results = []
        query_words = set(tokens)

        for idx in indices:

            idx = int(idx)

            # 跳过没有共同关键词的文档
            if not query_words.intersection(
                self.corpus[idx]
            ):
                continue

            # 获取原始文档及相关性分数
            results.append({
                **self.documents[idx],
                "id": idx,
                "score": float(scores[idx])
            })

            # 达到检索数量后停止
            if len(results) >= top_k:
                break

        return results