import jieba
import numpy as np

from rank_bm25 import BM25Okapi


class BM25Retriever:

    # 基于分词后词项匹配的检索器；不调用 BGE、不使用 FAISS，也不生成稠密向量。
    def __init__(self, documents: list[dict]):

        # 输入 N 个 chunk 字典；保存列表引用（不是副本），使用期间应保持内容与顺序稳定。
        # HybridRetriever 传入稠密检索使用的同一列表，使两路结果的 id 对应同一片段。
        self.documents = documents

        # corpus 为 list[list[str]]，每个子列表对应一个片段，长度可不同；无张量维度。
        # 保留重复词用于统计词频，不能提前转换为 set。
        self.corpus = [
            self.tokenize(doc["text"])
            for doc in documents
        ]

        # BM25Okapi 统计词频、文档长度和 IDF 等数据，使用库默认评分参数。
        # any(corpus) 检查是否至少有一个非空词列表，避免对全空语料初始化。
        # 此处仅在内存构建统计对象，没有单独保存 BM25 索引文件。
        self.index = (
            BM25Okapi(self.corpus)
            if any(self.corpus)
            else None
        )

    @staticmethod
    def tokenize(text: str) -> list[str]:

        # 静态方法：输入字符串，输出词项列表，文档与查询共用同一分词规则。
        # 保留至少含一个字母或数字字符的词项；中文汉字也可满足 isalnum()。
        # 过滤纯标点/空白词项，不是删除词项内部的所有标点，也没有停用词过滤。
        # strip 清理首尾空白，lower 统一英文大小写；不进行语义改写或同义词扩展。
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

        # 输入问题和 top_k；输出最多 top_k 个片段，附加列表位置 id 与 BM25 score。
        # score 不是余弦相似度或概率，不能直接与稠密检索得分相加。
        # 检查检索数量
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 对用户问题进行分词
        tokens = self.tokenize(query)

        if self.index is None or not tokens:
            return []

        # 返回形状 [N] 的 NumPy 得分数组，每个位置对应一个片段。
        # BM25 根据匹配词的词频、稀有程度和片段长度计算分数，而非计算向量余弦。
        scores = self.index.get_scores(tokens)

        # argsort 默认升序，对负分数排序即得到原分数降序的位置编号，不是分数本身。
        indices = np.argsort(-scores)

        results = []
        # 仅为后续交集检查去重；实际打分使用上面的 tokens 列表。
        query_words = set(tokens)

        for idx in indices:

            idx = int(idx)

            # 至少匹配一个分词词项才保留；只检查是否相交，不要求所有查询词都出现。
            # 不是 score > 0 的过滤条件：是否有共同词与分数是否为正不是同一回事。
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
