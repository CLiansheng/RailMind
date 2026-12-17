from pathlib import Path

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore


class Retriever:

    # 稠密检索的编排层：将文本编码与向量存储连接起来，对外接收文本而非向量。
    # 本类不做查询改写、BM25 融合、重排序或回答生成。
    def __init__(
        self,
        embedding: EmbeddingModel | None = None,
        store: VectorStore | None = None
    ):

        # 可传入已有编码器以复用模型；未传入时创建默认 BGE 编码器。
        self.embedding = (
            embedding if embedding is not None
            else EmbeddingModel()
        )

        # 可传入从磁盘恢复的存储；未传入时按模型输出维度 D 创建空 FAISS 存储。
        self.store = (
            store if store is not None
            else VectorStore(self.embedding.dimension)
        )

        # 维度一致是必要条件，但无法保证索引向量来自同一个模型及相同编码配置。
        if self.embedding.dimension != self.store.dimension:
            raise ValueError("Embedding与索引维度不一致")

    def add_documents(self, documents: list[dict]):

        # 输入 N 个 chunk 字典（必须含 text）；无返回值，编码后追加到内存知识库。
        # 本方法不解析 PDF、不切分、不自动去重，也不会自动保存到磁盘。
        # 空文档直接返回
        if not documents:
            return

        # 保持原始顺序提取字符串列表；source/page 等元数据不送入编码模型。
        texts = [doc["text"] for doc in documents]

        # 检查文本内容
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("文档文本不能为空")

        # N 条文本 -> float32 向量矩阵 [N, D]，每一行与 documents 中同位置片段对应。
        # 此处不检查 Token 长度；离线建库入口在调用本方法前另行检查。
        embeddings = self.embedding.encode_documents(
            texts
        )

        # 保存向量及对应文档
        self.store.add(embeddings, documents)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None
    ) -> list[dict]:

        # 输入问题字符串（可由上游先改写）；输出带 id/score 和原文元数据的片段列表。
        # top_k 是此轮稠密检索的数量上限；min_score=None 表示不额外设分数阈值。
        # 检查查询内容
        if not query.strip():
            raise ValueError("查询内容不能为空")

        # 检查检索数量
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 空知识库直接返回
        if self.store.size == 0:
            return []

        # 在 EmbeddingModel 内添加查询指令并编码为 [1, D]，本类不负责改写问题。
        query_embedding = self.embedding.encode_query(
            query
        )

        # 执行向量检索
        results = self.store.search(
            query_embedding,
            top_k=top_k
        )

        # 先检索 top_k，再过滤低分结果，因此最终数量可能少于 top_k，且不会补足。
        # 默认编码器归一化文档/查询向量时，此 score 为余弦相似度，而非概率。
        if min_score is not None:
            results = [
                result for result in results
                if result["score"] >= min_score
            ]

        return results

    def save(self, directory: str | Path):

        # 委托 VectorStore 保存索引和片段；不保存 Embedding 模型权重或模型身份。
        self.store.save(directory)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedding: EmbeddingModel | None = None
    ):

        # 类方法：从已有知识库恢复 Retriever，不重新编码文档。
        # embedding 未传入时，下面的 cls(...) 仍会初始化默认模型以编码后续查询。
        # 加载已有的向量索引
        store = VectorStore.load(directory)

        # cls(...) 调用 __init__：复用已加载的 store，并检查其维度与编码器是否一致。
        return cls(
            embedding=embedding,
            store=store
        )
