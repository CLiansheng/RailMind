from pathlib import Path

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore


class Retriever:

    def __init__(
        self,
        embedding: EmbeddingModel | None = None,
        store: VectorStore | None = None
    ):

        # 初始化Embedding模型
        self.embedding = (
            embedding if embedding is not None
            else EmbeddingModel()
        )

        # 初始化向量存储
        self.store = (
            store if store is not None
            else VectorStore(self.embedding.dimension)
        )

        # 检查向量维度是否一致
        if self.embedding.dimension != self.store.dimension:
            raise ValueError("Embedding与索引维度不一致")

    def add_documents(self, documents: list[dict]):

        # 空文档直接返回
        if not documents:
            return

        # 提取原始文本
        texts = [doc["text"] for doc in documents]

        # 检查文本内容
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("文档文本不能为空")

        # 批量生成Embedding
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

        # 检查查询内容
        if not query.strip():
            raise ValueError("查询内容不能为空")

        # 检查检索数量
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 空知识库直接返回
        if self.store.size == 0:
            return []

        # 生成查询向量
        query_embedding = self.embedding.encode_query(
            query
        )

        # 执行向量检索
        results = self.store.search(
            query_embedding,
            top_k=top_k
        )

        # 根据最低相似度过滤
        if min_score is not None:
            results = [
                result for result in results
                if result["score"] >= min_score
            ]

        return results     

    def save(self, directory: str | Path):

        # 保存向量索引及文档
        self.store.save(directory)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedding: EmbeddingModel | None = None
    ):

        # 加载已有的向量索引
        store = VectorStore.load(directory)

        # 构建检索器
        return cls(
            embedding=embedding,
            store=store
        )       