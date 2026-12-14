import json
import faiss
import numpy as np

from pathlib import Path


class VectorStore:

    def __init__(self, dimension: int = 512):

        # 向量维度
        self.dimension = dimension

        # 创建FAISS内积索引
        self.index = faiss.IndexFlatIP(dimension)

        # 保存原始文档及元数据
        self.documents: list[dict] = []

    @property
    def size(self) -> int:

        # 当前存储的向量数量
        return self.index.ntotal
    
    def add(
        self,
        embeddings: np.ndarray,
        documents: list[dict]
    ):

        # 转换为FAISS要求的数据格式
        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        # 检查向量形状
        if (
            embeddings.ndim != 2
            or embeddings.shape[1] != self.dimension
        ):
            raise ValueError("向量维度不匹配")

        # 检查文档和向量数量
        if len(embeddings) != len(documents):
            raise ValueError("文档与向量数量不一致")

        if not documents:
            return

        # 添加向量
        self.index.add(embeddings)

        # 保存对应的原始文档
        self.documents.extend(
            doc.copy() for doc in documents
        )    

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[dict]:

        # 转换查询向量格式
        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32
        )

        # 检查查询向量形状
        if query_embedding.shape != (1, self.dimension):
            raise ValueError("查询向量维度不匹配")

        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 空知识库直接返回
        if self.size == 0:
            return []

        # 防止检索数量超过文档数量
        top_k = min(top_k, self.size)

        # 执行FAISS相似度搜索
        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        # 根据编号获取原始文档
        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            document = self.documents[int(idx)]

            results.append({
                **document,
                "id": int(idx),
                "score": float(score)
            })

        return results

    def save(self, directory: str | Path):

        directory = Path(directory)

        # 创建保存目录
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # 保存FAISS向量索引
        faiss.write_index(
            self.index,
            str(directory / "railway.index")
        )

        # 保存原始文档及元数据
        with open(
            directory / "documents.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.documents,
                f,
                ensure_ascii=False,
                indent=2
            )        

    @classmethod
    def load(cls, directory: str | Path):

        directory = Path(directory)

        # 读取FAISS索引
        index = faiss.read_index(
            str(directory / "railway.index")
        )

        # 检查索引类型
        if not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("索引类型不匹配")

        # 读取文档信息
        with open(
            directory / "documents.json",
            "r",
            encoding="utf-8"
        ) as f:

            documents = json.load(f)

        # 检查数据一致性
        if index.ntotal != len(documents):
            raise ValueError("索引与文档数量不一致")

        # 创建向量存储对象
        store = cls(dimension=index.d)

        store.index = index
        store.documents = documents

        return store