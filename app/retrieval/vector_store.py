import json
import faiss
import numpy as np

from pathlib import Path


class VectorStore:

    # 封装向量索引与片段元数据；不负责文本编码，输入必须已是同一模型空间中的向量。
    def __init__(self, dimension: int = 512):

        # D 为单条向量的维度；Retriever 会传入模型的实际输出维度。
        # 默认值 512 与 Embedding 输入 Token 长度上限是不同概念。
        self.dimension = dimension

        # Flat 精确搜索索引保存完整向量，无需先训练；IP 表示按内积排序。
        # 本类不做归一化，只有上游文档/查询向量均归一化时内积才等于余弦相似度。
        self.index = faiss.IndexFlatIP(dimension)

        # documents[i] 必须始终对应 FAISS 中编号 i 的向量，检索时靠位置还原原文。
        self.documents: list[dict] = []

    @property
    def size(self) -> int:

        # 属性访问 store.size（无需括号）；直接读取索引中的向量总数。
        return self.index.ntotal
    
    def add(
        self,
        embeddings: np.ndarray,
        documents: list[dict]
    ):

        # 输入 embeddings 为 [N, D]、documents 为 N 个片段字典；追加到现有存储。
        # 无返回值，更新 self.index 和 self.documents；不按 chunk_id 去重。
        # 转换为FAISS要求的数据格式
        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        # 要求二维矩阵且列数等于 D；or 短路避免对非二维输入访问 shape[1]。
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

        # 向量按行追加，内部编号延续已有位置；重复调用会继续增加向量。
        self.index.add(embeddings)

        # 按同样顺序追加片段的浅拷贝，保证向量编号与列表位置对应。
        self.documents.extend(
            doc.copy() for doc in documents
        )    

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[dict]:

        # 输入：单个查询向量 [1, D] 和返回数量 top_k；输出按内积分数排序的片段列表。
        # 每个结果包含原元数据、FAISS 位置编号 id 和 float 类型的 score。
        # 转换查询向量格式
        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32
        )

        # 本接口只接受单查询的二维矩阵，不接受 [D] 或多个查询组成的 [Q, D]。
        if query_embedding.shape != (1, self.dimension):
            raise ValueError("查询向量维度不匹配")

        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 空知识库直接返回
        if self.size == 0:
            return []

        # 防止检索数量超过文档数量
        top_k = min(top_k, self.size)

        # 单查询输出 scores/indices 的形状均为 [1, K]，K 为截到库大小后的 top_k。
        # Flat 搜索比较库内全部向量；内积越大排名越靠前，分数不是概率。
        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        # [0] 取唯一查询的结果行；zip 将每个得分与其向量位置编号配对。
        for score, idx in zip(scores[0], indices[0]):

            # 防御性跳过 FAISS 返回的无效位置，避免负索引误取列表末尾。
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

        # 输入保存目录，无返回值；分别写入索引和片段 JSON，已有同名文件会被覆盖。
        # 两个文件不是一次事务写入，保存中断可能造成版本不一致。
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

        # 类方法：由目录恢复并返回 VectorStore，可直接使用 VectorStore.load(path)。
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

        # 数量检查只能发现条数不一致，不能证明每行向量与文本正确对应或模型一致。
        if index.ntotal != len(documents):
            raise ValueError("索引与文档数量不一致")

        # 从索引读取真实维度 D 创建对象，再用磁盘加载的索引替换初始空索引。
        store = cls(dimension=index.d)

        store.index = index
        store.documents = documents

        return store
