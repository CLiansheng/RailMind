import numpy as np

from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(
        self,
        model_name="BAAI/bge-small-zh-v1.5",
        device="cpu",
        batch_size=32
    ):

        # 加载预训练Embedding模型
        self.model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=True
        )

        # 基础配置
        self.model.max_seq_length = 512
        self.batch_size = batch_size

        # 获取向量维度
        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        # BGE查询指令
        self.query_prefix = (
            "为这个句子生成表示以用于检索相关文章："
        )

    def encode_documents(
        self,
        texts: list[str]
    ) -> np.ndarray:

        # 处理空文档列表
        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        # 批量生成文档向量
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

    def encode_query(
        self,
        query: str
    ) -> np.ndarray:

        # 添加查询指令
        text = self.query_prefix + query

        # 生成查询向量
        return self.encode_documents([text])