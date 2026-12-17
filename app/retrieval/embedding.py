import numpy as np

from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    # 统一封装文档和查询的稠密向量编码；不负责 FAISS 存储或生成自然语言回答。
    def __init__(
        self,
        model_name="BAAI/bge-small-zh-v1.5",
        device="cpu",
        batch_size=32
    ):

        # model_name 指定编码模型；device 决定推理设备；batch_size 控制每批文本数量。
        # 从本地模型文件/缓存加载，local_files_only=True 不自动联网下载缺失权重。
        # SentenceTransformer 封装分词、模型前向和句向量生成，本项目不在这里训练模型。
        self.model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=True
        )

        # 512 是输入序列的 Token 长度上限，不是输出向量维度。
        # 本类没有显式超长报错；建库入口另行检查文档 Token 长度以避免截断。
        self.model.max_seq_length = 512
        self.batch_size = batch_size

        # D 为实际模型的句向量维度；Retriever 使用同一 D 创建 FAISS 索引。
        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        # 查询端专用指令：提示编码器当前文本用于查找相关文章；文档端不添加。
        # 该指令也会被分词并占用输入长度，不是发给生成式 LLM 的聊天消息。
        self.query_prefix = (
            "为这个句子生成表示以用于检索相关文章："
        )

    def encode_documents(
        self,
        texts: list[str]
    ) -> np.ndarray:

        # 输入 N 条文本；输出形状 [N, D] 的 float32 NumPy 数组，每行对应一条文本。
        # 文本顺序与输出向量行顺序对应，后续依此将检索结果映射回原始片段。
        # 空输入也返回二维数组 [0, D]，保持与正常输出一致的维度约定。
        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        # 内部按 batch_size 分批编码，再汇总为 [N, D]；不要求 N 是批大小的整数倍。
        # 内部 Token 输入可理解为 [B, L]，最终句向量为 [B, D]，L 与 D 含义不同。
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            # 对每条向量做 L2 归一化，使非零向量的长度为 1。
            # 文档与查询均归一化后，FAISS 内积得分等于余弦相似度。
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # 统一为连续内存布局和 float32，方便交给 FAISS；这里不改变向量形状。
        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

    def encode_query(
        self,
        query: str
    ) -> np.ndarray:

        # 输入单个问题；输出 [1, D]，保留批维度以匹配 VectorStore.search 的约定。
        # 添加查询指令
        text = self.query_prefix + query

        # 包成单元素列表，复用同一编码模型、归一化和数据格式处理。
        # 此调用路径未显式检查加指令后的 Token 长度，超长查询存在截断风险。
        return self.encode_documents([text])
