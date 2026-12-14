import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class Reranker:

    def __init__(
        self,
        model_name="BAAI/bge-reranker-base",
        device="cpu",
        batch_size=8,
        max_length=512
    ):

        # 基础配置
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        # 加载Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        # 加载预训练重排序模型
        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
            .to(device)
        )

        # 切换至推理模式
        self.model.eval()

    @torch.inference_mode()
    def compute_scores(
        self,
        query: str,
        documents: list[dict]
    ) -> list[float]:

        scores = []

        # 分批处理候选文档
        for start in range(
            0, len(documents), self.batch_size
        ):

            batch = documents[
                start:start + self.batch_size
            ]

            # 构建问题与文档的组合
            pairs = [
                [query, doc["text"]]
                for doc in batch
            ]

            # 对文本对进行编码
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            # 前向传播，获取相关性分数
            logits = self.model(**inputs).logits

            batch_scores = (
                logits.squeeze(-1)
                .float()
                .cpu()
                .tolist()
            )

            scores.extend(batch_scores)

        return scores

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 3
    ) -> list[dict]:

        # 检查参数
        if not query.strip():
            raise ValueError("查询不能为空")

        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        if not documents:
            return []

        # 计算所有候选文档的相关性
        scores = self.compute_scores(
            query, documents
        )

        results = []

        # 保存重排序分数
        for document, score in zip(
            documents, scores
        ):

            results.append({
                **document,
                "rerank_score": score
            })

        # 根据重排序分数降序排列
        results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return results[:top_k]