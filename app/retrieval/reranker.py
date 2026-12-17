import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class Reranker:

    # 对召回候选进行精排：问题和单个片段联合编码，直接输出该文本对的相关性分数。
    # 不检索全库、不使用 FAISS，也不生成回答；只能重排传入的候选。
    def __init__(
        self,
        model_name="BAAI/bge-reranker-base",
        device="cpu",
        batch_size=8,
        max_length=512
    ):

        # batch_size 为每批文本对数量；max_length 是每个文本对合计的 Token 上限。
        # 长度预算包含问题、片段与模型特殊 Token，不是仅限制片段正文。
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        # 加载与模型匹配的分词器；此处未指定 local_files_only=True，允许按需下载。
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        # 加载预训练重排序模型
        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
            .to(device)
        )

        # eval() 切换 Dropout 等层的行为；禁用梯度由下面的 inference_mode 负责。
        self.model.eval()

    @torch.inference_mode()
    def compute_scores(
        self,
        query: str,
        documents: list[dict]
    ) -> list[float]:

        # 输入一个问题及 N 个候选字典；返回 N 个原始 logit，顺序与候选一致。
        # 装饰器禁用梯度记录以减少推理开销；本方法不进行排序。
        scores = []

        # 分批处理候选文档
        for start in range(
            0, len(documents), self.batch_size
        ):

            batch = documents[
                start:start + self.batch_size
            ]

            # B 个文本对，每对为 [问题, 片段正文]；问题重复 B 次并分别与候选交互。
            pairs = [
                [query, doc["text"]]
                for doc in batch
            ]

            # 动态补齐本批输入，主要张量 input_ids/attention_mask 形状为 [B, L]。
            # L 是本批补齐后的序列长度，受 max_length 限制；超长文本对会截断。
            # 文本对由 tokenizer 加入模型规定的特殊标记，不是手工拼接字符串。
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            # 当前单分数重排序模型输出 logits 形状 [B, 1]；每个文本对对应一个值。
            # 原始 logit 可正可负，此处未应用 sigmoid，因此不是 0~1 概率。
            logits = self.model(**inputs).logits

            # [B, 1] -> [B]，再转 float32、移到 CPU、转为 Python 浮点列表。
            # squeeze(-1) 只去掉最后的单元素维度，B=1 时仍保留长度为 1 的列表。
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

        # 输入混合召回候选，返回至多 top_k 个新字典；保留原元数据和融合分数字段。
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

        # 按候选原顺序将得分配回文档；只增加 rerank_score，不覆盖原 score（RRF）。
        for document, score in zip(
            documents, scores
        ):

            results.append({
                **document,
                "rerank_score": score
            })

        # 排名只使用 rerank_score，不与 RRF 分数相加；不设置最低分拒绝阈值。
        results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return results[:top_k]
