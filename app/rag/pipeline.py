from time import perf_counter

from app.core.config import ROOT_DIR
from app.llm.client import LLMClient
from app.llm.memory import SessionMemory

from app.retrieval.retriever import Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker

from app.rag.query_rewrite import QueryRewriter
from app.rag.context_builder import ContextBuilder


class RAGPipeline:

    def __init__(
        self,
        index_dir=ROOT_DIR / "data" / "indexes" / "railway",
        candidate_k=20,
        rerank_k=10,
        top_k=3
    ):

        # 检查检索参数
        if not 0 < top_k <= rerank_k <= candidate_k:
            raise ValueError("检索数量配置不正确")

        # 检索参数
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.top_k = top_k

        # 加载已有向量知识库
        self.dense = Retriever.load(index_dir)

        # 初始化混合检索器
        self.hybrid = HybridRetriever(self.dense)

        # 加载重排序模型
        self.reranker = Reranker()

        # 初始化大模型客户端
        self.client = LLMClient()

        # 初始化会话记忆
        self.memory = SessionMemory()

        # 初始化查询改写模块
        self.rewriter = QueryRewriter(self.client)

        # 初始化上下文构建模块
        self.context_builder = ContextBuilder()

    def ask(
        self,
        query: str,
        session_id: str = "default",
        use_rewrite: bool = True
    ) -> dict:

        start_time = perf_counter()

        # 检查用户输入
        query = query.strip()

        if not query:
            raise ValueError("问题不能为空")

        # 1. 获取历史对话
        history = self.memory.get_history(session_id)

        # 2. 查询改写
        rewritten_query = (
            self.rewriter.rewrite(query, history)
            if use_rewrite else query
        )

        # 3. 混合检索
        candidates = self.hybrid.retrieve(
            rewritten_query,
            top_k=self.rerank_k,
            candidate_k=self.candidate_k
        )

        # 4. Reranker重排序
        documents = self.reranker.rerank(
            rewritten_query,
            candidates,
            top_k=self.top_k
        )

        # 5. 构建RAG上下文
        context = self.context_builder.build(
            query=query,
            documents=documents,
            history=history,
            rewritten_query=rewritten_query
        )

        # 没有可用资料时直接拒答
        if not context["sources"]:

            answer = "当前知识库中没有可用的参考资料。"

            self.memory.add_turn(
                session_id, query, answer
            )

            return {
                "query": query,
                "rewritten_query": rewritten_query,
                "answer": answer,
                "sources": [],
                "cited_sources": [],
                "invalid_citations": [],
                "warnings": ["没有可用参考资料"],
                "input_tokens": 0,
                "usage": None,
                "finish_reason": None,
                "latency": perf_counter() - start_time
            }

        # 6. 调用LLM生成回答
        response = self.client.chat(
            context["messages"],
            temperature=0
        )

        answer = response.content.strip()

        if not answer:
            raise RuntimeError("模型返回空回答")

        # 7. 检查引用编号
        citations = self.context_builder.check_citations(
            answer,
            context["sources"]
        )

        warnings = []

        if citations["invalid_ids"]:
            warnings.append("回答包含无效引用编号")

        if not citations["has_citations"]:
            warnings.append("回答未包含有效资料引用")

        if response.finish_reason == "length":
            warnings.append("模型回答可能被截断")

        # 8. 保存本轮问答
        self.memory.add_turn(
            session_id,
            query,
            answer
        )

        # 9. 返回完整问答结果
        return {
            "query": query,
            "rewritten_query": rewritten_query,
            "answer": answer,
            "sources": context["sources"],
            "cited_sources": citations["cited_sources"],
            "invalid_citations": citations["invalid_ids"],
            "warnings": warnings,
            "input_tokens": context["input_tokens"],
            "usage": response.usage,
            "finish_reason": response.finish_reason,
            "latency": perf_counter() - start_time
        }

    def clear_history(self, session_id="default"):

        # 清除指定会话历史
        self.memory.clear(session_id)

    def close(self):

        # 释放HTTP客户端资源
        self.client.close()