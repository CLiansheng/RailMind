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

    # 在线问答编排：历史 -> 改写 -> 混合召回 -> 重排 -> 上下文 -> LLM -> 引用检查。
    # 本类组合各模块，不负责离线解析 PDF、重新建库或训练模型。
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

        # candidate_k：每路召回上限；rerank_k：融合后送入重排的上限；top_k：重排输出上限。
        # 默认每路 20 条 -> 融合取 10 条 -> 重排取 3 条；上下文预算仍可能减少资料数量。
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.top_k = top_k

        # 恢复已保存的索引/片段，并准备查询编码模型，不重新计算文档向量。
        self.dense = Retriever.load(index_dir)

        # 初始化混合检索器
        self.hybrid = HybridRetriever(self.dense)

        # 加载重排序模型
        self.reranker = Reranker()

        # 初始化大模型客户端
        self.client = LLMClient()

        # 初始化会话记忆
        self.memory = SessionMemory()

        # 改写器复用同一个 LLM 客户端；初始化对象不等于立即发起改写请求。
        self.rewriter = QueryRewriter(self.client)

        # 初始化上下文构建模块
        self.context_builder = ContextBuilder()

    def ask(
        self,
        query: str,
        session_id: str = "default",
        use_rewrite: bool = True
    ) -> dict:

        # 输入原始问题、会话标识和改写开关；输出答案、来源、告警与耗时等结构化结果。
        # session_id 用于选择历史；本方法没有独立并发锁，调用方需处理共享状态的并发。
        # 计时覆盖本次 ask 流程，不包含上面 __init__ 的模型/索引初始化时间。
        start_time = perf_counter()

        # 检查用户输入
        query = query.strip()

        if not query:
            raise ValueError("问题不能为空")

        # 1. 获取历史对话
        history = self.memory.get_history(session_id)

        # 原始 query 保留用于最终回答与记忆；改写结果用于检索和重排。
        # 关闭改写直接用原问题；开启时是否调用模型及失败回退由 QueryRewriter 处理。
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

        # 组织资料、历史、原问题及改写补充，按 Token 预算形成消息和最终 sources。
        # sources 是实际纳入上下文的资料，可能少于重排返回的 documents。
        context = self.context_builder.build(
            query=query,
            documents=documents,
            history=history,
            rewritten_query=rewritten_query
        )

        # 无资料时跳过最终答案生成调用，但前面的改写可能已经调用过 LLM。
        # 这里仅判断 sources 是否为空，不是按相关性阈值证明资料足够回答问题。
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
                # 此分支未发送最终生成请求；0 是返回约定，不是改写阶段的 Token 用量。
                "input_tokens": 0,
                "usage": None,
                "finish_reason": None,
                "latency": perf_counter() - start_time
            }

        # 将完整上下文消息送入 LLM；temperature=0 覆盖本次调用的默认温度。
        response = self.client.chat(
            context["messages"],
            temperature=0
        )

        answer = response.content.strip()

        if not answer:
            raise RuntimeError("模型返回空回答")

        # 检查回答里的编号是否属于本轮 sources；不能据此证明引用内容支持答案。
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

        # 保存原始问题和回答，供该 session 下一轮使用；告警不会阻止保存或返回答案。
        self.memory.add_turn(
            session_id,
            query,
            answer
        )

        # sources 为全部提供给模型的资料；cited_sources 仅含回答中实际引用的合法资料。
        # input_tokens 为构建器统计的输入长度；usage/finish_reason 来自最终生成响应。
        # 此处未汇总查询改写的 usage；异常通常向上交给业务 API 处理。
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
