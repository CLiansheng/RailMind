import json
import logging

from app.llm.client import LLMClient, LLMError
from app.llm.prompts import QUERY_REWRITE_PROMPT


logger = logging.getLogger(__name__)


class QueryRewriter:

    def __init__(
        self,
        client: LLMClient,
        max_history_turns: int = 2
    ):

        # 检查历史轮数
        if max_history_turns < 0:
            raise ValueError("历史轮数不能小于0")

        # 复用已有LLM客户端
        self.client = client

        # 查询改写使用的最大历史轮数
        self.max_history_turns = max_history_turns

    def rewrite(
        self,
        query: str,
        history: list[dict]
    ) -> str:

        # 清理当前问题
        query = query.strip()

        if not query:
            raise ValueError("查询不能为空")

        # 没有历史对话时直接返回
        if not history or self.max_history_turns == 0:
            return query

        # 获取最近几轮历史对话
        recent_history = history[
            -self.max_history_turns * 2:
        ]

        # 限制单条历史消息长度
        history_data = [
            {
                "role": msg["role"],
                "content": msg["content"][:300]
            }
            for msg in recent_history
        ]

        # 构建查询改写输入
        user_content = json.dumps(
            {
                "history": history_data,
                "current_query": query
            },
            ensure_ascii=False
        )

        # 构建模型消息
        messages = [
            {
                "role": "system",
                "content": QUERY_REWRITE_PROMPT
            },
            {
                "role": "user",
                "content": user_content
            }
        ]

        try:

            # 调用LLM进行查询改写
            result = self.client.chat(
                messages,
                temperature=0
            )

            rewritten = result.content.strip()

            # 输出异常时退回原始问题
            if (
                not rewritten
                or result.finish_reason == "length"
                or len(rewritten) > max(300, len(query) * 3)
                or "\n" in rewritten
            ):
                return query

            return rewritten

        except LLMError as e:

            # 改写失败不影响后续检索
            logger.warning("查询改写失败：%s", e)

            return query