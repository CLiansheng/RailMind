import json
import logging

from app.llm.client import LLMClient, LLMError
from app.llm.prompts import QUERY_REWRITE_PROMPT


logger = logging.getLogger(__name__)


class QueryRewriter:

    # 将依赖历史的问题补全为可独立检索的字符串；不检索资料、不生成用户最终答案。
    def __init__(
        self,
        client: LLMClient,
        max_history_turns: int = 2
    ):

        # 检查历史轮数
        if max_history_turns < 0:
            raise ValueError("历史轮数不能小于0")

        # 复用 Pipeline 传入的客户端，通过同一服务调用改写；此处不加载独立模型。
        self.client = client

        # 查询改写使用的最大历史轮数
        self.max_history_turns = max_history_turns

    def rewrite(
        self,
        query: str,
        history: list[dict]
    ) -> str:

        # 输入当前问题及按时间顺序排列的历史消息；输出改写文本或去除首尾空白的原问题。
        # 不修改输入历史，也不在本方法内保存会话；失败回退只覆盖下面显式列出的情况。
        # 清理当前问题
        query = query.strip()

        if not query:
            raise ValueError("查询不能为空")

        # 无历史或历史轮数设为 0 时不调用 LLM，避免首轮完整问题的额外调用开销。
        if not history or self.max_history_turns == 0:
            return query

        # 一轮按 user/assistant 两条消息计算，默认取最近 4 条；依赖上游保持完整轮次。
        recent_history = history[
            -self.max_history_turns * 2:
        ]

        # 每条历史只保留前 300 个字符（不是 Token），控制输入规模但可能丢失尾部信息。
        # 新建字典，仅复制 role/content，不修改原 history，也不在此截断当前 query。
        history_data = [
            {
                "role": msg["role"],
                "content": msg["content"][:300]
            }
            for msg in recent_history
        ]

        # 将历史和当前问题序列化成一个 JSON 字符串；ensure_ascii=False 保留中文字符。
        user_content = json.dumps(
            {
                "history": history_data,
                "current_query": query
            },
            ensure_ascii=False
        )

        # 外层只有 system/user 两条消息；历史嵌在 user 的 JSON 内容中，作为参考数据。
        # system 提示词要求补全指代、保留术语、仅输出问题；规则不等于输出必然正确。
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

            # 这是一次独立的生成请求，不是 BGE 编码；temperature=0 覆盖默认温度。
            result = self.client.chat(
                messages,
                temperature=0
            )

            rewritten = result.content.strip()

            # 空输出、达到生成长度上限、字符数异常膨胀或含换行时，使用原问题继续检索。
            # 长度阈值为 max(300, 原问题字符数*3)，这些规则不验证语义是否忠于历史。
            if (
                not rewritten
                or result.finish_reason == "length"
                or len(rewritten) > max(300, len(query) * 3)
                or "\n" in rewritten
            ):
                return query

            return rewritten

        except LLMError as e:

            # 仅捕获客户端封装的 LLMError，记录告警并退回原问题；其他异常不在此兜底。
            logger.warning("查询改写失败：%s", e)

            return query
