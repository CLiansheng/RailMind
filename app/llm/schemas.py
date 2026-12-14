from typing import Literal
from pydantic import BaseModel, ConfigDict, ValidationError

from app.llm.client import LLMClient


class IntentResult(BaseModel):

    # 严格验证字段与数据类型
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    # 用户意图
    intent: Literal[
        "railway_knowledge",
        "general_chat"
    ]

    # 是否需要检索知识库
    need_retrieval: bool

    # 检索关键词
    keywords: list[str]


class StructuredOutputError(Exception):
    pass

def parse_intent(text: str) -> IntentResult:

    # 删除首尾空白字符
    text = text.strip()

    # 兼容Markdown代码块
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(
            text.splitlines()[1:-1]
        ).strip()

    # 解析JSON并验证数据结构
    result = IntentResult.model_validate_json(text)

    # 检查字段之间的逻辑是否一致
    expected = result.intent == "railway_knowledge"

    if result.need_retrieval != expected:
        raise ValueError("意图与检索标记不一致")

    if not expected and result.keywords:
        raise ValueError("普通对话不需要检索关键词")

    return result


from app.llm.prompts import INTENT_PROMPT


def classify_intent(
    client: LLMClient,
    user_input: str
) -> IntentResult:

    # 最多尝试生成两次
    for attempt in range(2):

        prompt = INTENT_PROMPT

        # 第一次格式错误时加强提示
        if attempt > 0:
            prompt += "\n请严格遵守JSON格式和字段要求。"

        messages = [
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        # 调用大模型
        response = client.chat(messages, temperature=0)
        try:

            # 检查回答是否被截断
            if response.finish_reason == "length":
                raise ValueError("模型输出不完整")

            # 解析并验证结果
            return parse_intent(response.content)

        except (ValidationError, ValueError) as e:

            # 本地调试：查看模型原始输出
            print("模型原始输出:", repr(response.content))
            print("验证失败原因:", e)

            continue

    # 两次生成均未通过验证
    raise StructuredOutputError(
        "无法生成有效的意图识别结果"
    )