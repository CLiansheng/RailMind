from typing import Literal
from pydantic import BaseModel, ConfigDict, ValidationError

from app.llm.client import LLMClient


class IntentResult(BaseModel):

    # 约束模型输出的结构：三个字段均必填，严格校验类型并拒绝额外字段。
    # 这是生成后的应用层校验，不是模型生成过程中的 JSON Schema 强制约束。
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    # 只允许两个精确标签，例如 railway 等近似拼写也不能通过校验。
    intent: Literal[
        "railway_knowledge",
        "general_chat"
    ]

    # 要求 JSON 布尔值 true/false，不能用字符串 "true" 代替。
    need_retrieval: bool

    # 每项必须是字符串；目前未要求非空字符串、去重或铁路问题至少含一个关键词。
    keywords: list[str]


class StructuredOutputError(Exception):
    # 两次生成都未通过解析/校验时抛出，与网络调用失败的 LLMError 区分。
    pass

def parse_intent(text: str) -> IntentResult:

    # 输入模型输出字符串；返回经结构和跨字段规则校验的 IntentResult，不执行检索。
    # 删除首尾空白字符
    text = text.strip()

    # 对完整包裹的多行代码块去掉首尾行；不是从任意解释文本中抽取 JSON 的通用解析器。
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(
            text.splitlines()[1:-1]
        ).strip()

    # 同时检查 JSON 语法、必填字段、Literal 标签、严格类型及额外字段。
    result = IntentResult.model_validate_json(text)

    # 结构合法不代表业务一致：铁路类必须 need_retrieval=True，普通类必须为 False。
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

    # 输入已有客户端和当前问题，返回分类对象；不传历史，不提供普通聊天回答。
    # 当前在 tests/integration_llm.py 中调用，未接入 RAGPipeline.ask 的正式路由。
    # 最多尝试生成两次
    for attempt in range(2):

        prompt = INTENT_PROMPT

        # 第二次只追加格式要求；未附上上次错误输出、具体校验错误或修改全局提示词。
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

        # 独立非流式生成请求，不启用服务端结构化输出参数。
        # 此行在下方 try 之外：LLMError 会直接传播，不消耗本循环的格式修复重试。
        response = client.chat(messages, temperature=0)
        try:

            # 检查回答是否被截断
            if response.finish_reason == "length":
                raise ValueError("模型输出不完整")

            # 解析并验证结果
            return parse_intent(response.content)

        # 捕获解析、类型及跨字段规则错误，重新生成；不是重新解析同一份错误文本。
        except (ValidationError, ValueError) as e:

            # 本地调试：查看模型原始输出
            print("模型原始输出:", repr(response.content))
            print("验证失败原因:", e)

            continue

    # 两次生成均未通过验证
    raise StructuredOutputError(
        "无法生成有效的意图识别结果"
    )
