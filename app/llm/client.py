from dataclasses import dataclass
from typing import Iterator

import openai
import httpx
from openai import OpenAI

from app.core.config import Config, config


@dataclass
class ChatResult:

    # 统一返回结构：chat 为完整回答；stream_chat 每次 yield 为增量文本或统计事件。
    content: str

    # Token用量
    usage: dict | None = None

    # 生成结束原因
    finish_reason: str | None = None


class LLMError(Exception):
    # 统一的大模型调用异常
    pass

class LLMClient:

    # 应用层模型服务适配器：负责请求参数、响应转换和网络异常封装，不在本进程加载权重。
    def __init__(self, settings: Config = config):

        # 可传入独立配置；不传时使用导入时创建的全局配置对象。
        self.config = settings

        # 使用兼容协议的 SDK，实际请求目的地由 base_url 决定，并不意味着调用远程 OpenAI 模型。
        # 创建客户端本身不生成回答；超时与重试策略交给 SDK。
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=settings.max_retries
        )

    def _build_params(self, messages):

        # 输入 messages 为 role/content 消息列表；返回新的请求参数字典，供两种调用方式复用。
        # 此处不维护历史、不拼接资料，也不统计/裁剪上下文长度，这些由上游负责。
        return {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens
        }

    @staticmethod
    def _parse_usage(usage):

        # 将 SDK 用量对象转换为普通字典；服务未返回统计时保留 None，不伪造为 0。
        if usage is None:
            return None

        return {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens
        }

    @staticmethod
    def _handle_error(error):

        # 返回 LLMError 对象（本方法不直接 raise），让上游无需依赖 SDK 的异常类型。
        # 先判断具体错误，再判断更一般的连接/状态错误，避免覆盖更明确的错误信息。
        if isinstance(error, openai.AuthenticationError):
            return LLMError("API身份验证失败")

        if isinstance(error, openai.RateLimitError):
            return LLMError("请求限流或额度不足")

        if isinstance(
            error,
            (openai.APITimeoutError, httpx.TimeoutException)
        ):
            return LLMError("模型请求超时")

        if isinstance(
            error,
            (openai.APIConnectionError, httpx.RequestError)
        ):
            return LLMError("无法连接模型服务")

        if isinstance(error, openai.APIStatusError):
            return LLMError(
                f"模型服务错误：{error.status_code}"
            )

        return LLMError("模型调用失败")    

    def chat(self, messages, temperature=None) -> ChatResult:

        # 非流式请求：等待服务返回完整结果，输出单个 ChatResult；只取 choices[0]。
        try:

            # 构建请求参数
            params = self._build_params(messages)

            # 用 is not None 保证 temperature=0 也能覆盖默认值；不修改全局配置。
            if temperature is not None:
                params["temperature"] = temperature

            # 展开参数字典发起请求，模型推理发生在配置指向的服务端。
            response = self.client.chat.completions.create(
                **params,
                stream=False
            )

            # 获取模型生成结果
            choice = response.choices[0]

            return ChatResult(
                content=choice.message.content or "",
                usage=self._parse_usage(response.usage),
                finish_reason=choice.finish_reason
            )

        # 仅封装 SDK/HTTP 错误；from e 保留原始异常链，便于日志排查。
        except (openai.APIError, httpx.HTTPError) as e:
            raise self._handle_error(e) from e    

    def stream_chat(
        self, messages
    ) -> Iterator[ChatResult]:

        # 生成器：调用时取得迭代器，开始迭代后才执行函数体并发起请求。
        # 每次产出增量，调用方需要累加 content；本方法不自动拼成完整回答。
        try:

            # 请求流式响应及用量事件；服务端需支持这些协议字段。
            stream = self.client.chat.completions.create(
                **self._build_params(messages),
                stream=True,
                stream_options={
                    "include_usage": True
                }
            )

            # 是否收到非空 finish_reason；不等于回答质量合格，也不保证不是长度截断。
            finished = False

            # 上下文管理器在退出时关闭流；文本增量不保证恰好对应一个字或一个 Token。
            with stream:
                for chunk in stream:

                    usage = self._parse_usage(
                        chunk.usage
                    )

                    # 允许没有 choices 的独立统计事件；content 为空仍可能携带有效用量。
                    if not chunk.choices:

                        if usage is not None:
                            yield ChatResult(
                                content="",
                                usage=usage
                            )

                        continue

                    choice = chunk.choices[0]

                    if choice.finish_reason is not None:
                        finished = True

                    # 返回文本增量
                    yield ChatResult(
                        content=choice.delta.content or "",
                        usage=usage,
                        finish_reason=choice.finish_reason
                    )

            # 迭代结束却没有见到结束标记时主动报错；此前 yield 的文本可能已被用户看到。
            # 此检查不额外重试，也不要求必须收到 usage。
            if not finished:
                raise LLMError("流式响应异常中断")

        except (openai.APIError, httpx.HTTPError) as e:
            raise self._handle_error(e) from e

    def close(self):

        # 释放本地 HTTP 连接资源，不会关闭服务端模型进程或清除会话存储。
        self.client.close()
