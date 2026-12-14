from dataclasses import dataclass
from typing import Iterator

import openai
import httpx
from openai import OpenAI

from app.core.config import Config, config


@dataclass
class ChatResult:

    # 模型回答
    content: str

    # Token用量
    usage: dict | None = None

    # 生成结束原因
    finish_reason: str | None = None


class LLMError(Exception):
    # 统一的大模型调用异常
    pass

class LLMClient:

    def __init__(self, settings: Config = config):

        self.config = settings

        # 初始化OpenAI兼容客户端
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=settings.max_retries
        )

    def _build_params(self, messages):

        # 构建公共请求参数
        return {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens
        }

    @staticmethod
    def _parse_usage(usage):

        # 统一Token统计格式
        if usage is None:
            return None

        return {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens
        }

    @staticmethod
    def _handle_error(error):

        # 将底层异常转换为统一异常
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

        try:

            # 构建请求参数
            params = self._build_params(messages)

            # 允许单独指定温度
            if temperature is not None:
                params["temperature"] = temperature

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

        except (openai.APIError, httpx.HTTPError) as e:
            raise self._handle_error(e) from e    

    def stream_chat(
        self, messages
    ) -> Iterator[ChatResult]:

        try:

            # 建立流式连接
            stream = self.client.chat.completions.create(
                **self._build_params(messages),
                stream=True,
                stream_options={
                    "include_usage": True
                }
            )

            finished = False

            # 持续接收增量数据
            with stream:
                for chunk in stream:

                    usage = self._parse_usage(
                        chunk.usage
                    )

                    # Token统计数据块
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

            # 检查是否正常结束
            if not finished:
                raise LLMError("流式响应异常中断")

        except (openai.APIError, httpx.HTTPError) as e:
            raise self._handle_error(e) from e

    def close(self):

        # 释放HTTP客户端资源
        self.client.close()
