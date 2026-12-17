import json
import time
import torch
import logging

from uuid import uuid4
from threading import Thread, Lock
from queue import Empty

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Literal

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer
)


# 定义 ASGI 应用与路由；需要由 Uvicorn 等服务器加载，本文件没有自行监听端口的入口。
app = FastAPI(title="RailMind Model Server")

# 本地模型配置
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)

# 模块导入时加载本地分词器和基础模型，因此服务就绪前需完成初始化。
# 当前未加载 LoRA Adapter；CUDA 用 float16，CPU 用 float32，权重缺失不自动下载。
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=DTYPE,
    local_files_only=True
).to(DEVICE)

model.eval()

# 防止多个请求同时占用GPU生成
generation_lock = Lock()

logger = logging.getLogger(__name__)

class Message(BaseModel):

    # 校验单条聊天消息；只接受三类角色和字符串内容，不支持图像或工具消息。
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):

    # HTTP 请求体校验与默认值；越界请求由 FastAPI/Pydantic 拒绝，进入推理前即报错。
    model: str = MODEL_ID

    messages: list[Message] = Field(min_length=1)

    temperature: float = Field(
        default=0.7, ge=0, le=2
    )

    top_p: float = Field(
        default=0.9, gt=0, le=1
    )

    max_tokens: int = Field(
        default=512, ge=1, le=1024
    )

    stream: bool = False

    stream_options: dict | None = None

    response_format: dict | None = None

def prepare_inputs(request: ChatRequest):

    # 输入已校验的请求对象；输出模型输入字典，主要张量形状 [1, L]，位于 DEVICE。
    # 服务端不保存历史：请求中的 messages 必须已包含本轮需要的历史和参考资料。
    # 将Pydantic对象转换为字典
    messages = [
        message.model_dump()
        for message in request.messages
    ]

    # 应用模型对应的对话模板
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # 模板展开后按实际 Token 数校验，超过 2048 就拒绝，不在这里静默截断。
    if inputs["input_ids"].shape[1] > 2048:
        raise HTTPException(
            status_code=400,
            detail="输入上下文过长"
        )

    return inputs.to(DEVICE)    

@torch.inference_mode()
def run_generate(request, inputs, streamer=None):

    # 执行一次自回归生成，返回形状 [T] 的新 Token 张量；T <= max_tokens。
    # inference_mode 禁用梯度记录，eval 则在加载时设置，两者作用不同。
    # temperature=0 时不采样，使用确定性的选词策略；正温度时启用随机采样参数。
    do_sample = request.temperature > 0

    # 生成参数
    kwargs = {
        **inputs,
        # 请求 max_tokens 映射为输出新增 Token 上限，不包含输入长度 L。
        "max_new_tokens": request.max_tokens,
        "do_sample": do_sample,
        "temperature": (
            request.temperature if do_sample else None
        ),
        "top_p": request.top_p if do_sample else None,
        "top_k": None if not do_sample else 50,
        # KV Cache 复用本次生成的注意力键值，不是跨请求的会话记忆。
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": False
    }

    # 流式生成
    if streamer is not None:
        kwargs["streamer"] = streamer

    # 锁使本进程生成串行执行（CPU/GPU 都适用），不是把多个请求合并成 batch。
    with generation_lock:
        output_ids = model.generate(**kwargs)

    # 因果语言模型输出通常为 [1, L+T]，前 L 个是输入，取第 0 行的新增部分 [T]。
    input_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0, input_length:]

    return new_tokens

def get_usage(inputs, new_tokens):

    # 直接按 Token 张量长度统计，不按解码后的字符数统计；输出可含随后被隐藏的特殊 Token。
    prompt_tokens = inputs["input_ids"].shape[1]
    completion_tokens = new_tokens.numel()

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    }


def get_finish_reason(request, new_tokens):

    # 先检查最后一个 Token 是否为 EOS，再检查长度上限；同时满足时返回 stop。
    # 获取模型结束符
    eos = model.generation_config.eos_token_id

    eos_ids = eos if isinstance(eos, list) else [eos]

    # 模型主动结束
    if new_tokens.numel() and new_tokens[-1].item() in eos_ids:
        return "stop"

    # 达到最大生成长度
    if new_tokens.numel() >= request.max_tokens:
        return "length"

    return "stop"

def stream_response(request, inputs):

    # 产出 SSE 文本事件；此分支供流式客户端使用，当前桌面 RAG 链路使用普通响应。
    # 隐藏输入提示词和特殊 Token；timeout 是等待流队列数据的超时，不是硬性取消推理。
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=120.0
    )

    result = {}

    # 后台线程生成并向 streamer 写入文本，当前生成器逐段读取；不是并行执行多个模型任务。
    def worker():
        try:
            result["tokens"] = run_generate(
                request, inputs, streamer
            )
        except Exception as e:
            logger.exception("模型生成失败")
            result["error"] = e
            streamer.end()

    thread = Thread(
        target=worker,
        daemon=True
    )

    thread.start()

    # 本次请求的基础信息
    metadata = {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_ID
    }

    # SSE 用 data: 开头及双换行分隔事件，JSON 内使用 choices/delta 表示增量。
    def make_chunk(delta, finish_reason=None):

        chunk = {
            **metadata,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason
            }]
        }

        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    # 首先返回助手角色
    yield make_chunk({"role": "assistant"})

    # 持续读取新生成的文本
    try:
        for text in streamer:

            if text:
                yield make_chunk({"content": text})

    # 超时结束响应不会主动终止后台生成线程；这与取消模型推理是两件事。
    except Empty:
        yield 'data: {"error":{"message":"模型生成超时"}}\n\n'
        return

    thread.join()

    # 检查生成是否失败
    if "error" in result:
        yield 'data: {"error":{"message":"模型生成失败"}}\n\n'
        return

    new_tokens = result["tokens"]

    # 返回生成结束信息
    yield make_chunk(
        {},
        get_finish_reason(request, new_tokens)
    )

    # 按需返回Token用量
    if (request.stream_options or {}).get("include_usage"):

        chunk = {
            **metadata,
            "choices": [],
            "usage": get_usage(inputs, new_tokens)
        }

        yield f"data: {json.dumps(chunk)}\n\n"

    # 发送流式结束标记
    yield "data: [DONE]\n\n"

@app.get("/health")
def health():

    # 返回服务/设备信息，不运行测试生成，也不报告是否有任务正在占用生成锁。
    return {
        "status": "ok",
        "model": MODEL_ID,
        "device": DEVICE
    }


@app.post("/v1/chat/completions")
def chat_completions(
    request: ChatRequest,
    authorization: str | None = Header(default=None)
):

    # 请求入口：鉴权和模型检查 -> 编码 -> 选择流式/普通生成 -> 封装兼容协议响应。
    # 本地开发身份验证
    if authorization != "Bearer local-dev":
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key"
        )

    # 检查模型名称
    if request.model != MODEL_ID:
        raise HTTPException(
            status_code=404,
            detail="Model not found"
        )

    # 暂不支持服务端JSON Schema约束
    if request.response_format:
        if request.response_format.get("type") != "text":
            raise HTTPException(
                status_code=400,
                detail="Unsupported response_format"
            )

    # 构建模型输入
    inputs = prepare_inputs(request)

    # 流式响应
    if request.stream:
        return StreamingResponse(
            stream_response(request, inputs),
            media_type="text/event-stream"
        )

    # 当前 RAG 客户端使用的普通路径：等待完整生成后一次返回 JSON。
    try:
        new_tokens = run_generate(request, inputs)
    except Exception:
        logger.exception("模型生成失败")
        raise HTTPException(
            status_code=500,
            detail="模型生成失败"
        )

    # 将 [T] 的 Token ID 解码为字符串，隐藏结束符等特殊 Token。
    reply = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    # 与 LLMClient 的 response.choices[0].message.content/usage/finish_reason 解析对应。
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": reply
            },
            "finish_reason": get_finish_reason(
                request, new_tokens
            )
        }],
        "usage": get_usage(inputs, new_tokens)
    }
