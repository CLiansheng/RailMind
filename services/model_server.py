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


app = FastAPI(title="RailMind Model Server")

# 本地模型配置
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)

# 加载已经缓存的模型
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

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):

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

    # 限制输入长度
    if inputs["input_ids"].shape[1] > 2048:
        raise HTTPException(
            status_code=400,
            detail="输入上下文过长"
        )

    return inputs.to(DEVICE)    

@torch.inference_mode()
def run_generate(request, inputs, streamer=None):

    # 是否使用随机采样
    do_sample = request.temperature > 0

    # 生成参数
    kwargs = {
        **inputs,
        "max_new_tokens": request.max_tokens,
        "do_sample": do_sample,
        "temperature": (
            request.temperature if do_sample else None
        ),
        "top_p": request.top_p if do_sample else None,
        "top_k": None if not do_sample else 50,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": False
    }

    # 流式生成
    if streamer is not None:
        kwargs["streamer"] = streamer

    # 同一时间只执行一个生成任务
    with generation_lock:
        output_ids = model.generate(**kwargs)

    # 截取新生成的Token
    input_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0, input_length:]

    return new_tokens

def get_usage(inputs, new_tokens):

    # 统计输入与输出Token数量
    prompt_tokens = inputs["input_ids"].shape[1]
    completion_tokens = new_tokens.numel()

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    }


def get_finish_reason(request, new_tokens):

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

    # 创建文本流迭代器
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=120.0
    )

    result = {}

    # 在独立线程中执行模型生成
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

    # 构建SSE响应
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

    # 服务健康检查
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

    # 普通响应
    try:
        new_tokens = run_generate(request, inputs)
    except Exception:
        logger.exception("模型生成失败")
        raise HTTPException(
            status_code=500,
            detail="模型生成失败"
        )

    reply = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    # 返回OpenAI兼容格式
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