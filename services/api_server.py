
import logging
import socket
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.rag.pipeline import RAGPipeline
from app.llm.client import LLMError


# 日志配置
logger = logging.getLogger("uvicorn.error")

# 本进程共享的 RAG 对象，由 lifespan 初始化；不是每个请求创建一次。
pipeline = None

# 本进程全局锁：问答、读取历史、清空历史共用；不同 session 也会互相等待。
# 不提供跨进程同步，多 worker 下各自拥有 pipeline、锁和内存历史。
pipeline_lock = Lock()


# =========================
# 请求数据结构
# =========================

class ChatRequest(BaseModel):

    # 请求 JSON 的输入校验，query 长度限制按字符串字符计，不是模型 Token 数。
    query: str = Field(
        min_length=1,
        max_length=2000
    )

    # 会话标识用于选择历史，不是身份凭据；未传入时共用 default 会话。
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=80
    )

    use_rewrite: bool = True


class ClearRequest(BaseModel):

    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=80
    )


# =========================
# 服务生命周期
# =========================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # yield 前执行启动初始化，yield 后的 finally 执行正常生命周期退出时的清理。
    # 创建 RAGPipeline 会加载检索组件，但不会在此启动独立 Qwen 模型服务。
    global pipeline

    print("正在初始化RailMind RAG系统...")

    # 服务启动时加载检索模型与知识库
    pipeline = RAGPipeline()

    print("RailMind RAG系统初始化完成")

    try:
        yield

    finally:

        # 关闭 Pipeline 的 HTTP 客户端并清空引用；不会停止另一进程的模型服务。
        if pipeline is not None:
            pipeline.close()
            pipeline = None

        print("RailMind业务服务已关闭")


# =========================
# 创建FastAPI应用
# =========================

app = FastAPI(
    title="RailMind API",
    description="铁路智能知识问答服务",
    version="1.0.0",
    lifespan=lifespan
)


# 浏览器跨源访问策略，允许列出的本地开发来源；CORS 不是用户鉴权或访问控制替代品。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# =========================
# 工具函数
# =========================

def check_model_server():

    # 仅做 TCP 端口探测，不请求 /health、不验证模型身份，也不保证生成接口可用。
    # 固定探测 127.0.0.1:8001，未从 LLM_BASE_URL 解析目标；修改部署时需保持一致。
    try:
        with socket.create_connection(
            ("127.0.0.1", 8001),
            timeout=1.0
        ):
            return True

    except OSError:
        return False


def get_pipeline():

    # 检查RAG系统是否初始化
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG系统尚未初始化"
        )

    return pipeline


# =========================
# 服务状态接口
# =========================

@app.get("/api/health")
def health():

    # 返回状态字典；unavailable 是响应体字段，本接口未因此设置 HTTP 503。
    rag_ready = pipeline is not None
    model_reachable = check_model_server()

    return {
        "status": (
            "ready"
            if rag_ready and model_reachable
            else "unavailable"
        ),
        "rag_ready": rag_ready,
        "model_server_reachable": model_reachable,
        "model": "Qwen2.5-1.5B-Instruct",
        "service": "RailMind",
        "version": "1.0.0"
    }


# =========================
# RAG问答接口
# =========================

@app.post("/api/chat")
def chat(request: ChatRequest):

    # 输入经 Pydantic 校验的请求；输出一次性 JSON，不采用 SSE/流式响应。
    rag = get_pipeline()

    query = request.query.strip()

    # 拒绝纯空白输入
    if not query:
        raise HTTPException(
            status_code=400,
            detail="问题不能为空"
        )

    # 检查模型服务
    if not check_model_server():
        raise HTTPException(
            status_code=503,
            detail="Qwen模型服务尚未启动"
        )

    start = perf_counter()

    try:

        # 整个 ask 流程持锁，防止共享状态交错；此锁也限制不同会话的并发问答吞吐。
        with pipeline_lock:

            result = rag.ask(
                query=query,
                session_id=request.session_id,
                use_rewrite=request.use_rewrite
            )

        # 包含等待 pipeline_lock 和 ask 执行的耗时，不包含前面的端口探测与后面的编码。
        # 与 result 中的 latency 不同，后者在 ask 内部开始计时，不含这次等锁时间。
        elapsed = perf_counter() - start

        # 将 NumPy 标量/数组转成原生数值/列表，避免 JSON 序列化失败。
        # jsonable_encoder 返回兼容数据结构，最终 JSON 响应由 FastAPI 处理。
        # success=True 表示流程正常返回，不代表答案经过事实验证或没有 warnings。
        return jsonable_encoder(
            {
                "success": True,
                "session_id": request.session_id,
                **result,
                "elapsed_seconds": round(elapsed, 3)
            },
            custom_encoder={
                np.generic: lambda x: x.item(),
                np.ndarray: lambda x: x.tolist()
            }
        )

    # 内部保留堆栈日志，对前端返回统一 HTTP 错误；错误并非 success=True 的结果包。
    except LLMError:

        logger.exception("模型调用失败")

        raise HTTPException(
            status_code=502,
            detail="大模型调用失败，请检查模型服务"
        )

    except ValueError:

        logger.exception("问答输入处理失败")

        raise HTTPException(
            status_code=400,
            detail="输入或上下文长度不符合要求"
        )

    except Exception:

        logger.exception("RAG问答执行失败")

        raise HTTPException(
            status_code=500,
            detail="RAG问答执行失败，请检查后端日志"
        )


# =========================
# 历史对话接口
# =========================

@app.get("/api/history/{session_id}")
def history(session_id: str):

    # session_id 来自 URL 路径；返回该会话的历史副本，不存在时 messages 为 []。
    rag = get_pipeline()

    # 读取会话历史
    with pipeline_lock:
        messages = rag.memory.get_history(
            session_id
        )

    return {
        "success": True,
        "session_id": session_id,
        "messages": messages
    }


# =========================
# 清空对话接口
# =========================

@app.post("/api/clear")
def clear(request: ClearRequest):

    # session_id 来自 JSON 请求体；只清除会话历史，不删除文档、向量或模型。
    rag = get_pipeline()

    # 清空指定会话的历史
    with pipeline_lock:
        rag.clear_history(
            request.session_id
        )

    return {
        "success": True,
        "session_id": request.session_id,
        "message": "历史对话已清空"
    }
