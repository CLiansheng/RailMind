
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

# RAG问答对象
pipeline = None

# 避免并发修改会话历史
pipeline_lock = Lock()


# =========================
# 请求数据结构
# =========================

class ChatRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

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

    global pipeline

    print("正在初始化RailMind RAG系统...")

    # 服务启动时加载检索模型与知识库
    pipeline = RAGPipeline()

    print("RailMind RAG系统初始化完成")

    try:
        yield

    finally:

        # 服务关闭时释放资源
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


# 允许本地Vue开发服务器访问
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

    # 检查模型服务端口是否可连接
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

        # 单用户场景下串行执行RAG
        with pipeline_lock:

            result = rag.ask(
                query=query,
                session_id=request.session_id,
                use_rewrite=request.use_rewrite
            )

        # 记录业务接口处理耗时
        elapsed = perf_counter() - start

        # 将NumPy等数据转换为JSON兼容格式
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
