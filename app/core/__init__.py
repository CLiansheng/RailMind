import os

from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv


# 获取项目根目录
ROOT_DIR = Path(__file__).resolve().parents[2]

# 加载根目录下的环境变量
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Config:

    # 大模型服务配置
    api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", ""),
        repr=False
    )

    base_url: str = os.getenv("LLM_BASE_URL", "")

    model: str = os.getenv("LLM_MODEL", "")

    # 生成参数
    temperature: float = float(
        os.getenv("LLM_TEMPERATURE", "0.7")
    )

    top_p: float = float(
        os.getenv("LLM_TOP_P", "0.9")
    )

    max_tokens: int = int(
        os.getenv("LLM_MAX_TOKENS", "512")
    )

    # 请求配置
    timeout: float = float(
        os.getenv("LLM_TIMEOUT", "60")
    )

    max_retries: int = int(
        os.getenv("LLM_MAX_RETRIES", "2")
    )

    # 历史对话管理
    max_history_turns: int = int(
        os.getenv("MAX_HISTORY_TURNS", "5")
    )


# 创建全局配置对象
config = Config()