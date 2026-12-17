import os

from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# 以本文件位置定位根目录：parents[0]=core，parents[1]=app，parents[2]=RailMind。
# 不依赖启动命令的工作目录；ROOT_DIR 还被建库、训练等模块用于拼接数据路径。
ROOT_DIR = Path(__file__).resolve().parents[2]
# 读取根目录 .env，默认不覆盖进程中已存在的同名环境变量。
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Config:

    # dataclass 自动生成初始化等方法；frozen=True 禁止实例字段的普通赋值修改。
    # 配置来自环境变量字符串；本类负责转换类型，不进行完整的必填/数值范围校验。
    # API Key 在实例创建时由 default_factory 读取，repr=False 仅从自动生成的 repr 隐藏。
    # 这不等于加密，显式访问 api_key 或导出全部字段仍可能显示它。
    api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", ""),
        repr=False
    )

    # 客户端请求的服务地址与模型标识；这里不加载模型，也不启动模型服务。
    # 以下普通默认值在类定义执行时读取，而非每次访问 config 属性时重新读取。
    base_url: str = os.getenv("LLM_BASE_URL", "")
    model: str = os.getenv("LLM_MODEL", "")

    # 客户端默认生成参数；实际调用可以覆盖，例如 Pipeline 的回答请求指定 temperature=0。
    # temperature 调节采样分布，top_p 为核采样阈值，max_tokens 限制请求的输出长度。
    # 是否采样及如何使用参数由服务端实现决定；这里不是 ContextBuilder 的输入预算。
    temperature: float = float(
        os.getenv("LLM_TEMPERATURE", "0.7")
    )
    top_p: float = float(
        os.getenv("LLM_TOP_P", "0.9")
    )
    max_tokens: int = int(
        os.getenv("LLM_MAX_TOKENS", "512")
    )

    # HTTP 客户端请求超时配置（秒）；不是整个 RAG 流程的统一截止时间。
    timeout: float = float(
        os.getenv("LLM_TIMEOUT", "60")
    )
    # 客户端可重试错误的重试次数配置，不是所有异常都重试，也不是再次执行整条 RAG。
    max_retries: int = int(
        os.getenv("LLM_MAX_RETRIES", "2")
    )

    # SessionMemory 默认保存的完整问答轮数；不控制改写器的取历史轮数或上下文 Token 预算。
    max_history_turns: int = int(
        os.getenv("MAX_HISTORY_TURNS", "5")
    )


# 首次导入本模块时创建配置快照，后续普通导入复用该对象；修改 .env 不会自动热更新。
# 数字转换遇到非法字符串会在导入阶段抛错；环境变量缺失才使用上述默认字符串。
config = Config()
