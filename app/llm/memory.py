from app.core.config import config


class SessionMemory:

    # 应用层短期会话记忆：使用进程内字典保存最近问答，不写磁盘、不更新模型权重。
    # 服务重启或实例销毁后历史不保留；不在本类内加锁，并发访问由调用方协调。
    def __init__(
        self,
        max_history_turns: int = config.max_history_turns
    ):

        if max_history_turns < 0:
            raise ValueError("历史轮数不能小于0")

        # 每轮为 user/assistant 两条消息；默认来自配置（环境变量缺省时为 5 轮）。
        # 0 表示不保留历史；按轮数限制，不按 Token 数限制，也不自动生成摘要。
        self.max_history_turns = max_history_turns

        # session_id -> 按时间顺序排列的消息列表；不同 key 分开存储，相同 key 共享历史。
        # 本类不验证用户身份，也不限制会话总数或自动清理过期会话。
        self.sessions: dict[str, list[dict]] = {}

    def get_history(self, session_id: str) -> list[dict]:

        # 输入会话标识，输出新的列表和各消息的浅拷贝；不存在的会话返回 []，不创建记录。
        # 当前消息字段为字符串，调用方修改返回列表/消息字段不会直接改写存储的历史。
        return [
            message.copy()
            for message in self.sessions.get(session_id, [])
        ]

    def add_turn(
        self,
        session_id: str,
        user_input: str,
        assistant_reply: str
    ):

        # 输入本轮原始问题和最终回答字符串，无返回值；每次完整追加两条消息。
        # setdefault 在 key 缺失时创建空列表，返回字典中实际保存的列表引用。
        history = self.sessions.setdefault(
            session_id, []
        )

        # 保存本轮完整问答
        history.extend([
            {
                "role": "user",
                "content": user_input
            },
            {
                "role": "assistant",
                "content": assistant_reply
            }
        ])

        # 只保留最近 max_history_turns 轮，删除最早的消息；不是随机删，也不是保留摘要。
        max_messages = self.max_history_turns * 2

        if len(history) > max_messages:
            # 原地删除，因此 self.sessions 中同一个列表同步变化；上限为 0 时删掉全部消息。
            del history[:len(history) - max_messages]

    def clear(self, session_id: str):

        # 删除该会话的整个记录；默认值 None 使不存在的 key 也不会抛 KeyError。
        self.sessions.pop(session_id, None)

    def clear_all(self):

        # 清除所有会话
        self.sessions.clear()
