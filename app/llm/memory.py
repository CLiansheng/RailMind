from app.core.config import config


class SessionMemory:

    def __init__(
        self,
        max_history_turns: int = config.max_history_turns
    ):

        if max_history_turns < 0:
            raise ValueError("历史轮数不能小于0")

        # 最大历史问答轮数
        self.max_history_turns = max_history_turns

        # 保存所有会话
        self.sessions: dict[str, list[dict]] = {}

    def get_history(self, session_id: str) -> list[dict]:

        # 获取指定会话的历史记录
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

        # 获取或创建会话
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

        # 执行滑动窗口截断
        max_messages = self.max_history_turns * 2

        if len(history) > max_messages:
            del history[:len(history) - max_messages]

    def clear(self, session_id: str):

        # 清除指定会话
        self.sessions.pop(session_id, None)

    def clear_all(self):

        # 清除所有会话
        self.sessions.clear()