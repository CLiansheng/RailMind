from app.llm.client import LLMClient
from app.llm.memory import SessionMemory
from app.llm.prompts import build_messages
from app.llm.schemas import classify_intent


client = LLMClient()

memory = SessionMemory()

def test_chat():

    print("\n===== 普通问答测试 =====")

    session_id = "session_001"

    question = "记住，我的名字叫星河。"

    # 获取历史对话
    history = memory.get_history(session_id)

    # 构建完整输入
    messages = build_messages(question, history)

    # 调用大模型
    result = client.chat(messages)

    print("User:", question)
    print("Assistant:", result.content)
    print("Usage:", result.usage)
    print("Finish Reason:", result.finish_reason)

    # 检查回答是否为空
    assert result.content.strip()

    # 保存本轮对话
    memory.add_turn(
        session_id,
        question,
        result.content
    )

def test_stream_chat():

    print("\n===== 流式问答与记忆测试 =====")

    session_id = "session_001"

    question = "我叫什么名字？"

    # 读取上一轮的历史对话
    history = memory.get_history(session_id)

    messages = build_messages(question, history)

    print("User:", question)
    print("Assistant: ", end="", flush=True)

    full_reply = ""
    usage = None
    finish_reason = None

    # 持续接收生成内容
    for chunk in client.stream_chat(messages):

        print(chunk.content, end="", flush=True)

        full_reply += chunk.content

        if chunk.usage is not None:
            usage = chunk.usage

        if chunk.finish_reason is not None:
            finish_reason = chunk.finish_reason

    print("\nUsage:", usage)
    print("Finish Reason:", finish_reason)

    # 验证流式回答
    assert full_reply.strip()

    # 保存完整问答
    memory.add_turn(
        session_id,
        question,
        full_reply
    )

    print("记忆测试:", "通过" if "星河" in full_reply else "需要检查")

def test_memory():

    print("\n===== Memory 测试 =====")

    # 验证两个会话互不影响
    assert len(memory.get_history("session_001")) > 0

    assert memory.get_history("session_002") == []

    print("会话隔离：通过")

    # 创建独立的测试记忆对象
    test_mem = SessionMemory(max_history_turns=2)

    for i in range(5):

        test_mem.add_turn(
            "test",
            f"问题{i}",
            f"回答{i}"
        )

    history = test_mem.get_history("test")

    # 只保留最近两轮问答
    assert len(history) == 4
    assert history[0]["content"] == "问题3"

    print("滑动窗口：通过")

    # 测试清空历史
    test_mem.clear("test")

    assert test_mem.get_history("test") == []

    print("清空历史：通过")    

def test_structured_output():

    print("\n===== 结构化输出测试 =====")

    cases = [
        ("高铁列车如何进行制动？", "railway_knowledge"),
        ("你好，你是谁？", "general_chat"),
        ("铁路车站如何进行调度？", "railway_knowledge")
    ]

    for question, expected in cases:

        # 调用大模型识别意图
        result = classify_intent(client, question)

        print("\nQuestion:", question)

        # 输出结构化JSON
        print(
            result.model_dump_json(indent=4)
        )

        # 检查意图分类结果
        if result.intent == expected:
            print("意图识别：通过")
        else:
            print("意图识别：需要检查")    

if __name__ == "__main__":

    try:

        # 依次执行所有测试
        test_chat()

        test_stream_chat()

        test_memory()

        test_structured_output()

        print("\n===== 全部测试执行完毕 =====")

    finally:

        # 释放HTTP连接
        client.close()            