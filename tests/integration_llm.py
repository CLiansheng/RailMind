from app.llm.client import LLMClient
from app.llm.memory import SessionMemory
from app.llm.prompts import build_messages
from app.llm.schemas import classify_intent


# 集成验证脚本：复用真实客户端和记忆对象，不是隔离的 mock 单元测试。
# 导入文件就会创建客户端（此处尚未发起生成请求）；直接运行时按底部顺序调用各函数。
client = LLMClient()

memory = SessionMemory()

def test_chat():

    # 真实非流式调用：建立 session_001 第一轮历史，供下面的流式记忆示例继续使用。
    # 使用通用提示词，不经过 RAG 检索或引用检查；函数无返回值，打印结果并更新共享历史。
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

    # 只断言存在非空文本，不验证模型是否正确复述姓名或输出是否符合领域规则。
    assert result.content.strip()

    # 保存本轮对话
    memory.add_turn(
        session_id,
        question,
        result.content
    )

def test_stream_chat():

    # 依赖 test_chat 先执行，单独执行时可能没有姓名信息；控制台流式不等于前端已接入流式。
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

    # 每个 chunk 是 ChatResult 增量；立即打印并拼接，usage/finish_reason 可能分开到达。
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

    # 姓名检查只是打印，不会因未包含姓名而抛断言；简单子串命中也不等于回答语义正确。
    print("记忆测试:", "通过" if "星河" in full_reply else "需要检查")

def test_memory():

    # 此函数本身不调用模型；前两项依赖共享 memory 已由前面的测试填充。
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

    # 添加 5 轮（编号 0~4）后仅保留编号 3、4，共 4 条消息；检测数量与窗口起点。
    assert len(history) == 4
    assert history[0]["content"] == "问题3"

    print("滑动窗口：通过")

    # 测试清空历史
    test_mem.clear("test")

    assert test_mem.get_history("test") == []

    print("清空历史：通过")

def test_structured_output():

    # 独立验证尚未接入主流程的分类能力；每个案例会调用模型，格式失败时可再生成一次。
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

        # 语义标签不符仅打印提示，不使脚本失败；解析/结构校验失败仍可能抛出异常。
        if result.intent == expected:
            print("意图识别：通过")
        else:
            print("意图识别：需要检查")

if __name__ == "__main__":

    try:

        # 顺序有依赖，不应把这四个函数视为可任意顺序执行的独立测试。
        test_chat()

        test_stream_chat()

        test_memory()

        test_structured_output()

        # 执行完毕不等于所有语义检查通过，需结合上面的“需要检查”输出判断。
        print("\n===== 全部测试执行完毕 =====")

    finally:

        # 释放HTTP连接
        client.close()
