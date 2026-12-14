import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import Config

config = Config()

# 根据设备选择计算精度
dtype = (
    torch.float16
    if config.device == "cuda"
    else torch.float32
)

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    config.llm_model
)

# 加载预训练指令模型
model = AutoModelForCausalLM.from_pretrained(
    config.llm_model,
    dtype=dtype
).to(config.device)

# 切换至推理模式
model.eval()

@torch.inference_mode()
def generate_reply(messages):

    # 复制对话，避免修改原始历史
    context = messages.copy()

    # 将对话转换为模型输入
    while True:

        inputs = tokenizer.apply_chat_template(
            context,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # 限制上下文长度
        if inputs["input_ids"].shape[1] <= 2048:
            break

        # 删除最早的一轮问答
        if len(context) > 2:
            del context[1:3]
        else:
            raise ValueError("当前问题过长")

    inputs = inputs.to(config.device)

    # 自回归生成回答
    output_ids = model.generate(
        **inputs,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        do_sample=True,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id
    )

    # 去除原始输入部分
    input_length = inputs["input_ids"].shape[1]

    new_tokens = output_ids[:, input_length:]

    # 将生成的Token还原为文本
    reply = tokenizer.decode(
        new_tokens[0],
        skip_special_tokens=True
    )

    return reply

def main():

    # 初始化系统提示词
    system_message = {
        "role": "system",
        "content": (
            "你是RailMind铁路知识助手，"
            "请使用中文准确、简洁地回答问题。"
            "如果不知道答案，请明确说明。"
        )
    }

    # 初始化对话历史
    messages = [system_message]

    print("===== RailMind Local Chat =====")
    print("输入 clear 清空对话")
    print("输入 exit 退出程序")

    while True:

        user_input = input("\nUser: ").strip()

        # 退出程序
        if user_input == "exit":
            break

        # 清空历史对话
        if user_input == "clear":
            messages = [system_message]
            print("History cleared.")
            continue

        if not user_input:
            continue

        # 构建本轮对话
        current_messages = messages + [{
            "role": "user",
            "content": user_input
        }]

        # 调用模型生成回答
        try:
            reply = generate_reply(current_messages)
        except ValueError as e:
            print(e)
            continue

        print(f"\nAssistant: {reply}")

        # 保存用户问题与助手回答
        messages = current_messages + [{
            "role": "assistant",
            "content": reply
        }]


if __name__ == "__main__":
    main()