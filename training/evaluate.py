import re
import json
import torch

from collections import Counter
from contextlib import nullcontext
from statistics import mean
from time import perf_counter

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

from app.core.config import ROOT_DIR


# 基础模型路径
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# 微调权重路径
ADAPTER_DIR = (
    ROOT_DIR / "outputs" / "lora" / "best_adapter"
)

# 独立测试集
TEST_PATH = ROOT_DIR / "data" / "sft" / "test.jsonl"

# 实验结果保存路径
OUTPUT_DIR = ROOT_DIR / "outputs" / "lora"

# 标准拒答文本
REFUSAL = "当前参考资料不足以回答该问题。"

@torch.inference_mode()
def generate_answer(model, tokenizer, messages):

    # 构建模型输入
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to("cuda")

    input_length = inputs["input_ids"].shape[1]

    # 开始计时
    torch.cuda.synchronize()
    start = perf_counter()

    # 使用贪心解码生成答案
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id
    )

    torch.cuda.synchronize()

    latency = perf_counter() - start

    # 仅保留新生成的Token
    generated_ids = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    return answer, latency, len(generated_ids)

    
def extract_citations(text):

    # 提取所有引用编号
    return {
        int(n)
        for n in re.findall(r"\[(\d+)\]", text)
    }


def normalize(text):

    # 去除引用编号、空白和标点
    text = re.sub(r"\[\d+\]", "", text)

    return "".join(
        ch.lower()
        for ch in text
        if ch.isalnum()
    )


def character_f1(prediction, reference):

    # 获取预测答案和标准答案的字符
    pred = normalize(prediction)
    gold = normalize(reference)

    if not pred or not gold:
        return float(pred == gold)

    # 统计共同字符数量
    common = Counter(pred) & Counter(gold)
    overlap = sum(common.values())

    precision = overlap / len(pred)
    recall = overlap / len(gold)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def evaluate_answer(answer, reference, user_data):

    # 获取模型引用及标准引用
    predicted_ids = extract_citations(answer)
    expected_ids = extract_citations(reference)

    # 获取参考资料的合法编号
    valid_ids = {
        int(doc["编号"].strip("[]"))
        for doc in user_data["参考资料"]
    }

    # 判断是否为拒答样本
    expected_refusal = (
        normalize(reference) == normalize(REFUSAL)
    )

    predicted_refusal = (
        normalize(answer) == normalize(REFUSAL)
    )

    return {
        "expected_refusal": expected_refusal,
        "predicted_refusal": predicted_refusal,

        "refusal_correct": (
            expected_refusal == predicted_refusal
        ),

        "has_citation": bool(predicted_ids),

        "citation_valid": (
            bool(predicted_ids)
            and predicted_ids.issubset(valid_ids)
        ),

        "citation_exact": (
            predicted_ids == expected_ids
        ),

        "answer_f1": character_f1(
            answer, reference
        )
    }    

def run_experiment(
    model,
    tokenizer,
    dataset,
    experiment
):

    records = []

    # 控制是否启用LoRA
    context = (
        model.disable_adapter()
        if experiment == "E0_baseline"
        else nullcontext()
    )

    with context:

        # 预热模型，不计入实验耗时
        generate_answer(
            model,
            tokenizer,
            dataset[0]["messages"][:-1]
        )

        for i, sample in enumerate(dataset):

            messages = sample["messages"]

            # 最后一条消息是标准答案
            reference = messages[-1]["content"]

            # 读取参考资料及用户问题
            user_data = json.loads(
                messages[-2]["content"]
            )

            # 生成回答，不输入标准答案
            answer, latency, tokens = generate_answer(
                model,
                tokenizer,
                messages[:-1]
            )

            # 计算评价指标
            metrics = evaluate_answer(
                answer,
                reference,
                user_data
            )

            records.append({
                "id": i,
                "experiment": experiment,
                "question": user_data["用户问题"],
                "references": user_data["参考资料"],
                "reference_answer": reference,
                "generated_answer": answer,
                "latency": latency,
                "generated_tokens": tokens,
                **metrics
            })

            print(f"\n===== {experiment} / {i + 1} =====")
            print("问题:", user_data["用户问题"])
            print("标准答案:", reference)
            print("模型回答:", answer)
            print("评价指标:", metrics)

    return records    

def summarize(records):

    # 区分正常问答和拒答样本
    answerable = [
        x for x in records
        if not x["expected_refusal"]
    ]

    refusal_samples = [
        x for x in records
        if x["expected_refusal"]
    ]

    # 防止某类样本为空
    def avg(items, key):
        return (
            mean(x[key] for x in items)
            if items else None
        )

    return {
        "samples": len(records),

        "citation_validity": avg(
            answerable, "citation_valid"
        ),

        "citation_exact_match": avg(
            answerable, "citation_exact"
        ),

        "refusal_accuracy": avg(
            records, "refusal_correct"
        ),

        "refusal_recall": avg(
            refusal_samples, "predicted_refusal"
        ),

        "false_refusal_rate": avg(
            answerable, "predicted_refusal"
        ),

        "answer_f1": avg(
            answerable, "answer_f1"
        ),

        "avg_latency": avg(
            records, "latency"
        ),

        "avg_generated_tokens": avg(
            records, "generated_tokens"
        )
    }    

def main():

    # 加载独立测试集
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        dataset = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if not dataset:
        raise ValueError("测试集为空")

    # 加载Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    # 设置Padding Token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 根据GPU选择推理精度
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    # 加载原始模型
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        local_files_only=True
    ).to("cuda")

    # 加载训练好的LoRA权重
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR),
        is_trainable=False
    )

    model.eval()

    # E0：原始模型
    baseline = run_experiment(
        model,
        tokenizer,
        dataset,
        "E0_baseline"
    )

    # E1：微调后的模型
    finetuned = run_experiment(
        model,
        tokenizer,
        dataset,
        "E1_lora"
    )

    # 汇总实验结果
    summary = {
        "E0_baseline": summarize(baseline),
        "E1_lora": summarize(finetuned)
    }

    # 保存详细问答结果
    with open(
        OUTPUT_DIR / "evaluation_details.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            baseline + finetuned,
            f,
            ensure_ascii=False,
            indent=2
        )

    # 保存汇总指标
    with open(
        OUTPUT_DIR / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== 微调前后对照实验 =====")
    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ))


if __name__ == "__main__":
    main()    