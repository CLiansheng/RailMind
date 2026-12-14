import json
import random

from app.core.config import ROOT_DIR
from app.llm.client import LLMClient, LLMError
from app.llm.prompts import RAG_PROMPT


# 已有知识库文本
DOCUMENT_PATH = (
    ROOT_DIR / "data" / "indexes"
    / "railway" / "documents.json"
)

# 微调数据保存目录
OUTPUT_DIR = ROOT_DIR / "data" / "sft"

# 问答生成缓存
CACHE_PATH = OUTPUT_DIR / "qa_cache.json"

# 人工审核文件
REVIEW_PATH = OUTPUT_DIR / "review.json"

# 每份PDF抽取的Chunk数量
SAMPLES_PER_FILE = 8

# 固定随机种子
SEED = 42

# 按原始文件划分数据集
SPLIT_MAP = {
    "01": "train",
    "02": "train",
    "03": "train",
    "04": "validation",
    "05": "test"
}

# 用于自动构造问答候选
QA_PROMPT = """
你是一个监督微调数据集构建助手。

请根据提供的原始资料生成一个具体问题，
并从原文中提取能够直接回答该问题的证据。

要求：
1. 问题必须可以仅根据资料回答。
2. 问题应独立完整，不使用指代不明的代词。
3. evidence必须是原始资料中的连续文本。
4. 不得修改、总结或编造evidence。
5. 不得在问题中直接给出答案。
6. 只输出JSON，不输出其他内容。

输出格式：
{
    "question": "具体问题",
    "evidence": "原文中的答案片段"
}
""".strip()

def generate_qa(client, document):

    # 构建模型输入
    messages = [
        {
            "role": "system",
            "content": QA_PROMPT
        },
        {
            "role": "user",
            "content": document["text"]
        }
    ]

    try:

        # 调用本地Qwen生成问答
        response = client.chat(
            messages,
            temperature=0
        )

        content = response.content.strip()

        # 兼容Markdown JSON代码块
        if content.startswith("```"):
            content = "\n".join(
                content.splitlines()[1:-1]
            )

        result = json.loads(content)

        question = result["question"].strip()
        evidence = result["evidence"].strip()

        # 检查问题和答案是否为空
        if not question or not evidence:
            return None

        # 检查答案是否真实存在于原文
        if evidence not in document["text"]:
            return None

        return {
            "question": question,
            "evidence": evidence,
            "document": document
        }

    except (
        LLMError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError
    ):

        return None

def collect_qa():

    rng = random.Random(SEED)

    # 读取原始知识库
    with open(
        DOCUMENT_PATH, "r", encoding="utf-8"
    ) as f:
        documents = json.load(f)

    # 读取已有生成缓存
    cache = {}

    if CACHE_PATH.exists():
        with open(
            CACHE_PATH, "r", encoding="utf-8"
        ) as f:
            cache = json.load(f)

    groups = {
        "train": [],
        "validation": [],
        "test": []
    }

    client = LLMClient()

    try:

        for prefix, split in SPLIT_MAP.items():

            # 获取指定PDF的有效文本
            candidates = [
                doc for doc in documents
                if doc["source"].startswith(prefix)
                and len(doc["text"]) >= 60
            ]

            # 随机抽取部分Chunk
            selected = rng.sample(
                candidates,
                min(SAMPLES_PER_FILE, len(candidates))
            )

            for doc in selected:

                chunk_id = doc["chunk_id"]

                # 优先读取缓存
                if chunk_id in cache:
                    qa = cache[chunk_id]

                else:

                    # 自动生成问答
                    qa = generate_qa(client, doc)

                    if qa is None:
                        print("生成失败，跳过:", chunk_id)
                        continue

                    # 每生成一条立即保存缓存
                    cache[chunk_id] = qa

                    temp_path = CACHE_PATH.with_suffix(".tmp")

                    with open(
                        temp_path, "w", encoding="utf-8"
                    ) as f:
                        json.dump(
                            cache, f,
                            ensure_ascii=False,
                            indent=2
                        )

                    temp_path.replace(CACHE_PATH)

                groups[split].append(qa)

                print(split, qa["question"])

    finally:

        # 释放客户端
        client.close()

    return groups


def make_sample(
    question,
    documents,
    answer,
    split,
    sample_type
):

    # 构建与实际RAG一致的参考资料格式
    references = [
        {
            "编号": f"[{i}]",
            "来源": doc["source"],
            "页码": doc["page"],
            "内容": doc["text"]
        }
        for i, doc in enumerate(documents, start=1)
    ]

    user_data = {
        "参考资料": references,
        "用户问题": question
    }

    # 构建完整监督微调样本
    return {
        "split": split,
        "type": sample_type,
        "keep": True,
        "messages": [
            {
                "role": "system",
                "content": RAG_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    user_data,
                    ensure_ascii=False,
                    indent=2
                )
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]
    }    

def build_samples(groups):

    rng = random.Random(SEED)

    samples = []

    for split, items in groups.items():

        for i, item in enumerate(items):

            question = item["question"]
            evidence = item["evidence"]
            document = item["document"]

            # A：正常问答
            samples.append(
                make_sample(
                    question,
                    [document],
                    f"{evidence}[1]",
                    split,
                    "normal"
                )
            )

            # 在当前数据集中寻找其他资料
            others = [
                x for x in items
                if x["document"]["chunk_id"]
                != document["chunk_id"]
                and (
                    x["document"]["source"]
                    != document["source"]
                    or x["document"]["page"]
                    != document["page"]
                )
                and evidence not in x["document"]["text"]
            ]

            if not others:
                continue

            other = rng.choice(others)
            other_doc = other["document"]

            # B：增加干扰资料并调整引用位置
            if i % 2 == 0:

                docs = [other_doc, document]
                answer = f"{evidence}[2]"

            else:

                docs = [document, other_doc]
                answer = f"{evidence}[1]"

            samples.append(
                make_sample(
                    question,
                    docs,
                    answer,
                    split,
                    "distractor"
                )
            )

            # C：组合两个问题和对应资料
            samples.append(
                make_sample(
                    question + "\n另外，" + other["question"],
                    [document, other_doc],
                    evidence + "[1]\n"
                    + other["evidence"] + "[2]",
                    split,
                    "multi_source"
                )
            )

            # D：替换正确资料，构造拒答候选
            samples.append(
                make_sample(
                    question,
                    [other_doc],
                    "当前参考资料不足以回答该问题。",
                    split,
                    "refusal"
                )
            )

    return samples    



def save_draft():

    # 防止覆盖人工审核结果
    if REVIEW_PATH.exists():
        raise FileExistsError(
            "review.json已存在，请先检查已有数据"
        )

    groups = collect_qa()

    samples = build_samples(groups)

    # 保存待审核数据
    with open(
        REVIEW_PATH, "w", encoding="utf-8"
    ) as f:

        json.dump(
            samples,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("候选样本总数:", len(samples))


def export_dataset():

    # 读取已经人工审核的数据
    with open(
        REVIEW_PATH, "r", encoding="utf-8"
    ) as f:
        samples = json.load(f)

    for split in [
        "train", "validation", "test"
    ]:

        # 筛选当前数据集的有效样本
        selected = [
            sample for sample in samples
            if sample["split"] == split
            and sample["keep"]
        ]

        if not selected:
            raise ValueError(f"{split}没有有效样本")

        # 保存为JSONL格式
        with open(
            OUTPUT_DIR / f"{split}.jsonl",
            "w",
            encoding="utf-8"
        ) as f:

            for sample in selected:

                record = {
                    "messages": sample["messages"]
                }

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"{split}: {len(selected)}条")    

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--export",
        action="store_true"
    )

    args = parser.parse_args()

    # 创建输出目录
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.export:

        # 审核后导出正式数据
        export_dataset()

    else:

        # 自动生成候选训练样本
        save_draft()        