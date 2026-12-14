import re
import json

from transformers import AutoTokenizer

from app.llm.prompts import RAG_PROMPT


class ContextBuilder:

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        max_input_tokens=2048
    ):

        # 加载Qwen对应的Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True
        )

        # 最大输入Token数量
        self.max_input_tokens = max_input_tokens

    def count_tokens(self, messages: list[dict]) -> int:

        # 使用与模型服务器相同的对话模板
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True
        )

        return len(inputs["input_ids"])
    
    def build_messages(
        self,
        query: str,
        history: list[dict],
        sources: list[dict],
        rewritten_query: str | None = None
    ) -> list[dict]:

        # 组织参考资料
        references = [
            {
                "编号": f"[{doc['citation_id']}]",
                "来源": doc["source"],
                "页码": doc["page"],
                "内容": doc["text"]
            }
            for doc in sources
        ]

        # 组织最终输入内容
        user_data = {
            "参考资料": references,
            "用户问题": query
        }

        # 保留查询改写后的语义
        if rewritten_query and rewritten_query != query:
            user_data["问题补充说明"] = rewritten_query

        user_content = json.dumps(
            user_data,
            ensure_ascii=False,
            indent=2
        )

        # 构建完整对话输入
        return [
            {
                "role": "system",
                "content": RAG_PROMPT
            },
            *history,
            {
                "role": "user",
                "content": user_content
            }
        ]

    def build(
        self,
        query: str,
        documents: list[dict],
        history: list[dict] | None = None,
        rewritten_query: str | None = None
    ) -> dict:

        history = history or []

        selected_docs = []
        selected_history = []

        # 检查基础提示词和用户问题的长度
        messages = self.build_messages(
            query, [], [], rewritten_query
        )

        if self.count_tokens(messages) > self.max_input_tokens:
            raise ValueError("用户问题超过输入长度限制")

        # 优先添加重排序后的相关文档
        for doc in documents:

            candidate = {
                **doc,
                "citation_id": len(selected_docs) + 1
            }

            temp_docs = selected_docs + [candidate]

            messages = self.build_messages(
                query, [], temp_docs, rewritten_query
            )

            # 只保留符合Token预算的文档
            if self.count_tokens(messages) <= self.max_input_tokens:
                selected_docs.append(candidate)

        # 从最近一轮开始添加历史对话
        for i in range(len(history) - 2, -1, -2):

            temp_history = (
                history[i:i + 2] + selected_history
            )

            messages = self.build_messages(
                query,
                temp_history,
                selected_docs,
                rewritten_query
            )

            # 空间不足时停止添加旧历史
            if self.count_tokens(messages) > self.max_input_tokens:
                break

            selected_history = temp_history

        # 构建最终模型输入
        messages = self.build_messages(
            query,
            selected_history,
            selected_docs,
            rewritten_query
        )

        return {
            "messages": messages,
            "sources": selected_docs,
            "input_tokens": self.count_tokens(messages)
        }

    @staticmethod
    def check_citations(
        answer: str,
        sources: list[dict]
    ) -> dict:

        # 提取模型回答中的引用编号
        citation_ids = {
            int(n)
            for n in re.findall(r"\[(\d+)\]", answer)
        }

        # 获取合法的资料编号
        valid_ids = {
            doc["citation_id"]
            for doc in sources
        }

        # 获取实际被引用的资料
        cited_sources = [
            doc for doc in sources
            if doc["citation_id"] in citation_ids
        ]

        # 检查是否存在编造的编号
        invalid_ids = citation_ids - valid_ids

        return {
            "cited_sources": cited_sources,
            "invalid_ids": sorted(invalid_ids),
            "has_citations": bool(cited_sources)
        }        