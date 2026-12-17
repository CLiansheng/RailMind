import re
import json

from transformers import AutoTokenizer

from app.llm.prompts import RAG_PROMPT


class ContextBuilder:

    # 按输入 Token 预算组织最终问答消息，并提供回答引用编号检查；不执行模型生成。
    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        max_input_tokens=2048
    ):

        # 仅加载生成模型对应的分词器，不加载模型权重；要求本地已有相关文件。
        # 更换服务端模型/聊天模板时应同步这里，否则 Token 统计口径可能不一致。
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True
        )

        # 项目为输入设置的预算，不代表模型最大上下文长度，也不包含未来生成的答案。
        self.max_input_tokens = max_input_tokens

    def count_tokens(self, messages: list[dict]) -> int:

        # 输入消息列表，返回应用聊天模板后的 Token 数，包括角色标记和生成起始标记。
        # 使用与模型服务器相同的对话模板
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True
        )

        # 单条对话且未指定 return_tensors，此处 input_ids 是长度为 L 的 Token ID 列表。
        return len(inputs["input_ids"])

    def build_messages(
        self,
        query: str,
        history: list[dict],
        sources: list[dict],
        rewritten_query: str | None = None
    ) -> list[dict]:

        # 只构造消息，不筛选资料/历史，不执行长度校验；筛选由 build() 负责。
        # 模型看到引用编号、来源、页码和正文；不把检索分数等全部内部字段写入提示词。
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

        # 原问题始终保留；改写不同于原问题时作为补充，避免删减历史后指代再次不清。
        if rewritten_query and rewritten_query != query:
            user_data["问题补充说明"] = rewritten_query

        user_content = json.dumps(
            user_data,
            ensure_ascii=False,
            indent=2
        )

        # 历史作为外层 user/assistant 消息展开，区别于改写模块将历史嵌入 JSON。
        # 最后一条 user 的 content 是 JSON 字符串，不是直接传入 Python 字典。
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

        # 输入原问题、按重排结果排序的候选、历史及可选改写；返回 messages/sources/输入长度。
        # 选择优先级：基础提示与问题 -> 完整资料片段 -> 最近的完整历史轮次。
        # 新建列表及候选字典，不裁剪或改写输入 documents/history 本身。
        history = history or []

        selected_docs = []
        selected_history = []

        # 即使不含资料/历史也必须容纳 system、原问题、可选改写、JSON 和聊天模板开销。
        # 报错文本虽称用户问题超长，但检查的是这一整套基础输入。
        messages = self.build_messages(
            query, [], [], rewritten_query
        )

        if self.count_tokens(messages) > self.max_input_tokens:
            raise ValueError("用户问题超过输入长度限制")

        # 优先添加重排序后的相关文档
        for doc in documents:

            # 引用编号在本次上下文内从 1 连续分配，不等于 chunk_id 或 FAISS id。
            candidate = {
                **doc,
                "citation_id": len(selected_docs) + 1
            }

            temp_docs = selected_docs + [candidate]

            messages = self.build_messages(
                query, [], temp_docs, rewritten_query
            )

            # 完整加入或跳过该片段，不截断正文；过长时仍继续尝试后续更短片段。
            if self.count_tokens(messages) <= self.max_input_tokens:
                selected_docs.append(candidate)

        # 假定历史按 user/assistant 成对排列；从尾部每次取两条，优先保留最近轮次。
        for i in range(len(history) - 2, -1, -2):

            # 更旧的一轮放到前面，保证最终模型看到的历史仍然按时间正序排列。
            temp_history = (
                history[i:i + 2] + selected_history
            )

            messages = self.build_messages(
                query,
                temp_history,
                selected_docs,
                rewritten_query
            )

            # 历史采用 break：一轮放不下就停止，不再跳过它尝试更旧轮次。
            # 资料已优先占据预算，此处不会删资料来给历史腾出空间。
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

        # 输入答案及本轮资料列表，输出合法引用资料、无效编号和是否存在合法引用。
        # 只检查编号，不验证答案事实或资料是否支持结论；不修改回答内容。
        # 匹配 [1] 这种单编号形式并去重，不识别 [1,2] 或 [1-3] 等写法。
        citation_ids = {
            int(n)
            for n in re.findall(r"\[(\d+)\]", answer)
        }

        # 获取合法的资料编号
        valid_ids = {
            doc["citation_id"]
            for doc in sources
        }

        # 按 sources 原顺序返回被引用的资料，不按引用在答案中首次出现的顺序排列。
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
