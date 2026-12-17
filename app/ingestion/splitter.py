from langchain_text_splitters import (RecursiveCharacterTextSplitter)

class DocumentSplitter:

    # 将 Cleaner 输出的页面拆成检索片段；切分由库实现，本类负责配置和元数据封装。
    def __init__(
        self,
        chunk_size: int = 350,
        chunk_overlap: int = 50
    ):

        # chunk_size 是片段长度预算，chunk_overlap 是合并片段时的重叠预算。
        # length_function=len 表示按 Python 字符串长度计数，不是 Token 数或字节数。
        # 实际片段可能短于 chunk_size，实际重叠也不保证恰好等于 chunk_overlap。
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            # 优先按段落/换行等较大边界拆分；过长部分再尝试后续更细的分隔符。
            # 最后的空字符串提供字符级兜底，避免无标点长文本无法继续拆小。
            separators=[
                "\n\n",
                "\n",
                "。",
                "；",
                "！",
                "？",
                "，",
                " ",
                ""
            ],
            # 将匹配的分隔符保留在前一个分割单元末尾，避免句末标点被直接丢弃。
            keep_separator="end"
        )

    def split_documents(
        self,
        documents: list[dict]
    ) -> list[dict]:

        # 输入页面级 list[dict]（要求 text/source/page）；输出片段级 list[dict]。
        # 仅处理字符串和元数据，此处没有 Embedding 向量或模型张量。
        chunks = []

        # 每页独立切分，因此不会跨页合并，也不会为相邻页面建立重叠。
        for document in documents:

            texts = self.splitter.split_text(
                document["text"]
            )

            # i 是当前页内从 0 开始的片段序号，每进入新页面就重新计数。
            for i, text in enumerate(texts):

                text = text.strip()

                # 跳过空片段
                if not text:
                    continue

                # 新建字典并覆盖 text，保留 source/page/解析方式等原始元数据。
                # chunk_id 由来源、页码、页内序号组成；不是 FAISS 内部向量行号。
                # 唯一性依赖 source/page 组合唯一，切分策略变化后编号含义可能变化。
                chunks.append({
                    **document,
                    "text": text,
                    "chunk_index": i,
                    "chunk_id": (
                        f"{document['source']}:"
                        f"{document['page']}:{i}"
                    )
                })

        return chunks
