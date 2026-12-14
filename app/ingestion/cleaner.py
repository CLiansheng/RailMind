import re


class DocumentCleaner:

    def clean_text(self, text: str) -> str:

        # 统一换行符
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # 删除不可见字符
        text = re.sub(
            r"[\u200b\u200c\u200d\ufeff]",
            "",
            text
        )

        # 统一特殊空格
        text = text.replace("\u3000", " ")
        text = text.replace("\xa0", " ")

        # 合并连续空格
        text = re.sub(r"[ \t]+", " ", text)

        # 删除换行符附近的空格
        text = re.sub(r" *\n *", "\n", text)

        # 合并明显被换行打断的句子
        text = re.sub(
            r"([，、])\n+(?=[\u4e00-\u9fff])",
            r"\1",
            text
        )

        # 压缩连续空行
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def clean_documents(
        self,
        documents: list[dict]
    ) -> list[dict]:

        cleaned = []

        for document in documents:

            # 清洗原始文本
            text = self.clean_text(document["text"])

            # 跳过空文本
            if not text:
                continue

            # 保留原有元数据
            cleaned.append({
                **document,
                "text": text
            })

        return cleaned