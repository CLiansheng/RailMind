import re


class DocumentCleaner:

    # 对 Loader 输出的页面文本做规则化清洗；不执行 OCR 纠错、切分或向量化。
    def clean_text(self, text: str) -> str:

        # 输入：单页字符串；输出：清洗后的字符串（可能为空），不修改原字符串。
        # 先把 CRLF 转成 LF，再处理单独的 CR，避免将一个 CRLF 变成两个换行。
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # 删除指定的零宽空格、零宽非连接符、零宽连接符和 BOM 字符。
        # 这是面向当前文档的规则，并不表示所有语言中的这些字符都没有意义。
        text = re.sub(
            r"[\u200b\u200c\u200d\ufeff]",
            "",
            text
        )

        # 全角空格 U+3000、不换行空格 U+00A0 都替换成普通半角空格。
        text = text.replace("\u3000", " ")
        text = text.replace("\xa0", " ")

        # 一个或多个半角空格/制表符压缩成一个空格；不匹配换行，保留行结构。
        text = re.sub(r"[ \t]+", " ", text)

        # 删除每个换行两侧的半角空格；制表符已在上一条规则中转为空格。
        text = re.sub(r" *\n *", "\n", text)

        # 启发式合并：中文逗号或顿号后紧跟换行，且下一字符是指定范围内的汉字。
        # ([，、]) 捕获标点；\n+ 匹配一个或多个换行；正向前瞻只检查汉字、不消耗它。
        # 替换中的 \1 保留捕获的标点，仅删除中间换行；不会合并所有断行。
        # 规则也可能误合并有意换行的列表，因此不是对句子边界的语义判断。
        text = re.sub(
            r"([，、])\n+(?=[\u4e00-\u9fff])",
            r"\1",
            text
        )

        # 连续三个及以上换行压缩成两个，保留一个空白行作为段落间隔。
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 只去除整个字符串首尾的空白，不删除正文中的所有空格和换行。
        return text.strip()

    def clean_documents(
        self,
        documents: list[dict]
    ) -> list[dict]:

        # 输入：含 text 字段的页面字典列表；输出：清洗后非空页面的新列表。
        # source/page/parse_method/ocr_confidence 等元数据保持原值和相对顺序。
        cleaned = []

        for document in documents:

            # 清洗原始文本
            text = self.clean_text(document["text"])

            # 跳过空文本
            if not text:
                continue

            # 新建浅拷贝字典，再用清洗后的 text 覆盖同名字段；不改写输入字典。
            # 展开顺序不能颠倒，否则原始 document 中的 text 会覆盖清洗结果。
            cleaned.append({
                **document,
                "text": text
            })

        return cleaned
