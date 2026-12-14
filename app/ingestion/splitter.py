import logging
import pymupdf

from pathlib import Path
from langchain_text_splitters import (RecursiveCharacterTextSplitter)


logger = logging.getLogger(__name__)


class DocumentLoader:

    def load_pdf(self, file_path: str | Path) -> list[dict]:

        file_path = Path(file_path)

        documents = []

        # 打开PDF文件
        with pymupdf.open(str(file_path)) as pdf:

            # 逐页读取
            for page_number, page in enumerate(pdf, start=1):

                # 提取页面文本
                text = page.get_text("text", sort=True).strip()

                # 跳过无法提取文字的页面
                if not text:
                    logger.warning(
                        "%s 第%d页无可提取文本",
                        file_path.name,
                        page_number
                    )
                    continue

                # 保存文本及元数据
                documents.append({
                    "text": text,
                    "source": file_path.name,
                    "page": page_number
                })

        return documents

    def load_directory(
        self,
        directory: str | Path
    ) -> list[dict]:

        directory = Path(directory)

        # 检查目录是否存在
        if not directory.is_dir():
            raise FileNotFoundError(directory)

        documents = []

        # 获取所有PDF文件
        files = sorted(directory.glob("*.pdf"))

        if not files:
            raise ValueError("目录中没有PDF文件")

        # 逐个解析PDF
        for file_path in files:

            pages = self.load_pdf(file_path)

            if not pages:
                raise ValueError(f"无法提取文档文本：{file_path.name}")

            documents.extend(pages)

            print(
                f"已加载：{file_path.name}，"
                f"共{len(pages)}个有效页面"
            )

        return documents

    


class DocumentSplitter:

    def __init__(
        self,
        chunk_size: int = 350,
        chunk_overlap: int = 50
    ):

        # 初始化递归文本切分器
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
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
            keep_separator="end"
        )

    def split_documents(
        self,
        documents: list[dict]
    ) -> list[dict]:

        chunks = []

        # 逐页切分文档
        for document in documents:

            texts = self.splitter.split_text(
                document["text"]
            )

            for i, text in enumerate(texts):

                text = text.strip()

                # 跳过空片段
                if not text:
                    continue

                # 保存文本及原始元数据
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