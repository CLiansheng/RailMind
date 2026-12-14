import torch

import logging
import numpy as np
import pymupdf

from pathlib import Path
import json
import hashlib

logger = logging.getLogger(__name__)


class DocumentLoader:

    def __init__(self):

        # 延迟加载OCR模型
        self.ocr = None

    def _init_ocr(self):

        # 仅在首次需要OCR时初始化
        if self.ocr is None:

            from paddleocr import PaddleOCR

            print("正在初始化OCR模型...")

            self.ocr = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                device="cpu",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False
            )

    def _ocr_page(self, page):

        # 初始化OCR模型
        self._init_ocr()

        # 将PDF页面渲染为RGB图片
        pix = page.get_pixmap(
            dpi=220,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        # 将图片转换为NumPy数组
        image = np.frombuffer(
            pix.samples,
            dtype=np.uint8
        ).reshape(
            pix.height,
            pix.width,
            3
        )

        # RGB转换为BGR
        image = image[:, :, ::-1].copy()

        # 执行OCR推理
        results = self.ocr.predict(input=image)

        texts = []
        scores = []

        # 提取识别结果
        for result in results:

            for text, score in zip(
                result["rec_texts"],
                result["rec_scores"]
            ):

                if text.strip():
                    texts.append(text.strip())
                    scores.append(float(score))

        # 计算平均识别置信度
        confidence = (
            sum(scores) / len(scores)
            if scores else 0.0
        )

        return "\n".join(texts), confidence

    def load_pdf(
        self,
        file_path: str | Path
    ) -> list[dict]:

        file_path = Path(file_path)

        documents = []

        # 打开PDF文件
        with pymupdf.open(str(file_path)) as pdf:

            for page_number, page in enumerate(
                pdf, start=1
            ):

                # 优先直接提取文本
                text = page.get_text(
                    "text", sort=True
                ).strip()

                method = "native"
                confidence = None

                # 提取失败时自动使用OCR
                if not text:

                    print(
                        f"{file_path.name} "
                        f"第{page_number}页：使用OCR"
                    )

                    text, confidence = self._ocr_page(
                        page
                    )

                    method = "ocr"

                    print(
                        f"识别字符数：{len(text)}，"
                        f"平均置信度：{confidence:.4f}"
                    )

                    # 低置信度页面提示人工检查
                    if confidence < 0.85:
                        logger.warning(
                            "%s 第%d页OCR置信度较低",
                            file_path.name,
                            page_number
                        )

                # OCR仍然无法提取文字
                if not text.strip():

                    logger.warning(
                        "%s 第%d页无可提取文本",
                        file_path.name,
                        page_number
                    )

                    continue

                # 保存文本及元数据
                documents.append({
                    "text": text.strip(),
                    "source": file_path.name,
                    "page": page_number,
                    "parse_method": method,
                    "ocr_confidence": confidence
                })

        return documents

    def load_directory(
        self,
        directory: str | Path
    ) -> list[dict]:

        directory = Path(directory)

        # 检查文档目录
        if not directory.is_dir():
            raise FileNotFoundError(directory)

        # 创建解析缓存目录
        cache_dir = directory.parent / "cache" / "parsed_v1"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有PDF文件
        files = sorted(directory.glob("*.pdf"))

        if not files:
            raise ValueError("目录中没有PDF文件")

        # 提前检查文件是否为空
        for file_path in files:
            if file_path.stat().st_size == 0:
                raise ValueError(f"PDF文件为空：{file_path.name}")

        documents = []

        for file_path in files:

            # 计算文件内容的哈希值
            file_hash = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()

            # 根据文件名与哈希值确定缓存路径
            cache_path = cache_dir / (
                f"{file_path.stem}_{file_hash}.json"
            )

            pages = None

            # 优先读取已有缓存
            if cache_path.exists():

                try:
                    with open(
                        cache_path, "r", encoding="utf-8"
                    ) as f:
                        pages = json.load(f)

                    if not isinstance(pages, list) or not pages:
                        raise ValueError("缓存内容无效")

                    print(f"命中缓存：{file_path.name}")

                except (OSError, ValueError):
                    pages = None
                    print(f"缓存无效，重新解析：{file_path.name}")

            # 没有有效缓存时执行PDF解析
            if pages is None:

                pages = self.load_pdf(file_path)

                if not pages:
                    raise ValueError(
                        f"无法提取文档：{file_path.name}"
                    )

                # 先写入临时文件，避免产生不完整缓存
                temp_path = cache_path.with_suffix(".tmp")

                with open(
                    temp_path, "w", encoding="utf-8"
                ) as f:
                    json.dump(
                        pages,
                        f,
                        ensure_ascii=False,
                        indent=2
                    )

                # 完成后替换正式缓存文件
                temp_path.replace(cache_path)

                print(f"缓存保存成功：{file_path.name}")

            # 合并文档内容
            documents.extend(pages)

            print(
                f"已加载：{file_path.name}，"
                f"共{len(pages)}个有效页面"
            )

        return documents