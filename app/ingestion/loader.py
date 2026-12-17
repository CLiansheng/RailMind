import torch

import logging
import numpy as np
import pymupdf

from pathlib import Path
import json
import hashlib

logger = logging.getLogger(__name__)


class DocumentLoader:

    # 将 PDF 解析为页面级字典列表，供 Cleaner 和 Splitter 继续处理；此处不做向量化。
    def __init__(self):

        # 每个加载器实例持有一个可复用的 OCR 对象；创建加载器时尚未加载模型。
        self.ocr = None

    def _init_ocr(self):

        # 无返回值：首次调用创建 self.ocr，后续页面复用同一对象。
        # 仅在首次需要OCR时初始化
        if self.ocr is None:

            from paddleocr import PaddleOCR

            print("正在初始化OCR模型...")

            self.ocr = PaddleOCR(
                # 检测模型定位文字区域，识别模型把区域中的图像转换成文字。
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                # OCR 在 CPU 上运行；关闭文档方向分类、去畸变和文本行方向处理。
                device="cpu",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                # 关闭 MKL-DNN 加速，属于当前运行环境的配置选择。
                enable_mkldnn=False
            )

    def _ocr_page(self, page):

        # 输入：PyMuPDF 页面对象；输出：(按换行拼接的文本, 非空识别结果的平均分)。
        # 初始化OCR模型
        self._init_ocr()

        # 以 220 DPI 栅格化页面；RGB 三通道且不包含透明度通道。
        # 增大 DPI 会增加图像宽高和计算量，不保证识别质量一定提升。
        pix = page.get_pixmap(
            dpi=220,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        # 将像素字节解释为 uint8 数组，形状 [H, W, 3]，取值为 0~255。
        # H/W 为渲染后的像素高/宽；这里是 NumPy 图像，不是 PyTorch 张量。
        image = np.frombuffer(
            pix.samples,
            dtype=np.uint8
        ).reshape(
            pix.height,
            pix.width,
            3
        )

        # 翻转最后一维，把 RGB 变为 BGR；copy() 生成独立、连续的数组。
        image = image[:, :, ::-1].copy()

        # 执行OCR推理
        results = self.ocr.predict(input=image)

        texts = []
        scores = []

        # 按 OCR 返回顺序配对文本和分数，只收集去除首尾空白后仍非空的结果。
        for result in results:

            for text, score in zip(
                result["rec_texts"],
                result["rec_scores"]
            ):

                if text.strip():
                    texts.append(text.strip())
                    scores.append(float(score))

        # 对非空识别结果的分数取算术平均，无结果时为 0.0。
        # 该均值不是经人工标注验证的页面准确率，也不按文本长度加权。
        confidence = (
            sum(scores) / len(scores)
            if scores else 0.0
        )

        return "\n".join(texts), confidence

    def load_pdf(
        self,
        file_path: str | Path
    ) -> list[dict]:

        # 输入：单个 PDF 路径；输出：有效页面列表，空白页跳过，原始页码保留。
        # 此方法本身不读写解析缓存，缓存由 load_directory() 管理。
        file_path = Path(file_path)

        documents = []

        # 上下文管理器确保退出时关闭 PDF；读取/解析异常会向调用方传播。
        with pymupdf.open(str(file_path)) as pdf:

            for page_number, page in enumerate(
                pdf, start=1
            ):

                # 优先读取已有文本层；sort=True 请求排序，但不保证复杂排版语义正确。
                text = page.get_text(
                    "text", sort=True
                ).strip()

                method = "native"
                confidence = None

                # 仅在原生提取结果为空时回退 OCR；乱码或仅提取到少量文字不会触发。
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

                    # 0.85 仅是告警阈值：低分页面仍保留，不自动重试或过滤。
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

                # source 是文件名，page 是从 1 开始的 PDF 物理页序号。
                # 原生提取的 ocr_confidence 为 None；这些信息后续用于来源追溯。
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

        # 输入：PDF 所在目录；输出：所有有效页面合并成的一维 list[dict]。
        # 文件/页面顺序保持确定性，便于后续切分、入库和定位问题。
        directory = Path(directory)

        # 检查文档目录
        if not directory.is_dir():
            raise FileNotFoundError(directory)

        # 默认输入 data/documents 时，缓存落在 data/cache/parsed_v1。
        # 缓存保存解析页面，不是清洗结果、文本片段或 FAISS 索引。
        cache_dir = directory.parent / "cache" / "parsed_v1"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # 只匹配当前目录的 PDF，不递归子目录；排序后按固定顺序处理。
        files = sorted(directory.glob("*.pdf"))

        if not files:
            raise ValueError("目录中没有PDF文件")

        # 提前检查文件是否为空
        for file_path in files:
            if file_path.stat().st_size == 0:
                raise ValueError(f"PDF文件为空：{file_path.name}")

        documents = []

        for file_path in files:

            # 对完整文件内容计算 SHA-256；同名文件内容变化时会使用不同缓存键。
            # read_bytes() 会把该 PDF 一次性读入内存；这里不是模型或文本的哈希。
            file_hash = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()

            # 缓存键包含文件名和内容哈希，不包含 OCR 参数或代码版本。
            # 若解析策略变更但 PDF 不变，旧缓存仍可能命中，需要另行管理缓存版本。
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

                    # 这里只验证是非空列表，未逐项检查页面字典的字段与类型。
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

            # extend 展开各页，避免 append(pages) 形成按文件分组的嵌套列表。
            documents.extend(pages)

            print(
                f"已加载：{file_path.name}，"
                f"共{len(pages)}个有效页面"
            )

        return documents
