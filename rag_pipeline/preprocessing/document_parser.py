# -*- coding: utf-8 -*-
"""
文档解析器
==========
多格式文档解析模块,支持 PDF / DOCX / Markdown / TXT / HTML 五种格式。

设计模式:策略模式
- DocumentParser 为抽象基类,定义统一接口
- 每种格式一个具体解析器,实现 parse 方法
- DocumentParserFactory 根据文件扩展名分发到对应解析器

特性:
- 统一返回 Document 对象,屏蔽格式差异
- 解析失败时抛出 DocumentParseError,附带文件名上下文
- 支持从文件路径或原始文本两种输入方式
"""

import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any

from rag_pipeline.config import get_logger, get_settings
from rag_pipeline.core import Document, DocumentParseError, validate_non_empty


class DocumentParser(ABC):
    """
    文档解析器抽象基类。

    所有具体格式解析器需继承此类并实现 _parse_content 方法。
    """

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def parse(self, file_path: str,
              metadata: Optional[Dict[str, Any]] = None) -> Document:
        """
        解析文件并返回 Document 对象。

        Args:
            file_path: 文件绝对路径
            metadata: 附加元数据(可选)

        Returns:
            解析后的 Document 对象

        Raises:
            DocumentParseError: 文件不存在、格式不支持或解析失败
        """
        # 校验文件路径
        if not file_path or not isinstance(file_path, str):
            raise DocumentParseError("文件路径不能为空")
        path = Path(file_path)
        if not path.exists():
            raise DocumentParseError(
                f"文件不存在: {file_path}",
                context={"file": file_path},
            )
        if not path.is_file():
            raise DocumentParseError(
                f"路径不是文件: {file_path}",
                context={"file": file_path},
            )

        # 路径遍历防护:规范化路径并校验是否在允许的基目录内
        resolved_path = path.resolve()
        base_dir = Path(get_settings().data_dir).resolve().parent  # 项目根目录
        # 允许的目录:项目根目录 + 系统临时目录(支持临时文件处理的正常用例)
        allowed_dirs = [base_dir, Path(tempfile.gettempdir()).resolve()]
        if not any(
            resolved_path == d or d in resolved_path.parents
            for d in allowed_dirs
        ):
            raise DocumentParseError(
                "路径越界",
                context={"path": str(resolved_path)},
            )

        file_type = path.suffix.lstrip(".").lower()
        file_size = path.stat().st_size

        # 空文件检查
        if file_size == 0:
            raise DocumentParseError(
                f"文件为空: {file_path}",
                context={"file": file_path, "size": 0},
            )

        self.logger.info("开始解析文件: %s (类型=%s, 大小=%d bytes)",
                         file_path, file_type, file_size)

        try:
            content = self._parse_content(str(path))
            # 内容非空校验
            if not content or not content.strip():
                raise DocumentParseError(
                    f"解析后内容为空: {file_path}",
                    context={"file": file_path},
                )

            # 构建元数据
            doc_metadata = {
                "file_name": path.name,
                "file_size": file_size,
                "file_type": file_type,
                "parser": self.__class__.__name__,
            }
            if metadata:
                doc_metadata.update(metadata)

            doc = Document(
                source_path=str(path.resolve()),
                content=content,
                file_type=file_type,
                metadata=doc_metadata,
            )
            self.logger.info("解析成功: %s (内容长度=%d 字符)",
                             path.name, len(content))
            return doc

        except DocumentParseError:
            raise
        except Exception as e:
            raise DocumentParseError(
                f"解析失败: {file_path}",
                context={"file": file_path, "file_type": file_type},
                cause=e,
            ) from e

    def parse_text(self, text: str, source_label: str = "raw_text",
                    file_type: str = "txt") -> Document:
        """
        从原始文本构建 Document(无需文件路径)。

        用于直接处理内存中的文本内容。

        Args:
            text: 原始文本
            source_label: 来源标签(用于日志与元数据)
            file_type: 声明的文件类型

        Returns:
            Document 对象
        """
        validate_non_empty(text, "text")
        return Document(
            source_path=source_label,
            content=text,
            file_type=file_type,
            metadata={
                "source": "raw_text",
                "label": source_label,
                "parser": self.__class__.__name__,
            },
        )

    @abstractmethod
    def _parse_content(self, file_path: str) -> str:
        """
        具体解析逻辑(由子类实现)。

        Args:
            file_path: 文件路径

        Returns:
            解析后的纯文本内容
        """
        ...

    def _read_text_with_fallback(self, file_path: str, encoding: str = "utf-8") -> str:
        """以指定编码读取文件,失败时回退到 GBK。"""
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            self.logger.warning("%s 解码失败,尝试 GBK: %s", encoding, file_path)
            with open(file_path, "r", encoding="gbk", errors="replace") as f:
                return f.read()


# ==================== 具体解析器 ====================

class TextParser(DocumentParser):
    """纯文本解析器:直接读取文件内容。"""

    def _parse_content(self, file_path: str) -> str:
        """读取 TXT 文件,UTF-8 优先,失败则尝试 GBK。"""
        return self._read_text_with_fallback(file_path)


class MarkdownParser(DocumentParser):
    """Markdown 解析器:读取原始 Markdown 文本,保留结构标记。

    保留 # 标题、列表、表格等 Markdown 语法标记,以便后续结构提取器识别。
    仅清理多余的空行与尾部空白。
    """

    def _parse_content(self, file_path: str) -> str:
        """
        读取 Markdown 文件,保留原始语法标记。

        策略:直接读取原始 Markdown 文本,保留标题/列表/表格标记,
        仅清理多余空行,确保后续结构提取器能识别文档结构。
        """
        # 优先 UTF-8,失败回退 GBK
        md_text = self._read_text_with_fallback(file_path)

        # 清理多余空行(连续空行压缩为单个),保留结构标记
        lines = md_text.split("\n")
        cleaned_lines = []
        prev_blank = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if not prev_blank:
                    cleaned_lines.append("")
                prev_blank = True
            else:
                cleaned_lines.append(line.rstrip())
                prev_blank = False
        # 移除开头和结尾的空行
        while cleaned_lines and not cleaned_lines[0]:
            cleaned_lines.pop(0)
        while cleaned_lines and not cleaned_lines[-1]:
            cleaned_lines.pop()

        return "\n".join(cleaned_lines) if cleaned_lines else md_text


class DocxParser(DocumentParser):
    """DOCX 解析器:提取段落与表格文本。

    支持普通 DOCX 和宏启用 DOCM 两种格式，两者内部结构一致，
    仅 Content Type 不同。
    """

    def _parse_content(self, file_path: str) -> str:
        """解析 DOCX/DOCM 文件,提取段落与表格内容。"""
        try:
            import docx
            from docx.opc.constants import CONTENT_TYPE as CT
            from docx.opc.package import OpcPackage
        except ImportError as e:
            raise DocumentParseError(
                "python-docx 库未安装,无法解析 DOCX/DOCM 文件",
                cause=e,
            ) from e

        try:
            # 尝试普通 DOCX 解析
            try:
                doc = docx.Document(file_path)
            except ValueError as ve:
                # 如果是宏启用格式，尝试绕过 Content Type 检查
                if "macroEnabled" in str(ve):
                    self.logger.warning(
                        "文件为宏启用格式(.docm),尝试兼容解析: %s", file_path
                    )
                    # 手动构建 package，指定正确的 content type
                    pkg = OpcPackage.open(file_path)
                    # 设置 document part 的 content type
                    for part in pkg.parts:
                        if part.partname.endswith("/document.xml"):
                            part.content_type = CT.WML_DOCUMENT_MAIN
                    doc = docx.Document(pkg)
                else:
                    raise

            parts = []

            # 提取段落
            for i, para in enumerate(doc.paragraphs):
                try:
                    text = para.text.strip()
                    if text:
                        parts.append(text)
                except Exception as para_e:
                    self.logger.warning("段落 %d 解析失败,跳过: %s", i, para_e)
                    continue

            # 提取表格
            for i, table in enumerate(doc.tables):
                try:
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells)
                        if row_text.strip(" |"):
                            parts.append(row_text)
                except Exception as table_e:
                    self.logger.warning("表格 %d 解析失败,跳过: %s", i, table_e)
                    continue

            result = "\n".join(parts)
            if not result.strip():
                raise DocumentParseError("DOCX/DOCM 文件解析后内容为空")
            return result

        except DocumentParseError:
            raise
        except Exception as e:
            import traceback
            self.logger.error("DOCX/DOCM 解析失败: %s\n%s", file_path, traceback.format_exc())
            raise DocumentParseError(
                f"DOCX/DOCM 文件解析失败: {file_path}",
                context={"file": file_path},
                cause=e,
            ) from e


class PdfParser(DocumentParser):
    """PDF 解析器:基于 word 坐标重建文本,修复空格丢失与断行问题。

    核心改进:
    1. 使用 extract_words() 替代 extract_text(),基于字符 x 坐标
       重建单词间空格,解决 pdfplumber 丢失空格的问题
    2. 自动检测并处理双栏排版(学术论文常见)
    3. 修复连字符断行: "communica-\\ntion" → "communication"
    4. 修复英文断行: 行尾字母 + 行首字母 → 中间加空格
    5. 保留页码标记,供元数据增强使用
    """

    # 常见乱码模式(pdfplumber 字体映射错误)
    _NOISE_PATTERNS = [
        (r"\[{2,}", ""),           # 连续左方括号 [[[ → 删除
        (r"\]{2,}", ""),           # 连续右方括号 ]]] → 删除
        (r"[^\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\w\s，。！？、；：""''（）—…·\-.,!?;:'\"()%/<>@#&+=|\\^~`{}$\[\]*]", ""),
    ]

    def _clean_text(self, text: str) -> str:
        """
        清理 PDF 提取文本中的乱码与噪声。

        处理策略:
        1. 移除 pdfplumber 字体映射错误产生的乱码字符
        2. 修复连字符断行: word-\\nword → wordword
        3. 修复中文断行: 中文\\n中文 → 中文中文
        4. 修复英文断行: 字母\\n字母 → 字母 字母(加空格)
        5. 压缩多余空白
        """
        import re as _re

        # Step 1: 按模式清理乱码
        for pattern, replacement in self._NOISE_PATTERNS:
            text = _re.sub(pattern, replacement, text)

        # Step 2: 修复连字符断行
        # 匹配: "communica-" + 换行 + "tion" → "communication"
        text = _re.sub(r"(\w)-\n(\w)", r"\1\2", text)

        # Step 3: 修复中文断行(行尾中文后跟换行再接中文 → 合并)
        text = _re.sub(r"([\u4e00-\u9fff])\n([\u4e00-\u9fff])", r"\1\2", text)

        # Step 4: 修复英文断行
        # 行尾是字母/数字,行首也是字母/数字 → 中间加空格
        # 但排除句号/问号/感叹号后的正常换行
        text = _re.sub(r"([a-zA-Z0-9,;:])\n([a-zA-Z])", r"\1 \2", text)

        # Step 5: 压缩多余空白
        text = _re.sub(r"[ \t]+", " ", text)          # 多空格压缩
        text = _re.sub(r"\n{3,}", "\n\n", text)       # 多空行压缩
        text = _re.sub(r"\n +", "\n", text)            # 行首空格
        text = _re.sub(r" +\n", "\n", text)            # 行尾空格

        return text.strip()

    def _extract_page_text(self, page) -> str:
        """
        从单个 PDF 页面提取文本,基于 word 坐标重建空格。

        使用 extract_words() 获取每个单词的位置信息,
        然后根据相邻单词的 x 坐标差距判断是否需要插入空格。

        相比 extract_text(),这种方法能正确处理:
        - 单词间距不规则的 PDF
        - 双栏排版(通过 _detect_columns 分列处理)
        - 字符间距异常的 PDF

        Args:
            page: pdfplumber Page 对象

        Returns:
            提取的页面文本
        """
        try:
            # 获取所有单词及其坐标
            words = page.extract_words(
                x_tolerance=2,
                y_tolerance=3,
                keep_blank_chars=False,
                use_text_flow=False,
                extra_attrs=["size"],
            )
        except Exception:
            # extract_words 失败时回退到 extract_text
            self.logger.debug("extract_words 失败,回退到 extract_text")
            return page.extract_text() or ""

        if not words:
            return ""

        # 检测是否为双栏排版
        if self._is_two_column(words, page.width):
            return self._extract_two_column(words, page.width)

        return self._words_to_text(words)

    def _is_two_column(self, words: list, page_width: float) -> bool:
        """
        检测页面是否为双栏排版。

        判断逻辑:
        - 页面中间区域(40%-60% 宽度)几乎没有单词的 x0 坐标
        - 左栏单词的 x1 大部分 < 页面宽度的 50%
        - 右栏单词的 x0 大部分 > 页面宽度的 50%

        Args:
            words: extract_words() 返回的单词列表
            page_width: 页面宽度

        Returns:
            True 如果检测到双栏排版
        """
        if not words or page_width <= 0:
            return False

        mid = page_width / 2
        left_bound = page_width * 0.45
        right_bound = page_width * 0.55

        # 统计左栏、右栏、中间区域的单词数
        left_count = sum(1 for w in words if w["x1"] < left_bound)
        right_count = sum(1 for w in words if w["x0"] > right_bound)
        mid_count = sum(1 for w in words if left_bound <= w["x0"] <= right_bound)

        total = len(words)
        if total < 20:
            return False  # 单词太少,不好判断

        # 中间区域单词占比低 + 两侧都有足够单词
        mid_ratio = mid_count / total
        left_ratio = left_count / total
        right_ratio = right_count / total

        return mid_ratio < 0.08 and left_ratio > 0.3 and right_ratio > 0.3

    def _extract_two_column(self, words: list, page_width: float) -> str:
        """
        双栏排版文本提取:分列读取后合并。

        Args:
            words: 单词列表
            page_width: 页面宽度

        Returns:
            左栏 + 右栏合并后的文本
        """
        mid = page_width / 2

        left_words = [w for w in words if w["x1"] <= mid]
        right_words = [w for w in words if w["x0"] > mid]

        left_text = self._words_to_text(left_words)
        right_text = self._words_to_text(right_words)

        parts = []
        if left_text.strip():
            parts.append(left_text.strip())
        if right_text.strip():
            parts.append(right_text.strip())

        return "\n\n".join(parts)

    @staticmethod
    def _words_to_text(words: list) -> str:
        """
        将单词列表转换为文本,基于坐标重建换行和空格。

        逻辑:
        1. 按 (top, x0) 排序:从上到下,从左到右
        2. 相邻单词如果 top 差距 > 行高阈值 → 换行
        3. 相邻单词如果 x 间距 > 空格阈值 → 插入空格

        Args:
            words: extract_words() 返回的单词列表

        Returns:
            重建的文本
        """
        if not words:
            return ""

        # 按行排列:top 坐标相近的归为同一行
        sorted_words = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))

        lines = []
        current_line = []
        current_top = None
        line_height = 12  # 默认行高估算

        # 先估算行高
        if len(sorted_words) > 1:
            tops = sorted(set(round(w["top"], 1) for w in sorted_words))
            if len(tops) > 1:
                diffs = [tops[i + 1] - tops[i] for i in range(len(tops) - 1) if tops[i + 1] - tops[i] > 2]
                if diffs:
                    line_height = sum(diffs) / len(diffs)

        for word in sorted_words:
            word_top = round(word["top"], 1)

            if current_top is None:
                current_top = word_top
                current_line = [word]
            elif abs(word_top - current_top) > line_height * 0.6:
                # 新行
                lines.append(current_line)
                current_line = [word]
                current_top = word_top
            else:
                current_line.append(word)

        if current_line:
            lines.append(current_line)

        # 将每行单词拼接为文本
        text_lines = []
        for line_words in lines:
            line_words.sort(key=lambda w: w["x0"])
            parts = []
            prev_x1 = None

            for word in line_words:
                if prev_x1 is not None:
                    gap = word["x0"] - prev_x1
                    # 间隙大于 1.5 个字符宽度 → 插入空格
                    if gap > 1.5:
                        parts.append(" ")
                parts.append(word["text"])
                prev_x1 = word["x1"]

            text_lines.append("".join(parts))

        return "\n".join(text_lines)

    def _parse_content(self, file_path: str) -> str:
        """解析 PDF 文件,按页提取文本并清洗。"""
        try:
            import pdfplumber
        except ImportError as e:
            raise DocumentParseError(
                "pdfplumber 库未安装,无法解析 PDF 文件",
                cause=e,
            ) from e

        parts = []
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # 使用基于坐标的方法提取文本
                raw_text = self._extract_page_text(page)
                if raw_text and raw_text.strip():
                    # 后处理清洗
                    cleaned = self._clean_text(raw_text.strip())
                    if cleaned:
                        # 添加页码分隔标记(供元数据增强使用)
                        parts.append(f"[[PAGE:{page_num}]]\n{cleaned}")

        return "\n\n".join(parts)


class HtmlParser(DocumentParser):
    """HTML 解析器:提取可见文本,去除标签与脚本。"""

    def _parse_content(self, file_path: str) -> str:
        """解析 HTML 文件,提取正文文本。"""
        try:
            from bs4 import BeautifulSoup
        except ImportError as e:
            raise DocumentParseError(
                "beautifulsoup4 库未安装,无法解析 HTML 文件",
                cause=e,
            ) from e

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            html_content = f.read()

        soup = BeautifulSoup(html_content, "html.parser")
        # 移除脚本与样式
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()

        # 提取文本,保留段落结构
        for br in soup.find_all("br"):
            br.replace_with("\n")
        text = soup.get_text(separator="\n")

        # 清理多余空白
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(line for line in lines if line)


# ==================== 解析器工厂 ====================

class DocumentParserFactory:
    """
    文档解析器工厂:根据文件扩展名选择合适的解析器。

    用法:
        parser = DocumentParserFactory.create_parser("pdf")
        doc = parser.parse("example.pdf")
    """

    # 解析器注册表:文件扩展名 -> 解析器类
    _registry: Dict[str, type] = {
        "txt": TextParser,
        "md": MarkdownParser,
        "markdown": MarkdownParser,
        "docx": DocxParser,
        "docm": DocxParser,  # 宏启用 DOCX，使用相同解析器
        "pdf": PdfParser,
        "html": HtmlParser,
        "htm": HtmlParser,
    }

    @classmethod
    def create_parser(cls, file_type: str) -> DocumentParser:
        """
        根据文件类型创建解析器实例。

        Args:
            file_type: 文件扩展名(不带点,如 "pdf")

        Returns:
            对应的 DocumentParser 实例

        Raises:
            DocumentParseError: 不支持的文件类型
        """
        file_type = file_type.lower().lstrip(".")
        parser_class = cls._registry.get(file_type)
        if parser_class is None:
            supported = list(cls._registry.keys())
            raise DocumentParseError(
                f"不支持的文件类型: {file_type}",
                context={"supported_types": supported},
            )
        return parser_class()

    @classmethod
    def create_from_path(cls, file_path: str) -> DocumentParser:
        """
        根据文件路径的扩展名创建解析器。

        Args:
            file_path: 文件路径

        Returns:
            对应的 DocumentParser 实例
        """
        ext = Path(file_path).suffix.lstrip(".").lower()
        return cls.create_parser(ext)

    @classmethod
    def get_supported_types(cls) -> list:
        """获取所有支持的文件类型。"""
        return list(cls._registry.keys())

    @classmethod
    def register_parser(cls, file_type: str, parser_class: type) -> None:
        """
        注册自定义解析器(扩展点)。

        Args:
            file_type: 文件扩展名
            parser_class: DocumentParser 子类
        """
        if not issubclass(parser_class, DocumentParser):
            raise ValueError(f"{parser_class} 必须继承 DocumentParser")
        cls._registry[file_type.lower()] = parser_class


# ==================== 便捷接口 ====================

def parse_document(file_path: str,
                   metadata: Optional[Dict[str, Any]] = None) -> Document:
    """
    便捷函数:自动识别文件类型并解析。

    Args:
        file_path: 文件路径
        metadata: 附加元数据

    Returns:
        Document 对象
    """
    parser = DocumentParserFactory.create_from_path(file_path)
    return parser.parse(file_path, metadata=metadata)


if __name__ == "__main__":
    # 模块自测:解析示例 Markdown 文档
    from rag_pipeline.config import setup_logging

    setup_logging("INFO")
    print("=== 文档解析器自测 ===")

    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample_doc.md"
    )
    sample_path = os.path.abspath(sample_path)

    if os.path.exists(sample_path):
        doc = parse_document(sample_path)
        print(f"文档 ID:   {doc.doc_id}")
        print(f"文件类型:  {doc.file_type}")
        print(f"内容长度:  {len(doc.content)} 字符")
        print(f"元数据:    {doc.metadata}")
        print(f"内容预览:  {doc.content[:100]}...")
    else:
        print(f"示例文件不存在: {sample_path}")

    # 测试支持的类型
    print(f"\n支持的文件类型: {DocumentParserFactory.get_supported_types()}")
    print("=== 自测完成 ===")
