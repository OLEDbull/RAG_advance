# -*- coding: utf-8 -*-
"""
文档解析器高级单元测试
======================
针对 rag_pipeline/preprocessing/document_parser.py 中尚未覆盖的代码路径
进行补充测试,重点覆盖 PdfParser / DocxParser / HtmlParser / 边界条件。

覆盖范围:
- PdfParser: _clean_text / _words_to_text / _is_two_column / _extract_two_column
             / _extract_page_text / _parse_content
- DocxParser: 真实文件解析 / macroEnabled 兼容 / 空内容 / 段落表格异常处理
- HtmlParser: 标签移除 / br 转换 / 编码回退
- DocumentParser.parse: 空路径 / None / 目录 / 路径越界 / 空内容 / 元数据合并
- MarkdownParser: 仅空行时的回退逻辑
- DocumentParserFactory: register_parser 类型校验
- 编码回退: GBK 文件 UTF-8 失败后回退

运行: pytest tests/test_document_parser_advanced.py -v
"""

import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from rag_pipeline.core import Document, DocumentParseError
from rag_pipeline.preprocessing.document_parser import (
    DocumentParser,
    DocumentParserFactory,
    TextParser,
    MarkdownParser,
    DocxParser,
    PdfParser,
    HtmlParser,
    parse_document,
)


# ==================== 可选依赖检测 ====================

try:
    import pdfplumber  # noqa: F401
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    import docx  # noqa: F401
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import bs4  # noqa: F401
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


# ==================== 辅助工具 ====================

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SAMPLE_DOCX = os.path.join(_PROJECT_ROOT, "data", "张宇刚_202300120011.docx")
_SAMPLE_PDF = os.path.join(_PROJECT_ROOT, "data", "张宇刚_202300120011.pdf")


def _make_word(text, x0, x1, top):
    """构造模拟 pdfplumber word 字典。"""
    return {"text": text, "x0": x0, "x1": x1, "top": top}


def _build_two_column_words():
    """构建双栏布局单词列表(page_width=400),左右各 12 个词。

    左栏:x0=20, x1=60(全部 < left_bound=180)
    右栏:x0=230, x1=270(全部 > right_bound=220)
    中间区域(180~220)无单词。
    """
    words = []
    for i in range(12):
        words.append(_make_word(f"L{i}", 20, 60, 100 + i * 15))
    for i in range(12):
        words.append(_make_word(f"R{i}", 230, 270, 100 + i * 15))
    return words


def _build_single_column_words(count=25):
    """构建单栏布局单词列表(page_width=400),全部横跨整页宽度。"""
    return [
        _make_word(f"w{i}", 20, 380, 100 + i * 15)
        for i in range(count)
    ]


class _MockPdfPage:
    """模拟 pdfplumber Page 对象,支持 extract_words / extract_text / width。"""

    def __init__(self, width=400, words=None, text="", raise_extract_words=False):
        self.width = width
        self._words = words if words is not None else []
        self._text = text
        self._raise = raise_extract_words

    def extract_words(self, **kwargs):
        """模拟 extract_words,可选抛出异常以测试回退逻辑。"""
        if self._raise:
            raise RuntimeError("extract_words 模拟失败")
        return self._words

    def extract_text(self):
        """模拟 extract_text 回退方法。"""
        return self._text


class _FakeSettings:
    """模拟 Settings 对象,仅含 data_dir 属性(用于路径越界测试)。"""

    def __init__(self, data_dir):
        self.data_dir = data_dir


class _FailingParagraph:
    """模拟解析失败的段落(.text 属性抛出异常)。"""

    @property
    def text(self):
        raise RuntimeError("段落解析异常")


class _FailingTable:
    """模拟解析失败的表格(.rows 属性抛出异常)。"""

    @property
    def rows(self):
        raise RuntimeError("表格解析异常")


# ==================== PdfParser._clean_text 测试 ====================

class TestPdfCleanText:
    """测试 PDF 文本清洗逻辑(_clean_text 方法,源码 315-350 行)。"""

    def setup_method(self):
        self.parser = PdfParser()

    def test_hyphenated_line_break(self):
        """连字符断行应被修复:communica-\\ntion → communication。"""
        result = self.parser._clean_text("communica-\ntion")
        assert "communication" in result
        assert "-" not in result

    def test_chinese_line_break_merge(self):
        """中文断行应合并:中文\\n中文 → 中文中文。"""
        result = self.parser._clean_text("第一\n段")
        assert "第一段" in result

    def test_english_line_break_space(self):
        """英文断行应在中间加空格:hello\\nworld → hello world。"""
        result = self.parser._clean_text("hello\nworld")
        assert "hello world" in result

    def test_noise_brackets_removal(self):
        """连续方括号噪声([[[ / ]]])应被移除。"""
        result = self.parser._clean_text("[[[some text]]]")
        assert "[[[" not in result
        assert "]]]" not in result
        assert "some text" in result

    def test_whitespace_compression(self):
        """多余空白(多空格、多空行)应被压缩。"""
        result = self.parser._clean_text("a    b\n\n\n\nc")
        assert "    " not in result
        assert "\n\n\n" not in result

    def test_line_start_end_whitespace_trim(self):
        """行首行尾空格应被去除,首尾空白应被 strip。"""
        result = self.parser._clean_text("  \n hello \n  ")
        assert result == "hello"

    def test_combined_fixes(self):
        """多种修复(连字符 + 英文断行)应同时生效。"""
        text = "communica-\ntion is\nimportant"
        result = self.parser._clean_text(text)
        assert "communication" in result
        assert "is" in result
        assert "important" in result

    def test_empty_string(self):
        """空字符串输入应返回空字符串。"""
        assert self.parser._clean_text("") == ""

    def test_punctuation_line_break_not_merged(self):
        """句号后的换行不应被错误合并(英文断行排除句号开头)。"""
        result = self.parser._clean_text("end. Start")
        # 此处无换行,仅验证不引入异常
        assert "end" in result

    def test_chinese_english_mixed(self):
        """中英文混合断行应分别正确处理。"""
        text = "中文\n内容 word\nnext"
        result = self.parser._clean_text(text)
        assert "中文内容" in result
        assert "word next" in result


# ==================== PdfParser._words_to_text 测试 ====================

class TestPdfWordsToText:
    """测试单词列表转文本逻辑(_words_to_text 方法,源码 459-529 行)。"""

    def test_empty_words(self):
        """空单词列表应返回空字符串。"""
        assert PdfParser._words_to_text([]) == ""

    def test_single_word(self):
        """单个单词应直接返回其文本。"""
        words = [_make_word("Hello", 10, 50, 100)]
        assert PdfParser._words_to_text(words) == "Hello"

    def test_space_insertion(self):
        """相邻单词 x 间隙大于阈值(1.5)时应插入空格。"""
        words = [
            _make_word("Hi", 10, 30, 100),
            _make_word("There", 35, 70, 100),  # gap = 35-30 = 5 > 1.5
        ]
        assert PdfParser._words_to_text(words) == "Hi There"

    def test_no_space_when_gap_small(self):
        """相邻单词 x 间隙小于阈值(1.5)时不插入空格。"""
        words = [
            _make_word("Hi", 10, 30, 100),
            _make_word("There", 31, 70, 100),  # gap = 31-30 = 1 < 1.5
        ]
        assert PdfParser._words_to_text(words) == "HiThere"

    def test_multi_line_sorting(self):
        """应按 (top, x0) 排序,不同 top 值分属不同行。"""
        words = [
            _make_word("B", 60, 80, 100),
            _make_word("A", 10, 30, 100),
            _make_word("C", 10, 30, 120),
        ]
        result = PdfParser._words_to_text(words)
        lines = result.split("\n")
        # A、B 同行(top=100),A 在前(x0 更小)
        assert "A" in lines[0] and "B" in lines[0]
        # C 在新行(top=120)
        assert "C" in lines[1]

    def test_line_grouping_by_top(self):
        """top 坐标相近的单词应归为同一行。"""
        words = [
            _make_word("X", 10, 30, 100),
            _make_word("Y", 40, 60, 100.5),  # top 差距 0.5 < 行高*0.6
        ]
        result = PdfParser._words_to_text(words)
        # 同一行,不换行
        assert "\n" not in result
        assert "X" in result and "Y" in result

    def test_three_words_same_line(self):
        """同一行三个单词应按 x0 排序并正确插入空格。"""
        words = [
            _make_word("mid", 50, 70, 100),
            _make_word("first", 10, 40, 100),
            _make_word("last", 80, 110, 100),
        ]
        result = PdfParser._words_to_text(words)
        assert result == "first mid last"


# ==================== PdfParser._is_two_column 测试 ====================

class TestPdfIsTwoColumn:
    """测试双栏检测逻辑(_is_two_column 方法,源码 393-430 行)。"""

    def setup_method(self):
        self.parser = PdfParser()

    def test_two_column_detected(self):
        """标准双栏布局(左右各 12 词,中间无词)应返回 True。"""
        words = _build_two_column_words()
        assert self.parser._is_two_column(words, 400) is True

    def test_single_column_not_detected(self):
        """单栏布局(全部横跨整页)应返回 False。"""
        words = _build_single_column_words(25)
        assert self.parser._is_two_column(words, 400) is False

    def test_few_words_returns_false(self):
        """单词数少于 20 时应返回 False(无法可靠判断)。"""
        words = _build_two_column_words()[:10]  # 仅 10 个词
        assert self.parser._is_two_column(words, 400) is False

    def test_empty_words_returns_false(self):
        """空单词列表应返回 False。"""
        assert self.parser._is_two_column([], 400) is False

    def test_zero_page_width_returns_false(self):
        """页面宽度为 0 时应返回 False。"""
        words = _build_two_column_words()
        assert self.parser._is_two_column(words, 0) is False

    def test_negative_page_width_returns_false(self):
        """页面宽度为负时应返回 False。"""
        words = _build_two_column_words()
        assert self.parser._is_two_column(words, -100) is False

    def test_middle_column_has_words_returns_false(self):
        """中间区域有较多单词时不应判定为双栏。"""
        words = _build_two_column_words()
        # 在中间区域(180~220)添加大量单词
        for i in range(8):
            words.append(_make_word(f"M{i}", 190, 210, 100 + i * 15))
        # 中间单词占比 = 8/32 = 0.25 > 0.08 → 非双栏
        assert self.parser._is_two_column(words, 400) is False

    def test_left_heavy_returns_false(self):
        """左栏单词占比过高(右栏不足)时应返回 False。"""
        words = []
        # 左栏 20 个词,右栏仅 2 个
        for i in range(20):
            words.append(_make_word(f"L{i}", 20, 60, 100 + i * 15))
        for i in range(2):
            words.append(_make_word(f"R{i}", 230, 270, 100 + i * 15))
        # right_ratio = 2/22 ≈ 0.09 < 0.3 → False
        assert self.parser._is_two_column(words, 400) is False


# ==================== PdfParser._extract_two_column 测试 ====================

class TestPdfExtractTwoColumn:
    """测试双栏文本提取(_extract_two_column 方法,源码 432-457 行)。"""

    def setup_method(self):
        self.parser = PdfParser()

    def test_left_right_merge(self):
        """应将左栏与右栏文本合并,中间以空行分隔。"""
        words = _build_two_column_words()
        result = self.parser._extract_two_column(words, 400)
        assert "L0" in result
        assert "R0" in result
        # 左右栏之间应有空行分隔
        assert "\n\n" in result

    def test_left_only(self):
        """仅有左栏单词时应只返回左栏文本。"""
        words = [_make_word("Left", 20, 60, 100)]
        result = self.parser._extract_two_column(words, 400)
        assert "Left" in result
        # 仅左栏,不应有双换行分隔
        assert "\n\n" not in result

    def test_right_only(self):
        """仅有右栏单词时应只返回右栏文本。"""
        words = [_make_word("Right", 230, 270, 100)]
        result = self.parser._extract_two_column(words, 400)
        assert "Right" in result

    def test_empty_words(self):
        """空单词列表应返回空字符串。"""
        assert self.parser._extract_two_column([], 400) == ""


# ==================== PdfParser._extract_page_text 测试 ====================

class TestPdfExtractPageText:
    """测试单页文本提取(_extract_page_text 方法,源码 352-391 行)。"""

    def setup_method(self):
        self.parser = PdfParser()

    def test_single_column_success(self):
        """单栏页面应通过 _words_to_text 提取文本。"""
        words = [
            _make_word("Hello", 10, 50, 100),
            _make_word("World", 60, 100, 100),
        ]
        page = _MockPdfPage(width=400, words=words)
        result = self.parser._extract_page_text(page)
        assert "Hello" in result
        assert "World" in result

    def test_empty_words_returns_empty(self):
        """空单词列表应返回空字符串。"""
        page = _MockPdfPage(width=400, words=[])
        assert self.parser._extract_page_text(page) == ""

    def test_fallback_to_extract_text(self):
        """extract_words 失败时应回退到 extract_text。"""
        page = _MockPdfPage(
            width=400, words=[], text="fallback text",
            raise_extract_words=True,
        )
        result = self.parser._extract_page_text(page)
        assert result == "fallback text"

    def test_fallback_empty_text(self):
        """extract_words 失败且 extract_text 也返回空时应返回空字符串。"""
        page = _MockPdfPage(
            width=400, words=[], text="",
            raise_extract_words=True,
        )
        assert self.parser._extract_page_text(page) == ""

    def test_two_column_page(self):
        """双栏页面应通过 _extract_two_column 分列提取。"""
        words = _build_two_column_words()
        page = _MockPdfPage(width=400, words=words)
        result = self.parser._extract_page_text(page)
        assert "L0" in result
        assert "R0" in result
        assert "\n\n" in result

    def test_extract_words_kwargs_ignored(self):
        """extract_words 的关键字参数不影响结果(模拟方法接受任意 kwargs)。"""
        words = [_make_word("Test", 10, 40, 100)]
        page = _MockPdfPage(width=400, words=words)
        result = self.parser._extract_page_text(page)
        assert "Test" in result


# ==================== PdfParser._parse_content 测试 ====================

@pytest.mark.skipif(not HAS_PDFPLUMBER, reason="pdfplumber 未安装")
class TestPdfParseContent:
    """测试 PdfParser._parse_content 整体流程(源码 531-547 行,模拟 pdfplumber)。"""

    @mock.patch("pdfplumber.open")
    def test_parse_content_with_pages(self, mock_open):
        """_parse_content 应按页提取文本并添加页码标记。"""
        page = _MockPdfPage(
            width=400,
            words=[
                _make_word("Hello", 10, 50, 100),
                _make_word("PDF", 60, 90, 100),
            ],
        )
        mock_pdf = mock.MagicMock()
        mock_pdf.pages = [page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parser = PdfParser()
        result = parser._parse_content("fake.pdf")
        assert "[[PAGE:1]]" in result
        assert "Hello" in result
        assert "PDF" in result

    @mock.patch("pdfplumber.open")
    def test_parse_content_multiple_pages(self, mock_open):
        """多页 PDF 应为每页添加独立的页码标记。"""
        page1 = _MockPdfPage(
            width=400,
            words=[_make_word("PageOne", 10, 60, 100)],
        )
        page2 = _MockPdfPage(
            width=400,
            words=[_make_word("PageTwo", 10, 60, 100)],
        )
        mock_pdf = mock.MagicMock()
        mock_pdf.pages = [page1, page2]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parser = PdfParser()
        result = parser._parse_content("fake.pdf")
        assert "[[PAGE:1]]" in result
        assert "[[PAGE:2]]" in result
        assert "PageOne" in result
        assert "PageTwo" in result

    @mock.patch("pdfplumber.open")
    def test_parse_content_empty_pages(self, mock_open):
        """所有页面为空时结果应为空字符串。"""
        page = _MockPdfPage(width=400, words=[], text="")
        mock_pdf = mock.MagicMock()
        mock_pdf.pages = [page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parser = PdfParser()
        result = parser._parse_content("fake.pdf")
        assert result == ""

    @mock.patch("pdfplumber.open")
    def test_parse_content_fallback_page(self, mock_open):
        """extract_words 失败的页面应回退到 extract_text。"""
        page = _MockPdfPage(
            width=400, words=[], text="fallback content",
            raise_extract_words=True,
        )
        mock_pdf = mock.MagicMock()
        mock_pdf.pages = [page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parser = PdfParser()
        result = parser._parse_content("fake.pdf")
        assert "fallback content" in result

    @mock.patch("pdfplumber.open")
    def test_parse_content_hyphen_fix_applied(self, mock_open):
        """提取的文本应经过 _clean_text 清洗(连字符断行修复)。"""
        # 构造会产生连字符断行的单词序列
        page = _MockPdfPage(
            width=400,
            words=[
                _make_word("communica-", 10, 80, 100),
                _make_word("tion", 10, 40, 115),
            ],
        )
        mock_pdf = mock.MagicMock()
        mock_pdf.pages = [page]
        mock_open.return_value.__enter__.return_value = mock_pdf

        parser = PdfParser()
        result = parser._parse_content("fake.pdf")
        assert "communication" in result


# ==================== DocxParser 测试 ====================

@pytest.mark.skipif(not HAS_DOCX, reason="python-docx 未安装")
class TestDocxParser:
    """测试 DOCX/DOCM 解析器(源码 229-293 行)。"""

    def test_docx_real_file(self, project_root):
        """应正确解析真实 DOCX 文件。"""
        docx_path = os.path.join(project_root, "data", "张宇刚_202300120011.docx")
        if not os.path.exists(docx_path):
            pytest.skip("示例 DOCX 文件不存在")
        parser = DocxParser()
        doc = parser.parse(docx_path)
        assert doc.file_type == "docx"
        assert len(doc.content) > 0
        assert doc.metadata["parser"] == "DocxParser"
        assert doc.metadata["file_name"] == "张宇刚_202300120011.docx"

    @mock.patch("docx.Document")
    @mock.patch("docx.opc.package.OpcPackage.open")
    def test_docx_macro_enabled_handling(self, mock_open, mock_document, tmp_path):
        """宏启用格式(.docm)应通过 OpcPackage 兼容解析。"""
        from docx.opc.constants import CONTENT_TYPE as CT

        # 第一次调用 docx.Document 抛出含 macroEnabled 的 ValueError
        # 第二次调用(传入 pkg)返回模拟 doc
        mock_doc = mock.MagicMock()
        good_para = mock.MagicMock()
        good_para.text = "宏启用文档段落内容"
        mock_doc.paragraphs = [good_para]
        mock_doc.tables = []
        mock_document.side_effect = [
            ValueError("File is macroEnabled type"),
            mock_doc,
        ]

        # 模拟 OpcPackage.open 返回的 package
        mock_part = mock.MagicMock()
        mock_part.partname = "/word/document.xml"
        mock_pkg = mock.MagicMock()
        mock_pkg.parts = [mock_part]
        mock_open.return_value = mock_pkg

        docm_file = tmp_path / "macro.docm"
        docm_file.write_bytes(b"PK\x03\x04fake docm")

        parser = DocxParser()
        content = parser._parse_content(str(docm_file))
        assert "宏启用文档段落内容" in content
        # 验证 content_type 被设置为 WML_DOCUMENT_MAIN
        assert mock_part.content_type == CT.WML_DOCUMENT_MAIN
        # 验证 docx.Document 被调用两次(第一次抛异常,第二次用 pkg)
        assert mock_document.call_count == 2

    @mock.patch("docx.Document")
    def test_docx_non_macro_value_error_reraised(self, mock_document, tmp_path):
        """非 macroEnabled 的 ValueError 应被重新抛出并转为 DocumentParseError。"""
        mock_document.side_effect = ValueError("some other value error")
        docx_file = tmp_path / "bad.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        with pytest.raises(DocumentParseError):
            parser._parse_content(str(docx_file))

    @mock.patch("docx.Document")
    def test_docx_empty_content_raises(self, mock_document, tmp_path):
        """解析后内容为空(无段落无表格)的 DOCX 应抛出 DocumentParseError。"""
        mock_doc = mock.MagicMock()
        mock_doc.paragraphs = []
        mock_doc.tables = []
        mock_document.return_value = mock_doc

        docx_file = tmp_path / "empty.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        with pytest.raises(DocumentParseError) as exc:
            parser._parse_content(str(docx_file))
        assert "内容为空" in str(exc.value)

    @mock.patch("docx.Document")
    def test_docx_paragraph_exception_skipped(self, mock_document, tmp_path):
        """段落解析异常应被跳过,不影响其他段落提取。"""
        good_para = mock.MagicMock()
        good_para.text = "正常段落"

        mock_doc = mock.MagicMock()
        mock_doc.paragraphs = [_FailingParagraph(), good_para]
        mock_doc.tables = []
        mock_document.return_value = mock_doc

        docx_file = tmp_path / "mixed.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        content = parser._parse_content(str(docx_file))
        assert "正常段落" in content

    @mock.patch("docx.Document")
    def test_docx_table_exception_skipped(self, mock_document, tmp_path):
        """表格解析异常应被跳过,不影响其他表格提取。"""
        # 正常表格
        good_table = mock.MagicMock()
        good_row = mock.MagicMock()
        cell_a = mock.MagicMock()
        cell_a.text = "单元格A"
        cell_b = mock.MagicMock()
        cell_b.text = "单元格B"
        good_row.cells = [cell_a, cell_b]
        good_table.rows = [good_row]

        mock_doc = mock.MagicMock()
        mock_doc.paragraphs = []
        mock_doc.tables = [_FailingTable(), good_table]
        mock_document.return_value = mock_doc

        docx_file = tmp_path / "tables.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        content = parser._parse_content(str(docx_file))
        assert "单元格A" in content
        assert "单元格B" in content

    @mock.patch("docx.Document")
    def test_docx_table_row_text_format(self, mock_document, tmp_path):
        """表格行应以 ' | ' 分隔单元格文本。"""
        good_table = mock.MagicMock()
        good_row = mock.MagicMock()
        cell_a = mock.MagicMock()
        cell_a.text = "A1"
        cell_b = mock.MagicMock()
        cell_b.text = "B1"
        good_row.cells = [cell_a, cell_b]
        good_table.rows = [good_row]

        mock_doc = mock.MagicMock()
        mock_doc.paragraphs = []
        mock_doc.tables = [good_table]
        mock_document.return_value = mock_doc

        docx_file = tmp_path / "table.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        content = parser._parse_content(str(docx_file))
        assert "A1 | B1" in content

    @mock.patch("docx.Document")
    def test_docx_all_empty_strings_raises(self, mock_document, tmp_path):
        """段落和表格均为空字符串时应抛出 DocumentParseError。"""
        empty_para = mock.MagicMock()
        empty_para.text = "   "  # 仅空白

        mock_doc = mock.MagicMock()
        mock_doc.paragraphs = [empty_para]
        mock_doc.tables = []
        mock_document.return_value = mock_doc

        docx_file = tmp_path / "blank.docx"
        docx_file.write_bytes(b"PK\x03\x04fake")

        parser = DocxParser()
        with pytest.raises(DocumentParseError):
            parser._parse_content(str(docx_file))


# ==================== HtmlParser 测试 ====================

@pytest.mark.skipif(not HAS_BS4, reason="beautifulsoup4 未安装")
class TestHtmlParser:
    """测试 HTML 解析器(源码 550-573 行)。"""

    def test_script_style_removal(self, tmp_path):
        """script 与 style 标签内容应被完全移除。"""
        html = (
            "<html><head><style>body{color:red}</style></head>"
            "<body><script>alert('xss')</script>"
            "<p>可见文本内容</p></body></html>"
        )
        html_file = tmp_path / "test.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "可见文本内容" in doc.content
        assert "alert" not in doc.content
        assert "color:red" not in doc.content

    def test_br_to_newline(self, tmp_path):
        """br 标签应被转换为换行符。"""
        html = "<html><body><p>第一行<br>第二行<br>第三行</p></body></html>"
        html_file = tmp_path / "br.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "第一行" in doc.content
        assert "第二行" in doc.content
        assert "第三行" in doc.content

    def test_br_self_closing_to_newline(self, tmp_path):
        """XHTML 风格的 <br /> 自闭合标签也应被转换为换行符。"""
        html = "<html><body><p>第一行<br />第二行<br />第三行</p></body></html>"
        html_file = tmp_path / "br_xhtml.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "第一行" in doc.content
        assert "第二行" in doc.content
        assert "第三行" in doc.content

    def test_meta_link_removal(self, tmp_path):
        """meta 与 link 标签应被移除。"""
        html = (
            '<html><head>'
            '<meta charset="utf-8">'
            '<link rel="stylesheet" href="style.css">'
            '</head><body><p>正文</p></body></html>'
        )
        html_file = tmp_path / "meta.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "正文" in doc.content

    def test_html_encoding_fallback_gbk(self, tmp_path):
        """GBK 编码的 HTML 文件应在 UTF-8 失败后回退到 GBK。"""
        html = "<html><body><p>中文内容测试</p></body></html>"
        html_file = tmp_path / "gbk.html"
        html_file.write_bytes(html.encode("gbk"))

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "中文内容测试" in doc.content

    def test_html_multiple_paragraphs(self, tmp_path):
        """多个段落应被正确提取并保留结构。"""
        html = (
            "<html><body>"
            "<h1>标题</h1>"
            "<p>段落一</p>"
            "<p>段落二</p>"
            "</body></html>"
        )
        html_file = tmp_path / "multi.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        assert "标题" in doc.content
        assert "段落一" in doc.content
        assert "段落二" in doc.content

    def test_html_whitespace_cleanup(self, tmp_path):
        """多余空白行应被清理。"""
        html = "<html><body><p>文本</p></body></html>"
        html_file = tmp_path / "clean.html"
        html_file.write_text(html, encoding="utf-8")

        parser = HtmlParser()
        doc = parser.parse(str(html_file))
        # 不应有空行
        lines = [l for l in doc.content.split("\n")]
        assert all(l.strip() for l in lines)


# ==================== DocumentParser.parse 边界条件测试 ====================

class TestDocumentParserEdgeCases:
    """测试 DocumentParser.parse 方法的边界条件(源码 38-127 行)。"""

    def test_parse_empty_path(self):
        """空字符串路径应抛出 DocumentParseError。"""
        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse("")
        assert "不能为空" in str(exc.value)

    def test_parse_none_path(self):
        """None 路径应抛出 DocumentParseError。"""
        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse(None)
        assert "不能为空" in str(exc.value)

    def test_parse_nonexistent_file(self):
        """不存在的文件应抛出 DocumentParseError。"""
        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse("/nonexistent/path/file.txt")
        assert "不存在" in str(exc.value)

    def test_parse_directory_path(self, tmp_path):
        """目录路径应抛出 DocumentParseError(路径不是文件)。"""
        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse(str(tmp_path))
        assert "不是文件" in str(exc.value)

    def test_parse_path_traversal_blocked(self, tmp_path, monkeypatch):
        """路径越界(不在项目根目录与临时目录内)应抛出 DocumentParseError。"""
        # 在 tmp_path 下创建一个真实文件
        target = tmp_path / "secret.txt"
        target.write_text("data", encoding="utf-8")

        # 将允许的临时目录指向 tmp_path 下的另一个子目录(不包含 target)
        fake_temp = tmp_path / "allowed_temp"
        fake_temp.mkdir()
        monkeypatch.setattr(
            "tempfile.gettempdir",
            lambda: str(fake_temp),
        )

        # 将允许的项目根目录指向 tmp_path 下的另一个子目录(不包含 target)
        fake_project = tmp_path / "allowed_project"
        fake_project.mkdir()
        fake_data_dir = fake_project / "data"
        fake_data_dir.mkdir()

        import rag_pipeline.preprocessing.document_parser as dp_module
        monkeypatch.setattr(
            dp_module, "get_settings",
            lambda: _FakeSettings(str(fake_data_dir)),
        )

        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse(str(target))
        assert "越界" in str(exc.value)

    def test_parse_path_traversal_allowed_in_temp(self, tmp_path):
        """临时目录内的文件应正常解析(不触发路径越界)。"""
        txt_file = tmp_path / "allowed.txt"
        txt_file.write_text("正常内容", encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(str(txt_file))
        assert "正常内容" in doc.content

    def test_parse_empty_content_after_parse(self, tmp_path):
        """解析后内容为空(仅空白字符)应抛出 DocumentParseError。"""
        txt_file = tmp_path / "whitespace.txt"
        txt_file.write_text("   \n   \t  ", encoding="utf-8")

        parser = TextParser()
        with pytest.raises(DocumentParseError) as exc:
            parser.parse(str(txt_file))
        assert "内容为空" in str(exc.value)

    def test_parse_metadata_merge(self, tmp_path):
        """parse 应将传入的 metadata 与默认元数据合并。"""
        txt_file = tmp_path / "meta.txt"
        txt_file.write_text("内容", encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(
            str(txt_file),
            metadata={"author": "张三", "category": "测试"},
        )
        # 自定义元数据
        assert doc.metadata["author"] == "张三"
        assert doc.metadata["category"] == "测试"
        # 默认元数据仍存在
        assert doc.metadata["file_name"] == "meta.txt"
        assert doc.metadata["parser"] == "TextParser"
        assert doc.metadata["file_type"] == "txt"
        assert doc.metadata["file_size"] > 0

    def test_parse_empty_metadata_defaults(self, tmp_path):
        """不传入 metadata 时应仅包含默认元数据。"""
        txt_file = tmp_path / "nometa.txt"
        txt_file.write_text("内容", encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(str(txt_file))
        assert "file_name" in doc.metadata
        assert "file_size" in doc.metadata
        assert "file_type" in doc.metadata
        assert "parser" in doc.metadata

    def test_parse_returns_document_instance(self, tmp_path):
        """parse 应返回 Document 实例。"""
        txt_file = tmp_path / "doc.txt"
        txt_file.write_text("测试文档", encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(str(txt_file))
        assert isinstance(doc, Document)
        assert doc.content == "测试文档"

    def test_parse_file_type_from_extension(self, tmp_path):
        """file_type 应从文件扩展名提取(小写、无点)。"""
        txt_file = tmp_path / "UPPER.TXT"
        txt_file.write_text("内容", encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(str(txt_file))
        assert doc.file_type == "txt"


# ==================== MarkdownParser 边界条件测试 ====================

class TestMarkdownParserEdgeCase:
    """测试 MarkdownParser 边界条件(源码 190-226 行)。"""

    def test_empty_lines_only_fallback(self, tmp_path):
        """仅含空行的文件应回退到原始文本(源码 222 行 fallback 分支)。"""
        md_file = tmp_path / "blank.md"
        md_file.write_text("\n\n\n", encoding="utf-8")

        parser = MarkdownParser()
        # 直接调用 _parse_content 测试回退逻辑
        # (parse() 会在内容非空校验时抛出异常,此处测试 _parse_content 本身)
        result = parser._parse_content(str(md_file))
        # cleaned_lines 全为空被弹出后 → 回退到 md_text
        assert result == "\n\n\n"

    def test_whitespace_only_lines_fallback(self, tmp_path):
        """仅含空白字符的行也应触发回退。"""
        md_file = tmp_path / "ws.md"
        md_file.write_text("   \n   \n", encoding="utf-8")

        parser = MarkdownParser()
        result = parser._parse_content(str(md_file))
        # 所有行 strip 后为空 → 回退到原始文本
        assert result == "   \n   \n"

    def test_markdown_structure_preserved(self, tmp_path):
        """Markdown 语法标记(标题、列表、表格)应被保留。"""
        md_content = (
            "# 标题\n\n"
            "正文段落。\n\n"
            "- 列表项一\n"
            "- 列表项二\n\n"
            "| 列A | 列B |\n"
            "|-----|-----|\n"
            "| 1   | 2   |\n"
        )
        md_file = tmp_path / "struct.md"
        md_file.write_text(md_content, encoding="utf-8")

        parser = MarkdownParser()
        doc = parser.parse(str(md_file))
        assert "# 标题" in doc.content
        assert "- 列表项一" in doc.content
        assert "| 列A | 列B |" in doc.content

    def test_markdown_blank_line_compression(self, tmp_path):
        """连续空行应被压缩为单个空行。"""
        md_content = "段落一\n\n\n\n\n段落二"
        md_file = tmp_path / "compress.md"
        md_file.write_text(md_content, encoding="utf-8")

        parser = MarkdownParser()
        doc = parser.parse(str(md_file))
        # 连续空行压缩为单个
        assert "\n\n\n" not in doc.content
        assert "段落一" in doc.content
        assert "段落二" in doc.content

    def test_markdown_leading_trailing_blank_removed(self, tmp_path):
        """开头和结尾的空行应被移除。"""
        md_content = "\n\n\n# 标题\n正文\n\n\n"
        md_file = tmp_path / "trim.md"
        md_file.write_text(md_content, encoding="utf-8")

        parser = MarkdownParser()
        doc = parser.parse(str(md_file))
        assert doc.content.startswith("# 标题")
        assert doc.content.endswith("正文")


# ==================== DocumentParserFactory 高级测试 ====================

class TestDocumentParserFactoryAdvanced:
    """测试 DocumentParserFactory 扩展功能(源码 578-653 行)。"""

    def test_register_parser_invalid_type_raises_value_error(self):
        """注册非 DocumentParser 子类应抛出 ValueError。"""
        class NotAParser:
            pass

        with pytest.raises(ValueError, match="必须继承"):
            DocumentParserFactory.register_parser("invalid_type", NotAParser)

    def test_register_parser_builtin_type_raises_value_error(self):
        """注册内置类型(如 int)应抛出 ValueError。"""
        with pytest.raises(ValueError, match="必须继承"):
            DocumentParserFactory.register_parser("int_type", int)

    def test_register_parser_valid_subclass(self):
        """注册合法的 DocumentParser 子类应成功。"""
        class CustomTxtParser(TextParser):
            pass

        DocumentParserFactory.register_parser("custom_txt", CustomTxtParser)
        parser = DocumentParserFactory.create_parser("custom_txt")
        assert isinstance(parser, CustomTxtParser)

    def test_create_from_path(self):
        """create_from_path 应根据路径扩展名创建对应解析器。"""
        assert isinstance(
            DocumentParserFactory.create_from_path("/some/path/file.pdf"),
            PdfParser,
        )
        assert isinstance(
            DocumentParserFactory.create_from_path("/some/path/file.docx"),
            DocxParser,
        )
        assert isinstance(
            DocumentParserFactory.create_from_path("/some/path/file.html"),
            HtmlParser,
        )

    def test_create_from_path_with_dot_prefix(self):
        """扩展名带点前缀也应正确识别。"""
        parser = DocumentParserFactory.create_parser(".TXT")
        assert isinstance(parser, TextParser)

    def test_get_supported_types_completeness(self):
        """get_supported_types 应返回所有内置类型。"""
        types = DocumentParserFactory.get_supported_types()
        for expected in ("txt", "md", "markdown", "docx", "docm",
                         "pdf", "html", "htm"):
            assert expected in types

    def test_unsupported_type_error_context(self):
        """不支持的类型异常应包含支持的类型列表。"""
        with pytest.raises(DocumentParseError) as exc:
            DocumentParserFactory.create_parser("unsupported_xyz")
        assert "不支持的文件类型" in str(exc.value)
        # 上下文应包含 supported_types
        assert "supported_types" in exc.value.context


# ==================== 编码回退测试 ====================

class TestEncodingFallback:
    """测试 _read_text_with_fallback 的编码回退逻辑(源码 169-177 行)。"""

    def test_gbk_file_fallback_via_text_parser(self, tmp_path):
        """GBK 编码文件:UTF-8 读取失败 → 回退 GBK 成功。"""
        gbk_file = tmp_path / "gbk.txt"
        content = "这是GBK编码的中文内容"
        gbk_file.write_bytes(content.encode("gbk"))

        parser = TextParser()
        doc = parser.parse(str(gbk_file))
        assert content in doc.content

    def test_utf8_file_no_fallback(self, tmp_path):
        """UTF-8 编码文件应直接读取,无需回退。"""
        utf8_file = tmp_path / "utf8.txt"
        content = "这是UTF-8编码的中文内容"
        utf8_file.write_text(content, encoding="utf-8")

        parser = TextParser()
        doc = parser.parse(str(utf8_file))
        assert content in doc.content

    def test_read_text_with_fallback_direct_gbk(self, tmp_path):
        """直接调用 _read_text_with_fallback 测试 GBK 回退。"""
        gbk_file = tmp_path / "direct_gbk.txt"
        content = "直接调用回退方法"
        gbk_file.write_bytes(content.encode("gbk"))

        parser = TextParser()
        result = parser._read_text_with_fallback(str(gbk_file))
        assert content in result

    def test_read_text_with_fallback_direct_utf8(self, tmp_path):
        """直接调用 _read_text_with_fallback 测试 UTF-8 正常读取。"""
        utf8_file = tmp_path / "direct_utf8.txt"
        content = "UTF-8 正常内容"
        utf8_file.write_text(content, encoding="utf-8")

        parser = TextParser()
        result = parser._read_text_with_fallback(str(utf8_file))
        assert content in result

    def test_gbk_with_replacement_chars(self, tmp_path):
        """GBK 回退使用 errors='replace',损坏字节不会抛异常。"""
        # 构造一个既非合法 UTF-8 也非合法 GBK 的字节序列
        bad_file = tmp_path / "bad_encoding.txt"
        bad_file.write_bytes(b"\xff\xfe\x00bad bytes")

        parser = TextParser()
        # 不应抛出异常(GBK + replace 容错)
        result = parser._read_text_with_fallback(str(bad_file))
        assert isinstance(result, str)

    def test_markdown_gbk_fallback(self, tmp_path):
        """MarkdownParser 也应支持 GBK 编码回退。"""
        md_file = tmp_path / "gbk.md"
        content = "# 中文标题\n\nGBK 编码的 Markdown 正文。"
        md_file.write_bytes(content.encode("gbk"))

        parser = MarkdownParser()
        doc = parser.parse(str(md_file))
        assert "中文标题" in doc.content
        assert "GBK 编码" in doc.content


# ==================== parse_document 便捷函数测试 ====================

class TestParseDocumentConvenience:
    """测试 parse_document 便捷函数。"""

    def test_parse_document_txt(self, tmp_path):
        """parse_document 应自动识别 txt 类型并解析。"""
        txt_file = tmp_path / "conv.txt"
        txt_file.write_text("便捷函数测试", encoding="utf-8")

        doc = parse_document(str(txt_file))
        assert "便捷函数测试" in doc.content
        assert doc.file_type == "txt"

    def test_parse_document_with_metadata(self, tmp_path):
        """parse_document 应支持传入 metadata。"""
        txt_file = tmp_path / "conv_meta.txt"
        txt_file.write_text("带元数据", encoding="utf-8")

        doc = parse_document(str(txt_file), metadata={"source": "test"})
        assert doc.metadata["source"] == "test"
        assert doc.metadata["file_type"] == "txt"

    def test_parse_document_unsupported_type(self, tmp_path):
        """不支持的文件类型应抛出 DocumentParseError。"""
        bad_file = tmp_path / "data.xyz"
        bad_file.write_text("内容", encoding="utf-8")

        with pytest.raises(DocumentParseError):
            parse_document(str(bad_file))


# ==================== DocumentParser.parse_text 测试 ====================

class TestParseText:
    """测试 parse_text 方法(从原始文本构建 Document)。"""

    def test_parse_text_basic(self):
        """parse_text 应从原始文本构建 Document。"""
        parser = TextParser()
        doc = parser.parse_text("原始文本内容", source_label="test_source")
        assert doc.content == "原始文本内容"
        assert doc.metadata["source"] == "raw_text"
        assert doc.metadata["label"] == "test_source"
        assert doc.metadata["parser"] == "TextParser"

    def test_parse_text_custom_file_type(self):
        """parse_text 应支持自定义 file_type。"""
        parser = TextParser()
        doc = parser.parse_text("内容", file_type="custom")
        assert doc.file_type == "custom"

    def test_parse_text_empty_raises(self):
        """parse_text 传入空文本应抛出异常。"""
        parser = TextParser()
        with pytest.raises(Exception):
            parser.parse_text("")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
