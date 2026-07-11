# -*- coding: utf-8 -*-
"""
Phase 1 预处理层单元测试
========================
覆盖:文档解析器、语义切片器、结构提取器、元数据增强器、预处理编排器。

运行: pytest rag_pipeline/tests/test_phase1_preprocessing.py -v
"""

import os
import tempfile
from pathlib import Path

import pytest

from rag_pipeline.config import setup_logging, get_settings
from rag_pipeline.core import Document, Chunk, DocumentParseError, ChunkingError
from rag_pipeline.preprocessing import (
    DocumentParserFactory, TextParser, MarkdownParser,
    SemanticChunker, StructureExtractor, MetadataEnhancer,
    Preprocessor, parse_document, preprocess_text,
)


# ==================== 固件:测试用例数据 ====================

SAMPLE_MD = """# RAG 系统概述

RAG 是检索增强生成技术。它结合了信息检索与文本生成。

## 检索器

检索器负责从知识库召回相关文档。常见方法包括 BM25 和向量检索。

## 重排序器

重排序器对候选片段进行二次精排,通常使用交叉注意力模型。

| 指标 | 含义 |
|------|------|
| Faithfulness | 忠实度 |
| Precision | 精确率 |
"""

SAMPLE_TEXT = (
    "RAG 是检索增强生成技术。它结合了信息检索与文本生成。\n\n"
    "检索器负责从知识库召回相关文档。常见方法包括 BM25 和向量检索。\n\n"
    "重排序器使用 Cross-Encoder 模型进行精排。"
)


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    """模块级日志初始化。"""
    setup_logging("WARNING")  # 测试时降低日志级别


@pytest.fixture
def tmp_md_file():
    """创建临时 Markdown 文件。"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md",
                                     delete=False, encoding="utf-8") as f:
        f.write(SAMPLE_MD)
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def tmp_txt_file():
    """创建临时文本文件。"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f:
        f.write(SAMPLE_TEXT)
        path = f.name
    yield path
    os.unlink(path)


# ==================== 文档解析器测试 ====================

class TestDocumentParser:
    """测试多格式文档解析器。"""

    def test_text_parser(self, tmp_txt_file):
        """TextParser 应正确读取文本文件。"""
        parser = TextParser()
        doc = parser.parse(tmp_txt_file)
        assert doc.file_type == "txt"
        assert "RAG" in doc.content
        assert doc.metadata["file_type"] == "txt"

    def test_markdown_parser(self, tmp_md_file):
        """MarkdownParser 应解析 MD 并提取纯文本。"""
        parser = MarkdownParser()
        doc = parser.parse(tmp_md_file)
        assert doc.file_type == "md"
        assert "RAG" in doc.content
        # 应保留标题文本
        assert "概述" in doc.content or "检索器" in doc.content

    def test_factory_create_parser(self):
        """工厂应根据扩展名创建解析器。"""
        assert isinstance(DocumentParserFactory.create_parser("txt"), TextParser)
        assert isinstance(DocumentParserFactory.create_parser("md"), MarkdownParser)
        assert isinstance(DocumentParserFactory.create_parser("pdf"),
                          type(DocumentParserFactory.create_parser("pdf")))

    def test_factory_unsupported_type(self):
        """不支持的类型应抛出异常。"""
        with pytest.raises(DocumentParseError):
            DocumentParserFactory.create_parser("xyz")

    def test_parse_nonexistent_file(self):
        """不存在的文件应抛出异常。"""
        parser = TextParser()
        with pytest.raises(DocumentParseError):
            parser.parse("/nonexistent/file.txt")

    def test_parse_empty_file(self):
        """空文件应抛出异常。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            f.write("")
            path = f.name
        try:
            parser = TextParser()
            with pytest.raises(DocumentParseError):
                parser.parse(path)
        finally:
            os.unlink(path)

    def test_parse_text_method(self):
        """parse_text 应从原始文本构建 Document。"""
        parser = TextParser()
        doc = parser.parse_text("测试内容", source_label="test")
        assert doc.content == "测试内容"
        assert doc.metadata["source"] == "raw_text"

    def test_parse_document_convenience(self, tmp_txt_file):
        """便捷函数 parse_document 应正常工作。"""
        doc = parse_document(tmp_txt_file)
        assert "RAG" in doc.content

    def test_supported_types(self):
        """应返回支持的类型列表。"""
        types = DocumentParserFactory.get_supported_types()
        assert "txt" in types
        assert "md" in types
        assert "pdf" in types
        assert "docx" in types

    def test_register_custom_parser(self):
        """应支持注册自定义解析器。"""
        class CustomParser(TextParser):
            pass
        DocumentParserFactory.register_parser("custom", CustomParser)
        parser = DocumentParserFactory.create_parser("custom")
        assert isinstance(parser, CustomParser)


# ==================== 语义切片器测试 ====================

class TestSemanticChunker:
    """测试语义切片器。"""

    def test_recursive_strategy(self):
        """递归策略应正确切分。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, strategy="recursive")
        chunks = chunker.chunk_text(SAMPLE_TEXT)
        assert len(chunks) >= 2
        # 每个切片不应超过 chunk_size + 一定容差
        for c in chunks:
            assert len(c.content) <= 100  # 容差范围内

    def test_sliding_strategy(self):
        """滑动窗口策略应产出固定大小的切片。"""
        chunker = SemanticChunker(chunk_size=80, chunk_overlap=20, strategy="sliding")
        chunks = chunker.chunk_text(SAMPLE_TEXT)
        assert len(chunks) >= 2
        # 滑动窗口每个切片应不超过 chunk_size
        for c in chunks:
            assert len(c.content) <= 80

    def test_sentence_strategy(self):
        """句子感知策略不应在句子中间断开。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, strategy="sentence")
        chunks = chunker.chunk_text(SAMPLE_TEXT)
        assert len(chunks) >= 1
        # 每个切片应以句号或换行结尾
        for c in chunks:
            assert c.content[-1] in "。\n " or len(c.content) <= 50

    def test_semantic_strategy_accepted(self):
        """semantic 策略应被接受并产出切片(模型不可用时回退)。"""
        chunker = SemanticChunker(
            chunk_size=100, chunk_overlap=10, strategy="semantic",
        )
        assert chunker.strategy == "semantic"
        chunks = chunker.chunk_text(SAMPLE_TEXT)
        assert len(chunks) >= 1
        # 回退或正常都应产出有效切片
        for c in chunks:
            assert c.content.strip()

    def test_semantic_threshold_validation(self):
        """semantic_threshold 超出 [0,1] 范围应抛出异常。"""
        with pytest.raises(ChunkingError):
            SemanticChunker(strategy="semantic", semantic_threshold=1.5)
        with pytest.raises(ChunkingError):
            SemanticChunker(strategy="semantic", semantic_threshold=-0.1)

    def test_semantic_metadata(self):
        """semantic 策略切片元数据应记录策略名。"""
        chunker = SemanticChunker(
            chunk_size=100, strategy="semantic",
        )
        chunks = chunker.chunk_text(SAMPLE_TEXT, doc_id="doc-sem")
        for c in chunks:
            assert c.metadata["chunk_strategy"] == "semantic"

    def test_empty_content(self):
        """空内容应返回空列表。"""
        chunker = SemanticChunker()
        doc = Document(source_path="empty", content="", file_type="txt")
        assert chunker.chunk_document(doc) == []

    def test_short_content(self):
        """短内容应产出单个切片。"""
        chunker = SemanticChunker(chunk_size=500)
        chunks = chunker.chunk_text("短文本")
        assert len(chunks) == 1
        assert chunks[0].content == "短文本"

    def test_chunk_metadata(self):
        """切片应包含正确的元数据。"""
        chunker = SemanticChunker(chunk_size=100, strategy="recursive")
        chunks = chunker.chunk_text(SAMPLE_TEXT, doc_id="doc-1")
        for c in chunks:
            assert c.doc_id == "doc-1"
            assert c.chunk_index >= 0
            assert c.token_count > 0
            assert c.metadata["chunk_strategy"] == "recursive"

    def test_invalid_chunk_size(self):
        """非法 chunk_size 应抛出异常。"""
        with pytest.raises(ChunkingError):
            SemanticChunker(chunk_size=-1)

    def test_invalid_overlap(self):
        """overlap >= chunk_size 应抛出异常。"""
        with pytest.raises(ChunkingError):
            SemanticChunker(chunk_size=100, chunk_overlap=100)

    def test_invalid_strategy(self):
        """非法策略应抛出异常。"""
        with pytest.raises(ChunkingError):
            SemanticChunker(strategy="invalid")

    def test_merge_small_chunks(self):
        """过小的切片应被合并。"""
        chunker = SemanticChunker(
            chunk_size=100, min_chunk_size=30, strategy="recursive",
        )
        # 多个短段落
        text = "短句一。\n\n短句二。\n\n短句三。\n\n短句四。"
        chunks = chunker.chunk_text(text)
        # 合并后不应有过小切片(最后一个除外)
        for c in chunks[:-1]:
            assert len(c.content) >= 20  # 合并后应更大


# ==================== 结构提取器测试 ====================

class TestStructureExtractor:
    """测试结构化提取器。"""

    def test_heading_detection(self):
        """应识别 Markdown 标题。"""
        chunks = [
            Chunk(content="# 一级标题", chunk_index=0),
            Chunk(content="## 二级标题", chunk_index=1),
            Chunk(content="### 三级标题", chunk_index=2),
        ]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert chunks[0].structure_type == "heading"
        assert chunks[0].metadata["heading_level"] == 1
        assert chunks[1].metadata["heading_level"] == 2
        assert chunks[2].metadata["heading_level"] == 3

    def test_table_detection(self):
        """应识别表格结构。"""
        chunks = [
            Chunk(content="| 指标 | 含义 |\n|------|------|\n| A | 测试 |", chunk_index=0),
        ]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert chunks[0].structure_type == "table"
        assert chunks[0].metadata["table_cols"] == 2
        assert "指标" in chunks[0].metadata["table_header"]

    def test_list_detection(self):
        """应识别列表结构。"""
        chunks = [
            Chunk(content="- 项目一\n- 项目二\n- 项目三", chunk_index=0),
        ]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert chunks[0].structure_type == "list"
        assert chunks[0].metadata["list_type"] == "unordered"
        assert chunks[0].metadata["list_items"] == 3

    def test_paragraph_default(self):
        """普通文本应默认为段落。"""
        chunks = [Chunk(content="这是一段普通正文内容。", chunk_index=0)]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert chunks[0].structure_type == "paragraph"

    def test_heading_path(self):
        """非标题切片应记录所属标题路径。"""
        chunks = [
            Chunk(content="# 系统", chunk_index=0),
            Chunk(content="## 组件", chunk_index=1),
            Chunk(content="这是组件描述。", chunk_index=2),
        ]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert "heading_path" in chunks[2].metadata
        assert "系统" in chunks[2].metadata["heading_path"]

    def test_outline_extraction(self):
        """应正确提取标题大纲。"""
        chunks = [
            Chunk(content="# 标题A", chunk_index=0),
            Chunk(content="正文", chunk_index=1),
            Chunk(content="## 标题B", chunk_index=2),
        ]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        outline = extractor.get_heading_outline(chunks)
        assert len(outline) == 2
        assert outline[0]["level"] == 1
        assert outline[1]["level"] == 2

    def test_cn_heading(self):
        """应识别中文编号标题。"""
        chunks = [Chunk(content="第一章 系统概述", chunk_index=0)]
        extractor = StructureExtractor()
        extractor.extract(chunks)
        assert chunks[0].structure_type == "heading"
        assert chunks[0].metadata["heading_level"] == 1


# ==================== 元数据增强器测试 ====================

class TestMetadataEnhancer:
    """测试元数据增强器。"""

    def test_fingerprint(self):
        """应添加内容指纹。"""
        chunks = [Chunk(content="测试内容", chunk_index=0)]
        MetadataEnhancer().enhance(chunks)
        assert "content_hash" in chunks[0].metadata
        assert chunks[0].metadata["content_length"] == 4

    def test_keywords(self):
        """应提取关键词。"""
        chunks = [Chunk(content="RAG 检索器 负责召回 文档。检索器 很重要。", chunk_index=0)]
        MetadataEnhancer().enhance(chunks)
        keywords = chunks[0].metadata.get("keywords", [])
        assert len(keywords) > 0
        assert "检索器" in keywords or "rag" in keywords

    def test_statistics(self):
        """应添加统计信息。"""
        chunks = [Chunk(content="第一句。第二句。第三句。", chunk_index=0)]
        MetadataEnhancer().enhance(chunks)
        stats = chunks[0].metadata["stats"]
        assert stats["sentence_count"] == 3
        assert stats["char_count"] > 0

    def test_language_detection(self):
        """应检测语言。"""
        chunks = [
            Chunk(content="这是一段中文内容,包含很多汉字。", chunk_index=0),
            Chunk(content="This is an English text with words.", chunk_index=1),
        ]
        MetadataEnhancer().enhance(chunks)
        assert chunks[0].metadata["language"] == "zh"
        assert chunks[1].metadata["language"] == "en"

    def test_page_extraction(self):
        """应提取页码标记。"""
        chunks = [Chunk(content="[[PAGE:3]]\n这是第三页内容。", chunk_index=0)]
        MetadataEnhancer().enhance(chunks)
        assert chunks[0].metadata["page_number"] == 3
        assert "[[PAGE" not in chunks[0].content  # 标记应被移除

    def test_duplicate_detection(self):
        """应检测重复切片。"""
        chunks = [
            Chunk(content="相同内容", chunk_index=0),
            Chunk(content="相同内容", chunk_index=1),
            Chunk(content="不同内容", chunk_index=2),
        ]
        enhancer = MetadataEnhancer()
        enhancer.enhance(chunks)
        dups = enhancer.detect_duplicates(chunks)
        assert len(dups) == 1
        assert set(dups[0]) == {0, 1}

    def test_enhancement_summary(self):
        """应生成增强摘要。"""
        chunks = [
            Chunk(content="中文内容一", chunk_index=0),
            Chunk(content="中文内容二", chunk_index=1),
        ]
        enhancer = MetadataEnhancer()
        enhancer.enhance(chunks)
        summary = enhancer.get_enhancement_summary(chunks)
        assert summary["total_chunks"] == 2
        assert summary["with_fingerprint"] == 2
        assert "zh" in summary["language_dist"]


# ==================== 预处理编排器测试 ====================

class TestPreprocessor:
    """测试预处理编排器。"""

    def test_process_file(self, tmp_md_file):
        """应完整处理文件。"""
        preprocessor = Preprocessor(chunk_strategy="recursive")
        chunks = preprocessor.process_file(tmp_md_file)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.doc_id
            assert c.content
            assert c.metadata.get("enhanced") is True

    def test_process_text(self):
        """应完整处理原始文本。"""
        preprocessor = Preprocessor()
        chunks = preprocessor.process_text(SAMPLE_TEXT)
        assert len(chunks) >= 1
        assert chunks[0].metadata.get("enhanced") is True

    def test_structure_types_in_output(self, tmp_md_file):
        """输出应包含标题结构。"""
        # 使用小 chunk_size 让标题单独成切片
        preprocessor = Preprocessor(chunk_size=100, chunk_overlap=20)
        chunks = preprocessor.process_file(tmp_md_file)
        types = [c.structure_type for c in chunks]
        assert "heading" in types

    def test_convenience_functions(self):
        """便捷函数应正常工作。"""
        chunks = preprocess_text(SAMPLE_TEXT)
        assert len(chunks) >= 1
        assert chunks[0].content

    def test_process_to_context(self, tmp_md_file):
        """应写入 PipelineContext。"""
        preprocessor = Preprocessor()
        ctx = preprocessor.process_to_context(tmp_md_file)
        assert len(ctx.documents) == 1
        assert len(ctx.chunks) >= 1
        assert ctx.documents[0].doc_id == ctx.chunks[0].doc_id


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
