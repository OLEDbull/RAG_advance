# -*- coding: utf-8 -*-
"""预处理层:文档解析、语义切片、结构化提取、元数据增强。"""

from .document_parser import (
    DocumentParser,
    TextParser,
    MarkdownParser,
    DocxParser,
    PdfParser,
    HtmlParser,
    DocumentParserFactory,
    parse_document,
)
from .semantic_chunker import SemanticChunker
from .structure_extractor import StructureExtractor
from .metadata_enhancer import MetadataEnhancer
from .preprocessor import Preprocessor, preprocess_document, preprocess_text

__all__ = [
    # 解析器
    "DocumentParser", "TextParser", "MarkdownParser", "DocxParser",
    "PdfParser", "HtmlParser", "DocumentParserFactory", "parse_document",
    # 切片器
    "SemanticChunker",
    # 结构提取
    "StructureExtractor",
    # 元数据增强
    "MetadataEnhancer",
    # 编排器
    "Preprocessor", "preprocess_document", "preprocess_text",
]
