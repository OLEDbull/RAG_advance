# -*- coding: utf-8 -*-
"""
预处理编排器
============
串联预处理层四步流水线:解析 → 切片 → 结构提取 → 元数据增强。

提供统一入口,支持从文件或原始文本两种输入方式。
"""

import os
from typing import List, Optional, Dict, Any

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Document, Chunk, DocumentParseError, ChunkingError,
    PipelineContext, safe_call, timed,
)
from .document_parser import DocumentParserFactory, parse_document
from .semantic_chunker import SemanticChunker
from .structure_extractor import StructureExtractor
from .metadata_enhancer import MetadataEnhancer


class Preprocessor:
    """
    预处理编排器:协调解析、切片、结构提取、元数据增强四步。

    用法:
        preprocessor = Preprocessor()
        chunks = preprocessor.process_file("doc.pdf")
        # 或
        chunks = preprocessor.process_text("原始文本内容", file_type="txt")
    """

    def __init__(self,
                 chunk_strategy: str = "",
                 chunk_size: Optional[int] = None,
                 chunk_overlap: Optional[int] = None):
        """
        初始化预处理编排器。

        Args:
            chunk_strategy: 切片策略(recursive/sliding/sentence/semantic),
                            默认从配置读取
            chunk_size: 切片大小(默认从配置读取)
            chunk_overlap: 重叠大小(默认从配置读取)
        """
        settings = get_settings()
        self.logger = get_logger(self.__class__.__name__)

        # 初始化各子模块
        self.chunker = SemanticChunker(
            chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
            strategy=chunk_strategy or settings.chunk_strategy,
        )
        self.structure_extractor = StructureExtractor(
            extract_tables=settings.extract_tables,
            extract_headings=settings.extract_headings,
        )
        self.metadata_enhancer = MetadataEnhancer()

    @timed
    def process_file(self, file_path: str,
                     metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        完整预处理流水线:从文件路径输入。

        流程:解析文件 → 语义切片 → 结构提取 → 元数据增强

        Args:
            file_path: 文件路径
            metadata: 附加文档元数据

        Returns:
            增强后的 Chunk 列表

        Raises:
            DocumentParseError: 解析失败
            ChunkingError: 切片失败
        """
        self.logger.info("预处理流水线启动(文件): %s", file_path)

        # Step 1: 解析文档
        doc = parse_document(file_path, metadata=metadata)
        self.logger.info("[1/4] 解析完成: %s", doc.metadata.get("file_name", ""))

        # Step 2-4: 处理文档内容
        return self._process_document(doc)

    @timed
    def process_text(self, text: str,
                     source_label: str = "raw_text",
                     file_type: str = "txt",
                     metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        完整预处理流水线:从原始文本输入。

        Args:
            text: 原始文本
            source_label: 来源标签
            file_type: 文件类型标记
            metadata: 附加元数据

        Returns:
            增强后的 Chunk 列表
        """
        self.logger.info("预处理流水线启动(文本): %s (长度=%d)",
                         source_label, len(text))

        # 构建 Document
        doc = Document(
            source_path=source_label,
            content=text,
            file_type=file_type,
            metadata=metadata or {},
        )

        return self._process_document(doc)

    def process_document(self, document: Document) -> List[Chunk]:
        """
        对已解析的 Document 执行后续预处理(切片→结构→元数据)。

        Args:
            document: 已解析的文档

        Returns:
            增强后的 Chunk 列表
        """
        return self._process_document(document)

    def _process_document(self, doc: Document) -> List[Chunk]:
        """
        内部处理流程:切片 → 结构提取 → 元数据增强。

        Args:
            doc: 已解析的 Document

        Returns:
            增强后的 Chunk 列表
        """
        # Step 2: 语义切片
        chunks = self.chunker.chunk_document(doc)
        self.logger.info("[2/4] 切片完成: %d 个切片", len(chunks))

        if not chunks:
            self.logger.warning("切片结果为空,跳过后续步骤")
            return []

        # Step 3: 结构化提取
        chunks = self.structure_extractor.extract(chunks)
        self.logger.info("[3/4] 结构提取完成")

        # Step 4: 元数据增强
        chunks = self.metadata_enhancer.enhance(chunks)
        self.logger.info("[4/4] 元数据增强完成")

        # 输出摘要
        summary = self.metadata_enhancer.get_enhancement_summary(chunks)
        self.logger.info("预处理摘要: %s", summary)

        return chunks

    def process_to_context(self, file_path: str,
                           context: Optional[PipelineContext] = None) -> PipelineContext:
        """
        预处理并写入 PipelineContext(供流水线集成使用)。

        Args:
            file_path: 文件路径
            context: 已有上下文(可选,为 None 则新建)

        Returns:
            包含 documents 和 chunks 的 PipelineContext
        """
        if context is None:
            context = PipelineContext()

        doc = parse_document(file_path)
        context.documents.append(doc)

        chunks = self._process_document(doc)
        context.chunks.extend(chunks)

        return context

    def close(self) -> None:
        """释放预处理层占用的资源。"""
        safe_call(self.chunker, "close", logger=self.logger)
        self.logger.info("预处理层资源已释放")


# ==================== 便捷函数 ====================

def preprocess_document(file_path: str,
                        metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
    """
    便捷函数:一键预处理文档。

    Args:
        file_path: 文件路径
        metadata: 附加元数据

    Returns:
        Chunk 列表
    """
    preprocessor = Preprocessor()
    return preprocessor.process_file(file_path, metadata=metadata)


def preprocess_text(text: str,
                    source_label: str = "raw_text",
                    file_type: str = "txt") -> List[Chunk]:
    """
    便捷函数:一键预处理原始文本。

    Args:
        text: 原始文本
        source_label: 来源标签
        file_type: 文件类型标记

    Returns:
        Chunk 列表
    """
    preprocessor = Preprocessor()
    return preprocessor.process_text(text, source_label, file_type)


if __name__ == "__main__":
    # 模块自测:完整流水线
    from rag_pipeline.config import setup_logging

    setup_logging("INFO")
    print("=== 预处理编排器自测 ===\n")

    # 定位示例文档
    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample_doc.md"
    )
    sample_path = os.path.abspath(sample_path)

    if os.path.exists(sample_path):
        preprocessor = Preprocessor(chunk_strategy="recursive")
        chunks = preprocessor.process_file(sample_path)

        print(f"\n预处理产出: {len(chunks)} 个切片")
        print("-" * 60)
        for i, c in enumerate(chunks[:5]):  # 仅展示前 5 个
            print(f"\n[切片 {i}] type={c.structure_type} | tokens={c.token_count}")
            print(f"  content: {c.content[:80]}...")
            print(f"  keywords: {c.metadata.get('keywords', [])[:5]}")
            print(f"  language: {c.metadata.get('language', 'N/A')}")

        # 增强摘要
        print("\n" + "-" * 60)
        summary = preprocessor.metadata_enhancer.get_enhancement_summary(chunks)
        print("增强摘要:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
    else:
        print(f"示例文件不存在: {sample_path}")

    print("\n=== 自测完成 ===")
