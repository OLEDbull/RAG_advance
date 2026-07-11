# -*- coding: utf-8 -*-
"""
语义切片器
==========
将 Document 的长文本切分为语义连贯的 Chunk,是预处理层的核心组件。

四种切片策略:
1. recursive   递归分割:按分隔符层级递归切分,优先在段落边界断开
2. sliding     滑动窗口:固定窗口大小 + 重叠,适合均匀切分
3. sentence    句子感知:以句子为最小单元,按 token 预算聚合
4. semantic    语义切分:基于 Embedding 相似度断层检测,切片内语义高度连贯

设计原则:
- 保证切片语义完整性,避免在句子中间断开
- 支持重叠,避免上下文丢失
- 生成 Chunk 对象,记录字符位置与 token 估算
- semantic 策略无 Embedding 模型时自动回退到 sentence 策略
"""

import re
import numpy as np
from typing import List, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, Document, ChunkingError, count_tokens_approx,
)
from rag_pipeline.retrieval.embedder import BaseEmbedder, create_embedder


class SemanticChunker:
    """
    语义切片器:将 Document 切分为 Chunk 列表。

    Attributes:
        chunk_size: 目标切片字符数
        chunk_overlap: 切片间重叠字符数
        min_chunk_size: 最小切片字符数(低于则与相邻切片合并)
        strategy: 切片策略(recursive/sliding/sentence)
    """

    # 递归分割使用的分隔符层级(从粗到细)
    _SEPARATORS = [
        "\n\n\n",  # 大段落分隔
        "\n\n",    # 段落分隔
        "\n",      # 换行
        "。",      # 中文句号
        ". ",      # 英文句号
        "!",       # 感叹号
        "?",       # 问号
        ";",       # 分号
        " ",       # 空格
        "",        # 字符级(最后兜底)
    ]

    # 句子结束符(用于句子感知策略)
    _SENTENCE_ENDINGS = re.compile(r"[。!?.!?]\s*")

    def __init__(self, chunk_size: Optional[int] = None,
                 chunk_overlap: Optional[int] = None,
                 min_chunk_size: Optional[int] = None,
                 strategy: str = "recursive",
                 semantic_threshold: Optional[float] = None,
                 semantic_batch_size: Optional[int] = None,
                 embedder: Optional[BaseEmbedder] = None):
        """
        初始化切片器。

        Args:
            chunk_size: 目标切片字符数,默认从配置读取
            chunk_overlap: 重叠字符数,默认从配置读取
            min_chunk_size: 最小切片字符数,默认从配置读取
            strategy: 切片策略(recursive/sliding/sentence/semantic)
            semantic_threshold: 语义切分相似度阈值,默认从配置读取
            semantic_batch_size: Embedding 批量计算大小,默认从配置读取
            embedder: 自定义 Embedder 实例(默认从配置自动创建)
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.min_chunk_size = min_chunk_size or settings.min_chunk_size
        self.strategy = strategy
        # 语义切分专用参数
        self.semantic_threshold = semantic_threshold or settings.semantic_threshold
        self.semantic_batch_size = semantic_batch_size or settings.semantic_batch_size
        self.logger = get_logger(self.__class__.__name__)

        # Embedder 抽象(支持 local / api 模式)
        self._embedder = embedder or create_embedder()

        # 参数校验
        if self.chunk_size <= 0:
            raise ChunkingError(
                f"chunk_size 必须大于 0,当前值: {self.chunk_size}",
            )
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ChunkingError(
                f"chunk_overlap 必须在 [0, chunk_size) 范围内,"
                f"当前 overlap={self.chunk_overlap}, size={self.chunk_size}",
            )
        if self.min_chunk_size < 0:
            raise ChunkingError(
                f"min_chunk_size 不能为负,当前值: {self.min_chunk_size}",
            )
        if strategy not in ("recursive", "sliding", "sentence", "semantic"):
            raise ChunkingError(
                f"不支持的切片策略: {strategy}",
                context={"supported": ["recursive", "sliding", "sentence", "semantic"]},
            )
        if not 0.0 <= self.semantic_threshold <= 1.0:
            raise ChunkingError(
                f"semantic_threshold 必须在 [0, 1] 范围内,当前值: {self.semantic_threshold}",
            )

    def chunk_document(self, document: Document) -> List[Chunk]:
        """
        将文档切分为 Chunk 列表。

        Args:
            document: 待切分的文档

        Returns:
            Chunk 对象列表

        Raises:
            ChunkingError: 切片过程中出现异常
        """
        if not document.content or not document.content.strip():
            self.logger.warning("文档内容为空,跳过切片: %s", document.source_path)
            return []

        try:
            self.logger.info(
                "开始切片: %s (策略=%s, 内容长度=%d 字符)",
                document.source_path, self.strategy, len(document.content),
            )

            # 根据策略选择切分方法
            if self.strategy == "recursive":
                text_pieces = self._recursive_split(document.content)
            elif self.strategy == "sliding":
                text_pieces = self._sliding_window_split(document.content)
            elif self.strategy == "semantic":
                text_pieces = self._semantic_split(document.content)
            else:  # sentence
                text_pieces = self._sentence_aware_split(document.content)

            # 合并过小的切片
            text_pieces = self._merge_small_pieces(text_pieces)

            # 构建 Chunk 对象
            chunks = self._build_chunks(document, text_pieces)

            self.logger.info(
                "切片完成: %s (产出 %d 个切片)", document.source_path, len(chunks),
            )
            return chunks

        except ChunkingError:
            raise
        except Exception as e:
            raise ChunkingError(
                f"切片失败: {document.source_path}",
                cause=e,
            ) from e

    def chunk_text(self, text: str, doc_id: str = "") -> List[Chunk]:
        """
        直接对文本进行切片(无需完整 Document 对象)。

        Args:
            text: 待切片的文本
            doc_id: 关联的文档 ID

        Returns:
            Chunk 列表
        """
        doc = Document(source_path="direct_text", content=text, file_type="txt")
        doc.doc_id = doc_id
        return self.chunk_document(doc)

    # ==================== 递归分割策略 ====================

    def _recursive_split(self, text: str) -> List[str]:
        """
        递归分割:按分隔符层级逐步切分,直到每段不超过 chunk_size。

        优先在高级别分隔符处断开(如段落),保持语义完整。

        Args:
            text: 待切分文本

        Returns:
            文本片段列表
        """
        return self._recursive_split_inner(text, self._SEPARATORS)

    def _recursive_split_inner(self, text: str, separators: List[str]) -> List[str]:
        """
        递归分割内部实现。

        Args:
            text: 待切分文本
            separators: 分隔符列表(从粗到细)

        Returns:
            文本片段列表
        """
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # 如果没有可用分隔符,强制按字符数切分
        if not separators:
            return self._force_split(text)

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # 字符级兜底
            return self._force_split(text)

        # 按当前分隔符切分
        parts = text.split(sep)
        result = []
        current = ""

        for part in parts:
            # 补回分隔符(保持语义)
            piece = part + sep if sep else part
            candidate = current + piece

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                # 当前片段已达上限
                if current.strip():
                    result.append(current.strip())
                # 若单个 part 已超过 chunk_size,递归用更细的分隔符切分
                if len(piece) > self.chunk_size:
                    sub_parts = self._recursive_split_inner(part, remaining_seps)
                    result.extend(sub_parts)
                    current = ""
                else:
                    current = piece

        # 收尾
        if current.strip():
            result.append(current.strip())

        return result

    def _force_split(self, text: str) -> List[str]:
        """强制按 chunk_size 切分(无分隔符时的兜底)。"""
        result = []
        for i in range(0, len(text), self.chunk_size):
            piece = text[i:i + self.chunk_size]
            if piece.strip():
                result.append(piece.strip())
        return result

    # ==================== 滑动窗口策略 ====================

    def _sliding_window_split(self, text: str) -> List[str]:
        """
        滑动窗口切分:固定窗口 + 重叠。

        简单高效,但不保证在语义边界断开。

        Args:
            text: 待切分文本

        Returns:
            文本片段列表
        """
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        result = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            piece = text[start:end]
            if piece.strip():
                result.append(piece.strip())
            start += step

        return result

    # ==================== 语义切分策略 ====================

    def _semantic_split(self, text: str) -> List[str]:
        """
        语义切分:基于 Embedding 相似度断层检测。

        流程:
        1. 将文本切分为句子
        2. 对每个句子生成 Embedding 向量
        3. 计算相邻句子的余弦相似度
        4. 在相似度低于阈值处标记为切分点(语义断层)
        5. 在切分点之间聚合句子,同时受 chunk_size 上限约束
        6. 无 Embedding 模型时回退到 sentence 策略

        Args:
            text: 待切分文本

        Returns:
            文本片段列表
        """
        sentences = self._split_sentences(text)
        if not sentences:
            return [text.strip()] if text.strip() else []

        # 单句直接返回
        if len(sentences) == 1:
            return [sentences[0]]

        # 获取句子 Embedding
        embeddings = self._get_embeddings(sentences)
        if embeddings is None:
            # Embedding 模型不可用,回退到句子感知策略
            self.logger.warning(
                "Embedding 模型不可用,semantic 策略回退到 sentence 策略"
            )
            return self._sentence_aware_split(text)

        # 计算相邻句子的余弦相似度
        similarities = self._compute_adjacent_similarities(embeddings)

        # 标记切分点:相似度低于阈值处为语义断层
        breakpoints = set()
        for i, sim in enumerate(similarities):
            if sim < self.semantic_threshold:
                breakpoints.add(i + 1)  # 在第 i+1 句之前切分

        self.logger.info(
            "语义切分: %d 句, %d 个断层点(阈值=%.2f)",
            len(sentences), len(breakpoints), self.semantic_threshold,
        )

        # 按切分点聚合句子,同时受 chunk_size 上限约束
        result = []
        current = ""
        for i, sentence in enumerate(sentences):
            candidate = current + sentence if current else sentence
            is_breakpoint = i in breakpoints
            too_long = len(candidate) > self.chunk_size

            if (is_breakpoint or too_long) and current.strip():
                result.append(current.strip())
                # 带重叠:保留上一段末尾作为上下文
                overlap = self._get_overlap_suffix(current)
                current = overlap + sentence
            else:
                current = candidate

        if current.strip():
            result.append(current.strip())

        return result

    def _get_embeddings(self, sentences: List[str]) -> Optional[np.ndarray]:
        """
        批量获取句子的 Embedding 向量。

        通过统一的 Embedder 抽象层编码,支持 local 和 api 两种模式。
        模型不可用时返回 None(触发回退到 sentence 策略)。

        Args:
            sentences: 句子列表

        Returns:
            (N, dim) 的 numpy 数组;模型不可用时返回 None
        """
        try:
            self.logger.info("获取句子 Embedding(语义切分)...")
            embeddings = self._embedder.encode(
                sentences,
                batch_size=self.semantic_batch_size,
                normalize=True,
            )
            return np.array(embeddings)
        except Exception as e:
            self.logger.warning("Embedding 获取失败: %s", e)
            return None

    @staticmethod
    def _compute_adjacent_similarities(embeddings: np.ndarray) -> List[float]:
        """
        计算相邻句子之间的余弦相似度。

        向量已 L2 归一化,点积即为余弦相似度。

        Args:
            embeddings: (N, dim) 归一化向量矩阵

        Returns:
            长度为 N-1 的相似度列表
        """
        n = len(embeddings)
        similarities = []
        for i in range(n - 1):
            # 归一化向量的点积 = 余弦相似度
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            similarities.append(sim)
        return similarities

    # ==================== 句子感知策略 ====================

    def _sentence_aware_split(self, text: str) -> List[str]:
        """
        句子感知切分:以句子为最小单元,按字符预算聚合。

        保证不在句子中间断开,适合问答场景。

        Args:
            text: 待切分文本

        Returns:
            文本片段列表
        """
        sentences = self._split_sentences(text)
        if not sentences:
            return [text.strip()] if text.strip() else []

        result = []
        current = ""

        for sentence in sentences:
            # 单句已超过 chunk_size,递归切分
            if len(sentence) > self.chunk_size:
                if current.strip():
                    result.append(current.strip())
                    current = ""
                sub_parts = self._recursive_split(sentence)
                result.extend(sub_parts)
                continue

            candidate = current + sentence if current else sentence
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.append(current.strip())
                # 带重叠:保留上一句末尾作为上下文
                overlap_text = self._get_overlap_suffix(current)
                current = overlap_text + sentence

        if current.strip():
            result.append(current.strip())

        return result

    def _split_sentences(self, text: str) -> List[str]:
        """
        将文本切分为句子列表。

        保留句子结束符,合并过短碎片。

        Args:
            text: 原始文本

        Returns:
            句子列表(含结束符)
        """
        # 按句子结束符切分,保留结束符
        parts = self._SENTENCE_ENDINGS.split(text)
        # 重新组合句子与结束符
        sentences = []
        current = ""
        for part in parts:
            current += part
            # 检查原文中是否有对应的结束符
            if len(current) > 0 and current[-1] in "。!?.!?":
                sentences.append(current)
                current = ""
            elif current and len(current) > self.chunk_size:
                # 过长的无标点段落直接加入
                sentences.append(current)
                current = ""
        if current.strip():
            sentences.append(current)
        return [s for s in sentences if s.strip()]

    def _get_overlap_suffix(self, text: str) -> str:
        """获取切片末尾的重叠文本。"""
        if not text or self.chunk_overlap <= 0:
            return ""
        overlap = text[-self.chunk_overlap:]
        # 尽量从词边界开始
        space_idx = overlap.find(" ")
        if 0 < space_idx < len(overlap) - 1:
            return overlap[space_idx + 1:]
        return overlap

    # ==================== 小切片合并 ====================

    def _merge_small_pieces(self, pieces: List[str]) -> List[str]:
        """
        合并过小的切片:长度低于 min_chunk_size 的与相邻切片合并。

        Args:
            pieces: 原始切片列表

        Returns:
            合并后的切片列表
        """
        if not pieces:
            return []

        merged = []
        buffer = ""

        for piece in pieces:
            if len(piece) < self.min_chunk_size:
                # 累积小切片
                candidate = buffer + "\n" + piece if buffer else piece
                if len(candidate) <= self.chunk_size:
                    buffer = candidate
                else:
                    if buffer:
                        merged.append(buffer)
                    buffer = piece
            else:
                if buffer:
                    merged.append(buffer)
                    buffer = ""
                merged.append(piece)

        if buffer:
            merged.append(buffer)

        return merged

    # ==================== 构建 Chunk 对象 ====================

    def _build_chunks(self, document: Document,
                      pieces: List[str]) -> List[Chunk]:
        """
        将文本片段构建为 Chunk 对象,计算字符位置与 token 估算。

        Args:
            document: 源文档
            pieces: 文本片段列表

        Returns:
            Chunk 对象列表
        """
        chunks = []
        search_start = 0

        for idx, piece in enumerate(pieces):
            # 在原文中查找位置(容错:片段可能经过 strip 处理)
            pos = document.content.find(piece[:50], search_start)
            if pos == -1:
                # 回退从头查找
                pos = document.content.find(piece[:50])
            if pos == -1:
                pos = search_start  # 兜底

            start_char = pos
            end_char = pos + len(piece)
            search_start = end_char

            chunk = Chunk(
                content=piece,
                doc_id=document.doc_id,
                chunk_index=idx,
                start_char=start_char,
                end_char=end_char,
                token_count=count_tokens_approx(piece),
                structure_type="paragraph",
                metadata={
                    "source_path": document.source_path,
                    "file_type": document.file_type,
                    "chunk_strategy": self.strategy,
                },
            )
            chunks.append(chunk)

        return chunks


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 语义切片器自测 ===")
    sample_text = (
        "RAG 是检索增强生成技术。它结合了信息检索与文本生成。\n\n"
        "检索器负责从知识库召回相关文档。常见方法包括 BM25 和向量检索。\n\n"
        "重排序器对候选片段进行二次精排,通常使用交叉注意力模型。"
        "它能捕获更精细的语义交互,显著提升排序质量。\n\n"
        "生成器基于检索上下文调用 LLM 生成答案。"
        "需关注引用溯源、置信度判断与幻觉抑制。"
    )

    for strategy in ["recursive", "sliding", "sentence"]:
        print(f"\n--- 策略: {strategy} ---")
        chunker = SemanticChunker(
            chunk_size=80, chunk_overlap=20, strategy=strategy,
        )
        chunks = chunker.chunk_text(sample_text, doc_id="test-doc")
        print(f"切片数: {len(chunks)}")
        for i, c in enumerate(chunks):
            print(f"  [{i}] tokens={c.token_count} | {c.content[:40]}...")

    print("\n=== 自测完成 ===")
