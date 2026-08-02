# -*- coding: utf-8 -*-
"""
元数据增强器
============
为 Chunk 补充丰富的元数据,提升后续检索的精确性与可溯源性。

增强项:
1. 内容指纹:基于内容哈希去重
2. 语义标签:基于关键词提取的语义标签
3. 统计信息:字符数、句子数、平均句长
4. 时间戳:处理时间
5. 页码提取:从内容中识别 [[PAGE:N]] 标记
6. 上下文标题:从 heading_path 继承
7. 语言检测:中英文比例判断

设计原则:
- 纯增量更新,不覆盖已有元数据
- 每个增强项可独立开关
- 所有操作幂等,重复执行不产生副作用
"""

import re
from datetime import datetime
from typing import List, Dict, Any

from rag_pipeline.config import get_logger
from rag_pipeline.core import Chunk, compute_hash, count_chinese_chars, count_tokens_approx, tokenize_simple


class MetadataEnhancer:
    """
    元数据增强器:为 Chunk 列表补充结构化元数据。

    Attributes:
        enable_fingerprint: 启用内容指纹
        enable_keywords: 启用关键词提取
        enable_stats: 启用统计信息
        enable_page_extract: 启用页码提取
        enable_language: 启用语言检测
    """

    # 页码标记正则:由 PdfParser 注入的 [[PAGE:N]]
    _PAGE_MARKER = re.compile(r"\[\[PAGE:(\d+)\]\]")

    # 简易停用词表(中英文常见)
    _STOP_WORDS = {
        # 中文
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
        "一", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
        "没有", "看", "好", "自己", "这", "那", "它", "他", "她", "们",
        # 英文
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "and", "or", "not", "no", "with",
        "by", "from", "as", "it", "this", "that", "these", "those", "i", "you",
        "he", "she", "we", "they", "will", "would", "can", "could", "should",
    }

    def __init__(self, enable_fingerprint: bool = True,
                 enable_keywords: bool = True,
                 enable_stats: bool = True,
                 enable_page_extract: bool = True,
                 enable_language: bool = True):
        """
        初始化元数据增强器。

        Args:
            enable_fingerprint: 启用内容指纹
            enable_keywords: 启用关键词提取
            enable_stats: 启用统计信息
            enable_page_extract: 启用页码提取
            enable_language: 启用语言检测
        """
        self.enable_fingerprint = enable_fingerprint
        self.enable_keywords = enable_keywords
        self.enable_stats = enable_stats
        self.enable_page_extract = enable_page_extract
        self.enable_language = enable_language
        self.logger = get_logger(self.__class__.__name__)

    def enhance(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        对 Chunk 列表进行元数据增强。

        原地更新,同时返回引用便于链式调用。

        Args:
            chunks: 待增强的 Chunk 列表

        Returns:
            增强后的 Chunk 列表(同一批对象)
        """
        if not chunks:
            return chunks

        self.logger.info("开始元数据增强,共 %d 个切片", len(chunks))
        timestamp = datetime.now().isoformat()

        for chunk in chunks:
            # 清理页码标记(从内容中提取后移除)
            if self.enable_page_extract:
                self._extract_page_number(chunk)

            # 内容指纹
            if self.enable_fingerprint:
                self._add_fingerprint(chunk)

            # 关键词提取
            if self.enable_keywords:
                self._add_keywords(chunk)

            # 统计信息
            if self.enable_stats:
                self._add_statistics(chunk)

            # 语言检测
            if self.enable_language:
                self._add_language_info(chunk)

            # 处理时间戳
            chunk.metadata["processed_at"] = timestamp
            chunk.metadata["enhanced"] = True

        self.logger.info("元数据增强完成")
        return chunks

    def _extract_page_number(self, chunk: Chunk) -> None:
        """
        从内容中提取页码标记 [[PAGE:N]] 并移除标记文本。

        提取所有页码标记,记录首页码到 page_number,全部页码到 page_numbers,
        然后移除所有标记文本保持内容干净。

        Args:
            chunk: 待处理的 Chunk
        """
        matches = self._PAGE_MARKER.findall(chunk.content)
        if matches:
            page_nums = [int(m) for m in matches]
            chunk.metadata["page_number"] = page_nums[0]
            chunk.metadata["page_numbers"] = page_nums
            # 移除标记文本,保持内容干净
            chunk.content = self._PAGE_MARKER.sub("", chunk.content).strip()
            chunk.metadata["has_page_marker"] = True

    def _add_fingerprint(self, chunk: Chunk) -> None:
        """
        添加内容指纹(MD5 哈希),用于去重。

        Args:
            chunk: 待处理的 Chunk
        """
        fingerprint = compute_hash(chunk.content)
        chunk.metadata["content_hash"] = fingerprint
        chunk.metadata["content_length"] = len(chunk.content)

    def _add_keywords(self, chunk: Chunk,
                      max_keywords: int = 8) -> None:
        """
        提取简易关键词:基于词频统计 + 停用词过滤。

        非专业分词,采用正则切词 + 频率排序的轻量方案。

        Args:
            chunk: 待处理的 Chunk
            max_keywords: 最大关键词数量
        """
        if not chunk.content:
            return

        # 使用通用分词器进行中英文分词(英文≥2字符,中文2-gram)
        # tokenize_simple 内部已对英文 token 转小写,无需在此额外 lower
        words = tokenize_simple(chunk.content)

        # 过滤停用词并统计词频
        freq = {}
        for word in words:
            if word in self._STOP_WORDS or len(word) < 2:
                continue
            freq[word] = freq.get(word, 0) + 1

        # 取 Top N
        keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        top_keywords = [kw for kw, count in keywords[:max_keywords]]

        if top_keywords:
            chunk.metadata["keywords"] = top_keywords
            chunk.metadata["keyword_scores"] = {
                kw: count for kw, count in keywords[:max_keywords]
            }

    def _add_statistics(self, chunk: Chunk) -> None:
        """
        添加文本统计信息。

        Args:
            chunk: 待处理的 Chunk
        """
        content = chunk.content
        if not content:
            return

        # 句子数(按中英文句号/问号/感叹号统计)
        sentences = re.split(r"[。!?.!?]+", content)
        sentences = [s for s in sentences if s.strip()]

        char_count = len(content)
        sentence_count = len(sentences)
        avg_sentence_len = char_count / sentence_count if sentence_count > 0 else 0

        # 段落数(按空行分割)
        paragraphs = [p for p in content.split("\n\n") if p.strip()]

        chunk.metadata["stats"] = {
            "char_count": char_count,
            "sentence_count": sentence_count,
            "paragraph_count": len(paragraphs),
            "avg_sentence_length": round(avg_sentence_len, 1),
            "token_count": chunk.token_count,
        }

    def _add_language_info(self, chunk: Chunk) -> None:
        """
        检测文本语言(中文比例),标注主语言。

        Args:
            chunk: 待处理的 Chunk
        """
        content = chunk.content
        if not content:
            return

        # 统计中英文字符
        chinese_chars = count_chinese_chars(content)
        english_chars = sum(1 for ch in content if ch.isascii() and ch.isalpha())
        total = chinese_chars + english_chars

        if total == 0:
            return

        chinese_ratio = chinese_chars / total
        if chinese_ratio > 0.5:
            language = "zh"
        elif chinese_ratio < 0.1:
            language = "en"
        else:
            language = "mixed"

        chunk.metadata["language"] = language
        chunk.metadata["chinese_ratio"] = round(chinese_ratio, 2)

    def detect_duplicates(self, chunks: List[Chunk]) -> List[List[int]]:
        """
        检测内容重复的切片(基于内容指纹)。

        Args:
            chunks: 所有切片

        Returns:
            重复组列表,每组为重复切片的 index 列表
        """
        hash_groups: Dict[str, List[int]] = {}
        for idx, chunk in enumerate(chunks):
            h = chunk.metadata.get("content_hash")
            if h:
                hash_groups.setdefault(h, []).append(idx)

        # 仅返回有重复的组(>1 个)
        return [group for group in hash_groups.values() if len(group) > 1]

    def get_enhancement_summary(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        生成增强结果摘要。

        Args:
            chunks: 增强后的切片列表

        Returns:
            摘要字典
        """
        if not chunks:
            return {"total_chunks": 0}

        languages = [c.metadata.get("language", "unknown") for c in chunks]
        struct_types = [c.structure_type for c in chunks]
        has_keywords = sum(1 for c in chunks if c.metadata.get("keywords"))

        return {
            "total_chunks": len(chunks),
            "with_fingerprint": sum(1 for c in chunks if c.metadata.get("content_hash")),
            "with_keywords": has_keywords,
            "with_stats": sum(1 for c in chunks if c.metadata.get("stats")),
            "with_page": sum(1 for c in chunks if c.metadata.get("page_number")),
            "language_dist": {
                lang: languages.count(lang) for lang in set(languages)
            },
            "structure_dist": {
                st: struct_types.count(st) for st in set(struct_types)
            },
            "duplicates": self.detect_duplicates(chunks),
        }


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk

    setup_logging("INFO")
    print("=== 元数据增强器自测 ===")

    test_chunks = [
        Chunk(content="# RAG 系统概述\n\nRAG 是检索增强生成技术,结合了检索与生成。", chunk_index=0),
        Chunk(content="[[PAGE:1]]\n检索器负责从知识库召回相关文档。BM25 是常见的稀疏检索算法。", chunk_index=1),
        Chunk(content="重排序器使用 Cross-Encoder 模型进行精排,能捕获语义交互。", chunk_index=2),
        Chunk(content="检索器负责从知识库召回相关文档。BM25 是常见的稀疏检索算法。", chunk_index=3),  # 重复
    ]

    enhancer = MetadataEnhancer()
    enhancer.enhance(test_chunks)

    for c in test_chunks:
        print(f"\n[{c.chunk_index}] type={c.structure_type}")
        print(f"  content: {c.content[:50]}...")
        print(f"  metadata: {c.metadata}")

    print("\n增强摘要:")
    summary = enhancer.get_enhancement_summary(test_chunks)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== 自测完成 ===")
