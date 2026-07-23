# -*- coding: utf-8 -*-
"""
BM25 稀疏检索器
===============
基于 rank_bm25 库实现的关键词检索模块。

BM25(Best Matching 25)是经典的基于词频与逆文档频率的检索算法,
擅长精确关键词匹配,与向量稠密检索形成互补。

特性:
- 基于 Okapi BM25 算法
- 支持中英文分词(简易 jieba/空格分词)
- 构建索引后可多次查询
- 返回 RetrievedItem 列表,与向量检索结果格式统一
"""

import re
from typing import List, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RetrievalError, validate_non_empty,
)


class BM25Retriever:
    """
    BM25 稀疏检索器。

    用法:
        retriever = BM25Retriever()
        retriever.build_index(chunks)
        results = retriever.search(query, top_k=20)
    """

    def __init__(self, top_k: Optional[int] = None):
        """
        初始化 BM25 检索器。

        Args:
            top_k: 默认召回数量,默认从配置读取
        """
        settings = get_settings()
        self.top_k = top_k or settings.bm25_top_k
        self.logger = get_logger(self.__class__.__name__)

        # 内部状态
        self._chunks: List[Chunk] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25 = None  # BM25Okapi 实例
        self._is_indexed = False

    def build_index(self, chunks: List[Chunk]) -> None:
        """
        构建 BM25 索引。

        Args:
            chunks: 待索引的 Chunk 列表

        Raises:
            RetrievalError: 索引构建失败
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise RetrievalError(
                "rank_bm25 库未安装,无法构建 BM25 索引",
                cause=e,
            ) from e

        if not chunks:
            raise RetrievalError("切片列表不能为空")

        self.logger.info("开始构建 BM25 索引,共 %d 个切片", len(chunks))
        self._chunks = list(chunks)
        self._tokenized_corpus = [self._tokenize(c.content) for c in self._chunks]

        # 构建 BM25 索引
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._is_indexed = True
        self.logger.info("BM25 索引构建完成")

    def search(self, query: Query, top_k: Optional[int] = None) -> List[RetrievedItem]:
        """
        执行 BM25 检索。

        Args:
            query: 查询对象
            top_k: 召回数量(默认使用初始化时的 top_k)

        Returns:
            按相关性降序排列的 RetrievedItem 列表

        Raises:
            RetrievalError: 索引未构建或查询失败
        """
        if not self._is_indexed:
            raise RetrievalError("BM25 索引未构建,请先调用 build_index()")

        k = top_k or self.top_k
        validate_non_empty(query.text, "query.text")

        try:
            # 查询分词
            tokenized_query = self._tokenize(query.effective_text)
            if not tokenized_query:
                self.logger.warning("查询分词结果为空: %s", query.text)
                return []

            # 获取 BM25 分数
            scores = self._bm25.get_scores(tokenized_query)

            # 排序并取 TopK
            ranked_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:k]

            # 构建 RetrievedItem
            results = []
            for rank, idx in enumerate(ranked_indices, start=1):
                score = float(scores[idx])
                # 跳过零分(完全不匹配)
                if score <= 0:
                    continue
                item = RetrievedItem(
                    chunk=self._chunks[idx],
                    score=score,
                    source="bm25",
                    rank=rank,
                )
                results.append(item)

            self.logger.info(
                "BM25 检索完成: query='%s' | 召回 %d 个结果",
                query.text[:30], len(results),
            )
            return results

        except RetrievalError:
            raise
        except Exception as e:
            raise RetrievalError(
                f"BM25 检索失败: {query.text[:50]}",
                cause=e,
            ) from e

    def get_scores(self, query: Query) -> List[float]:
        """
        获取查询对所有切片的 BM25 原始分数。

        Args:
            query: 查询对象

        Returns:
            分数列表,与索引中切片顺序对应
        """
        if not self._is_indexed:
            raise RetrievalError("BM25 索引未构建")
        tokenized_query = self._tokenize(query.effective_text)
        return self._bm25.get_scores(tokenized_query).tolist()

    @property
    def is_indexed(self) -> bool:
        """索引是否已构建。"""
        return self._is_indexed

    @property
    def corpus_size(self) -> int:
        """索引语料大小。"""
        return len(self._chunks)

    def _tokenize(self, text: str) -> List[str]:
        """
        文本分词:中英文混合分词。

        策略:
        - 优先使用 jieba(若已安装)
        - 无 jieba 时,英文按空格/标点切分,中文按字符切分

        Args:
            text: 原始文本

        Returns:
            分词后的 token 列表
        """
        if not text:
            return []

        # 尝试使用 jieba 分词
        try:
            import jieba
            tokens = list(jieba.cut(text))
            # 过滤纯空白与标点,保留有意义的中文单字(如"网"、"库"等)
            result = []
            for t in tokens:
                t = t.strip().lower()
                if not t:
                    continue
                # 保留:多字符 token,或中文单字
                if len(t) > 1:
                    result.append(t)
                elif len(t) == 1 and '\u4e00' <= t <= '\u9fff':
                    result.append(t)
            return result
        except ImportError:
            self.logger.debug("jieba 未安装，使用退化分词")

        # 退化分词:英文按空格,中文按字符
        tokens = []
        # 英文单词
        en_words = re.findall(r"[a-zA-Z]{2,}", text)
        tokens.extend([w.lower() for w in en_words])
        # 中文连续字符段(按 2-gram 切分以提升匹配)
        chinese_segments = re.findall(r"[\u4e00-\u9fff]+", text)
        for seg in chinese_segments:
            if len(seg) <= 2:
                tokens.append(seg)
            else:
                # 2-gram 滑窗
                for i in range(len(seg) - 1):
                    tokens.append(seg[i:i + 2])
        return tokens


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== BM25 检索器自测 ===")
    test_chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_index=0),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_index=1),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_index=2),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_index=3),
    ]

    retriever = BM25Retriever()
    retriever.build_index(test_chunks)

    query = Query(text="什么是 BM25 检索算法?")
    results = retriever.search(query, top_k=3)

    print(f"\n查询: {query.text}")
    print(f"召回 {len(results)} 个结果:")
    for item in results:
        print(f"  [{item.rank}] score={item.score:.4f} | {item.chunk.content[:40]}...")

    print("\n=== 自测完成 ===")
