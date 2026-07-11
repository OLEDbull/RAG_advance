# -*- coding: utf-8 -*-
"""
交叉注意力重排序器
==================
基于 Cross-Encoder 模型对召回结果进行二次精排。

工作原理:
- 召回层(双塔模型)将 query 和 chunk 独立编码,速度快但交互浅
- 精排层(Cross-Encoder)将 [query, chunk] 拼接后联合编码,
  通过交叉注意力捕获深层语义交互,排序质量更高

特性:
- 基于 sentence-transformers 的 Cross-Encoder
- 批量打分提升效率
- 分数归一化到 [0, 1]
- 模型懒加载
- 支持 Mock 降级(无模型时基于关键词重叠打分)
"""

from typing import List, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RerankingError, validate_non_empty, tokenize_simple,
)


class CrossEncoderReranker:
    """
    交叉注意力重排序器。

    用法:
        reranker = CrossEncoderReranker()
        results = reranker.rerank(query, retrieved_items, top_k=10)
    """

    def __init__(self, model_name: Optional[str] = None,
                 top_k: Optional[int] = None):
        """
        初始化重排序器。

        Args:
            model_name: Cross-Encoder 模型名称
            top_k: 精排后保留数量
        """
        settings = get_settings()
        self.model_name = model_name or settings.rerank_model
        self.top_k = top_k or settings.rerank_top_k
        self.logger = get_logger(self.__class__.__name__)

        # 内部状态
        self._model = None
        self._model_loaded = False
        self._use_mock = False  # 是否降级为 Mock 模式

    def _load_model(self) -> None:
        """
        懒加载 Cross-Encoder 模型。

        加载失败时自动降级为 Mock 模式(基于关键词重叠)。
        """
        if self._model_loaded:
            return

        try:
            from sentence_transformers import CrossEncoder
            self.logger.info("加载 Cross-Encoder 模型: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
            self._model_loaded = True
            self.logger.info("Cross-Encoder 模型加载成功")
        except Exception as e:
            self.logger.warning(
                "Cross-Encoder 加载失败,降级为 Mock 模式: %s", e,
            )
            self._use_mock = True
            self._model_loaded = True

    def rerank(self, query: Query,
               items: List[RetrievedItem],
               top_k: Optional[int] = None) -> List[RetrievedItem]:
        """
        对召回结果进行交叉注意力重排序。

        Args:
            query: 查询对象
            items: 召回层产出的候选列表
            top_k: 精排后保留数量

        Returns:
            重排序后的 RetrievedItem 列表(score 已更新为 Cross-Encoder 分数)

        Raises:
            RerankingError: 重排序失败
        """
        if not items:
            return []

        validate_non_empty(query.text, "query.text")
        k = top_k or self.top_k

        # 加载模型
        self._load_model()

        self.logger.info(
            "开始重排序: %d 个候选 (模式=%s)",
            len(items), "mock" if self._use_mock else "cross-encoder",
        )

        try:
            # 计算分数
            if self._use_mock:
                scores = self._mock_score(query, items)
            else:
                scores = self._cross_encoder_score(query, items)

            # 归一化分数到 [0, 1]
            normalized = self._normalize_scores(scores)

            # 按分数降序排列
            indexed = list(enumerate(normalized))
            indexed.sort(key=lambda x: x[1], reverse=True)

            # 构建 重排序后的结果,截断到 top_k
            reranked = []
            for rank, (orig_idx, score) in enumerate(indexed[:k], start=1):
                item = items[orig_idx]
                # 更新分数与来源
                reranked_item = RetrievedItem(
                    chunk=item.chunk,
                    score=round(float(score), 6),
                    source="rerank",
                    rank=rank,
                )
                # 保留原始召回来源信息
                reranked_item.chunk.metadata["_recall_source"] = item.source
                reranked_item.chunk.metadata["_recall_score"] = item.score
                reranked.append(reranked_item)

            self.logger.info(
                "重排序完成: 输入 %d 个,输出 %d 个 (模式=%s)",
                len(items), len(reranked),
                "mock" if self._use_mock else "cross-encoder",
            )
            return reranked

        except RerankingError:
            raise
        except Exception as e:
            raise RerankingError(
                f"重排序失败: {query.text[:50]}",
                cause=e,
            ) from e

    def _cross_encoder_score(self, query: Query,
                              items: List[RetrievedItem]) -> List[float]:
        """
        使用 Cross-Encoder 对每个候选打分。

        Args:
            query: 查询对象
            items: 候选列表

        Returns:
            分数列表(与 items 顺序对应)
        """
        # 构建 [query, chunk] 对
        pairs = [[query.effective_text, item.chunk.content] for item in items]

        # 批量打分
        scores = self._model.predict(pairs, show_progress_bar=False)
        return scores.tolist()

    def _mock_score(self, query: Query,
                    items: List[RetrievedItem]) -> List[float]:
        """
        Mock 打分:基于关键词重叠率与余弦近似。

        当 Cross-Encoder 模型不可用时使用,保证流水线可运行。

        Args:
            query: 查询对象
            items: 候选列表

        Returns:
            分数列表
        """
        query_tokens = set(tokenize_simple(query.effective_text))
        scores = []

        for item in items:
            chunk_tokens = set(tokenize_simple(item.chunk.content))
            if not query_tokens or not chunk_tokens:
                scores.append(0.0)
                continue

            # Jaccard 相似度 + 词汇覆盖率
            overlap = query_tokens & chunk_tokens
            coverage = len(overlap) / len(query_tokens)
            jaccard = len(overlap) / len(query_tokens | chunk_tokens)

            # 综合分数(覆盖率权重更高)
            score = 0.7 * coverage + 0.3 * jaccard
            # 保留召回层分数的轻微影响
            score = 0.8 * score + 0.2 * min(item.score, 1.0)
            scores.append(score)

        return scores

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        将分数归一化到 [0, 1] 区间。

        使用 Min-Max 归一化;若所有分数相同则统一为 0.5。

        Args:
            scores: 原始分数

        Returns:
            归一化后的分数
        """
        if not scores:
            return []

        min_score = min(scores)
        max_score = max(scores)

        # 避免除零
        if max_score == min_score:
            return [0.5] * len(scores)

        # Min-Max 归一化
        return [
            (s - min_score) / (max_score - min_score)
            for s in scores
        ]

    @property
    def is_mock_mode(self) -> bool:
        """是否运行在 Mock 模式。"""
        return self._use_mock


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 交叉注意力重排序器自测 ===")

    # 构造召回结果
    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1"),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_id="c2"),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_id="c3"),
    ]

    items = [
        RetrievedItem(chunk=chunks[2], score=0.9, source="vector", rank=1),
        RetrievedItem(chunk=chunks[0], score=0.85, source="hybrid", rank=2),
        RetrievedItem(chunk=chunks[3], score=0.7, source="vector", rank=3),
        RetrievedItem(chunk=chunks[1], score=0.6, source="bm25", rank=4),
    ]

    query = Query(text="什么是检索增强生成?")
    reranker = CrossEncoderReranker(top_k=3)
    reranked = reranker.rerank(query, items, top_k=3)

    print(f"\n查询: {query.text}")
    print(f"模式: {'Mock' if reranker.is_mock_mode else 'Cross-Encoder'}")
    print(f"重排序结果({len(reranked)} 个):")
    for item in reranked:
        print(f"  [{item.rank}] score={item.score:.4f} | {item.chunk.content[:50]}...")

    print("\n=== 自测完成 ===")
