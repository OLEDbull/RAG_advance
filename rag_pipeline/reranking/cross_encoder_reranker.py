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
import re

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RerankingError, stage_error,
    validate_non_empty,
    token_jaccard, token_coverage, clone_chunk_with_metadata,
)
from rag_pipeline.core.retry import retry_with_backoff, HTTP_RETRYABLE
from rag_pipeline.core.api_client import close_client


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
        self.rerank_mode = settings.rerank_mode
        self.api_base = settings.llm_api_base
        self.api_key = settings.llm_api_key
        self.logger = get_logger(self.__class__.__name__)

        # 内部状态
        self._model = None
        self._model_loaded = False
        self._use_mock = False  # 是否降级为 Mock 模式
        self._use_api = False  # 是否使用 API 模式

        # 如果配置为 mock 模式,直接标记,跳过模型加载
        if self.rerank_mode == "mock":
            self._use_mock = True
            self._model_loaded = True
            self.logger.info("精排模式: Mock(基于关键词重叠,不加载模型)")
        elif self.rerank_mode == "api":
            self._use_api = True
            self._model_loaded = True
            self.logger.info("精排模式: API(调用远程重排序服务,不加载模型)")

        # 复用 httpx 客户端(API 模式)
        self._http_client = None
        if self._use_api:
            try:
                import httpx
                self._http_client = httpx.Client(timeout=60.0)
            except ImportError:
                pass

    def _load_model(self) -> None:
        """
        懒加载 Cross-Encoder 模型。

        加载失败时自动降级为 Mock 模式(基于关键词重叠)。
        配置 rerank_mode=mock 时跳过加载。
        """
        if self._model_loaded:
            return

        # 配置为 mock 模式时直接跳过
        if self.rerank_mode == "mock":
            self._use_mock = True
            self._model_loaded = True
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
            len(items),
            "mock" if self._use_mock else ("api" if self._use_api else "cross-encoder"),
        )

        with stage_error(RerankingError, f"重排序: {query.text[:50]}",
                         logger=self.logger):
            # 计算分数
            if self._use_mock:
                scores = self._mock_score(query, items)
            elif self._use_api:
                try:
                    scores = self._api_score(query, items)
                except Exception as api_err:
                    self.logger.warning(
                        "API 重排序失败,降级为 Mock 模式: %s", api_err,
                    )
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
                # 深拷贝 chunk 并复制 metadata,避免污染原始 Chunk 对象
                reranked_chunk = clone_chunk_with_metadata(
                    item.chunk,
                    _recall_source=item.source,
                    _recall_score=round(float(item.score), 6),
                )
                reranked_item = RetrievedItem(
                    chunk=reranked_chunk,
                    score=round(float(score), 6),
                    source="rerank",
                    rank=rank,
                )
                reranked.append(reranked_item)

            self.logger.info(
                "重排序完成: 输入 %d 个,输出 %d 个 (模式=%s)",
                len(items), len(reranked),
                "mock" if self._use_mock else ("api" if self._use_api else "cross-encoder"),
            )
            return reranked

    def _api_score(self, query: Query,
                   items: List[RetrievedItem]) -> List[float]:
        """使用远程 API 对每个候选打分。"""
        try:
            import httpx
        except ImportError as e:
            raise RerankingError("httpx 库未安装", cause=e) from e

        with stage_error(RerankingError, f"API 重排序: {query.text[:50]}",
                         logger=self.logger):
            documents = [item.chunk.content for item in items]
            payload = {
                "model": self.model_name,
                "query": query.effective_text,
                "documents": documents,
                "top_n": len(documents),
            }

            self.logger.info("API 重排序: %d 个候选, 模型=%s", len(items), self.model_name)

            # 使用复用的 client，或在需要时创建
            client = self._http_client
            if client is None:
                client = httpx.Client(timeout=60.0)

            url = f"{self.api_base.rstrip('/')}/rerank"

            # 带重试的 API 调用(仅对网络/超时异常重试)
            response = retry_with_backoff(
                lambda: client.post(
                    url,
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                ),
                retryable_exceptions=HTTP_RETRYABLE,
            )
            response.raise_for_status()
            result = response.json()

            scores = [0.0] * len(items)
            for item in result.get("results", []):
                index = item.get("index", -1)
                score = item.get("relevance_score", 0.0)
                if 0 <= index < len(items):
                    scores[index] = float(score)

            self.logger.info("API 重排序完成: %d 个分数", len(scores))
            return scores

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
        Mock 打分:基于多维度相似度评估。

        当 Cross-Encoder 模型不可用时使用,保证流水线可运行。
        采用三层评分:
        1. TF-IDF 余弦相似度(语义级)
        2. 字符级 N-gram 重叠(中文友好)
        3. 召回层原始分数(融合信号)

        Args:
            query: 查询对象
            items: 候选列表

        Returns:
            分数列表
        """
        query_text = query.effective_text
        # 字符级 bigram(对中文效果好)
        query_chars = set(self._char_ngrams(query_text, n=2))

        scores = []

        for item in items:
            chunk_text = item.chunk.content
            chunk_chars = set(self._char_ngrams(chunk_text, n=2))

            # 维度 1: token 级覆盖率和 Jaccard(复用共享工具)
            coverage = token_coverage(query_text, chunk_text)
            jaccard = token_jaccard(query_text, chunk_text)

            # 维度 2: 字符级 bigram 重叠(对中文关键)
            if query_chars and chunk_chars:
                overlap_c = query_chars & chunk_chars
                char_coverage = len(overlap_c) / len(query_chars)
            else:
                char_coverage = 0.0

            # 维度 3: 原始子串匹配(精确匹配加分)
            substring_bonus = 0.0
            # 提取查询中的连续关键词短语(长度>=3)
            key_phrases = re.findall(r'[\u4e00-\u9fff]{3,}|[a-zA-Z]{3,}', query_text)
            for phrase in key_phrases:
                if phrase.lower() in chunk_text.lower():
                    substring_bonus += 0.1
            substring_bonus = min(substring_bonus, 0.3)

            # 综合分数
            token_score = 0.4 * coverage + 0.2 * jaccard
            char_score = 0.25 * char_coverage
            recall_score = 0.15 * min(item.score if item.score else 0.5, 1.0)

            score = token_score + char_score + recall_score + substring_bonus
            scores.append(score)

        return scores

    @staticmethod
    def _char_ngrams(text: str, n: int = 2) -> List[str]:
        """提取字符级 N-gram(过滤空白和标点)。"""
        # 只保留中文、英文、数字
        cleaned = re.sub(r'[^\u4e00-\u9fff a-zA-Z0-9]', '', text)
        if len(cleaned) < n:
            return [cleaned] if cleaned else []
        return [cleaned[i:i + n] for i in range(len(cleaned) - n + 1)]

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        将分数归一化到 [0, 1] 区间。

        - API 模式: 直接使用原始 relevance_score(已在 [0,1] 范围),
          跳过 Min-Max 归一化以避免分数压缩导致过度过滤。
        - Cross-Encoder / Mock 模式: 使用 Min-Max 归一化。

        Args:
            scores: 原始分数

        Returns:
            归一化后的分数
        """
        if not scores:
            return []

        # API 模式: 直接裁剪到 [0, 1],不做 Min-Max 归一化
        # 原因: API 返回的 relevance_score 本身就是归一化的概率值,
        # Min-Max 会把最低分压到 0,导致噪声过滤过度移除相关候选。
        if self._use_api:
            return [max(0.0, min(1.0, float(s))) for s in scores]

        min_score = min(scores)
        max_score = max(scores)

        # 避免除零
        if max_score == min_score:
            return [0.5] * len(scores)

        # Min-Max 归一化(Cross-Encoder / Mock 模式)
        return [
            (s - min_score) / (max_score - min_score)
            for s in scores
        ]

    def close(self) -> None:
        """释放资源。"""
        close_client(self._http_client)
        self._http_client = None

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
