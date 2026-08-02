# -*- coding: utf-8 -*-
"""
噪声过滤器
==========
对精排后的结果进行噪声过滤,移除低相关性切片,提升生成质量。

过滤策略:
1. 阈值过滤:低于分数阈值的直接移除
2. 相关性校验:基于关键词覆盖率过滤无关切片
3. 去重过滤:移除内容高度相似的重复切片
4. 数量下限:保证至少保留 min_results 个结果(不足则放宽阈值)

设计原则:
- 宁缺毋滥:宁可少给上下文,也不引入噪声
- 兜底保障:至少保留 1 个结果,避免空上下文
- 可配置:阈值、去重相似度均可配置
"""

from typing import List, Optional, Set

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Query, RetrievedItem, RerankingError, compute_hash, stage_error,
    tokenize_simple,
    token_jaccard, token_coverage, clone_chunk_with_metadata,
)


class NoiseFilter:
    """
    噪声过滤器:移除低相关性、重复、无关的候选切片。

    用法:
        filter = NoiseFilter()
        filtered = filter.filter(query, reranked_items)
    """

    def __init__(self, score_threshold: Optional[float] = None,
                 similarity_threshold: float = 0.85,
                 min_results: int = 1,
                 max_results: int = 10):
        """
        初始化噪声过滤器。

        Args:
            score_threshold: 分数阈值,低于此值的移除(默认从配置读取)
            similarity_threshold: 去重相似度阈值(0-1),高于则判定为重复
            min_results: 最少保留结果数(兜底)
            max_results: 最多保留结果数
        """
        settings = get_settings()
        self.score_threshold = score_threshold if score_threshold is not None else settings.noise_threshold
        self.similarity_threshold = similarity_threshold
        self.min_results = min_results
        self.max_results = max_results
        self.logger = get_logger(self.__class__.__name__)

        # 参数校验
        if not 0.0 <= self.score_threshold <= 1.0:
            raise RerankingError(
                f"score_threshold 必须在 [0, 1] 范围内,当前: {self.score_threshold}",
            )
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise RerankingError(
                f"similarity_threshold 必须在 [0, 1] 范围内,当前: {self.similarity_threshold}",
            )
        if self.min_results < 0:
            raise RerankingError(
                f"min_results 不能为负,当前: {self.min_results}",
            )

    def filter(self, query: Query,
               items: List[RetrievedItem]) -> List[RetrievedItem]:
        """
        执行噪声过滤。

        流程:阈值过滤 → 相关性校验 → 去重 → 数量控制

        Args:
            query: 查询对象
            items: 精排后的候选列表

        Returns:
            过滤后的 RetrievedItem 列表

        Raises:
            RerankingError: 过滤失败
        """
        if not items:
            return []

        self.logger.info("开始噪声过滤: %d 个候选 (阈值=%.2f)",
                         len(items), self.score_threshold)

        with stage_error(RerankingError, "噪声过滤",
                         context={"query": query.text[:50]},
                         logger=self.logger):
            # Step 1: 阈值过滤
            filtered = self._filter_by_threshold(items)

            # Step 2: 相关性校验(关键词覆盖率)
            filtered = self._filter_by_relevance(query, filtered)

            # Step 3: 去重(内容相似度)
            filtered = self._deduplicate(filtered)

            # Step 4: 兜底保障(至少保留 min_results 个)
            # 宁缺毋滥策略:
            # 1. 先使用严格阈值过滤
            # 2. 不足时用宽松阈值(严格阈值的1/5,最低0.005)补充
            # 3. 宽松阈值仍不足时,只要存在 score >= 0.005 的片段,保留最高分的 min_results 个
            # 4. 所有片段 score < 0.005 时,接受空结果(全部无关,不如不给上下文)
            if len(filtered) < self.min_results and items:
                relaxed_threshold = max(self.score_threshold * 0.2, 0.005)
                relaxed = [item for item in items if item.score >= relaxed_threshold]
                relaxed = self._deduplicate(relaxed)
                if len(relaxed) >= self.min_results:
                    filtered = relaxed[:self.max_results]
                    self.logger.warning(
                        "严格阈值(%.3f)过滤后仅剩 %d 个,使用宽松阈值 %.3f 补充至 %d 个",
                        self.score_threshold,
                        len([i for i in items if i.score >= self.score_threshold]),
                        relaxed_threshold, len(filtered),
                    )
                else:
                    # 最后兜底:保留最高分的 N 个(分数 >= 0.005),避免 LLM 无上下文
                    absolute_min = 0.005
                    usable = [item for item in items if item.score >= absolute_min]
                    usable = self._deduplicate(usable)
                    usable.sort(key=lambda x: x.score, reverse=True)
                    if usable:
                        filtered = usable[:max(self.min_results, 1)]
                        self.logger.warning(
                            "宽松阈值 %.3f 下仅有 %d 个,保留最高分 %d 个(最低分 %.4f)",
                            relaxed_threshold, len(relaxed), len(filtered),
                            min(i.score for i in filtered),
                        )
                    else:
                        self.logger.warning(
                            "所有候选分数均 < %.3f,判定为全部无关,返回空结果",
                            absolute_min,
                        )

            # Step 5: 数量上限控制
            filtered = filtered[:self.max_results]

            # 重新编号 rank
            for rank, item in enumerate(filtered, start=1):
                item.rank = rank

            self.logger.info(
                "噪声过滤完成: 输入 %d → 输出 %d (移除 %d 个)",
                len(items), len(filtered), len(items) - len(filtered),
            )
            return filtered

    def _filter_by_threshold(self, items: List[RetrievedItem]) -> List[RetrievedItem]:
        """
        阈值过滤:移除分数低于阈值的候选。

        Args:
            items: 候选列表

        Returns:
            过滤后的列表
        """
        filtered = [item for item in items if item.score >= self.score_threshold]
        removed = len(items) - len(filtered)
        if removed > 0:
            self.logger.info(
                "阈值过滤: 移除 %d 个 (分数 < %.2f)", removed, self.score_threshold,
            )
        return filtered

    def _filter_by_relevance(self, query: Query,
                              items: List[RetrievedItem],
                              min_coverage: float = 0.05) -> List[RetrievedItem]:
        """
        相关性校验:基于查询关键词覆盖率过滤无关切片。

        覆盖率 = chunk 包含的查询关键词数 / 查询关键词总数
        低于 min_coverage 的视为噪声。

        Args:
            query: 查询对象
            items: 候选列表
            min_coverage: 最低覆盖率

        Returns:
            过滤后的列表
        """
        query_tokens = set(tokenize_simple(query.effective_text))
        if not query_tokens:
            # 无法提取查询关键词,跳过此步
            return items

        filtered = []
        for item in items:
            coverage = token_coverage(query.effective_text, item.chunk.content)

            if coverage >= min_coverage:
                # 复制 chunk 和 metadata,避免污染原始对象
                new_chunk = clone_chunk_with_metadata(
                    item.chunk, _keyword_coverage=round(coverage, 3),
                )
                filtered.append(RetrievedItem(
                    chunk=new_chunk,
                    score=item.score,
                    source=item.source,
                    rank=item.rank,
                ))
            else:
                self.logger.debug(
                    "相关性过滤: 移除覆盖率 %.3f 的切片: %s...",
                    coverage, item.chunk.content[:30],
                )

        # 如果全部被过滤,跳过此步(兜底)
        if not filtered:
            self.logger.warning("相关性校验移除了全部候选,跳过此步")
            return items

        return filtered

    def _deduplicate(self, items: List[RetrievedItem]) -> List[RetrievedItem]:
        """
        去重:移除内容高度相似的重复切片。

        基于 内容指纹(精确重复) + 字符相似度(近似重复) 双重检测。

        Args:
            items: 候选列表

        Returns:
            去重后的列表
        """
        if len(items) <= 1:
            return items

        seen_hashes: Set[str] = set()
        filtered = []

        for item in items:
            # 精确去重:内容指纹
            content_hash = compute_hash(item.chunk.content)
            if content_hash in seen_hashes:
                self.logger.debug("精确去重: 移除完全重复切片")
                continue
            seen_hashes.add(content_hash)

            # 近似去重:与已保留的切片比较相似度
            is_duplicate = False
            for kept in filtered:
                sim = self._text_similarity(item.chunk.content, kept.chunk.content)
                if sim >= self.similarity_threshold:
                    self.logger.debug(
                        "近似去重: 移除相似度 %.3f 的切片", sim,
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                filtered.append(item)

        return filtered

    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        计算两段文本的相似度(基于 Jaccard 系数)。

        Args:
            text1: 文本一
            text2: 文本二

        Returns:
            相似度 [0, 1]
        """
        return token_jaccard(text1, text2)

    def get_filter_stats(self, before: List[RetrievedItem],
                         after: List[RetrievedItem]) -> dict:
        """
        生成过滤统计信息。

        Args:
            before: 过滤前列表
            after: 过滤后列表

        Returns:
            统计字典
        """
        return {
            "input_count": len(before),
            "output_count": len(after),
            "removed": len(before) - len(after),
            "removal_rate": round((len(before) - len(after)) / max(len(before), 1), 3),
            "score_range_before": (
                min(i.score for i in before) if before else 0,
                max(i.score for i in before) if before else 0,
            ),
            "score_range_after": (
                min(i.score for i in after) if after else 0,
                max(i.score for i in after) if after else 0,
            ),
        }


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 噪声过滤器自测 ===")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1"),
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c2"),  # 重复
        Chunk(content="天气真好,适合出门散步。", chunk_id="c3"),  # 无关噪声
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_id="c4"),
    ]

    items = [
        RetrievedItem(chunk=chunks[0], score=0.95, source="rerank", rank=1),
        RetrievedItem(chunk=chunks[1], score=0.80, source="rerank", rank=2),
        RetrievedItem(chunk=chunks[2], score=0.90, source="rerank", rank=3),  # 重复
        RetrievedItem(chunk=chunks[3], score=0.35, source="rerank", rank=4),  # 噪声
        RetrievedItem(chunk=chunks[4], score=0.70, source="rerank", rank=5),
    ]

    query = Query(text="什么是检索增强生成?")
    nf = NoiseFilter(score_threshold=0.4, similarity_threshold=0.9)
    filtered = nf.filter(query, items)

    print(f"\n过滤前: {len(items)} 个")
    print(f"过滤后: {len(filtered)} 个")
    for item in filtered:
        print(f"  [{item.rank}] score={item.score:.4f} | {item.chunk.content[:40]}...")

    stats = nf.get_filter_stats(items, filtered)
    print(f"\n统计: {stats}")

    print("\n=== 自测完成 ===")
