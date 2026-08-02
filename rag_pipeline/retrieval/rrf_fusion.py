# -*- coding: utf-8 -*-
"""
RRF 排序融合
============
将 BM25 稀疏检索与向量稠密检索的结果通过 RRF 算法融合排序。

RRF(Reciprocal Rank Fusion,倒数排名融合)是一种简单而有效的多路检索结果融合方法:
- 不依赖各路检索的原始分数(只依赖排名)
- 对不同检索器的分数尺度不敏感
- 公式: rrf_score(d) = Σ 1 / (k + rank_i(d))

特性:
- 支持任意数量的检索结果列表融合
- 参数 k 可调(k 越大,排名差异越平缓)
- 自动去重(同一 chunk_id 只保留最高排名)
- 返回统一格式的 RetrievedItem 列表
"""

import copy
from typing import List, Dict, Tuple, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import RetrievedItem, RetrievalError, stage_error


class RRFFusion:
    """
    RRF 排序融合器。

    用法:
        fusion = RRFFusion()
        results = fusion.fuse(bm25_results, vector_results)
    """

    def __init__(self, k: Optional[int] = None):
        """
        初始化 RRF 融合器。

        Args:
            k: RRF 平滑参数,默认从配置读取
        """
        settings = get_settings()
        self.k = k if k is not None else settings.rrf_k
        self.logger = get_logger(self.__class__.__name__)

        if self.k <= 0:
            raise RetrievalError(
                f"RRF 参数 k 必须大于 0,当前值: {self.k}",
            )

    def fuse(self, *result_lists: List[RetrievedItem]) -> List[RetrievedItem]:
        """
        融合多路检索结果。

        Args:
            *result_lists: 多路检索结果列表(每个为 RetrievedItem 列表)

        Returns:
            融合排序后的 RetrievedItem 列表

        Raises:
            RetrievalError: 融合失败
        """
        if not result_lists:
            return []

        # 过滤空列表
        non_empty_lists = [rl for rl in result_lists if rl]
        if not non_empty_lists:
            self.logger.warning("所有检索结果列表均为空")
            return []

        self.logger.info(
            "RRF 融合: %d 路检索结果(分别 %s 个)",
            len(non_empty_lists),
            [len(rl) for rl in non_empty_lists],
        )

        with stage_error(RetrievalError, "RRF 融合",
                         context={"num_lists": len(non_empty_lists),
                                  "total_items": sum(len(l) for l in non_empty_lists)},
                         logger=self.logger):
            # 收集每个 chunk 的 RRF 分数与最佳 RetrievedItem
            rrf_scores: Dict[str, float] = {}
            best_items: Dict[str, RetrievedItem] = {}
            source_info: Dict[str, List[str]] = {}

            for result_list in non_empty_lists:
                for item in result_list:
                    chunk_id = item.chunk.chunk_id

                    # RRF 分数累加: 1 / (k + rank)
                    rrf_score = 1.0 / (self.k + item.rank)
                    rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + rrf_score

                    # 保留分数最高的那个 RetrievedItem(用于获取 chunk 内容)
                    if chunk_id not in best_items or item.score > best_items[chunk_id].score:
                        best_items[chunk_id] = item

                    # 记录来源
                    if chunk_id not in source_info:
                        source_info[chunk_id] = []
                    if item.source not in source_info[chunk_id]:
                        source_info[chunk_id].append(item.source)

            # 按 RRF 分数降序排列
            sorted_ids = sorted(rrf_scores.keys(),
                                key=lambda cid: rrf_scores[cid], reverse=True)

            # 构建融合后的 RetrievedItem
            fused_results = []
            for rank, chunk_id in enumerate(sorted_ids, start=1):
                base_item = best_items[chunk_id]
                sources = source_info[chunk_id]
                # 多路命中的标记为 "hybrid",单路保留原来源
                source_label = "hybrid" if len(sources) > 1 else sources[0]

                fused_chunk = copy.copy(base_item.chunk)
                fused_chunk.metadata = dict(base_item.chunk.metadata)
                fused_chunk.metadata["_rrf_sources"] = sources
                fused_chunk.metadata["_rrf_score"] = rrf_scores[chunk_id]
                fused_item = RetrievedItem(
                    chunk=fused_chunk,
                    score=rrf_scores[chunk_id],
                    source=source_label,
                    rank=rank,
                )
                fused_results.append(fused_item)

            self.logger.info(
                "RRF 融合完成: 输入 %d 个候选,去重后 %d 个",
                sum(len(rl) for rl in non_empty_lists),
                len(fused_results),
            )
            return fused_results

    def fuse_with_scores(self, result_lists: List[List[Tuple[str, int]]]) -> List[Tuple[str, float]]:
        """
        融合多路结果(基于 chunk_id 与 rank 的轻量接口)。

        Args:
            result_lists: 多路结果,每路为 [(chunk_id, rank), ...]

        Returns:
            融合后的 [(chunk_id, rrf_score), ...] 降序排列
        """
        rrf_scores: Dict[str, float] = {}

        for result_list in result_lists:
            for chunk_id, rank in result_list:
                score = 1.0 / (self.k + rank)
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + score

        return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk, Query

    setup_logging("INFO")

    print("=== RRF 融合自测 ===")

    # 构造模拟检索结果
    chunks = [
        Chunk(content="切片A: RAG 概述", chunk_id="c1"),
        Chunk(content="切片B: BM25 算法", chunk_id="c2"),
        Chunk(content="切片C: 向量检索", chunk_id="c3"),
        Chunk(content="切片D: 重排序", chunk_id="c4"),
    ]

    # BM25 结果排序: A > B > C
    bm25_results = [
        RetrievedItem(chunk=chunks[0], score=3.5, source="bm25", rank=1),
        RetrievedItem(chunk=chunks[1], score=2.8, source="bm25", rank=2),
        RetrievedItem(chunk=chunks[2], score=1.2, source="bm25", rank=3),
    ]

    # 向量检索结果排序: C > A > D
    vector_results = [
        RetrievedItem(chunk=chunks[2], score=0.9, source="vector", rank=1),
        RetrievedItem(chunk=chunks[0], score=0.85, source="vector", rank=2),
        RetrievedItem(chunk=chunks[3], score=0.7, source="vector", rank=3),
    ]

    fusion = RRFFusion(k=60)
    fused = fusion.fuse(bm25_results, vector_results)

    print(f"\n融合结果({len(fused)} 个):")
    for item in fused:
        sources = item.chunk.metadata.get("_rrf_sources", [])
        print(f"  [{item.rank}] score={item.score:.6f} | source={item.source} | "
              f"sources={sources} | {item.chunk.content}")

    # 验证: 切片A在两路中均排名靠前,应排第一
    assert fused[0].chunk.chunk_id == "c1"
    print("\n验证通过: 切片A(两路均靠前)排名第一")
    print("\n=== 自测完成 ===")
