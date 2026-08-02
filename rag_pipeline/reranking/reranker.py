# -*- coding: utf-8 -*-
"""
精排编排器
==========
串联交叉注意力重排序 + 噪声过滤,提供统一精排接口。

数据流:
    召回层产出的 RetrievedItem 列表
    → CrossEncoderReranker.rerank()  (交叉注意力打分 + 重新排序)
    → NoiseFilter.filter()           (阈值过滤 + 相关性校验 + 去重)
    → 精排后的高质量候选列表
"""

from typing import List, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import Query, RetrievedItem, RerankingError, timed, stage_error
from .cross_encoder_reranker import CrossEncoderReranker
from .noise_filter import NoiseFilter


class Reranker:
    """
    精排编排器:协调重排序与噪声过滤。

    用法:
        reranker = Reranker()
        filtered = reranker.rerank(query, retrieved_items)
    """

    def __init__(self, top_k: Optional[int] = None,
                 noise_threshold: Optional[float] = None):
        """
        初始化精排编排器。

        Args:
            top_k: 精排保留数量
            noise_threshold: 噪声过滤分数阈值
        """
        settings = get_settings()
        self.logger = get_logger(self.__class__.__name__)

        # top_k 为 None 时使用配置默认值;top_k=0 应被视为有效值而非"未指定"
        effective_top_k = top_k if top_k is not None else settings.rerank_top_k

        # 初始化子模块
        self.cross_encoder = CrossEncoderReranker(top_k=effective_top_k)
        self.noise_filter = NoiseFilter(
            score_threshold=noise_threshold if noise_threshold is not None else settings.noise_threshold,
            max_results=effective_top_k,
            min_results=1,  # 宁缺毋滥:最多保留1个兜底结果,不强制凑数
        )

    @timed
    def rerank(self, query: Query,
               items: List[RetrievedItem]) -> List[RetrievedItem]:
        """
        执行完整精排:重排序 + 噪声过滤。

        Args:
            query: 查询对象
            items: 召回层产出的候选列表

        Returns:
            精排过滤后的 RetrievedItem 列表

        Raises:
            RerankingError: 精排失败
        """
        if not items:
            self.logger.warning("精排输入为空,直接返回空列表")
            return []

        if not query or not query.text:
            raise RerankingError("查询对象或查询文本不能为空")

        self.logger.info("精排启动: %d 个候选", len(items))

        query_text = query.text[:50] if query and query.text else "未知查询"
        with stage_error(RerankingError, f"精排: {query_text}",
                         logger=self.logger):
            # Step 1: 交叉注意力重排序
            self.logger.info("[1/2] 交叉注意力重排序...")
            reranked = self.cross_encoder.rerank(query, items)
            self.logger.info("[1/2] 重排序完成: %d 个", len(reranked))

            # Step 2: 噪声过滤
            self.logger.info("[2/2] 噪声过滤...")
            filtered = self.noise_filter.filter(query, reranked)
            self.logger.info("[2/2] 过滤完成: %d 个", len(filtered))

            # 统计信息(以重排序结果为过滤前基准,确保移除数与分数范围正确)
            stats = self.noise_filter.get_filter_stats(reranked, filtered)
            self.logger.info(
                "精排完成: 输入 %d → 重排 %d → 过滤 %d (移除 %d, 模式=%s)",
                len(items), len(reranked), stats["output_count"],
                stats["removed"],
                "mock" if self.cross_encoder.is_mock_mode else "cross-encoder",
            )
            return filtered

    def rerank_only(self, query: Query,
                    items: List[RetrievedItem]) -> List[RetrievedItem]:
        """仅执行重排序,不过滤(供消融实验使用)。"""
        return self.cross_encoder.rerank(query, items)

    def filter_only(self, query: Query,
                    items: List[RetrievedItem]) -> List[RetrievedItem]:
        """仅执行噪声过滤,不重排(供消融实验使用)。"""
        return self.noise_filter.filter(query, items)

    @property
    def is_mock_mode(self) -> bool:
        """是否运行在 Mock 模式。"""
        return self.cross_encoder.is_mock_mode


# ==================== 便捷函数 ====================

def rerank(query: Query, items: List[RetrievedItem]) -> List[RetrievedItem]:
    """
    便捷函数:一键精排。

    Args:
        query: 查询对象
        items: 召回结果

    Returns:
        精排结果
    """
    reranker = Reranker()
    return reranker.rerank(query, items)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk

    setup_logging("INFO")
    print("=== 精排编排器自测 ===\n")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1"),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_id="c2"),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_id="c3"),
        Chunk(content="天气真好,适合出门散步。", chunk_id="c4"),  # 噪声
    ]

    items = [
        RetrievedItem(chunk=chunks[2], score=0.9, source="vector", rank=1),
        RetrievedItem(chunk=chunks[0], score=0.85, source="hybrid", rank=2),
        RetrievedItem(chunk=chunks[3], score=0.7, source="vector", rank=3),
        RetrievedItem(chunk=chunks[4], score=0.5, source="vector", rank=4),  # 噪声
        RetrievedItem(chunk=chunks[1], score=0.6, source="bm25", rank=5),
    ]

    query = Query(text="什么是检索增强生成?")
    reranker = Reranker()
    result = reranker.rerank(query, items)

    print(f"\n查询: {query.text}")
    print(f"模式: {'Mock' if reranker.is_mock_mode else 'Cross-Encoder'}")
    print(f"精排结果({len(result)} 个):")
    for item in result:
        print(f"  [{item.rank}] score={item.score:.4f} | {item.chunk.content[:50]}...")

    print("\n=== 自测完成 ===")
