# -*- coding: utf-8 -*-
"""
召回层编排器
============
串联 BM25 稀疏检索 + 向量稠密检索 + RRF 融合,提供统一召回接口。

数据流:
    Chunk 列表 → BM25 索引 + 向量索引(并行构建)
    Query → BM25 检索 + 向量检索(并行查询) → RRF 融合 → 候选列表
"""

from typing import List, Optional
import concurrent.futures

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import Chunk, Query, RetrievedItem, RetrievalError, timed, stage_error, safe_call
from .bm25_retriever import BM25Retriever
from .vector_retriever import VectorRetriever
from .rrf_fusion import RRFFusion


class Retriever:
    """
    召回层编排器:协调双路检索与融合。

    用法:
        retriever = Retriever()
        retriever.build_index(chunks)
        results = retriever.retrieve(query, top_k=20)
    """

    def __init__(self, use_bm25: bool = True,
                 use_vector: bool = True,
                 rrf_k: Optional[int] = None):
        """
        初始化召回编排器。

        Args:
            use_bm25: 是否启用 BM25 检索
            use_vector: 是否启用向量检索
            rrf_k: RRF 融合参数
        """
        settings = get_settings()
        self.logger = get_logger(self.__class__.__name__)

        self.use_bm25 = use_bm25
        self.use_vector = use_vector

        # 初始化子模块
        self.bm25_retriever = BM25Retriever(top_k=settings.bm25_top_k) if use_bm25 else None
        self.vector_retriever = VectorRetriever(top_k=settings.vector_top_k) if use_vector else None
        self.rrf_fusion = RRFFusion(k=rrf_k)

        self._is_indexed = False

        # 复用线程池实例,避免高频查询时反复创建/销毁线程
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="retriever")

    @timed
    def build_index(self, chunks: List[Chunk]) -> None:
        """
        构建双路检索索引。

        Args:
            chunks: 待索引的切片列表

        Raises:
            RetrievalError: 索引构建失败
        """
        if not chunks:
            raise RetrievalError("切片列表不能为空")

        self.logger.info("开始构建召回索引,共 %d 个切片", len(chunks))

        with stage_error(RetrievalError, "召回索引构建",
                         context={"chunk_count": len(chunks)},
                         logger=self.logger):
            # 构建 BM25 索引
            if self.use_bm25:
                self.logger.info("[1/2] 构建 BM25 索引...")
                self.bm25_retriever.build_index(chunks)

            # 构建向量索引
            if self.use_vector:
                self.logger.info("[2/2] 构建向量索引...")
                self.vector_retriever.build_index(chunks)

            self._is_indexed = True
            self.logger.info("召回索引构建完成")

    @timed
    def retrieve(self, query: Query, top_k: Optional[int] = None) -> List[RetrievedItem]:
        """
        执行双路检索 + RRF 融合。

        优化:BM25 检索与向量检索通过 ThreadPoolExecutor 并行执行,
        并预计算查询向量(带缓存),减少约 50% 检索延迟。

        Args:
            query: 查询对象
            top_k: 最终返回数量(融合后截断)

        Returns:
            融合排序后的 RetrievedItem 列表

        Raises:
            RetrievalError: 检索失败
        """
        if not self._is_indexed:
            raise RetrievalError("召回索引未构建,请先调用 build_index()")

        settings = get_settings()
        final_k = top_k if top_k is not None else max(settings.bm25_top_k, settings.vector_top_k)

        with stage_error(RetrievalError, f"召回: {query.text[:50]}",
                         logger=self.logger):
            bm25_results: List[RetrievedItem] = []
            vector_results: List[RetrievedItem] = []

            # 预计算查询向量(使用缓存,相同查询不重复编码)
            # 提前执行编码,不等待 BM25 完成后才开始
            precomputed_vec = None
            if self.use_vector:
                self.logger.info("预计算查询向量...")
                precomputed_vec = self.vector_retriever.encode_query(query.effective_text)

            # 并行执行 BM25 检索与向量检索
            need_parallel = self.use_bm25 and self.use_vector
            if need_parallel:
                self.logger.info("并行双路检索中(BM25 + 向量)...")
                bm25_future = self._executor.submit(self.bm25_retriever.search, query)
                vector_future = self._executor.submit(
                    self.vector_retriever.search, query, None, precomputed_vec,
                )
                bm25_results = bm25_future.result()
                vector_results = vector_future.result()
            else:
                # 单路检索(无需并行)
                if self.use_bm25:
                    self.logger.info("BM25 检索中...")
                    bm25_results = self.bm25_retriever.search(query)
                if self.use_vector:
                    self.logger.info("向量检索中...")
                    vector_results = self.vector_retriever.search(
                        query, query_vec=precomputed_vec,
                    )

            # 融合
            if self.use_bm25 and self.use_vector:
                self.logger.info("RRF 融合中...")
                fused = self.rrf_fusion.fuse(bm25_results, vector_results)
            elif self.use_bm25:
                fused = bm25_results
            elif self.use_vector:
                fused = vector_results
            else:
                self.logger.warning("未启用任何检索器")
                return []

            # 截断到 top_k
            fused = fused[:final_k]

            self.logger.info(
                "召回完成: query='%s' | BM25=%d 向量=%d 融合=%d",
                query.text[:30], len(bm25_results),
                len(vector_results), len(fused),
            )
            return fused

    def retrieve_single_bm25(self, query: Query,
                              top_k: Optional[int] = None) -> List[RetrievedItem]:
        """仅使用 BM25 检索(供消融实验使用)。"""
        if not self.bm25_retriever or not self.bm25_retriever.is_indexed:
            raise RetrievalError("BM25 索引未构建")
        return self.bm25_retriever.search(query, top_k=top_k)

    def retrieve_single_vector(self, query: Query,
                                top_k: Optional[int] = None) -> List[RetrievedItem]:
        """仅使用向量检索(供消融实验使用)。"""
        if not self.vector_retriever or not self.vector_retriever.is_indexed:
            raise RetrievalError("向量索引未构建")
        return self.vector_retriever.search(query, top_k=top_k)

    @property
    def is_indexed(self) -> bool:
        """索引是否已构建。"""
        return self._is_indexed

    @property
    def corpus_size(self) -> int:
        """索引语料大小。"""
        if self.bm25_retriever and self.bm25_retriever.is_indexed:
            return self.bm25_retriever.corpus_size
        if self.vector_retriever and self.vector_retriever.is_indexed:
            return self.vector_retriever.corpus_size
        return 0

    def close(self) -> None:
        """释放检索器占用的资源(线程池、FAISS 索引、向量矩阵等)。"""
        self._executor.shutdown(wait=False)
        safe_call(self.vector_retriever, "close", logger=self.logger)
        safe_call(self.bm25_retriever, "close", logger=self.logger)
        self._is_indexed = False
        self.logger.info("召回层资源已释放")


# ==================== 便捷函数 ====================

def retrieve(chunks: List[Chunk], query: Query,
             top_k: Optional[int] = None) -> List[RetrievedItem]:
    """
    便捷函数:一键构建索引并检索。

    Args:
        chunks: 切片列表
        query: 查询对象
        top_k: 返回数量

    Returns:
        检索结果列表
    """
    retriever = Retriever()
    retriever.build_index(chunks)
    return retriever.retrieve(query, top_k=top_k)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging

    setup_logging("INFO")
    print("=== 召回层编排器自测 ===\n")

    test_chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_index=0),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_index=1),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_index=2),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_index=3),
        Chunk(content="Ragas 框架提供忠实度、相关性等评估指标。", chunk_index=4),
    ]

    retriever = Retriever()
    retriever.build_index(test_chunks)

    query = Query(text="什么是检索增强生成?")
    results = retriever.retrieve(query, top_k=5)

    print(f"\n查询: {query.text}")
    print(f"召回 {len(results)} 个结果:")
    for item in results:
        print(f"  [{item.rank}] score={item.score:.4f} | source={item.source} | "
              f"{item.chunk.content[:50]}...")

    print("\n=== 自测完成 ===")
