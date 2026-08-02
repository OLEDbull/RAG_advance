# -*- coding: utf-8 -*-
"""
向量稠密检索器
===============
基于 Embedding 编码 + FAISS 向量索引的语义检索模块。

工作原理:
1. 将 Chunk 内容通过 Embedding 编码器编码为高维向量
2. 构建 FAISS 索引加速最近邻搜索
3. 查询时将问题编码为向量,在索引中检索最相似的 Chunk

特性:
- 支持本地 SentenceTransformer 与 API 两种 Embedding 模式
- FAISS 加速(无 FAISS 时退化为 NumPy 暴力检索)
- 批量编码提升效率
- 余弦相似度归一化
- Embedder 懒加载(首次使用时才初始化)
"""

import numpy as np
from typing import List, Optional

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RetrievalError, validate_non_empty,
    stage_error, safe_call,
)
from rag_pipeline.core.cache_utils import TTLCache
from rag_pipeline.retrieval.embedder import BaseEmbedder, create_embedder


class VectorRetriever:
    """
    向量稠密检索器。

    用法:
        retriever = VectorRetriever()
        retriever.build_index(chunks)
        results = retriever.search(query, top_k=20)
    """

    def __init__(self, model_name: Optional[str] = None,
                 top_k: Optional[int] = None,
                 use_faiss: Optional[bool] = None,
                 embedder: Optional[BaseEmbedder] = None):
        """
        初始化向量检索器。

        Args:
            model_name: Embedding 模型名称(仅用于日志标识)
            top_k: 默认召回数量
            use_faiss: 是否使用 FAISS(默认从配置读取)
            embedder: 自定义 Embedder 实例(默认从配置自动创建)
        """
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.top_k = top_k or settings.vector_top_k
        self.use_faiss = use_faiss if use_faiss is not None else settings.use_faiss
        self.embedding_dim = settings.embedding_dim
        self.logger = get_logger(self.__class__.__name__)

        # Embedder 抽象(支持 local / api 模式)
        self._embedder = embedder or create_embedder()

        # 内部状态
        self._chunks: List[Chunk] = []
        self._vectors: Optional[np.ndarray] = None  # (N, dim) 归一化向量矩阵
        self._faiss_index = None  # FAISS 索引
        self._is_indexed = False

        # 查询向量编码缓存(基于 query 文本 hash),避免相同查询重复调用 Embedding API
        self._query_cache = TTLCache(ttl=300, max_entries=2000)

    def build_index(self, chunks: List[Chunk],
                    batch_size: Optional[int] = None) -> None:
        """
        构建向量索引:编码所有切片并建立 FAISS 索引。

        Args:
            chunks: 待索引的 Chunk 列表
            batch_size: 批量编码大小

        Raises:
            RetrievalError: 索引构建失败
        """
        # 清理旧索引
        self._release_faiss_index()
        self._vectors = None

        settings = get_settings()
        batch = batch_size or settings.batch_size

        if not chunks:
            raise RetrievalError("切片列表不能为空")

        self.logger.info("开始构建向量索引,共 %d 个切片", len(chunks))
        self._chunks = list(chunks)

        with stage_error(RetrievalError, "向量索引构建",
                         context={"model": self.model_name, "chunk_count": len(self._chunks)},
                         logger=self.logger):
            # 批量编码
            texts = [c.content for c in self._chunks]
            self.logger.info("编码 %d 个文本...", len(texts))
            self._vectors = self._embedder.encode(
                texts, batch_size=batch, normalize=True,
            )

            # 动态更新维度(兼容 local 模式下模型自动检测)
            self.embedding_dim = self._vectors.shape[1]

            # 构建 FAISS 索引(或退化为暴力检索)
            if self.use_faiss:
                self._build_faiss_index()
            else:
                self.logger.info("未启用 FAISS,使用 NumPy 暴力检索")

            self._is_indexed = True
            self.logger.info(
                "向量索引构建完成: %d 个向量,维度=%d",
                self._vectors.shape[0], self._vectors.shape[1],
            )

    def _build_faiss_index(self) -> None:
        """构建 FAISS 索引(Inner Product,配合归一化向量等价于余弦相似度)。"""
        try:
            import faiss

            dim = self._vectors.shape[1]
            # 使用 Inner Product 索引(向量已归一化,IP = 余弦相似度)
            self._faiss_index = faiss.IndexFlatIP(dim)
            # FAISS 要求 C-contiguous float32 数组,归一化运算后可能不连续
            contiguous_vectors = np.ascontiguousarray(self._vectors, dtype=np.float32)
            self._faiss_index.add(contiguous_vectors)
            self.logger.info("FAISS 索引构建完成(IndexFlatIP)")
        except ImportError:
            self.logger.warning("faiss 未安装,退化为 NumPy 暴力检索")
            self.use_faiss = False

    def _release_faiss_index(self) -> None:
        """安全释放 FAISS 索引资源。"""
        if self._faiss_index is not None:
            safe_call(self._faiss_index, "reset", logger=self.logger, warn_msg="FAISS 索引重置")
            self._faiss_index = None

    def _get_cached_query_vec(self, text: str) -> Optional[np.ndarray]:
        """从缓存获取查询向量(命中且未过期时返回向量副本)。"""
        return self._query_cache.get(text)

    def _set_cached_query_vec(self, text: str, vec: np.ndarray) -> None:
        """缓存查询向量。"""
        self._query_cache.set(text, vec)

    def search(self, query: Query, top_k: Optional[int] = None,
               query_vec: Optional[np.ndarray] = None) -> List[RetrievedItem]:
        """
        执行向量检索。

        Args:
            query: 查询对象
            top_k: 召回数量
            query_vec: 预计算的查询向量(可选),传入时跳过编码步骤。
                       支持外部预编码以实现并行检索优化。

        Returns:
            按相似度降序排列的 RetrievedItem 列表

        Raises:
            RetrievalError: 索引未构建或查询失败
        """
        if not self._is_indexed:
            raise RetrievalError("向量索引未构建,请先调用 build_index()")

        # 防御:close() 后 _vectors 可能为 None
        if self._vectors is None and (not self.use_faiss or self._faiss_index is None):
            raise RetrievalError("向量索引已释放,请重新构建")

        k = top_k or self.top_k
        k = min(k, len(self._chunks))  # 不超过索引大小
        validate_non_empty(query.text, "query.text")

        with stage_error(RetrievalError, f"向量检索: {query.text[:50]}",
                         logger=self.logger):
            # 获取查询向量:优先使用传入的预计算向量,其次查缓存,最后编码
            if query_vec is not None:
                query_vec = np.asarray(query_vec, dtype=np.float32)
                if query_vec.ndim == 1:
                    query_vec = query_vec.reshape(1, -1)
            else:
                cached = self._get_cached_query_vec(query.effective_text)
                if cached is not None:
                    query_vec = cached.reshape(1, -1).astype(np.float32)
                    self.logger.debug("查询向量缓存命中: '%s'", query.text[:30])
                else:
                    query_vec = self._embedder.encode(
                        [query.effective_text], normalize=True,
                    )
                    self._set_cached_query_vec(query.effective_text, query_vec[0])

            # 检索
            if self.use_faiss and self._faiss_index is not None:
                # FAISS 要求 C-contiguous 数组
                query_vec_contiguous = np.ascontiguousarray(query_vec, dtype=np.float32)
                scores, indices = self._faiss_index.search(query_vec_contiguous, k)
                scores = scores[0]
                indices = indices[0]
            else:
                # NumPy 暴力检索:点积(向量已归一化)
                scores = np.dot(self._vectors, query_vec[0])
                indices = np.argsort(scores)[::-1][:k]
                scores = scores[indices]

            # 构建 RetrievedItem
            results = []
            for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
                idx = int(idx)
                if idx < 0 or idx >= len(self._chunks):
                    continue
                results.append(RetrievedItem(
                    chunk=self._chunks[idx],
                    score=float(score),
                    source="vector",
                    rank=rank,
                ))

            self.logger.info(
                "向量检索完成: query='%s' | 召回 %d 个结果",
                query.text[:30], len(results),
            )
            return results

    def encode_query(self, text: str) -> np.ndarray:
        """
        将文本编码为向量(供外部调用)。

        使用查询向量缓存,相同文本不重复调用编码 API。

        Args:
            text: 待编码文本

        Returns:
            归一化后的向量
        """
        # 优先查缓存
        cached = self._get_cached_query_vec(text)
        if cached is not None:
            return np.array(cached, dtype=np.float32)
        vec = self._embedder.encode([text], normalize=True)
        result = np.array(vec[0], dtype=np.float32)
        self._set_cached_query_vec(text, result)
        return result

    def encode_texts(self, texts: List[str],
                     batch_size: Optional[int] = None) -> np.ndarray:
        """
        批量编码文本(供外部调用)。

        Args:
            texts: 文本列表
            batch_size: 批量大小

        Returns:
            归一化向量矩阵 (N, dim)
        """
        settings = get_settings()
        return self._embedder.encode(
            texts, batch_size=batch_size or settings.batch_size, normalize=True,
        )

    @property
    def is_indexed(self) -> bool:
        """索引是否已构建。"""
        return self._is_indexed

    @property
    def corpus_size(self) -> int:
        """索引语料大小。"""
        return len(self._chunks)

    def close(self) -> None:
        """释放资源。"""
        self._release_faiss_index()
        self._vectors = None
        self._query_cache.clear()
        safe_call(self._embedder, "close", logger=self.logger)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 向量检索器自测 ===")
    test_chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_index=0),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_index=1),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_index=2),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_index=3),
    ]

    retriever = VectorRetriever()
    retriever.build_index(test_chunks)

    query = Query(text="什么是语义检索?")
    results = retriever.search(query, top_k=3)

    print(f"\n查询: {query.text}")
    print(f"召回 {len(results)} 个结果:")
    for item in results:
        print(f"  [{item.rank}] score={item.score:.4f} | {item.chunk.content[:40]}...")

    print("\n=== 自测完成 ===")
