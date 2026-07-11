# -*- coding: utf-8 -*-
"""
Phase 2 召回层单元测试
======================
覆盖:BM25 检索器、向量检索器、RRF 融合、召回编排器。

运行: pytest rag_pipeline/tests/test_phase2_retrieval.py -v
"""

import os
import numpy as np
import pytest

from rag_pipeline.config import setup_logging, get_settings
from rag_pipeline.core import Chunk, Query, RetrievedItem, RetrievalError
from rag_pipeline.retrieval import (
    BM25Retriever, VectorRetriever, RRFFusion, Retriever, retrieve,
)


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    """模块级日志初始化。"""
    setup_logging("WARNING")


@pytest.fixture
def sample_chunks():
    """测试用切片。"""
    return [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0", chunk_index=0),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1", chunk_index=1),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_id="c2", chunk_index=2),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_id="c3", chunk_index=3),
        Chunk(content="Ragas 框架提供忠实度、相关性等评估指标。", chunk_id="c4", chunk_index=4),
    ]


# ==================== BM25 检索器测试 ====================

class TestBM25Retriever:
    """测试 BM25 稀疏检索器。"""

    def test_build_index(self, sample_chunks):
        """应正确构建索引。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        assert retriever.is_indexed
        assert retriever.corpus_size == 5

    def test_search(self, sample_chunks):
        """应返回排序后的检索结果。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        query = Query(text="BM25 检索算法")
        results = retriever.search(query, top_k=3)
        assert len(results) <= 3
        assert all(r.source == "bm25" for r in results)
        # 分数应降序
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_search_relevance(self, sample_chunks):
        """BM25 检索应召回相关切片。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        query = Query(text="BM25 算法")
        results = retriever.search(query, top_k=5)
        # 包含 BM25 的切片应排名靠前
        top_ids = [r.chunk.chunk_id for r in results[:2]]
        assert "c1" in top_ids

    def test_empty_query(self, sample_chunks):
        """空查询应抛出校验异常。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        query = Query(text="")
        with pytest.raises((RetrievalError, Exception)):
            retriever.search(query)

    def test_no_index_error(self):
        """未构建索引应抛异常。"""
        retriever = BM25Retriever()
        with pytest.raises(RetrievalError):
            retriever.search(Query(text="test"))

    def test_empty_chunks_error(self):
        """空切片列表应抛异常。"""
        retriever = BM25Retriever()
        with pytest.raises(RetrievalError):
            retriever.build_index([])

    def test_rank_starts_from_1(self, sample_chunks):
        """rank 应从 1 开始。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        results = retriever.search(Query(text="检索"), top_k=3)
        for i, item in enumerate(results, 1):
            assert item.rank == i

    def test_get_scores(self, sample_chunks):
        """get_scores 应返回所有切片的分数。"""
        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)
        scores = retriever.get_scores(Query(text="检索"))
        assert len(scores) == 5


# ==================== 向量检索器测试 ====================

class TestVectorRetriever:
    """测试向量稠密检索器。"""

    def test_build_index(self, sample_chunks):
        """应正确构建向量索引。"""
        retriever = VectorRetriever(use_faiss=False)  # 测试用暴力检索更快
        retriever.build_index(sample_chunks)
        assert retriever.is_indexed
        assert retriever.corpus_size == 5

    def test_search(self, sample_chunks):
        """应返回排序后的检索结果。"""
        retriever = VectorRetriever(use_faiss=False)
        retriever.build_index(sample_chunks)
        query = Query(text="什么是语义检索?")
        results = retriever.search(query, top_k=3)
        assert len(results) <= 3
        assert all(r.source == "vector" for r in results)
        # 分数应降序
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_search_relevance(self, sample_chunks):
        """向量检索应召回语义相关切片。"""
        retriever = VectorRetriever(use_faiss=False)
        retriever.build_index(sample_chunks)
        query = Query(text="什么是检索增强生成?")
        results = retriever.search(query, top_k=3)
        # RAG 相关切片应在 Top3
        top_ids = [r.chunk.chunk_id for r in results[:3]]
        assert "c0" in top_ids

    def test_faiss_index(self, sample_chunks):
        """FAISS 索引应正常工作。"""
        retriever = VectorRetriever(use_faiss=True)
        try:
            retriever.build_index(sample_chunks)
            results = retriever.search(Query(text="检索"), top_k=3)
            assert len(results) > 0
        except ImportError:
            pytest.skip("faiss 未安装")

    def test_no_index_error(self):
        """未构建索引应抛异常。"""
        retriever = VectorRetriever(use_faiss=False)
        with pytest.raises(RetrievalError):
            retriever.search(Query(text="test"))

    def test_encode_query(self, sample_chunks):
        """encode_query 应返回向量。"""
        retriever = VectorRetriever(use_faiss=False)
        retriever.build_index(sample_chunks)
        vec = retriever.encode_query("测试文本")
        assert isinstance(vec, np.ndarray)
        assert vec.ndim == 1

    def test_encode_texts(self, sample_chunks):
        """encode_texts 应返回向量矩阵。"""
        retriever = VectorRetriever(use_faiss=False)
        retriever.build_index(sample_chunks)
        vecs = retriever.encode_texts(["文本一", "文本二"])
        assert vecs.shape[0] == 2


# ==================== RRF 融合测试 ====================

class TestRRFFusion:
    """测试 RRF 排序融合。"""

    def test_fuse_basic(self):
        """应正确融合两路结果。"""
        chunks = [
            Chunk(content="A", chunk_id="c1"),
            Chunk(content="B", chunk_id="c2"),
            Chunk(content="C", chunk_id="c3"),
        ]
        bm25_results = [
            RetrievedItem(chunk=chunks[0], score=3.0, source="bm25", rank=1),
            RetrievedItem(chunk=chunks[1], score=2.0, source="bm25", rank=2),
            RetrievedItem(chunk=chunks[2], score=1.0, source="bm25", rank=3),
        ]
        vector_results = [
            RetrievedItem(chunk=chunks[1], score=0.9, source="vector", rank=1),
            RetrievedItem(chunk=chunks[0], score=0.8, source="vector", rank=2),
        ]
        fusion = RRFFusion(k=60)
        fused = fusion.fuse(bm25_results, vector_results)
        assert len(fused) == 3  # 去重后
        # rank 从 1 开始
        for i, item in enumerate(fused, 1):
            assert item.rank == i

    def test_fuse_multi_source(self):
        """两路都命中的应标记为 hybrid。"""
        chunk = Chunk(content="A", chunk_id="c1")
        bm25_results = [RetrievedItem(chunk=chunk, score=1.0, source="bm25", rank=1)]
        vector_results = [RetrievedItem(chunk=chunk, score=0.9, source="vector", rank=1)]
        fusion = RRFFusion()
        fused = fusion.fuse(bm25_results, vector_results)
        assert fused[0].source == "hybrid"

    def test_fuse_single_source(self):
        """单路命中的应保留原来源。"""
        chunk = Chunk(content="A", chunk_id="c1")
        bm25_results = [RetrievedItem(chunk=chunk, score=1.0, source="bm25", rank=1)]
        fusion = RRFFusion()
        fused = fusion.fuse(bm25_results, [])
        assert fused[0].source == "bm25"

    def test_fuse_empty(self):
        """空输入应返回空列表。"""
        fusion = RRFFusion()
        assert fusion.fuse() == []
        assert fusion.fuse([], []) == []

    def test_fuse_score_ordering(self):
        """两路均靠前的应排名更高。"""
        chunks = [
            Chunk(content="A", chunk_id="c1"),  # BM25 rank=1, vec rank=2
            Chunk(content="B", chunk_id="c2"),  # BM25 rank=2, vec rank=1
            Chunk(content="C", chunk_id="c3"),  # BM25 rank=3, vec 未命中
        ]
        bm25 = [
            RetrievedItem(chunk=chunks[0], score=3, source="bm25", rank=1),
            RetrievedItem(chunk=chunks[1], score=2, source="bm25", rank=2),
            RetrievedItem(chunk=chunks[2], score=1, source="bm25", rank=3),
        ]
        vec = [
            RetrievedItem(chunk=chunks[1], score=0.9, source="vector", rank=1),
            RetrievedItem(chunk=chunks[0], score=0.8, source="vector", rank=2),
        ]
        fusion = RRFFusion(k=60)
        fused = fusion.fuse(bm25, vec)
        # c1 和 c2 分数应相同(都是 rank 1+2),c3 应最低
        assert fused[-1].chunk.chunk_id == "c3"

    def test_invalid_k(self):
        """k <= 0 应抛异常。"""
        with pytest.raises(RetrievalError):
            RRFFusion(k=0)
        with pytest.raises(RetrievalError):
            RRFFusion(k=-1)

    def test_fuse_with_scores(self):
        """轻量接口应正确工作。"""
        list1 = [("c1", 1), ("c2", 2)]
        list2 = [("c1", 2), ("c3", 1)]
        fusion = RRFFusion(k=60)
        result = fusion.fuse_with_scores([list1, list2])
        assert len(result) == 3
        # c1 在两路中都有,分数应最高
        assert result[0][0] == "c1"


# ==================== 召回编排器测试 ====================

class TestRetriever:
    """测试召回层编排器。"""

    def test_build_index(self, sample_chunks):
        """应构建双路索引。"""
        retriever = Retriever()
        retriever.build_index(sample_chunks)
        assert retriever.is_indexed
        assert retriever.corpus_size == 5

    def test_retrieve(self, sample_chunks):
        """应返回融合后的检索结果。"""
        retriever = Retriever()
        retriever.build_index(sample_chunks)
        query = Query(text="什么是 BM25 算法?")
        results = retriever.retrieve(query, top_k=5)
        assert len(results) > 0
        assert len(results) <= 5
        # rank 连续
        for i, item in enumerate(results, 1):
            assert item.rank == i

    def test_retrieve_bm25_only(self, sample_chunks):
        """仅 BM25 模式应工作。"""
        retriever = Retriever(use_vector=False)
        retriever.build_index(sample_chunks)
        results = retriever.retrieve(Query(text="检索"), top_k=3)
        assert len(results) > 0
        assert all(r.source == "bm25" for r in results)

    def test_retrieve_vector_only(self, sample_chunks):
        """仅向量模式应工作。"""
        retriever = Retriever(use_bm25=False)
        retriever.build_index(sample_chunks)
        results = retriever.retrieve(Query(text="检索"), top_k=3)
        assert len(results) > 0
        assert all(r.source == "vector" for r in results)

    def test_no_index_error(self):
        """未构建索引应抛异常。"""
        retriever = Retriever()
        with pytest.raises(RetrievalError):
            retriever.retrieve(Query(text="test"))

    def test_single_bm25_method(self, sample_chunks):
        """单路 BM25 方法应工作。"""
        retriever = Retriever()
        retriever.build_index(sample_chunks)
        results = retriever.retrieve_single_bm25(Query(text="检索"), top_k=3)
        assert all(r.source == "bm25" for r in results)

    def test_single_vector_method(self, sample_chunks):
        """单路向量方法应工作。"""
        retriever = Retriever()
        retriever.build_index(sample_chunks)
        results = retriever.retrieve_single_vector(Query(text="检索"), top_k=3)
        assert all(r.source == "vector" for r in results)

    def test_convenience_function(self, sample_chunks):
        """便捷函数应工作。"""
        results = retrieve(sample_chunks, Query(text="检索"), top_k=3)
        assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
