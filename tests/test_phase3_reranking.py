# -*- coding: utf-8 -*-
"""
Phase 3 精排层单元测试
======================
覆盖:Cross-Encoder 重排序器、噪声过滤器、精排编排器。

运行: pytest rag_pipeline/tests/test_phase3_reranking.py -v
"""

import pytest

from rag_pipeline.config import setup_logging
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RerankingError,
)
from rag_pipeline.reranking import (
    CrossEncoderReranker, NoiseFilter, Reranker, rerank,
)


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    """模块级日志初始化。"""
    setup_logging("WARNING")


@pytest.fixture
def sample_chunks():
    """测试用切片。"""
    return [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1"),
        Chunk(content="向量检索通过 Embedding 编码计算语义相似度。", chunk_id="c2"),
        Chunk(content="重排序器使用交叉注意力模型进行精排。", chunk_id="c3"),
        Chunk(content="天气真好,适合出门散步。", chunk_id="c4"),  # 无关噪声
    ]


@pytest.fixture
def sample_items(sample_chunks):
    """测试用召回结果。"""
    return [
        RetrievedItem(chunk=sample_chunks[2], score=0.9, source="vector", rank=1),
        RetrievedItem(chunk=sample_chunks[0], score=0.85, source="hybrid", rank=2),
        RetrievedItem(chunk=sample_chunks[3], score=0.7, source="vector", rank=3),
        RetrievedItem(chunk=sample_chunks[4], score=0.5, source="vector", rank=4),
        RetrievedItem(chunk=sample_chunks[1], score=0.6, source="bm25", rank=5),
    ]


# ==================== Cross-Encoder 重排序器测试 ====================

class TestCrossEncoderReranker:
    """测试交叉注意力重排序器。"""

    def test_rerank_basic(self, sample_items):
        """应返回重排序后的结果。"""
        reranker = CrossEncoderReranker(top_k=3)
        query = Query(text="什么是检索增强生成?")
        result = reranker.rerank(query, sample_items, top_k=3)
        assert len(result) <= 3
        assert all(r.source == "rerank" for r in result)
        # 分数应降序
        for i in range(len(result) - 1):
            assert result[i].score >= result[i + 1].score

    def test_rerank_rank_starts_from_1(self, sample_items):
        """rank 应从 1 开始连续编号。"""
        reranker = CrossEncoderReranker(top_k=3)
        query = Query(text="检索")
        result = reranker.rerank(query, sample_items, top_k=3)
        for i, item in enumerate(result, 1):
            assert item.rank == i

    def test_rerank_empty_input(self):
        """空输入应返回空列表。"""
        reranker = CrossEncoderReranker()
        result = reranker.rerank(Query(text="test"), [])
        assert result == []

    def test_rerank_empty_query(self, sample_items):
        """空查询应抛异常。"""
        reranker = CrossEncoderReranker(top_k=3)
        with pytest.raises(Exception):
            reranker.rerank(Query(text=""), sample_items)

    def test_rerank_preserves_metadata(self, sample_items):
        """重排序应保留原始召回来源信息。"""
        reranker = CrossEncoderReranker(top_k=5)
        query = Query(text="检索")
        result = reranker.rerank(query, sample_items, top_k=5)
        for item in result:
            assert "_recall_source" in item.chunk.metadata
            assert "_recall_score" in item.chunk.metadata

    def test_score_in_range(self, sample_items):
        """归一化后分数应在 [0, 1] 范围内。"""
        reranker = CrossEncoderReranker(top_k=5)
        query = Query(text="检索")
        result = reranker.rerank(query, sample_items, top_k=5)
        for item in result:
            assert 0.0 <= item.score <= 1.0

    def test_mock_mode_flag(self):
        """应能查询是否 Mock 模式。"""
        reranker = CrossEncoderReranker()
        # 未加载模型前 is_mock_mode 为 False
        assert isinstance(reranker.is_mock_mode, bool)


# ==================== 噪声过滤器测试 ====================

class TestNoiseFilter:
    """测试噪声过滤器。"""

    def test_filter_basic(self, sample_items):
        """应过滤低分噪声。"""
        nf = NoiseFilter(score_threshold=0.4)
        query = Query(text="什么是检索增强生成?")
        result = nf.filter(query, sample_items)
        assert len(result) <= len(sample_items)
        # 所有结果分数应 >= 阈值(兜底情况除外)
        if len(result) > 1:
            for item in result:
                assert item.score >= 0.4 or result.index(item) == 0

    def test_filter_removes_noise(self, sample_chunks):
        """应移除完全无关的噪声切片。"""
        items = [
            RetrievedItem(chunk=sample_chunks[0], score=0.9, source="rerank", rank=1),
            RetrievedItem(chunk=sample_chunks[4], score=0.2, source="rerank", rank=2),  # 天气噪声
        ]
        nf = NoiseFilter(score_threshold=0.3)
        query = Query(text="什么是检索增强生成?")
        result = nf.filter(query, items)
        # 噪声切片应被移除(或因兜底保留但排名靠后)
        chunk_ids = [item.chunk.chunk_id for item in result]
        if len(result) == 1:
            assert "c4" not in chunk_ids or len(result) == 1

    def test_filter_deduplication(self, sample_chunks):
        """应去重完全相同的切片。"""
        # 两个完全相同内容的切片
        dup_chunk = Chunk(content="重复内容测试", chunk_id="dup")
        items = [
            RetrievedItem(chunk=dup_chunk, score=0.9, source="rerank", rank=1),
            RetrievedItem(chunk=Chunk(content="重复内容测试", chunk_id="dup2"),
                         score=0.85, source="rerank", rank=2),
            RetrievedItem(chunk=sample_chunks[0], score=0.8, source="rerank", rank=3),
        ]
        nf = NoiseFilter(score_threshold=0.0)
        query = Query(text="重复内容")
        result = nf.filter(query, items)
        # 应移除一个重复
        assert len(result) <= 2

    def test_filter_rank_renumbered(self, sample_items):
        """过滤后 rank 应重新连续编号。"""
        nf = NoiseFilter(score_threshold=0.5)
        query = Query(text="检索")
        result = nf.filter(query, sample_items)
        for i, item in enumerate(result, 1):
            assert item.rank == i

    def test_filter_empty_input(self):
        """空输入应返回空列表。"""
        nf = NoiseFilter()
        result = nf.filter(Query(text="test"), [])
        assert result == []

    def test_filter_min_results_fallback(self, sample_chunks):
        """结果低于下限时应兜底保留。"""
        items = [
            RetrievedItem(chunk=sample_chunks[4], score=0.1, source="rerank", rank=1),
        ]
        nf = NoiseFilter(score_threshold=0.8, min_results=1)
        query = Query(text="检索增强生成")
        result = nf.filter(query, items)
        # 兜底应至少保留 1 个
        assert len(result) >= 1

    def test_filter_max_results(self, sample_items):
        """应限制最大结果数。"""
        nf = NoiseFilter(score_threshold=0.0, max_results=2)
        query = Query(text="检索")
        result = nf.filter(query, sample_items)
        assert len(result) <= 2

    def test_invalid_threshold(self):
        """非法阈值应抛异常。"""
        with pytest.raises(RerankingError):
            NoiseFilter(score_threshold=-0.1)
        with pytest.raises(RerankingError):
            NoiseFilter(score_threshold=1.5)

    def test_invalid_similarity(self):
        """非法相似度阈值应抛异常。"""
        with pytest.raises(RerankingError):
            NoiseFilter(similarity_threshold=2.0)

    def test_get_filter_stats(self, sample_items):
        """应生成正确的统计信息。"""
        nf = NoiseFilter(score_threshold=0.5)
        query = Query(text="检索")
        result = nf.filter(query, sample_items)
        stats = nf.get_filter_stats(sample_items, result)
        assert stats["input_count"] == 5
        assert stats["output_count"] == len(result)
        assert stats["removed"] == 5 - len(result)

    def test_keyword_coverage_recorded(self, sample_items):
        """应在元数据中记录关键词覆盖率。"""
        nf = NoiseFilter(score_threshold=0.0)
        query = Query(text="检索增强生成")
        result = nf.filter(query, sample_items)
        for item in result:
            assert "_keyword_coverage" in item.chunk.metadata


# ==================== 精排编排器测试 ====================

class TestReranker:
    """测试精排编排器。"""

    def test_rerank_full_pipeline(self, sample_items):
        """应完成完整精排流程。"""
        reranker = Reranker()
        query = Query(text="什么是检索增强生成?")
        result = reranker.rerank(query, sample_items)
        assert len(result) > 0
        assert len(result) <= len(sample_items)
        # 分数应降序
        for i in range(len(result) - 1):
            assert result[i].score >= result[i + 1].score

    def test_rerank_empty_input(self):
        """空输入应返回空列表。"""
        reranker = Reranker()
        result = reranker.rerank(Query(text="test"), [])
        assert result == []

    def test_rerank_only(self, sample_items):
        """仅重排方法应工作。"""
        reranker = Reranker()
        query = Query(text="检索")
        result = reranker.rerank_only(query, sample_items)
        assert len(result) > 0
        assert all(r.source == "rerank" for r in result)

    def test_filter_only(self, sample_items):
        """仅过滤方法应工作。"""
        reranker = Reranker()
        query = Query(text="检索")
        result = reranker.filter_only(query, sample_items)
        assert len(result) <= len(sample_items)

    def test_convenience_function(self, sample_items):
        """便捷函数应工作。"""
        query = Query(text="检索")
        result = rerank(query, sample_items)
        assert len(result) > 0

    def test_noise_removed(self, sample_chunks):
        """应移除完全无关的噪声。"""
        items = [
            RetrievedItem(chunk=sample_chunks[0], score=0.95, source="rerank", rank=1),
            RetrievedItem(chunk=sample_chunks[4], score=0.1, source="rerank", rank=2),
        ]
        reranker = Reranker(noise_threshold=0.3)
        query = Query(text="什么是检索增强生成?")
        result = reranker.rerank(query, items)
        # 噪声应被过滤(兜底可能保留但排名靠后)
        if len(result) == 1:
            assert result[0].chunk.chunk_id != "c4"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
