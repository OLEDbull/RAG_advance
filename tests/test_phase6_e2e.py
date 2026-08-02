# -*- coding: utf-8 -*-
"""
Phase 6 端到端集成测试
======================
验证完整五级流水线的端到端运行。

运行: pytest tests/test_phase6_e2e.py -v
"""

import os
import pytest

from rag_pipeline.config import setup_logging, get_settings
from rag_pipeline.core import GenerationResult, EvaluationMetrics
from rag_pipeline.pipeline import RAGPipeline, create_pipeline


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    setup_logging("WARNING")


@pytest.fixture(scope="module")
def sample_doc_path():
    """定位示例文档(tests/ 上一级即项目根目录)。"""
    path = os.path.join(
        os.path.dirname(__file__), "..", "data", "sample_doc.md"
    )
    path = os.path.abspath(path)
    if not os.path.exists(path):
        pytest.skip(f"示例文档不存在: {path}")
    return path


@pytest.fixture(scope="module")
def pipeline(sample_doc_path):
    """预构建流水线(模块级共享,避免重复索引构建)。"""
    p = RAGPipeline()
    p.ingest(sample_doc_path)
    return p


class TestRAGPipeline:
    """测试完整流水线。"""

    def test_ingest(self, pipeline):
        """应成功入库文档。"""
        assert pipeline.is_ready
        assert pipeline.chunk_count > 0

    def test_query_basic(self, pipeline):
        """应完成完整查询。"""
        result = pipeline.query("什么是 RAG 技术?")
        assert isinstance(result, GenerationResult)
        assert result.answer
        assert result.confidence > 0
        assert result.query is not None

    def test_query_with_citations(self, pipeline):
        """查询结果应包含引用。"""
        result = pipeline.query("BM25 是什么?")
        assert isinstance(result.citations, list)

    def test_query_confidence(self, pipeline):
        """应输出置信度。"""
        result = pipeline.query("重排序器的作用?")
        assert 0 <= result.confidence <= 1
        assert "is_confident" in result.metadata

    def test_query_metadata(self, pipeline):
        """应包含完整元数据。"""
        result = pipeline.query("什么是评估指标?")
        assert "llm_mode" in result.metadata
        assert "citation_count" in result.metadata
        assert "confidence_dimensions" in result.metadata

    def test_query_with_evaluation(self, pipeline):
        """带评估的查询应返回指标。"""
        result = pipeline.query(
            "什么是 RAG?",
            evaluate=True,
            ground_truth="RAG 是检索增强生成技术,结合检索与生成。",
        )
        assert "evaluation" in result.metadata

    def test_query_with_context(self, pipeline):
        """应返回完整上下文。"""
        from rag_pipeline.core import PipelineContext
        ctx = pipeline.query_with_context("什么是 BM25?")
        assert isinstance(ctx, PipelineContext)
        assert ctx.query is not None
        assert len(ctx.chunks) > 0
        assert len(ctx.retrieved_items) > 0
        assert ctx.result is not None

    def test_multiple_queries(self, pipeline):
        """应支持多次查询。"""
        questions = [
            "什么是 RAG?",
            "BM25 的原理是什么?",
            "如何评估 RAG 系统?",
        ]
        for q in questions:
            result = pipeline.query(q)
            assert result.answer

    def test_stats(self, pipeline):
        """应返回统计信息。"""
        stats = pipeline.get_stats()
        assert stats["is_ready"] is True
        assert stats["chunk_count"] > 0
        assert "llm_mode" in stats

    def test_not_ingested_error(self, monkeypatch):
        """未入库时查询应抛异常。"""
        # 跳过持久化状态加载,确保流水线为空(未入库状态)
        # 不使用 reset_settings(),避免污染后续测试的全局配置单例
        monkeypatch.setattr(
            RAGPipeline, "_load_persisted_state", lambda self: None
        )

        p = RAGPipeline()
        with pytest.raises(Exception):
            p.query("测试")

    def test_ingest_text(self):
        """应支持文本入库。"""
        p = RAGPipeline()
        count = p.ingest_text("RAG 是检索增强生成技术。BM25 是稀疏检索算法。", "test")
        assert count > 0
        assert p.is_ready

    def test_create_pipeline(self):
        """工厂函数应工作。"""
        p = create_pipeline()
        assert isinstance(p, RAGPipeline)


class TestEndToEndFlow:
    """端到端数据流验证。"""

    def test_full_flow_text_input(self):
        """应完成 文本入库→查询→评估 全流程。"""
        p = RAGPipeline()

        # 文本入库
        text = (
            "RAG 是检索增强生成技术,结合了信息检索与文本生成。"
            "它通过从知识库检索相关文档,为 LLM 提供事实依据。"
            "BM25 是基于词频与逆文档频率的稀疏检索算法。"
            "向量检索通过 Embedding 编码计算语义相似度。"
            "重排序器使用交叉注意力模型进行精排。"
        )
        count = p.ingest_text(text, "test_doc")
        assert count > 0

        # 查询
        result = p.query("什么是 RAG 技术?")
        assert result.answer
        assert len(result.answer) > 10

        # 评估
        metrics = p.evaluator.evaluate(
            result, "RAG 是检索增强生成技术,结合检索与生成。"
        )
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.faithfulness > 0

    def test_ablation_comparison(self, pipeline):
        """消融对比:完整 vs 仅BM25。"""
        from rag_pipeline.evaluation import EvalSample

        query_text = "什么是 BM25?"
        full_result = pipeline.query(query_text)

        # 构建评估样本
        full_sample = EvalSample(
            query=query_text,
            answer=full_result.answer,
            ground_truth="BM25 是基于词频与逆文档频率的稀疏检索算法。",
            contexts=[item.chunk.content for item in full_result.retrieved_items],
        )

        # 仅 BM25 结果
        bm25_items = pipeline.retriever.retrieve_single_bm25(
            full_result.query, top_k=5
        )
        bm25_contexts = [item.chunk.content for item in bm25_items]
        bm25_sample = EvalSample(
            query=query_text,
            answer=full_result.answer,  # 同答案不同上下文
            ground_truth="BM25 是基于词频与逆文档频率的稀疏检索算法。",
            contexts=bm25_contexts,
        )

        # 运行消融
        results = pipeline.evaluator.run_ablation({
            "full_pipeline": [full_sample],
            "bm25_only": [bm25_sample],
        })
        assert len(results) == 2

        # 生成报告
        report = pipeline.evaluator.generate_ablation_report(results)
        assert "消融对比" in report


class TestPipelineAdvancedFeatures:
    """测试流水线高级功能(流式查询、资源管理、切片清理等)。"""

    def test_query_stream_events(self, pipeline):
        """流式查询应产出完整事件序列。"""
        events = list(pipeline.query_stream("什么是 RAG?"))
        event_types = [e[0] for e in events]
        assert "retrieval" in event_types
        assert "done" in event_types

    def test_query_stream_retrieval_payload(self, pipeline):
        """retrieval 事件应包含检索结果。"""
        events = list(pipeline.query_stream("BM25"))
        retrieval_events = [e for e in events if e[0] == "retrieval"]
        assert len(retrieval_events) >= 1
        payload = retrieval_events[0][1]
        assert "count" in payload
        assert "items" in payload

    def test_query_stream_not_ingested(self, monkeypatch):
        """未入库时流式查询应抛异常。"""
        monkeypatch.setattr(
            RAGPipeline, "_load_persisted_state", lambda self: None
        )
        p = RAGPipeline()
        with pytest.raises(Exception):
            list(p.query_stream("测试"))

    def test_close_pipeline(self, monkeypatch):
        """close() 应安全释放资源不抛异常。"""
        from rag_pipeline.storage import DatabaseManager
        # 防止关闭共享的 DatabaseManager 单例连接,影响后续测试
        monkeypatch.setattr(DatabaseManager, "close", lambda self: None)
        p = RAGPipeline()
        p.ingest_text("关闭测试文本内容,用于验证资源释放。", "close_test")
        assert p.is_ready
        p.close()
        # close 后内存状态保留(仅释放连接,不清数据)
        assert p.chunk_count > 0

    def test_clear_chunks(self):
        """clear_chunks 应清除所有切片。"""
        p = RAGPipeline()
        p.ingest_text("测试文本用于清除。这是一个测试切片内容。", "clear_test")
        assert p.is_ready
        cleared = p.clear_chunks()
        assert cleared > 0
        assert not p.is_ready
        assert p.chunk_count == 0

    def test_clear_chunks_after_clear(self):
        """已清除后再次清除应返回 0。"""
        p = RAGPipeline()
        p.ingest_text("测试文本。清除后再次清除。", "double_clear_test")
        p.clear_chunks()
        cleared = p.clear_chunks()
        assert cleared == 0

    def test_clear_document_chunks(self):
        """clear_document_chunks 应仅清除指定文档的切片。"""
        p = RAGPipeline()
        p.ingest_text("文档 A 的内容,关于 RAG 技术。", "doc_a_test")
        p.ingest_text("文档 B 的内容,关于 BM25 算法。", "doc_b_test")
        total_before = p.chunk_count
        cleared = p.clear_document_chunks("doc_a_test")
        assert cleared > 0
        assert p.chunk_count < total_before
        assert p.is_ready  # 文档 B 的切片仍在

    def test_clear_document_chunks_not_found(self, pipeline):
        """清除不存在的文档应返回 0。"""
        cleared = pipeline.clear_document_chunks("nonexistent_doc_xyz")
        assert cleared == 0

    def test_get_chunks_list(self, pipeline):
        """get_chunks_list 应返回切片列表。"""
        chunks = pipeline.get_chunks_list(limit=5)
        assert isinstance(chunks, list)
        assert len(chunks) <= 5

    def test_get_chunks_grouped(self, pipeline):
        """get_chunks_grouped 应按来源分组。"""
        groups = pipeline.get_chunks_grouped()
        assert isinstance(groups, dict)
        assert len(groups) > 0

    def test_get_cache_stats(self, pipeline):
        """get_cache_stats 应返回缓存统计。"""
        stats = pipeline.get_cache_stats()
        assert isinstance(stats, dict)
        # 缓存启用时返回 L1/L2/L3 分层统计;禁用时返回 {"enabled": False}
        assert "enabled" in stats or "L1_response" in stats

    def test_clear_cache(self, pipeline):
        """clear_cache 应不抛异常。"""
        pipeline.clear_cache()

    def test_get_metrics_text(self, pipeline):
        """get_metrics_text 应返回字符串。"""
        text = pipeline.get_metrics_text()
        assert isinstance(text, str)

    def test_has_tracing(self, pipeline):
        """has_tracing 应返回布尔值。"""
        assert isinstance(pipeline.has_tracing, bool)

    def test_get_traces(self, pipeline):
        """get_traces 应返回列表。"""
        traces = pipeline.get_traces(limit=10)
        assert isinstance(traces, list)

    def test_has_db_manager(self, pipeline):
        """has_db_manager 应返回 True(测试环境启用了数据库)。"""
        assert pipeline.has_db_manager is True

    def test_db_query_history(self, pipeline):
        """查询后应能从数据库获取查询历史。"""
        pipeline.query("什么是 RAG?", session_id="test_session")
        history = pipeline.get_db_query_history(limit=10)
        assert isinstance(history, list)

    def test_clear_db_query_history(self, pipeline):
        """clear_db_query_history 应清除查询历史。"""
        pipeline.query("BM25 原理?", session_id="test_session_2")
        cleared = pipeline.clear_db_query_history()
        assert cleared >= 0
        # 清除后历史应为空
        history = pipeline.get_db_query_history(limit=10)
        assert len(history) == 0

    def test_async_query(self, pipeline):
        """async_query 应返回 GenerationResult。"""
        import asyncio
        result = asyncio.run(pipeline.async_query("什么是 RAG?"))
        assert isinstance(result, GenerationResult)
        assert result.answer

    def test_async_ingest_text(self):
        """async_ingest_text 应返回切片数。"""
        import asyncio
        p = RAGPipeline()
        count = asyncio.run(
            p.async_ingest_text("异步入库测试文本内容。", "async_test")
        )
        assert count > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
