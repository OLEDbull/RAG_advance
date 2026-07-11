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

    def test_not_ingested_error(self):
        """未入库时查询应抛异常。"""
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
