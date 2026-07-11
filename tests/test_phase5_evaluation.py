# -*- coding: utf-8 -*-
"""
Phase 5 评估体系单元测试
========================
覆盖:Ragas 评估器、消融实验、评估编排器。

运行: pytest rag_pipeline/tests/test_phase5_evaluation.py -v
"""

import pytest

from rag_pipeline.config import setup_logging
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, GenerationResult,
    EvaluationMetrics, EvaluationError,
)
from rag_pipeline.evaluation import (
    RagasEvaluator, EvalSample,
    AblationStudy, AblationResult,
    Evaluator, evaluate,
)


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    setup_logging("WARNING")


@pytest.fixture
def sample_eval():
    """测试用评估样本。"""
    return EvalSample(
        query="什么是 RAG 技术?",
        answer="RAG 是检索增强生成技术,结合了信息检索与文本生成,通过检索文档为 LLM 提供依据。",
        ground_truth="RAG 是检索增强生成技术,结合检索与生成,从知识库检索文档辅助 LLM 生成答案。",
        contexts=[
            "RAG 是检索增强生成技术,结合了信息检索与文本生成。",
            "它通过从知识库检索相关文档,为 LLM 提供事实依据。",
        ],
    )


@pytest.fixture
def sample_evals():
    """多个测试样本。"""
    return [
        EvalSample(
            query="什么是 RAG?",
            answer="RAG 是检索增强生成技术。",
            ground_truth="RAG 是检索增强生成技术,结合检索与生成。",
            contexts=["RAG 是检索增强生成技术,结合了信息检索与文本生成。"],
        ),
        EvalSample(
            query="BM25 是什么?",
            answer="BM25 是基于词频的稀疏检索算法。",
            ground_truth="BM25 是基于词频与逆文档频率的稀疏检索算法。",
            contexts=["BM25 是基于词频与逆文档频率的稀疏检索算法。"],
        ),
    ]


# ==================== Ragas 评估器测试 ====================

class TestRagasEvaluator:
    """测试 Ragas 评估器。"""

    def test_evaluate_single(self, sample_eval):
        """应正确评估单条样本。"""
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate(sample_eval)
        assert isinstance(metrics, EvaluationMetrics)
        assert 0 <= metrics.faithfulness <= 1
        assert 0 <= metrics.answer_relevancy <= 1
        assert 0 <= metrics.context_precision <= 1
        assert 0 <= metrics.context_recall <= 1
        assert 0 <= metrics.answer_correctness <= 1

    def test_evaluate_batch(self, sample_evals):
        """应正确批量评估。"""
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate_batch(sample_evals)
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.custom_metrics.get("sample_count") == 2

    def test_evaluate_empty_batch(self):
        """空批量应返回空指标。"""
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate_batch([])
        assert metrics.faithfulness == 0.0

    def test_faithfulness_high(self):
        """答案完全基于上下文时忠实度应高。"""
        evaluator = RagasEvaluator()
        sample = EvalSample(
            query="RAG",
            answer="RAG 是检索增强生成技术",
            ground_truth="RAG 技术",
            contexts=["RAG 是检索增强生成技术"],
        )
        metrics = evaluator.evaluate(sample)
        assert metrics.faithfulness > 0.5

    def test_faithfulness_low(self):
        """答案编造信息时忠实度应低。"""
        evaluator = RagasEvaluator()
        sample = EvalSample(
            query="RAG",
            answer="量子计算是未来的核心技术",
            ground_truth="RAG 技术",
            contexts=["RAG 是检索增强生成技术"],
        )
        metrics = evaluator.evaluate(sample)
        assert metrics.faithfulness < 0.5

    def test_answer_relevancy(self, sample_eval):
        """答案相关问题相关性应高。"""
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate(sample_eval)
        assert metrics.answer_relevancy > 0.3

    def test_context_recall(self):
        """标准答案信息在上下文中时召回率应高。"""
        evaluator = RagasEvaluator()
        sample = EvalSample(
            query="RAG",
            answer="RAG 技术",
            ground_truth="RAG 是检索增强生成",
            contexts=["RAG 是检索增强生成技术,结合了检索与生成。"],
        )
        metrics = evaluator.evaluate(sample)
        assert metrics.context_recall > 0.3

    def test_answer_correctness_high(self):
        """答案与标准答案一致时正确性应高。"""
        evaluator = RagasEvaluator()
        sample = EvalSample(
            query="RAG",
            answer="RAG 是检索增强生成技术",
            ground_truth="RAG 是检索增强生成技术",
            contexts=["RAG 是检索增强生成技术"],
        )
        metrics = evaluator.evaluate(sample)
        assert metrics.answer_correctness > 0.5

    def test_evaluate_from_result(self):
        """应从 GenerationResult 评估。"""
        chunks = [Chunk(content="RAG 是检索增强生成技术", chunk_id="c0")]
        items = [RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1)]
        result = GenerationResult(
            answer="RAG 是检索增强生成技术",
            query=Query(text="什么是 RAG?"),
            retrieved_items=items,
        )
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate_from_result(result, "RAG 是检索增强生成技术")
        assert isinstance(metrics, EvaluationMetrics)

    def test_generate_report(self, sample_eval):
        """应生成报告。"""
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate(sample_eval)
        report = evaluator.generate_report(metrics, sample_count=1)
        assert "评估报告" in report
        assert "忠实度" in report
        assert "指标解读" in report


# ==================== 消融实验测试 ====================

class TestAblationStudy:
    """测试消融对比实验。"""

    def test_run_basic(self, sample_evals):
        """应运行消融实验。"""
        study = AblationStudy()
        results = study.run({
            "full_pipeline": sample_evals,
            "bm25_only": sample_evals,
        })
        assert len(results) == 2
        assert results[0].variant_name == "full_pipeline"
        assert results[1].variant_name == "bm25_only"

    def test_delta_computation(self):
        """应计算与基准的差异。"""
        study = AblationStudy()
        # 基准:高质量答案
        full_samples = [EvalSample(
            query="RAG", answer="RAG 是检索增强生成技术",
            ground_truth="RAG 是检索增强生成技术",
            contexts=["RAG 是检索增强生成技术"],
        )]
        # 变体:低质量答案
        weak_samples = [EvalSample(
            query="RAG", answer="不知道",
            ground_truth="RAG 是检索增强生成技术",
            contexts=["RAG 是检索增强生成技术"],
        )]
        results = study.run({
            "full_pipeline": full_samples,
            "no_rerank": weak_samples,
        })
        # 变体正确性应低于基准
        assert results[1].delta["answer_correctness"] < 0

    def test_generate_report(self, sample_evals):
        """应生成消融报告。"""
        study = AblationStudy()
        results = study.run({
            "full_pipeline": sample_evals,
            "bm25_only": sample_evals,
        })
        report = study.generate_report(results)
        assert "消融对比" in report
        assert "full_pipeline" in report
        assert "分析结论" in report

    def test_empty_variants(self):
        """空输入应返回空列表。"""
        study = AblationStudy()
        results = study.run({})
        assert results == []

    def test_unknown_variant_skipped(self, sample_evals):
        """未知变体应跳过。"""
        study = AblationStudy()
        results = study.run({
            "full_pipeline": sample_evals,
            "unknown_variant": sample_evals,
        })
        # 未知变体被跳过
        assert len(results) == 1

    def test_to_dataframe(self, sample_evals):
        """应能转为 DataFrame。"""
        study = AblationStudy()
        results = study.run({
            "full_pipeline": sample_evals,
            "bm25_only": sample_evals,
        })
        df = study.to_dataframe(results)
        # pandas 可能未安装
        if df is not None:
            assert len(df) == 2

    def test_variants_definition(self):
        """应有预定义变体。"""
        assert "full_pipeline" in AblationStudy.VARIANTS
        assert "bm25_only" in AblationStudy.VARIANTS
        assert "no_rerank" in AblationStudy.VARIANTS


# ==================== 评估编排器测试 ====================

class TestEvaluator:
    """测试评估编排器。"""

    def test_evaluate_single(self):
        """应评估单条结果。"""
        chunks = [Chunk(content="RAG 是检索增强生成技术", chunk_id="c0")]
        items = [RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1)]
        result = GenerationResult(
            answer="RAG 是检索增强生成技术",
            query=Query(text="什么是 RAG?"),
            retrieved_items=items,
        )
        evaluator = Evaluator()
        metrics = evaluator.evaluate(result, "RAG 是检索增强生成技术")
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.faithfulness > 0

    def test_evaluate_batch(self):
        """应批量评估。"""
        chunks = [Chunk(content="RAG 技术", chunk_id="c0")]
        items = [RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1)]
        results = [
            GenerationResult(answer="RAG", query=Query(text="RAG"), retrieved_items=items),
            GenerationResult(answer="RAG 技术", query=Query(text="RAG"), retrieved_items=items),
        ]
        truths = ["RAG", "RAG 技术"]
        evaluator = Evaluator()
        metrics = evaluator.evaluate_batch(results, truths)
        assert isinstance(metrics, EvaluationMetrics)

    def test_batch_mismatch_error(self):
        """批量数不匹配应抛异常。"""
        evaluator = Evaluator()
        with pytest.raises(EvaluationError):
            evaluator.evaluate_batch([GenerationResult()], ["a", "b"])

    def test_generate_report(self):
        """应生成报告。"""
        evaluator = Evaluator()
        metrics = EvaluationMetrics(faithfulness=0.9, answer_relevancy=0.8)
        report = evaluator.generate_report(metrics, sample_count=10)
        assert "评估报告" in report

    def test_full_evaluation(self):
        """应完成完整评估。"""
        chunks = [Chunk(content="RAG 是检索增强生成技术", chunk_id="c0")]
        items = [RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1)]
        result = GenerationResult(
            answer="RAG 是检索增强生成技术",
            query=Query(text="RAG"),
            retrieved_items=items,
        )
        evaluator = Evaluator()
        eval_result = evaluator.full_evaluation(result, "RAG 是检索增强生成技术")
        assert "metrics" in eval_result
        assert "report" in eval_result
        assert "metrics_dict" in eval_result

    def test_run_ablation(self, sample_evals):
        """应运行消融实验。"""
        evaluator = Evaluator()
        results = evaluator.run_ablation({
            "full_pipeline": sample_evals,
            "no_rerank": sample_evals,
        })
        assert len(results) == 2

    def test_convenience_function(self):
        """便捷函数应工作。"""
        chunks = [Chunk(content="RAG", chunk_id="c0")]
        items = [RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1)]
        result = GenerationResult(
            answer="RAG", query=Query(text="RAG"), retrieved_items=items,
        )
        metrics = evaluate(result, "RAG")
        assert isinstance(metrics, EvaluationMetrics)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
