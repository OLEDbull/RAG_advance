# -*- coding: utf-8 -*-
"""
评估编排器
==========
串联 Ragas 指标量化 + 消融对比实验,提供统一评估接口。

数据流:
    评估样本(或 GenerationResult + 标准答案)
    → RagasEvaluator.evaluate()    (五大指标计算)
    → AblationStudy.run()          (可选:消融对比)
    → 评估报告生成
"""

from typing import List, Dict, Any

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    GenerationResult, EvaluationMetrics, EvaluationError, timed,
)
from .ragas_evaluator import RagasEvaluator, EvalSample
from .ablation_study import AblationStudy, AblationResult


class Evaluator:
    """
    评估编排器:协调指标量化与消融实验。

    用法:
        evaluator = Evaluator()
        metrics = evaluator.evaluate(result, ground_truth)
        report = evaluator.generate_report(metrics)
    """

    def __init__(self, use_ragas: bool = False):
        """
        初始化评估编排器。

        Args:
            use_ragas: 是否使用 ragas 库
        """
        self.logger = get_logger(self.__class__.__name__)
        self.ragas_evaluator = RagasEvaluator(use_ragas=use_ragas)
        self.ablation_study = AblationStudy(evaluator=self.ragas_evaluator)

    @timed
    def evaluate(self, result: GenerationResult,
                 ground_truth: str) -> EvaluationMetrics:
        """
        评估单条生成结果。

        Args:
            result: 生成结果
            ground_truth: 标准答案

        Returns:
            EvaluationMetrics
        """
        self.logger.info("评估生成结果...")
        return self.ragas_evaluator.evaluate_from_result(result, ground_truth)

    @timed
    def evaluate_batch(self, results: List[GenerationResult],
                       ground_truths: List[str]) -> EvaluationMetrics:
        """
        批量评估。

        Args:
            results: 生成结果列表
            ground_truths: 标准答案列表

        Returns:
            平均指标
        """
        if len(results) != len(ground_truths):
            raise EvaluationError(
                f"结果数({len(results)})与标准答案数({len(ground_truths)})不匹配",
            )

        samples = []
        for result, truth in zip(results, ground_truths):
            contexts = [item.chunk.content for item in result.retrieved_items]
            samples.append(EvalSample(
                query=result.query.text if result.query else "",
                answer=result.answer,
                ground_truth=truth,
                contexts=contexts,
            ))

        self.logger.info("批量评估: %d 条", len(samples))
        return self.ragas_evaluator.evaluate_batch(samples)

    def evaluate_samples(self, samples: List[EvalSample]) -> EvaluationMetrics:
        """
        评估预构建的样本列表。

        Args:
            samples: 评估样本列表

        Returns:
            平均指标
        """
        return self.ragas_evaluator.evaluate_batch(samples)

    @timed
    def run_ablation(self,
                     variant_results: Dict[str, List[EvalSample]]) -> List[AblationResult]:
        """
        运行消融实验。

        Args:
            variant_results: {变体名: [评估样本]}

        Returns:
            消融结果列表
        """
        self.logger.info("启动消融实验: %d 个变体", len(variant_results))
        return self.ablation_study.run(variant_results)

    def generate_report(self, metrics: EvaluationMetrics,
                        sample_count: int = 0) -> str:
        """生成评估报告。"""
        return self.ragas_evaluator.generate_report(metrics, sample_count)

    def generate_ablation_report(self, results: List[AblationResult]) -> str:
        """生成消融实验报告。"""
        return self.ablation_study.generate_report(results)

    def full_evaluation(self, result: GenerationResult,
                        ground_truth: str) -> Dict[str, Any]:
        """
        完整评估:指标 + 报告。

        Args:
            result: 生成结果
            ground_truth: 标准答案

        Returns:
            {"metrics": EvaluationMetrics, "report": str}
        """
        metrics = self.evaluate(result, ground_truth)
        report = self.generate_report(metrics, sample_count=1)
        return {
            "metrics": metrics,
            "report": report,
            "metrics_dict": metrics.to_dict(),
        }


# ==================== 便捷函数 ====================

def evaluate(result: GenerationResult, ground_truth: str) -> EvaluationMetrics:
    """便捷函数:评估单条结果。"""
    evaluator = Evaluator()
    return evaluator.evaluate(result, ground_truth)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk, Query, RetrievedItem

    setup_logging("INFO")
    print("=== 评估编排器自测 ===\n")

    # 构造生成结果
    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="它通过检索相关文档为 LLM 提供事实依据。", chunk_id="c1"),
    ]
    items = [
        RetrievedItem(chunk=chunks[0], score=0.95, source="rerank", rank=1),
        RetrievedItem(chunk=chunks[1], score=0.80, source="rerank", rank=2),
    ]
    result = GenerationResult(
        answer="RAG 是检索增强生成技术,结合了信息检索与文本生成,通过检索文档为 LLM 提供依据。",
        citations=["c0", "c1"],
        confidence=0.85,
        query=Query(text="什么是 RAG?"),
        retrieved_items=items,
    )

    ground_truth = "RAG 是检索增强生成技术,结合检索与生成,从知识库检索文档辅助 LLM 生成答案。"

    evaluator = Evaluator()
    eval_result = evaluator.full_evaluation(result, ground_truth)

    print(eval_result["report"])
    print(f"\n指标字典: {eval_result['metrics_dict']}")

    print("\n=== 自测完成 ===")
