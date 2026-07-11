# -*- coding: utf-8 -*-
"""
消融对比实验
============
通过逐个移除/替换流水线组件,量化各组件对整体性能的贡献。

消融实验设计:
1. full_pipeline: 完整流水线(基准)
2. bm25_only: 仅 BM25 检索(移除向量检索)
3. vector_only: 仅向量检索(移除 BM25)
4. no_rerank: 移除精排层(召回后直接生成)
5. no_metadata: 移除元数据增强(影响检索质量)
6. no_filter: 移除噪声过滤(仅重排不过滤)

每种变体运行同一批评估样本,对比指标差异。
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    EvaluationMetrics, EvaluationError,
)
from .ragas_evaluator import RagasEvaluator, EvalSample


@dataclass
class AblationResult:
    """
    单个消融变体的实验结果。

    Attributes:
        variant_name: 变体名称
        description: 变体描述
        metrics: 评估指标
        delta: 相对基准的指标差异
    """
    variant_name: str
    description: str
    metrics: EvaluationMetrics = field(default_factory=EvaluationMetrics)
    delta: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """序列化。"""
        return {
            "variant_name": self.variant_name,
            "description": self.description,
            "metrics": self.metrics.to_dict(),
            "delta": self.delta,
        }


class AblationStudy:
    """
    消融对比实验执行器。

    用法:
        study = AblationStudy()
        results = study.run(samples, pipeline_variants)
        report = study.generate_report(results)
    """

    # 消融变体定义
    VARIANTS = {
        "full_pipeline": "完整流水线(基准)",
        "bm25_only": "仅 BM25 稀疏检索",
        "vector_only": "仅向量稠密检索",
        "no_rerank": "移除精排层",
        "no_filter": "移除噪声过滤",
        "no_metadata": "移除元数据增强",
    }

    def __init__(self, evaluator: Optional[RagasEvaluator] = None):
        """
        初始化消融实验。

        Args:
            evaluator: 评估器(为 None 则创建默认)
        """
        self.evaluator = evaluator or RagasEvaluator()
        self.logger = get_logger(self.__class__.__name__)

    def run(self, variant_results: Dict[str, List[EvalSample]]) -> List[AblationResult]:
        """
        运行消融实验。

        对每个变体的评估样本进行指标计算,并与基准对比。

        Args:
            variant_results: {变体名: [该变体的评估样本]} 
                             每个样本的 answer/contexts 由对应变体流水线产出

        Returns:
            消融结果列表

        Raises:
            EvaluationError: 实验失败
        """
        if not variant_results:
            return []

        self.logger.info("消融实验启动: %d 个变体", len(variant_results))

        try:
            results: List[AblationResult] = []
            baseline_metrics: Optional[EvaluationMetrics] = None

            # 先评估基准
            if "full_pipeline" in variant_results:
                baseline_samples = variant_results["full_pipeline"]
                baseline_metrics = self.evaluator.evaluate_batch(baseline_samples)
                results.append(AblationResult(
                    variant_name="full_pipeline",
                    description=self.VARIANTS["full_pipeline"],
                    metrics=baseline_metrics,
                ))
                self.logger.info(
                    "基准指标: 忠实度=%.3f 正确性=%.3f",
                    baseline_metrics.faithfulness,
                    baseline_metrics.answer_correctness,
                )

            # 评估其他变体
            for variant_name, samples in variant_results.items():
                if variant_name == "full_pipeline":
                    continue
                if variant_name not in self.VARIANTS:
                    self.logger.warning("未知变体: %s,跳过", variant_name)
                    continue

                metrics = self.evaluator.evaluate_batch(samples)

                # 计算与基准的差异
                delta = {}
                if baseline_metrics:
                    delta = self._compute_delta(baseline_metrics, metrics)

                results.append(AblationResult(
                    variant_name=variant_name,
                    description=self.VARIANTS.get(variant_name, ""),
                    metrics=metrics,
                    delta=delta,
                ))

                self.logger.info(
                    "变体 %s: 正确性=%.3f (Δ=%.3f)",
                    variant_name,
                    metrics.answer_correctness,
                    delta.get("answer_correctness", 0.0),
                )

            self.logger.info("消融实验完成: %d 个结果", len(results))
            return results

        except EvaluationError:
            raise
        except Exception as e:
            raise EvaluationError(
                "消融实验失败",
                cause=e,
            ) from e

    def _compute_delta(self, baseline: EvaluationMetrics,
                       variant: EvaluationMetrics) -> Dict[str, float]:
        """
        计算变体相对基准的指标差异。

        正值表示变体优于基准,负值表示下降。

        Args:
            baseline: 基准指标
            variant: 变体指标

        Returns:
            差异字典
        """
        return {
            "faithfulness": round(variant.faithfulness - baseline.faithfulness, 4),
            "answer_relevancy": round(variant.answer_relevancy - baseline.answer_relevancy, 4),
            "context_precision": round(variant.context_precision - baseline.context_precision, 4),
            "context_recall": round(variant.context_recall - baseline.context_recall, 4),
            "answer_correctness": round(variant.answer_correctness - baseline.answer_correctness, 4),
        }

    def generate_report(self, results: List[AblationResult]) -> str:
        """
        生成消融实验报告。

        Args:
            results: 消融结果列表

        Returns:
            格式化的报告字符串
        """
        if not results:
            return "无消融实验结果"

        lines = [
            "=" * 70,
            "RAG 流水线消融对比实验报告",
            "=" * 70,
            "",
            f"{'变体':<20} {'忠实度':>8} {'相关性':>8} {'精确率':>8} {'召回率':>8} {'正确性':>8} {'Δ正确性':>10}",
            "-" * 70,
        ]

        for r in results:
            m = r.metrics
            delta_str = ""
            if r.delta:
                dc = r.delta.get("answer_correctness", 0.0)
                delta_str = f"{dc:+.4f}"

            lines.append(
                f"{r.variant_name:<20} {m.faithfulness:>8.4f} "
                f"{m.answer_relevancy:>8.4f} {m.context_precision:>8.4f} "
                f"{m.context_recall:>8.4f} {m.answer_correctness:>8.4f} "
                f"{delta_str:>10}"
            )

        lines.append("-" * 70)

        # 分析结论
        lines.append("")
        lines.append("分析结论:")

        baseline = results[0] if results else None
        if baseline and baseline.variant_name == "full_pipeline":
            for r in results[1:]:
                if r.delta:
                    dc = r.delta.get("answer_correctness", 0.0)
                    if dc < -0.05:
                        lines.append(
                            f"  • 移除 {r.variant_name} 导致正确性下降 {abs(dc):.4f},该组件贡献显著"
                        )
                    elif dc < 0:
                        lines.append(
                            f"  • 移除 {r.variant_name} 导致正确性下降 {abs(dc):.4f},该组件有一定贡献"
                        )
                    else:
                        lines.append(
                            f"  • 移除 {r.variant_name} 对正确性影响较小(Δ={dc:+.4f})"
                        )

        lines.append("=" * 70)
        return "\n".join(lines)

    def to_dataframe(self, results: List[AblationResult]):
        """
        将结果转为 DataFrame(便于分析)。

        Args:
            results: 消融结果列表

        Returns:
            pandas DataFrame
        """
        try:
            import pandas as pd
            rows = []
            for r in results:
                m = r.metrics
                row = {
                    "variant": r.variant_name,
                    "description": r.description,
                    "faithfulness": m.faithfulness,
                    "answer_relevancy": m.answer_relevancy,
                    "context_precision": m.context_precision,
                    "context_recall": m.context_recall,
                    "answer_correctness": m.answer_correctness,
                }
                if r.delta:
                    for k, v in r.delta.items():
                        row[f"delta_{k}"] = v
                rows.append(row)
            return pd.DataFrame(rows)
        except ImportError:
            self.logger.warning("pandas 未安装,无法生成 DataFrame")
            return None


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 消融实验自测 ===")

    # 构造不同变体的评估样本(模拟)
    # 基准:完整流水线(答案质量高)
    full_samples = [
        EvalSample(
            query="什么是 RAG?",
            answer="RAG 是检索增强生成技术,结合了信息检索与文本生成。",
            ground_truth="RAG 是检索增强生成技术,结合检索与生成。",
            contexts=["RAG 是检索增强生成技术,结合了信息检索与文本生成。"],
        ),
    ]

    # 变体:仅 BM25(答案质量略降)
    bm25_samples = [
        EvalSample(
            query="什么是 RAG?",
            answer="RAG 是一种技术。",
            ground_truth="RAG 是检索增强生成技术,结合检索与生成。",
            contexts=["RAG 是检索增强生成技术。"],
        ),
    ]

    # 变体:无精排(答案质量降)
    no_rerank_samples = [
        EvalSample(
            query="什么是 RAG?",
            answer="RAG 是检索增强技术。",
            ground_truth="RAG 是检索增强生成技术,结合检索与生成。",
            contexts=["RAG 是检索增强生成技术。", "天气真好。"],  # 含噪声
        ),
    ]

    study = AblationStudy()
    results = study.run({
        "full_pipeline": full_samples,
        "bm25_only": bm25_samples,
        "no_rerank": no_rerank_samples,
    })

    print(study.generate_report(results))

    print("\n=== 自测完成 ===")
