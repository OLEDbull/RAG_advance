# -*- coding: utf-8 -*-
"""
Ragas 全指标量化评估器
======================
对 RAG 流水线的输出进行全指标量化评估。

五大核心指标:
1. Faithfulness(忠实度):答案是否忠实于检索上下文,无编造
2. Answer Relevancy(答案相关性):答案与问题的相关程度
3. Context Precision(上下文精确率):检索结果中相关内容的占比
4. Context Recall(上下文召回率):标准答案所需信息被检索到的比例
5. Answer Correctness(答案正确性):答案与标准答案的一致性

双模式设计:
- 简化模式(默认):基于关键词/句子的轻量计算,零依赖
- Ragas 模式(可选):调用 ragas 库精确评估(需安装 ragas + LLM)
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    GenerationResult, EvaluationMetrics,
    EvaluationError, tokenize_simple,
)


@dataclass
class EvalSample:
    """
    单条评估样本。

    Attributes:
        query: 用户问题
        answer: 系统生成的答案
        ground_truth: 标准答案(人工标注)
        contexts: 检索到的上下文切片内容列表
    """
    query: str
    answer: str
    ground_truth: str
    contexts: List[str] = field(default_factory=list)


class RagasEvaluator:
    """
    Ragas 全指标量化评估器。

    用法:
        evaluator = RagasEvaluator()
        metrics = evaluator.evaluate(sample)
        # 或批量评估
        metrics = evaluator.evaluate_batch(samples)
    """

    def __init__(self, use_ragas: bool = False):
        """
        初始化评估器。

        Args:
            use_ragas: 是否使用 ragas 库(需安装),默认简化模式
        """
        self.use_ragas = use_ragas
        self.logger = get_logger(self.__class__.__name__)

        if use_ragas:
            try:
                import ragas
                self._ragas_available = True
                self.logger.info("Ragas 库可用,使用精确评估模式")
            except ImportError:
                self._ragas_available = False
                self.logger.warning("Ragas 库未安装,降级为简化评估模式")
        else:
            self._ragas_available = False

    def evaluate(self, sample: EvalSample) -> EvaluationMetrics:
        """
        评估单条样本。

        Args:
            sample: 评估样本

        Returns:
            EvaluationMetrics 指标对象

        Raises:
            EvaluationError: 评估失败
        """
        try:
            if self.use_ragas and self._ragas_available:
                return self._evaluate_with_ragas(sample)
            else:
                return self._evaluate_simplified(sample)
        except EvaluationError:
            raise
        except Exception as e:
            raise EvaluationError(
                f"评估失败: {sample.query[:50]}",
                cause=e,
            ) from e

    def evaluate_batch(self, samples: List[EvalSample]) -> EvaluationMetrics:
        """
        批量评估,返回平均指标。

        Args:
            samples: 评估样本列表

        Returns:
            平均后的 EvaluationMetrics
        """
        if not samples:
            return EvaluationMetrics()

        self.logger.info("批量评估: %d 条样本", len(samples))

        all_metrics = []
        for i, sample in enumerate(samples):
            try:
                m = self.evaluate(sample)
                all_metrics.append(m)
            except Exception as e:
                self.logger.warning("样本 %d 评估失败: %s", i, e)

        if not all_metrics:
            return EvaluationMetrics()

        # 计算平均值
        avg = EvaluationMetrics(
            faithfulness=sum(m.faithfulness for m in all_metrics) / len(all_metrics),
            answer_relevancy=sum(m.answer_relevancy for m in all_metrics) / len(all_metrics),
            context_precision=sum(m.context_precision for m in all_metrics) / len(all_metrics),
            context_recall=sum(m.context_recall for m in all_metrics) / len(all_metrics),
            answer_correctness=sum(m.answer_correctness for m in all_metrics) / len(all_metrics),
            custom_metrics={
                "sample_count": float(len(all_metrics)),
                "total_samples": float(len(samples)),
            },
        )

        self.logger.info(
            "批量评估完成: %d/%d 成功 | 忠实度=%.3f 相关性=%.3f 精确率=%.3f 召回率=%.3f 正确性=%.3f",
            len(all_metrics), len(samples),
            avg.faithfulness, avg.answer_relevancy,
            avg.context_precision, avg.context_recall,
            avg.answer_correctness,
        )
        return avg

    def evaluate_from_result(self, result: GenerationResult,
                             ground_truth: str) -> EvaluationMetrics:
        """
        从 GenerationResult 直接评估。

        Args:
            result: 生成结果
            ground_truth: 标准答案

        Returns:
            EvaluationMetrics
        """
        contexts = [item.chunk.content for item in result.retrieved_items]
        sample = EvalSample(
            query=result.query.text if result.query else "",
            answer=result.answer,
            ground_truth=ground_truth,
            contexts=contexts,
        )
        return self.evaluate(sample)

    # ==================== 简化评估模式 ====================

    def _evaluate_simplified(self, sample: EvalSample) -> EvaluationMetrics:
        """
        简化评估:基于关键词与句子的轻量计算。

        各指标计算逻辑:
        - Faithfulness: 答案中的关键信息是否能在上下文中找到
        - Answer Relevancy: 答案与问题的关键词重叠率
        - Context Precision: 检索上下文与标准答案的关联度
        - Context Recall: 标准答案关键信息在上下文中的覆盖率
        - Answer Correctness: 答案与标准答案的关键词重合度
        """
        # 提取关键词
        query_tokens = set(tokenize_simple(sample.query))
        answer_tokens = set(tokenize_simple(sample.answer))
        truth_tokens = set(tokenize_simple(sample.ground_truth))
        context_tokens = set()
        for ctx in sample.contexts:
            context_tokens.update(tokenize_simple(ctx))

        # 1. 忠实度:答案关键词在上下文中的覆盖率
        if answer_tokens:
            faithful_hits = sum(
                1 for t in answer_tokens if any(t in tokenize_simple(ctx) for ctx in sample.contexts)
            )
            faithfulness = faithful_hits / len(answer_tokens) if answer_tokens else 0.0
        else:
            faithfulness = 0.0

        # 2. 答案相关性:答案与问题的关键词重叠
        if query_tokens:
            relevancy_hits = sum(1 for t in query_tokens if t in answer_tokens)
            answer_relevancy = relevancy_hits / len(query_tokens)
        else:
            answer_relevancy = 0.0

        # 3. 上下文精确率:与标准答案相关的上下文占比
        if sample.contexts and truth_tokens:
            relevant_contexts = 0
            for ctx in sample.contexts:
                ctx_tokens = set(tokenize_simple(ctx))
                overlap = truth_tokens & ctx_tokens
                if len(overlap) / max(len(truth_tokens), 1) > 0.1:
                    relevant_contexts += 1
            context_precision = relevant_contexts / len(sample.contexts)
        else:
            context_precision = 0.0

        # 4. 上下文召回率:标准答案关键词在上下文中的覆盖率
        if truth_tokens and sample.contexts:
            truth_in_context = sum(
                1 for t in truth_tokens if any(t in tokenize_simple(ctx) for ctx in sample.contexts)
            )
            context_recall = truth_in_context / len(truth_tokens)
        else:
            context_recall = 0.0

        # 5. 答案正确性:答案与标准答案的关键词重合度(F1)
        if answer_tokens and truth_tokens:
            overlap = answer_tokens & truth_tokens
            precision = len(overlap) / len(answer_tokens) if answer_tokens else 0
            recall = len(overlap) / len(truth_tokens) if truth_tokens else 0
            if precision + recall > 0:
                answer_correctness = 2 * precision * recall / (precision + recall)
            else:
                answer_correctness = 0.0
        else:
            answer_correctness = 0.0

        return EvaluationMetrics(
            faithfulness=round(faithfulness, 4),
            answer_relevancy=round(answer_relevancy, 4),
            context_precision=round(context_precision, 4),
            context_recall=round(context_recall, 4),
            answer_correctness=round(answer_correctness, 4),
        )

    def _evaluate_with_ragas(self, sample: EvalSample) -> EvaluationMetrics:
        """
        使用 ragas 库精确评估。

        需要 ragas 库与 LLM 配置。
        """
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness, answer_relevancy,
                context_precision, context_recall,
                answer_correctness,
            )
            from datasets import Dataset

            # 构建 ragas 数据集
            data = {
                "question": [sample.query],
                "answer": [sample.answer],
                "contexts": [sample.contexts],
                "ground_truth": [sample.ground_truth],
            }
            dataset = Dataset.from_dict(data)

            # 执行评估
            result = evaluate(
                dataset,
                metrics=[
                    faithfulness, answer_relevancy,
                    context_precision, context_recall,
                    answer_correctness,
                ],
            )

            return EvaluationMetrics(
                faithfulness=result.get("faithfulness", 0.0),
                answer_relevancy=result.get("answer_relevancy", 0.0),
                context_precision=result.get("context_precision", 0.0),
                context_recall=result.get("context_recall", 0.0),
                answer_correctness=result.get("answer_correctness", 0.0),
            )

        except Exception as e:
            self.logger.warning("Ragas 评估失败,降级为简化模式: %s", e)
            return self._evaluate_simplified(sample)

    def generate_report(self, metrics: EvaluationMetrics,
                        sample_count: int = 0) -> str:
        """
        生成可读的评估报告。

        Args:
            metrics: 评估指标
            sample_count: 样本数

        Returns:
            格式化的报告字符串
        """
        lines = [
            "=" * 60,
            "RAG 流水线评估报告",
            "=" * 60,
        ]
        if sample_count:
            lines.append(f"评估样本数: {sample_count}")
        lines.append("")
        lines.append(metrics.summary())
        lines.append("")

        # 指标解读
        lines.append("指标解读:")
        interpretations = [
            ("忠实度", metrics.faithfulness, "答案是否基于检索内容,无编造"),
            ("答案相关性", metrics.answer_relevancy, "答案与问题的相关程度"),
            ("上下文精确率", metrics.context_precision, "检索结果中相关内容占比"),
            ("上下文召回率", metrics.context_recall, "标准答案信息被检索到的比例"),
            ("答案正确性", metrics.answer_correctness, "答案与标准答案一致性"),
        ]
        for name, value, desc in interpretations:
            level = "优秀" if value >= 0.8 else "良好" if value >= 0.6 else "待优化" if value >= 0.4 else "较差"
            lines.append(f"  {name}: {value:.4f} [{level}] - {desc}")

        lines.append("=" * 60)
        return "\n".join(lines)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== Ragas 评估器自测 ===")

    evaluator = RagasEvaluator()

    # 构造评估样本
    sample = EvalSample(
        query="什么是 RAG 技术?",
        answer="RAG 是检索增强生成技术,结合了信息检索与文本生成,通过检索相关文档为 LLM 提供事实依据。",
        ground_truth="RAG(检索增强生成)是一种结合检索与生成的技术,从知识库检索文档辅助 LLM 生成答案。",
        contexts=[
            "RAG 是检索增强生成技术,结合了信息检索与文本生成。",
            "它通过从知识库检索相关文档,为 LLM 提供事实依据。",
            "BM25 是一种稀疏检索算法。",
        ],
    )

    metrics = evaluator.evaluate(sample)
    print(f"\n{metrics.summary()}")

    # 生成报告
    print(f"\n{evaluator.generate_report(metrics, sample_count=1)}")

    # 批量评估
    print("\n--- 批量评估 ---")
    samples = [
        sample,
        EvalSample(
            query="BM25 是什么?",
            answer="BM25 是基于词频的检索算法。",
            ground_truth="BM25 是基于词频与逆文档频率的稀疏检索算法。",
            contexts=["BM25 是基于词频与逆文档频率的稀疏检索算法。"],
        ),
    ]
    batch_metrics = evaluator.evaluate_batch(samples)
    print(f"平均指标:\n{batch_metrics.summary()}")

    print("\n=== 自测完成 ===")
