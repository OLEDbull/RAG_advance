# -*- coding: utf-8 -*-
"""
置信度判断器
============
评估生成答案的可信程度,输出 [0, 1] 区间的置信度分数。

评估维度:
1. 检索覆盖度:上下文切片是否充分覆盖查询关键词
2. 引用完整性:答案是否标注了引用来源
3. 答案充实度:答案长度是否合理(过短可能信息不足)
4. 答案确定性:是否包含"无法回答"等不确定表述
5. 上下文相关性:检索结果与查询的平均相关分数

综合加权得出最终置信度,低于阈值时标记为"低置信"。

设计原则:
- 多维度综合评估,避免单一指标偏差
- 权重可配置
- 结果可解释(输出各维度分数)
"""

from typing import List, Optional, Dict, Any

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import Chunk, Query, RetrievedItem, GenerationError, tokenize_simple, stage_error


class ConfidenceJudge:
    """
    置信度判断器:多维度评估答案可信度。

    用法:
        judge = ConfidenceJudge()
        confidence = judge.judge(query, answer, retrieved_items)
    """

    # 低置信度信号词(仅保留明确表示无法回答的表述)
    _UNCERTAINTY_SIGNALS = [
        "无法回答", "无法确定", "不清楚", "不知道",
        "根据现有资料无法", "未检索到", "信息不足",
        "无法确认", "尚不确定",
    ]

    # 置信度维度权重
    _WEIGHTS = {
        "coverage": 0.25,       # 检索覆盖度
        "citation": 0.20,       # 引用完整性
        "completeness": 0.15,   # 答案充实度
        "certainty": 0.25,      # 答案确定性
        "relevance": 0.15,      # 上下文相关性
    }

    def __init__(self, threshold: Optional[float] = None):
        """
        初始化置信度判断器。

        Args:
            threshold: 置信度阈值,低于此值标记低置信
        """
        settings = get_settings()
        self.threshold = threshold if threshold is not None else settings.confidence_threshold
        self.logger = get_logger(self.__class__.__name__)

        if not 0.0 <= self.threshold <= 1.0:
            raise GenerationError(
                f"置信度阈值必须在 [0, 1] 范围内,当前: {self.threshold}",
            )

    def judge(self, query: Query, answer: str,
              retrieved_items: List[RetrievedItem],
              citation_count: int = 0) -> Dict[str, Any]:
        """
        综合评估答案置信度。

        Args:
            query: 查询对象
            answer: 生成的答案
            retrieved_items: 检索结果(精排后)
            citation_count: 引用来源数量

        Returns:
            置信度评估结果:
            {
                "confidence": 0.82,          # 综合置信度
                "is_confident": True,         # 是否高于阈值
                "dimensions": {               # 各维度分数
                    "coverage": 0.9,
                    "citation": 0.8,
                    "completeness": 0.7,
                    "certainty": 0.85,
                    "relevance": 0.88,
                },
                "reasoning": "..."            # 可读的评估说明
            }

        Raises:
            GenerationError: 评估失败
        """
        with stage_error(GenerationError, f"置信度评估: {query.text[:50]}", logger=self.logger):
            # 各维度评分
            coverage = self._score_coverage(query, retrieved_items)
            citation = self._score_citation(citation_count, len(retrieved_items))
            completeness = self._score_completeness(answer)
            certainty = self._score_certainty(answer)
            relevance = self._score_relevance(retrieved_items)

            # 加权综合
            confidence = (
                self._WEIGHTS["coverage"] * coverage +
                self._WEIGHTS["citation"] * citation +
                self._WEIGHTS["completeness"] * completeness +
                self._WEIGHTS["certainty"] * certainty +
                self._WEIGHTS["relevance"] * relevance
            )
            confidence = round(confidence, 4)

            is_confident = confidence >= self.threshold

            # 生成评估说明
            reasoning = self._build_reasoning(
                coverage, citation, completeness, certainty, relevance,
                confidence, is_confident,
            )

            result = {
                "confidence": confidence,
                "is_confident": is_confident,
                "dimensions": {
                    "coverage": round(coverage, 3),
                    "citation": round(citation, 3),
                    "completeness": round(completeness, 3),
                    "certainty": round(certainty, 3),
                    "relevance": round(relevance, 3),
                },
                "reasoning": reasoning,
            }

            self.logger.info(
                "置信度评估: %.4f (%s) | 覆盖=%.2f 引用=%.2f 充实=%.2f 确定=%.2f 相关=%.2f",
                confidence, "高置信" if is_confident else "低置信",
                coverage, citation, completeness, certainty, relevance,
            )
            return result

    def _score_coverage(self, query: Query,
                        retrieved_items: List[RetrievedItem]) -> float:
        """
        检索覆盖度:查询关键词在检索结果中的覆盖率。

        Args:
            query: 查询对象
            retrieved_items: 检索结果

        Returns:
            覆盖度分数 [0, 1]
        """
        query_tokens = set(tokenize_simple(query.effective_text))
        if not query_tokens or not retrieved_items:
            return 0.0

        # 合并所有检索切片的 token
        all_chunk_tokens = set()
        for item in retrieved_items:
            all_chunk_tokens.update(tokenize_simple(item.chunk.content))

        # 计算覆盖率
        covered = query_tokens & all_chunk_tokens
        coverage = len(covered) / len(query_tokens)
        return min(coverage, 1.0)

    def _score_citation(self, citation_count: int,
                        total_chunks: int) -> float:
        """
        引用完整性:引用来源数量占检索结果的比例。

        Args:
            citation_count: 引用数量
            total_chunks: 检索切片总数

        Returns:
            引用完整性分数 [0, 1]
        """
        if total_chunks == 0:
            return 0.0
        if citation_count == 0:
            return 0.0
        # 引用数 / 切片数,至少引用 1 个得 0.5
        ratio = citation_count / total_chunks
        return min(ratio, 1.0)

    def _score_completeness(self, answer: str) -> float:
        """
        答案充实度:基于答案长度评估。

        - < 20 字:信息严重不足
        - 20-50 字:偏短
        - 50-200 字:适中
        - > 200 字:充分

        Args:
            answer: 答案文本

        Returns:
            充实度分数 [0, 1]
        """
        if not answer:
            return 0.0

        length = len(answer)
        if length < 20:
            return length / 20 * 0.3  # 0-0.3
        elif length < 50:
            return 0.3 + (length - 20) / 30 * 0.3  # 0.3-0.6
        elif length < 200:
            return 0.6 + (length - 50) / 150 * 0.3  # 0.6-0.9
        else:
            return min(0.9 + (length - 200) / 800 * 0.1, 1.0)  # 0.9-1.0

    def _score_certainty(self, answer: str) -> float:
        """
        答案确定性:检测不确定表述。

        包含"无法回答""不确定"等表述时降低分数。
        按信号长度降序匹配,匹配后遮盖已匹配区域,避免重叠信号重复计数
        (如"根据现有资料无法回答"同时匹配"根据现有资料无法"和"无法回答")。

        Args:
            answer: 答案文本

        Returns:
            确定性分数 [0, 1]
        """
        if not answer:
            return 0.0

        # 按长度降序排列,优先匹配最长信号
        sorted_signals = sorted(self._UNCERTAINTY_SIGNALS, key=len, reverse=True)

        # 复制答案,匹配后用等长空格替换已匹配区域,防止短信号重复匹配
        masked = answer
        signal_count = 0
        for signal in sorted_signals:
            if signal in masked:
                signal_count += 1
                masked = masked.replace(signal, " " * len(signal))

        # 每个不确定信号扣 0.25(强不确定表述应显著降低确定性分数)
        score = 1.0 - signal_count * 0.25
        return max(score, 0.0)

    def _score_relevance(self, retrieved_items: List[RetrievedItem]) -> float:
        """
        上下文相关性:检索结果的平均分数。

        Args:
            retrieved_items: 检索结果

        Returns:
            相关性分数 [0, 1]
        """
        if not retrieved_items:
            return 0.0

        scores = [item.score for item in retrieved_items]
        avg_score = sum(scores) / len(scores)
        # 分数可能 > 1(BM25),归一化
        return min(avg_score, 1.0)

    def _build_reasoning(self, coverage: float, citation: float,
                         completeness: float, certainty: float,
                         relevance: float, confidence: float,
                         is_confident: bool) -> str:
        """生成可读的评估说明。"""
        parts = [f"综合置信度: {confidence:.2%} ({'高置信' if is_confident else '低置信'})"]

        # 指出薄弱维度
        weak = []
        if coverage < 0.5:
            weak.append(f"检索覆盖度偏低({coverage:.2f})")
        if citation < 0.3:
            weak.append(f"引用完整性不足({citation:.2f})")
        if completeness < 0.5:
            weak.append(f"答案充实度偏低({completeness:.2f})")
        if certainty < 0.7:
            weak.append(f"答案确定性不足({certainty:.2f})")
        if relevance < 0.3:
            weak.append(f"上下文相关性偏低({relevance:.2f})")

        if weak:
            parts.append("薄弱环节: " + "; ".join(weak))
        else:
            parts.append("各维度表现均衡")

        return " | ".join(parts)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 置信度判断器自测 ===")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0"),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法。", chunk_id="c1"),
    ]
    items = [
        RetrievedItem(chunk=chunks[0], score=0.9, source="rerank", rank=1),
        RetrievedItem(chunk=chunks[1], score=0.7, source="rerank", rank=2),
    ]

    query = Query(text="什么是 RAG 技术?")

    # 高置信度答案
    print("--- 高置信度答案 ---")
    judge = ConfidenceJudge()
    answer1 = "RAG 是检索增强生成技术,结合了信息检索与文本生成[1]。它通过从知识库检索相关文档,为大语言模型提供事实依据,从而提升答案准确性。"
    result1 = judge.judge(query, answer1, items, citation_count=1)
    print(f"置信度: {result1['confidence']:.4f}")
    print(f"评估: {result1['reasoning']}")

    # 低置信度答案
    print("\n--- 低置信度答案 ---")
    answer2 = "根据现有资料无法回答该问题。"
    result2 = judge.judge(query, answer2, items, citation_count=0)
    print(f"置信度: {result2['confidence']:.4f}")
    print(f"评估: {result2['reasoning']}")

    print("\n=== 自测完成 ===")
