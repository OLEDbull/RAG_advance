# -*- coding: utf-8 -*-
"""
生成层编排器
============
串联 LLM 答问 + 引用溯源 + 置信度判断,提供统一生成接口。

数据流:
    Query + 精排后的 RetrievedItem 列表
    → LLMGenerator.generate()    (基于上下文生成答案)
    → CitationTracer.trace()     (解析引用标记,关联来源)
    → ConfidenceJudge.judge()    (多维度置信度评估)
    → GenerationResult (答案 + 引用 + 置信度)
"""
from __future__ import annotations

from typing import List, Optional, Generator, Dict, Any, Tuple

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Query, RetrievedItem, GenerationResult, GenerationError, timed, Chunk,
    stage_error, safe_call,
)
from .llm_generator import BaseLLM, create_llm
from .citation_tracer import CitationTracer
from .confidence_judge import ConfidenceJudge


class Generator:
    """
    生成层编排器:协调 LLM 生成、引用溯源、置信度判断。

    用法:
        generator = Generator()
        result = generator.generate(query, reranked_items)
    """

    def __init__(self, llm: Optional[BaseLLM] = None,
                 confidence_threshold: Optional[float] = None):
        """
        初始化生成层编排器。

        Args:
            llm: LLM 实例(为 None 则从配置创建)
            confidence_threshold: 置信度阈值
        """
        settings = get_settings()
        self.logger = get_logger(self.__class__.__name__)

        # 初始化子模块
        self.llm = llm or create_llm(settings.llm_mode)
        self.citation_tracer = CitationTracer()
        self.confidence_judge = ConfidenceJudge(
            threshold=confidence_threshold or settings.confidence_threshold,
        )

        # LLM 参数
        self.max_context_chunks = settings.max_context_chunks
        self.max_tokens = settings.llm_max_tokens
        self.temperature = settings.llm_temperature

    @timed
    def generate(self, query: Query,
                 reranked_items: List[RetrievedItem],
                 memory_prompt: str = "") -> GenerationResult:
        """
        执行完整生成流程:LLM 生成 → 引用溯源 → 置信度判断。

        Args:
            query: 查询对象
            reranked_items: 精排后的候选列表
            memory_prompt: 记忆上下文提示词(注入到问题前,可选)

        Returns:
            GenerationResult 对象(含答案、引用、置信度)

        Raises:
            GenerationError: 生成失败
        """
        if not query or not query.text:
            raise GenerationError("查询对象或查询文本不能为空")
        if reranked_items is None:
            raise GenerationError("检索结果列表不能为 None")

        self.logger.info(
            "生成层启动: query='%s' | 候选=%d | LLM=%s | 记忆=%s",
            query.text[:30], len(reranked_items), self.llm.__class__.__name__,
            "有" if memory_prompt else "无",
        )

        with stage_error(GenerationError, f"生成层: {query.text[:50]}",
                         logger=self.logger):
            # 截取上下文切片(不超过 max_context_chunks)
            context_items = reranked_items[:self.max_context_chunks]

            # 去重:移除内容高度重复的切片
            context_items = self._deduplicate_items(context_items)

            context_chunks = [item.chunk for item in context_items]
            self.logger.info(
                "上下文切片: %d 个(去重后 %d)",
                min(len(reranked_items), self.max_context_chunks),
                len(context_chunks),
            )

            # Step 1: LLM 生成答案(注入记忆上下文)
            self.logger.info("[1/3] LLM 生成答案...")
            # 若有记忆上下文,前置注入到问题中
            effective_question = query.effective_text
            if memory_prompt:
                effective_question = f"{memory_prompt}\n{query.effective_text}"
            answer = self.llm.generate(
                question=effective_question,
                context_chunks=context_chunks,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            self.logger.info("[1/3] 生成完成: %d 字符", len(answer))

            # Step 2: 引用溯源
            self.logger.info("[2/3] 引用溯源...")
            citation_result = self.citation_tracer.trace(answer, context_chunks)
            citations = [c.chunk_id for c in citation_result["cited_chunks"]]
            self.logger.info(
                "[2/3] 溯源完成: %d 个引用,覆盖率 %.1f%%",
                citation_result["citation_count"],
                citation_result["coverage_rate"] * 100,
            )

            # Step 3: 置信度判断
            self.logger.info("[3/3] 置信度判断...")
            confidence_result = self.confidence_judge.judge(
                query=query,
                answer=answer,
                retrieved_items=context_items,
                citation_count=citation_result["citation_count"],
            )
            self.logger.info(
                "[3/3] 置信度: %.4f (%s)",
                confidence_result["confidence"],
                "高置信" if confidence_result["is_confident"] else "低置信",
            )

            # 构建 GenerationResult
            result = GenerationResult(
                answer=answer,
                citations=citations,
                confidence=confidence_result["confidence"],
                query=query,
                retrieved_items=context_items,
                metadata={
                    "llm_mode": self.llm.__class__.__name__,
                    "citation_count": citation_result["citation_count"],
                    "citation_coverage": citation_result["coverage_rate"],
                    "is_confident": confidence_result["is_confident"],
                    "confidence_dimensions": confidence_result["dimensions"],
                    "confidence_reasoning": confidence_result["reasoning"],
                    "citation_list": self.citation_tracer.get_citation_list(
                        citation_result["citation_map"]
                    ),
                    "context_chunk_count": len(context_chunks),
                },
            )

            self.logger.info(
                "生成层完成: 答案=%d字符 引用=%d 置信度=%.2f%%",
                len(answer), len(citations), confidence_result["confidence"] * 100,
            )
            return result

    @staticmethod
    def _deduplicate_items(items: List[RetrievedItem],
                           similarity_threshold: float = 0.8) -> List[RetrievedItem]:
        """
        去除内容高度重复的检索结果。

        基于字符级 Jaccard 相似度判断重复,
        保留分数较高的那个。

        Args:
            items: 检索结果列表(已按分数排序)
            similarity_threshold: 重复判定阈值

        Returns:
            去重后的列表
        """
        if len(items) <= 1:
            return items

        def _char_set(text: str) -> set:
            """提取字符集合(用于快速相似度比较)。"""
            return set(text[:500])  # 只比较前 500 字符,提升效率

        result = [items[0]]
        kept_chars_list = [_char_set(items[0].chunk.content)]

        for item in items[1:]:
            curr_chars = _char_set(item.chunk.content)
            # 与所有已保留的项比较,避免漏检非相邻重复项
            is_duplicate = False
            for kept_chars in kept_chars_list:
                # Jaccard 相似度
                intersection = len(kept_chars & curr_chars)
                union = len(kept_chars | curr_chars)
                similarity = intersection / union if union > 0 else 0

                if similarity >= similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                result.append(item)
                kept_chars_list.append(curr_chars)

        return result

    def generate_simple(self, query: Query,
                        chunks: List[Chunk]) -> str:
        """
        简化生成接口:仅返回答案文本(供快速调用)。

        Args:
            query: 查询对象
            chunks: 上下文切片列表

        Returns:
            答案文本
        """
        answer = self.llm.generate(query.effective_text, chunks,
                                   self.max_tokens, self.temperature)
        return answer

    def generate_stream(self, query: Query,
                        reranked_items: List[RetrievedItem],
                        memory_prompt: str = ""
                        ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """
        流式生成:逐 token yield 文本,结束后 yield 元数据。

        产出格式:
            ("text", {"content": "答案片段"})   — 文本流
            ("meta", {"citations": [...], ...}) — 完成后的元数据

        Args:
            query: 查询对象
            reranked_items: 精排后的候选列表
            memory_prompt: 记忆上下文提示词(注入到问题前,可选)

        Yields:
            (event_type, payload) 元组

        Raises:
            GenerationError: 生成失败
        """
        if not query or not query.text:
            raise GenerationError("查询对象或查询文本不能为空")
        if reranked_items is None:
            raise GenerationError("检索结果列表不能为 None")

        with stage_error(GenerationError, f"流式生成: {query.text[:50]}", logger=self.logger):
            # 截取上下文切片(不超过 max_context_chunks)
            context_items = reranked_items[:self.max_context_chunks]
            # 去重:移除内容高度重复的切片(与 generate 保持一致)
            context_items = self._deduplicate_items(context_items)
            context_chunks = [item.chunk for item in context_items]

            # 注入记忆上下文(与 generate 保持一致)
            effective_question = query.effective_text
            if memory_prompt:
                effective_question = f"{memory_prompt}\n{query.effective_text}"
                self.logger.info("流式生成: 已注入记忆上下文")

            # Step 1: 流式生成答案
            full_answer_parts: List[str] = []
            for text_chunk in self.llm.generate_stream(
                question=effective_question,
                context_chunks=context_chunks,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            ):
                full_answer_parts.append(text_chunk)
                yield ("text", {"content": text_chunk})

            answer = "".join(full_answer_parts)
            self.logger.info("流式生成完成: %d 字符", len(answer))

            # Step 2: 引用溯源
            citation_result = self.citation_tracer.trace(answer, context_chunks)
            citations = [c.chunk_id for c in citation_result["cited_chunks"]]

            # Step 3: 置信度判断
            confidence_result = self.confidence_judge.judge(
                query=query,
                answer=answer,
                retrieved_items=context_items,
                citation_count=citation_result["citation_count"],
            )

            # yield 元数据
            yield ("meta", {
                "answer": answer,
                "citations": citations,
                "confidence": confidence_result["confidence"],
                "is_confident": confidence_result["is_confident"],
                "confidence_dimensions": confidence_result["dimensions"],
                "citation_list": self.citation_tracer.get_citation_list(
                    citation_result["citation_map"]
                ),
                "citation_count": citation_result["citation_count"],
                "citation_coverage": citation_result["coverage_rate"],
                "context_chunk_count": len(context_chunks),
                "model_name": self.llm.__class__.__name__,
            })

    @property
    def llm_mode(self) -> str:
        """当前 LLM 模式名称。"""
        return self.llm.__class__.__name__

    def close(self) -> None:
        """释放生成层占用的资源(LLM 客户端连接等)。"""
        safe_call(self.llm, "close", logger=self.logger, warn_msg="关闭 LLM 客户端")
        self.logger.info("生成层资源已释放")


# ==================== 便捷函数 ====================

def generate(query: Query,
             reranked_items: List[RetrievedItem]) -> GenerationResult:
    """
    便捷函数:一键生成答案。

    Args:
        query: 查询对象
        reranked_items: 精排结果

    Returns:
        GenerationResult
    """
    generator = Generator()
    return generator.generate(query, reranked_items)


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk

    setup_logging("INFO")
    print("=== 生成层编排器自测 ===\n")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。它通过从知识库检索相关文档,为大语言模型提供事实依据,从而提升答案准确性。",
              chunk_id="c0", metadata={"source_path": "rag_intro.md"}),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法,擅长精确关键词匹配。",
              chunk_id="c1", metadata={"source_path": "bm25.md"}),
    ]

    items = [
        RetrievedItem(chunk=chunks[0], score=0.95, source="rerank", rank=1),
        RetrievedItem(chunk=chunks[1], score=0.80, source="rerank", rank=2),
    ]

    query = Query(text="什么是 RAG 技术?")
    generator = Generator()
    result = generator.generate(query, items)

    print(f"查询: {query.text}")
    print(f"LLM 模式: {generator.llm_mode}")
    print(f"\n答案:\n{result.answer}")
    print(f"\n引用: {result.citations}")
    print(f"置信度: {result.confidence:.4f}")
    print(f"元数据: {result.metadata}")

    print("\n=== 自测完成 ===")
