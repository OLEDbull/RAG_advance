# -*- coding: utf-8 -*-
"""
RAG 流水线编排器
================
将五级流水线(预处理→召回→精排→生成→评估)串联为完整系统。

数据流:
    文档输入
    → Preprocessor.process_file()     (预处理:解析+切片+结构+元数据)
    → Retriever.build_index()         (构建索引)
    → Retriever.retrieve()            (双路召回+RRF融合)
    → Reranker.rerank()               (交叉注意力重排+噪声过滤)
    → Generator.generate()            (LLM生成+引用溯源+置信度)
    → Evaluator.evaluate()            (Ragas指标量化,可选)
    → GenerationResult + EvaluationMetrics
"""

import os
from typing import List, Optional, Dict, Any

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Document, Chunk, Query, RetrievedItem,
    GenerationResult, EvaluationMetrics, PipelineContext,
    RAGPipelineError, timed,
)
from rag_pipeline.preprocessing import Preprocessor
from rag_pipeline.retrieval import Retriever
from rag_pipeline.reranking import Reranker
from rag_pipeline.generation import Generator
from rag_pipeline.evaluation import Evaluator


class RAGPipeline:
    """
    五级流水线编排器:完整 RAG 智能问答系统。

    用法:
        pipeline = RAGPipeline()
        pipeline.ingest("document.pdf")     # 文档入库
        result = pipeline.query("问题?")     # 查询
        print(result.answer)
    """

    def __init__(self, chunk_strategy: str = ""):
        """
        初始化完整流水线。

        Args:
            chunk_strategy: 切片策略(recursive/sliding/sentence/semantic),
                            默认从配置读取
        """
        settings = get_settings()
        settings.ensure_dirs()
        self.logger = get_logger(self.__class__.__name__)

        # 初始化五级模块
        self.preprocessor = Preprocessor(chunk_strategy=chunk_strategy)
        self.retriever = Retriever()
        self.reranker = Reranker()
        self.generator = Generator()
        self.evaluator = Evaluator()

        # 内部状态
        self._chunks: List[Chunk] = []
        self._is_ingested = False

        self.logger.info(
            "RAG 流水线初始化完成 (LLM模式=%s)", settings.llm_mode,
        )

    @timed
    def ingest(self, file_path: str) -> int:
        """
        文档入库:预处理 + 构建索引。

        Args:
            file_path: 文档文件路径

        Returns:
            入库的切片数量

        Raises:
            RAGPipelineError: 入库失败
        """
        self.logger.info("文档入库: %s", file_path)

        try:
            # Step 1: 预处理
            chunks = self.preprocessor.process_file(file_path)
            self.logger.info("预处理完成: %d 个切片", len(chunks))

            # Step 2: 构建检索索引
            self.retriever.build_index(chunks)
            self.logger.info("索引构建完成")

            self._chunks = chunks
            self._is_ingested = True

            return len(chunks)

        except RAGPipelineError:
            raise
        except Exception as e:
            raise RAGPipelineError(
                f"文档入库失败: {file_path}",
                cause=e,
            ) from e

    @timed
    def ingest_text(self, text: str, source_label: str = "raw_text") -> int:
        """
        文本入库(无需文件)。

        Args:
            text: 原始文本
            source_label: 来源标签

        Returns:
            切片数量
        """
        chunks = self.preprocessor.process_text(text, source_label)
        self.retriever.build_index(chunks)
        self._chunks = chunks
        self._is_ingested = True
        return len(chunks)

    @timed
    def query(self, question: str,
              evaluate: bool = False,
              ground_truth: str = "") -> GenerationResult:
        """
        执行完整查询:召回 → 精排 → 生成。

        Args:
            question: 用户问题
            evaluate: 是否执行评估
            ground_truth: 标准答案(评估用)

        Returns:
            GenerationResult

        Raises:
            RAGPipelineError: 查询失败
        """
        if not self._is_ingested:
            raise RAGPipelineError("未入库文档,请先调用 ingest()")

        self.logger.info("查询: %s", question[:50])

        try:
            query = Query(text=question)

            # Step 1: 召回
            self.logger.info("[1/3] 召回...")
            retrieved = self.retriever.retrieve(query)
            self.logger.info("[1/3] 召回 %d 个", len(retrieved))

            # Step 2: 精排
            self.logger.info("[2/3] 精排...")
            reranked = self.reranker.rerank(query, retrieved)
            self.logger.info("[2/3] 精排后 %d 个", len(reranked))

            # Step 3: 生成
            self.logger.info("[3/3] 生成...")
            result = self.generator.generate(query, reranked)
            self.logger.info("[3/3] 生成完成")

            # 可选:评估
            if evaluate and ground_truth:
                self.logger.info("评估中...")
                metrics = self.evaluator.evaluate(result, ground_truth)
                result.metadata["evaluation"] = metrics.to_dict()

            return result

        except RAGPipelineError:
            raise
        except Exception as e:
            raise RAGPipelineError(
                f"查询失败: {question[:50]}",
                cause=e,
            ) from e

    def query_with_context(self, question: str) -> PipelineContext:
        """
        查询并返回完整上下文(含各阶段中间结果)。

        Args:
            question: 用户问题

        Returns:
            PipelineContext
        """
        if not self._is_ingested:
            raise RAGPipelineError("未入库文档")

        ctx = PipelineContext()
        ctx.query = Query(text=question)
        ctx.chunks = list(self._chunks)
        ctx.config_snapshot = get_settings().to_dict()

        # 召回
        ctx.retrieved_items = self.retriever.retrieve(ctx.query)

        # 精排
        ctx.reranked_items = self.reranker.rerank(ctx.query, ctx.retrieved_items)

        # 生成
        ctx.result = self.generator.generate(ctx.query, ctx.reranked_items)

        return ctx

    @property
    def is_ready(self) -> bool:
        """流水线是否就绪(已入库文档)。"""
        return self._is_ingested

    @property
    def chunk_count(self) -> int:
        """已入库切片数。"""
        return len(self._chunks)

    def get_stats(self) -> Dict[str, Any]:
        """获取流水线统计信息。"""
        return {
            "is_ready": self._is_ingested,
            "chunk_count": self.chunk_count,
            "llm_mode": self.generator.llm_mode,
            "reranker_mock": self.reranker.is_mock_mode,
        }


# ==================== 便捷接口 ====================

def create_pipeline() -> RAGPipeline:
    """创建流水线实例。"""
    return RAGPipeline()


if __name__ == "__main__":
    # 端到端自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== RAG 流水线端到端自测 ===\n")

    # 定位示例文档
    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample_doc.md"
    )
    sample_path = os.path.abspath(sample_path)

    pipeline = RAGPipeline()
    count = pipeline.ingest(sample_path)
    print(f"入库完成: {count} 个切片\n")

    questions = [
        "什么是 RAG 技术?",
        "BM25 和向量检索有什么区别?",
        "重排序器的作用是什么?",
    ]

    for q in questions:
        print(f"问题: {q}")
        result = pipeline.query(q)
        print(f"答案: {result.answer[:100]}...")
        print(f"置信度: {result.confidence:.2%} | 引用: {len(result.citations)} 个")
        print()

    print(f"流水线状态: {pipeline.get_stats()}")
    print("\n=== 端到端自测完成 ===")
