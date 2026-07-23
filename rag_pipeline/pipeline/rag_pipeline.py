# -*- coding: utf-8 -*-
"""
RAG 流水线编排器(生产级)
========================
将五级流水线(预处理→召回→精排→生成→评估)串联为完整系统,
并集成持久化存储、多级缓存、可观测性、流式输出等生产级能力。

数据流:
    文档输入
    → Preprocessor.process_file()     (预处理:解析+切片+结构+元数据)
    → Retriever.build_index()         (构建索引)
    → Retriever.retrieve()            (双路召回+RRF融合)
    → Reranker.rerank()               (交叉注意力重排+噪声过滤)
    → Generator.generate()            (LLM生成+引用溯源+置信度)
    → Evaluator.evaluate()            (Ragas指标量化,可选)
    → GenerationResult + EvaluationMetrics

生产级增强:
    - 持久化: SQLite 存储文档/切片/查询历史,FAISS 索引序列化
    - 多级缓存: L1 响应缓存 + L2 Embedding 缓存 + L3 检索缓存
    - 可观测性: Prometheus 指标 + 链路追踪 + 结构化日志
    - 流式输出: query_stream() 支持 SSE 逐 token 推送
    - 异步支持: async_query() / async_query_stream()
    - 优雅降级: 生产模块不可用时自动降级为基础模式
"""
from __future__ import annotations

import os
import time
import asyncio
from typing import List, Optional, Dict, Any, Generator, Tuple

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
    五级流水线编排器:完整 RAG 智能问答系统(生产级)。

    用法:
        pipeline = RAGPipeline()
        pipeline.ingest("document.pdf")     # 文档入库
        result = pipeline.query("问题?")     # 查询
        print(result.answer)

        # 流式查询(SSE)
        for event_type, payload in pipeline.query_stream("问题?"):
            if event_type == "text":
                print(payload["content"], end="", flush=True)

        # 异步查询
        result = await pipeline.async_query("问题?")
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
        self._lock = asyncio.Lock()  # 异步并发安全

        # 生产级模块(优雅降级)
        self._db_manager = None
        self._vector_store = None
        self._cache_manager = None
        self._metrics = None
        self._tracer = None
        self._init_production_modules()

        self.logger.info(
            "RAG 流水线初始化完成 (LLM模式=%s, 生产模块=%s)",
            settings.llm_mode,
            "启用" if self._cache_manager else "降级",
        )

    def _init_production_modules(self) -> None:
        """初始化生产级模块,失败时优雅降级。"""
        try:
            from rag_pipeline.storage import (
                DatabaseManager, VectorStore, CacheManager,
            )
            from rag_pipeline.observability import (
                MetricsCollector, Tracer,
            )

            settings = get_settings()

            # 持久化存储
            self._db_manager = DatabaseManager(db_path=settings.db_path)
            self._vector_store = VectorStore(index_dir=settings.index_dir)

            # 多级缓存
            self._cache_manager = CacheManager(
                embedding_model=settings.embedding_model,
                ttl_response=settings.cache_ttl_response,
                ttl_embedding=settings.cache_ttl_embedding,
                ttl_retrieval=settings.cache_ttl_retrieval,
            )

            # 可观测性
            self._metrics = MetricsCollector()
            self._tracer = Tracer()

            self.logger.info("生产模块初始化完成: 持久化+缓存+可观测性")

        except Exception as e:
            self.logger.warning(
                "生产模块初始化失败,降级为基础模式: %s", e,
            )

    # ==================== 文档入库 ====================

    @timed
    def ingest(self, file_path: str) -> int:
        """
        文档入库:预处理 + 增量构建索引 + 持久化。

        支持多文档增量入库:新文档的切片会追加到已有索引中,
        不会覆盖之前上传的文档。

        Args:
            file_path: 文档文件路径

        Returns:
            本次入库的切片数量

        Raises:
            RAGPipelineError: 入库失败
        """
        self.logger.info("文档入库: %s", file_path)

        try:
            # Step 1: 预处理
            new_chunks = self.preprocessor.process_file(file_path)
            self.logger.info("预处理完成: %d 个切片", len(new_chunks))

            # Step 2: 增量合并切片并重建索引
            all_chunks = self._chunks + new_chunks
            self.retriever.build_index(all_chunks)
            self.logger.info(
                "索引构建完成: 总计 %d 个切片(新增 %d)",
                len(all_chunks), len(new_chunks),
            )

            # Step 3: 持久化(优雅降级)
            self._persist_chunks(file_path, new_chunks)

            self._chunks = all_chunks
            self._is_ingested = True

            # 清除检索缓存(内容已变更)
            if self._cache_manager:
                self._cache_manager.clear_all()

            # 记录指标
            self._safe_metric(
                "inc_counter", "rag_ingest_total",
                labels={"file_type": os.path.splitext(file_path)[1]},
            )
            self._safe_metric(
                "set_gauge", "rag_chunks_count", len(self._chunks),
            )

            return len(new_chunks)

        except RAGPipelineError:
            raise
        except Exception as e:
            self._safe_metric(
                "inc_counter", "rag_errors_total",
                labels={"stage": "ingest"},
            )
            raise RAGPipelineError(
                f"文档入库失败: {file_path}",
                cause=e,
            ) from e

    @timed
    def ingest_text(self, text: str, source_label: str = "raw_text") -> int:
        """
        文本入库(无需文件,支持增量)。

        Args:
            text: 原始文本
            source_label: 来源标签

        Returns:
            本次入库的切片数量

        Raises:
            RAGPipelineError: 入库失败
        """
        self.logger.info("文本入库: %s", source_label)

        try:
            new_chunks = self.preprocessor.process_text(text, source_label)

            # 增量合并
            all_chunks = self._chunks + new_chunks
            self.retriever.build_index(all_chunks)
            self._persist_chunks(source_label, new_chunks)

            self._chunks = all_chunks
            self._is_ingested = True

            # 清除检索缓存
            if self._cache_manager:
                self._cache_manager.clear_all()

            self._safe_metric("inc_counter", "rag_ingest_total",
                              labels={"file_type": "text"})
            self._safe_metric("set_gauge", "rag_chunks_count", len(self._chunks))

            return len(new_chunks)

        except RAGPipelineError:
            raise
        except Exception as e:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "ingest_text"})
            raise RAGPipelineError(
                f"文本入库失败: {source_label}",
                cause=e,
            ) from e

    def _persist_chunks(self, source: str, chunks: List[Chunk]) -> None:
        """持久化切片到数据库(优雅降级)。"""
        if not self._db_manager:
            return
        try:
            doc_id = self._db_manager.add_document(
                source_path=source,
                filename=os.path.basename(source),
                file_type=os.path.splitext(source)[1],
                content_hash="",
            )
            chunk_dicts = [{
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "token_count": chunk.token_count,
                "structure_type": chunk.structure_type,
                "metadata": chunk.metadata,
            } for chunk in chunks]
            self._db_manager.add_chunks(doc_id, chunk_dicts)
            self.logger.debug("持久化 %d 个切片到数据库(doc_id=%s)", len(chunks), doc_id)
        except Exception as e:
            self.logger.warning("数据库持久化失败(不影响运行): %s", e)

    # ==================== 查询 ====================

    @timed
    def query(self, question: str,
              evaluate: bool = False,
              ground_truth: str = "") -> GenerationResult:
        """
        执行完整查询:召回 → 精排 → 生成。

        生产级增强:
        - L1 响应缓存:相同问题直接返回缓存结果
        - L3 检索缓存:相同问题跳过检索步骤
        - 指标收集:记录查询延迟、缓存命中率
        - 链路追踪:记录各阶段耗时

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
        start_time = time.perf_counter()

        # 链路追踪
        trace_id = self._start_trace("query", {"question": question[:100]})

        try:
            # L1 响应缓存检查
            cached = self._get_response_cache(question)
            if cached is not None:
                self.logger.info("L1 缓存命中")
                self._safe_metric("inc_counter", "rag_cache_hits_total",
                                  labels={"level": "L1"})
                self._safe_metric("inc_counter", "rag_queries_total",
                                  labels={"cache": "hit"})
                self._finish_trace(trace_id, {"cache_hit": True})
                return cached

            query = Query(text=question)

            # Step 1: 召回(带 L3 检索缓存)
            self.logger.info("[1/3] 召回...")
            retrieved = self._retrieve_with_cache(query)
            self.logger.info("[1/3] 召回 %d 个", len(retrieved))

            # Step 2: 精排
            self.logger.info("[2/3] 精排...")
            reranked = self.reranker.rerank(query, retrieved)
            self.logger.info("[2/3] 精排后 %d 个", len(reranked))

            # Step 3: 生成
            self.logger.info("[3/3] 生成...")
            result = self.generator.generate(query, reranked)
            result.model_name = self.generator.llm.__class__.__name__
            self.logger.info("[3/3] 生成完成")

            # 可选:评估
            if evaluate and ground_truth:
                self.logger.info("评估中...")
                metrics = self.evaluator.evaluate(result, ground_truth)
                result.metadata["evaluation"] = metrics.to_dict()

            # 写入 L1 响应缓存
            self._set_response_cache(question, result)

            # 记录查询历史到数据库
            self._record_query_history(question, result)

            # 记录指标
            elapsed = time.perf_counter() - start_time
            self._safe_metric("inc_counter", "rag_queries_total",
                              labels={"cache": "miss"})
            self._safe_metric("observe_histogram",
                              "rag_query_latency_seconds", elapsed)
            self._safe_metric("inc_counter", "rag_cache_misses_total",
                              labels={"level": "L1"})

            self._finish_trace(trace_id, {
                "cache_hit": False,
                "latency_ms": round(elapsed * 1000, 2),
                "retrieved_count": len(retrieved),
                "reranked_count": len(reranked),
            })

            return result

        except RAGPipelineError:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "query"})
            raise
        except Exception as e:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "query"})
            raise RAGPipelineError(
                f"查询失败: {question[:50]}",
                cause=e,
            ) from e

    def query_stream(self, question: str
                     ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """
        流式查询:召回 → 精排 → 流式生成。

        产出格式:
            ("retrieval", {"count": N, "items": [...]})  — 检索完成
            ("text", {"content": "片段"})                 — 文本流
            ("meta", {"citations": [...], ...})           — 元数据
            ("done", {})                                   — 结束

        Args:
            question: 用户问题

        Yields:
            (event_type, payload) 元组
        """
        if not self._is_ingested:
            raise RAGPipelineError("未入库文档,请先调用 ingest()")

        self.logger.info("流式查询: %s", question[:50])
        trace_id = self._start_trace("query_stream", {"question": question[:100]})

        try:
            query = Query(text=question)

            # 召回
            retrieved = self._retrieve_with_cache(query)
            yield ("retrieval", {
                "count": len(retrieved),
                "items": [
                    {
                        "content": item.chunk.content[:200],
                        "score": round(item.score, 4),
                        "source": item.source,
                        "rank": item.rank,
                    }
                    for item in retrieved[:5]
                ],
            })

            # 精排
            reranked = self.reranker.rerank(query, retrieved)

            # 流式生成
            for event_type, payload in self.generator.generate_stream(
                query, reranked
            ):
                yield (event_type, payload)

            # 记录指标
            self._safe_metric("inc_counter", "rag_queries_total",
                              labels={"cache": "miss", "mode": "stream"})

            self._finish_trace(trace_id, {"mode": "stream"})
            yield ("done", {})

        except RAGPipelineError:
            yield ("error", {"message": "查询失败"})
            raise
        except Exception as e:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "query_stream"})
            yield ("error", {"message": str(e)})
            raise RAGPipelineError(
                f"流式查询失败: {question[:50]}",
                cause=e,
            ) from e

    # ==================== 异步接口 ====================

    async def async_query(self, question: str,
                          evaluate: bool = False,
                          ground_truth: str = "") -> GenerationResult:
        """异步查询(在线程池中执行同步查询)。"""
        async with self._lock:
            return await asyncio.to_thread(
                self.query, question, evaluate, ground_truth,
            )

    async def async_ingest(self, file_path: str) -> int:
        """异步入库。"""
        async with self._lock:
            return await asyncio.to_thread(self.ingest, file_path)

    async def async_ingest_text(self, text: str,
                                source_label: str = "raw_text") -> int:
        """异步文本入库。"""
        async with self._lock:
            return await asyncio.to_thread(
                self.ingest_text, text, source_label,
            )

    # ==================== 缓存与持久化辅助 ====================

    def _retrieve_with_cache(self, query: Query) -> List[RetrievedItem]:
        """带 L3 检索缓存的召回。"""
        # L3 缓存检查
        if self._cache_manager:
            cached_items = self._cache_manager.get_retrieval_cache(query.text)
            if cached_items is not None:
                self.logger.info("L3 检索缓存命中")
                self._safe_metric("inc_counter", "rag_cache_hits_total",
                                  labels={"level": "L3"})
                return cached_items

        # 实际召回
        retrieved = self.retriever.retrieve(query)

        # 写入 L3 缓存
        if self._cache_manager and retrieved:
            self._cache_manager.set_retrieval_cache(query.text, retrieved)
            self._safe_metric("inc_counter", "rag_cache_misses_total",
                              labels={"level": "L3"})

        return retrieved

    def _get_response_cache(self, question: str) -> Optional[GenerationResult]:
        """从 L1 缓存读取响应。"""
        if not self._cache_manager:
            return None
        try:
            return self._cache_manager.get_response_cache(question)
        except Exception:
            return None

    def _set_response_cache(self, question: str,
                            result: GenerationResult) -> None:
        """写入 L1 响应缓存。"""
        if not self._cache_manager:
            return
        try:
            self._cache_manager.set_response_cache(question, result)
        except Exception as e:
            self.logger.warning("L1 缓存写入失败: %s", e)

    def _record_query_history(self, question: str,
                              result: GenerationResult) -> None:
        """记录查询历史到数据库。"""
        if not self._db_manager:
            return
        try:
            self._db_manager.add_query_history(
                question=question,
                answer=result.answer[:500],
                confidence=result.confidence,
            )
        except Exception as e:
            self.logger.warning("查询历史持久化失败: %s", e)

    # ==================== 可观测性辅助 ====================

    def _safe_metric(self, method: str, name: str, *args, **kwargs) -> None:
        """安全记录指标(失败不影响业务)。"""
        if not self._metrics:
            return
        try:
            fn = getattr(self._metrics, method, None)
            if fn:
                fn(name, *args, **kwargs)
        except Exception:
            pass

    def _start_trace(self, name: str, attrs: Optional[Dict[str, Any]] = None) -> str:
        """启动链路追踪,返回 span_id。"""
        if not self._tracer:
            return ""
        try:
            return self._tracer.start_span(name, attributes=attrs or {})
        except Exception:
            return ""

    def _finish_trace(self, trace_id: str, attrs: Optional[Dict[str, Any]] = None) -> None:
        """结束链路追踪。"""
        if not self._tracer or not trace_id:
            return
        try:
            if attrs:
                for k, v in attrs.items():
                    self._tracer.set_attribute(trace_id, k, v)
            self._tracer.end_span(trace_id)
        except Exception:
            pass

    # ==================== 上下文查询 ====================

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
        ctx.trace_id = self._start_trace("query_with_context")

        # 召回
        ctx.retrieved_items = self._retrieve_with_cache(ctx.query)

        # 精排
        ctx.reranked_items = self.reranker.rerank(ctx.query, ctx.retrieved_items)

        # 生成
        ctx.result = self.generator.generate(ctx.query, ctx.reranked_items)

        return ctx

    # ==================== 状态与统计 ====================

    @property
    def is_ready(self) -> bool:
        """流水线是否就绪(已入库文档)。"""
        return self._is_ingested

    @property
    def chunk_count(self) -> int:
        """已入库切片数。"""
        return len(self._chunks)

    def get_stats(self) -> Dict[str, Any]:
        """获取流水线统计信息(含缓存与可观测性)。"""
        stats = {
            "is_ready": self._is_ingested,
            "chunk_count": self.chunk_count,
            "llm_mode": self.generator.llm_mode,
            "reranker_mock": self.reranker.is_mock_mode,
            "production_modules": {
                "database": self._db_manager is not None,
                "vector_store": self._vector_store is not None,
                "cache": self._cache_manager is not None,
                "metrics": self._metrics is not None,
                "tracing": self._tracer is not None,
            },
        }

        # 缓存统计
        if self._cache_manager:
            try:
                stats["cache_stats"] = self._cache_manager.stats()
            except Exception:
                pass

        return stats

    def get_metrics_text(self) -> str:
        """获取 Prometheus 格式指标文本。"""
        if not self._metrics:
            return ""
        try:
            return self._metrics.get_prometheus_text()
        except Exception:
            return ""

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计。"""
        if not self._cache_manager:
            return {"enabled": False}
        try:
            return self._cache_manager.stats()
        except Exception:
            return {"enabled": True, "error": "stats_unavailable"}

    def clear_cache(self) -> None:
        """清空所有缓存。"""
        if self._cache_manager:
            self._cache_manager.clear_all()
            self.logger.info("所有缓存已清空")


    def get_chunks_list(self, limit: int = 50) -> List[Chunk]:
        """获取切片列表(公开接口)。"""
        return self._chunks[:limit]

    def get_chunks_grouped(self) -> Dict[str, List[Chunk]]:
        """
        按文档来源分组获取切片。

        Returns:
            {source_path: [chunk, ...]} 字典
        """
        groups: Dict[str, List[Chunk]] = {}
        for chunk in self._chunks:
            source = chunk.metadata.get("source_path", "unknown")
            if source not in groups:
                groups[source] = []
            groups[source].append(chunk)
        return groups

    def clear_chunks(self) -> int:
        """
        清除所有已入库切片(不重置整个流水线实例)。

        与 reset_pipeline() 不同,此方法仅清空切片数据和检索索引,
        保留流水线模块实例,便于重新入库时无需重新初始化。

        Returns:
            清除的切片数量
        """
        cleared = len(self._chunks)
        self._chunks = []
        self._is_ingested = False

        # 清空检索器索引
        try:
            self.retriever = Retriever()
        except Exception as e:
            self.logger.warning("检索器重置失败: %s", e)

        # 清空缓存
        if self._cache_manager:
            self._cache_manager.clear_all()

        self._safe_metric("set_gauge", "rag_chunks_count", 0)
        self.logger.info("已清除 %d 个切片", cleared)
        return cleared

    def clear_document_chunks(self, source_path: str) -> int:
        """
        清除指定文档的所有切片(保留其他文档的切片)。

        按切片 metadata 中的 source_path 匹配,移除该文档的所有切片,
        然后用剩余切片重建检索索引。

        Args:
            source_path: 文档来源路径(与入库时的路径一致)

        Returns:
            清除的切片数量

        Raises:
            RAGPipelineError: 清除失败
        """
        self.logger.info("清除文档切片: %s", source_path)

        try:
            # 分离目标文档切片和保留切片
            removed = []
            kept = []
            for chunk in self._chunks:
                chunk_source = chunk.metadata.get("source_path", "")
                if chunk_source == source_path:
                    removed.append(chunk)
                else:
                    kept.append(chunk)

            cleared = len(removed)
            if cleared == 0:
                self.logger.warning(
                    "未找到匹配文档的切片: %s", source_path,
                )
                return 0

            # 更新切片列表
            self._chunks = kept
            self._is_ingested = len(kept) > 0

            # 用剩余切片重建索引
            if kept:
                try:
                    self.retriever.build_index(kept)
                except Exception as e:
                    self.logger.warning("索引重建失败: %s", e)
            else:
                # 没有剩余切片,重置检索器
                try:
                    self.retriever = Retriever()
                except Exception as e:
                    self.logger.warning("检索器重置失败: %s", e)

            # 清空缓存(内容已变更)
            if self._cache_manager:
                self._cache_manager.clear_all()

            # 更新指标
            self._safe_metric(
                "set_gauge", "rag_chunks_count", len(self._chunks),
            )
            self.logger.info(
                "已清除文档 %s 的 %d 个切片(剩余 %d 个)",
                source_path, cleared, len(self._chunks),
            )
            return cleared

        except RAGPipelineError:
            raise
        except Exception as e:
            self._safe_metric(
                "inc_counter", "rag_errors_total",
                labels={"stage": "clear_document"},
            )
            raise RAGPipelineError(
                f"清除文档切片失败: {source_path}",
                cause=e,
            ) from e

    @property
    def has_tracing(self) -> bool:
        """是否启用了链路追踪。"""
        return self._tracer is not None

    def get_traces(self, limit: int = 50) -> list:
        """获取链路追踪记录(公开接口)。"""
        if not self._tracer:
            return []
        try:
            return self._tracer.get_traces(limit=limit)
        except Exception:
            return []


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
