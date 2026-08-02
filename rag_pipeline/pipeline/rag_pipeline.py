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
    RAGPipelineError, timed, safe_call, stage_error, compute_hash,
)
from rag_pipeline.preprocessing import Preprocessor
from rag_pipeline.retrieval import Retriever, QueryRewriter, ConversationManager
from rag_pipeline.reranking import Reranker
from rag_pipeline.generation import Generator
from rag_pipeline.evaluation import Evaluator
from rag_pipeline.memory import create_memory_manager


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

        # 架构演进: 查询改写 + 多轮对话上下文
        self.query_rewriter = QueryRewriter()
        self.conversation_manager = ConversationManager(
            max_turns=settings.max_conversation_turns if hasattr(settings, 'max_conversation_turns') else 10,
        )

        # 架构演进: 记忆机制(短期 + 长期)
        self._memory_manager = None  # 延迟初始化,依赖 db_manager

        # 已入库文档的 content_hash 集合(用于去重)
        self._ingested_hashes: set = set()

        # 内部状态
        self._chunks: List[Chunk] = []
        self._is_ingested = False
        self._semaphore: Optional[asyncio.Semaphore] = None  # 延迟初始化,避免在 __init__ 中绑定事件循环

        # 生产级模块(优雅降级)
        self._db_manager = None
        self._vector_store = None
        self._cache_manager = None
        self._metrics = None
        self._tracer = None
        self._init_production_modules()

        # 记忆机制初始化(依赖 db_manager,在生产模块初始化后)
        self._init_memory_manager()

        self.logger.info(
            "RAG 流水线初始化完成 (LLM模式=%s, 生产模块=%s, 记忆=%s)",
            settings.llm_mode,
            "启用" if self._cache_manager else "降级",
            "启用" if self._memory_manager and self._memory_manager.enabled else "禁用",
        )

        # 从数据库恢复已持久化的切片和索引
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        """
        从数据库加载已持久化的切片,恢复流水线状态。

        当服务重启时,RAGPipeline 的内存状态(_chunks)会丢失。
        此方法从数据库中加载之前入库的切片,并重建检索索引,
        使服务重启后仍能查询之前入库的文档。
        """
        if not self._db_manager:
            return

        try:
            all_chunk_dicts = self._db_manager.get_all_chunks()
            if not all_chunk_dicts:
                self.logger.info("数据库中无已持久化的切片,跳过状态恢复")
                return

            # 将字典列表转换为 Chunk 对象
            from rag_pipeline.core import Chunk
            loaded_chunks: List[Chunk] = []
            for cd in all_chunk_dicts:
                chunk = Chunk(
                    content=cd.get("content", ""),
                    chunk_id=cd.get("chunk_id", ""),
                    chunk_index=cd.get("chunk_index", 0),
                    token_count=cd.get("token_count", 0),
                    structure_type=cd.get("structure_type", "paragraph"),
                    metadata=cd.get("metadata", {}),
                )
                loaded_chunks.append(chunk)

            self._chunks = loaded_chunks
            self._is_ingested = len(loaded_chunks) > 0

            # 恢复 content_hash 集合(用于去重)
            try:
                documents = self._db_manager.get_all_documents()
                for doc in documents:
                    content_hash = doc.get("content_hash", "")
                    if content_hash:
                        self._ingested_hashes.add(content_hash)
                if self._ingested_hashes:
                    self.logger.info("恢复 %d 个文档哈希(去重)", len(self._ingested_hashes))
            except Exception as e:
                self.logger.warning("文档哈希恢复失败(不影响去重功能): %s", e)

            # 重建检索索引
            if self._is_ingested:
                try:
                    self.retriever.build_index(self._chunks)
                    self.logger.info(
                        "从数据库恢复 %d 个切片,检索索引已重建",
                        len(loaded_chunks),
                    )
                except Exception as e:
                    self.logger.warning(
                        "检索索引重建失败(切片已加载,检索可能不可用): %s", e,
                    )

            # 更新指标
            self._safe_metric(
                "set_gauge", "rag_chunks_count", len(self._chunks),
            )

        except Exception as e:
            self.logger.warning("从数据库恢复状态失败(不影响新入库): %s", e)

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
                max_entries=settings.cache_max_entries,
                max_bytes=settings.cache_max_bytes,
            )

            # 可观测性
            self._metrics = MetricsCollector()
            self._tracer = Tracer()

            self.logger.info("生产模块初始化完成: 持久化+缓存+可观测性")

        except Exception as e:
            self.logger.warning(
                "生产模块初始化失败,降级为基础模式: %s", e,
            )

    def _init_memory_manager(self) -> None:
        """初始化记忆机制管理器,失败时优雅降级。"""
        try:
            settings = get_settings()
            self._memory_manager = create_memory_manager(
                db_manager=self._db_manager,
                settings=settings,
            )
            if self._memory_manager.enabled:
                self.logger.info("记忆机制初始化完成: 短期+长期记忆")
        except Exception as e:
            self.logger.warning(
                "记忆机制初始化失败,降级为无记忆模式: %s", e,
            )
            self._memory_manager = None

    def _get_memory_prompt(self, question: str, session_id: str = "") -> str:
        """
        获取记忆上下文提示词。

        检索与当前问题相关的短期和长期记忆,格式化为提示词文本。

        Args:
            question: 当前问题
            session_id: 会话 ID(用于检索短期记忆)

        Returns:
            记忆上下文提示词,无相关记忆时返回空字符串
        """
        if not self._memory_manager or not self._memory_manager.enabled:
            return ""
        try:
            return self._memory_manager.build_memory_prompt(
                question, session_id=session_id,
            )
        except Exception as e:
            self.logger.warning("记忆检索失败(不影响查询): %s", e)
            return ""

    def _record_memory(
        self,
        session_id: str,
        question: str,
        answer: str,
        confidence: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        记录记忆:短期记忆 + 长期记忆提取。

        Args:
            session_id: 会话 ID
            question: 用户问题
            answer: 系统回答
            confidence: 回答置信度
            metadata: 附加元数据
        """
        if not self._memory_manager or not self._memory_manager.enabled:
            return
        try:
            # 记录短期记忆
            self._memory_manager.add_short_term(
                session_id=session_id,
                question=question,
                answer=answer,
                confidence=confidence,
                metadata=metadata,
            )
            # 高置信度 Q&A 提取为长期记忆
            self._memory_manager.extract_long_term(
                session_id=session_id,
                question=question,
                answer=answer,
                confidence=confidence,
                metadata=metadata,
            )
        except Exception as e:
            self.logger.warning("记忆记录失败(不影响查询): %s", e)

    def _cleanup_memory_if_needed(self) -> None:
        """定期清理过期记忆(非阻塞,失败不影响查询)。"""
        if not self._memory_manager or not self._memory_manager.enabled:
            return
        try:
            self._memory_manager.cleanup()
        except Exception as e:
            self.logger.debug("记忆清理失败(不影响运行): %s", e)

    def get_memory_stats(self) -> Dict[str, Any]:
        """
        获取记忆机制统计信息。

        Returns:
            统计字典,包含短期/长期记忆数量、配置参数等
        """
        if not self._memory_manager:
            return {"enabled": False}
        return self._memory_manager.get_stats()

    def clear_memory(self, session_id: str = "") -> Dict[str, int]:
        """
        清除记忆。

        Args:
            session_id: 会话 ID。为空时清除所有记忆,
                        非空时只清除该会话的短期记忆。

        Returns:
            清理统计
        """
        if not self._memory_manager:
            return {"short": 0, "long": 0}
        if session_id:
            count = self._memory_manager.clear_session(session_id)
            return {"short": count, "long": 0}
        return self._memory_manager.clear_all()

    # ==================== 文档入库 ====================

    @timed
    def ingest(self, file_path: str) -> int:
        """
        文档入库:预处理 + 增量构建索引 + 持久化。

        支持多文档增量入库:新文档的切片会追加到已有索引中,
        不会覆盖之前上传的文档。
        基于 content_hash 去重:相同内容的文档不会重复入库。

        Args:
            file_path: 文档文件路径

        Returns:
            本次入库的切片数量(重复文档返回 0)

        Raises:
            RAGPipelineError: 入库失败
        """
        self.logger.info("文档入库: %s", file_path)

        try:
            # 计算 content_hash 用于去重
            content_hash = self._compute_file_hash(file_path)
            if content_hash and content_hash in self._ingested_hashes:
                self.logger.info("文档内容未变更,跳过重复入库: %s (hash=%s)", file_path, content_hash[:8])
                return 0

            new_chunks = self.preprocessor.process_file(file_path)
            self.logger.info("预处理完成: %d 个切片", len(new_chunks))

            file_type = os.path.splitext(file_path)[1]
            self._merge_and_persist(file_path, new_chunks, file_type, content_hash)

            if content_hash:
                self._ingested_hashes.add(content_hash)

            # 审计日志
            self._audit_log("data.ingest_file", "文档入库",
                            resource=os.path.basename(file_path),
                            detail={"chunk_count": len(new_chunks), "content_hash": content_hash[:8]})

            return len(new_chunks)

        except RAGPipelineError:
            raise
        except Exception as e:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "ingest"})
            raise RAGPipelineError(
                f"文档入库失败: {file_path}",
                cause=e,
            ) from e

    @timed
    def ingest_text(self, text: str, source_label: str = "raw_text") -> int:
        """
        文本入库(无需文件,支持增量)。

        基于 content_hash 去重:相同内容的文本不会重复入库。

        Args:
            text: 原始文本
            source_label: 来源标签

        Returns:
            本次入库的切片数量(重复内容返回 0)

        Raises:
            RAGPipelineError: 入库失败
        """
        self.logger.info("文本入库: %s", source_label)

        try:
            # 计算 content_hash 用于去重
            content_hash = compute_hash(text, algorithm="sha256")
            if content_hash in self._ingested_hashes:
                self.logger.info("文本内容未变更,跳过重复入库: %s (hash=%s)", source_label, content_hash[:8])
                return 0

            new_chunks = self.preprocessor.process_text(text, source_label)
            self._merge_and_persist(source_label, new_chunks, "text", content_hash)

            self._ingested_hashes.add(content_hash)

            # 审计日志
            self._audit_log("data.ingest_text", "文本入库",
                            resource=source_label,
                            detail={"chunk_count": len(new_chunks), "content_hash": content_hash[:8]})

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

    def _merge_and_persist(self, source: str, new_chunks: List[Chunk],
                           file_type: str, content_hash: str = "") -> None:
        """
        增量合并切片、重建索引、持久化、清缓存、记指标(入库公共流程)。

        被 ingest() 和 ingest_text() 共用,消除两者间的重复代码。

        Args:
            source: 来源标识(文件路径或标签)
            new_chunks: 本次新增的切片
            file_type: 文件类型(用于指标标签)
            content_hash: 文档内容哈希(用于持久化去重)
        """
        all_chunks = self._chunks + new_chunks
        self.retriever.build_index(all_chunks)
        self.logger.info(
            "索引构建完成: 总计 %d 个切片(新增 %d)",
            len(all_chunks), len(new_chunks),
        )

        self._persist_chunks(source, new_chunks, content_hash)

        self._chunks = all_chunks
        self._is_ingested = True

        # 清除检索缓存(内容已变更,但保留 L2 Embedding 缓存)
        if self._cache_manager:
            self._cache_manager.clear_l1_l3()

        self._safe_metric(
            "inc_counter", "rag_ingest_total",
            labels={"file_type": file_type},
        )
        self._safe_metric("set_gauge", "rag_chunks_count", len(self._chunks))

    def _persist_chunks(self, source: str, chunks: List[Chunk],
                        content_hash: str = "") -> None:
        """持久化切片到数据库(优雅降级)。"""
        if not self._db_manager:
            return
        try:
            doc_id = self._db_manager.add_document(
                source_path=source,
                filename=os.path.basename(source),
                file_type=os.path.splitext(source)[1],
                content_hash=content_hash,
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
              ground_truth: str = "",
              session_id: str = "") -> GenerationResult:
        """
        执行完整查询:查询改写 → 召回 → 精排 → 生成。

        生产级增强:
        - 查询改写: 同义词扩展/指代消解/查询分解(架构演进)
        - 多轮对话: 通过 session_id 获取历史上下文(架构演进)
        - 记忆机制: 检索相关短期/长期记忆注入生成上下文(架构演进)
        - L1 响应缓存:相同问题直接返回缓存结果
        - L3 检索缓存:相同问题跳过检索步骤
        - 指标收集:记录查询延迟、缓存命中率
        - 链路追踪:记录各阶段耗时

        Args:
            question: 用户问题
            evaluate: 是否执行评估
            ground_truth: 标准答案(评估用)
            session_id: 会话 ID(用于多轮对话上下文,为空则不使用上下文)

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
            # 架构演进: 查询改写(利用对话上下文进行指代消解)
            context = []
            if session_id:
                context = self.conversation_manager.get_context(session_id)

            rewrite_result = self.query_rewriter.rewrite(question, context)
            if rewrite_result.is_rewritten:
                self.logger.info(
                    "查询改写: %s → %s (策略: %s)",
                    question[:30], rewrite_result.rewritten[:30],
                    ", ".join(rewrite_result.applied_strategies),
                )

            # L1 响应缓存检查(基于改写后的查询)
            cached = self._get_response_cache(rewrite_result.rewritten)
            if cached is not None:
                self.logger.info("L1 缓存命中")
                self._safe_metric("inc_counter", "rag_cache_hits_total",
                                  labels={"level": "L1"})
                self._safe_metric("inc_counter", "rag_queries_total",
                                  labels={"cache": "hit"})
                self._finish_trace(trace_id, {"cache_hit": True})

                # 记录对话轮次(缓存命中也记录)
                if session_id:
                    self.conversation_manager.add_turn(
                        session_id, question, cached.answer,
                        cached.confidence, rewrite_result.rewritten,
                    )
                    # 记录短期记忆(缓存命中也记录)
                    self._record_memory(
                        session_id, question, cached.answer, cached.confidence,
                    )
                return cached

            query = Query(text=rewrite_result.rewritten)

            # Step 1: 召回(带 L3 检索缓存)
            self.logger.info("[1/3] 召回...")
            retrieved = self._retrieve_with_cache(query)
            self.logger.info("[1/3] 召回 %d 个", len(retrieved))

            # Step 2: 精排
            self.logger.info("[2/3] 精排...")
            reranked = self.reranker.rerank(query, retrieved)
            self.logger.info("[2/3] 精排后 %d 个", len(reranked))

            # Step 3: 生成(注入记忆上下文)
            self.logger.info("[3/3] 生成...")
            memory_prompt = self._get_memory_prompt(question, session_id)
            if memory_prompt:
                self.logger.info("[3/3] 记忆上下文已注入")
            result = self.generator.generate(query, reranked, memory_prompt=memory_prompt)
            result.model_name = self.generator.llm_mode
            self.logger.info("[3/3] 生成完成")

            # 可选:评估
            if evaluate and ground_truth:
                self.logger.info("评估中...")
                metrics = self.evaluator.evaluate(result, ground_truth)
                result.metadata["evaluation"] = metrics.to_dict()

            # 写入 L1 响应缓存(基于改写后的查询)
            self._set_response_cache(rewrite_result.rewritten, result)

            # 记录查询历史到数据库
            self._record_query_history(question, result)

            # 架构演进: 记录对话轮次 + 记忆
            if session_id:
                self.conversation_manager.add_turn(
                    session_id, question, result.answer,
                    result.confidence, rewrite_result.rewritten,
                    metadata={
                        "retrieved_count": len(retrieved),
                        "reranked_count": len(reranked),
                    },
                )
                # 记录短期记忆 + 提取长期记忆
                self._record_memory(
                    session_id, question, result.answer, result.confidence,
                    metadata={
                        "retrieved_count": len(retrieved),
                        "reranked_count": len(reranked),
                    },
                )

            # 定期清理过期记忆(非阻塞)
            self._cleanup_memory_if_needed()

            # 计算耗时(审计日志和指标都需要)
            elapsed = time.perf_counter() - start_time

            # 审计日志
            self._audit_log("query.execute", "执行查询",
                            detail={"question": question[:100], "latency_ms": round(elapsed * 1000, 2)})

            # 记录指标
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
            self._finish_trace(trace_id, {"status": "error"})
            raise
        except Exception as e:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "query"})
            self._finish_trace(trace_id, {"status": "error"})
            raise RAGPipelineError(
                f"查询失败: {question[:50]}",
                cause=e,
            ) from e

    def query_stream(self, question: str,
                     session_id: str = ""
                     ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """
        流式查询:查询改写 → 召回 → 精排 → 流式生成。

        产出格式:
            ("retrieval", {"count": N, "items": [...]})  — 检索完成
            ("text", {"content": "片段"})                 — 文本流
            ("meta", {"citations": [...], ...})           — 元数据
            ("done", {})                                   — 结束

        Args:
            question: 用户问题
            session_id: 会话 ID(用于多轮对话上下文和记忆,可选)

        Yields:
            (event_type, payload) 元组
        """
        if not self._is_ingested:
            raise RAGPipelineError("未入库文档,请先调用 ingest()")

        self.logger.info("流式查询: %s", question[:50])
        trace_id = self._start_trace("query_stream", {"question": question[:100]})

        try:
            # 架构演进: 查询改写(利用对话上下文进行指代消解)
            context = []
            if session_id:
                context = self.conversation_manager.get_context(session_id)

            rewrite_result = self.query_rewriter.rewrite(question, context)
            if rewrite_result.is_rewritten:
                self.logger.info(
                    "流式查询改写: %s → %s (策略: %s)",
                    question[:30], rewrite_result.rewritten[:30],
                    ", ".join(rewrite_result.applied_strategies),
                )

            query = Query(text=rewrite_result.rewritten)

            # 召回
            retrieved = self._retrieve_with_cache(query)
            # 召回完成:发送进度通知(仅含数量,不含具体片段,避免展示未过滤的低质量结果)
            yield ("retrieving", {
                "count": len(retrieved),
            })

            # 精排(含噪声过滤,移除低相关性片段)
            reranked = self.reranker.rerank(query, retrieved)

            # 精排完成:发送过滤后的高质量检索片段用于溯源展示
            yield ("retrieval", {
                "count": len(reranked),
                "items": [
                    {
                        "content": item.chunk.content[:200],
                        "full_content": item.chunk.content,
                        "score": round(item.score, 4),
                        "source": item.chunk.metadata.get("source_path", item.source),
                        "rank": item.rank,
                    }
                    for item in reranked
                ],
            })

            # 流式生成(注入记忆上下文)
            memory_prompt = self._get_memory_prompt(question, session_id)
            if memory_prompt:
                self.logger.info("流式查询: 记忆上下文已注入")

            # 收集完整答案和元数据(用于记录对话轮次和记忆)
            stream_answer = ""
            stream_confidence = 0.0
            stream_meta = None

            for event_type, payload in self.generator.generate_stream(
                query, reranked, memory_prompt=memory_prompt
            ):
                if event_type == "text":
                    stream_answer += payload.get("content", "")
                elif event_type == "meta":
                    stream_confidence = payload.get("confidence", 0.0)
                    stream_meta = payload
                yield (event_type, payload)

            # 架构演进: 记录对话轮次 + 记忆(流式查询也支持)
            if session_id:
                self.conversation_manager.add_turn(
                    session_id, question, stream_answer,
                    stream_confidence, rewrite_result.rewritten,
                    metadata={
                        "retrieved_count": len(retrieved),
                        "reranked_count": len(reranked),
                        "mode": "stream",
                    },
                )
                # 记录短期记忆 + 提取长期记忆
                self._record_memory(
                    session_id, question, stream_answer, stream_confidence,
                    metadata={
                        "retrieved_count": len(retrieved),
                        "reranked_count": len(reranked),
                        "mode": "stream",
                    },
                )

            # 记录查询历史到数据库
            self._record_query_history(question, GenerationResult(
                answer=stream_answer,
                confidence=stream_confidence,
            ))

            # 定期清理过期记忆(非阻塞)
            self._cleanup_memory_if_needed()

            # 记录指标
            self._safe_metric("inc_counter", "rag_queries_total",
                              labels={"cache": "miss", "mode": "stream"})

            yield ("done", {})

        except RAGPipelineError:
            self._safe_metric("inc_counter", "rag_errors_total",
                              labels={"stage": "query_stream"})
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
        finally:
            # 确保在任何情况下(成功、异常、消费者提前终止)都关闭 trace span,
            # 防止追踪泄漏。_finish_trace 内部对重复调用是安全的。
            self._finish_trace(trace_id, {"mode": "stream"})

    # ==================== 异步接口 ====================

    def _get_semaphore(self) -> asyncio.Semaphore:
        """
        获取或延迟创建信号量。

        在 Python 3.9 及以下版本中,asyncio.Semaphore 在实例化时会绑定当前事件循环。
        若在 __init__ 中创建(同步上下文,可能无事件循环),后续在异步上下文中使用
        会触发 RuntimeError: "... is bound to a different event loop"。
        延迟到首次异步调用时创建可避免此问题。
        """
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(5)
        return self._semaphore

    async def async_query(self, question: str,
                          evaluate: bool = False,
                          ground_truth: str = "",
                          session_id: str = "") -> GenerationResult:
        """异步查询(在线程池中执行同步查询)。"""
        async with self._get_semaphore():
            return await asyncio.to_thread(
                self.query, question, evaluate, ground_truth, session_id,
            )

    async def async_ingest(self, file_path: str) -> int:
        """异步入库。"""
        async with self._get_semaphore():
            return await asyncio.to_thread(self.ingest, file_path)

    async def async_ingest_text(self, text: str,
                                source_label: str = "raw_text") -> int:
        """异步文本入库。"""
        async with self._get_semaphore():
            return await asyncio.to_thread(
                self.ingest_text, text, source_label,
            )

    # ==================== 缓存与持久化辅助 ====================

    def _compute_file_hash(self, file_path: str) -> str:
        """
        计算文件内容的 SHA-256 哈希(用于去重)。

        以二进制模式读取文件,计算哈希后返回十六进制字符串。
        读取失败时返回空字符串(不阻断入库流程)。

        Args:
            file_path: 文件路径

        Returns:
            SHA-256 哈希字符串,失败时返回空字符串
        """
        try:
            import hashlib
            sha256 = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            return sha256.hexdigest()
        except Exception as e:
            self.logger.warning("文件哈希计算失败: %s | %s", file_path, e)
            return ""

    def _audit_log(self, event_type: str, action: str,
                   actor: str = "system", resource: str = "",
                   result: str = "success",
                   detail: Optional[Dict[str, Any]] = None) -> None:
        """
        记录审计日志(优雅降级)。

        Args:
            event_type: 事件类型
            action: 操作描述
            actor: 操作者
            resource: 资源标识
            result: 操作结果
            detail: 附加详情
        """
        try:
            from rag_pipeline.observability import get_audit_logger
            audit = get_audit_logger()
            audit.log(
                event_type=event_type,
                actor=actor,
                action=action,
                resource=resource,
                result=result,
                detail=detail or {},
            )
        except Exception:
            pass  # 审计日志失败不影响业务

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
        return safe_call(
            self._cache_manager, "get_response_cache",
            question, default=None,
        )

    def _set_response_cache(self, question: str,
                            result: GenerationResult) -> None:
        """写入 L1 响应缓存。"""
        safe_call(
            self._cache_manager, "set_response_cache",
            question, result, logger=self.logger, warn_msg="L1 缓存写入",
        )

    def _record_query_history(self, question: str,
                              result: GenerationResult) -> None:
        """记录查询历史到数据库。"""
        safe_call(
            self._db_manager, "add_query_history",
            question=question,
            answer=result.answer[:500],
            confidence=result.confidence,
            logger=self.logger, warn_msg="查询历史持久化",
        )

    # ==================== 可观测性辅助 ====================

    def _safe_metric(self, method: str, name: str, *args, **kwargs) -> None:
        """安全记录指标(失败不影响业务)。"""
        safe_call(self._metrics, method, name, *args, **kwargs)

    def _start_trace(self, name: str, attrs: Optional[Dict[str, Any]] = None) -> str:
        """启动链路追踪,返回 span_id。"""
        return safe_call(
            self._tracer, "start_span", name,
            attributes=attrs or {}, default="",
        )

    def _finish_trace(self, trace_id: str, attrs: Optional[Dict[str, Any]] = None) -> None:
        """结束链路追踪。"""
        if not self._tracer or not trace_id:
            return
        if attrs:
            for k, v in attrs.items():
                safe_call(self._tracer, "set_attribute", trace_id, k, v)
        safe_call(self._tracer, "end_span", trace_id)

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

        try:
            # 召回
            ctx.retrieved_items = self._retrieve_with_cache(ctx.query)

            # 精排
            ctx.reranked_items = self.reranker.rerank(ctx.query, ctx.retrieved_items)

            # 生成
            ctx.result = self.generator.generate(ctx.query, ctx.reranked_items)

            return ctx
        except Exception:
            self._finish_trace(ctx.trace_id, {"status": "error"})
            raise
        else:
            self._finish_trace(ctx.trace_id, {"status": "ok"})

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
            "ingested_doc_count": len(self._ingested_hashes),
            "production_modules": {
                "database": self._db_manager is not None,
                "vector_store": self._vector_store is not None,
                "cache": self._cache_manager is not None,
                "metrics": self._metrics is not None,
                "tracing": self._tracer is not None,
                "query_rewriter": self.query_rewriter is not None,
                "conversation_manager": self.conversation_manager is not None,
            },
        }

        # 对话管理统计
        if self.conversation_manager:
            stats["conversation_stats"] = self.conversation_manager.get_stats()

        # 查询改写器统计
        if self.query_rewriter:
            stats["query_rewriter_stats"] = self.query_rewriter.get_stats()

        # 缓存统计
        if self._cache_manager:
            cache_stats = safe_call(self._cache_manager, "stats")
            if cache_stats is not None:
                stats["cache_stats"] = cache_stats

        return stats

    def get_metrics_text(self) -> str:
        """获取 Prometheus 格式指标文本。"""
        return safe_call(self._metrics, "get_prometheus_text", default="")

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计。"""
        if not self._cache_manager:
            return {"enabled": False}
        stats = safe_call(
            self._cache_manager, "stats",
            default=None,
        )
        if stats is not None:
            return stats
        return {"enabled": True, "error": "stats_unavailable"}

    def clear_cache(self) -> None:
        """清空所有缓存。"""
        if self._cache_manager:
            self._cache_manager.clear_all()
            self.logger.info("所有缓存已清空")

    def close(self) -> None:
        """
        释放流水线占用的所有资源(链式释放)。

        按依赖顺序关闭各子模块:
        1. 生成层(LLM 客户端连接)
        2. 精排层(httpx 客户端连接)
        3. 召回层(FAISS 索引、Embedder 客户端)
        4. 持久化层(SQLite 连接)
        5. 缓存层(清空内存缓存)

        每个模块的关闭都是独立容错的,单个模块关闭失败不影响其他模块。
        """
        self.logger.info("开始释放流水线资源...")

        # 1. 生成层
        self._safe_close(self.generator, "生成层")

        # 2. 精排层
        self._safe_close(self.reranker, "精排层")

        # 3. 召回层
        self._safe_close(self.retriever, "召回层")

        # 4. 持久化层
        if self._db_manager:
            self._safe_close(self._db_manager, "数据库")

        # 5. 缓存层
        if self._cache_manager:
            try:
                self._cache_manager.clear_all()
            except Exception:
                pass

        self.logger.info("流水线资源释放完成")

    @staticmethod
    def _safe_close(obj: Any, name: str) -> None:
        """安全调用对象的 close() 方法,失败时仅记录日志。"""
        if obj is None:
            return
        close_fn = getattr(obj, "close", None)
        if close_fn is None:
            return
        try:
            close_fn()
        except Exception as e:
            # 使用模块级 logger 而非 self.logger,避免 close 后 logger 不可用
            get_logger("RAGPipeline").warning("%s 资源释放失败: %s", name, e)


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
        同时清除数据库中的持久化记录,防止重启后恢复已清除的切片。

        Returns:
            清除的切片数量
        """
        cleared = len(self._chunks)
        self._chunks = []
        self._is_ingested = False
        self._ingested_hashes.clear()  # 同步清空去重哈希集合

        # 清空检索器索引
        try:
            self.retriever = Retriever()
        except Exception as e:
            self.logger.warning("检索器重置失败: %s", e)

        # 清空缓存
        if self._cache_manager:
            self._cache_manager.clear_all()

        # 清除数据库持久化记录
        safe_call(
            self._db_manager, "clear_all_chunks",
            logger=self.logger, warn_msg="清除数据库切片记录",
        )
        safe_call(
            self._db_manager, "clear_all_documents",
        )

        self._safe_metric("set_gauge", "rag_chunks_count", 0)
        self.logger.info("已清除 %d 个切片(含数据库记录)", cleared)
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

            # 同步删除数据库中的文档和切片记录
            safe_call(
                self._db_manager, "delete_document_by_source",
                source_path,
                logger=self.logger, warn_msg="数据库删除文档记录",
            )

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
        return safe_call(
            self._tracer, "get_traces",
            limit=limit, default=[],
        )

    # ==================== 数据库查询历史(公开接口) ====================

    @property
    def has_db_manager(self) -> bool:
        """是否启用了数据库持久化。"""
        return self._db_manager is not None

    def get_db_query_history(self, limit: int = 100) -> list:
        """
        从数据库获取查询历史(公开接口)。

        Args:
            limit: 返回数量上限

        Returns:
            查询历史字典列表,数据库不可用时返回空列表
        """
        return safe_call(
            self._db_manager, "get_query_history",
            limit=limit, default=[],
            logger=self.logger, warn_msg="从数据库读取历史",
        )

    def add_db_query_history(
        self, question: str, answer: str, confidence: float = 0.0,
    ) -> None:
        """
        向数据库写入查询历史(公开接口)。

        Args:
            question: 用户问题
            answer: 生成的答案
            confidence: 置信度
        """
        safe_call(
            self._db_manager, "add_query_history",
            question=question, answer=answer, confidence=confidence,
            logger=self.logger, warn_msg="查询历史持久化",
        )

    def clear_db_query_history(self) -> int:
        """
        清除数据库中的所有查询历史(公开接口)。

        Returns:
            清除的记录数量,数据库不可用时返回 0
        """
        return safe_call(
            self._db_manager, "clear_all_query_history",
            default=0,
            logger=self.logger, warn_msg="清除数据库查询历史",
        )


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
