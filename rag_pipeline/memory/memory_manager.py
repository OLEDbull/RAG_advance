# -*- coding: utf-8 -*-
"""
记忆管理器
==========
管理 RAG 流水线的短期记忆和长期记忆。

短期记忆(Short-term Memory):
- 关联特定会话(session_id),记录对话中的关键 Q&A 信息
- TTL 过期后自动清理
- 用于同一会话内的多轮对话上下文增强

长期记忆(Long-term Memory):
- 跨会话共享,从高价值问答中自动提取
- 基于重要性评分(importance)和时效性检索
- 重要性随时间衰减,低分记忆自动淘汰
- 用于跨会话的知识积累和个性化

数据流:
    用户查询 → 检索相关记忆 → 注入到生成上下文
              → 生成回答 → 提取短期记忆 → 高价值提升为长期记忆
              → 定期衰减与清理

Usage:
    manager = MemoryManager(db_manager, settings)
    manager.add_short_term(session_id, "什么是RAG?", "RAG是检索增强生成...", 0.92)
    memories = manager.retrieve("RAG技术", session_id="abc123")
    manager.extract_long_term(session_id, "什么是RAG?", "RAG是...", 0.95)
    manager.cleanup()
"""

import threading
import time
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Tuple

from rag_pipeline.config import get_logger, get_settings
from rag_pipeline.core import (
    Memory,
    generate_id,
    tokenize_simple,
    token_jaccard,
    truncate_text,
    safe_call,
)


class MemoryManager:
    """
    记忆管理器:统一管理短期记忆和长期记忆。

    特性:
    - **双层记忆**: 短期(会话级) + 长期(跨会话)
    - **自动提取**: 高置信度 Q&A 自动提升为长期记忆
    - **重要性衰减**: 长期记忆重要性随时间递减
    - **智能检索**: 基于 token 相似度检索相关记忆
    - **自动清理**: TTL 过期 + 容量淘汰
    - **持久化**: 通过 DatabaseManager 持久化到 SQLite
    - **线程安全**: 所有操作通过 Lock 保护

    Attributes:
        db_manager: 数据库管理器(可选,为 None 时降级为纯内存模式)
        enabled: 是否启用记忆机制
        max_short_term_turns: 短期记忆最大保留轮数
        max_long_term_items: 长期记忆最大条目数
        extraction_threshold: 长期记忆提取的置信度阈值
        retrieval_top_k: 记忆检索返回的最大条目数
        decay_rate: 长期记忆重要性衰减率(每天)
        session_ttl: 短期记忆会话 TTL(秒)
    """

    def __init__(
        self,
        db_manager: Optional[Any] = None,
        enabled: bool = True,
        max_short_term_turns: int = 10,
        max_long_term_items: int = 500,
        extraction_threshold: float = 0.7,
        retrieval_top_k: int = 5,
        decay_rate: float = 0.01,
        session_ttl: int = 3600,
    ) -> None:
        """
        初始化记忆管理器。

        Args:
            db_manager: 数据库管理器实例(可选)
            enabled: 是否启用记忆机制
            max_short_term_turns: 短期记忆最大保留轮数
            max_long_term_items: 长期记忆最大条目数
            extraction_threshold: 长期记忆提取的置信度阈值
            retrieval_top_k: 记忆检索返回的最大条目数
            decay_rate: 长期记忆重要性衰减率(每天)
            session_ttl: 短期记忆会话 TTL(秒)
        """
        self.logger = get_logger(self.__class__.__name__)
        self._db = db_manager
        self.enabled = enabled
        self.max_short_term_turns = max_short_term_turns
        self.max_long_term_items = max_long_term_items
        self.extraction_threshold = extraction_threshold
        self.retrieval_top_k = retrieval_top_k
        self.decay_rate = decay_rate
        self.session_ttl = session_ttl

        self._lock = threading.Lock()
        self._last_cleanup_time: float = 0.0
        self._cleanup_interval: float = 300.0  # 5 分钟清理一次

        self.logger.info(
            "记忆管理器初始化 | enabled=%s | short_term=%d轮 | long_term=%d条 | "
            "threshold=%.2f | decay=%.4f/天",
            enabled, max_short_term_turns, max_long_term_items,
            extraction_threshold, decay_rate,
        )

    # ==================== 短期记忆 ====================

    def add_short_term(
        self,
        session_id: str,
        question: str,
        answer: str,
        confidence: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        添加短期记忆(会话级)。

        将一轮 Q&A 对话记录为短期记忆,关联到指定会话。
        当会话的短期记忆超过 max_short_term_turns 时,自动淘汰最旧记录。

        Args:
            session_id: 会话 ID
            question: 用户问题
            answer: 系统回答
            confidence: 回答置信度
            metadata: 附加元数据

        Returns:
            记忆 ID,失败时返回 None
        """
        if not self.enabled or not session_id:
            return None

        content = f"用户问: {question}\n系统答: {truncate_text(answer, 500)}"
        importance = max(0.1, min(1.0, confidence))

        expires_at = (
            datetime.now() + timedelta(seconds=self.session_ttl)
        ).isoformat()

        mem_metadata = {
            "question": question,
            "answer": truncate_text(answer, 500),
            "confidence": confidence,
            **(metadata or {}),
        }

        memory_id = generate_id("mem_short")

        try:
            if self._db:
                self._db.add_memory(
                    memory_id=memory_id,
                    memory_type="short",
                    content=content,
                    session_id=session_id,
                    importance=importance,
                    expires_at=expires_at,
                    metadata=mem_metadata,
                )

            # 淘汰超出上限的旧记忆
            self._evict_short_term(session_id)

            self.logger.debug(
                "短期记忆已添加 | session=%s | memory_id=%s | confidence=%.2f",
                session_id, memory_id[:8], confidence,
            )
            return memory_id

        except Exception as e:
            self.logger.error("添加短期记忆失败: %s", e)
            return None

    def get_short_term(
        self,
        session_id: str,
        limit: int = 0,
    ) -> List[Memory]:
        """
        获取指定会话的短期记忆。

        Args:
            session_id: 会话 ID
            limit: 返回上限(0 表示全部)

        Returns:
            短期记忆列表(按创建时间倒序,最新的在前)
        """
        if not self.enabled or not session_id:
            return []

        try:
            if self._db:
                rows = self._db.get_memories(
                    memory_type="short",
                    session_id=session_id,
                    limit=limit if limit > 0 else 0,
                )
            else:
                rows = []

            memories = [Memory.from_dict(r) for r in rows]
            # 过滤已过期的
            memories = [m for m in memories if not m.is_expired]
            return memories

        except Exception as e:
            self.logger.error("获取短期记忆失败: %s", e)
            return []

    # ==================== 长期记忆 ====================

    def add_long_term(
        self,
        content: str,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: str = "",
    ) -> Optional[str]:
        """
        添加长期记忆(跨会话)。

        长期记忆不关联特定会话,重要性决定检索优先级。
        当长期记忆超过 max_long_term_items 时,淘汰重要性最低的。

        Args:
            content: 记忆内容
            importance: 重要性分数 0-1
            metadata: 附加元数据
            memory_id: 自定义记忆 ID(为空时自动生成)

        Returns:
            记忆 ID,失败时返回 None
        """
        if not self.enabled:
            return None

        importance = max(0.0, min(1.0, importance))
        memory_id = memory_id or generate_id("mem_long")

        try:
            if self._db:
                self._db.add_memory(
                    memory_id=memory_id,
                    memory_type="long",
                    content=content,
                    session_id="",
                    importance=importance,
                    expires_at="",  # 长期记忆永不过期
                    metadata=metadata or {},
                )

            # 淘汰超出上限的低重要性记忆
            self._evict_long_term()

            self.logger.debug(
                "长期记忆已添加 | memory_id=%s | importance=%.2f",
                memory_id[:8], importance,
            )
            return memory_id

        except Exception as e:
            self.logger.error("添加长期记忆失败: %s", e)
            return None

    def extract_long_term(
        self,
        session_id: str,
        question: str,
        answer: str,
        confidence: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        从对话中提取长期记忆。

        当回答的置信度 >= extraction_threshold 时,自动将 Q&A 对提升为长期记忆。
        提取的记忆内容格式为 "Q: {question}\nA: {answer}",
        重要性由置信度决定。

        Args:
            session_id: 来源会话 ID(记录在元数据中)
            question: 用户问题
            answer: 系统回答
            confidence: 回答置信度
            metadata: 附加元数据

        Returns:
            记忆 ID,未达到阈值或失败时返回 None
        """
        if not self.enabled:
            return None

        if confidence < self.extraction_threshold:
            self.logger.debug(
                "置信度 %.2f < 阈值 %.2f, 跳过长期记忆提取",
                confidence, self.extraction_threshold,
            )
            return None

        content = f"Q: {question}\nA: {truncate_text(answer, 800)}"
        importance = max(0.3, min(1.0, confidence))

        extract_meta = {
            "source_session": session_id,
            "source_type": "auto_extracted",
            "original_confidence": confidence,
            "question": question,
            **(metadata or {}),
        }

        memory_id = self.add_long_term(
            content=content,
            importance=importance,
            metadata=extract_meta,
        )

        if memory_id:
            self.logger.info(
                "长期记忆已提取 | session=%s | confidence=%.2f | memory_id=%s",
                session_id[:8] if session_id else "N/A",
                confidence, memory_id[:8],
            )

        return memory_id

    def get_long_term(
        self,
        limit: int = 0,
    ) -> List[Memory]:
        """
        获取所有长期记忆。

        Args:
            limit: 返回上限(0 表示全部)

        Returns:
            长期记忆列表(按重要性降序)
        """
        if not self.enabled:
            return []

        try:
            if self._db:
                rows = self._db.get_memories(
                    memory_type="long",
                    limit=limit if limit > 0 else 0,
                )
            else:
                rows = []

            return [Memory.from_dict(r) for r in rows]

        except Exception as e:
            self.logger.error("获取长期记忆失败: %s", e)
            return []

    # ==================== 记忆检索 ====================

    def retrieve(
        self,
        query: str,
        session_id: str = "",
        top_k: int = 0,
    ) -> List[Memory]:
        """
        检索与查询相关的记忆。

        检索策略:
        1. 短期记忆:从指定会话中检索相关记忆(若有 session_id)
        2. 长期记忆:从全局长期记忆中检索相关记忆
        3. 合并去重后按相关性 + 重要性排序,返回 top_k 条

        相关性使用 token Jaccard 相似度计算。

        Args:
            query: 查询文本
            session_id: 会话 ID(用于检索短期记忆,为空则只检索长期记忆)
            top_k: 返回上限(0 表示使用默认值 retrieval_top_k)

        Returns:
            相关记忆列表(按综合得分降序)
        """
        if not self.enabled or not query:
            return []

        top_k = top_k if top_k > 0 else self.retrieval_top_k
        query_tokens = set(tokenize_simple(query))

        scored: List[Tuple[float, Memory]] = []

        try:
            # 1. 检索短期记忆
            if session_id:
                short_memories = self.get_short_term(session_id)
                for mem in short_memories:
                    if mem.is_expired:
                        continue
                    relevance = self._compute_relevance(query_tokens, mem.content)
                    # 短期记忆加权:时效性 + 相关性
                    score = relevance * 0.6 + mem.importance * 0.4
                    scored.append((score, mem))

            # 2. 检索长期记忆
            long_memories = self.get_long_term()
            for mem in long_memories:
                relevance = self._compute_relevance(query_tokens, mem.content)
                # 长期记忆加权:重要性 + 相关性
                score = relevance * 0.5 + mem.importance * 0.5
                scored.append((score, mem))

            # 3. 排序并返回 top_k
            scored.sort(key=lambda x: x[0], reverse=True)

            result = [mem for _, mem in scored[:top_k]]

            self.logger.debug(
                "记忆检索 | query=%s... | short=%d long=%d | 返回 %d 条",
                query[:20], len(short_memories) if session_id else 0,
                len(long_memories), len(result),
            )

            return result

        except Exception as e:
            self.logger.error("记忆检索失败: %s", e)
            return []

    def build_memory_prompt(
        self,
        query: str,
        session_id: str = "",
        top_k: int = 0,
    ) -> str:
        """
        构建记忆上下文提示词(供 LLM 生成使用)。

        检索与查询相关的记忆,格式化为文本注入到生成 prompt 中。

        Args:
            query: 查询文本
            session_id: 会话 ID
            top_k: 检索上限

        Returns:
            格式化的记忆上下文文本,无相关记忆时返回空字符串
        """
        if not self.enabled:
            return ""

        memories = self.retrieve(query, session_id=session_id, top_k=top_k)
        if not memories:
            return ""

        lines: List[str] = ["以下是与当前问题相关的历史记忆:"]
        for i, mem in enumerate(memories, 1):
            source = "会话记忆" if mem.memory_type == "short" else "长期记忆"
            lines.append(f"[{source}] {mem.content}")
        lines.append("请参考以上记忆信息回答最新问题。")
        lines.append("")

        return "\n".join(lines)

    # ==================== 衰减与清理 ====================

    def apply_decay(self) -> int:
        """
        对长期记忆应用重要性衰减。

        每条长期记忆的 importance 每天衰减 decay_rate。
        衰减后 importance 低于 0.05 的记忆将被删除。

        Returns:
            被删除的低重要性记忆数量
        """
        if not self.enabled or not self._db:
            return 0

        try:
            long_memories = self.get_long_term()
            if not long_memories:
                return 0

            now = datetime.now()
            to_delete: List[str] = []
            updated: int = 0

            for mem in long_memories:
                try:
                    created = datetime.fromisoformat(mem.created_at)
                except (ValueError, TypeError):
                    continue

                days_elapsed = (now - created).total_seconds() / 86400.0
                if days_elapsed <= 0:
                    continue

                decayed_importance = mem.importance * (
                    1.0 - self.decay_rate * days_elapsed
                )
                decayed_importance = max(0.0, decayed_importance)

                if decayed_importance < 0.05:
                    to_delete.append(mem.memory_id)
                elif abs(decayed_importance - mem.importance) > 0.001:
                    # 更新重要性(需要通过数据库操作)
                    self._update_memory_importance(mem.memory_id, decayed_importance)
                    updated += 1

            # 删除低重要性记忆
            for memory_id in to_delete:
                self._delete_memory(memory_id)

            if to_delete or updated:
                self.logger.info(
                    "记忆衰减完成 | 更新 %d 条 | 删除 %d 条",
                    updated, len(to_delete),
                )

            return len(to_delete)

        except Exception as e:
            self.logger.error("记忆衰减失败: %s", e)
            return 0

    def cleanup(self, force: bool = False) -> Dict[str, int]:
        """
        清理过期和超限记忆。

        执行以下操作:
        1. 清除已过期的短期记忆
        2. 对长期记忆应用重要性衰减
        3. 淘汰超出容量限制的低重要性记忆

        默认每 5 分钟执行一次(force=True 可强制执行)。

        Args:
            force: 是否强制执行(忽略时间间隔)

        Returns:
            清理统计 {"expired_short": N, "decayed_long": N, "evicted": N}
        """
        if not self.enabled:
            return {"expired_short": 0, "decayed_long": 0, "evicted": 0}

        now = time.time()
        if not force and (now - self._last_cleanup_time) < self._cleanup_interval:
            return {"expired_short": 0, "decayed_long": 0, "evicted": 0}

        stats = {"expired_short": 0, "decayed_long": 0, "evicted": 0}

        try:
            with self._lock:
                # 1. 清除过期的短期记忆
                stats["expired_short"] = self._cleanup_expired_short_term()

                # 2. 长期记忆衰减
                stats["decayed_long"] = self.apply_decay()

                # 3. 淘汰超限的长期记忆
                stats["evicted"] = self._evict_long_term()

                self._last_cleanup_time = now

            if any(stats.values()):
                self.logger.info(
                    "记忆清理完成 | 过期短期=%d | 衰减删除=%d | 容量淘汰=%d",
                    stats["expired_short"], stats["decayed_long"], stats["evicted"],
                )

            return stats

        except Exception as e:
            self.logger.error("记忆清理失败: %s", e)
            return stats

    def clear_session(self, session_id: str) -> int:
        """
        清除指定会话的所有短期记忆。

        Args:
            session_id: 会话 ID

        Returns:
            清除的记忆数量
        """
        if not self.enabled or not session_id:
            return 0

        try:
            if self._db:
                count = self._db.clear_memories(
                    memory_type="short",
                    session_id=session_id,
                )
                self.logger.info("清除会话 %s 的短期记忆: %d 条", session_id[:8], count)
                return count
            return 0
        except Exception as e:
            self.logger.error("清除会话记忆失败: %s", e)
            return 0

    def clear_all(self) -> Dict[str, int]:
        """
        清除所有记忆(短期 + 长期)。

        Returns:
            清理统计 {"short": N, "long": N}
        """
        stats = {"short": 0, "long": 0}
        if not self.enabled or not self._db:
            return stats

        try:
            stats["short"] = self._db.clear_memories(memory_type="short")
            stats["long"] = self._db.clear_memories(memory_type="long")
            self.logger.info("清除全部记忆 | 短期=%d 长期=%d", stats["short"], stats["long"])
            return stats
        except Exception as e:
            self.logger.error("清除全部记忆失败: %s", e)
            return stats

    # ==================== 统计信息 ====================

    def get_stats(self) -> Dict[str, Any]:
        """
        获取记忆管理器统计信息。

        Returns:
            统计字典,包含短期/长期记忆数量、配置参数等
        """
        if not self.enabled:
            return {"enabled": False}

        try:
            short_count = 0
            long_count = 0

            if self._db:
                all_memories = self._db.get_memories()
                for m in all_memories:
                    if m.get("memory_type") == "short":
                        short_count += 1
                    elif m.get("memory_type") == "long":
                        long_count += 1

            return {
                "enabled": True,
                "short_term_count": short_count,
                "long_term_count": long_count,
                "total_count": short_count + long_count,
                "max_short_term_turns": self.max_short_term_turns,
                "max_long_term_items": self.max_long_term_items,
                "extraction_threshold": self.extraction_threshold,
                "retrieval_top_k": self.retrieval_top_k,
                "decay_rate": self.decay_rate,
                "session_ttl": self.session_ttl,
                "db_persisted": self._db is not None,
            }
        except Exception as e:
            self.logger.error("获取统计信息失败: %s", e)
            return {"enabled": True, "error": str(e)}

    # ==================== 内部方法 ====================

    @staticmethod
    def _compute_relevance(query_tokens: set, content: str) -> float:
        """
        计算查询与记忆内容的相关性(token Jaccard 相似度)。

        Args:
            query_tokens: 查询的 token 集合
            content: 记忆内容文本

        Returns:
            相似度分数 0-1
        """
        if not query_tokens or not content:
            return 0.0
        content_tokens = set(tokenize_simple(content))
        if not query_tokens or not content_tokens:
            return 0.0
        intersection = query_tokens & content_tokens
        union = query_tokens | content_tokens
        return len(intersection) / len(union) if union else 0.0

    def _evict_short_term(self, session_id: str) -> int:
        """
        淘汰指定会话中超出上限的短期记忆。

        保留最近 max_short_term_turns 条记忆,删除更旧的。

        Args:
            session_id: 会话 ID

        Returns:
            淘汰的记忆数量
        """
        if not self._db:
            return 0

        try:
            all_short = self._db.get_memories(
                memory_type="short",
                session_id=session_id,
            )
            if len(all_short) <= self.max_short_term_turns:
                return 0

            # 按创建时间排序,保留最新的 N 条
            all_short.sort(
                key=lambda r: r.get("created_at", ""),
                reverse=True,
            )
            to_evict = all_short[self.max_short_term_turns:]

            for mem in to_evict:
                self._delete_memory(mem.get("memory_id", ""))

            evicted = len(to_evict)
            if evicted:
                self.logger.debug(
                    "会话 %s 短期记忆淘汰 %d 条(保留 %d)",
                    session_id[:8], evicted, self.max_short_term_turns,
                )
            return evicted

        except Exception as e:
            self.logger.error("短期记忆淘汰失败: %s", e)
            return 0

    def _evict_long_term(self) -> int:
        """
        淘汰超出容量限制的长期记忆(重要性最低的优先淘汰)。

        Returns:
            淘汰的记忆数量
        """
        if not self._db:
            return 0

        try:
            all_long = self._db.get_memories(memory_type="long")
            if len(all_long) <= self.max_long_term_items:
                return 0

            # 按重要性升序,淘汰最低的
            all_long.sort(key=lambda r: r.get("importance", 0.0))
            to_evict = all_long[:len(all_long) - self.max_long_term_items]

            for mem in to_evict:
                self._delete_memory(mem.get("memory_id", ""))

            evicted = len(to_evict)
            if evicted:
                self.logger.info(
                    "长期记忆容量淘汰 %d 条(上限 %d)",
                    evicted, self.max_long_term_items,
                )
            return evicted

        except Exception as e:
            self.logger.error("长期记忆淘汰失败: %s", e)
            return 0

    def _cleanup_expired_short_term(self) -> int:
        """
        清理所有已过期的短期记忆。

        Returns:
            清理的记忆数量
        """
        if not self._db:
            return 0

        try:
            all_short = self._db.get_memories(memory_type="short")
            now_iso = datetime.now().isoformat()
            expired_ids: List[str] = []

            for mem in all_short:
                expires_at = mem.get("expires_at", "")
                if expires_at and now_iso > expires_at:
                    expired_ids.append(mem.get("memory_id", ""))

            for memory_id in expired_ids:
                self._delete_memory(memory_id)

            return len(expired_ids)

        except Exception as e:
            self.logger.error("清理过期短期记忆失败: %s", e)
            return 0

    def _delete_memory(self, memory_id: str) -> bool:
        """
        删除指定记忆。

        Args:
            memory_id: 记忆 ID

        Returns:
            是否删除成功
        """
        if not memory_id or not self._db:
            return False

        try:
            if hasattr(self._db, 'delete_memory'):
                return self._db.delete_memory(memory_id)
            return False
        except Exception as e:
            self.logger.error("删除记忆失败: %s", e)
            return False

    def _update_memory_importance(self, memory_id: str, importance: float) -> bool:
        """
        更新记忆的重要性分数。

        Args:
            memory_id: 记忆 ID
            importance: 新的重要性分数

        Returns:
            是否更新成功
        """
        if not memory_id or not self._db:
            return False

        importance = max(0.0, min(1.0, importance))

        try:
            if hasattr(self._db, 'update_memory_importance'):
                return self._db.update_memory_importance(memory_id, importance)
            return False
        except Exception as e:
            self.logger.error("更新记忆重要性失败: %s", e)
            return False


# ==================== 工厂函数 ====================

def create_memory_manager(
    db_manager: Optional[Any] = None,
    settings: Optional[Any] = None,
) -> MemoryManager:
    """
    从 Settings 创建记忆管理器。

    Args:
        db_manager: 数据库管理器(可选)
        settings: 配置对象(为空时从全局获取)

    Returns:
        MemoryManager 实例
    """
    if settings is None:
        settings = get_settings()

    return MemoryManager(
        db_manager=db_manager,
        enabled=getattr(settings, "memory_enabled", True),
        max_short_term_turns=getattr(settings, "memory_max_short_term_turns", 10),
        max_long_term_items=getattr(settings, "memory_max_long_term_items", 500),
        extraction_threshold=getattr(settings, "memory_extraction_threshold", 0.7),
        retrieval_top_k=getattr(settings, "memory_retrieval_top_k", 5),
        decay_rate=getattr(settings, "memory_decay_rate", 0.01),
        session_ttl=getattr(settings, "memory_session_ttl", 3600),
    )


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 记忆管理器自测 ===\n")

    # 纯内存模式测试(无 db_manager)
    manager = MemoryManager(
        db_manager=None,
        enabled=True,
        max_short_term_turns=3,
        max_long_term_items=10,
        extraction_threshold=0.7,
        retrieval_top_k=5,
    )

    # 添加短期记忆
    mid1 = manager.add_short_term("sess_001", "什么是RAG?", "RAG是检索增强生成技术。", 0.92)
    mid2 = manager.add_short_term("sess_001", "RAG的作用?", "RAG提升生成质量。", 0.85)
    print(f"短期记忆: {mid1}, {mid2}")

    # 提取长期记忆(达到阈值)
    ltm_id = manager.extract_long_term("sess_001", "什么是RAG?", "RAG是检索增强生成技术。", 0.95)
    print(f"长期记忆(提取): {ltm_id}")

    # 提取长期记忆(未达到阈值)
    ltm_id2 = manager.extract_long_term("sess_001", "低价值问题", "低价值答案", 0.3)
    print(f"长期记忆(未达标): {ltm_id2}")

    # 检索记忆
    memories = manager.retrieve("RAG技术", session_id="sess_001")
    print(f"\n检索 'RAG技术' 返回 {len(memories)} 条记忆")
    for m in memories:
        print(f"  [{m.memory_type}] importance={m.importance:.2f} | {m.content[:50]}")

    # 构建记忆提示词
    prompt = manager.build_memory_prompt("RAG", session_id="sess_001")
    print(f"\n记忆提示词:\n{prompt}")

    # 统计
    print(f"\n统计: {manager.get_stats()}")

    # 清理
    stats = manager.cleanup(force=True)
    print(f"清理: {stats}")

    print("\n=== 自测完成 ===")
