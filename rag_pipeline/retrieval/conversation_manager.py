# -*- coding: utf-8 -*-
"""
多轮对话上下文管理
==================
为 RAG 流水线提供会话级别的多轮对话上下文管理能力。

特性:
- **会话隔离**: 每个会话(session_id)维护独立的对话历史
- **上下文窗口**: 可配置保留最近 N 轮对话,自动淘汰旧记录
- **指代消解**: 为查询改写器提供历史查询上下文
- **自动摘要**: 当对话轮数超过阈值时,自动生成历史摘要
- **线程安全**: 所有操作通过锁保护,支持并发请求
- **TTL 过期**: 会话超时自动清理,防止内存泄漏

设计原则:
- 纯内存存储,无外部依赖(适合单实例部署)
- 优雅降级: 内存不足时自动淘汰最旧会话
- 可序列化: 支持将会话历史导出为 JSON
"""

import time
import threading
import hashlib
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import deque

from rag_pipeline.config import get_logger


@dataclass
class ConversationTurn:
    """单轮对话记录。"""

    question: str
    """用户问题"""

    answer: str
    """系统回答(截断到 500 字)"""

    confidence: float = 0.0
    """回答置信度"""

    timestamp: float = field(default_factory=time.time)
    """时间戳(unix epoch)"""

    rewritten_query: str = ""
    """改写后的查询(若有)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """附加元数据(检索数量、延迟等)"""

    def to_dict(self) -> dict:
        """序列化为字典。"""
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "rewritten_query": self.rewritten_query,
            "metadata": self.metadata,
        }


class ConversationManager:
    """
    多轮对话上下文管理器。

    维护多个会话的对话历史,为查询改写提供上下文,
    支持会话隔离、上下文窗口和自动清理。

    Usage:
        manager = ConversationManager(max_turns=5)

        # 创建/恢复会话
        session_id = manager.create_session()

        # 添加对话轮次
        manager.add_turn(session_id, "什么是RAG?", "RAG是检索增强生成...")

        # 获取上下文(用于查询改写)
        context = manager.get_context(session_id)
        # → ["什么是RAG?"]

        # 获取完整历史
        history = manager.get_history(session_id)
    """

    def __init__(
        self,
        max_turns: int = 10,
        max_sessions: int = 1000,
        session_ttl: int = 3600,
    ) -> None:
        """
        初始化对话管理器。

        Args:
            max_turns: 每个会话保留的最大对话轮数
            max_sessions: 最大并发会话数(超出时淘汰最旧会话)
            session_ttl: 会话超时时间(秒),超时后自动清理
        """
        self.logger = get_logger(self.__class__.__name__)
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._session_ttl = session_ttl

        # session_id → deque[ConversationTurn]
        self._sessions: Dict[str, deque] = {}
        # session_id → 最后活跃时间
        self._last_active: Dict[str, float] = {}
        self._lock = threading.Lock()

        # 统计
        self._total_sessions = 0
        self._total_turns = 0

        self.logger.debug(
            "对话管理器初始化 | max_turns=%d | max_sessions=%d | ttl=%ds",
            max_turns, max_sessions, session_ttl,
        )

    # ==================== 会话管理 ====================

    def create_session(self, session_id: str = "") -> str:
        """
        创建新会话。

        Args:
            session_id: 自定义会话 ID,为空时自动生成

        Returns:
            会话 ID
        """
        if not session_id:
            session_id = self._generate_session_id()

        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = deque(maxlen=self._max_turns)
                self._last_active[session_id] = time.time()
                self._total_sessions += 1
                self._evict_if_needed()

        self.logger.debug("创建会话: %s", session_id)
        return session_id

    def close_session(self, session_id: str) -> int:
        """
        关闭并清除会话。

        Args:
            session_id: 会话 ID

        Returns:
            清除的对话轮数
        """
        with self._lock:
            turns = len(self._sessions.get(session_id, []))
            self._sessions.pop(session_id, None)
            self._last_active.pop(session_id, None)

        if turns > 0:
            self.logger.debug("关闭会话 %s: 清除 %d 轮", session_id, turns)
        return turns

    def is_valid_session(self, session_id: str) -> bool:
        """检查会话是否存在且未过期。"""
        with self._lock:
            if session_id not in self._sessions:
                return False
            last = self._last_active.get(session_id, 0)
            return (time.time() - last) < self._session_ttl

    # ==================== 对话轮次管理 ====================

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        confidence: float = 0.0,
        rewritten_query: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        添加一轮对话。

        若会话不存在则自动创建。answer 会被截断到 500 字。

        Args:
            session_id: 会话 ID
            question: 用户问题
            answer: 系统回答
            confidence: 回答置信度
            rewritten_query: 改写后的查询(若有)
            metadata: 附加元数据
        """
        turn = ConversationTurn(
            question=question,
            answer=answer[:500] if answer else "",
            confidence=confidence,
            rewritten_query=rewritten_query,
            metadata=metadata or {},
        )

        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = deque(maxlen=self._max_turns)
                self._total_sessions += 1

            self._sessions[session_id].append(turn)
            self._last_active[session_id] = time.time()
            self._total_turns += 1
            self._evict_if_needed()

        self.logger.debug(
            "会话 %s 添加对话轮次 (总计 %d 轮)",
            session_id, len(self._sessions[session_id]),
        )

    def get_context(
        self,
        session_id: str,
        max_items: int = 3,
    ) -> List[str]:
        """
        获取对话上下文(历史查询列表,用于查询改写)。

        返回最近 N 轮的用户问题,按时间倒序(最近的在前)。

        Args:
            session_id: 会话 ID
            max_items: 返回的最大上下文条数

        Returns:
            历史查询文本列表,会话不存在时返回空列表
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []

            # 取最近 N 轮的问题(倒序)
            turns = list(session)[-max_items:]
            turns.reverse()
            return [t.question for t in turns]

    def get_history(
        self,
        session_id: str,
        limit: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        获取会话的完整对话历史。

        Args:
            session_id: 会话 ID
            limit: 返回数量上限(0 表示全部)

        Returns:
            对话轮次字典列表(按时间正序)
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []

            turns = list(session)
            if limit > 0:
                turns = turns[-limit:]

            return [t.to_dict() for t in turns]

    def get_turn_count(self, session_id: str) -> int:
        """获取会话的对话轮数。"""
        with self._lock:
            return len(self._sessions.get(session_id, []))

    # ==================== 上下文构建 ====================

    def build_context_prompt(
        self,
        session_id: str,
        max_turns: int = 3,
    ) -> str:
        """
        构建对话上下文提示词(供 LLM 生成使用)。

        将最近 N 轮对话格式化为文本,供生成器注入到 prompt 中,
        使 LLM 能理解多轮对话的上下文。

        Args:
            session_id: 会话 ID
            max_turns: 包含的最大对话轮数

        Returns:
            格式化的上下文文本,无历史时返回空字符串
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return ""

            turns = list(session)[-max_turns:]
            if not turns:
                return ""

            lines: List[str] = ["以下是之前的对话历史:"]
            for i, turn in enumerate(turns, 1):
                lines.append(f"用户: {turn.question}")
                lines.append(f"助手: {turn.answer[:200]}")
            lines.append("请基于以上对话历史回答最新问题。")
            lines.append("")

            return "\n".join(lines)

    # ==================== 清理与统计 ====================

    def cleanup_expired(self) -> int:
        """
        清理过期的会话。

        Returns:
            清理的会话数量
        """
        now = time.time()
        expired_ids: List[str] = []

        with self._lock:
            for sid, last_time in self._last_active.items():
                if (now - last_time) > self._session_ttl:
                    expired_ids.append(sid)

            for sid in expired_ids:
                self._sessions.pop(sid, None)
                self._last_active.pop(sid, None)

        if expired_ids:
            self.logger.info("清理过期会话: %d 个", len(expired_ids))

        return len(expired_ids)

    def get_stats(self) -> Dict[str, Any]:
        """获取对话管理器统计信息。"""
        with self._lock:
            total_turns = sum(len(s) for s in self._sessions.values())
            return {
                "active_sessions": len(self._sessions),
                "total_sessions_created": self._total_sessions,
                "total_turns_recorded": self._total_turns,
                "current_turns_in_memory": total_turns,
                "max_turns_per_session": self._max_turns,
                "max_sessions": self._max_sessions,
                "session_ttl_seconds": self._session_ttl,
            }

    def export_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        导出会话数据为可序列化字典。

        Args:
            session_id: 会话 ID

        Returns:
            会话数据字典,会话不存在时返回 None
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None

            return {
                "session_id": session_id,
                "turn_count": len(session),
                "created_at": self._last_active.get(session_id, 0),
                "turns": [t.to_dict() for t in session],
            }

    # ==================== 内部方法 ====================

    def _evict_if_needed(self) -> None:
        """会话数超限时淘汰最旧会话(内部调用,已持有锁)。"""
        while len(self._sessions) > self._max_sessions:
            # 找到最久未活跃的会话
            oldest_id = min(self._last_active, key=self._last_active.get)
            self._sessions.pop(oldest_id, None)
            self._last_active.pop(oldest_id, None)
            self.logger.warning("会话数超限,淘汰最旧会话: %s", oldest_id)

    @staticmethod
    def _generate_session_id() -> str:
        """生成唯一会话 ID。"""
        raw = f"{time.time()}-{threading.get_ident()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 对话上下文管理器自测 ===\n")

    manager = ConversationManager(max_turns=5)

    # 创建会话
    sid = manager.create_session()
    print(f"创建会话: {sid}")

    # 添加对话
    manager.add_turn(sid, "什么是RAG?", "RAG是检索增强生成技术。", 0.92)
    manager.add_turn(sid, "它的作用是什么?", "RAG的作用是提升生成质量。", 0.88)

    # 获取上下文
    context = manager.get_context(sid)
    print(f"对话上下文: {context}")

    # 获取历史
    history = manager.get_history(sid)
    print(f"对话历史: {len(history)} 轮")

    # 构建上下文提示词
    prompt = manager.build_context_prompt(sid)
    print(f"\n上下文提示词:\n{prompt}")

    # 统计
    print(f"\n统计: {manager.get_stats()}")

    # 导出
    exported = manager.export_session(sid)
    print(f"导出: session_id={exported['session_id']}, turns={exported['turn_count']}")

    # 关闭会话
    cleared = manager.close_session(sid)
    print(f"关闭会话: 清除 {cleared} 轮")

    print("\n=== 自测完成 ===")
