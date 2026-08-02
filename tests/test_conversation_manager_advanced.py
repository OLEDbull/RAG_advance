# -*- coding: utf-8 -*-
"""
多轮对话上下文管理器高级单元测试
==================================
覆盖 ``rag_pipeline/retrieval/conversation_manager.py`` 的完整行为,包括:

- ``ConversationTurn`` 数据类:序列化(``to_dict``)、字段默认值
- 会话管理:创建(自动/自定义 ID)、关闭(含日志路径)、有效性校验
- 对话轮次管理:添加、自动创建会话、answer 截断
- 上下文获取:``get_context``(倒序提取)、``get_history``(limit 截断)
- 上下文提示词构建:``build_context_prompt``(多轮格式化、空历史降级)
- 会话过期清理:``cleanup_expired``(TTL 判定、批量移除)
- 会话淘汰:``_evict_if_needed``(超限淘汰最旧会话)
- 统计与导出:``get_stats``、``export_session``
- 并发安全:多线程并发添加不丢失数据

测试策略:
- 使用 ``time.time`` / ``monkeypatch`` 模拟时间流逝,测试过期与淘汰
- 直接操作内部 ``_last_active`` 字典模拟会话老化
- 覆盖空会话、单轮、多轮、超限等各种边界场景

运行: pytest tests/test_conversation_manager_advanced.py -v
"""

import time
import threading
from collections import deque

import pytest

from rag_pipeline.retrieval.conversation_manager import (
    ConversationManager,
    ConversationTurn,
)


# ==================== ConversationTurn 测试 ====================

class TestConversationTurn:
    """ConversationTurn 数据类的单元测试。"""

    def test_to_dict_contains_all_fields(self):
        """to_dict 应包含所有字段的完整序列化。"""
        turn = ConversationTurn(
            question="什么是RAG?",
            answer="RAG是检索增强生成。",
            confidence=0.95,
            rewritten_query="RAG 定义",
            metadata={"retrieval_count": 5, "latency_ms": 120},
        )
        d = turn.to_dict()
        assert d["question"] == "什么是RAG?"
        assert d["answer"] == "RAG是检索增强生成。"
        assert d["confidence"] == 0.95
        assert d["rewritten_query"] == "RAG 定义"
        assert d["metadata"]["retrieval_count"] == 5
        assert d["metadata"]["latency_ms"] == 120
        assert "timestamp" in d
        assert isinstance(d["timestamp"], float)

    def test_to_dict_default_values(self):
        """to_dict 应正确序列化默认值字段。"""
        turn = ConversationTurn(question="Q", answer="A")
        d = turn.to_dict()
        assert d["confidence"] == 0.0
        assert d["rewritten_query"] == ""
        assert d["metadata"] == {}

    def test_timestamp_auto_generated(self):
        """timestamp 应在创建时自动生成(接近当前时间)。"""
        before = time.time()
        turn = ConversationTurn(question="Q", answer="A")
        after = time.time()
        assert before <= turn.timestamp <= after


# ==================== 会话管理测试 ====================

class TestSessionManagement:
    """会话创建、关闭、有效性测试。"""

    def test_create_session_auto_id(self):
        """自动生成的会话 ID 应为 16 字符十六进制。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        assert isinstance(sid, str)
        assert len(sid) == 16
        assert all(c in "0123456789abcdef" for c in sid)

    def test_create_session_custom_id(self):
        """自定义会话 ID 应被使用。"""
        mgr = ConversationManager()
        sid = mgr.create_session("my-custom-session")
        assert sid == "my-custom-session"
        assert mgr.get_turn_count(sid) == 0

    def test_create_session_duplicate_id_no_overwrite(self):
        """重复创建同一 session_id 不应清除已有历史。"""
        mgr = ConversationManager()
        sid = mgr.create_session("dup-session")
        mgr.add_turn(sid, "Q1", "A1")
        # 再次创建同一 ID
        mgr.create_session("dup-session")
        assert mgr.get_turn_count(sid) == 1

    def test_close_session_with_turns(self):
        """关闭有对话的会话应返回清除的轮数。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        cleared = mgr.close_session(sid)
        assert cleared == 2
        assert mgr.get_turn_count(sid) == 0

    def test_close_session_empty(self):
        """关闭空会话应返回 0。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        cleared = mgr.close_session(sid)
        assert cleared == 0

    def test_close_nonexistent_session(self):
        """关闭不存在的会话应返回 0 且不报错。"""
        mgr = ConversationManager()
        cleared = mgr.close_session("nonexistent")
        assert cleared == 0

    def test_close_session_removes_from_last_active(self):
        """关闭会话应同时清除 _last_active 记录。"""
        mgr = ConversationManager()
        sid = mgr.create_session("to-close")
        assert "to-close" in mgr._last_active
        mgr.close_session("to-close")
        assert "to-close" not in mgr._last_active

    def test_is_valid_session_existing(self):
        """存在且未过期的会话应返回 True。"""
        mgr = ConversationManager(session_ttl=3600)
        sid = mgr.create_session("valid-session")
        assert mgr.is_valid_session(sid) is True

    def test_is_valid_session_nonexistent(self):
        """不存在的会话应返回 False。"""
        mgr = ConversationManager()
        assert mgr.is_valid_session("no-such-session") is False

    def test_is_valid_session_expired(self):
        """过期会话应返回 False。"""
        mgr = ConversationManager(session_ttl=3600)
        sid = mgr.create_session("expiring-session")
        # 模拟会话过期:将最后活跃时间回拨到 TTL 之前
        mgr._last_active[sid] = time.time() - 4000
        assert mgr.is_valid_session(sid) is False

    def test_is_valid_session_just_within_ttl(self):
        """刚好在 TTL 内的会话应返回 True。"""
        mgr = ConversationManager(session_ttl=3600)
        sid = mgr.create_session("borderline-session")
        mgr._last_active[sid] = time.time() - 3500
        assert mgr.is_valid_session(sid) is True


# ==================== 对话轮次管理测试 ====================

class TestTurnManagement:
    """对话轮次添加与获取测试。"""

    def test_add_turn_auto_creates_session(self):
        """向不存在的会话添加对话应自动创建会话。"""
        mgr = ConversationManager()
        mgr.add_turn("auto-created", "Q1", "A1", confidence=0.9)
        assert mgr.get_turn_count("auto-created") == 1
        assert mgr.is_valid_session("auto-created") is True

    def test_add_turn_truncates_long_answer(self):
        """超过 500 字的回答应被截断。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        long_answer = "x" * 800
        mgr.add_turn(sid, "Q", long_answer)
        history = mgr.get_history(sid)
        assert len(history[0]["answer"]) == 500

    def test_add_turn_empty_answer(self):
        """空回答应被存储为空字符串。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q", "")
        history = mgr.get_history(sid)
        assert history[0]["answer"] == ""

    def test_add_turn_with_metadata(self):
        """附加元数据应被正确存储。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(
            sid, "Q", "A",
            confidence=0.88,
            rewritten_query="改写查询",
            metadata={"top_k": 10},
        )
        history = mgr.get_history(sid)
        assert history[0]["confidence"] == 0.88
        assert history[0]["rewritten_query"] == "改写查询"
        assert history[0]["metadata"]["top_k"] == 10

    def test_add_turn_updates_last_active(self):
        """添加对话应更新最后活跃时间。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        old_active = mgr._last_active[sid]
        time.sleep(0.01)
        mgr.add_turn(sid, "Q", "A")
        assert mgr._last_active[sid] > old_active

    def test_max_turns_eviction(self):
        """超过 max_turns 时应自动淘汰最旧对话。"""
        mgr = ConversationManager(max_turns=3)
        sid = mgr.create_session()
        for i in range(5):
            mgr.add_turn(sid, f"Q{i}", f"A{i}")
        # deque maxlen=3 只保留最后 3 轮
        assert mgr.get_turn_count(sid) == 3
        history = mgr.get_history(sid)
        assert history[0]["question"] == "Q2"
        assert history[2]["question"] == "Q4"

    def test_get_context_empty_session(self):
        """不存在会话的 get_context 应返回空列表。"""
        mgr = ConversationManager()
        assert mgr.get_context("no-session") == []

    def test_get_context_returns_recent_questions_reversed(self):
        """get_context 应返回最近 N 轮的问题(倒序,最近在前)。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        mgr.add_turn(sid, "Q3", "A3")
        context = mgr.get_context(sid, max_items=2)
        # 最近的在前
        assert context == ["Q3", "Q2"]

    def test_get_context_max_items_exceeds_history(self):
        """max_items 超过历史长度时应返回全部(倒序)。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        context = mgr.get_context(sid, max_items=10)
        assert context == ["Q2", "Q1"]

    def test_get_context_default_max_items(self):
        """默认 max_items 应为 3。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        for i in range(5):
            mgr.add_turn(sid, f"Q{i}", f"A{i}")
        context = mgr.get_context(sid)
        assert len(context) == 3
        assert context == ["Q4", "Q3", "Q2"]

    def test_get_history_empty_session(self):
        """不存在会话的 get_history 应返回空列表。"""
        mgr = ConversationManager()
        assert mgr.get_history("no-session") == []

    def test_get_history_full(self):
        """get_history 无 limit 时应返回全部历史。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        history = mgr.get_history(sid)
        assert len(history) == 2
        assert history[0]["question"] == "Q1"
        assert history[1]["question"] == "Q2"

    def test_get_history_with_limit(self):
        """get_history 带 limit 时应返回最后 N 条。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        for i in range(5):
            mgr.add_turn(sid, f"Q{i}", f"A{i}")
        history = mgr.get_history(sid, limit=2)
        assert len(history) == 2
        assert history[0]["question"] == "Q3"
        assert history[1]["question"] == "Q4"

    def test_get_history_limit_zero_returns_all(self):
        """limit=0 应返回全部历史。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        for i in range(3):
            mgr.add_turn(sid, f"Q{i}", f"A{i}")
        history = mgr.get_history(sid, limit=0)
        assert len(history) == 3

    def test_get_turn_count_nonexistent(self):
        """不存在会话的轮数应为 0。"""
        mgr = ConversationManager()
        assert mgr.get_turn_count("no-session") == 0


# ==================== 上下文提示词构建测试 ====================

class TestBuildContextPrompt:
    """build_context_prompt 方法测试。"""

    def test_build_context_prompt_empty_session(self):
        """不存在会话应返回空字符串。"""
        mgr = ConversationManager()
        assert mgr.build_context_prompt("no-session") == ""

    def test_build_context_prompt_no_turns(self):
        """存在但无对话的会话应返回空字符串。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        assert mgr.build_context_prompt(sid) == ""

    def test_build_context_prompt_single_turn(self):
        """单轮对话应正确格式化。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "什么是RAG?", "RAG是检索增强生成。")
        prompt = mgr.build_context_prompt(sid)
        assert "以下是之前的对话历史:" in prompt
        assert "用户: 什么是RAG?" in prompt
        assert "助手: RAG是检索增强生成。" in prompt
        assert "请基于以上对话历史回答最新问题。" in prompt

    def test_build_context_prompt_multi_turn(self):
        """多轮对话应包含所有指定轮次。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        mgr.add_turn(sid, "Q3", "A3")
        prompt = mgr.build_context_prompt(sid, max_turns=2)
        # 只包含最近 2 轮
        assert "用户: Q2" in prompt
        assert "用户: Q3" in prompt
        assert "用户: Q1" not in prompt

    def test_build_context_prompt_answer_truncated(self):
        """上下文提示词中 answer 应截断到 200 字。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        long_answer = "y" * 300
        mgr.add_turn(sid, "Q", long_answer)
        prompt = mgr.build_context_prompt(sid)
        # answer 在提示词中截断到 200 字
        assert "y" * 200 in prompt
        assert "y" * 201 not in prompt

    def test_build_context_prompt_max_turns_exceeds_history(self):
        """max_turns 超过历史时应包含全部。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        mgr.add_turn(sid, "Q1", "A1")
        mgr.add_turn(sid, "Q2", "A2")
        prompt = mgr.build_context_prompt(sid, max_turns=10)
        assert "用户: Q1" in prompt
        assert "用户: Q2" in prompt


# ==================== 过期清理测试 ====================

class TestCleanupExpired:
    """cleanup_expired 方法测试。"""

    def test_cleanup_expired_no_sessions(self):
        """无会话时应返回 0。"""
        mgr = ConversationManager()
        assert mgr.cleanup_expired() == 0

    def test_cleanup_expired_all_fresh(self):
        """全部未过期的会话不应被清理。"""
        mgr = ConversationManager(session_ttl=3600)
        sid1 = mgr.create_session("s1")
        sid2 = mgr.create_session("s2")
        cleared = mgr.cleanup_expired()
        assert cleared == 0
        assert mgr.is_valid_session(sid1)
        assert mgr.is_valid_session(sid2)

    def test_cleanup_expired_removes_expired(self):
        """过期会话应被清理。"""
        mgr = ConversationManager(session_ttl=3600)
        mgr.create_session("fresh")
        mgr.create_session("old")
        # 模拟 old 会话过期
        mgr._last_active["old"] = time.time() - 4000
        cleared = mgr.cleanup_expired()
        assert cleared == 1
        assert "old" not in mgr._sessions
        assert "old" not in mgr._last_active
        assert "fresh" in mgr._sessions

    def test_cleanup_expired_multiple(self):
        """应一次清理多个过期会话。"""
        mgr = ConversationManager(session_ttl=3600)
        mgr.create_session("fresh")
        for i in range(5):
            mgr.create_session(f"old-{i}")
            mgr._last_active[f"old-{i}"] = time.time() - 5000
        cleared = mgr.cleanup_expired()
        assert cleared == 5
        assert "fresh" in mgr._sessions

    def test_cleanup_expired_boundary(self):
        """刚好超过 TTL 的会话应被清理。"""
        mgr = ConversationManager(session_ttl=100)
        sid = mgr.create_session("boundary")
        mgr._last_active[sid] = time.time() - 101
        cleared = mgr.cleanup_expired()
        assert cleared == 1

    def test_cleanup_expired_just_within_ttl(self):
        """刚好在 TTL 内的会话不应被清理。"""
        mgr = ConversationManager(session_ttl=100)
        sid = mgr.create_session("within")
        mgr._last_active[sid] = time.time() - 99
        cleared = mgr.cleanup_expired()
        assert cleared == 0
        assert sid in mgr._sessions


# ==================== 会话淘汰测试 ====================

class TestSessionEviction:
    """_evict_if_needed 超限淘汰测试。"""

    def test_evict_on_create_exceeds_max_sessions(self):
        """创建会话超过 max_sessions 时应淘汰最旧的。"""
        mgr = ConversationManager(max_sessions=3)
        s1 = mgr.create_session("s1")
        s2 = mgr.create_session("s2")
        s3 = mgr.create_session("s3")
        # 人为设置时间差异,确保 s1 最旧
        mgr._last_active["s1"] = 100.0
        mgr._last_active["s2"] = 200.0
        mgr._last_active["s3"] = 300.0
        # 创建第 4 个会话,应淘汰 s1
        mgr.create_session("s4")
        assert "s1" not in mgr._sessions
        assert "s2" in mgr._sessions
        assert "s3" in mgr._sessions
        assert "s4" in mgr._sessions

    def test_evict_on_add_turn_exceeds_max_sessions(self):
        """add_turn 触发淘汰时应移除最旧会话。"""
        mgr = ConversationManager(max_sessions=2)
        mgr.create_session("s1")
        mgr.create_session("s2")
        mgr._last_active["s1"] = 100.0
        mgr._last_active["s2"] = 200.0
        # 向不存在的会话添加对话,触发淘汰
        mgr.add_turn("s3", "Q", "A")
        assert "s1" not in mgr._sessions
        assert "s2" in mgr._sessions
        assert "s3" in mgr._sessions

    def test_no_eviction_within_limit(self):
        """会话数在限制内时不应淘汰。"""
        mgr = ConversationManager(max_sessions=5)
        for i in range(5):
            mgr.create_session(f"session-{i}")
        assert len(mgr._sessions) == 5
        for i in range(5):
            assert f"session-{i}" in mgr._sessions


# ==================== 统计与导出测试 ====================

class TestStatsAndExport:
    """get_stats 和 export_session 测试。"""

    def test_get_stats_initial(self):
        """初始状态的统计应为全零。"""
        mgr = ConversationManager(max_turns=5, max_sessions=100, session_ttl=3600)
        stats = mgr.get_stats()
        assert stats["active_sessions"] == 0
        assert stats["total_sessions_created"] == 0
        assert stats["total_turns_recorded"] == 0
        assert stats["current_turns_in_memory"] == 0
        assert stats["max_turns_per_session"] == 5
        assert stats["max_sessions"] == 100
        assert stats["session_ttl_seconds"] == 3600

    def test_get_stats_after_activity(self):
        """添加对话后统计应正确反映。"""
        mgr = ConversationManager()
        s1 = mgr.create_session("stats-session-1")
        s2 = mgr.create_session("stats-session-2")
        mgr.add_turn(s1, "Q1", "A1")
        mgr.add_turn(s1, "Q2", "A2")
        mgr.add_turn(s2, "Q3", "A3")
        stats = mgr.get_stats()
        assert stats["active_sessions"] == 2
        assert stats["total_sessions_created"] == 2
        assert stats["total_turns_recorded"] == 3
        assert stats["current_turns_in_memory"] == 3

    def test_get_stats_after_close(self):
        """关闭会话后 active_sessions 应减少,但 total_sessions_created 不变。"""
        mgr = ConversationManager()
        s1 = mgr.create_session("close-stats-session")
        mgr.add_turn(s1, "Q", "A")
        mgr.close_session(s1)
        stats = mgr.get_stats()
        assert stats["active_sessions"] == 0
        assert stats["total_sessions_created"] == 1
        assert stats["total_turns_recorded"] == 1
        assert stats["current_turns_in_memory"] == 0

    def test_export_session_existing(self):
        """导出存在的会话应返回完整数据。"""
        mgr = ConversationManager()
        sid = mgr.create_session("export-test")
        mgr.add_turn(sid, "Q1", "A1", confidence=0.9)
        mgr.add_turn(sid, "Q2", "A2")
        exported = mgr.export_session(sid)
        assert exported is not None
        assert exported["session_id"] == "export-test"
        assert exported["turn_count"] == 2
        assert len(exported["turns"]) == 2
        assert exported["turns"][0]["question"] == "Q1"
        assert exported["turns"][1]["question"] == "Q2"
        assert "created_at" in exported

    def test_export_session_nonexistent(self):
        """导出不存在的会话应返回 None。"""
        mgr = ConversationManager()
        assert mgr.export_session("no-such-session") is None

    def test_export_session_empty(self):
        """导出空会话应返回 turn_count=0。"""
        mgr = ConversationManager()
        sid = mgr.create_session()
        exported = mgr.export_session(sid)
        assert exported is not None
        assert exported["turn_count"] == 0
        assert exported["turns"] == []


# ==================== 多轮对话集成测试 ====================

class TestMultiTurnConversation:
    """多轮对话完整流程集成测试。"""

    def test_full_conversation_flow(self):
        """完整多轮对话流程:创建→多轮添加→获取上下文→构建提示词→导出→关闭。"""
        mgr = ConversationManager(max_turns=10)
        sid = mgr.create_session("integration-session")

        # 添加多轮对话
        conversations = [
            ("什么是RAG?", "RAG是检索增强生成技术。", 0.95),
            ("它的主要组件有哪些?", "主要包括检索器、生成器和重排器。", 0.90),
            ("如何评估RAG效果?", "可以使用忠实度、相关性等指标。", 0.85),
        ]
        for q, a, conf in conversations:
            mgr.add_turn(sid, q, a, confidence=conf)

        # 验证轮数
        assert mgr.get_turn_count(sid) == 3

        # 验证上下文(最近2轮,倒序)
        context = mgr.get_context(sid, max_items=2)
        assert context == ["如何评估RAG效果?", "它的主要组件有哪些?"]

        # 验证完整历史
        history = mgr.get_history(sid)
        assert len(history) == 3
        assert history[0]["question"] == "什么是RAG?"
        assert history[2]["question"] == "如何评估RAG效果?"
        assert history[0]["confidence"] == 0.95

        # 验证上下文提示词
        prompt = mgr.build_context_prompt(sid, max_turns=2)
        assert "它的主要组件有哪些?" in prompt
        assert "如何评估RAG效果?" in prompt

        # 验证导出
        exported = mgr.export_session(sid)
        assert exported["turn_count"] == 3

        # 关闭
        cleared = mgr.close_session(sid)
        assert cleared == 3
        assert mgr.get_turn_count(sid) == 0

    def test_context_window_sliding(self):
        """上下文窗口应滑动保留最近 N 轮。"""
        mgr = ConversationManager(max_turns=3)
        sid = mgr.create_session()
        for i in range(6):
            mgr.add_turn(sid, f"Question-{i}", f"Answer-{i}")

        # 只保留最近 3 轮
        assert mgr.get_turn_count(sid) == 3
        history = mgr.get_history(sid)
        assert history[0]["question"] == "Question-3"
        assert history[2]["question"] == "Question-5"

        # 上下文也只从保留的轮次中提取
        context = mgr.get_context(sid, max_items=5)
        assert context == ["Question-5", "Question-4", "Question-3"]


# ==================== 并发安全测试 ====================

class TestThreadSafety:
    """线程安全测试。"""

    def test_concurrent_add_turns(self):
        """多线程并发添加对话不应丢失数据。"""
        mgr = ConversationManager(max_turns=100, max_sessions=100)
        sid = mgr.create_session("concurrent-session")
        num_threads = 10
        turns_per_thread = 5

        def _add_turns():
            for i in range(turns_per_thread):
                mgr.add_turn(sid, f"Q{i}", f"A{i}")

        threads = [threading.Thread(target=_add_turns) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert mgr.get_turn_count(sid) == num_threads * turns_per_thread
        stats = mgr.get_stats()
        assert stats["total_turns_recorded"] == num_threads * turns_per_thread

    def test_concurrent_create_sessions(self):
        """多线程并发创建会话不应超出 max_sessions 限制。"""
        mgr = ConversationManager(max_sessions=50)
        num_threads = 10
        sessions_per_thread = 3
        counter = [0]
        counter_lock = threading.Lock()

        def _create_sessions():
            for i in range(sessions_per_thread):
                # 使用线程安全的计数器生成唯一 session_id
                with counter_lock:
                    idx = counter[0]
                    counter[0] += 1
                mgr.create_session(f"thread-session-{idx}")

        threads = [threading.Thread(target=_create_sessions) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        stats = mgr.get_stats()
        assert stats["total_sessions_created"] == num_threads * sessions_per_thread
        assert stats["active_sessions"] == num_threads * sessions_per_thread


# ==================== 会话 ID 生成测试 ====================

class TestSessionIdGeneration:
    """_generate_session_id 静态方法测试。"""

    def test_generate_session_id_uniqueness(self):
        """不同时间点生成的会话 ID 应不同(同一线程内快速调用可能重复)。"""
        ids = set()
        for i in range(10):
            sid = ConversationManager._generate_session_id()
            ids.add(sid)
            # 确保 time.time() 返回不同值(Windows 时间分辨率约 15ms)
            time.sleep(0.02)
        # 加上延时后至少应有多个不同 ID
        assert len(ids) >= 5

    def test_generate_session_id_format(self):
        """会话 ID 应为 16 字符十六进制。"""
        sid = ConversationManager._generate_session_id()
        assert len(sid) == 16
        assert all(c in "0123456789abcdef" for c in sid)
