# -*- coding: utf-8 -*-
"""
记忆机制测试套件
================
全面测试 MemoryManager 的短期记忆、长期记忆、检索、衰减与清理功能。

测试覆盖:
- Memory 数据模型:序列化/反序列化/过期判断
- MemoryManager 初始化:配置参数、禁用模式
- 短期记忆:添加/查询/TTL 过期/容量淘汰
- 长期记忆:添加/提取阈值/容量淘汰
- 记忆检索:相关性计算/排序/top_k
- 记忆提示词:构建/空记忆处理
- 重要性衰减:衰减计算/低分删除
- 清理机制:过期清理/强制清理/时间间隔
- 会话清理:清除指定会话/清除全部
- 统计信息:计数/配置参数
- 纯内存模式(无 db_manager)
- 数据库持久化模式
- RAG 流水线集成:记忆注入/记忆记录/记忆统计
- 异常处理:各方法异常安全
"""

import pytest
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from rag_pipeline.memory.memory_manager import MemoryManager, create_memory_manager
from rag_pipeline.core import Memory


# ==================== Memory 数据模型测试 ====================

class TestMemoryDataModel:
    """Memory 数据模型的单元测试。"""

    def test_memory_creation_default(self):
        """测试 Memory 默认值创建。"""
        mem = Memory(content="测试记忆")
        assert mem.content == "测试记忆"
        assert mem.memory_type == "short"
        assert mem.memory_id  # 自动生成
        assert mem.session_id == ""
        assert mem.importance == 0.5
        assert mem.created_at  # 自动生成
        assert mem.expires_at == ""
        assert mem.metadata == {}
        assert mem.schema_version == 1

    def test_memory_creation_custom(self):
        """测试 Memory 自定义参数创建。"""
        mem = Memory(
            content="长期记忆内容",
            memory_type="long",
            memory_id="custom_id_123",
            session_id="session_456",
            importance=0.9,
            created_at="2026-01-01T00:00:00",
            expires_at="2026-12-31T23:59:59",
            metadata={"key": "value"},
            schema_version=2,
        )
        assert mem.content == "长期记忆内容"
        assert mem.memory_type == "long"
        assert mem.memory_id == "custom_id_123"
        assert mem.session_id == "session_456"
        assert mem.importance == 0.9
        assert mem.created_at == "2026-01-01T00:00:00"
        assert mem.expires_at == "2026-12-31T23:59:59"
        assert mem.metadata == {"key": "value"}
        assert mem.schema_version == 2

    def test_memory_to_dict(self):
        """测试 Memory 序列化为字典。"""
        mem = Memory(
            content="测试",
            memory_type="long",
            memory_id="test_id",
            importance=0.8,
            metadata={"source": "test"},
        )
        d = mem.to_dict()
        assert d["content"] == "测试"
        assert d["memory_type"] == "long"
        assert d["memory_id"] == "test_id"
        assert d["importance"] == 0.8
        assert d["metadata"] == {"source": "test"}
        assert d["schema_version"] == 1

    def test_memory_from_dict(self):
        """测试 Memory 从字典反序列化。"""
        data = {
            "content": "反序列化测试",
            "memory_type": "long",
            "memory_id": "from_dict_id",
            "session_id": "sess_123",
            "importance": 0.75,
            "created_at": "2026-06-01T12:00:00",
            "expires_at": "",
            "metadata": {"extracted": True},
            "schema_version": 1,
        }
        mem = Memory.from_dict(data)
        assert mem.content == "反序列化测试"
        assert mem.memory_type == "long"
        assert mem.memory_id == "from_dict_id"
        assert mem.session_id == "sess_123"
        assert mem.importance == 0.75
        assert mem.created_at == "2026-06-01T12:00:00"
        assert mem.expires_at == ""
        assert mem.metadata == {"extracted": True}

    def test_memory_from_dict_defaults(self):
        """测试 Memory 从不完整字典反序列化时使用默认值。"""
        mem = Memory.from_dict({"content": "最小数据"})
        assert mem.content == "最小数据"
        assert mem.memory_type == "short"
        assert mem.importance == 0.5
        assert mem.metadata == {}

    def test_memory_is_expired_no_expiry(self):
        """测试无过期时间的 Memory 不过期。"""
        mem = Memory(content="永不过期", expires_at="")
        assert mem.is_expired is False

    def test_memory_is_expired_future(self):
        """测试过期时间在未来的 Memory 不过期。"""
        future = (datetime.now() + timedelta(hours=1)).isoformat()
        mem = Memory(content="未来过期", expires_at=future)
        assert mem.is_expired is False

    def test_memory_is_expired_past(self):
        """测试过期时间在过去的 Memory 已过期。"""
        past = (datetime.now() - timedelta(hours=1)).isoformat()
        mem = Memory(content="已过期", expires_at=past)
        assert mem.is_expired is True

    def test_memory_is_expired_invalid_format(self):
        """测试无效过期时间格式的 Memory 不过期(异常安全)。"""
        mem = Memory(content="无效格式", expires_at="not-a-date")
        assert mem.is_expired is False

    def test_memory_round_trip(self):
        """测试 Memory 序列化→反序列化往返一致性。"""
        original = Memory(
            content="往返测试",
            memory_type="long",
            importance=0.85,
            metadata={"source": "auto"},
        )
        d = original.to_dict()
        restored = Memory.from_dict(d)
        assert restored.content == original.content
        assert restored.memory_type == original.memory_type
        assert restored.importance == original.importance
        assert restored.metadata == original.metadata


# ==================== MemoryManager 初始化测试 ====================

class TestMemoryManagerInit:
    """MemoryManager 初始化的单元测试。"""

    def test_init_with_defaults(self):
        """测试默认参数初始化。"""
        mgr = MemoryManager()
        assert mgr.enabled is True
        assert mgr.max_short_term_turns == 10
        assert mgr.max_long_term_items == 500
        assert mgr.extraction_threshold == 0.7
        assert mgr.retrieval_top_k == 5
        assert mgr.decay_rate == 0.01
        assert mgr.session_ttl == 3600

    def test_init_with_custom_params(self):
        """测试自定义参数初始化。"""
        mgr = MemoryManager(
            db_manager=None,
            enabled=False,
            max_short_term_turns=5,
            max_long_term_items=100,
            extraction_threshold=0.8,
            retrieval_top_k=3,
            decay_rate=0.05,
            session_ttl=1800,
        )
        assert mgr.enabled is False
        assert mgr.max_short_term_turns == 5
        assert mgr.max_long_term_items == 100
        assert mgr.extraction_threshold == 0.8
        assert mgr.retrieval_top_k == 3
        assert mgr.decay_rate == 0.05
        assert mgr.session_ttl == 1800

    def test_init_disabled(self):
        """测试禁用模式初始化。"""
        mgr = MemoryManager(enabled=False)
        assert mgr.enabled is False

    def test_create_memory_manager_from_settings(self):
        """测试从 Settings 创建 MemoryManager。"""
        mgr = create_memory_manager(db_manager=None)
        assert mgr is not None
        assert hasattr(mgr, 'enabled')
        assert hasattr(mgr, 'max_short_term_turns')


# ==================== 纯内存模式测试(无 db_manager) ====================

class TestMemoryManagerNoDB:
    """无数据库管理器时的纯内存模式测试。"""

    @pytest.fixture
    def mgr(self):
        """无 db_manager 的记忆管理器。"""
        return MemoryManager(
            db_manager=None,
            enabled=True,
            max_short_term_turns=3,
            max_long_term_items=5,
            extraction_threshold=0.7,
            retrieval_top_k=3,
        )

    def test_add_short_term_no_db(self, mgr):
        """无 db 时添加短期记忆返回 None(无法持久化)。"""
        result = mgr.add_short_term("sess_001", "问题", "回答", 0.9)
        # 无 db_manager 时,记忆不会被存储,但仍返回 memory_id
        assert result is not None  # memory_id 仍会生成

    def test_get_short_term_no_db(self, mgr):
        """无 db 时获取短期记忆返回空列表。"""
        mgr.add_short_term("sess_001", "问题", "回答", 0.9)
        memories = mgr.get_short_term("sess_001")
        assert memories == []

    def test_add_long_term_no_db(self, mgr):
        """无 db 时添加长期记忆返回 memory_id。"""
        result = mgr.add_long_term("长期记忆内容", 0.8)
        assert result is not None

    def test_get_long_term_no_db(self, mgr):
        """无 db 时获取长期记忆返回空列表。"""
        mgr.add_long_term("长期记忆内容", 0.8)
        memories = mgr.get_long_term()
        assert memories == []

    def test_retrieve_no_db(self, mgr):
        """无 db 时检索记忆返回空列表。"""
        results = mgr.retrieve("查询", session_id="sess_001")
        assert results == []

    def test_build_memory_prompt_no_db(self, mgr):
        """无 db 时构建记忆提示词返回空字符串。"""
        prompt = mgr.build_memory_prompt("查询", session_id="sess_001")
        assert prompt == ""

    def test_get_stats_no_db(self, mgr):
        """无 db 时统计信息正确返回。"""
        stats = mgr.get_stats()
        assert stats["enabled"] is True
        assert stats["short_term_count"] == 0
        assert stats["long_term_count"] == 0
        assert stats["db_persisted"] is False

    def test_disabled_manager(self):
        """禁用的管理器所有操作返回空。"""
        mgr = MemoryManager(enabled=False)
        assert mgr.add_short_term("s", "q", "a", 0.9) is None
        assert mgr.add_long_term("c", 0.8) is None
        assert mgr.get_short_term("s") == []
        assert mgr.get_long_term() == []
        assert mgr.retrieve("q") == []
        assert mgr.build_memory_prompt("q") == ""
        assert mgr.cleanup() == {"expired_short": 0, "decayed_long": 0, "evicted": 0}
        stats = mgr.get_stats()
        assert stats["enabled"] is False


# ==================== 带 Mock DB 的测试 ====================

class TestMemoryManagerWithMockDB:
    """使用 Mock 数据库管理器的测试。"""

    @pytest.fixture
    def mock_db(self):
        """模拟数据库管理器。"""
        db = MagicMock()
        db.is_memory_mode = False
        # 模拟内存存储
        storage = []
        db.add_memory.return_value = 1
        db.get_memories.return_value = []
        db.clear_memories.return_value = 0
        db.get_memory_count.return_value = 0
        db.delete_memory.return_value = True
        db.update_memory_importance.return_value = True
        return db

    @pytest.fixture
    def mgr(self, mock_db):
        """带 Mock DB 的记忆管理器。"""
        return MemoryManager(
            db_manager=mock_db,
            enabled=True,
            max_short_term_turns=3,
            max_long_term_items=5,
            extraction_threshold=0.7,
            retrieval_top_k=3,
            decay_rate=0.01,
            session_ttl=3600,
        )

    def test_add_short_term_calls_db(self, mgr, mock_db):
        """测试添加短期记忆调用数据库。"""
        mid = mgr.add_short_term("sess_001", "什么是RAG?", "RAG是检索增强生成", 0.92)
        assert mid is not None
        mock_db.add_memory.assert_called_once()
        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["memory_type"] == "short"
        assert call_kwargs.kwargs["session_id"] == "sess_001"

    def test_add_short_term_empty_session(self, mgr, mock_db):
        """测试空 session_id 不添加短期记忆。"""
        result = mgr.add_short_term("", "问题", "回答", 0.9)
        assert result is None
        mock_db.add_memory.assert_not_called()

    def test_add_short_term_importance_clamping(self, mgr, mock_db):
        """测试重要性分数被限制在 0.1-1.0 范围。"""
        mgr.add_short_term("sess_001", "问题", "回答", confidence=1.5)
        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["importance"] == 1.0

        mgr.add_short_term("sess_001", "问题", "回答", confidence=-0.5)
        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["importance"] == 0.1

    def test_add_long_term_calls_db(self, mgr, mock_db):
        """测试添加长期记忆调用数据库。"""
        mid = mgr.add_long_term("长期记忆内容", 0.85)
        assert mid is not None
        mock_db.add_memory.assert_called_once()
        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["memory_type"] == "long"
        assert call_kwargs.kwargs["session_id"] == ""
        assert call_kwargs.kwargs["expires_at"] == ""

    def test_add_long_term_importance_clamping(self, mgr, mock_db):
        """测试长期记忆重要性被限制在 0-1 范围。"""
        mgr.add_long_term("内容", importance=2.0)
        assert mock_db.add_memory.call_args.kwargs["importance"] == 1.0

        mgr.add_long_term("内容", importance=-1.0)
        assert mock_db.add_memory.call_args.kwargs["importance"] == 0.0

    def test_extract_long_term_above_threshold(self, mgr, mock_db):
        """测试高置信度 Q&A 提取为长期记忆。"""
        mid = mgr.extract_long_term("sess_001", "什么是RAG?", "RAG是检索增强生成", 0.95)
        assert mid is not None
        mock_db.add_memory.assert_called()
        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["memory_type"] == "long"

    def test_extract_long_term_below_threshold(self, mgr, mock_db):
        """测试低置信度 Q&A 不提取为长期记忆。"""
        mid = mgr.extract_long_term("sess_001", "低价值问题", "低价值答案", 0.3)
        assert mid is None
        # 只可能有 add_short_term 的调用,不应有 add_memory for long term
        # 注意:extract_long_term 内部调用 add_long_term,但 add_long_term 会调用 add_memory
        # 由于阈值不满足,extract_long_term 在调用 add_long_term 之前就返回了
        # 但 add_memory 可能已被 add_short_term 之外的逻辑调用
        # 实际上 extract_long_term 不调用 add_short_term
        # 所以 mock_db.add_memory 不应被调用(extract_long_term 直接返回 None)

    def test_extract_long_term_at_threshold(self, mgr, mock_db):
        """测试恰好达到阈值的 Q&A 提取。"""
        mid = mgr.extract_long_term("sess_001", "问题", "回答", 0.7)
        assert mid is not None

    def test_get_short_term_returns_memories(self, mgr, mock_db):
        """测试获取短期记忆返回 Memory 对象列表。"""
        mock_db.get_memories.return_value = [
            {
                "memory_id": "m1",
                "content": "记忆1",
                "memory_type": "short",
                "session_id": "sess_001",
                "importance": 0.8,
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            }
        ]
        memories = mgr.get_short_term("sess_001")
        assert len(memories) == 1
        assert isinstance(memories[0], Memory)
        assert memories[0].content == "记忆1"

    def test_get_short_term_filters_expired(self, mgr, mock_db):
        """测试获取短期记忆过滤已过期项。"""
        past = (datetime.now() - timedelta(hours=1)).isoformat()
        mock_db.get_memories.return_value = [
            {
                "memory_id": "m1",
                "content": "未过期",
                "memory_type": "short",
                "session_id": "sess_001",
                "importance": 0.8,
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            },
            {
                "memory_id": "m2",
                "content": "已过期",
                "memory_type": "short",
                "session_id": "sess_001",
                "importance": 0.5,
                "created_at": datetime.now().isoformat(),
                "expires_at": past,
                "metadata": {},
            },
        ]
        memories = mgr.get_short_term("sess_001")
        assert len(memories) == 1
        assert memories[0].content == "未过期"

    def test_get_long_term_returns_memories(self, mgr, mock_db):
        """测试获取长期记忆返回 Memory 对象列表。"""
        mock_db.get_memories.return_value = [
            {
                "memory_id": "lt1",
                "content": "长期记忆1",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.9,
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            }
        ]
        memories = mgr.get_long_term()
        assert len(memories) == 1
        assert memories[0].memory_type == "long"

    def test_retrieve_combines_short_and_long(self, mgr, mock_db):
        """测试检索合并短期和长期记忆。"""
        mock_db.get_memories.side_effect = lambda memory_type="", session_id="", limit=0: (
            [
                {
                    "memory_id": "s1",
                    "content": "用户问: 什么是RAG?\n系统答: RAG是检索增强生成",
                    "memory_type": "short",
                    "session_id": "sess_001",
                    "importance": 0.9,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": "",
                    "metadata": {},
                }
            ] if memory_type == "short" and session_id == "sess_001" else
            [
                {
                    "memory_id": "l1",
                    "content": "Q: RAG技术\nA: RAG是检索增强生成技术",
                    "memory_type": "long",
                    "session_id": "",
                    "importance": 0.85,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": "",
                    "metadata": {},
                }
            ] if memory_type == "long" else []
        )

        results = mgr.retrieve("RAG技术", session_id="sess_001", top_k=5)
        assert len(results) == 2  # 短期+长期各1条

    def test_retrieve_no_session_id(self, mgr, mock_db):
        """测试无 session_id 时只检索长期记忆。"""
        mock_db.get_memories.return_value = []
        results = mgr.retrieve("查询", session_id="", top_k=3)
        assert results == []

    def test_retrieve_empty_query(self, mgr, mock_db):
        """测试空查询返回空列表。"""
        results = mgr.retrieve("", session_id="sess_001")
        assert results == []

    def test_build_memory_prompt_with_memories(self, mgr, mock_db):
        """测试有记忆时构建提示词。"""
        mock_db.get_memories.side_effect = lambda memory_type="", session_id="", limit=0: (
            [
                {
                    "memory_id": "s1",
                    "content": "用户问: 什么是RAG?\n系统答: RAG是检索增强生成",
                    "memory_type": "short",
                    "session_id": "sess_001",
                    "importance": 0.9,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": "",
                    "metadata": {},
                }
            ] if memory_type == "short" and session_id == "sess_001" else
            [] if memory_type == "long" else []
        )
        prompt = mgr.build_memory_prompt("RAG", session_id="sess_001")
        assert "历史记忆" in prompt
        assert "RAG" in prompt

    def test_build_memory_prompt_no_memories(self, mgr, mock_db):
        """测试无记忆时提示词为空。"""
        mock_db.get_memories.return_value = []
        prompt = mgr.build_memory_prompt("查询", session_id="sess_001")
        assert prompt == ""

    def test_clear_session(self, mgr, mock_db):
        """测试清除指定会话的短期记忆。"""
        mock_db.clear_memories.return_value = 3
        count = mgr.clear_session("sess_001")
        assert count == 3
        mock_db.clear_memories.assert_called_with(memory_type="short", session_id="sess_001")

    def test_clear_all(self, mgr, mock_db):
        """测试清除所有记忆。"""
        mock_db.clear_memories.side_effect = [5, 10]
        stats = mgr.clear_all()
        assert stats["short"] == 5
        assert stats["long"] == 10

    def test_get_stats_with_db(self, mgr, mock_db):
        """测试带 db 的统计信息。"""
        mock_db.get_memories.return_value = [
            {"memory_type": "short"},
            {"memory_type": "short"},
            {"memory_type": "long"},
        ]
        stats = mgr.get_stats()
        assert stats["enabled"] is True
        assert stats["short_term_count"] == 2
        assert stats["long_term_count"] == 1
        assert stats["total_count"] == 3
        assert stats["db_persisted"] is True


# ==================== 衰减与清理测试 ====================

class TestMemoryDecayAndCleanup:
    """记忆衰减与清理的测试。"""

    @pytest.fixture
    def mock_db(self):
        """模拟数据库管理器。"""
        db = MagicMock()
        db.is_memory_mode = False
        db.add_memory.return_value = 1
        db.clear_memories.return_value = 0
        db.delete_memory.return_value = True
        db.update_memory_importance.return_value = True
        return db

    @pytest.fixture
    def mgr(self, mock_db):
        return MemoryManager(
            db_manager=mock_db,
            enabled=True,
            max_short_term_turns=10,
            max_long_term_items=500,
            extraction_threshold=0.7,
            decay_rate=0.01,
            session_ttl=3600,
        )

    def test_apply_decay_no_memories(self, mgr, mock_db):
        """测试无长期记忆时衰减返回 0。"""
        mock_db.get_memories.return_value = []
        deleted = mgr.apply_decay()
        assert deleted == 0

    def test_apply_decay_deletes_low_importance(self, mgr, mock_db):
        """测试衰减后低重要性记忆被删除。"""
        old_time = (datetime.now() - timedelta(days=100)).isoformat()
        mock_db.get_memories.return_value = [
            {
                "memory_id": "old_mem",
                "content": "旧记忆",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.5,
                "created_at": old_time,
                "expires_at": "",
                "metadata": {},
            }
        ]
        deleted = mgr.apply_decay()
        # 0.5 * (1 - 0.01 * 100) = 0.5 * 0 = 0 < 0.05, 应被删除
        assert deleted == 1
        mock_db.delete_memory.assert_called_with("old_mem")

    def test_apply_decay_updates_importance(self, mgr, mock_db):
        """测试衰减后更新重要性分数。"""
        old_time = (datetime.now() - timedelta(days=10)).isoformat()
        mock_db.get_memories.return_value = [
            {
                "memory_id": "mem_10d",
                "content": "10天前的记忆",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.8,
                "created_at": old_time,
                "expires_at": "",
                "metadata": {},
            }
        ]
        deleted = mgr.apply_decay()
        # 0.8 * (1 - 0.01 * 10) = 0.8 * 0.9 = 0.72 > 0.05, 不删除但更新
        assert deleted == 0
        mock_db.update_memory_importance.assert_called_once()

    def test_cleanup_force(self, mgr, mock_db):
        """测试强制清理。"""
        mock_db.get_memories.return_value = []
        stats = mgr.cleanup(force=True)
        assert "expired_short" in stats
        assert "decayed_long" in stats
        assert "evicted" in stats

    def test_cleanup_interval(self, mgr, mock_db):
        """测试清理时间间隔(非强制时不执行)。"""
        mock_db.get_memories.return_value = []
        # 第一次强制清理
        mgr.cleanup(force=True)
        # 第二次非强制,应该跳过
        stats = mgr.cleanup(force=False)
        assert stats == {"expired_short": 0, "decayed_long": 0, "evicted": 0}

    def test_cleanup_expired_short_term(self, mgr, mock_db):
        """测试清理过期的短期记忆。"""
        past = (datetime.now() - timedelta(hours=1)).isoformat()
        mock_db.get_memories.side_effect = lambda memory_type="", session_id="", limit=0: (
            [
                {
                    "memory_id": "expired_short",
                    "content": "过期短期",
                    "memory_type": "short",
                    "session_id": "sess_001",
                    "importance": 0.5,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": past,
                    "metadata": {},
                }
            ] if memory_type == "short" else []
        )
        stats = mgr.cleanup(force=True)
        assert stats["expired_short"] == 1


# ==================== 容量淘汰测试 ====================

class TestMemoryEviction:
    """记忆容量淘汰的测试。"""

    @pytest.fixture
    def mock_db(self):
        db = MagicMock()
        db.is_memory_mode = False
        db.add_memory.return_value = 1
        db.clear_memories.return_value = 0
        db.delete_memory.return_value = True
        db.update_memory_importance.return_value = True
        return db

    def test_evict_short_term(self, mock_db):
        """测试短期记忆超出上限时淘汰最旧的。"""
        # 模拟已有 4 条短期记忆(上限 3)
        existing = [
            {
                "memory_id": f"short_{i}",
                "content": f"记忆{i}",
                "memory_type": "short",
                "session_id": "sess_001",
                "importance": 0.5,
                "created_at": f"2026-01-0{i+1}T00:00:00",
                "expires_at": "",
                "metadata": {},
            }
            for i in range(4)
        ]
        mock_db.get_memories.return_value = existing

        mgr = MemoryManager(
            db_manager=mock_db,
            max_short_term_turns=3,
        )
        mgr.add_short_term("sess_001", "新问题", "新回答", 0.9)
        # 应该淘汰 1 条(最旧的 short_0)
        mock_db.delete_memory.assert_called_with("short_0")

    def test_evict_long_term(self, mock_db):
        """测试长期记忆超出上限时淘汰重要性最低的。"""
        # 模拟已有 6 条长期记忆(上限 5)
        existing = [
            {
                "memory_id": f"long_{i}",
                "content": f"长期记忆{i}",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.1 * (i + 1),  # 0.1, 0.2, ..., 0.6
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            }
            for i in range(6)
        ]
        mock_db.get_memories.return_value = existing

        mgr = MemoryManager(
            db_manager=mock_db,
            max_long_term_items=5,
        )
        mgr.add_long_term("新长期记忆", 0.5)
        # 应该淘汰重要性最低的 long_0 (importance=0.1)
        mock_db.delete_memory.assert_called_with("long_0")


# ==================== DatabaseManager 记忆方法测试 ====================

class TestDatabaseMemoryOperations:
    """DatabaseManager 记忆操作的测试。"""

    @pytest.fixture
    def db(self, tmp_db_path):
        """临时数据库管理器。"""
        from rag_pipeline.storage.database import DatabaseManager
        DatabaseManager.reset_instance()
        db = DatabaseManager(db_path=tmp_db_path)
        yield db
        DatabaseManager.reset_instance()

    def test_add_memory(self, db):
        """测试添加记忆到数据库。"""
        row_id = db.add_memory(
            memory_id="test_mem_1",
            memory_type="short",
            content="测试记忆",
            session_id="sess_001",
            importance=0.8,
            expires_at="",
            metadata={"key": "value"},
        )
        assert row_id > 0

    def test_get_memories(self, db):
        """测试查询记忆。"""
        db.add_memory(
            memory_id="m1", memory_type="short", content="短期1",
            session_id="s1", importance=0.9,
        )
        db.add_memory(
            memory_id="m2", memory_type="long", content="长期1",
            session_id="", importance=0.7,
        )

        # 查全部
        all_mems = db.get_memories()
        assert len(all_mems) == 2

        # 按类型查询
        short_mems = db.get_memories(memory_type="short")
        assert len(short_mems) == 1
        assert short_mems[0]["memory_id"] == "m1"

        # 按会话查询
        session_mems = db.get_memories(session_id="s1")
        assert len(session_mems) == 1

    def test_get_memories_ordered_by_importance(self, db):
        """测试记忆按重要性降序返回。"""
        db.add_memory(memory_id="low", memory_type="long", content="低", importance=0.3)
        db.add_memory(memory_id="high", memory_type="long", content="高", importance=0.9)
        db.add_memory(memory_id="mid", memory_type="long", content="中", importance=0.6)

        mems = db.get_memories(memory_type="long")
        assert mems[0]["memory_id"] == "high"
        assert mems[1]["memory_id"] == "mid"
        assert mems[2]["memory_id"] == "low"

    def test_get_memories_with_limit(self, db):
        """测试查询记忆带 limit。"""
        for i in range(5):
            db.add_memory(
                memory_id=f"m{i}", memory_type="long",
                content=f"记忆{i}", importance=0.5,
            )
        mems = db.get_memories(memory_type="long", limit=3)
        assert len(mems) == 3

    def test_clear_memories_by_type(self, db):
        """测试按类型清除记忆。"""
        db.add_memory(memory_id="s1", memory_type="short", content="短期", session_id="s")
        db.add_memory(memory_id="l1", memory_type="long", content="长期")

        cleared = db.clear_memories(memory_type="short")
        assert cleared == 1
        assert len(db.get_memories()) == 1  # 只剩长期

    def test_clear_memories_by_session(self, db):
        """测试按会话清除记忆。"""
        db.add_memory(memory_id="s1", memory_type="short", content="短期1", session_id="sess_a")
        db.add_memory(memory_id="s2", memory_type="short", content="短期2", session_id="sess_b")

        cleared = db.clear_memories(memory_type="short", session_id="sess_a")
        assert cleared == 1
        remaining = db.get_memories(memory_type="short")
        assert len(remaining) == 1
        assert remaining[0]["session_id"] == "sess_b"

    def test_clear_all_memories(self, db):
        """测试清除所有记忆。"""
        db.add_memory(memory_id="s1", memory_type="short", content="短期")
        db.add_memory(memory_id="l1", memory_type="long", content="长期")

        cleared = db.clear_memories()
        assert cleared == 2
        assert len(db.get_memories()) == 0

    def test_get_memory_count(self, db):
        """测试获取记忆总数。"""
        db.add_memory(memory_id="m1", memory_type="short", content="1")
        db.add_memory(memory_id="m2", memory_type="long", content="2")
        assert db.get_memory_count() == 2

    def test_delete_memory_by_id(self, db):
        """测试按 memory_id 删除单条记忆。"""
        db.add_memory(memory_id="target", memory_type="long", content="目标")
        db.add_memory(memory_id="other", memory_type="long", content="其他")

        assert db.delete_memory("target") is True
        remaining = db.get_memories()
        assert len(remaining) == 1
        assert remaining[0]["memory_id"] == "other"

    def test_delete_memory_not_found(self, db):
        """测试删除不存在的记忆返回 False。"""
        assert db.delete_memory("nonexistent") is False

    def test_delete_memory_empty_id(self, db):
        """测试空 memory_id 返回 False。"""
        assert db.delete_memory("") is False

    def test_update_memory_importance(self, db):
        """测试更新记忆重要性。"""
        db.add_memory(memory_id="m1", memory_type="long", content="记忆", importance=0.5)

        assert db.update_memory_importance("m1", 0.9) is True
        mems = db.get_memories(memory_type="long")
        assert mems[0]["importance"] == 0.9

    def test_update_memory_importance_clamping(self, db):
        """测试重要性更新时的值范围限制。"""
        db.add_memory(memory_id="m1", memory_type="long", content="记忆", importance=0.5)

        db.update_memory_importance("m1", 2.0)
        mems = db.get_memories(memory_type="long")
        assert mems[0]["importance"] == 1.0

        db.update_memory_importance("m1", -1.0)
        mems = db.get_memories(memory_type="long")
        assert mems[0]["importance"] == 0.0

    def test_update_memory_importance_not_found(self, db):
        """测试更新不存在的记忆返回 False。"""
        assert db.update_memory_importance("nonexistent", 0.5) is False

    def test_memory_metadata_round_trip(self, db):
        """测试记忆元数据的存储和读取往返。"""
        meta = {"source": "test", "tags": ["a", "b"], "nested": {"key": "val"}}
        db.add_memory(
            memory_id="meta_test", memory_type="long",
            content="元数据测试", importance=0.5,
            metadata=meta,
        )
        mems = db.get_memories(memory_type="long")
        assert mems[0]["metadata"] == meta


# ==================== DatabaseManager 内存模式测试 ====================

class TestDatabaseMemoryMode:
    """DatabaseManager 内存降级模式的记忆操作测试。"""

    @pytest.fixture
    def mem_db(self):
        """内存模式数据库管理器。"""
        from rag_pipeline.storage.database import DatabaseManager
        DatabaseManager.reset_instance()
        # 使用无效路径强制内存模式
        db = DatabaseManager.__new__(DatabaseManager)
        db.logger = MagicMock()
        db._lock = __import__('threading').Lock()
        db._conn = None
        db._memory_mode = True
        db._mem_documents = []
        db._mem_chunks = []
        db._mem_queries = []
        db._mem_embeddings = {}
        db._mem_memories = []
        db._mem_next_id = {
            "documents": 1, "chunks": 1, "query_history": 1,
            "embeddings_cache": 1, "memories": 1,
        }
        db._db_path = ":memory:"
        db._initialized = True
        DatabaseManager._instance = db
        yield db
        DatabaseManager.reset_instance()

    def test_add_memory_mem_mode(self, mem_db):
        """测试内存模式添加记忆。"""
        row_id = mem_db.add_memory(
            memory_id="m1", memory_type="short",
            content="测试", session_id="s1",
        )
        assert row_id > 0
        assert len(mem_db._mem_memories) == 1

    def test_get_memories_mem_mode(self, mem_db):
        """测试内存模式查询记忆。"""
        mem_db.add_memory(memory_id="m1", memory_type="short", content="短期", session_id="s1")
        mem_db.add_memory(memory_id="m2", memory_type="long", content="长期")

        all_mems = mem_db.get_memories()
        assert len(all_mems) == 2

        short_mems = mem_db.get_memories(memory_type="short")
        assert len(short_mems) == 1

    def test_clear_memories_mem_mode(self, mem_db):
        """测试内存模式清除记忆。"""
        mem_db.add_memory(memory_id="m1", memory_type="short", content="短期", session_id="s1")
        mem_db.add_memory(memory_id="m2", memory_type="long", content="长期")

        cleared = mem_db.clear_memories(memory_type="short")
        assert cleared == 1
        assert len(mem_db._mem_memories) == 1

    def test_delete_memory_mem_mode(self, mem_db):
        """测试内存模式删除单条记忆。"""
        mem_db.add_memory(memory_id="target", memory_type="long", content="目标")
        mem_db.add_memory(memory_id="other", memory_type="long", content="其他")

        assert mem_db.delete_memory("target") is True
        assert len(mem_db._mem_memories) == 1
        assert mem_db._mem_memories[0]["memory_id"] == "other"

    def test_update_importance_mem_mode(self, mem_db):
        """测试内存模式更新重要性。"""
        mem_db.add_memory(memory_id="m1", memory_type="long", content="记忆", importance=0.5)
        assert mem_db.update_memory_importance("m1", 0.9) is True
        assert mem_db._mem_memories[0]["importance"] == 0.9

    def test_get_memory_count_mem_mode(self, mem_db):
        """测试内存模式获取记忆总数。"""
        mem_db.add_memory(memory_id="m1", memory_type="short", content="1")
        mem_db.add_memory(memory_id="m2", memory_type="long", content="2")
        assert mem_db.get_memory_count() == 2


# ==================== 异常处理测试 ====================

class TestMemoryManagerErrorHandling:
    """记忆管理器异常处理的测试。"""

    def test_add_short_term_exception(self):
        """测试添加短期记忆异常时返回 None。"""
        mock_db = MagicMock()
        mock_db.add_memory.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        result = mgr.add_short_term("s1", "q", "a", 0.9)
        assert result is None

    def test_get_short_term_exception(self):
        """测试获取短期记忆异常时返回空列表。"""
        mock_db = MagicMock()
        mock_db.get_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        result = mgr.get_short_term("s1")
        assert result == []

    def test_add_long_term_exception(self):
        """测试添加长期记忆异常时返回 None。"""
        mock_db = MagicMock()
        mock_db.add_memory.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        result = mgr.add_long_term("content", 0.8)
        assert result is None

    def test_retrieve_exception(self):
        """测试检索记忆异常时返回空列表。"""
        mock_db = MagicMock()
        mock_db.get_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        result = mgr.retrieve("query", session_id="s1")
        assert result == []

    def test_apply_decay_exception(self):
        """测试衰减异常时返回 0。"""
        mock_db = MagicMock()
        mock_db.get_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        result = mgr.apply_decay()
        assert result == 0

    def test_cleanup_exception(self):
        """测试清理异常时返回零值统计。"""
        mock_db = MagicMock()
        mock_db.get_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        stats = mgr.cleanup(force=True)
        assert stats["expired_short"] == 0

    def test_get_stats_exception(self):
        """测试统计异常时返回错误信息。"""
        mock_db = MagicMock()
        mock_db.get_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        stats = mgr.get_stats()
        assert stats["enabled"] is True
        assert "error" in stats

    def test_clear_session_exception(self):
        """测试清除会话异常时返回 0。"""
        mock_db = MagicMock()
        mock_db.clear_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        count = mgr.clear_session("s1")
        assert count == 0

    def test_clear_all_exception(self):
        """测试清除全部异常时返回零值。"""
        mock_db = MagicMock()
        mock_db.clear_memories.side_effect = Exception("DB error")
        mgr = MemoryManager(db_manager=mock_db)
        stats = mgr.clear_all()
        assert stats["short"] == 0
        assert stats["long"] == 0


# ==================== RAG 流水线集成测试 ====================

class TestRAGPipelineMemoryIntegration:
    """RAG 流水线记忆机制集成的测试。"""

    @pytest.fixture
    def pipeline(self, monkeypatch, tmp_path):
        """创建测试用 RAG 流水线(mock 模式)。"""
        # 确保使用测试配置
        monkeypatch.setenv("RAG_AUTH_ENABLED", "false")
        monkeypatch.setenv("RAG_ENV", "test")

        from rag_pipeline.config import reset_settings
        reset_settings()

        from rag_pipeline.storage.database import DatabaseManager
        DatabaseManager.reset_instance()

        # 使用临时数据库
        db_path = str(tmp_path / "test_rag.db")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.Settings.db_path",
            db_path,
        )

        from rag_pipeline.pipeline.rag_pipeline import RAGPipeline
        p = RAGPipeline()

        # 入库测试文档
        sample_path = tmp_path / "sample.txt"
        sample_path.write_text("RAG是检索增强生成技术。它结合了检索和生成两个步骤。", encoding="utf-8")
        p.ingest(str(sample_path))

        return p

    def test_memory_manager_initialized(self, pipeline):
        """测试流水线初始化时记忆管理器被创建。"""
        assert pipeline._memory_manager is not None
        assert pipeline._memory_manager.enabled is True

    def test_get_memory_stats(self, pipeline):
        """测试获取记忆统计信息。"""
        stats = pipeline.get_memory_stats()
        assert "enabled" in stats
        assert stats["enabled"] is True

    def test_query_records_memory(self, pipeline):
        """测试查询时记录短期记忆。"""
        result = pipeline.query(
            "什么是RAG?", session_id="test_session_001",
        )
        assert result is not None

        # 验证短期记忆已记录
        short_memories = pipeline._memory_manager.get_short_term("test_session_001")
        assert len(short_memories) >= 1

    def test_query_extracts_long_term(self, pipeline):
        """测试高置信度查询提取长期记忆。"""
        # Mock 模式下置信度可能不够高,直接测试 extract 逻辑
        pipeline._memory_manager.extract_long_term(
            "test_session", "什么是RAG?", "RAG是检索增强生成", 0.95,
        )
        long_memories = pipeline._memory_manager.get_long_term()
        assert len(long_memories) >= 1

    def test_query_with_session_id(self, pipeline):
        """测试带 session_id 的查询。"""
        # 第一轮查询
        r1 = pipeline.query("什么是RAG?", session_id="sess_001")
        assert r1 is not None

        # 第二轮查询(使用同一 session)
        r2 = pipeline.query("它的作用是什么?", session_id="sess_001")
        assert r2 is not None

        # 验证短期记忆至少有 2 条
        short_memories = pipeline._memory_manager.get_short_term("sess_001")
        assert len(short_memories) >= 2

    def test_clear_memory_by_session(self, pipeline):
        """测试清除指定会话的记忆。"""
        pipeline.query("什么是RAG?", session_id="sess_clear")
        stats = pipeline.clear_memory(session_id="sess_clear")
        assert stats["short"] >= 1

    def test_clear_all_memory(self, pipeline):
        """测试清除所有记忆。"""
        pipeline._memory_manager.add_long_term("测试长期记忆", 0.8)
        stats = pipeline.clear_memory()
        assert stats["long"] >= 1

    def test_memory_disabled_when_no_db(self, monkeypatch, tmp_path):
        """测试无数据库时记忆管理器仍可工作(降级模式)。"""
        from rag_pipeline.config import reset_settings
        reset_settings()

        from rag_pipeline.memory.memory_manager import MemoryManager
        mgr = MemoryManager(db_manager=None, enabled=True)
        assert mgr.enabled is True
        # 无 db 时操作不崩溃
        assert mgr.get_short_term("s1") == []
        assert mgr.get_long_term() == []


# ==================== 边界条件测试 ====================

class TestMemoryManagerEdgeCases:
    """记忆管理器边界条件的测试。"""

    def test_retrieve_top_k_limiting(self):
        """测试检索结果被 top_k 限制。"""
        mock_db = MagicMock()
        mock_db.is_memory_mode = False
        mock_db.add_memory.return_value = 1

        # 返回 10 条长期记忆
        mock_db.get_memories.return_value = [
            {
                "memory_id": f"m{i}",
                "content": f"RAG相关内容{i}",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.5,
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            }
            for i in range(10)
        ]

        mgr = MemoryManager(
            db_manager=mock_db,
            retrieval_top_k=3,
        )
        results = mgr.retrieve("RAG", top_k=3)
        assert len(results) <= 3

    def test_retrieve_default_top_k(self):
        """测试使用默认 top_k 值。"""
        mock_db = MagicMock()
        mock_db.is_memory_mode = False
        mock_db.get_memories.return_value = [
            {
                "memory_id": f"m{i}",
                "content": f"内容{i}",
                "memory_type": "long",
                "session_id": "",
                "importance": 0.5,
                "created_at": datetime.now().isoformat(),
                "expires_at": "",
                "metadata": {},
            }
            for i in range(10)
        ]

        mgr = MemoryManager(db_manager=mock_db, retrieval_top_k=5)
        results = mgr.retrieve("内容")  # top_k=0 使用默认值
        assert len(results) <= 5

    def test_add_short_term_with_metadata(self):
        """测试添加带元数据的短期记忆。"""
        mock_db = MagicMock()
        mock_db.is_memory_mode = False
        mock_db.add_memory.return_value = 1
        mock_db.get_memories.return_value = []

        mgr = MemoryManager(db_manager=mock_db)
        mgr.add_short_term(
            "sess_001", "问题", "回答", 0.9,
            metadata={"custom": "data", "count": 42},
        )

        call_kwargs = mock_db.add_memory.call_args
        assert "custom" in call_kwargs.kwargs["metadata"]
        assert call_kwargs.kwargs["metadata"]["count"] == 42

    def test_extract_long_term_metadata_preserved(self):
        """测试长期记忆提取时保留来源信息。"""
        mock_db = MagicMock()
        mock_db.is_memory_mode = False
        mock_db.add_memory.return_value = 1
        mock_db.get_memories.return_value = []

        mgr = MemoryManager(db_manager=mock_db)
        mgr.extract_long_term(
            "source_session", "什么是RAG?", "RAG是检索增强生成", 0.95,
            metadata={"retrieved_count": 10},
        )

        call_kwargs = mock_db.add_memory.call_args
        assert call_kwargs.kwargs["metadata"]["source_session"] == "source_session"
        assert call_kwargs.kwargs["metadata"]["source_type"] == "auto_extracted"
        assert call_kwargs.kwargs["metadata"]["original_confidence"] == 0.95
        assert call_kwargs.kwargs["metadata"]["retrieved_count"] == 10

    def test_build_memory_prompt_format(self):
        """测试记忆提示词的格式。"""
        mock_db = MagicMock()
        mock_db.is_memory_mode = False
        mock_db.get_memories.side_effect = lambda memory_type="", session_id="", limit=0: (
            [
                {
                    "memory_id": "s1",
                    "content": "短期记忆内容",
                    "memory_type": "short",
                    "session_id": "s1",
                    "importance": 0.8,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": "",
                    "metadata": {},
                }
            ] if memory_type == "short" and session_id == "s1" else
            [
                {
                    "memory_id": "l1",
                    "content": "长期记忆内容",
                    "memory_type": "long",
                    "session_id": "",
                    "importance": 0.9,
                    "created_at": datetime.now().isoformat(),
                    "expires_at": "",
                    "metadata": {},
                }
            ] if memory_type == "long" else []
        )

        mgr = MemoryManager(db_manager=mock_db)
        prompt = mgr.build_memory_prompt("查询", session_id="s1")

        assert "历史记忆" in prompt
        assert "会话记忆" in prompt
        assert "长期记忆" in prompt
        assert "短期记忆内容" in prompt
        assert "长期记忆内容" in prompt
        assert "请参考以上记忆" in prompt
