# -*- coding: utf-8 -*-
"""
DatabaseManager 高级单元测试
============================
覆盖序列化辅助函数、JSON 辅助函数、内存降级模式全路径、
数据库模式 CRUD、异常处理(优雅降级)、属性与工具方法、
异步管理器(AioDatabaseManager)。

目标: 将 database.py 的行覆盖率提升至 75%+。

运行: pytest tests/test_database_advanced.py -v
"""

import asyncio
import json
import sqlite3
import time
from contextlib import contextmanager
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from rag_pipeline.storage.database import (
    DatabaseManager,
    AioDatabaseManager,
    _serialize_embedding,
    _deserialize_embedding,
    _dumps_json,
    _loads_json,
    _HAS_AIOSQLITE,
)


# ==================== 模块级辅助函数 ====================

def _make_chunk_dict(
    chunk_id: str = "c1",
    chunk_index: int = 0,
    content: str = "测试切片内容",
    token_count: int = 5,
    structure_type: str = "paragraph",
    metadata: dict = None,
) -> dict:
    """创建测试用切片字典(避免重复样板代码)。"""
    return {
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "content": content,
        "token_count": token_count,
        "structure_type": structure_type,
        "metadata": metadata or {},
    }


@contextmanager
def _failing_conn(db, execute_fails=True, executemany_fails=False, close_fails=False):
    """
    临时替换 db._conn 为模拟连接,使指定方法抛出 sqlite3.OperationalError。

    sqlite3.Connection 是 C 扩展类型,其属性(execute/executemany/close)
    为只读,无法用 patch.object 直接替换。因此通过替换整个 _conn 实例实现。
    """
    original = db._conn
    mock = MagicMock()
    if execute_fails:
        mock.execute.side_effect = sqlite3.OperationalError("模拟错误")
    if executemany_fails:
        mock.executemany.side_effect = sqlite3.OperationalError("模拟错误")
    if close_fails:
        mock.close.side_effect = Exception("关闭失败")
    db._conn = mock
    try:
        yield mock
    finally:
        db._conn = original


# ==================== pytest Fixtures ====================

@pytest.fixture
def fresh_db(tmp_db_path):
    """
    使用真实 SQLite 数据库的 DatabaseManager(每个测试独立)。

    自动管理单例生命周期: 测试前 reset, 测试后 reset。
    """
    DatabaseManager.reset_instance()
    db = DatabaseManager(tmp_db_path)
    assert not db.is_memory_mode, "应使用真实数据库模式"
    yield db
    db.close()
    DatabaseManager.reset_instance()


@pytest.fixture
def mem_db(monkeypatch):
    """
    内存降级模式的 DatabaseManager(模拟数据库初始化失败)。

    通过 patch _init_database 强制降级为内存模式,
    确保 _memory_mode=True 且 _conn=None。
    """
    DatabaseManager.reset_instance()

    def _force_memory_mode(self):
        """模拟 _init_database 失败,降级为内存模式。"""
        self._memory_mode = True
        self._conn = None

    monkeypatch.setattr(DatabaseManager, "_init_database", _force_memory_mode)
    db = DatabaseManager("memory_mode_test.db")
    assert db.is_memory_mode, "应降级为内存模式"
    yield db
    db.close()
    DatabaseManager.reset_instance()


# ==================== 序列化辅助函数测试 ====================

class TestSerializationHelpers:
    """测试 _serialize_embedding / _deserialize_embedding 辅助函数。"""

    def test_serialize_1d_vector_reshape(self):
        """一维向量应被自动 reshape 为 (1, dim)。"""
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        blob = _serialize_embedding(vec)
        # 前 4 字节为维度(little-endian uint32)
        dim = int.from_bytes(blob[:4], byteorder="little")
        assert dim == 3
        # 后续为 float32 数据,长度 = 3 * 4 字节
        data = np.frombuffer(blob[4:], dtype=np.float32)
        assert data.shape == (3,)
        np.testing.assert_array_equal(data, vec)

    def test_serialize_2d_vector_preserves_dim(self):
        """二维向量 (1, dim) 应保持维度不变。"""
        vec = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        blob = _serialize_embedding(vec)
        dim = int.from_bytes(blob[:4], byteorder="little")
        assert dim == 4

    def test_serialize_dimension_in_first_4_bytes(self):
        """前 4 字节存储维度(little-endian uint32)。"""
        vec = np.zeros(128, dtype=np.float32)
        blob = _serialize_embedding(vec)
        dim = int.from_bytes(blob[:4], byteorder="little")
        assert dim == 128
        # 验证总长度 = 4(维度) + 128 * 4(float32)
        assert len(blob) == 4 + 128 * 4

    def test_serialize_float32_conversion(self):
        """非 float32 输入应被自动转换为 float32。"""
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        blob = _serialize_embedding(vec)
        data = np.frombuffer(blob[4:], dtype=np.float32)
        assert data.dtype == np.float32
        np.testing.assert_array_almost_equal(data, vec.astype(np.float32))

    def test_round_trip_1d_preserves_data(self):
        """一维向量: serialize → deserialize 应保持数据一致。"""
        vec = np.random.rand(64).astype(np.float32)
        blob = _serialize_embedding(vec)
        restored = _deserialize_embedding(blob)
        assert restored is not None
        assert restored.shape == (1, 64)
        np.testing.assert_array_equal(restored.flatten(), vec)

    def test_round_trip_2d_preserves_data(self):
        """二维向量: serialize → deserialize 应保持数据一致。"""
        vec = np.random.rand(1, 256).astype(np.float32)
        blob = _serialize_embedding(vec)
        restored = _deserialize_embedding(blob)
        assert restored is not None
        assert restored.shape == (1, 256)
        np.testing.assert_array_equal(restored, vec)

    def test_round_trip_float32_consistency(self):
        """float32 往返一致性(多次序列化结果相同)。"""
        vec = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        blob1 = _serialize_embedding(vec)
        blob2 = _serialize_embedding(vec)
        assert blob1 == blob2

    def test_deserialize_empty_blob(self):
        """空 bytes 应返回 None。"""
        assert _deserialize_embedding(b"") is None

    def test_deserialize_short_blob(self):
        """blob < 4 字节应返回 None。"""
        assert _deserialize_embedding(b"\x01") is None
        assert _deserialize_embedding(b"\x01\x02") is None
        assert _deserialize_embedding(b"\x01\x02\x03") is None

    def test_deserialize_none_blob(self):
        """None 应返回 None。"""
        assert _deserialize_embedding(None) is None

    def test_deserialize_dim_zero(self):
        """维度为 0 应返回 None。"""
        blob = b"\x00\x00\x00\x00" + b"\x00\x00\x00\x00"
        assert _deserialize_embedding(blob) is None

    def test_deserialize_exception_no_data(self):
        """维度合法但无后续数据(reshape 失败)应返回 None。"""
        blob = (4).to_bytes(4, byteorder="little")  # dim=4, 但无 float32 数据
        assert _deserialize_embedding(blob) is None

    def test_deserialize_exception_mismatched_dim(self):
        """维度与数据长度不匹配(reshape 失败)应返回 None。"""
        # dim=4 但只有 2 个 float32 数据
        blob = (4).to_bytes(4, byteorder="little") + np.array([1.0, 2.0], dtype=np.float32).tobytes()
        assert _deserialize_embedding(blob) is None

    def test_deserialize_normal(self):
        """正常反序列化应返回 shape=(1, dim) 的数组。"""
        original = np.array([[1.5, 2.5, 3.5]], dtype=np.float32)
        blob = _serialize_embedding(original)
        result = _deserialize_embedding(blob)
        assert result is not None
        assert result.shape == (1, 3)
        np.testing.assert_array_equal(result, original)


# ==================== JSON 辅助函数测试 ====================

class TestJsonHelpers:
    """测试 _dumps_json / _loads_json 辅助函数。"""

    def test_loads_json_empty_string(self):
        """空字符串应返回空字典。"""
        assert _loads_json("") == {}

    def test_loads_json_none(self):
        """None 应返回空字典。"""
        assert _loads_json(None) == {}

    def test_loads_json_invalid(self):
        """无效 JSON 字符串应返回空字典。"""
        assert _loads_json("not a json") == {}
        assert _loads_json("{invalid}") == {}
        assert _loads_json("{'key': 'value'}") == {}  # 单引号非合法 JSON

    def test_loads_json_valid_dict(self):
        """有效 JSON 字典应正确解析。"""
        result = _loads_json('{"key": "value", "num": 42}')
        assert result == {"key": "value", "num": 42}

    def test_loads_json_list(self):
        """JSON 列表应正确解析。"""
        assert _loads_json("[1, 2, 3]") == [1, 2, 3]

    def test_loads_json_number(self):
        """JSON 数字应正确解析。"""
        assert _loads_json("42") == 42

    def test_loads_json_non_string_type_error(self):
        """非字符串类型(如 int)应返回空字典(TypeError 被捕获)。"""
        assert _loads_json(12345) == {}

    def test_loads_json_with_unicode(self):
        """包含 Unicode 字符的 JSON 应正确解析。"""
        result = _loads_json('{"name": "测试", "value": "中文"}')
        assert result == {"name": "测试", "value": "中文"}

    def test_dumps_json_dict(self):
        """字典应序列化为 JSON 字符串。"""
        result = _dumps_json({"key": "value"})
        assert isinstance(result, str)
        assert json.loads(result) == {"key": "value"}

    def test_dumps_json_none(self):
        """None 应返回 '{}'(obj or {} → {})。"""
        assert _dumps_json(None) == "{}"

    def test_dumps_json_empty_dict(self):
        """空字典应返回 '{}'。"""
        assert _dumps_json({}) == "{}"

    def test_dumps_json_ensure_ascii_false(self):
        """中文字符不应被转义(ensure_ascii=False)。"""
        result = _dumps_json({"name": "测试"})
        assert "测试" in result
        assert "\\u" not in result

    def test_dumps_json_list(self):
        """列表应序列化为 JSON 字符串。"""
        result = _dumps_json([1, 2, 3])
        assert json.loads(result) == [1, 2, 3]

    def test_dumps_json_round_trip(self):
        """dumps → loads 往返应保持数据一致。"""
        original = {"key": "值", "num": 42, "nested": {"a": 1}}
        dumped = _dumps_json(original)
        loaded = _loads_json(dumped)
        assert loaded == original


# ==================== 内存降级模式测试 ====================

class TestMemoryMode:
    """测试内存降级模式下的各项操作(最大覆盖缺口)。"""

    def test_is_memory_mode_true(self, mem_db):
        """内存模式: is_memory_mode 应为 True。"""
        assert mem_db.is_memory_mode is True

    def test_add_document_memory(self, mem_db):
        """内存模式: 添加文档返回自增 ID。"""
        doc_id = mem_db.add_document(
            "/test/doc.pdf", "doc.pdf", "pdf", "hash123", {"author": "test"},
        )
        assert doc_id >= 1
        assert mem_db.get_document_count() == 1

    def test_add_document_auto_filename_memory(self, mem_db):
        """内存模式: source_path 非空时自动提取 filename。"""
        mem_db.add_document("/path/to/file.pdf")
        docs = mem_db.get_all_documents()
        assert docs[0]["filename"] == "file.pdf"

    def test_add_document_with_metadata_memory(self, mem_db):
        """内存模式: 文档元数据应正确存储与读取。"""
        mem_db.add_document("/test/doc.pdf", metadata={"author": "张三", "page": 5})
        docs = mem_db.get_all_documents()
        assert docs[0]["metadata"] == {"author": "张三", "page": 5}

    def test_add_document_empty_source_memory(self, mem_db):
        """内存模式: 空 source_path 不崩溃。"""
        doc_id = mem_db.add_document("")
        assert doc_id >= 1

    def test_add_chunks_with_chunk_objects_memory(self, mem_db, sample_chunks):
        """内存模式: 添加 Chunk 对象列表(含 to_dict 方法)。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        count = mem_db.add_chunks(doc_id, sample_chunks)
        assert count == len(sample_chunks)
        assert mem_db.get_chunk_count() == len(sample_chunks)

    def test_add_chunks_with_dicts_memory(self, mem_db):
        """内存模式: 添加字典列表。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        chunks = [
            _make_chunk_dict("c1", 0, "内容1", 5, "paragraph", {"page": 1}),
            _make_chunk_dict("c2", 1, "内容2", 5, "heading", {"level": 2}),
        ]
        count = mem_db.add_chunks(doc_id, chunks)
        assert count == 2

    def test_add_chunks_mixed_types_memory(self, mem_db, make_chunk):
        """内存模式: 混合 Chunk 对象与字典。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        chunk_obj = make_chunk(content="对象切片", chunk_id="obj_1", chunk_index=0)
        chunk_dict = _make_chunk_dict("dict_1", 1, "字典切片")
        count = mem_db.add_chunks(doc_id, [chunk_obj, chunk_dict])
        assert count == 2

    def test_add_chunks_empty_memory(self, mem_db):
        """内存模式: 空切片列表返回 0。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        assert mem_db.add_chunks(doc_id, []) == 0

    def test_add_chunks_unrecognized_type_memory(self, mem_db):
        """内存模式: 无法识别的切片类型应被跳过。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        count = mem_db.add_chunks(doc_id, [123, "string", None, []])
        assert count == 0

    def test_add_chunks_with_invalid_and_valid_memory(self, mem_db, make_chunk):
        """内存模式: 有效与无效切片混合时只添加有效项。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        valid = make_chunk(content="有效", chunk_id="v1", chunk_index=0)
        count = mem_db.add_chunks(doc_id, [valid, 42, "bad"])
        assert count == 1

    def test_get_chunks_memory_filter_and_sort(self, mem_db, sample_chunks):
        """内存模式: 按 document_id 过滤,按 chunk_index 排序。"""
        doc_id1 = mem_db.add_document("/test/doc1.pdf")
        doc_id2 = mem_db.add_document("/test/doc2.pdf")
        mem_db.add_chunks(doc_id1, sample_chunks[:3])
        mem_db.add_chunks(doc_id2, sample_chunks[3:])

        chunks1 = mem_db.get_chunks(doc_id1)
        assert len(chunks1) == 3
        indices = [c["chunk_index"] for c in chunks1]
        assert indices == sorted(indices)

        chunks2 = mem_db.get_chunks(doc_id2)
        assert len(chunks2) == 2

    def test_get_chunks_memory_limit(self, mem_db, sample_chunks):
        """内存模式: limit 参数限制返回数量。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        limited = mem_db.get_chunks(doc_id, limit=2)
        assert len(limited) == 2

    def test_get_chunks_memory_no_limit(self, mem_db, sample_chunks):
        """内存模式: limit=0 返回全部。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        result = mem_db.get_chunks(doc_id, limit=0)
        assert len(result) == len(sample_chunks)

    def test_get_chunks_memory_nonexistent_doc(self, mem_db):
        """内存模式: 查询不存在的文档返回空列表。"""
        assert mem_db.get_chunks(9999) == []

    def test_get_chunks_memory_content_preserved(self, mem_db, sample_chunks):
        """内存模式: 查询结果内容与元数据完整。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        chunks = mem_db.get_chunks(doc_id)
        assert chunks[0]["content"] == sample_chunks[0].content
        assert "metadata" in chunks[0]

    def test_get_all_chunks_memory(self, mem_db, sample_chunks):
        """内存模式: 获取所有切片(含 document_id 字段)。"""
        doc_id1 = mem_db.add_document("/test/doc1.pdf")
        doc_id2 = mem_db.add_document("/test/doc2.pdf")
        mem_db.add_chunks(doc_id1, sample_chunks[:2])
        mem_db.add_chunks(doc_id2, sample_chunks[2:])

        all_chunks = mem_db.get_all_chunks()
        assert len(all_chunks) == len(sample_chunks)
        assert "document_id" in all_chunks[0]
        # 验证排序(先按 document_id, 再按 chunk_index)
        doc_ids = [c["document_id"] for c in all_chunks]
        assert doc_ids == sorted(doc_ids)

    def test_get_all_chunks_memory_empty(self, mem_db):
        """内存模式: 无切片时返回空列表。"""
        assert mem_db.get_all_chunks() == []

    def test_get_all_documents_memory(self, mem_db):
        """内存模式: 获取所有文档(含 metadata 解析)。"""
        mem_db.add_document("/test/a.pdf", "a.pdf", "pdf", "hash_a", {"k": "v"})
        mem_db.add_document("/test/b.pdf", "b.pdf", "pdf", "hash_b")

        docs = mem_db.get_all_documents()
        assert len(docs) == 2
        assert docs[0]["source_path"] == "/test/a.pdf"
        assert docs[0]["metadata"] == {"k": "v"}
        assert docs[1]["metadata"] == {}

    def test_get_all_documents_memory_empty(self, mem_db):
        """内存模式: 无文档时返回空列表。"""
        assert mem_db.get_all_documents() == []

    def test_delete_document_memory_cascade(self, mem_db, sample_chunks):
        """内存模式: 删除文档时级联删除关联切片。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        assert mem_db.get_chunk_count() == len(sample_chunks)

        result = mem_db.delete_document(doc_id)
        assert result is True
        assert mem_db.get_document_count() == 0
        assert mem_db.get_chunk_count() == 0

    def test_delete_document_memory_nonexistent(self, mem_db):
        """内存模式: 删除不存在的文档返回 False。"""
        assert mem_db.delete_document(9999) is False

    def test_delete_document_by_source_memory(self, mem_db, sample_chunks):
        """内存模式: 按来源路径删除文档及关联切片。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)

        count = mem_db.delete_document_by_source("/test/doc.pdf")
        assert count == len(sample_chunks)
        assert mem_db.get_document_count() == 0
        assert mem_db.get_chunk_count() == 0

    def test_delete_document_by_source_memory_nonexistent(self, mem_db):
        """内存模式: 删除不存在的来源路径返回 0。"""
        assert mem_db.delete_document_by_source("/nonexistent.pdf") == 0

    def test_delete_document_by_source_memory_multiple_docs(self, mem_db):
        """内存模式: 同一来源路径可匹配多个文档。"""
        mem_db.add_document("/test/dup.pdf", content_hash="h1")
        mem_db.add_document("/test/dup.pdf", content_hash="h2")
        assert mem_db.get_document_count() == 2

        count = mem_db.delete_document_by_source("/test/dup.pdf")
        assert mem_db.get_document_count() == 0

    def test_add_query_history_memory(self, mem_db):
        """内存模式: 添加查询历史返回自增 ID。"""
        qid = mem_db.add_query_history("什么是 RAG?", "RAG 是检索增强生成。", 0.92, 5, 320)
        assert qid >= 1

    def test_add_query_history_memory_defaults(self, mem_db):
        """内存模式: 使用默认参数添加查询历史。"""
        qid = mem_db.add_query_history("问题")
        assert qid >= 1

    def test_get_query_history_memory_sort_desc(self, mem_db):
        """内存模式: 查询历史按 created_at 倒序排列。"""
        mem_db.add_query_history("问题1", "答案1")
        time.sleep(0.002)
        mem_db.add_query_history("问题2", "答案2")
        time.sleep(0.002)
        mem_db.add_query_history("问题3", "答案3")

        history = mem_db.get_query_history(limit=100)
        assert len(history) == 3
        # 最新的(问题3)应在最前
        assert history[0]["question"] == "问题3"
        assert history[2]["question"] == "问题1"

    def test_get_query_history_memory_pagination(self, mem_db):
        """内存模式: 查询历史支持 offset/limit 分页。"""
        for i in range(5):
            mem_db.add_query_history(f"问题{i}", f"答案{i}")
            time.sleep(0.001)

        page1 = mem_db.get_query_history(limit=2, offset=0)
        page2 = mem_db.get_query_history(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 2
        # 两页不应有重叠
        ids_page1 = {h["id"] for h in page1}
        ids_page2 = {h["id"] for h in page2}
        assert ids_page1.isdisjoint(ids_page2)

    def test_get_query_history_memory_empty(self, mem_db):
        """内存模式: 无历史记录时返回空列表。"""
        assert mem_db.get_query_history() == []

    def test_get_query_history_memory_limit_zero(self, mem_db):
        """内存模式: limit=0 返回全部(offset 之后)。"""
        for i in range(3):
            mem_db.add_query_history(f"问题{i}")
            time.sleep(0.001)

        result = mem_db.get_query_history(limit=0)
        assert len(result) == 3

    def test_get_or_cache_embedding_memory_miss_then_hit(self, mem_db):
        """内存模式: 缓存未命中 → 计算 → 缓存命中。"""
        def compute(text):
            return np.random.rand(1, 128).astype(np.float32)

        text = "测试 Embedding 缓存"
        vec1 = mem_db.get_or_cache_embedding(text, "model-a", compute)
        assert vec1 is not None
        assert vec1.shape == (1, 128)

        # 第二次: 应命中缓存(无 compute_func)
        vec2 = mem_db.get_or_cache_embedding(text, "model-a")
        assert vec2 is not None
        np.testing.assert_array_equal(vec1, vec2)

    def test_get_or_cache_embedding_memory_no_compute(self, mem_db):
        """内存模式: 未命中且无 compute_func 返回 None。"""
        result = mem_db.get_or_cache_embedding("未缓存的文本", "model-x")
        assert result is None

    def test_get_or_cache_embedding_memory_different_models(self, mem_db):
        """内存模式: 不同模型名的缓存应隔离。"""
        def compute(text):
            return np.ones((1, 4), dtype=np.float32)

        text = "测试文本"
        mem_db.get_or_cache_embedding(text, "model-a", compute)
        # 不同模型名应未命中
        result = mem_db.get_or_cache_embedding(text, "model-b")
        assert result is None

    def test_get_or_cache_embedding_memory_compute_exception(self, mem_db):
        """内存模式: compute_func 抛异常返回 None。"""
        def compute(text):
            raise RuntimeError("计算失败")

        result = mem_db.get_or_cache_embedding("文本", "model-a", compute)
        assert result is None

    def test_get_or_cache_embedding_memory_compute_returns_none(self, mem_db):
        """内存模式: compute_func 返回 None 时不缓存。"""
        result = mem_db.get_or_cache_embedding("文本", "model-a", lambda x: None)
        assert result is None
        # 验证未缓存
        assert mem_db.get_or_cache_embedding("文本", "model-a") is None

    def test_get_or_cache_embedding_memory_1d_vector(self, mem_db):
        """内存模式: compute_func 返回一维向量,首次返回原向量,缓存命中后返回 (1, dim)。"""
        def compute(text):
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)  # 1D

        vec1 = mem_db.get_or_cache_embedding("text", "model", compute)
        assert vec1 is not None
        assert vec1.shape == (3,)  # 首次返回原始一维向量(未序列化)

        vec2 = mem_db.get_or_cache_embedding("text", "model")
        assert vec2 is not None
        assert vec2.shape == (1, 3)  # 缓存命中后反序列化为 (1, dim)
        np.testing.assert_array_equal(vec1.flatten(), vec2.flatten())

    def test_get_cached_embedding_memory(self, mem_db):
        """内存模式: 直接测试 _get_cached_embedding。"""
        text_hash = "fake_hash_123"
        vec = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        mem_db._cache_embedding(text_hash, vec, "test-model")

        cached = mem_db._get_cached_embedding(text_hash, "test-model")
        assert cached is not None
        np.testing.assert_array_equal(cached, vec)

    def test_get_cached_embedding_memory_wrong_model(self, mem_db):
        """内存模式: 模型名不匹配时返回 None。"""
        text_hash = "fake_hash_456"
        vec = np.array([[1.0, 2.0]], dtype=np.float32)
        mem_db._cache_embedding(text_hash, vec, "model-a")

        assert mem_db._get_cached_embedding(text_hash, "model-b") is None

    def test_get_cached_embedding_memory_nonexistent(self, mem_db):
        """内存模式: 查询不存在的 hash 返回 None。"""
        assert mem_db._get_cached_embedding("nonexistent_hash", "model") is None

    def test_cache_embedding_memory_stores_dim(self, mem_db):
        """内存模式: _cache_embedding 应存储 dim 字段。"""
        text_hash = "fake_hash_789"
        vec = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        mem_db._cache_embedding(text_hash, vec, "test-model")

        entry = mem_db._mem_embeddings[text_hash]
        assert entry["dim"] == 4
        assert entry["model_name"] == "test-model"
        assert "embedding_blob" in entry
        assert "created_at" in entry

    def test_clear_all_chunks_memory(self, mem_db, sample_chunks):
        """内存模式: 清除所有切片。"""
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        count = mem_db.clear_all_chunks()
        assert count == len(sample_chunks)
        assert mem_db.get_chunk_count() == 0

    def test_clear_all_documents_memory(self, mem_db):
        """内存模式: 清除所有文档。"""
        mem_db.add_document("/test/a.pdf")
        mem_db.add_document("/test/b.pdf")
        count = mem_db.clear_all_documents()
        assert count == 2
        assert mem_db.get_document_count() == 0

    def test_clear_all_query_history_memory(self, mem_db):
        """内存模式: 清除所有查询历史。"""
        mem_db.add_query_history("q1", "a1")
        mem_db.add_query_history("q2", "a2")
        count = mem_db.clear_all_query_history()
        assert count == 2
        assert len(mem_db.get_query_history()) == 0

    def test_get_document_count_memory(self, mem_db):
        """内存模式: get_document_count 返回正确数量。"""
        assert mem_db.get_document_count() == 0
        mem_db.add_document("/test/a.pdf")
        mem_db.add_document("/test/b.pdf")
        assert mem_db.get_document_count() == 2

    def test_get_chunk_count_memory(self, mem_db, sample_chunks):
        """内存模式: get_chunk_count 返回正确数量。"""
        assert mem_db.get_chunk_count() == 0
        doc_id = mem_db.add_document("/test/doc.pdf")
        mem_db.add_chunks(doc_id, sample_chunks)
        assert mem_db.get_chunk_count() == len(sample_chunks)


# ==================== 数据库模式 CRUD 测试 ====================

class TestDatabaseCRUD:
    """测试数据库模式下的正常 CRUD 操作。"""

    def test_add_document_db(self, fresh_db):
        """数据库模式: 添加文档返回正整数 ID。"""
        doc_id = fresh_db.add_document(
            "/test/doc.pdf", "doc.pdf", "pdf", "hash123", {"author": "test"},
        )
        assert doc_id > 0
        assert fresh_db.get_document_count() == 1

    def test_add_document_auto_filename_db(self, fresh_db):
        """数据库模式: source_path 非空时自动提取 filename。"""
        fresh_db.add_document("/path/to/file.pdf")
        docs = fresh_db.get_all_documents()
        assert any(d["filename"] == "file.pdf" for d in docs)

    def test_add_document_with_metadata_db(self, fresh_db):
        """数据库模式: 文档元数据应正确存储与读取。"""
        fresh_db.add_document("/test/doc.pdf", metadata={"author": "李四", "page": 10})
        docs = fresh_db.get_all_documents()
        assert docs[0]["metadata"] == {"author": "李四", "page": 10}

    def test_add_document_empty_source_db(self, fresh_db):
        """数据库模式: 空 source_path 不崩溃。"""
        doc_id = fresh_db.add_document("")
        assert doc_id > 0

    def test_add_chunks_with_objects_db(self, fresh_db, sample_chunks):
        """数据库模式: 添加 Chunk 对象。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        count = fresh_db.add_chunks(doc_id, sample_chunks)
        assert count == len(sample_chunks)
        assert fresh_db.get_chunk_count() == len(sample_chunks)

    def test_add_chunks_with_dicts_db(self, fresh_db):
        """数据库模式: 添加字典切片。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        chunks = [
            _make_chunk_dict("c1", 0, "内容1", 5),
            _make_chunk_dict("c2", 1, "内容2", 5, "heading", {"level": 2}),
        ]
        count = fresh_db.add_chunks(doc_id, chunks)
        assert count == 2

    def test_add_chunks_mixed_types_db(self, fresh_db, make_chunk):
        """数据库模式: 混合 Chunk 对象与字典。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        chunk_obj = make_chunk(content="对象", chunk_id="obj_1", chunk_index=0)
        chunk_dict = _make_chunk_dict("dict_1", 1, "字典")
        count = fresh_db.add_chunks(doc_id, [chunk_obj, chunk_dict])
        assert count == 2

    def test_add_chunks_empty_db(self, fresh_db):
        """数据库模式: 空列表返回 0。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        assert fresh_db.add_chunks(doc_id, []) == 0

    def test_add_chunks_unrecognized_type_db(self, fresh_db):
        """数据库模式: 无法识别的类型被跳过。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        count = fresh_db.add_chunks(doc_id, [123, "string", None])
        assert count == 0

    def test_add_chunks_with_invalid_and_valid_db(self, fresh_db, make_chunk):
        """数据库模式: 有效与无效切片混合时只添加有效项。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        valid = make_chunk(content="有效", chunk_id="v1", chunk_index=0)
        count = fresh_db.add_chunks(doc_id, [valid, 42, "bad"])
        assert count == 1

    def test_get_chunks_db(self, fresh_db, sample_chunks):
        """数据库模式: 查询指定文档的切片。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)
        chunks = fresh_db.get_chunks(doc_id)
        assert len(chunks) == len(sample_chunks)
        indices = [c["chunk_index"] for c in chunks]
        assert indices == sorted(indices)

    def test_get_chunks_db_limit(self, fresh_db, sample_chunks):
        """数据库模式: limit 限制返回数量。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)
        limited = fresh_db.get_chunks(doc_id, limit=2)
        assert len(limited) == 2

    def test_get_chunks_db_nonexistent(self, fresh_db):
        """数据库模式: 查询不存在的文档返回空列表。"""
        assert fresh_db.get_chunks(9999) == []

    def test_get_chunks_db_content_preserved(self, fresh_db, make_chunk):
        """数据库模式: 查询结果内容与元数据完整。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        chunk = make_chunk(content="测试内容", chunk_id="c1", chunk_index=0, metadata={"page": 1})
        fresh_db.add_chunks(doc_id, [chunk])
        result = fresh_db.get_chunks(doc_id)
        assert result[0]["content"] == "测试内容"
        assert result[0]["metadata"] == {"page": 1}
        assert result[0]["structure_type"] == "paragraph"

    def test_get_all_chunks_db(self, fresh_db, sample_chunks):
        """数据库模式: 获取所有切片(含 document_id)。"""
        doc_id1 = fresh_db.add_document("/test/doc1.pdf")
        doc_id2 = fresh_db.add_document("/test/doc2.pdf")
        fresh_db.add_chunks(doc_id1, sample_chunks[:2])
        fresh_db.add_chunks(doc_id2, sample_chunks[2:])

        all_chunks = fresh_db.get_all_chunks()
        assert len(all_chunks) == len(sample_chunks)
        assert "document_id" in all_chunks[0]

    def test_get_all_chunks_db_empty(self, fresh_db):
        """数据库模式: 无切片时返回空列表。"""
        assert fresh_db.get_all_chunks() == []

    def test_get_all_documents_db(self, fresh_db):
        """数据库模式: 获取所有文档。"""
        fresh_db.add_document("/test/a.pdf", "a.pdf", "pdf", "hash_a", {"k": "v"})
        fresh_db.add_document("/test/b.pdf", "b.pdf", "pdf", "hash_b")

        docs = fresh_db.get_all_documents()
        assert len(docs) == 2
        assert docs[0]["metadata"] == {"k": "v"}
        assert docs[1]["metadata"] == {}

    def test_get_all_documents_db_empty(self, fresh_db):
        """数据库模式: 无文档时返回空列表。"""
        assert fresh_db.get_all_documents() == []

    def test_delete_document_db_cascade(self, fresh_db, sample_chunks):
        """数据库模式: 删除文档时级联删除切片。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)

        result = fresh_db.delete_document(doc_id)
        assert result is True
        assert fresh_db.get_document_count() == 0
        assert fresh_db.get_chunk_count() == 0

    def test_delete_document_db_nonexistent(self, fresh_db):
        """数据库模式: 删除不存在的文档返回 False。"""
        assert fresh_db.delete_document(9999) is False

    def test_delete_document_db_preserves_others(self, fresh_db, sample_chunks):
        """数据库模式: 删除一个文档不影响其他文档。"""
        doc_id1 = fresh_db.add_document("/test/doc1.pdf")
        doc_id2 = fresh_db.add_document("/test/doc2.pdf")
        fresh_db.add_chunks(doc_id1, sample_chunks[:2])
        fresh_db.add_chunks(doc_id2, sample_chunks[2:])

        fresh_db.delete_document(doc_id1)
        assert fresh_db.get_document_count() == 1
        assert fresh_db.get_chunk_count() == 3  # doc2 的 3 个切片保留

    def test_delete_document_by_source_db(self, fresh_db, sample_chunks):
        """数据库模式: 按来源路径删除文档及切片。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)

        count = fresh_db.delete_document_by_source("/test/doc.pdf")
        assert count == len(sample_chunks)
        assert fresh_db.get_document_count() == 0

    def test_delete_document_by_source_db_nonexistent(self, fresh_db):
        """数据库模式: 删除不存在的来源返回 0。"""
        assert fresh_db.delete_document_by_source("/nonexistent.pdf") == 0

    def test_add_query_history_db(self, fresh_db):
        """数据库模式: 添加查询历史。"""
        qid = fresh_db.add_query_history("什么是 RAG?", "RAG 是检索增强生成。", 0.92, 5, 320)
        assert qid > 0

    def test_add_query_history_db_defaults(self, fresh_db):
        """数据库模式: 使用默认参数添加查询历史。"""
        qid = fresh_db.add_query_history("问题")
        assert qid > 0

    def test_get_query_history_db(self, fresh_db):
        """数据库模式: 查询历史按时间倒序。"""
        for i in range(3):
            fresh_db.add_query_history(f"问题{i}", f"答案{i}", 0.8 + i * 0.05, i + 1, 100 + i * 10)
            time.sleep(0.001)

        history = fresh_db.get_query_history(limit=10)
        assert len(history) == 3
        assert "question" in history[0]
        assert "answer" in history[0]
        assert "confidence" in history[0]
        # 验证倒序(最新的在前)
        assert history[0]["question"] == "问题2"

    def test_get_query_history_db_pagination(self, fresh_db):
        """数据库模式: 查询历史分页。"""
        for i in range(5):
            fresh_db.add_query_history(f"问题{i}", f"答案{i}")
            time.sleep(0.001)

        page1 = fresh_db.get_query_history(limit=2, offset=0)
        page2 = fresh_db.get_query_history(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 2

    def test_get_query_history_db_empty(self, fresh_db):
        """数据库模式: 无历史记录返回空列表。"""
        assert fresh_db.get_query_history() == []

    def test_get_or_cache_embedding_db_miss_then_hit(self, fresh_db):
        """数据库模式: 缓存未命中 → 计算 → 缓存命中。"""
        def compute(text):
            return np.random.rand(1, 64).astype(np.float32)

        text = "测试 Embedding 缓存"
        vec1 = fresh_db.get_or_cache_embedding(text, "model-a", compute)
        assert vec1 is not None

        vec2 = fresh_db.get_or_cache_embedding(text, "model-a")
        assert vec2 is not None
        np.testing.assert_array_equal(vec1, vec2)

    def test_get_or_cache_embedding_db_no_compute(self, fresh_db):
        """数据库模式: 未命中且无 compute_func 返回 None。"""
        assert fresh_db.get_or_cache_embedding("未缓存", "model-x") is None

    def test_get_or_cache_embedding_db_compute_exception(self, fresh_db):
        """数据库模式: compute_func 抛异常返回 None。"""
        def compute(text):
            raise RuntimeError("计算失败")

        result = fresh_db.get_or_cache_embedding("文本", "model-a", compute)
        assert result is None

    def test_get_or_cache_embedding_db_compute_returns_none(self, fresh_db):
        """数据库模式: compute_func 返回 None 时不缓存。"""
        result = fresh_db.get_or_cache_embedding("文本", "model-a", lambda x: None)
        assert result is None
        assert fresh_db.get_or_cache_embedding("文本", "model-a") is None

    def test_get_or_cache_embedding_db_different_models(self, fresh_db):
        """数据库模式: 不同模型名的缓存应隔离。"""
        def compute(text):
            return np.ones((1, 4), dtype=np.float32)

        text = "测试文本"
        fresh_db.get_or_cache_embedding(text, "model-a", compute)
        result = fresh_db.get_or_cache_embedding(text, "model-b")
        assert result is None

    def test_get_or_cache_embedding_db_1d_vector(self, fresh_db):
        """数据库模式: 一维向量首次返回原向量,缓存命中后返回 (1, dim)。"""
        def compute(text):
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        vec1 = fresh_db.get_or_cache_embedding("text", "model", compute)
        assert vec1 is not None
        assert vec1.shape == (3,)  # 首次返回原始一维向量

        vec2 = fresh_db.get_or_cache_embedding("text", "model")
        assert vec2.shape == (1, 3)  # 缓存命中后反序列化为 (1, dim)
        np.testing.assert_array_equal(vec1.flatten(), vec2.flatten())

    def test_clear_all_chunks_db(self, fresh_db, sample_chunks):
        """数据库模式: 清除所有切片。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)
        count = fresh_db.clear_all_chunks()
        assert count == len(sample_chunks)
        assert fresh_db.get_chunk_count() == 0

    def test_clear_all_documents_db(self, fresh_db):
        """数据库模式: 清除所有文档。"""
        fresh_db.add_document("/test/a.pdf")
        fresh_db.add_document("/test/b.pdf")
        count = fresh_db.clear_all_documents()
        assert count == 2
        assert fresh_db.get_document_count() == 0

    def test_clear_all_query_history_db(self, fresh_db):
        """数据库模式: 清除所有查询历史。"""
        fresh_db.add_query_history("q1", "a1")
        fresh_db.add_query_history("q2", "a2")
        count = fresh_db.clear_all_query_history()
        assert count == 2
        assert len(fresh_db.get_query_history()) == 0


# ==================== 事务管理测试 ====================

class TestTransaction:
    """测试 _transaction 上下文管理器。"""

    def test_transaction_commit(self, fresh_db):
        """_transaction 正常执行时提交事务。"""
        with fresh_db._transaction():
            fresh_db._conn.execute(
                "INSERT INTO documents (source_path, created_at, updated_at) VALUES (?, ?, ?)",
                ("test", "2024-01-01", "2024-01-01"),
            )
        count = fresh_db._conn.execute(
            "SELECT COUNT(*) as cnt FROM documents"
        ).fetchone()["cnt"]
        assert count == 1

    def test_transaction_rollback(self, fresh_db):
        """_transaction 异常时回滚事务。"""
        try:
            with fresh_db._transaction():
                fresh_db._conn.execute(
                    "INSERT INTO documents (source_path, created_at, updated_at) VALUES (?, ?, ?)",
                    ("test", "2024-01-01", "2024-01-01"),
                )
                raise ValueError("模拟异常")
        except ValueError:
            pass

        count = fresh_db._conn.execute(
            "SELECT COUNT(*) as cnt FROM documents"
        ).fetchone()["cnt"]
        assert count == 0


# ==================== 数据库异常处理测试 ====================

class TestDBExceptionHandling:
    """测试数据库模式下的异常处理(优雅降级)。"""

    def test_add_document_exception(self, fresh_db):
        """add_document 异常时返回 -1。"""
        with _failing_conn(fresh_db):
            assert fresh_db.add_document("/test/doc.pdf") == -1

    def test_add_chunks_exception(self, fresh_db):
        """add_chunks 异常时返回 0(execute 失败导致 BEGIN 失败)。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        chunks = [_make_chunk_dict("c1", 0, "内容")]
        with _failing_conn(fresh_db):
            assert fresh_db.add_chunks(doc_id, chunks) == 0

    def test_add_chunks_executemany_exception(self, fresh_db):
        """add_chunks: executemany 失败时返回 0(BEGIN/ROLLBACK 正常)。"""
        doc_id = fresh_db.add_document("/test/doc.pdf")
        chunks = [_make_chunk_dict("c1", 0, "内容")]
        with _failing_conn(fresh_db, execute_fails=False, executemany_fails=True):
            assert fresh_db.add_chunks(doc_id, chunks) == 0

    def test_get_chunks_exception(self, fresh_db):
        """get_chunks 异常时返回空列表。"""
        with _failing_conn(fresh_db):
            assert fresh_db.get_chunks(1) == []

    def test_get_all_chunks_exception(self, fresh_db):
        """get_all_chunks 异常时返回空列表。"""
        with _failing_conn(fresh_db):
            assert fresh_db.get_all_chunks() == []

    def test_get_all_documents_exception(self, fresh_db):
        """get_all_documents 异常时返回空列表。"""
        with _failing_conn(fresh_db):
            assert fresh_db.get_all_documents() == []

    def test_delete_document_exception(self, fresh_db):
        """delete_document 异常时返回 False。"""
        with _failing_conn(fresh_db):
            assert fresh_db.delete_document(1) is False

    def test_delete_document_by_source_exception(self, fresh_db):
        """delete_document_by_source 异常时返回 0。"""
        with _failing_conn(fresh_db):
            assert fresh_db.delete_document_by_source("/test/doc.pdf") == 0

    def test_add_query_history_exception(self, fresh_db):
        """add_query_history 异常时返回 -1。"""
        with _failing_conn(fresh_db):
            assert fresh_db.add_query_history("问题") == -1

    def test_get_query_history_exception(self, fresh_db):
        """get_query_history 异常时返回空列表。"""
        with _failing_conn(fresh_db):
            assert fresh_db.get_query_history() == []

    def test_get_count_exception(self, fresh_db):
        """_get_count 异常时返回 0。"""
        with _failing_conn(fresh_db):
            assert fresh_db.get_document_count() == 0
            assert fresh_db.get_chunk_count() == 0

    def test_clear_all_table_exception(self, fresh_db):
        """_clear_all_table 异常时返回 0。"""
        with _failing_conn(fresh_db):
            assert fresh_db.clear_all_chunks() == 0

    def test_get_cached_embedding_exception(self, fresh_db):
        """_get_cached_embedding 异常时返回 None。"""
        with _failing_conn(fresh_db):
            assert fresh_db._get_cached_embedding("hash", "model") is None

    def test_cache_embedding_exception(self, fresh_db):
        """_cache_embedding 异常时静默失败(不崩溃)。"""
        vec = np.array([[1.0, 2.0]], dtype=np.float32)
        with _failing_conn(fresh_db):
            fresh_db._cache_embedding("hash", vec, "model")  # 不应抛出异常


# ==================== 属性与工具方法测试 ====================

class TestPropertiesAndUtilities:
    """测试属性、计数方法、close、reset_instance 等。"""

    def test_is_memory_mode_false(self, fresh_db):
        """数据库模式: is_memory_mode 为 False。"""
        assert fresh_db.is_memory_mode is False

    def test_is_memory_mode_true(self, mem_db):
        """内存模式: is_memory_mode 为 True。"""
        assert mem_db.is_memory_mode is True

    def test_db_path_property_db_mode(self, fresh_db, tmp_db_path):
        """数据库模式: db_path 返回初始化路径。"""
        assert fresh_db.db_path == tmp_db_path

    def test_db_path_property_mem_mode(self, mem_db):
        """内存模式: db_path 返回初始化时传入的路径。"""
        assert mem_db.db_path == "memory_mode_test.db"

    def test_get_document_count_db(self, fresh_db):
        """数据库模式: get_document_count 返回正确数量。"""
        assert fresh_db.get_document_count() == 0
        fresh_db.add_document("/test/a.pdf")
        fresh_db.add_document("/test/b.pdf")
        assert fresh_db.get_document_count() == 2

    def test_get_chunk_count_db(self, fresh_db, sample_chunks):
        """数据库模式: get_chunk_count 返回正确数量。"""
        assert fresh_db.get_chunk_count() == 0
        doc_id = fresh_db.add_document("/test/doc.pdf")
        fresh_db.add_chunks(doc_id, sample_chunks)
        assert fresh_db.get_chunk_count() == len(sample_chunks)

    def test_close(self, fresh_db):
        """close 关闭连接,_conn 置为 None。"""
        fresh_db.close()
        assert fresh_db._conn is None

    def test_close_exception(self, fresh_db):
        """close 时 conn.close() 抛异常也不崩溃。"""
        with _failing_conn(fresh_db, execute_fails=False, close_fails=True):
            fresh_db.close()  # 不应抛出异常
            assert fresh_db._conn is None

    def test_close_already_closed(self, fresh_db):
        """close 已关闭的连接不崩溃。"""
        fresh_db.close()
        fresh_db.close()  # 第二次关闭不应抛出异常

    def test_close_no_connection(self, mem_db):
        """内存模式: close 无连接时不崩溃。"""
        mem_db.close()  # _conn 已为 None

    def test_reset_instance(self, tmp_db_path):
        """reset_instance 重置单例,允许重新创建。"""
        DatabaseManager.reset_instance()
        db1 = DatabaseManager(tmp_db_path)
        assert DatabaseManager._instance is db1

        DatabaseManager.reset_instance()
        assert DatabaseManager._instance is None

        db2 = DatabaseManager(tmp_db_path)
        assert DatabaseManager._instance is db2
        assert db1 is not db2  # 新实例

        db2.close()
        DatabaseManager.reset_instance()

    def test_init_database_natural_fallback(self, tmp_path):
        """_init_database 失败时自动降级为内存模式(模拟 sqlite3.connect 异常)。"""
        DatabaseManager.reset_instance()
        from rag_pipeline.storage import database as db_module

        with patch.object(
            db_module.sqlite3, "connect",
            side_effect=sqlite3.OperationalError("模拟数据库不可用"),
        ):
            db = DatabaseManager(str(tmp_path / "test.db"))

        assert db.is_memory_mode is True
        assert db._conn is None

        # 验证内存模式功能正常
        doc_id = db.add_document("/test/doc.pdf")
        assert doc_id >= 1

        db.close()
        DatabaseManager.reset_instance()

    def test_singleton_returns_same_instance(self, tmp_db_path):
        """单例模式: 多次构造返回同一实例。"""
        DatabaseManager.reset_instance()
        db1 = DatabaseManager(tmp_db_path)
        db2 = DatabaseManager(tmp_db_path)
        assert db1 is db2
        db1.close()
        DatabaseManager.reset_instance()


# ==================== 异步数据库管理器测试 ====================

@pytest.mark.skipif(not _HAS_AIOSQLITE, reason="aiosqlite 未安装,跳过异步测试")
class TestAioDatabaseManager:
    """测试 AioDatabaseManager 异步管理器(需安装 aiosqlite)。"""

    @pytest.fixture
    def aio_db(self, tmp_db_path):
        """异步数据库管理器(每个测试独立)。"""
        db = AioDatabaseManager(tmp_db_path)
        asyncio.run(db.initialize())
        yield db
        asyncio.run(db.close())

    def test_aio_initialize(self, tmp_db_path):
        """异步: initialize 成功建表。"""
        db = AioDatabaseManager(tmp_db_path)
        asyncio.run(db.initialize())
        assert db._conn is not None
        asyncio.run(db.close())

    def test_aio_add_document(self, aio_db):
        """异步: 添加文档。"""
        async def _test():
            doc_id = await aio_db.add_document(
                "/test/doc.pdf", "doc.pdf", "pdf", "hash", {"k": "v"},
            )
            assert doc_id > 0
        asyncio.run(_test())

    def test_aio_add_document_auto_filename(self, aio_db):
        """异步: 自动提取 filename。"""
        async def _test():
            doc_id = await aio_db.add_document("/path/to/file.pdf")
            assert doc_id > 0
        asyncio.run(_test())

    def test_aio_add_chunks_and_get(self, aio_db, sample_chunks):
        """异步: 添加切片并查询。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            count = await aio_db.add_chunks(doc_id, sample_chunks)
            assert count == len(sample_chunks)

            chunks = await aio_db.get_chunks(doc_id)
            assert len(chunks) == len(sample_chunks)
            indices = [c["chunk_index"] for c in chunks]
            assert indices == sorted(indices)
        asyncio.run(_test())

    def test_aio_add_chunks_empty(self, aio_db):
        """异步: 空切片列表返回 0。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            count = await aio_db.add_chunks(doc_id, [])
            assert count == 0
        asyncio.run(_test())

    def test_aio_add_chunks_with_dicts(self, aio_db):
        """异步: 添加字典切片。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            chunks = [
                _make_chunk_dict("c1", 0, "内容1"),
                _make_chunk_dict("c2", 1, "内容2"),
            ]
            count = await aio_db.add_chunks(doc_id, chunks)
            assert count == 2
        asyncio.run(_test())

    def test_aio_add_chunks_unrecognized_type(self, aio_db):
        """异步: 无法识别的类型被跳过。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            count = await aio_db.add_chunks(doc_id, [123, "string"])
            assert count == 0
        asyncio.run(_test())

    def test_aio_get_chunks_limit(self, aio_db, sample_chunks):
        """异步: limit 限制返回数量。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            await aio_db.add_chunks(doc_id, sample_chunks)
            limited = await aio_db.get_chunks(doc_id, limit=2)
            assert len(limited) == 2
        asyncio.run(_test())

    def test_aio_get_chunks_nonexistent(self, aio_db):
        """异步: 查询不存在的文档返回空列表。"""
        async def _test():
            chunks = await aio_db.get_chunks(9999)
            assert chunks == []
        asyncio.run(_test())

    def test_aio_get_chunks_metadata_preserved(self, aio_db):
        """异步: 查询结果元数据完整。"""
        async def _test():
            doc_id = await aio_db.add_document("/test/doc.pdf")
            chunks = [_make_chunk_dict("c1", 0, "内容", metadata={"page": 1})]
            await aio_db.add_chunks(doc_id, chunks)
            result = await aio_db.get_chunks(doc_id)
            assert result[0]["metadata"] == {"page": 1}
        asyncio.run(_test())

    def test_aio_close(self, tmp_db_path):
        """异步: close 关闭连接。"""
        db = AioDatabaseManager(tmp_db_path)
        asyncio.run(db.initialize())
        asyncio.run(db.close())
        assert db._conn is None


# ==================== 独立测试函数 ====================

def test_aio_database_manager_import_error():
    """未安装 aiosqlite 时实例化 AioDatabaseManager 抛 ImportError。"""
    if _HAS_AIOSQLITE:
        pytest.skip("aiosqlite 已安装,跳过 ImportError 测试")
    with pytest.raises(ImportError, match="aiosqlite"):
        AioDatabaseManager("dummy.db")


def test_aio_database_manager_default_db_path():
    """AioDatabaseManager._get_default_db_path 返回有效路径。"""
    if not _HAS_AIOSQLITE:
        pytest.skip("aiosqlite 未安装")
    path = AioDatabaseManager._get_default_db_path()
    assert isinstance(path, str)
    assert len(path) > 0
