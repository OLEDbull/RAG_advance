# -*- coding: utf-8 -*-
"""
多级缓存管理器高级单元测试
============================
覆盖 ``rag_pipeline/storage/cache.py`` 的完整行为,包括:

- ``_CacheEntry``: 过期检测
- ``CacheManager`` 初始化: 构造参数、Settings 读取与异常降级
- L1 语义响应缓存: set/get、命中与未命中
- L2 Embedding 缓存: set/get、numpy 数组序列化
- L3 检索结果缓存: set/get、列表序列化
- TTL 过期: 惰性淘汰、批量清理
- LRU 淘汰: 条目数上限、字节级内存上限
- 过期清理触发阈值: ``_CLEANUP_THRESHOLD``
- ``_estimate_size``: ndarray / 普通对象 / 异常路径
- ``_cache_bytes``: 全量字节估算
- ``_clear_levels``: 通用清空模板、未知层级
- ``clear_all`` / ``clear_l2_only`` / ``clear_l1_l3`` / ``clear_level``
- ``stats``: 各层统计、命中率、汇总
- ``update_model``: 模型版本切换、旧缓存失效
- ``embedding_model`` 属性
- 线程安全: 多线程并发读写
- 序列化/反序列化: dict / list / numpy array

测试策略:
- 使用短 TTL 与手动修改 ``expire_at`` 模拟过期,避免长时间等待
- 通过 monkeypatch 模拟 Settings 异常与 ``_CLEANUP_THRESHOLD`` 调整
- 多线程并发测试验证锁的正确性

运行: pytest tests/test_cache_advanced.py -v
"""

import sys
import threading
import time

import numpy as np
import pytest

from rag_pipeline.storage.cache import CacheManager, _CacheEntry


# ==================== 公共 Fixture ====================

@pytest.fixture
def cache():
    """提供独立配置的 CacheManager 实例。"""
    return CacheManager(
        embedding_model="test-model",
        ttl_response=3600,
        ttl_embedding=86400,
        ttl_retrieval=1800,
        max_entries=100,
        max_bytes=256 * 1024 * 1024,
    )


@pytest.fixture
def small_cache():
    """小容量缓存,便于测试 LRU 淘汰。"""
    return CacheManager(
        embedding_model="small-model",
        ttl_response=3600,
        ttl_embedding=86400,
        ttl_retrieval=1800,
        max_entries=3,
        max_bytes=256 * 1024 * 1024,
    )


# ==================== _CacheEntry 测试 ====================

class TestCacheEntry:
    """测试 ``_CacheEntry`` 缓存条目。"""

    def test_not_expired(self):
        """未过期的条目。"""
        entry = _CacheEntry("value", ttl=3600)
        assert entry.is_expired() is False
        assert entry.value == "value"

    def test_expired(self):
        """已过期的条目。"""
        entry = _CacheEntry("value", ttl=3600)
        entry.expire_at = time.time() - 1
        assert entry.is_expired() is True

    def test_created_at_set(self):
        """created_at 被正确设置。"""
        entry = _CacheEntry("value", ttl=60)
        assert entry.created_at > 0
        assert entry.expire_at > entry.created_at


# ==================== 初始化与配置测试 ====================

class TestCacheManagerInit:
    """测试 ``CacheManager`` 初始化与配置读取。"""

    def test_init_with_explicit_params(self):
        """显式参数优先于 Settings。"""
        cm = CacheManager(
            embedding_model="custom-model",
            ttl_response=100,
            ttl_embedding=200,
            ttl_retrieval=300,
            max_entries=50,
            max_bytes=1024,
        )
        assert cm.embedding_model == "custom-model"
        assert cm._ttl_response == 100
        assert cm._ttl_embedding == 200
        assert cm._ttl_retrieval == 300
        assert cm._max_entries == 50
        assert cm._max_bytes == 1024

    def test_init_default_ttls(self):
        """未指定参数时使用默认 TTL。"""
        cm = CacheManager(embedding_model="m")
        assert cm._ttl_response == CacheManager.DEFAULT_TTL_RESPONSE
        assert cm._ttl_embedding == CacheManager.DEFAULT_TTL_EMBEDDING
        assert cm._ttl_retrieval == CacheManager.DEFAULT_TTL_RETRIEVAL

    def test_get_model_from_settings_exception(self, monkeypatch):
        """Settings 读取异常时降级为 default(覆盖 lines 165-169)。"""
        import rag_pipeline.config as config_module

        def failing_get_settings():
            raise RuntimeError("Settings unavailable")

        monkeypatch.setattr(config_module, "get_settings", failing_get_settings)
        cm = CacheManager()
        assert cm.embedding_model == "default"

    def test_get_ttl_from_settings_exception(self, monkeypatch):
        """Settings TTL 读取异常时使用默认值(覆盖 lines 174-178)。"""
        import rag_pipeline.config as config_module

        original_get_settings = config_module.get_settings
        call_count = {"n": 0}

        def failing_get_settings():
            call_count["n"] += 1
            if call_count["n"] > 1:
                raise RuntimeError("Settings unavailable")
            return original_get_settings()

        monkeypatch.setattr(config_module, "get_settings", failing_get_settings)
        cm = CacheManager(embedding_model="m")
        assert cm._ttl_response == CacheManager.DEFAULT_TTL_RESPONSE

    def test_embedding_model_property(self, cache):
        """embedding_model 属性返回当前模型(覆盖 line 604)。"""
        assert cache.embedding_model == "test-model"

    def test_make_key_format(self, cache):
        """缓存 key 格式为 {model}:{prefix}:{hash}。"""
        key = cache._make_key("test_text", prefix="L1")
        parts = key.split(":")
        assert parts[0] == "test-model"
        assert parts[1] == "L1"
        assert len(parts[2]) > 0

    def test_make_key_different_texts(self, cache):
        """不同文本生成不同 key。"""
        k1 = cache._make_key("text1", prefix="L1")
        k2 = cache._make_key("text2", prefix="L1")
        assert k1 != k2

    def test_make_key_different_prefixes(self, cache):
        """不同前缀生成不同 key。"""
        k1 = cache._make_key("same_text", prefix="L1")
        k2 = cache._make_key("same_text", prefix="L2")
        assert k1 != k2


# ==================== L1 语义响应缓存测试 ====================

class TestL1ResponseCache:
    """测试 L1 语义响应缓存。"""

    def test_set_and_get(self, cache):
        """写入后读取命中。"""
        response = {"answer": "RAG 是检索增强生成", "confidence": 0.9}
        cache.set_response_cache("什么是 RAG?", response)
        result = cache.get_response_cache("什么是 RAG?")
        assert result == response

    def test_miss(self, cache):
        """未写入的查询返回 None。"""
        result = cache.get_response_cache("不存在的查询")
        assert result is None

    def test_different_queries(self, cache):
        """不同查询互不影响。"""
        cache.set_response_cache("query1", "resp1")
        cache.set_response_cache("query2", "resp2")
        assert cache.get_response_cache("query1") == "resp1"
        assert cache.get_response_cache("query2") == "resp2"

    def test_overwrite(self, cache):
        """同一查询覆盖写入。"""
        cache.set_response_cache("q", "resp1")
        cache.set_response_cache("q", "resp2")
        assert cache.get_response_cache("q") == "resp2"

    def test_stats_hit_miss(self, cache):
        """统计命中与未命中。"""
        cache.set_response_cache("q", "r")
        cache.get_response_cache("q")       # hit
        cache.get_response_cache("miss")    # miss
        stats = cache.stats()
        assert stats["L1_response"]["hits"] == 1
        assert stats["L1_response"]["misses"] == 1
        assert stats["L1_response"]["sets"] == 1


# ==================== L2 Embedding 缓存测试 ====================

class TestL2EmbeddingCache:
    """测试 L2 Embedding 缓存(覆盖 lines 240-241, 251-252)。"""

    def test_set_and_get(self, cache):
        """写入后读取命中。"""
        embedding = np.random.rand(768).astype(np.float32)
        cache.set_embedding_cache("test text", embedding)
        result = cache.get_embedding_cache("test text")
        assert result is not None
        np.testing.assert_array_equal(result, embedding)

    def test_miss(self, cache):
        """未写入的文本返回 None。"""
        result = cache.get_embedding_cache("missing text")
        assert result is None

    def test_different_texts(self, cache):
        """不同文本互不影响。"""
        e1 = np.array([1.0, 2.0, 3.0])
        e2 = np.array([4.0, 5.0, 6.0])
        cache.set_embedding_cache("text1", e1)
        cache.set_embedding_cache("text2", e2)
        np.testing.assert_array_equal(
            cache.get_embedding_cache("text1"), e1
        )
        np.testing.assert_array_equal(
            cache.get_embedding_cache("text2"), e2
        )

    def test_float64_array(self, cache):
        """float64 数组正确缓存。"""
        arr = np.random.rand(128).astype(np.float64)
        cache.set_embedding_cache("f64", arr)
        result = cache.get_embedding_cache("f64")
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, arr)

    def test_overwrite(self, cache):
        """覆盖写入。"""
        e1 = np.array([1.0])
        e2 = np.array([2.0])
        cache.set_embedding_cache("t", e1)
        cache.set_embedding_cache("t", e2)
        result = cache.get_embedding_cache("t")
        np.testing.assert_array_equal(result, e2)

    def test_stats(self, cache):
        """L2 统计正确。"""
        arr = np.array([1.0])
        cache.set_embedding_cache("t", arr)
        cache.get_embedding_cache("t")
        cache.get_embedding_cache("miss")
        stats = cache.stats()
        assert stats["L2_embedding"]["hits"] == 1
        assert stats["L2_embedding"]["misses"] == 1
        assert stats["L2_embedding"]["sets"] == 1


# ==================== L3 检索结果缓存测试 ====================

class TestL3RetrievalCache:
    """测试 L3 检索结果缓存。"""

    def test_set_and_get(self, cache):
        """写入后读取命中。"""
        items = [
            {"chunk_id": "c1", "score": 0.95},
            {"chunk_id": "c2", "score": 0.88},
        ]
        cache.set_retrieval_cache("向量检索", items)
        result = cache.get_retrieval_cache("向量检索")
        assert result == items
        assert len(result) == 2

    def test_miss(self, cache):
        """未写入返回 None。"""
        assert cache.get_retrieval_cache("missing") is None

    def test_empty_list(self, cache):
        """空列表可缓存。"""
        cache.set_retrieval_cache("empty", [])
        result = cache.get_retrieval_cache("empty")
        assert result == []

    def test_overwrite(self, cache):
        """覆盖写入。"""
        cache.set_retrieval_cache("q", [{"id": 1}])
        cache.set_retrieval_cache("q", [{"id": 2}])
        result = cache.get_retrieval_cache("q")
        assert result == [{"id": 2}]


# ==================== TTL 过期测试 ====================

class TestTTLExpiration:
    """测试 TTL 过期机制(覆盖 lines 313-317)。"""

    def test_expired_entry_returns_none(self, cache):
        """过期条目返回 None 并被淘汰。"""
        cache.set_response_cache("q", "r")
        # 手动过期
        key = cache._make_key("q", prefix="L1")
        cache._response_cache[key].expire_at = time.time() - 1

        result = cache.get_response_cache("q")
        assert result is None
        # 过期条目应被删除
        assert key not in cache._response_cache

    def test_expired_increases_evictions(self, cache):
        """过期淘汰增加 evictions 统计。"""
        cache.set_response_cache("q", "r")
        key = cache._make_key("q", prefix="L1")
        cache._response_cache[key].expire_at = time.time() - 1

        cache.get_response_cache("q")
        stats = cache.stats()
        assert stats["L1_response"]["evictions"] >= 1

    def test_expired_increases_misses(self, cache):
        """过期条目也计入 misses。"""
        cache.set_response_cache("q", "r")
        key = cache._make_key("q", prefix="L1")
        cache._response_cache[key].expire_at = time.time() - 1

        cache.get_response_cache("q")
        stats = cache.stats()
        assert stats["L1_response"]["misses"] >= 1

    def test_l2_expiration(self, cache):
        """L2 缓存过期。"""
        arr = np.array([1.0])
        cache.set_embedding_cache("t", arr)
        key = cache._make_key("t", prefix="L2")
        cache._embedding_cache[key].expire_at = time.time() - 1

        assert cache.get_embedding_cache("t") is None

    def test_l3_expiration(self, cache):
        """L3 缓存过期。"""
        cache.set_retrieval_cache("q", [{"id": 1}])
        key = cache._make_key("q", prefix="L3")
        cache._retrieval_cache[key].expire_at = time.time() - 1

        assert cache.get_retrieval_cache("q") is None

    def test_not_expired_still_accessible(self, cache):
        """未过期条目仍可访问。"""
        cache.set_response_cache("q", "r")
        result = cache.get_response_cache("q")
        assert result == "r"

    def test_bytes_decrement_on_expiry(self, cache):
        """过期淘汰时字节计数器同步扣减。"""
        arr = np.zeros(100, dtype=np.float64)  # 800 bytes
        cache.set_embedding_cache("t", arr)
        bytes_before = cache._bytes_used["l2"]

        key = cache._make_key("t", prefix="L2")
        cache._embedding_cache[key].expire_at = time.time() - 1
        cache.get_embedding_cache("t")

        bytes_after = cache._bytes_used["l2"]
        assert bytes_after == bytes_before - arr.nbytes


# ==================== LRU 淘汰测试 ====================

class TestLRUEviction:
    """测试 LRU 淘汰策略(覆盖 lines 353-354, 364-366, 370-372)。"""

    def test_max_entries_eviction(self, small_cache):
        """超过最大条目数时淘汰最旧条目(覆盖 lines 364-366)。"""
        for i in range(5):
            small_cache.set_response_cache(f"q{i}", f"r{i}")

        stats = small_cache.stats()
        assert stats["L1_response"]["size"] == 3
        assert stats["L1_response"]["evictions"] == 2

    def test_lru_order_on_access(self, small_cache):
        """访问后 LRU 顺序更新,最久未访问的先淘汰。"""
        small_cache.set_response_cache("q0", "r0")
        small_cache.set_response_cache("q1", "r1")
        small_cache.set_response_cache("q2", "r2")

        # 访问 q0,使其成为最近使用
        small_cache.get_response_cache("q0")

        # 添加 q3,应淘汰 q1(最久未使用)
        small_cache.set_response_cache("q3", "r3")

        assert small_cache.get_response_cache("q0") == "r0"
        assert small_cache.get_response_cache("q1") is None  # 被淘汰
        assert small_cache.get_response_cache("q2") == "r2"
        assert small_cache.get_response_cache("q3") == "r3"

    def test_overwrite_decrements_bytes(self, cache):
        """覆盖写入时旧条目字节被扣减(覆盖 lines 353-354)。"""
        arr1 = np.zeros(100, dtype=np.float64)  # 800 bytes
        cache.set_embedding_cache("t", arr1)
        bytes_before = cache._bytes_used["l2"]

        arr2 = np.zeros(50, dtype=np.float64)  # 400 bytes
        cache.set_embedding_cache("t", arr2)
        bytes_after = cache._bytes_used["l2"]

        assert bytes_after == arr2.nbytes
        assert bytes_after < bytes_before

    def test_max_bytes_eviction(self):
        """超过字节上限时淘汰(覆盖 lines 370-372)。"""
        cm = CacheManager(
            embedding_model="bytes-test",
            max_entries=100,
            max_bytes=200,  # 非常小的字节限制
        )
        # numpy 数组 800 字节,远超 max_bytes
        arr = np.zeros(100, dtype=np.float64)
        cm.set_embedding_cache("t", arr)

        # 应被立即淘汰
        stats = cm.stats()
        assert stats["L2_embedding"]["evictions"] >= 1

    def test_max_bytes_multiple_evictions(self):
        """连续超字节限制淘汰多个条目。"""
        cm = CacheManager(
            embedding_model="multi-bytes",
            max_entries=100,
            max_bytes=300,
        )
        # 每个数组 800 字节
        for i in range(5):
            cm.set_embedding_cache(f"t{i}", np.zeros(100, dtype=np.float64))

        stats = cm.stats()
        # 应有多次淘汰
        assert stats["L2_embedding"]["evictions"] > 0


# ==================== 过期清理触发测试 ====================

class TestCleanupExpired:
    """测试过期清理(覆盖 lines 376, 393-404)。"""

    def test_cleanup_expired_removes_entries(self, cache):
        """_cleanup_expired 清除所有过期条目(覆盖 lines 393-404)。"""
        cache.set_response_cache("q1", "r1")
        cache.set_response_cache("q2", "r2")
        cache.set_response_cache("q3", "r3")

        # 过期 q1 和 q2
        for q in ("q1", "q2"):
            key = cache._make_key(q, prefix="L1")
            cache._response_cache[key].expire_at = time.time() - 1

        count = cache._cleanup_expired(cache._response_cache, "l1")
        assert count == 2
        assert len(cache._response_cache) == 1

    def test_cleanup_no_expired(self, cache):
        """无过期条目时返回 0。"""
        cache.set_response_cache("q", "r")
        count = cache._cleanup_expired(cache._response_cache, "l1")
        assert count == 0

    def test_cleanup_increases_evictions(self, cache):
        """清理增加 evictions 统计。"""
        cache.set_response_cache("q", "r")
        key = cache._make_key("q", prefix="L1")
        cache._response_cache[key].expire_at = time.time() - 1

        cache._cleanup_expired(cache._response_cache, "l1")
        stats = cache.stats()
        assert stats["L1_response"]["evictions"] >= 1

    def test_cleanup_bytes_decrement(self, cache):
        """清理时字节计数器同步扣减。"""
        arr = np.zeros(100, dtype=np.float64)
        cache.set_embedding_cache("t", arr)
        bytes_before = cache._bytes_used["l2"]

        key = cache._make_key("t", prefix="L2")
        cache._embedding_cache[key].expire_at = time.time() - 1
        cache._cleanup_expired(cache._embedding_cache, "l2")

        assert cache._bytes_used["l2"] == bytes_before - arr.nbytes

    def test_cleanup_threshold_trigger(self, monkeypatch):
        """达到阈值时触发过期清理(覆盖 line 376)。"""
        monkeypatch.setattr(CacheManager, "_CLEANUP_THRESHOLD", 3)

        cm = CacheManager(
            embedding_model="threshold-test",
            max_entries=100,
            max_bytes=256 * 1024 * 1024,
        )
        # 添加 5 个条目
        for i in range(5):
            cm.set_response_cache(f"q{i}", f"r{i}")

        # 过期前 3 个
        for i in range(3):
            key = cm._make_key(f"q{i}", prefix="L1")
            cm._response_cache[key].expire_at = time.time() - 1

        # 添加第 6 个,触发清理(当前 5 个 > threshold 3)
        cm.set_response_cache("q5", "r5")

        # 过期条目应被清理
        for i in range(3):
            assert cm.get_response_cache(f"q{i}") is None
        # 非过期条目仍在
        assert cm.get_response_cache("q3") == "r3"
        assert cm.get_response_cache("q4") == "r4"
        assert cm.get_response_cache("q5") == "r5"


# ==================== _estimate_size 测试 ====================

class TestEstimateSize:
    """测试 ``_estimate_size`` 字节估算(覆盖 lines 421, 423-425)。"""

    def test_ndarray_size(self, cache):
        """numpy 数组使用 nbytes(覆盖 line 421)。"""
        arr = np.zeros(100, dtype=np.float64)
        size = cache._estimate_size(arr)
        assert size == 800  # 100 * 8

    def test_string_size(self, cache):
        """字符串使用 sys.getsizeof。"""
        s = "hello world"
        size = cache._estimate_size(s)
        assert size == sys.getsizeof(s)

    def test_int_size(self, cache):
        """整数使用 sys.getsizeof。"""
        size = cache._estimate_size(42)
        assert size == sys.getsizeof(42)

    def test_list_size(self, cache):
        """列表使用 sys.getsizeof。"""
        lst = [1, 2, 3]
        size = cache._estimate_size(lst)
        assert size == sys.getsizeof(lst)

    def test_exception_returns_zero(self, cache):
        """估算异常时返回 0(覆盖 lines 423-425)。"""
        class BadObject:
            def __sizeof__(self):
                raise RuntimeError("bad object")

        size = cache._estimate_size(BadObject())
        assert size == 0

    def test_dict_size(self, cache):
        """字典使用 sys.getsizeof。"""
        d = {"key": "value"}
        size = cache._estimate_size(d)
        assert size == sys.getsizeof(d)


# ==================== _cache_bytes 测试 ====================

class TestCacheBytes:
    """测试 ``_cache_bytes`` 全量字节估算(覆盖 line 441)。"""

    def test_empty_cache_bytes(self, cache):
        """空缓存字节为 0。"""
        assert cache._cache_bytes(cache._response_cache) == 0

    def test_with_entries(self, cache):
        """有条目时返回总字节数。"""
        cache.set_response_cache("q1", "r1")
        cache.set_response_cache("q2", "r2")
        total = cache._cache_bytes(cache._response_cache)
        assert total > 0

    def test_with_ndarray(self, cache):
        """numpy 数组字节正确统计。"""
        arr = np.zeros(50, dtype=np.float64)  # 400 bytes
        cache.set_embedding_cache("t", arr)
        total = cache._cache_bytes(cache._embedding_cache)
        assert total >= arr.nbytes


# ==================== 清空操作测试 ====================

class TestClearOperations:
    """测试各级清空操作(覆盖 lines 467, 486-488, 506-518)。"""

    def test_clear_all(self, cache):
        """清空所有层级缓存。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.set_retrieval_cache("q2", [{"id": 1}])

        cache.clear_all()

        assert cache.get_response_cache("q1") is None
        assert cache.get_embedding_cache("t1") is None
        assert cache.get_retrieval_cache("q2") is None

    def test_clear_all_stats(self, cache):
        """清空后统计为零。"""
        cache.set_response_cache("q1", "r1")
        cache.clear_all()
        stats = cache.stats()
        assert stats["L1_response"]["size"] == 0
        assert stats["L2_embedding"]["size"] == 0
        assert stats["L3_retrieval"]["size"] == 0

    def test_clear_all_resets_bytes(self, cache):
        """清空后字节计数器归零。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.clear_all()
        assert cache._bytes_used["l1"] == 0
        assert cache._bytes_used["l2"] == 0
        assert cache._bytes_used["l3"] == 0

    def test_clear_l2_only(self, cache):
        """仅清除 L2 缓存(覆盖 lines 486-488)。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.set_retrieval_cache("q2", [{"id": 1}])

        cache.clear_l2_only()

        assert cache.get_response_cache("q1") == "r1"
        assert cache.get_embedding_cache("t1") is None
        assert cache.get_retrieval_cache("q2") == [{"id": 1}]

    def test_clear_l1_l3(self, cache):
        """清除 L1 和 L3,保留 L2。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.set_retrieval_cache("q2", [{"id": 1}])

        cache.clear_l1_l3()

        assert cache.get_response_cache("q1") is None
        np.testing.assert_array_equal(
            cache.get_embedding_cache("t1"), np.array([1.0])
        )
        assert cache.get_retrieval_cache("q2") is None

    def test_clear_level_l1(self, cache):
        """通过 clear_level 清除 L1(覆盖 lines 506-518)。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))

        cache.clear_level("l1")
        assert cache.get_response_cache("q1") is None
        np.testing.assert_array_equal(
            cache.get_embedding_cache("t1"), np.array([1.0])
        )

    def test_clear_level_response_alias(self, cache):
        """clear_level 支持 response 别名。"""
        cache.set_response_cache("q1", "r1")
        cache.clear_level("response")
        assert cache.get_response_cache("q1") is None

    def test_clear_level_l2(self, cache):
        """通过 clear_level 清除 L2。"""
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.set_response_cache("q1", "r1")

        cache.clear_level("l2")
        assert cache.get_embedding_cache("t1") is None
        assert cache.get_response_cache("q1") == "r1"

    def test_clear_level_embedding_alias(self, cache):
        """clear_level 支持 embedding 别名。"""
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.clear_level("embedding")
        assert cache.get_embedding_cache("t1") is None

    def test_clear_level_l3(self, cache):
        """通过 clear_level 清除 L3。"""
        cache.set_retrieval_cache("q1", [{"id": 1}])
        cache.set_response_cache("q2", "r2")

        cache.clear_level("l3")
        assert cache.get_retrieval_cache("q1") is None
        assert cache.get_response_cache("q2") == "r2"

    def test_clear_level_retrieval_alias(self, cache):
        """clear_level 支持 retrieval 别名。"""
        cache.set_retrieval_cache("q1", [{"id": 1}])
        cache.clear_level("retrieval")
        assert cache.get_retrieval_cache("q1") is None

    def test_clear_level_unknown(self, cache):
        """清除未知层级时记录警告但不报错。"""
        cache.set_response_cache("q1", "r1")
        cache.clear_level("unknown_level")
        # 原有缓存不受影响
        assert cache.get_response_cache("q1") == "r1"

    def test_clear_level_case_insensitive(self, cache):
        """clear_level 大小写不敏感。"""
        cache.set_response_cache("q1", "r1")
        cache.clear_level("L1")
        assert cache.get_response_cache("q1") is None

    def test_clear_levels_unknown_continues(self, cache):
        """_clear_levels 遇到未知层级时跳过(覆盖 line 467)。"""
        counts = cache._clear_levels(["l1", "l4", "l3"])
        assert "l1" in counts
        assert "l4" not in counts
        assert "l3" in counts


# ==================== 统计测试 ====================

class TestStats:
    """测试 ``stats`` 统计信息。"""

    def test_empty_stats(self, cache):
        """空缓存统计。"""
        stats = cache.stats()
        assert stats["L1_response"]["size"] == 0
        assert stats["L2_embedding"]["size"] == 0
        assert stats["L3_retrieval"]["size"] == 0
        assert stats["L1_response"]["hits"] == 0
        assert stats["L1_response"]["misses"] == 0
        assert stats["L1_response"]["hit_rate"] == 0.0

    def test_hit_rate_calculation(self, cache):
        """命中率计算。"""
        cache.set_response_cache("q", "r")
        cache.get_response_cache("q")    # hit
        cache.get_response_cache("q")    # hit
        cache.get_response_cache("miss")  # miss

        stats = cache.stats()
        assert stats["L1_response"]["hits"] == 2
        assert stats["L1_response"]["misses"] == 1
        # 2/3 * 100 = 66.67
        assert stats["L1_response"]["hit_rate"] == 66.67

    def test_summary(self, cache):
        """汇总统计。"""
        cache.set_response_cache("q1", "r1")
        cache.set_embedding_cache("t1", np.array([1.0]))
        cache.set_retrieval_cache("q2", [{"id": 1}])

        stats = cache.stats()
        summary = stats["summary"]
        assert summary["total_size"] == 3
        assert summary["embedding_model"] == "test-model"
        assert "L1_response" in summary["ttl"]
        assert "L2_embedding" in summary["ttl"]
        assert "L3_retrieval" in summary["ttl"]

    def test_summary_hit_rate(self, cache):
        """汇总命中率。"""
        cache.set_response_cache("q", "r")
        cache.get_response_cache("q")     # L1 hit
        cache.get_embedding_cache("miss")  # L2 miss

        stats = cache.stats()
        summary = stats["summary"]
        assert summary["total_hits"] == 1
        assert summary["total_misses"] == 1

    def test_max_entries_in_stats(self, cache):
        """统计包含 max_entries 和 max_bytes。"""
        stats = cache.stats()
        assert stats["L1_response"]["max_entries"] == 100
        assert stats["L1_response"]["max_bytes"] == 256 * 1024 * 1024

    def test_bytes_used_in_stats(self, cache):
        """统计包含 bytes_used。"""
        arr = np.zeros(50, dtype=np.float64)  # 400 bytes
        cache.set_embedding_cache("t", arr)
        stats = cache.stats()
        assert stats["L2_embedding"]["bytes_used"] >= 400


# ==================== update_model 测试 ====================

class TestUpdateModel:
    """测试 ``update_model`` 模型版本切换(覆盖 lines 593-596)。"""

    def test_update_model(self, cache):
        """更新模型版本号。"""
        cache.update_model("new-model")
        assert cache.embedding_model == "new-model"

    def test_old_cache_miss_after_update(self, cache):
        """模型切换后旧缓存 key 不匹配,返回 None。"""
        arr = np.array([1.0, 2.0])
        cache.set_embedding_cache("text", arr)
        # 确认写入成功
        assert cache.get_embedding_cache("text") is not None

        cache.update_model("new-model")
        # 旧 key 因模型版本号不匹配,不会命中
        assert cache.get_embedding_cache("text") is None

    def test_old_response_cache_miss_after_update(self, cache):
        """模型切换后 L1 旧缓存也不命中。"""
        cache.set_response_cache("q", "r")
        assert cache.get_response_cache("q") == "r"

        cache.update_model("new-model")
        assert cache.get_response_cache("q") is None

    def test_new_cache_works_after_update(self, cache):
        """模型切换后新缓存正常工作。"""
        cache.update_model("new-model")
        cache.set_embedding_cache("new_text", np.array([1.0]))
        result = cache.get_embedding_cache("new_text")
        assert result is not None
        np.testing.assert_array_equal(result, np.array([1.0]))

    def test_update_model_multiple_times(self, cache):
        """多次更新模型版本。"""
        for i in range(3):
            cache.update_model(f"model-v{i}")
            assert cache.embedding_model == f"model-v{i}"


# ==================== 序列化/反序列化测试 ====================

class TestSerialization:
    """测试缓存值的序列化与反序列化。"""

    def test_dict_value(self, cache):
        """字典值正确缓存与读取。"""
        value = {"key": "value", "num": 42, "nested": {"a": 1}}
        cache.set_response_cache("q", value)
        assert cache.get_response_cache("q") == value

    def test_list_value(self, cache):
        """列表值正确缓存与读取。"""
        value = [1, 2, 3, "four", {"five": 5}]
        cache.set_retrieval_cache("q", value)
        assert cache.get_retrieval_cache("q") == value

    def test_numpy_float32(self, cache):
        """float32 numpy 数组保持精度。"""
        arr = np.random.rand(256).astype(np.float32)
        cache.set_embedding_cache("t", arr)
        result = cache.get_embedding_cache("t")
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, arr)

    def test_numpy_int_array(self, cache):
        """整数 numpy 数组正确缓存。"""
        arr = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        cache.set_embedding_cache("t", arr)
        result = cache.get_embedding_cache("t")
        assert result.dtype == np.int32
        np.testing.assert_array_equal(result, arr)

    def test_nested_dict_list(self, cache):
        """嵌套 dict/list 结构正确缓存。"""
        value = {
            "results": [
                {"id": 1, "score": 0.9},
                {"id": 2, "score": 0.8},
            ],
            "total": 2,
        }
        cache.set_response_cache("q", value)
        assert cache.get_response_cache("q") == value

    def test_none_value(self, cache):
        """None 值可缓存(虽然不推荐)。"""
        cache.set_response_cache("q", None)
        result = cache.get_response_cache("q")
        # None 已缓存,get 返回 None(与 miss 相同)
        # 但 stats 显示 hit
        stats = cache.stats()
        assert stats["L1_response"]["hits"] == 1

    def test_unicode_string(self, cache):
        """Unicode 字符串正确缓存。"""
        value = "你好世界 RAG 検索増強生成"
        cache.set_response_cache("q", value)
        assert cache.get_response_cache("q") == value


# ==================== 线程安全测试 ====================

class TestThreadSafety:
    """测试缓存的线程安全性。"""

    def test_concurrent_set_get(self, cache):
        """多线程并发 set/get 不崩溃。"""
        errors = []
        success_count = {"n": 0}
        lock = threading.Lock()

        def worker(idx):
            try:
                key = f"q{idx}"
                cache.set_response_cache(key, f"r{idx}")
                result = cache.get_response_cache(key)
                if result == f"r{idx}":
                    with lock:
                        success_count["n"] += 1
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert success_count["n"] == 50

    def test_concurrent_different_levels(self, cache):
        """多线程并发操作不同层级缓存。"""
        errors = []

        def l1_worker(idx):
            try:
                cache.set_response_cache(f"q{idx}", f"r{idx}")
                cache.get_response_cache(f"q{idx}")
            except Exception as e:
                errors.append(e)

        def l2_worker(idx):
            try:
                cache.set_embedding_cache(f"t{idx}", np.array([float(idx)]))
                cache.get_embedding_cache(f"t{idx}")
            except Exception as e:
                errors.append(e)

        def l3_worker(idx):
            try:
                cache.set_retrieval_cache(f"r{idx}", [{"id": idx}])
                cache.get_retrieval_cache(f"r{idx}")
            except Exception as e:
                errors.append(e)

        threads = []
        for i in range(10):
            threads.append(threading.Thread(target=l1_worker, args=(i,)))
            threads.append(threading.Thread(target=l2_worker, args=(i,)))
            threads.append(threading.Thread(target=l3_worker, args=(i,)))

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_concurrent_clear_and_set(self, cache):
        """并发 clear 和 set 不崩溃。"""
        errors = []

        def setter(idx):
            try:
                for j in range(20):
                    cache.set_response_cache(f"q{idx}_{j}", f"r{j}")
            except Exception as e:
                errors.append(e)

        def clearer():
            try:
                for _ in range(10):
                    cache.clear_all()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=setter, args=(i,)) for i in range(5)]
        threads.append(threading.Thread(target=clearer))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_concurrent_stats(self, cache):
        """并发读取统计信息不崩溃。"""
        errors = []

        def stat_reader():
            try:
                for _ in range(20):
                    cache.stats()
            except Exception as e:
                errors.append(e)

        def setter():
            try:
                for i in range(20):
                    cache.set_response_cache(f"q{i}", f"r{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=stat_reader) for _ in range(3)]
        threads.append(threading.Thread(target=setter))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
