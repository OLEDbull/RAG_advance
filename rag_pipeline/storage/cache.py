# -*- coding: utf-8 -*-
"""
多级缓存管理器
==============
为 RAG 流水线提供三级内存缓存,加速重复查询与 Embedding 计算。

缓存层级:
- **L1 语义响应缓存**: query 文本 hash → 完整响应 (TTL 1 小时)
- **L2 Embedding 缓存**: text hash → embedding 向量 (TTL 24 小时)
- **L3 检索结果缓存**: query hash → retrieved items (TTL 30 分钟)

特性:
- **纯内存实现**: 基于 dict + TTL,不依赖 Redis,保持轻量
- **线程安全**: 所有读写操作通过 threading.Lock 保护
- **模型版本隔离**: 缓存 key 携带 embedding_model 版本号,换模型自动失效
- **自动过期**: 读取时惰性淘汰过期条目,定期清理避免内存泄漏
- **统计报告**: 提供 hits / misses / evictions 等命中率指标
"""

import hashlib
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rag_pipeline.config import get_logger
from rag_pipeline.core import compute_hash


class _CacheEntry:
    """
    缓存条目(内部使用)。

    封装值与过期时间戳,提供过期检测。

    Attributes:
        value: 缓存的值
        expire_at: 过期时间戳(unix timestamp)
        created_at: 创建时间戳
    """

    __slots__ = ("value", "expire_at", "created_at")

    def __init__(self, value: Any, ttl: int) -> None:
        """
        初始化缓存条目。

        Args:
            value: 缓存值
            ttl: 存活时间(秒)
        """
        self.value = value
        self.expire_at = time.time() + ttl
        self.created_at = time.time()

    def is_expired(self) -> bool:
        """是否已过期。"""
        return time.time() > self.expire_at


class CacheManager:
    """
    多级缓存管理器(L1/L2/L3)。

    提供语义响应、Embedding 向量与检索结果的三级缓存,
    纯内存实现,线程安全,支持 TTL 自动过期与模型版本隔离。

    Usage:
        cache = CacheManager()
        cache.set_response_cache("什么是 RAG?", response_dict)
        resp = cache.get_response_cache("什么是 RAG?")
        cache.set_embedding_cache("text", np.array([...]))
        vec = cache.get_embedding_cache("text")
    """

    # 默认 TTL(秒),可通过构造函数覆盖
    DEFAULT_TTL_RESPONSE = 3600      # L1: 1 小时
    DEFAULT_TTL_EMBEDDING = 86400    # L2: 24 小时
    DEFAULT_TTL_RETRIEVAL = 1800     # L3: 30 分钟

    # 默认容量上限(可通过构造函数或 Settings 覆盖)
    _DEFAULT_MAX_ENTRIES = 5000          # 最大条目数
    _DEFAULT_MAX_BYTES = 256 * 1024 * 1024  # 最大内存 256MB

    # 过期清理触发阈值(条目数超过此值时触发清理)
    _CLEANUP_THRESHOLD = 5000

    def __init__(
        self,
        embedding_model: str = "",
        ttl_response: int = 0,
        ttl_embedding: int = 0,
        ttl_retrieval: int = 0,
        max_entries: int = 0,
        max_bytes: int = 0,
    ) -> None:
        """
        初始化缓存管理器。

        Args:
            embedding_model: Embedding 模型名称,用于缓存 key 版本隔离。
                             为空时从 Settings 读取。
            ttl_response: L1 响应缓存 TTL(秒),为 0 时从配置读取
            ttl_embedding: L2 Embedding 缓存 TTL(秒),为 0 时从配置读取
            ttl_retrieval: L3 检索缓存 TTL(秒),为 0 时从配置读取
            max_entries: 每层最大条目数,为 0 时从配置读取
            max_bytes: 每层最大内存字节,为 0 时从配置读取
        """
        self.logger = get_logger(self.__class__.__name__)
        self._lock = threading.Lock()

        # 模型版本号(用于缓存 key 隔离,换模型自动失效旧缓存)
        self._embedding_model = embedding_model or self._get_model_from_settings()

        # TTL 配置(优先构造参数,其次 Settings,最后默认值)
        self._ttl_response = ttl_response or self._get_ttl_from_settings(
            "cache_ttl_response", self.DEFAULT_TTL_RESPONSE,
        )
        self._ttl_embedding = ttl_embedding or self._get_ttl_from_settings(
            "cache_ttl_embedding", self.DEFAULT_TTL_EMBEDDING,
        )
        self._ttl_retrieval = ttl_retrieval or self._get_ttl_from_settings(
            "cache_ttl_retrieval", self.DEFAULT_TTL_RETRIEVAL,
        )

        # 容量上限(优先构造参数,其次 Settings,最后默认值)
        self._max_entries = max_entries or self._get_ttl_from_settings(
            "cache_max_entries", self._DEFAULT_MAX_ENTRIES,
        )
        self._max_bytes = max_bytes or self._get_ttl_from_settings(
            "cache_max_bytes", self._DEFAULT_MAX_BYTES,
        )

        # 三级缓存存储: key -> _CacheEntry (OrderedDict 支持 LRU)
        self._response_cache: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self._embedding_cache: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self._retrieval_cache: "OrderedDict[str, _CacheEntry]" = OrderedDict()

        # 增量字节计数器: 避免每次 set 时全量遍历求和(O(1) 而非 O(n))
        self._bytes_used: Dict[str, int] = {"l1": 0, "l2": 0, "l3": 0}

        # 统计计数器
        self._stats: Dict[str, int] = {
            "l1_hits": 0, "l1_misses": 0, "l1_sets": 0, "l1_evictions": 0,
            "l2_hits": 0, "l2_misses": 0, "l2_sets": 0, "l2_evictions": 0,
            "l3_hits": 0, "l3_misses": 0, "l3_sets": 0, "l3_evictions": 0,
        }

        self.logger.debug(
            "CacheManager 初始化 | model=%s | TTL(L1=%ds, L2=%ds, L3=%ds) | "
            "容量(max_entries=%d, max_bytes=%dMB)",
            self._embedding_model,
            self._ttl_response, self._ttl_embedding, self._ttl_retrieval,
            self._max_entries, self._max_bytes // (1024 * 1024),
        )

    # ==================== 配置读取 ====================

    @staticmethod
    def _get_model_from_settings() -> str:
        """从 Settings 读取 Embedding 模型名称。"""
        try:
            from rag_pipeline.config import get_settings
            return get_settings().embedding_model or "default"
        except Exception:
            return "default"

    @staticmethod
    def _get_ttl_from_settings(field_name: str, default: int) -> int:
        """从 Settings 读取 TTL 配置,失败时返回默认值。"""
        try:
            from rag_pipeline.config import get_settings
            return getattr(get_settings(), field_name, default) or default
        except Exception:
            return default

    # ==================== Key 生成 ====================

    def _make_key(self, text: str, prefix: str = "") -> str:
        """
        生成缓存 key。

        key 格式: {model_version}:{prefix}:{text_hash}
        模型版本号确保换模型时旧缓存自动失效。

        Args:
            text: 原始文本
            prefix: 前缀(用于区分不同缓存层级)

        Returns:
            缓存 key 字符串
        """
        text_hash = compute_hash(text, algorithm="md5")
        return f"{self._embedding_model}:{prefix}:{text_hash}"

    # ==================== L1 语义响应缓存 ====================

    def get_response_cache(self, query: str) -> Optional[Any]:
        """
        从 L1 缓存读取语义响应。

        Args:
            query: 查询文本

        Returns:
            缓存的响应对象,未命中或已过期时返回 None
        """
        key = self._make_key(query, prefix="L1")
        return self._get_entry(self._response_cache, key, "l1")

    def set_response_cache(self, query: str, response: Any) -> None:
        """
        写入 L1 语义响应缓存。

        Args:
            query: 查询文本
            response: 完整响应对象(字典、GenerationResult 等)
        """
        key = self._make_key(query, prefix="L1")
        self._set_entry(
            self._response_cache, key, response,
            self._ttl_response, "l1",
        )

    # ==================== L2 Embedding 缓存 ====================

    def get_embedding_cache(self, text: str) -> Optional[np.ndarray]:
        """
        从 L2 缓存读取 Embedding 向量。

        Args:
            text: 原始文本

        Returns:
            缓存的 Embedding 向量(np.ndarray),未命中或已过期时返回 None
        """
        key = self._make_key(text, prefix="L2")
        return self._get_entry(self._embedding_cache, key, "l2")

    def set_embedding_cache(self, text: str, embedding: np.ndarray) -> None:
        """
        写入 L2 Embedding 缓存。

        Args:
            text: 原始文本
            embedding: Embedding 向量(np.ndarray)
        """
        key = self._make_key(text, prefix="L2")
        self._set_entry(
            self._embedding_cache, key, embedding,
            self._ttl_embedding, "l2",
        )

    # ==================== L3 检索结果缓存 ====================

    def get_retrieval_cache(self, query: str) -> Optional[List[Any]]:
        """
        从 L3 缓存读取检索结果。

        Args:
            query: 查询文本

        Returns:
            缓存的检索结果列表,未命中或已过期时返回 None
        """
        key = self._make_key(query, prefix="L3")
        return self._get_entry(self._retrieval_cache, key, "l3")

    def set_retrieval_cache(self, query: str, items: List[Any]) -> None:
        """
        写入 L3 检索结果缓存。

        Args:
            query: 查询文本
            items: 检索结果列表(RetrievedItem 列表或字典列表)
        """
        key = self._make_key(query, prefix="L3")
        self._set_entry(
            self._retrieval_cache, key, items,
            self._ttl_retrieval, "l3",
        )

    # ==================== 通用缓存操作 ====================

    def _get_entry(
        self,
        cache: Dict[str, _CacheEntry],
        key: str,
        level: str,
    ) -> Optional[Any]:
        """
        通用缓存读取(带过期检查与统计)。

        Args:
            cache: 缓存字典
            key: 缓存 key
            level: 缓存层级标识(l1/l2/l3)

        Returns:
            缓存值,未命中或已过期时返回 None
        """
        with self._lock:
            entry = cache.get(key)
            if entry is None:
                self._stats[f"{level}_misses"] += 1
                return None

            if entry.is_expired():
                # 惰性淘汰过期条目,同步扣减增量字节计数器
                del cache[key]
                self._bytes_used[level] -= self._estimate_size(entry.value)
                self._stats[f"{level}_evictions"] += 1
                self._stats[f"{level}_misses"] += 1
                return None

            self._stats[f"{level}_hits"] += 1
            # LRU: 命中时移到末尾(标记为最近使用)
            if isinstance(cache, OrderedDict):
                cache.move_to_end(key)
            return entry.value

    def _set_entry(
        self,
        cache: Dict[str, _CacheEntry],
        key: str,
        value: Any,
        ttl: int,
        level: str,
    ) -> None:
        """
        通用缓存写入(带 LRU 淘汰与定期清理触发)。

        使用增量字节计数器(_bytes_used)进行容量控制,
        避免每次写入时全量遍历求和(O(1) 而非 O(n))。

        在写入后执行两级容量控制:
        1. 条目数上限(_max_entries):超过时按 LRU 淘汰最旧条目
        2. 字节级内存上限(_max_bytes):超过时按 LRU 继续淘汰最旧条目

        Args:
            cache: 缓存字典
            key: 缓存 key
            value: 缓存值
            ttl: 存活时间(秒)
            level: 缓存层级标识(l1/l2/l3)
        """
        with self._lock:
            # LRU: 若 key 已存在,先扣减旧条目字节再移除
            if key in cache:
                old_entry = cache.pop(key)
                self._bytes_used[level] -= self._estimate_size(old_entry.value)

            # 写入新条目并累加字节计数
            new_entry = _CacheEntry(value, ttl)
            cache[key] = new_entry
            self._bytes_used[level] += self._estimate_size(value)
            self._stats[f"{level}_sets"] += 1

            # LRU 淘汰: 超过最大条目数时淘汰最旧的条目
            while len(cache) > self._max_entries:
                _, evicted = cache.popitem(last=False)
                self._bytes_used[level] -= self._estimate_size(evicted.value)
                self._stats[f"{level}_evictions"] += 1

            # 字节级内存上限: 超过 _max_bytes 时按 LRU 继续淘汰(增量计数,O(1))
            while self._bytes_used[level] > self._max_bytes and cache:
                _, evicted = cache.popitem(last=False)
                self._bytes_used[level] -= self._estimate_size(evicted.value)
                self._stats[f"{level}_evictions"] += 1

            # 达到阈值时触发过期清理,避免内存无限增长
            if len(cache) > self._CLEANUP_THRESHOLD:
                self._cleanup_expired(cache, level)

    def _cleanup_expired(
        self,
        cache: Dict[str, _CacheEntry],
        level: str,
    ) -> int:
        """
        清理指定缓存中所有过期条目。

        Args:
            cache: 缓存字典
            level: 缓存层级标识

        Returns:
            清理的条目数
        """
        expired_keys = [
            k for k, v in cache.items() if v.is_expired()
        ]
        for k in expired_keys:
            entry = cache.pop(k)
            self._bytes_used[level] -= self._estimate_size(entry.value)
        self._stats[f"{level}_evictions"] += len(expired_keys)
        if expired_keys:
            self.logger.debug(
                "清理 L%s 过期缓存: %d 条", level[-1], len(expired_keys),
            )
        return len(expired_keys)

    def _estimate_size(self, value: Any) -> int:
        """
        估算缓存值的字节大小。

        用于字节级内存上限控制,对 numpy 数组使用 nbytes,
        其他类型使用 sys.getsizeof 估算。

        Args:
            value: 缓存值

        Returns:
            估算的字节大小
        """
        try:
            if isinstance(value, np.ndarray):
                return value.nbytes
            return sys.getsizeof(value)
        except Exception as e:
            self.logger.debug("估算缓存值大小失败: %s", e)
            return 0

    def _cache_bytes(self, cache: Dict[str, _CacheEntry]) -> int:
        """
        估算缓存当前占用的总字节数(仅用于调试/统计校验)。

        .. deprecated::
            热路径(_set_entry)已改用增量计数器 _bytes_used,
            此方法仅保留用于 stats 校验和调试。

        Args:
            cache: 缓存字典

        Returns:
            总字节数估算值
        """
        return sum(self._estimate_size(entry.value) for entry in cache.values())

    # ==================== 管理方法 ====================

    def _clear_levels(self, levels: List[str]) -> Dict[str, int]:
        """
        通用: 清空指定层级缓存(统一四个 clear_* 方法的模板)。

        模板: len → clear → 累加 evictions 统计 → 重置字节计数器,返回各层清除条目数。
        调用方负责持锁与日志输出。

        Args:
            levels: 待清空的层级标识列表(l1/l2/l3)

        Returns:
            {level: cleared_count} 字典
        """
        cache_map = {
            "l1": self._response_cache,
            "l2": self._embedding_cache,
            "l3": self._retrieval_cache,
        }
        counts: Dict[str, int] = {}
        for level in levels:
            cache = cache_map.get(level)
            if cache is None:
                continue
            count = len(cache)
            cache.clear()
            self._bytes_used[level] = 0
            self._stats[f"{level}_evictions"] += count
            counts[level] = count
        return counts

    def clear_all(self) -> None:
        """清空所有层级缓存。"""
        with self._lock:
            counts = self._clear_levels(["l1", "l2", "l3"])
            self.logger.info(
                "清空所有缓存: L1=%d, L2=%d, L3=%d",
                counts.get("l1", 0), counts.get("l2", 0), counts.get("l3", 0),
            )

    def clear_l2_only(self) -> None:
        """仅清除 L2 Embedding 缓存。"""
        with self._lock:
            counts = self._clear_levels(["l2"])
            self.logger.info("L2 Embedding 缓存已清除: %d 条", counts.get("l2", 0))

    def clear_l1_l3(self) -> None:
        """清除 L1 响应缓存和 L3 检索缓存，保留 L2 Embedding 缓存。"""
        with self._lock:
            counts = self._clear_levels(["l1", "l3"])
            self.logger.info(
                "L1+L3 缓存已清除: L1=%d, L3=%d",
                counts.get("l1", 0), counts.get("l3", 0),
            )

    def clear_level(self, level: str) -> None:
        """
        清空指定层级缓存。

        Args:
            level: 缓存层级(l1/l2/l3 或 response/embedding/retrieval)
        """
        level_map = {
            "l1": ("l1", "response"), "response": ("l1", "response"),
            "l2": ("l2", "embedding"), "embedding": ("l2", "embedding"),
            "l3": ("l3", "retrieval"), "retrieval": ("l3", "retrieval"),
        }
        mapping = level_map.get(level.lower())
        if mapping is None:
            self.logger.warning("未知缓存层级: %s", level)
            return
        key, name = mapping
        with self._lock:
            counts = self._clear_levels([key])
            self.logger.info("清空 %s 缓存: %d 条", name, counts.get(key, 0))

    def stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息。

        Returns:
            统计字典,包含各层级的条目数、命中率、hits/misses/sets/evictions
        """
        with self._lock:
            result: Dict[str, Any] = {}

            for level_name, cache in [
                ("L1_response", self._response_cache),
                ("L2_embedding", self._embedding_cache),
                ("L3_retrieval", self._retrieval_cache),
            ]:
                level_prefix = level_name.split("_")[0].lower()  # l1/l2/l3
                hits = self._stats[f"{level_prefix}_hits"]
                misses = self._stats[f"{level_prefix}_misses"]
                total = hits + misses
                hit_rate = (hits / total * 100) if total > 0 else 0.0

                result[level_name] = {
                    "size": len(cache),
                    "hits": hits,
                    "misses": misses,
                    "sets": self._stats[f"{level_prefix}_sets"],
                    "evictions": self._stats[f"{level_prefix}_evictions"],
                    "hit_rate": round(hit_rate, 2),
                    "bytes_used": self._bytes_used[level_prefix],
                    "max_entries": self._max_entries,
                    "max_bytes": self._max_bytes,
                }

            # 汇总
            total_hits = sum(
                self._stats[f"l{i}_hits"] for i in (1, 2, 3)
            )
            total_misses = sum(
                self._stats[f"l{i}_misses"] for i in (1, 2, 3)
            )
            total_requests = total_hits + total_misses
            result["summary"] = {
                "total_size": (
                    len(self._response_cache)
                    + len(self._embedding_cache)
                    + len(self._retrieval_cache)
                ),
                "total_hits": total_hits,
                "total_misses": total_misses,
                "total_hit_rate": round(
                    (total_hits / total_requests * 100) if total_requests > 0 else 0.0,
                    2,
                ),
                "embedding_model": self._embedding_model,
                "ttl": {
                    "L1_response": self._ttl_response,
                    "L2_embedding": self._ttl_embedding,
                    "L3_retrieval": self._ttl_retrieval,
                },
            }

            return result

    def update_model(self, model_name: str) -> None:
        """
        更新 Embedding 模型版本号。

        换模型后,旧缓存 key 因版本号不匹配而自动失效(不会命中)。
        可选择同时清空旧缓存释放内存。

        Args:
            model_name: 新的 Embedding 模型名称
        """
        with self._lock:
            old_model = self._embedding_model
            self._embedding_model = model_name
            self.logger.info(
                "缓存模型版本更新: %s → %s (旧缓存自动失效)",
                old_model, model_name,
            )

    @property
    def embedding_model(self) -> str:
        """当前缓存关联的 Embedding 模型名称。"""
        return self._embedding_model


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging

    setup_logging("DEBUG")
    print("=== CacheManager 自测 ===")

    cache = CacheManager(
        embedding_model="test-model",
        ttl_response=2,     # 2 秒过期(便于测试)
        ttl_embedding=60,
        ttl_retrieval=60,
    )
    print(f"模型版本: {cache.embedding_model}")

    # ---- L1 响应缓存 ----
    query1 = "什么是 RAG?"
    response1 = {"answer": "RAG 是检索增强生成。", "confidence": 0.9}
    cache.set_response_cache(query1, response1)
    hit1 = cache.get_response_cache(query1)
    print(f"L1 响应缓存: hit={hit1 is not None}, value={hit1}")

    # ---- L2 Embedding 缓存 ----
    text1 = "测试文本"
    embedding1 = np.random.rand(1024).astype(np.float32)
    cache.set_embedding_cache(text1, embedding1)
    hit2 = cache.get_embedding_cache(text1)
    print(f"L2 Embedding 缓存: hit={hit2 is not None}, shape={hit2.shape if hit2 is not None else None}")

    # ---- L3 检索结果缓存 ----
    query2 = "向量检索原理"
    items2 = [{"chunk_id": "c1", "score": 0.95}, {"chunk_id": "c2", "score": 0.88}]
    cache.set_retrieval_cache(query2, items2)
    hit3 = cache.get_retrieval_cache(query2)
    print(f"L3 检索缓存: hit={hit3 is not None}, count={len(hit3) if hit3 else 0}")

    # ---- TTL 过期测试 ----
    import time as _time
    print("\n等待 3 秒测试 L1 过期...")
    _time.sleep(3)
    expired = cache.get_response_cache(query1)
    print(f"L1 过期后: hit={expired is not None}")

    # ---- 模型版本切换测试 ----
    cache.set_embedding_cache("text_v1", np.array([1.0, 2.0]))
    cache.update_model("new-model")
    old_hit = cache.get_embedding_cache("text_v1")
    print(f"模型切换后旧缓存: hit={old_hit is not None} (应为 False)")

    # ---- 统计 ----
    print(f"\n缓存统计: {cache.stats()}")

    # ---- 清空 ----
    cache.clear_all()
    print(f"清空后统计: {cache.stats()}")

    print("=== 自测完成 ===")
