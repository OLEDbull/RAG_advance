# -*- coding: utf-8 -*-
"""
统一 TTL 缓存工具
=================
为查询向量、编码结果等提供线程安全的 TTL 缓存,
消除 embedder / vector_retriever 等模块中重复的缓存实现。

设计原则:
- 线程安全(threading.Lock 保护所有读写操作)
- TTL 过期:查询时惰性删除过期条目
- 容量控制:超限淘汰最旧的 1/4 条目(按写入时间戳,近似 LRU)
- 键哈希化:使用 compute_hash 替代内联 hashlib.md5,避免存储长文本键
- 可变值保护:对 numpy 数组等支持 .copy() 的值自动复制,避免外部修改污染缓存
"""

import threading
import time
from typing import Any, Optional

from .utils import compute_hash


class TTLCache:
    """
    线程安全的 TTL 缓存。

    用法::

        cache = TTLCache(ttl=300, max_entries=2000)
        cached = cache.get("some text")
        if cached is None:
            value = compute_expensive(text)
            cache.set("some text", value)

    特性:
    - TTL 过期:查询时惰性删除过期条目
    - 容量控制:超限时淘汰最旧的 1/4 条目(按写入时间戳)
    - 线程安全:所有操作通过 threading.Lock 保护
    - 键哈希化:使用 compute_hash 作为内部键,避免存储长文本
    - 可变值保护:numpy 数组等支持 .copy() 的值在存取时自动复制
    """

    def __init__(self, ttl: float = 300, max_entries: int = 2000):
        """
        初始化 TTL 缓存。

        Args:
            ttl: 缓存有效期(秒),默认 300(5 分钟)
            max_entries: 最大缓存条目数,默认 2000

        Raises:
            ValueError: ttl 或 max_entries 非正数
        """
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")

        self._ttl = ttl
        self._max_entries = max_entries
        self._cache: dict = {}  # {key_hash: (value, timestamp)}
        self._lock = threading.Lock()

    @staticmethod
    def _make_key(key: str) -> str:
        """将原始键转换为 MD5 哈希键(使用 compute_hash)。"""
        return compute_hash(key, algorithm="md5")

    @staticmethod
    def _copy_value(value: Any) -> Any:
        """
        复制可变值(numpy 数组等),不可复制则原样返回。

        对支持 .copy() 方法的对象(如 numpy.ndarray)进行复制,
        避免外部修改缓存内的值;对不可复制的值(如基础类型)原样返回。
        """
        if hasattr(value, "copy"):
            try:
                return value.copy()
            except (TypeError, AttributeError):
                return value
        return value

    def get(self, key: str) -> Optional[Any]:
        """
        查询缓存,命中且未过期时返回值(副本),否则返回 None。

        过期条目会被惰性删除。

        Args:
            key: 缓存键(原始文本)

        Returns:
            缓存值的副本(numpy 数组等);未命中或已过期返回 None
        """
        key_hash = self._make_key(key)
        with self._lock:
            cached = self._cache.get(key_hash)
            if cached is None:
                return None
            value, ts = cached
            if time.time() - ts > self._ttl:
                del self._cache[key_hash]
                return None
            return self._copy_value(value)

    def set(self, key: str, value: Any) -> None:
        """
        写入缓存,超容量时淘汰最旧的 1/4 条目。

        可变值(如 numpy 数组)会被自动复制,避免外部修改污染缓存。

        Args:
            key: 缓存键(原始文本)
            value: 缓存值
        """
        key_hash = self._make_key(key)
        with self._lock:
            # 容量控制:超过上限时淘汰最旧的 1/4 条目
            if len(self._cache) >= self._max_entries:
                sorted_items = sorted(
                    self._cache.items(), key=lambda x: x[1][1],
                )
                evict_count = len(self._cache) // 4
                for k, _ in sorted_items[:evict_count]:
                    del self._cache[k]
            self._cache[key_hash] = (self._copy_value(value), time.time())

    def clear(self) -> None:
        """清空缓存中的所有条目。"""
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        """返回当前缓存条目数。"""
        with self._lock:
            return len(self._cache)


if __name__ == "__main__":
    # 模块自测
    import numpy as np

    print("=== 统一 TTL 缓存自测 ===")

    cache = TTLCache(ttl=300, max_entries=2000)

    # 1. 基本存取
    cache.set("hello", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    val = cache.get("hello")
    print(f"基本存取: get('hello') = {val}")
    assert val is not None and np.allclose(val, [1.0, 2.0, 3.0])

    # 2. 未命中
    miss = cache.get("not_exists")
    print(f"未命中: get('not_exists') = {miss}")
    assert miss is None

    # 3. 副本隔离(修改返回值不影响缓存)
    val[0] = 999.0
    val2 = cache.get("hello")
    print(f"副本隔离: 修改后再次获取 = {val2}")
    assert val2[0] == 1.0, "缓存应不受外部修改影响"

    # 4. clear
    cache.clear()
    print(f"清空后: len = {len(cache)}")
    assert len(cache) == 0

    # 5. 容量淘汰(最旧 1/4)
    small_cache = TTLCache(ttl=300, max_entries=4)
    small_cache.set("a", 1)
    small_cache.set("b", 2)
    small_cache.set("c", 3)
    small_cache.set("d", 4)
    # 超容量写入,应淘汰最旧的 1 个(4 // 4 = 1)
    small_cache.set("e", 5)
    print(f"容量淘汰后: len = {len(small_cache)}")
    # 淘汰 1 个后写入 1 个,总数应为 4
    assert len(small_cache) == 4
    # "a"(最旧)应被淘汰
    assert small_cache.get("a") is None, "最旧的 'a' 应被淘汰"
    assert small_cache.get("e") == 5

    print("\n=== 自测完成 ===")
