# -*- coding: utf-8 -*-
"""
持久化存储层
============
为 RAG 流水线提供生产级数据持久化与缓存能力。

模块组成:
- **DatabaseManager**: SQLite + WAL 模式持久化管理器(单例、线程安全)
  管理文档、切片、查询历史与 Embedding 缓存的结构化存储。
- **VectorStore**: FAISS 向量索引持久化管理器
  封装索引的序列化/反序列化与增量追加,无 FAISS 时退化为 NumPy。
- **CacheManager**: 多级内存缓存管理器(L1/L2/L3)
  提供语义响应、Embedding 向量与检索结果的 TTL 缓存。

设计原则:
- 纯标准库 + 项目已有依赖(sqlite3 / threading / numpy / pickle)
- 异常不崩溃:数据库不可用时降级为内存模式
- 线程安全:所有写操作通过 Lock 保护
- 完整类型注解 + 中文注释
"""

from .database import DatabaseManager, AioDatabaseManager
from .vector_store import VectorStore
from .cache import CacheManager

__all__ = [
    "DatabaseManager",
    "AioDatabaseManager",
    "VectorStore",
    "CacheManager",
]

__version__ = "0.1.0"
