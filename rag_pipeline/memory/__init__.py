# -*- coding: utf-8 -*-
"""
记忆机制模块
============
为 RAG 流水线提供短期记忆和长期记忆管理能力。

模块组成:
- **MemoryManager**: 记忆管理器
  管理短期记忆(会话级)和长期记忆(跨会话)的存储、检索、提取与清理。

设计原则:
- 短期记忆关联会话,TTL 过期自动清理
- 长期记忆从高价值问答中提取,基于重要性评分和时效性检索
- 重要性随时间衰减,低重要性记忆自动淘汰
- 线程安全,支持并发请求
- 持久化到 SQLite,服务重启后可恢复
"""

from .memory_manager import MemoryManager, create_memory_manager

__all__ = [
    "MemoryManager",
    "create_memory_manager",
]

__version__ = "0.1.0"
