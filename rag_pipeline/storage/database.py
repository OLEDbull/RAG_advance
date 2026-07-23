# -*- coding: utf-8 -*-
"""
SQLite 持久化管理器
==================
为 RAG 流水线提供基于 SQLite + WAL 模式的数据持久化能力。

特性:
- **单例模式**: 全局唯一 DatabaseManager 实例,线程安全初始化
- **WAL 模式**: 读写并发友好,适合多线程场景
- **自动建表**: documents / chunks / query_history / embeddings_cache
- **线程安全**: 所有写操作通过 threading.Lock 保护
- **优雅降级**: 数据库不可用时自动降级为内存模式,不崩溃
- **异步支持**: 若安装 aiosqlite 则提供异步方法(AioDatabaseManager)

表结构:
    documents        — 原始文档元数据
    chunks           — 文本切片(关联 documents)
    query_history    — 查询历史记录
    embeddings_cache — Embedding 向量缓存
"""

import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from rag_pipeline.config import get_logger
from rag_pipeline.core import compute_hash

# 尝试导入 aiosqlite(可选依赖)
try:
    import aiosqlite
    _HAS_AIOSQLITE = True
except ImportError:
    _HAS_AIOSQLITE = False


# ==================== 建表 SQL ====================

_SQL_CREATE_DOCUMENTS = """
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path   TEXT    NOT NULL,
    filename      TEXT    DEFAULT '',
    file_type     TEXT    DEFAULT '',
    content_hash  TEXT    DEFAULT '',
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL,
    metadata_json TEXT    DEFAULT '{}'
);
"""

_SQL_CREATE_CHUNKS = """
CREATE TABLE IF NOT EXISTS chunks (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id    INTEGER,
    chunk_id       TEXT    UNIQUE NOT NULL,
    chunk_index    INTEGER DEFAULT 0,
    content        TEXT    NOT NULL,
    token_count    INTEGER DEFAULT 0,
    structure_type TEXT    DEFAULT 'paragraph',
    metadata_json  TEXT    DEFAULT '{}',
    created_at     TEXT    NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
"""

_SQL_CREATE_QUERY_HISTORY = """
CREATE TABLE IF NOT EXISTS query_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    question        TEXT    NOT NULL,
    answer          TEXT    DEFAULT '',
    confidence      REAL    DEFAULT 0.0,
    retrieved_count INTEGER DEFAULT 0,
    latency_ms      INTEGER DEFAULT 0,
    created_at      TEXT    NOT NULL
);
"""

_SQL_CREATE_EMBEDDINGS_CACHE = """
CREATE TABLE IF NOT EXISTS embeddings_cache (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    text_hash     TEXT    UNIQUE NOT NULL,
    embedding_blob BLOB,
    model_name    TEXT    DEFAULT '',
    created_at    TEXT    NOT NULL
);
"""

# 索引(加速查询)
_SQL_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_chunk_id ON chunks(chunk_id);",
    "CREATE INDEX IF NOT EXISTS idx_embeddings_text_hash ON embeddings_cache(text_hash);",
    "CREATE INDEX IF NOT EXISTS idx_query_history_created ON query_history(created_at);",
]


class DatabaseManager:
    """
    SQLite 持久化管理器(单例、线程安全、WAL 模式)。

    负责文档、切片、查询历史与 Embedding 缓存的持久化存储。
    当数据库不可用时自动降级为内存模式,保证流水线不中断。

    Usage:
        db = DatabaseManager()           # 获取单例
        doc_id = db.add_document(...)    # 写入文档
        chunks = db.get_chunks(doc_id)   # 查询切片
    """

    _instance: Optional["DatabaseManager"] = None
    _singleton_lock = threading.Lock()

    # ==================== 单例控制 ====================

    def __new__(cls, db_path: str = "") -> "DatabaseManager":
        """线程安全的单例创建。"""
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self, db_path: str = "") -> None:
        """
        初始化数据库管理器。

        Args:
            db_path: 数据库文件路径。为空时从 Settings 读取,
                     默认 output/index/rag.db
        """
        if getattr(self, "_initialized", False):
            return

        self.logger = get_logger(self.__class__.__name__)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._memory_mode: bool = False

        # 内存模式存储(数据库不可用时的降级方案)
        self._mem_documents: List[Dict[str, Any]] = []
        self._mem_chunks: List[Dict[str, Any]] = []
        self._mem_queries: List[Dict[str, Any]] = []
        self._mem_embeddings: Dict[str, Dict[str, Any]] = {}
        self._mem_next_id: Dict[str, int] = {
            "documents": 1, "chunks": 1, "query_history": 1, "embeddings_cache": 1,
        }

        # 确定数据库路径
        if not db_path:
            try:
                from rag_pipeline.config import get_settings
                settings = get_settings()
                db_path = settings.db_path
            except Exception:
                db_path = "output/index/rag.db"

        self._db_path = db_path
        self._init_database()
        self._initialized = True

    # ==================== 内部初始化 ====================

    def _init_database(self) -> None:
        """初始化数据库连接并自动建表。失败时降级为内存模式。"""
        try:
            db_dir = Path(self._db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)

            # check_same_thread=False 允许跨线程使用(配合 Lock 保护)
            self._conn = sqlite3.connect(
                self._db_path,
                check_same_thread=False,
                isolation_level=None,  # 自动提交模式
            )
            self._conn.row_factory = sqlite3.Row

            # 启用 WAL 模式(读写并发友好)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")

            # 自动建表
            self._conn.execute(_SQL_CREATE_DOCUMENTS)
            self._conn.execute(_SQL_CREATE_CHUNKS)
            self._conn.execute(_SQL_CREATE_QUERY_HISTORY)
            self._conn.execute(_SQL_CREATE_EMBEDDINGS_CACHE)
            for idx_sql in _SQL_CREATE_INDEXES:
                self._conn.execute(idx_sql)

            self._memory_mode = False
            self.logger.info(
                "数据库初始化成功: %s (WAL 模式)", self._db_path,
            )
        except Exception as e:
            self.logger.warning(
                "数据库初始化失败,降级为内存模式: %s | 错误: %s",
                self._db_path, e,
            )
            self._memory_mode = True
            self._conn = None

    # ==================== 文档操作 ====================

    def add_document(
        self,
        source_path: str,
        filename: str = "",
        file_type: str = "",
        content_hash: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        添加文档记录。

        Args:
            source_path: 文档来源路径
            filename: 文件名
            file_type: 文件类型(pdf/docx/md/txt)
            content_hash: 内容哈希(用于去重)
            metadata: 附加元数据

        Returns:
            文档 ID(主键),失败时返回 -1
        """
        now = datetime.now().isoformat()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)

        if not filename and source_path:
            filename = os.path.basename(source_path)

        if self._memory_mode:
            return self._mem_add_document(
                source_path, filename, file_type, content_hash, now, metadata_json,
            )

        try:
            with self._lock:
                cursor = self._conn.execute(
                    """INSERT INTO documents
                       (source_path, filename, file_type, content_hash,
                        created_at, updated_at, metadata_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (source_path, filename, file_type, content_hash,
                     now, now, metadata_json),
                )
                doc_id = cursor.lastrowid
                self.logger.debug("添加文档: id=%d, filename=%s", doc_id, filename)
                return doc_id
        except Exception as e:
            self.logger.error("添加文档失败: %s", e)
            return -1

    def _mem_add_document(
        self, source_path: str, filename: str, file_type: str,
        content_hash: str, now: str, metadata_json: str,
    ) -> int:
        """内存模式: 添加文档。"""
        doc_id = self._mem_next_id["documents"]
        self._mem_next_id["documents"] += 1
        self._mem_documents.append({
            "id": doc_id,
            "source_path": source_path,
            "filename": filename,
            "file_type": file_type,
            "content_hash": content_hash,
            "created_at": now,
            "updated_at": now,
            "metadata_json": metadata_json,
        })
        return doc_id

    # ==================== 切片操作 ====================

    def add_chunks(
        self,
        document_id: int,
        chunks: List[Union[Dict[str, Any], Any]],
    ) -> int:
        """
        批量添加文本切片。

        Args:
            document_id: 所属文档 ID
            chunks: 切片列表,每项为 Chunk 对象(含 to_dict 方法)或字典,
                    字典需包含 chunk_id / chunk_index / content /
                    token_count / structure_type / metadata 字段

        Returns:
            成功添加的切片数量
        """
        if not chunks:
            return 0

        now = datetime.now().isoformat()
        records: List[Tuple] = []

        for chunk in chunks:
            # 兼容 Chunk dataclass 与 dict
            if hasattr(chunk, "to_dict"):
                data = chunk.to_dict()
            elif isinstance(chunk, dict):
                data = chunk
            else:
                self.logger.warning("跳过无法识别的切片类型: %s", type(chunk))
                continue

            records.append((
                document_id,
                data.get("chunk_id", ""),
                data.get("chunk_index", 0),
                data.get("content", ""),
                data.get("token_count", 0),
                data.get("structure_type", "paragraph"),
                json.dumps(data.get("metadata", {}), ensure_ascii=False),
                now,
            ))

        if not records:
            return 0

        if self._memory_mode:
            return self._mem_add_chunks(records)

        try:
            with self._lock:
                self._conn.executemany(
                    """INSERT OR REPLACE INTO chunks
                       (document_id, chunk_id, chunk_index, content,
                        token_count, structure_type, metadata_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    records,
                )
                self.logger.debug(
                    "添加 %d 个切片到文档 id=%d", len(records), document_id,
                )
                return len(records)
        except Exception as e:
            self.logger.error("添加切片失败: %s", e)
            return 0

    def _mem_add_chunks(self, records: List[Tuple]) -> int:
        """内存模式: 批量添加切片。"""
        for rec in records:
            chunk_id = self._mem_next_id["chunks"]
            self._mem_next_id["chunks"] += 1
            self._mem_chunks.append({
                "id": chunk_id,
                "document_id": rec[0],
                "chunk_id": rec[1],
                "chunk_index": rec[2],
                "content": rec[3],
                "token_count": rec[4],
                "structure_type": rec[5],
                "metadata_json": rec[6],
                "created_at": rec[7],
            })
        return len(records)

    def get_chunks(
        self,
        document_id: int,
        limit: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        获取指定文档的所有切片。

        Args:
            document_id: 文档 ID
            limit: 返回数量上限(0 表示不限制)

        Returns:
            切片字典列表,每项包含 chunk_id / content / chunk_index /
            token_count / structure_type / metadata 字段
        """
        if self._memory_mode:
            results = [
                {**c, "metadata": json.loads(c.get("metadata_json", "{}"))}
                for c in self._mem_chunks
                if c["document_id"] == document_id
            ]
            results.sort(key=lambda x: x.get("chunk_index", 0))
            return results[:limit] if limit > 0 else results

        try:
            sql = (
                "SELECT chunk_id, chunk_index, content, token_count, "
                "structure_type, metadata_json FROM chunks "
                "WHERE document_id = ? ORDER BY chunk_index"
            )
            params: List[Any] = [document_id]
            if limit > 0:
                sql += " LIMIT ?"
                params.append(limit)

            rows = self._conn.execute(sql, params).fetchall()
            return [
                {
                    "chunk_id": row["chunk_id"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "token_count": row["token_count"],
                    "structure_type": row["structure_type"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                }
                for row in rows
            ]
        except Exception as e:
            self.logger.error("查询切片失败: %s", e)
            return []

    # ==================== 文档删除 ====================

    def delete_document(self, document_id: int) -> bool:
        """
        删除文档及其关联切片(级联删除)。

        Args:
            document_id: 文档 ID

        Returns:
            是否删除成功
        """
        if self._memory_mode:
            before = len(self._mem_documents)
            self._mem_documents = [
                d for d in self._mem_documents if d["id"] != document_id
            ]
            self._mem_chunks = [
                c for c in self._mem_chunks if c["document_id"] != document_id
            ]
            return len(self._mem_documents) < before

        try:
            with self._lock:
                # 先删切片,再删文档(外键级联已开启,此处显式删除更安全)
                self._conn.execute(
                    "DELETE FROM chunks WHERE document_id = ?", (document_id,),
                )
                cursor = self._conn.execute(
                    "DELETE FROM documents WHERE id = ?", (document_id,),
                )
                deleted = cursor.rowcount > 0
                if deleted:
                    self.logger.info("删除文档: id=%d", document_id)
                return deleted
        except Exception as e:
            self.logger.error("删除文档失败: %s", e)
            return False

    # ==================== 查询历史 ====================

    def add_query_history(
        self,
        question: str,
        answer: str = "",
        confidence: float = 0.0,
        retrieved_count: int = 0,
        latency_ms: int = 0,
    ) -> int:
        """
        记录一次查询历史。

        Args:
            question: 用户问题
            answer: 生成的答案
            confidence: 置信度(0-1)
            retrieved_count: 检索到的切片数
            latency_ms: 端到端延迟(毫秒)

        Returns:
            记录 ID,失败时返回 -1
        """
        now = datetime.now().isoformat()

        if self._memory_mode:
            qid = self._mem_next_id["query_history"]
            self._mem_next_id["query_history"] += 1
            self._mem_queries.append({
                "id": qid,
                "question": question,
                "answer": answer,
                "confidence": confidence,
                "retrieved_count": retrieved_count,
                "latency_ms": latency_ms,
                "created_at": now,
            })
            return qid

        try:
            with self._lock:
                cursor = self._conn.execute(
                    """INSERT INTO query_history
                       (question, answer, confidence, retrieved_count,
                        latency_ms, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (question, answer, confidence, retrieved_count,
                     latency_ms, now),
                )
                return cursor.lastrowid
        except Exception as e:
            self.logger.error("添加查询历史失败: %s", e)
            return -1

    def get_query_history(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        获取查询历史记录。

        Args:
            limit: 返回数量上限
            offset: 偏移量(分页)

        Returns:
            查询历史字典列表
        """
        if self._memory_mode:
            results = sorted(
                self._mem_queries,
                key=lambda x: x.get("created_at", ""),
                reverse=True,
            )
            return results[offset:offset + limit] if limit > 0 else results[offset:]

        try:
            rows = self._conn.execute(
                """SELECT id, question, answer, confidence, retrieved_count,
                          latency_ms, created_at
                   FROM query_history
                   ORDER BY created_at DESC
                   LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            self.logger.error("查询历史失败: %s", e)
            return []

    # ==================== Embedding 缓存 ====================

    def get_or_cache_embedding(
        self,
        text: str,
        model_name: str = "",
        compute_func: Optional[Callable[[str], np.ndarray]] = None,
    ) -> Optional[np.ndarray]:
        """
        获取或缓存 Embedding 向量。

        优先从数据库缓存读取;若未命中且提供了 compute_func,
        则调用 compute_func 计算向量并写入缓存。

        Args:
            text: 待编码文本
            model_name: Embedding 模型名称(用于区分不同模型的缓存)
            compute_func: 计算函数,接收文本返回 np.ndarray;为 None 时仅查询不计算

        Returns:
            Embedding 向量(np.ndarray),未命中且无 compute_func 时返回 None
        """
        text_hash = compute_hash(text, algorithm="md5")

        # 1. 查询缓存
        cached = self._get_cached_embedding(text_hash, model_name)
        if cached is not None:
            return cached

        # 2. 未命中且无计算函数,返回 None
        if compute_func is None:
            return None

        # 3. 计算并缓存
        try:
            embedding = compute_func(text)
            if embedding is not None:
                self._cache_embedding(text_hash, embedding, model_name)
            return embedding
        except Exception as e:
            self.logger.error("计算 Embedding 失败: %s", e)
            return None

    def _get_cached_embedding(
        self, text_hash: str, model_name: str,
    ) -> Optional[np.ndarray]:
        """从缓存中读取 Embedding 向量。"""
        if self._memory_mode:
            entry = self._mem_embeddings.get(text_hash)
            if entry and entry.get("model_name") == model_name:
                try:
                    blob = entry["embedding_blob"]
                    dim = entry.get("dim", 0)
                    if dim > 0:
                        return np.frombuffer(blob, dtype=np.float32).reshape(1, dim)
                    return None
                except Exception:
                    return None
            return None

        try:
            row = self._conn.execute(
                "SELECT embedding_blob, model_name FROM embeddings_cache WHERE text_hash = ?",
                (text_hash,),
            ).fetchone()
            if row and row["model_name"] == model_name and row["embedding_blob"]:
                blob = row["embedding_blob"]
                # 前 4 字节存储维度信息
                dim_bytes = blob[:4]
                dim = int.from_bytes(dim_bytes, byteorder="little")
                vec_bytes = blob[4:]
                return np.frombuffer(vec_bytes, dtype=np.float32).reshape(1, dim)
            return None
        except Exception as e:
            self.logger.error("读取 Embedding 缓存失败: %s", e)
            return None

    def _cache_embedding(
        self, text_hash: str, embedding: np.ndarray, model_name: str,
    ) -> None:
        """将 Embedding 向量写入缓存。"""
        now = datetime.now().isoformat()

        # 将向量序列化为 BLOB: 前 4 字节存维度,后续为 float32 数据
        vec = np.asarray(embedding, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        dim = vec.shape[1]
        dim_bytes = dim.to_bytes(4, byteorder="little")
        blob = dim_bytes + vec.tobytes()

        if self._memory_mode:
            self._mem_embeddings[text_hash] = {
                "embedding_blob": blob,
                "model_name": model_name,
                "created_at": now,
                "dim": dim,
            }
            return

        try:
            with self._lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO embeddings_cache
                       (text_hash, embedding_blob, model_name, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (text_hash, blob, model_name, now),
                )
        except Exception as e:
            self.logger.error("写入 Embedding 缓存失败: %s", e)

    # ==================== 辅助方法 ====================

    @property
    def is_memory_mode(self) -> bool:
        """是否运行在内存降级模式。"""
        return self._memory_mode

    @property
    def db_path(self) -> str:
        """当前数据库路径。"""
        return self._db_path

    def get_document_count(self) -> int:
        """获取文档总数。"""
        if self._memory_mode:
            return len(self._mem_documents)
        try:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM documents"
            ).fetchone()
            return row["cnt"] if row else 0
        except Exception:
            return 0

    def get_chunk_count(self) -> int:
        """获取切片总数。"""
        if self._memory_mode:
            return len(self._mem_chunks)
        try:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM chunks"
            ).fetchone()
            return row["cnt"] if row else 0
        except Exception:
            return 0

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            finally:
                self._conn = None
        self.logger.info("数据库连接已关闭")

    @classmethod
    def reset_instance(cls) -> None:
        """
        重置单例实例(主要用于测试场景)。

        关闭现有连接并清除单例引用,下次调用将重新初始化。
        """
        if cls._instance is not None:
            cls._instance.close()
        cls._instance = None


# ==================== 异步版本(可选) ====================

class AioDatabaseManager:
    """
    SQLite 异步持久化管理器(基于 aiosqlite)。

    当 aiosqlite 已安装时可用,提供与 DatabaseManager 对等的异步接口。
    若 aiosqlite 未安装,实例化时抛出 ImportError。

    Note:
        此类不使用单例模式(异步场景下单例管理复杂,建议通过依赖注入共享)。
    """

    def __init__(self, db_path: str = "") -> None:
        """
        初始化异步数据库管理器。

        Args:
            db_path: 数据库文件路径

        Raises:
            ImportError: aiosqlite 未安装
        """
        if not _HAS_AIOSQLITE:
            raise ImportError(
                "aiosqlite 未安装,无法使用异步数据库管理器。"
                "请执行: pip install aiosqlite"
            )

        self.logger = get_logger(self.__class__.__name__)
        self._db_path = db_path or self._get_default_db_path()
        self._conn: Optional["aiosqlite.Connection"] = None
        self._lock = threading.Lock()

    @staticmethod
    def _get_default_db_path() -> str:
        """从配置获取默认数据库路径。"""
        try:
            from rag_pipeline.config import get_settings
            return get_settings().db_path
        except Exception:
            return "output/index/rag.db"

    async def initialize(self) -> None:
        """异步初始化数据库连接并建表。"""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.execute(_SQL_CREATE_DOCUMENTS)
        await self._conn.execute(_SQL_CREATE_CHUNKS)
        await self._conn.execute(_SQL_CREATE_QUERY_HISTORY)
        await self._conn.execute(_SQL_CREATE_EMBEDDINGS_CACHE)
        for idx_sql in _SQL_CREATE_INDEXES:
            await self._conn.execute(idx_sql)
        await self._conn.commit()
        self.logger.info("异步数据库初始化成功: %s", self._db_path)

    async def add_document(
        self,
        source_path: str,
        filename: str = "",
        file_type: str = "",
        content_hash: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """异步添加文档记录,返回文档 ID。"""
        now = datetime.now().isoformat()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        if not filename and source_path:
            filename = os.path.basename(source_path)
        async with self._lock:
            cursor = await self._conn.execute(
                """INSERT INTO documents
                   (source_path, filename, file_type, content_hash,
                    created_at, updated_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (source_path, filename, file_type, content_hash,
                 now, now, metadata_json),
            )
            await self._conn.commit()
            return cursor.lastrowid

    async def add_chunks(
        self,
        document_id: int,
        chunks: List[Union[Dict[str, Any], Any]],
    ) -> int:
        """异步批量添加切片,返回成功数量。"""
        if not chunks:
            return 0
        now = datetime.now().isoformat()
        records = []
        for chunk in chunks:
            if hasattr(chunk, "to_dict"):
                data = chunk.to_dict()
            elif isinstance(chunk, dict):
                data = chunk
            else:
                continue
            records.append((
                document_id,
                data.get("chunk_id", ""),
                data.get("chunk_index", 0),
                data.get("content", ""),
                data.get("token_count", 0),
                data.get("structure_type", "paragraph"),
                json.dumps(data.get("metadata", {}), ensure_ascii=False),
                now,
            ))
        if not records:
            return 0
        async with self._lock:
            await self._conn.executemany(
                """INSERT OR REPLACE INTO chunks
                   (document_id, chunk_id, chunk_index, content,
                    token_count, structure_type, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                records,
            )
            await self._conn.commit()
            return len(records)

    async def get_chunks(
        self, document_id: int, limit: int = 0,
    ) -> List[Dict[str, Any]]:
        """异步获取指定文档的切片列表。"""
        sql = (
            "SELECT chunk_id, chunk_index, content, token_count, "
            "structure_type, metadata_json FROM chunks "
            "WHERE document_id = ? ORDER BY chunk_index"
        )
        params: List[Any] = [document_id]
        if limit > 0:
            sql += " LIMIT ?"
            params.append(limit)
        async with self._lock:
            cursor = await self._conn.execute(sql, params)
            rows = await cursor.fetchall()
        return [
            {
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "token_count": row["token_count"],
                "structure_type": row["structure_type"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
            }
            for row in rows
        ]

    async def close(self) -> None:
        """关闭异步数据库连接。"""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging

    setup_logging("DEBUG")
    print("=== DatabaseManager 自测 ===")

    # 重置单例(确保干净测试)
    DatabaseManager.reset_instance()

    # 使用临时数据库
    import tempfile
    tmp_dir = tempfile.mkdtemp(prefix="rag_db_test_")
    test_db = os.path.join(tmp_dir, "test_rag.db")

    db = DatabaseManager(test_db)
    print(f"数据库路径: {db.db_path}")
    print(f"内存模式: {db.is_memory_mode}")

    # 测试文档操作
    doc_id = db.add_document(
        source_path="/data/test.pdf",
        filename="test.pdf",
        file_type="pdf",
        content_hash="abc123",
        metadata={"author": "测试"},
    )
    print(f"添加文档: id={doc_id}, 文档总数={db.get_document_count()}")

    # 测试切片操作
    test_chunks = [
        {
            "chunk_id": "chunk-001",
            "chunk_index": 0,
            "content": "这是第一个切片的内容。",
            "token_count": 10,
            "structure_type": "paragraph",
            "metadata": {"page": 1},
        },
        {
            "chunk_id": "chunk-002",
            "chunk_index": 1,
            "content": "这是第二个切片的内容。",
            "token_count": 10,
            "structure_type": "heading",
            "metadata": {"page": 1, "level": 2},
        },
    ]
    added = db.add_chunks(doc_id, test_chunks)
    print(f"添加切片: {added} 个, 切片总数={db.get_chunk_count()}")

    # 查询切片
    retrieved = db.get_chunks(doc_id)
    print(f"查询切片: {len(retrieved)} 个")
    for c in retrieved:
        print(f"  - [{c['chunk_index']}] {c['chunk_id']}: {c['content'][:30]}...")

    # 测试查询历史
    qid = db.add_query_history(
        question="什么是 RAG?",
        answer="RAG 是检索增强生成技术。",
        confidence=0.92,
        retrieved_count=5,
        latency_ms=320,
    )
    print(f"添加查询历史: id={qid}")
    history = db.get_query_history(limit=5)
    print(f"查询历史: {len(history)} 条")

    # 测试 Embedding 缓存
    def mock_embed(text: str) -> np.ndarray:
        """Mock Embedding 函数。"""
        return np.random.rand(1, 128).astype(np.float32)

    text = "测试 Embedding 缓存"
    vec1 = db.get_or_cache_embedding(text, "test-model", mock_embed)
    vec2 = db.get_or_cache_embedding(text, "test-model")  # 第二次应命中缓存
    if vec1 is not None and vec2 is not None:
        cache_hit = np.array_equal(vec1, vec2)
        print(f"Embedding 缓存命中: {cache_hit}, shape={vec1.shape}")

    # 测试删除
    deleted = db.delete_document(doc_id)
    print(f"删除文档: {deleted}, 剩余切片={db.get_chunk_count()}")

    db.close()
    DatabaseManager.reset_instance()
    print("=== 自测完成 ===")
