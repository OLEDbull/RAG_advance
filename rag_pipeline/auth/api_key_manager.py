# -*- coding: utf-8 -*-
"""
API Key 管理
=============
提供 API Key 的生成、验证、撤销与列表查询功能。

存储策略：
- 优先使用 SQLite（标准库 sqlite3），持久化存储，重启不丢失
- SQLite 不可用时回退到内存字典，适合开发/测试环境

API Key 格式：
    rag_ + 32 位随机十六进制字符串
    示例: rag_a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6

安全设计：
- 使用 secrets 模块生成密钥（密码学安全随机数）
- **API Key 以 SHA-256 哈希存储**,数据库泄露时不暴露原始 Key
- 列表查询时脱敏显示(仅前缀+后4位)
- 线程安全：所有操作加锁保护
- 撤销 Key 通过 is_active 标志实现（软删除），保留审计记录
- 向后兼容:自动检测并迁移旧版明文存储的 Key
"""

import hashlib
import os
import secrets
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from .models import Role, User


# ==================== 常量 ====================

#: API Key 前缀
_API_KEY_PREFIX = "rag_"

#: API Key 随机部分长度（十六进制字符数）
_API_KEY_RANDOM_LENGTH = 32

#: 默认 SQLite 数据库路径
_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "auth.db",
)


#: API Key 哈希算法
_API_KEY_HASH_ALGORITHM = "sha256"

#: 旧版明文存储的表结构标识(用于迁移检测)
_LEGACY_SCHEMA_MARKER = "api_key"  # 旧版以 api_key 为 PRIMARY KEY


# ==================== 异常 ====================


class APIKeyError(Exception):
    """API Key 管理基础异常。"""


class APIKeyNotFoundError(APIKeyError):
    """API Key 不存在。"""


class APIKeyRevokedError(APIKeyError):
    """API Key 已被撤销。"""


class InvalidRoleError(APIKeyError):
    """无效的角色。"""


# ==================== APIKeyManager ====================


class APIKeyManager:
    """
    API Key 管理器。

    支持 SQLite 持久化存储和内存字典回退两种模式。

    Args:
        db_path: SQLite 数据库路径。None 使用默认路径；
                 ":memory:" 使用内存字典模式（不创建数据库文件）。

    Examples:
        # 持久化模式（默认）
        mgr = APIKeyManager()
        key = mgr.create_key("alice", "admin")
        user = mgr.verify_key(key)

        # 内存模式（开发/测试）
        mgr = APIKeyManager(db_path=":memory:")
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()

        # 决定存储模式
        if db_path == ":memory:":
            self._use_sqlite = False
            self._db_path = None
            self._store: Dict[str, Dict[str, Any]] = {}
        else:
            self._db_path = db_path or _DEFAULT_DB_PATH
            self._use_sqlite = True
            self._store = {}
            self._init_db()

    # ==================== 数据库初始化 ====================

    def _init_db(self) -> None:
        """初始化 SQLite 数据库和表结构(含旧版迁移)。"""
        # 确保目录存在
        db_dir = os.path.dirname(self._db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

        try:
            with self._lock:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row

                # 检查是否需要从旧版明文存储迁移
                needs_migration = self._check_legacy_schema(conn)

                if needs_migration:
                    self._migrate_from_legacy(conn)
                else:
                    # 新版表结构: key_hash 为主键,不存储原始 Key
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS api_keys (
                            key_hash   TEXT PRIMARY KEY,
                            key_prefix TEXT NOT NULL,
                            user_id    TEXT NOT NULL,
                            username   TEXT NOT NULL,
                            role       TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            is_active  INTEGER NOT NULL DEFAULT 1
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_api_keys_username "
                        "ON api_keys(username)"
                    )
                    conn.commit()

                conn.close()
        except Exception as e:
            # SQLite 初始化失败，回退到内存模式
            print(
                f"[警告] SQLite 初始化失败 ({e})，API Key 管理器回退到内存模式。"
                "重启后 API Key 将丢失。"
            )
            self._use_sqlite = False
            self._store = {}

    @staticmethod
    def _check_legacy_schema(conn: sqlite3.Connection) -> bool:
        """检测是否为旧版明文存储表结构(以 api_key 为 PRIMARY KEY)。"""
        try:
            cursor = conn.execute("PRAGMA table_info(api_keys)")
            columns = {row[1]: row[5] for row in cursor.fetchall()}  # name -> pk
            # 旧版: api_key 是 PRIMARY KEY;新版: key_hash 是 PRIMARY KEY
            return "api_key" in columns and columns.get("api_key", 0) > 0
        except sqlite3.Error:
            return False

    def _migrate_from_legacy(self, conn: sqlite3.Connection) -> None:
        """从旧版明文存储迁移到哈希存储。"""
        print("[安全迁移] 检测到旧版 API Key 明文存储,开始迁移到哈希存储...")

        # 读取所有旧记录
        rows = conn.execute(
            "SELECT api_key, user_id, username, role, created_at, is_active FROM api_keys"
        ).fetchall()

        # 创建新表
        conn.execute("ALTER TABLE api_keys RENAME TO api_keys_legacy")
        conn.execute(
            """
            CREATE TABLE api_keys (
                key_hash   TEXT PRIMARY KEY,
                key_prefix TEXT NOT NULL,
                user_id    TEXT NOT NULL,
                username   TEXT NOT NULL,
                role       TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_active  INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_keys_username ON api_keys(username)"
        )

        # 迁移数据: 对每个明文 Key 计算哈希
        migrated = 0
        for row in rows:
            plaintext_key = row["api_key"]
            key_hash = self._hash_key(plaintext_key)
            key_prefix = self._extract_prefix(plaintext_key)
            conn.execute(
                """
                INSERT OR IGNORE INTO api_keys
                    (key_hash, key_prefix, user_id, username, role, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_hash,
                    key_prefix,
                    row["user_id"],
                    row["username"],
                    row["role"],
                    row["created_at"],
                    row["is_active"],
                ),
            )
            migrated += 1

        # 删除旧表
        conn.execute("DROP TABLE api_keys_legacy")
        conn.commit()
        print(f"[安全迁移] 完成: {migrated} 个 API Key 已迁移到哈希存储")

    # ==================== Key 生成与哈希 ====================

    @staticmethod
    def _hash_key(api_key: str) -> str:
        """计算 API Key 的 SHA-256 哈希值。"""
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    @staticmethod
    def _extract_prefix(api_key: str) -> str:
        """提取 API Key 的脱敏前缀(用于列表显示)。"""
        if len(api_key) <= 8:
            return api_key[:4] + "****"
        return f"{api_key[:4]}****{api_key[-4:]}"

    # ==================== Key 生成 ====================

    @staticmethod
    def _generate_api_key() -> str:
        """
        生成 API Key。

        格式: rag_ + 32 位随机十六进制字符串
        使用 secrets 模块保证密码学安全。

        Returns:
            API Key 字符串
        """
        random_part = secrets.token_hex(_API_KEY_RANDOM_LENGTH // 2)
        return f"{_API_KEY_PREFIX}{random_part}"

    @staticmethod
    def _generate_user_id() -> str:
        """生成用户唯一 ID。"""
        import uuid

        return f"u_{uuid.uuid4().hex[:12]}"

    # ==================== 公开方法 ====================

    def create_key(self, username: str, role: str = Role.USER) -> str:
        """
        创建新的 API Key。

        Args:
            username: 用户名
            role: 用户角色（admin/user/viewer）

        Returns:
            新生成的 API Key（仅此一次返回完整 Key，请妥善保存）

        Raises:
            InvalidRoleError: 角色不合法

        Examples:
            key = mgr.create_key("alice", "admin")
            print(f"请保存此 Key: {key}")
        """
        # 校验角色
        if not Role.is_valid(role):
            raise InvalidRoleError(
                f"无效的角色: {role}，合法角色: {Role.ALL_ROLES}"
            )

        api_key = self._generate_api_key()
        user_id = self._generate_user_id()
        created_at = datetime.now().isoformat()

        # 安全存储: 只保存 Key 的哈希值和脱敏前缀,不存储原始 Key
        key_hash = self._hash_key(api_key)
        key_prefix = self._extract_prefix(api_key)

        record = {
            "key_hash": key_hash,
            "key_prefix": key_prefix,
            "user_id": user_id,
            "username": username,
            "role": role,
            "created_at": created_at,
            "is_active": True,
        }

        with self._lock:
            if self._use_sqlite:
                self._db_insert(record)
            else:
                # 内存模式: 以哈希为键存储
                self._store[key_hash] = record

        return api_key

    def verify_key(self, api_key: str) -> User:
        """
        验证 API Key 并返回用户对象。

        Args:
            api_key: API Key 字符串

        Returns:
            认证成功的 User 对象

        Raises:
            APIKeyNotFoundError: Key 不存在
            APIKeyRevokedError: Key 已被撤销

        Examples:
            user = mgr.verify_key("rag_xxxxxxxx...")
            print(user.username, user.role)
        """
        with self._lock:
            # 计算输入 Key 的哈希,以哈希值查找(不存储/不比较明文)
            key_hash = self._hash_key(api_key)
            record = self._db_get(key_hash) if self._use_sqlite else self._store.get(key_hash)

        if record is None:
            raise APIKeyNotFoundError("API Key 不存在")

        if not record.get("is_active", False):
            raise APIKeyRevokedError("API Key 已被撤销")

        return User(
            id=record["user_id"],
            username=record["username"],
            role=record["role"],
            api_key=api_key,
            created_at=record["created_at"],
            is_active=True,
        )

    def revoke_key(self, api_key: str) -> bool:
        """
        撤销（禁用）API Key。

        采用软删除策略：将 is_active 设为 False，保留记录用于审计。

        Args:
            api_key: 要撤销的 API Key

        Returns:
            是否成功撤销（Key 不存在时返回 False）

        Examples:
            if mgr.revoke_key("rag_xxxxxxxx..."):
                print("Key 已撤销")
        """
        with self._lock:
            key_hash = self._hash_key(api_key)
            if self._use_sqlite:
                return self._db_revoke(key_hash)
            else:
                record = self._store.get(key_hash)
                if record is None:
                    return False
                if not record["is_active"]:
                    return False  # 已撤销，无需重复操作
                record["is_active"] = False
                return True

    def list_keys(self) -> List[Dict[str, Any]]:
        """
        列出所有 API Key 记录。

        出于安全考虑，返回的 api_key 字段会脱敏处理
        （仅显示前缀和后 4 位）。

        Returns:
            Key 记录列表，每条包含:
            - api_key_masked: 脱敏后的 Key
            - user_id, username, role, created_at, is_active

        Examples:
            for record in mgr.list_keys():
                print(record["username"], record["api_key_masked"], record["is_active"])
        """
        with self._lock:
            if self._use_sqlite:
                records = self._db_list()
            else:
                records = list(self._store.values())

        # 脱敏处理: 使用存储的 key_prefix
        result = []
        for record in records:
            result.append(
                {
                    "api_key_masked": record.get("key_prefix", "****"),
                    "user_id": record["user_id"],
                    "username": record["username"],
                    "role": record["role"],
                    "created_at": record["created_at"],
                    "is_active": record["is_active"],
                }
            )
        return result

    # ==================== 辅助方法 ====================

    @property
    def storage_mode(self) -> str:
        """当前存储模式: 'sqlite' 或 'memory'。"""
        return "sqlite" if self._use_sqlite else "memory"

    @property
    def db_path(self) -> Optional[str]:
        """SQLite 数据库路径（内存模式返回 None）。"""
        return self._db_path if self._use_sqlite else None

    def __repr__(self) -> str:
        return f"APIKeyManager(storage={self.storage_mode!r})"

    # ==================== SQLite 操作 ====================

    def _db_insert(self, record: Dict[str, Any]) -> None:
        """插入一条 Key 记录到 SQLite(存储哈希,不存储原始 Key)。"""
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                """
                INSERT INTO api_keys
                    (key_hash, key_prefix, user_id, username, role, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["key_hash"],
                    record["key_prefix"],
                    record["user_id"],
                    record["username"],
                    record["role"],
                    record["created_at"],
                    1 if record["is_active"] else 0,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _db_get(self, key_hash: str) -> Optional[Dict[str, Any]]:
        """从 SQLite 按哈希查询单条 Key 记录。"""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            return {
                "key_hash": row["key_hash"],
                "key_prefix": row["key_prefix"],
                "user_id": row["user_id"],
                "username": row["username"],
                "role": row["role"],
                "created_at": row["created_at"],
                "is_active": bool(row["is_active"]),
            }
        finally:
            conn.close()

    def _db_revoke(self, key_hash: str) -> bool:
        """在 SQLite 中按哈希撤销 Key。"""
        conn = sqlite3.connect(self._db_path)
        try:
            cursor = conn.execute(
                "UPDATE api_keys SET is_active = 0 WHERE key_hash = ? AND is_active = 1",
                (key_hash,),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def _db_list(self) -> List[Dict[str, Any]]:
        """从 SQLite 查询所有 Key 记录。"""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT * FROM api_keys ORDER BY created_at DESC"
            ).fetchall()
            return [
                {
                    "key_hash": row["key_hash"],
                    "key_prefix": row["key_prefix"],
                    "user_id": row["user_id"],
                    "username": row["username"],
                    "role": row["role"],
                    "created_at": row["created_at"],
                    "is_active": bool(row["is_active"]),
                }
                for row in rows
            ]
        finally:
            conn.close()


# ==================== 模块自测 ====================

if __name__ == "__main__":
    print("=== API Key 管理器自测 ===")

    # 使用内存模式测试
    mgr = APIKeyManager(db_path=":memory:")
    print(f"存储模式: {mgr.storage_mode}")

    # 创建 Key
    key1 = mgr.create_key("alice", "admin")
    print(f"\n创建 Key (alice/admin): {key1}")
    key2 = mgr.create_key("bob", "user")
    print(f"创建 Key (bob/user): {key2}")
    key3 = mgr.create_key("carol", "viewer")
    print(f"创建 Key (carol/viewer): {key3}")

    # 验证 Key
    user = mgr.verify_key(key1)
    print(f"\n验证 Key1: username={user.username}, role={user.role}, id={user.id}")

    user2 = mgr.verify_key(key2)
    print(f"验证 Key2: username={user2.username}, role={user2.role}")

    # 列出所有 Key
    print("\n--- 所有 Key ---")
    for record in mgr.list_keys():
        print(
            f"  {record['username']:10s} | {record['role']:6s} | "
            f"{record['api_key_masked']:20s} | active={record['is_active']}"
        )

    # 撤销 Key
    revoked = mgr.revoke_key(key2)
    print(f"\n撤销 Key2: {revoked}")

    # 验证已撤销的 Key
    try:
        mgr.verify_key(key2)
        print("验证已撤销 Key: 未抛出异常（错误！）")
    except APIKeyRevokedError:
        print("验证已撤销 Key: 正确抛出 APIKeyRevokedError")

    # 验证不存在的 Key
    try:
        mgr.verify_key("rag_nonexistent")
        print("验证不存在的 Key: 未抛出异常（错误！）")
    except APIKeyNotFoundError:
        print("验证不存在的 Key: 正确抛出 APIKeyNotFoundError")

    # 无效角色测试
    try:
        mgr.create_key("hacker", "superadmin")
        print("无效角色测试: 未抛出异常（错误！）")
    except InvalidRoleError:
        print("无效角色测试: 正确抛出 InvalidRoleError")

    print("\n=== 自测完成 ===")
