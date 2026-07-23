# -*- coding: utf-8 -*-
"""
用户与权限模型
==============
定义用户、令牌数据模型以及基于角色的访问控制（RBAC）权限矩阵。

依赖策略：
- 优先使用 Pydantic v2（如果已安装），获得数据校验与 JSON Schema 能力
- 否则回退到标准库 dataclass，保持与项目现有 data_models.py 一致的风格

RBAC 权限矩阵：
    admin : 所有操作（ingest, query, config, view_config, reset, delete, view_history）
    user  : query, ingest, view_config, view_history
    viewer: query, view_history
"""

from datetime import datetime
from typing import Any, Dict, Optional, Set

# ==================== Pydantic / Dataclass 自适应 ====================

try:
    from pydantic import BaseModel, Field

    _HAS_PYDANTIC = True
except ImportError:  # Pydantic 未安装时回退到 dataclass
    from dataclasses import dataclass as _dataclass
    from dataclasses import field as _dc_field

    _HAS_PYDANTIC = False


# ==================== 角色常量 ====================


class Role:
    """
    用户角色常量。

    角色层级（权限从高到低）：
        admin  > user > viewer
    """

    ADMIN = "admin"
    USER = "user"
    VIEWER = "viewer"

    #: 所有合法角色集合
    ALL_ROLES: Set[str] = {ADMIN, USER, VIEWER}

    @classmethod
    def is_valid(cls, role: str) -> bool:
        """判断角色是否合法。"""
        return role in cls.ALL_ROLES


# ==================== 权限常量 ====================


class Permission:
    """
    权限常量。

    每个权限对应一类操作，与 web/app.py 中的 API 端点映射关系：
        ingest       -> POST /api/ingest/file, POST /api/ingest/text
        query        -> POST /api/query
        config       -> PUT  /api/config（修改配置）
        view_config  -> GET  /api/config, GET /api/stats, GET /api/chunks
        reset        -> POST /api/reset
        delete       -> DELETE 操作（预留）
        view_history -> GET  /api/history
    """

    INGEST = "ingest"
    QUERY = "query"
    CONFIG = "config"
    VIEW_CONFIG = "view_config"
    RESET = "reset"
    DELETE = "delete"
    VIEW_HISTORY = "view_history"

    #: 所有合法权限集合
    ALL_PERMISSIONS: Set[str] = {
        INGEST, QUERY, CONFIG, VIEW_CONFIG, RESET, DELETE, VIEW_HISTORY,
    }


# ==================== RBAC 权限矩阵 ====================

#: 角色到权限集合的映射表
RBAC_MATRIX: Dict[str, Set[str]] = {
    Role.ADMIN: {
        Permission.INGEST,
        Permission.QUERY,
        Permission.CONFIG,
        Permission.VIEW_CONFIG,
        Permission.RESET,
        Permission.DELETE,
        Permission.VIEW_HISTORY,
    },
    Role.USER: {
        Permission.INGEST,
        Permission.QUERY,
        Permission.VIEW_CONFIG,
        Permission.VIEW_HISTORY,
    },
    Role.VIEWER: {
        Permission.QUERY,
        Permission.VIEW_HISTORY,
    },
}


def has_permission(role: str, permission: str) -> bool:
    """
    检查指定角色是否拥有某项权限。

    Args:
        role: 用户角色（admin/user/viewer）
        permission: 权限名称

    Returns:
        是否拥有该权限
    """
    allowed = RBAC_MATRIX.get(role, set())
    return permission in allowed


def get_permissions(role: str) -> Set[str]:
    """
    获取指定角色的所有权限集合。

    Args:
        role: 用户角色

    Returns:
        该角色拥有的权限集合（返回副本，修改不影响原始矩阵）
    """
    return set(RBAC_MATRIX.get(role, set()))


# ==================== 用户模型 ====================

if _HAS_PYDANTIC:
    # ---------- Pydantic v2 实现 ----------

    class User(BaseModel):
        """
        用户模型。

        Attributes:
            id: 用户唯一标识
            username: 用户名
            role: 角色（admin/user/viewer）
            api_key: 关联的 API Key（可选，仅 API Key 认证时有值）
            created_at: 创建时间（ISO 8601 格式）
            is_active: 是否激活
        """

        id: str
        username: str
        role: str = Field(default=Role.USER)
        api_key: Optional[str] = None
        created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
        is_active: bool = True

        def to_dict(self) -> Dict[str, Any]:
            """序列化为字典。"""
            return self.model_dump()

        @classmethod
        def from_dict(cls, data: Dict[str, Any]) -> "User":
            """从字典反序列化。"""
            return cls(**data)

    class TokenData(BaseModel):
        """
        JWT 令牌载荷模型。

        Attributes:
            user_id: 用户 ID
            username: 用户名
            role: 用户角色
            exp: 过期时间（Unix 时间戳）
            iat: 签发时间（Unix 时间戳）
        """

        user_id: str
        username: str
        role: str = Field(default=Role.USER)
        exp: int = 0
        iat: int = 0

        def to_dict(self) -> Dict[str, Any]:
            """序列化为字典。"""
            return self.model_dump()

        @classmethod
        def from_dict(cls, data: Dict[str, Any]) -> "TokenData":
            """从字典反序列化。"""
            return cls(**data)

else:
    # ---------- dataclass 回退实现 ----------

    @_dataclass
    class User:
        """
        用户模型。

        Attributes:
            id: 用户唯一标识
            username: 用户名
            role: 角色（admin/user/viewer）
            api_key: 关联的 API Key（可选，仅 API Key 认证时有值）
            created_at: 创建时间（ISO 8601 格式）
            is_active: 是否激活
        """

        id: str
        username: str
        role: str = Role.USER
        api_key: Optional[str] = None
        created_at: str = _dc_field(
            default_factory=lambda: datetime.now().isoformat()
        )
        is_active: bool = True

        def to_dict(self) -> Dict[str, Any]:
            """序列化为字典。"""
            return {
                "id": self.id,
                "username": self.username,
                "role": self.role,
                "api_key": self.api_key,
                "created_at": self.created_at,
                "is_active": self.is_active,
            }

        @classmethod
        def from_dict(cls, data: Dict[str, Any]) -> "User":
            """从字典反序列化。"""
            return cls(
                id=data["id"],
                username=data["username"],
                role=data.get("role", Role.USER),
                api_key=data.get("api_key"),
                created_at=data.get("created_at", datetime.now().isoformat()),
                is_active=data.get("is_active", True),
            )

    @_dataclass
    class TokenData:
        """
        JWT 令牌载荷模型。

        Attributes:
            user_id: 用户 ID
            username: 用户名
            role: 用户角色
            exp: 过期时间（Unix 时间戳）
            iat: 签发时间（Unix 时间戳）
        """

        user_id: str
        username: str
        role: str = Role.USER
        exp: int = 0
        iat: int = 0

        def to_dict(self) -> Dict[str, Any]:
            """序列化为字典。"""
            return {
                "user_id": self.user_id,
                "username": self.username,
                "role": self.role,
                "exp": self.exp,
                "iat": self.iat,
            }

        @classmethod
        def from_dict(cls, data: Dict[str, Any]) -> "TokenData":
            """从字典反序列化。"""
            return cls(
                user_id=data["user_id"],
                username=data["username"],
                role=data.get("role", Role.USER),
                exp=data.get("exp", 0),
                iat=data.get("iat", 0),
            )


# ==================== 模块自测 ====================

if __name__ == "__main__":
    print("=== 认证模型自测 ===")
    print(f"Pydantic 可用: {_HAS_PYDANTIC}")

    # 权限矩阵检查
    print(f"\nadmin 权限: {get_permissions(Role.ADMIN)}")
    print(f"user 权限: {get_permissions(Role.USER)}")
    print(f"viewer 权限: {get_permissions(Role.VIEWER)}")

    # 权限检查
    print(f"\nadmin 可以 reset: {has_permission(Role.ADMIN, Permission.RESET)}")
    print(f"user 可以 reset: {has_permission(Role.USER, Permission.RESET)}")
    print(f"viewer 可以 query: {has_permission(Role.VIEWER, Permission.QUERY)}")
    print(f"viewer 可以 ingest: {has_permission(Role.VIEWER, Permission.INGEST)}")

    # 用户模型
    user = User(id="u001", username="testuser", role=Role.USER)
    print(f"\n用户: {user.to_dict()}")
    print(f"从字典恢复: {User.from_dict(user.to_dict()).to_dict()}")

    # 令牌数据
    token_data = TokenData(user_id="u001", username="testuser", role=Role.USER, exp=9999999999, iat=1000000000)
    print(f"\n令牌数据: {token_data.to_dict()}")

    print("\n=== 自测完成 ===")
