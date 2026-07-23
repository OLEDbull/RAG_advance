# -*- coding: utf-8 -*-
"""
认证授权系统
============
为 RAG 流水线提供完整的生产级认证与授权功能。

模块组成：
    models.py          — 用户与权限模型（Pydantic/dataclass + RBAC 矩阵）
    jwt_manager.py     — JWT 令牌管理（HS256/RS256，多后端自适应）
    api_key_manager.py — API Key 管理（SQLite 持久化 / 内存回退）
    middleware.py      — FastAPI 认证中间件（Bearer + API Key 双认证）
    rbac.py            — RBAC 权限检查（Depends 依赖 + 装饰器）

快速开始：
    from rag_pipeline.auth import (
        JWTManager, APIKeyManager, create_auth_middleware,
        require_permission, User, Role, Permission,
    )

    # 1. 初始化管理器
    jwt_mgr = JWTManager(secret_key="your-secret-key")
    api_key_mgr = APIKeyManager()

    # 2. 创建用户凭证
    token = jwt_mgr.create_access_token("u001", "alice", "admin")
    api_key = api_key_mgr.create_key("bob", "user")

    # 3. 集成到 FastAPI 应用
    from fastapi import FastAPI
    app = FastAPI()
    create_auth_middleware(app, jwt_manager=jwt_mgr, api_key_manager=api_key_mgr)

    # 4. 在路由上添加权限检查
    @app.post("/api/ingest/file")
    async def ingest_file(user: User = require_permission("ingest")):
        return {"user": user.username}

环境变量配置：
    RAG_JWT_SECRET    — JWT HS256 签名密钥（生产环境必须设置）
    RAG_AUTH_ENABLED  — 是否启用认证（true/1/yes 启用，默认 false）

依赖说明：
    核心模块（models, jwt_manager, api_key_manager）仅需 Python 标准库。
    中间件和权限检查（middleware, rbac）需要 FastAPI。
    RS256 签名算法需要 cryptography 库（已安装）。
    如果安装了 PyJWT 或 python-jose，JWT 管理器会自动优先使用。
"""

# ==================== 核心模块（始终可用） ====================

from .models import (
    User,
    TokenData,
    Role,
    Permission,
    RBAC_MATRIX,
    has_permission,
    get_permissions,
)
from .jwt_manager import (
    JWTManager,
    JWTError,
    JWTExpiredError,
    JWTInvalidTokenError,
)
from .api_key_manager import (
    APIKeyManager,
    APIKeyError,
    APIKeyNotFoundError,
    APIKeyRevokedError,
    InvalidRoleError,
)

# ==================== FastAPI 模块（需要 FastAPI 已安装） ====================

try:
    from .middleware import (
        create_auth_middleware,
        get_current_user,
        WHITELIST_PATHS,
    )
    from .rbac import (
        require_permission,
        require_permission_decorator,
    )
    _FASTAPI_AVAILABLE = True
except ImportError:
    # FastAPI 未安装时，中间件和权限检查不可用
    # 但核心认证功能（JWT、API Key）仍可独立使用
    _FASTAPI_AVAILABLE = False
    create_auth_middleware = None  # type: ignore
    get_current_user = None  # type: ignore
    WHITELIST_PATHS = None  # type: ignore
    require_permission = None  # type: ignore
    require_permission_decorator = None  # type: ignore


# ==================== 公开 API ====================

__all__ = [
    # 模型
    "User",
    "TokenData",
    "Role",
    "Permission",
    "RBAC_MATRIX",
    "has_permission",
    "get_permissions",
    # JWT 管理
    "JWTManager",
    "JWTError",
    "JWTExpiredError",
    "JWTInvalidTokenError",
    # API Key 管理
    "APIKeyManager",
    "APIKeyError",
    "APIKeyNotFoundError",
    "APIKeyRevokedError",
    "InvalidRoleError",
    # FastAPI 中间件（需要 FastAPI）
    "create_auth_middleware",
    "get_current_user",
    "WHITELIST_PATHS",
    # RBAC 权限检查（需要 FastAPI）
    "require_permission",
    "require_permission_decorator",
]

# 版本信息
__version__ = "1.0.0"
