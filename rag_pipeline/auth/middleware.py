# -*- coding: utf-8 -*-
"""
FastAPI 认证中间件
==================
为 FastAPI 应用提供统一的认证中间件，支持 JWT Bearer Token 和 API Key 两种认证方式。

认证流程：
1. 检查是否启用认证（环境变量 RAG_AUTH_ENABLED，默认 False 方便开发）
2. 检查请求路径是否在白名单中（白名单路径无需认证）
3. 尝试从 Authorization: Bearer <token> 提取 JWT 并验证
4. 若 JWT 认证失败，尝试从 X-API-Key: <key> 提取 API Key 并验证
5. 认证成功：将用户信息存入 request.state.user，继续处理请求
6. 认证失败：返回 401 JSON 响应

集成方式：
    from fastapi import FastAPI
    from rag_pipeline.auth.middleware import create_auth_middleware

    app = FastAPI()
    create_auth_middleware(app)  # 注册认证中间件

    # 启用认证：
    #   设置环境变量 RAG_AUTH_ENABLED=true
    #   或在代码中传入 enabled=True
"""

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .jwt_manager import JWTManager
from .api_key_manager import APIKeyManager
from .models import User


# ==================== 常量 ====================

#: 无需认证的白名单路径
WHITELIST_PATHS: frozenset = frozenset(
    {
        "/",               # 首页
        "/api/health",     # 健康检查
        "/api/docs",       # API 文档
        "/openapi.json",   # OpenAPI Schema
        "/docs",           # Swagger UI
        "/redoc",          # ReDoc 文档
    }
)

#: 认证失败时的默认错误消息
_AUTH_FAILED_MESSAGE = (
    "认证失败：请提供有效的 Authorization: Bearer <token> "
    "或 X-API-Key <key>"
)


# ==================== 中间件工厂 ====================


def create_auth_middleware(
    app: FastAPI,
    jwt_manager: Optional[JWTManager] = None,
    api_key_manager: Optional[APIKeyManager] = None,
    enabled: Optional[bool] = None,
) -> Any:
    """
    创建并注册 FastAPI 认证中间件。

    支持两种认证方式（二选一，JWT 优先）：
    1. Authorization: Bearer <jwt_token>
    2. X-API-Key: <api_key>

    白名单路径无需认证即可访问。

    Args:
        app: FastAPI 应用实例
        jwt_manager: JWT 管理器实例。None 时延迟创建（首次认证时初始化）。
        api_key_manager: API Key 管理器实例。None 时延迟创建。
        enabled: 是否启用认证。None 时从环境变量 RAG_AUTH_ENABLED 读取
                （默认 False，方便开发环境）。

    Returns:
        注册的中间件函数（已通过 @app.middleware 装饰器注册到 app）

    Examples:
        # 基本用法（从环境变量控制开关）
        app = FastAPI()
        create_auth_middleware(app)

        # 显式启用认证
        create_auth_middleware(app, enabled=True)

        # 自定义管理器
        jwt_mgr = JWTManager(secret_key="my-secret")
        api_key_mgr = APIKeyManager()
        create_auth_middleware(app, jwt_manager=jwt_mgr, api_key_manager=api_key_mgr)
    """
    # 延迟初始化的管理器（闭包变量）
    _managers: Dict[str, Optional[Any]] = {
        "jwt": jwt_manager,
        "api_key": api_key_manager,
    }

    def _get_jwt_manager() -> JWTManager:
        """延迟获取 JWT 管理器实例。"""
        if _managers["jwt"] is None:
            _managers["jwt"] = JWTManager()
        return _managers["jwt"]

    def _get_api_key_manager() -> APIKeyManager:
        """延迟获取 API Key 管理器实例。"""
        if _managers["api_key"] is None:
            _managers["api_key"] = APIKeyManager()
        return _managers["api_key"]

    def _is_auth_enabled() -> bool:
        """
        判断是否启用认证。

        优先使用传入的 enabled 参数，其次从环境变量 RAG_AUTH_ENABLED 读取。
        环境变量接受: true/1/yes（不区分大小写）为启用。
        """
        if enabled is not None:
            return enabled
        return os.environ.get("RAG_AUTH_ENABLED", "false").lower() in (
            "true",
            "1",
            "yes",
        )

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next: Any) -> Any:
        """
        HTTP 认证中间件。

        执行流程：
        1. 认证未启用 -> 直接放行
        2. 白名单路径 -> 直接放行
        3. 尝试 JWT Bearer 认证
        4. 尝试 API Key 认证
        5. 认证成功 -> 设置 request.state.user，继续处理
        6. 认证失败 -> 返回 401 JSON
        """
        # ---------- 步骤1: 检查是否启用认证 ----------
        if not _is_auth_enabled():
            return await call_next(request)

        # ---------- 步骤2: 检查白名单路径 ----------
        path = request.url.path
        if path in WHITELIST_PATHS:
            return await call_next(request)

        # ---------- 步骤3: 尝试认证 ----------
        user: Optional[User] = None

        # 方式1: Authorization: Bearer <jwt_token>
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            if token:
                try:
                    jwt_mgr = _get_jwt_manager()
                    token_data = jwt_mgr.verify_token(token)
                    user = User(
                        id=token_data.user_id,
                        username=token_data.username,
                        role=token_data.role,
                    )
                except Exception:
                    # JWT 验证失败，继续尝试 API Key 认证
                    pass

        # 方式2: X-API-Key: <api_key>
        if user is None:
            api_key = request.headers.get("x-api-key", "")
            if api_key:
                try:
                    api_key_mgr = _get_api_key_manager()
                    user = api_key_mgr.verify_key(api_key)
                except Exception:
                    # API Key 验证失败
                    pass

        # ---------- 步骤4: 认证结果处理 ----------
        if user is None:
            # 认证失败：返回 401
            return JSONResponse(
                status_code=401,
                content={"detail": _AUTH_FAILED_MESSAGE},
                media_type="application/json",
            )

        # 认证成功：将用户信息存入 request.state
        request.state.user = user

        # 继续处理请求
        response = await call_next(request)
        return response

    return auth_middleware


# ==================== 辅助函数 ====================


def get_current_user(request: Request) -> Optional[User]:
    """
    从请求状态中获取当前认证用户。

    供路由处理函数调用，获取中间件设置的认证用户信息。

    Args:
        request: FastAPI 请求对象

    Returns:
        当前用户 User 对象，未认证时返回 None

    Examples:
        @app.get("/api/me")
        async def who_am_i(request: Request):
            user = get_current_user(request)
            if user:
                return {"username": user.username, "role": user.role}
            return {"detail": "未认证"}
    """
    return getattr(request.state, "user", None)


# ==================== 模块自测 ====================

if __name__ == "__main__":
    print("=== 认证中间件自测 ===")
    print(f"白名单路径: {sorted(WHITELIST_PATHS)}")

    # 演示中间件创建（需要 FastAPI 已安装）
    try:
        app = FastAPI(title="测试应用")

        # 注册中间件（默认不启用认证）
        middleware = create_auth_middleware(app)
        print(f"中间件已注册: {middleware.__name__}")

        # 显式启用认证
        create_auth_middleware(app, enabled=True)
        print("启用认证的中间件已注册")

        # 自定义管理器
        jwt_mgr = JWTManager(secret_key="test_secret")
        api_key_mgr = APIKeyManager(db_path=":memory:")
        create_auth_middleware(
            app,
            jwt_manager=jwt_mgr,
            api_key_manager=api_key_mgr,
            enabled=True,
        )
        print("自定义管理器的中间件已注册")

        print("\n中间件创建成功！")
        print("提示: 启用认证请设置环境变量 RAG_AUTH_ENABLED=true")

    except Exception as e:
        print(f"测试失败: {e}")

    print("\n=== 自测完成 ===")
