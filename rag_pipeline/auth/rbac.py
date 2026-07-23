# -*- coding: utf-8 -*-
"""
RBAC 权限检查
=============
提供基于角色的访问控制（RBAC）权限检查功能。

支持两种使用方式：

1. FastAPI 依赖注入（推荐）：
   ─────────────────────────
   作为路由参数的默认值，FastAPI 自动注入已认证的用户对象。

   @app.post("/api/ingest/file")
   async def ingest_file(
       file: UploadFile = File(...),
       user: User = require_permission("ingest")
   ):
       # user 已通过权限检查，可直接使用
       ...

2. 装饰器方式：
   ─────────────────────────
   作为装饰器叠加在路由函数上。使用此方式时，端点函数需包含
   `request: Request` 参数，以便获取请求对象进行权限验证。

   from fastapi import Request

   @app.post("/api/ingest/text")
   @require_permission_decorator("ingest")
   async def ingest_text(request: Request, text: str):
       user = get_current_user(request)
       ...

权限矩阵（详见 models.RBAC_MATRIX）：
    admin : 所有权限
    user  : ingest, query, view_config, view_history
    viewer: query, view_history

错误响应：
    401 — 未认证（request.state.user 不存在）
    403 — 权限不足（角色不拥有所需权限）
"""

from functools import wraps
from typing import Any, Callable

from fastapi import Depends, HTTPException, Request

from .models import RBAC_MATRIX, User
from .middleware import get_current_user


# ==================== 依赖注入版本 ====================


def require_permission(permission: str) -> Any:
    """
    创建权限检查的 FastAPI 依赖。

    返回一个 Depends 对象，可直接作为路由参数的默认值。
    FastAPI 会在请求处理前执行权限检查：
    - 未认证 -> 抛出 401 HTTPException
    - 权限不足 -> 抛出 403 HTTPException
    - 通过检查 -> 返回当前 User 对象

    Args:
        permission: 所需权限名称（参见 Permission 类常量）
                    如 "ingest", "query", "config", "view_config",
                    "reset", "delete", "view_history"

    Returns:
        FastAPI Depends 对象

    Raises:
        HTTPException(401): 未认证
        HTTPException(403): 权限不足

    Examples:
        from rag_pipeline.auth import require_permission, Permission

        @app.post("/api/ingest/file")
        async def ingest_file(
            file: UploadFile = File(...),
            user: User = require_permission(Permission.INGEST)
        ):
            return {"user": user.username, "file": file.filename}

        @app.get("/api/config")
        async def get_config(
            user: User = require_permission(Permission.VIEW_CONFIG)
        ):
            return {"config": ...}
    """

    def _check_permission(request: Request) -> User:
        """
        权限检查依赖函数。

        从 request.state.user 获取认证用户（由中间件设置），
        检查其角色是否拥有指定权限。
        """
        # 获取中间件设置的认证用户
        user = get_current_user(request)

        if user is None:
            raise HTTPException(
                status_code=401,
                detail="未认证：请提供有效的 Authorization: Bearer <token> "
                "或 X-API-Key <key>",
            )

        # 检查 RBAC 权限
        allowed_permissions = RBAC_MATRIX.get(user.role, set())
        if permission not in allowed_permissions:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"权限不足：操作需要 '{permission}' 权限，"
                    f"当前角色 '{user.role}' 无此权限。"
                    f"角色 '{user.role}' 拥有的权限: "
                    f"{sorted(allowed_permissions) if allowed_permissions else '无'}"
                ),
            )

        return user

    return Depends(_check_permission)


# ==================== 装饰器版本 ====================


def require_permission_decorator(permission: str) -> Callable:
    """
    权限检查装饰器。

    作为装饰器叠加在路由函数上，在函数执行前进行权限检查。

    注意：使用此装饰器的端点函数必须包含 `request: Request` 参数，
    以便装饰器能获取请求对象。这是 FastAPI 的标准做法，
    FastAPI 会自动注入 Request 对象。

    Args:
        permission: 所需权限名称

    Returns:
        装饰器函数

    Raises:
        HTTPException(401): 未认证
        HTTPException(403): 权限不足
        HTTPException(500): 无法获取请求对象

    Examples:
        from fastapi import Request
        from rag_pipeline.auth import require_permission_decorator

        @app.post("/api/reset")
        @require_permission_decorator("reset")
        async def reset_pipeline(request: Request):
            user = get_current_user(request)
            return {"reset_by": user.username}
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 尝试从参数中获取 Request 对象
            request = kwargs.get("request")
            if request is None:
                for arg in args:
                    if isinstance(arg, Request):
                        request = arg
                        break

            if request is None:
                raise HTTPException(
                    status_code=500,
                    detail="权限检查失败：无法获取请求对象。"
                    "请确保端点函数包含 'request: Request' 参数。",
                )

            # 获取认证用户
            user = get_current_user(request)
            if user is None:
                raise HTTPException(
                    status_code=401,
                    detail="未认证：请提供有效的 Authorization: Bearer <token> "
                    "或 X-API-Key <key>",
                )

            # 检查 RBAC 权限
            allowed_permissions = RBAC_MATRIX.get(user.role, set())
            if permission not in allowed_permissions:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"权限不足：操作需要 '{permission}' 权限，"
                        f"当前角色 '{user.role}' 无此权限。"
                        f"角色 '{user.role}' 拥有的权限: "
                        f"{sorted(allowed_permissions) if allowed_permissions else '无'}"
                    ),
                )

            # 权限检查通过，执行原函数
            return await func(*args, **kwargs)

        return wrapper

    return decorator


# ==================== 模块自测 ====================

if __name__ == "__main__":
    print("=== RBAC 权限检查自测 ===")

    # 演示依赖工厂创建
    dep = require_permission("ingest")
    print(f"require_permission('ingest') 返回类型: {type(dep).__name__}")

    dep2 = require_permission("query")
    print(f"require_permission('query') 返回类型: {type(dep2).__name__}")

    # 演示装饰器创建
    deco = require_permission_decorator("config")
    print(f"require_permission_decorator('config') 返回类型: {type(deco).__name__}")

    # 演示装饰器使用
    @require_permission_decorator("reset")
    async def dummy_endpoint(request: Request):
        return {"ok": True}

    print(f"装饰后的函数: {dummy_endpoint.__name__} (wraps 保留原名)")

    print("\n=== 自测完成 ===")
