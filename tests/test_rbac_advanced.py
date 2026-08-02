# -*- coding: utf-8 -*-
"""
RBAC 权限检查高级单元测试
==========================
覆盖 ``rag_pipeline/auth/rbac.py`` 的完整行为,包括:

- ``require_permission`` 依赖注入版本:
  - 返回 Depends 对象
  - 内部 ``_check_permission`` 函数:
    - 未认证(user 为 None)-> HTTPException 401
    - 权限不足 -> HTTPException 403(含角色与权限详情)
    - 权限充足 -> 返回 User 对象
- ``require_permission_decorator`` 装饰器版本:
  - 返回可调用装饰器
  - 从 kwargs / args 中提取 Request 对象
  - 无法获取 Request -> HTTPException 500
  - 未认证 -> HTTPException 401
  - 权限不足 -> HTTPException 403
  - 权限充足 -> 执行原函数
  - ``@wraps`` 保留原函数名
- 角色-权限矩阵验证:
  - admin 拥有全部权限(含 config/reset/delete)
  - user 拥有 ingest/query/view_config/view_history
  - viewer 仅拥有 query/view_history
  - 未知角色无任何权限
- 边界情况:空权限集合、权限继承、403 错误消息格式

测试策略:
- 通过 ``Depends.dependency`` 属性直接调用内部权限检查函数
- 使用 ``asyncio.run`` 执行装饰器包装的异步函数(无需 pytest-asyncio)
- 构造 MockRequest 对象模拟 request.state.user 的有/无状态
- 覆盖所有角色 × 关键权限的组合

运行: pytest tests/test_rbac_advanced.py -v
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import Depends, HTTPException, Request

from rag_pipeline.auth.rbac import (
    require_permission,
    require_permission_decorator,
)
from rag_pipeline.auth.models import (
    RBAC_MATRIX,
    Permission,
    Role,
    User,
)


# ==================== Mock 辅助对象 ====================

class MockState:
    """模拟 request.state,可预设或省略 user 属性。"""

    def __init__(self, user=None):
        if user is not None:
            self.user = user


class MockRequest:
    """模拟 FastAPI Request 对象(用于依赖注入版本,不需要 isinstance 检查)。"""

    def __init__(self, user=None):
        self.state = MockState(user=user)


def _run_async(coro):
    """同步执行异步协程(无需 pytest-asyncio)。"""
    return asyncio.run(coro)


def _make_user(role="admin", username="testuser", user_id="u001"):
    """创建测试用 User 对象。"""
    return User(id=user_id, username=username, role=role)


def _make_fastapi_request(user=None):
    """
    创建 isinstance(req, Request) 为 True 的模拟请求对象。

    装饰器版本通过 ``isinstance(arg, Request)`` 从位置参数中提取请求对象,
    因此需要使用 ``MagicMock(spec=Request)`` 使类型检查通过。
    同时正确配置 ``state.user`` 属性:
    - user 不为 None 时设置 state.user = user
    - user 为 None 时 state 无 user 属性(getattr 返回 None)

    Args:
        user: 认证用户对象,None 表示未认证

    Returns:
        兼容 fastapi.Request 的 MagicMock 对象
    """
    req = MagicMock(spec=Request)
    if user is not None:
        req.state = SimpleNamespace(user=user)
    else:
        req.state = SimpleNamespace()
    return req


def _get_check_function(permission):
    """
    从 require_permission 返回的 Depends 对象中提取内部检查函数。

    Args:
        permission: 权限名称

    Returns:
        _check_permission 函数(可直接传入 request 调用)
    """
    dep = require_permission(permission)
    return dep.dependency


# ==================== require_permission 返回值测试 ====================

class TestRequirePermissionReturn:
    """``require_permission`` 返回值类型测试。"""

    @pytest.mark.parametrize("permission", [
        Permission.INGEST,
        Permission.QUERY,
        Permission.CONFIG,
        Permission.VIEW_CONFIG,
        Permission.RESET,
        Permission.DELETE,
        Permission.VIEW_HISTORY,
    ])
    def test_returns_depends_object(self, permission):
        """应返回 Depends 对象。"""
        dep = require_permission(permission)
        assert dep is not None
        assert type(dep).__name__ == "Depends" or isinstance(dep, Depends)

    def test_dependency_is_callable(self):
        """Depends 对象的 dependency 应为可调用函数。"""
        dep = require_permission("ingest")
        assert callable(dep.dependency)

    def test_different_permissions_create_different_deps(self):
        """不同权限应创建不同的 Depends 对象。"""
        dep1 = require_permission("ingest")
        dep2 = require_permission("query")
        # 内部检查函数应是不同的闭包实例
        assert dep1.dependency is not dep2.dependency


# ==================== _check_permission: 未认证 (401) 测试 ====================

class TestCheckPermissionUnauthenticated:
    """``_check_permission`` 未认证场景测试。"""

    @pytest.mark.parametrize("permission", [
        Permission.INGEST,
        Permission.QUERY,
        Permission.CONFIG,
    ])
    def test_no_user_raises_401(self, permission):
        """request.state.user 未设置时应抛出 401 HTTPException。"""
        check_fn = _get_check_function(permission)
        request = MockRequest(user=None)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert exc_info.value.status_code == 401
        assert "未认证" in exc_info.value.detail
        assert "Bearer" in exc_info.value.detail

    def test_401_detail_mentions_auth_methods(self):
        """401 错误详情应提示 Bearer 和 API Key 两种认证方式。"""
        check_fn = _get_check_function(Permission.QUERY)
        request = MockRequest(user=None)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        detail = exc_info.value.detail
        assert "Authorization" in detail or "Bearer" in detail
        assert "X-API-Key" in detail or "API" in detail


# ==================== _check_permission: 权限充足测试 ====================

class TestCheckPermissionAllowed:
    """``_check_permission`` 权限充足场景测试。"""

    @pytest.mark.parametrize("permission", [
        Permission.INGEST,
        Permission.QUERY,
        Permission.CONFIG,
        Permission.VIEW_CONFIG,
        Permission.RESET,
        Permission.DELETE,
        Permission.VIEW_HISTORY,
    ])
    def test_admin_all_permissions_allowed(self, permission):
        """admin 角色应通过所有权限检查。"""
        user = _make_user(role=Role.ADMIN)
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        result = check_fn(request)
        assert result is user
        assert result.role == Role.ADMIN

    @pytest.mark.parametrize("permission", [
        Permission.INGEST,
        Permission.QUERY,
        Permission.VIEW_CONFIG,
        Permission.VIEW_HISTORY,
    ])
    def test_user_allowed_permissions(self, permission):
        """user 角色应通过其拥有的权限检查。"""
        user = _make_user(role=Role.USER)
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        result = check_fn(request)
        assert result is user
        assert result.role == Role.USER

    @pytest.mark.parametrize("permission", [
        Permission.QUERY,
        Permission.VIEW_HISTORY,
    ])
    def test_viewer_allowed_permissions(self, permission):
        """viewer 角色应通过其拥有的权限检查。"""
        user = _make_user(role=Role.VIEWER)
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        result = check_fn(request)
        assert result is user
        assert result.role == Role.VIEWER

    def test_returns_user_object(self):
        """权限检查通过后应返回完整的 User 对象。"""
        original_user = _make_user(
            role=Role.ADMIN, username="alice", user_id="u123",
        )
        check_fn = _get_check_function(Permission.CONFIG)
        request = MockRequest(user=original_user)

        result = check_fn(request)
        assert result.id == "u123"
        assert result.username == "alice"
        assert result.role == "admin"


# ==================== _check_permission: 权限不足 (403) 测试 ====================

class TestCheckPermissionDenied:
    """``_check_permission`` 权限不足场景测试。"""

    @pytest.mark.parametrize("permission", [
        Permission.CONFIG,
        Permission.RESET,
        Permission.DELETE,
    ])
    def test_user_denied_admin_permissions(self, permission):
        """user 角色不应拥有 admin 专属权限(config/reset/delete)。"""
        user = _make_user(role=Role.USER)
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert exc_info.value.status_code == 403
        assert "权限不足" in exc_info.value.detail

    @pytest.mark.parametrize("permission", [
        Permission.INGEST,
        Permission.CONFIG,
        Permission.RESET,
        Permission.DELETE,
    ])
    def test_viewer_denied_higher_permissions(self, permission):
        """viewer 角色不应拥有 ingest/config/reset/delete 权限。"""
        user = _make_user(role=Role.VIEWER)
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert exc_info.value.status_code == 403

    def test_403_detail_contains_permission_name(self):
        """403 错误详情应包含所需权限名称。"""
        user = _make_user(role=Role.USER)
        check_fn = _get_check_function(Permission.RESET)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert "reset" in exc_info.value.detail

    def test_403_detail_contains_role_name(self):
        """403 错误详情应包含当前角色名称。"""
        user = _make_user(role=Role.VIEWER)
        check_fn = _get_check_function(Permission.INGEST)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert "viewer" in exc_info.value.detail

    def test_403_detail_lists_owned_permissions(self):
        """403 错误详情应列出当前角色拥有的权限。"""
        user = _make_user(role=Role.USER)
        check_fn = _get_check_function(Permission.DELETE)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        detail = exc_info.value.detail
        # user 拥有的权限应出现在详情中
        assert "ingest" in detail
        assert "query" in detail

    def test_admin_never_denied(self):
        """admin 角色不应被任何权限拒绝。"""
        user = _make_user(role=Role.ADMIN)
        for permission in Permission.ALL_PERMISSIONS:
            check_fn = _get_check_function(permission)
            request = MockRequest(user=user)
            result = check_fn(request)
            assert result is user


# ==================== _check_permission: 未知角色测试 ====================

class TestCheckPermissionUnknownRole:
    """``_check_permission`` 未知角色边界测试。"""

    def test_unknown_role_denied_all(self):
        """未知角色应被所有权限拒绝(403)。"""
        user = _make_user(role="superadmin")
        check_fn = _get_check_function(Permission.QUERY)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert exc_info.value.status_code == 403

    def test_unknown_role_empty_permissions_detail(self):
        """未知角色的 403 详情应显示 '无' 权限。"""
        user = _make_user(role="ghost")
        check_fn = _get_check_function(Permission.QUERY)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        # RBAC_MATRIX.get("ghost", set()) 返回空集合
        # 详情中 allowed_permissions 为空时显示 '无'
        assert "无" in exc_info.value.detail or "[]" in exc_info.value.detail

    @pytest.mark.parametrize("permission", list(Permission.ALL_PERMISSIONS))
    def test_unknown_role_denied_every_permission(self, permission):
        """未知角色应对所有权限返回 403。"""
        user = _make_user(role="nonexistent_role")
        check_fn = _get_check_function(permission)
        request = MockRequest(user=user)

        with pytest.raises(HTTPException) as exc_info:
            check_fn(request)

        assert exc_info.value.status_code == 403


# ==================== 角色-权限矩阵完整性测试 ====================

class TestRBACMatrixCompleteness:
    """RBAC 权限矩阵完整性验证。"""

    def test_all_roles_in_matrix(self):
        """所有合法角色都应在 RBAC_MATRIX 中有定义。"""
        for role in Role.ALL_ROLES:
            assert role in RBAC_MATRIX

    def test_admin_has_all_permissions(self):
        """admin 应拥有 Permission.ALL_PERMISSIONS 中的所有权限。"""
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        assert admin_perms == Permission.ALL_PERMISSIONS

    def test_user_permissions_subset_of_admin(self):
        """user 权限应是 admin 权限的子集。"""
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        user_perms = RBAC_MATRIX[Role.USER]
        assert user_perms.issubset(admin_perms)

    def test_viewer_permissions_subset_of_user(self):
        """viewer 权限应是 user 权限的子集(权限继承)。"""
        user_perms = RBAC_MATRIX[Role.USER]
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert viewer_perms.issubset(user_perms)

    def test_user_excludes_admin_only_permissions(self):
        """user 不应拥有 config/reset/delete 权限。"""
        user_perms = RBAC_MATRIX[Role.USER]
        assert Permission.CONFIG not in user_perms
        assert Permission.RESET not in user_perms
        assert Permission.DELETE not in user_perms

    def test_viewer_excludes_user_only_permissions(self):
        """viewer 不应拥有 ingest/view_config 权限。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert Permission.INGEST not in viewer_perms
        assert Permission.VIEW_CONFIG not in viewer_perms
        assert Permission.CONFIG not in viewer_perms
        assert Permission.RESET not in viewer_perms
        assert Permission.DELETE not in viewer_perms

    def test_permission_hierarchy(self):
        """权限层级:admin > user > viewer(权限递减)。"""
        admin_count = len(RBAC_MATRIX[Role.ADMIN])
        user_count = len(RBAC_MATRIX[Role.USER])
        viewer_count = len(RBAC_MATRIX[Role.VIEWER])
        assert admin_count > user_count > viewer_count


# ==================== require_permission_decorator: 基础测试 ====================

class TestRequirePermissionDecoratorBasic:
    """``require_permission_decorator`` 装饰器基础测试。"""

    def test_returns_decorator(self):
        """应返回可调用的装饰器。"""
        deco = require_permission_decorator("config")
        assert callable(deco)

    def test_decorator_returns_callable(self):
        """装饰器应用后应返回可调用对象。"""
        @require_permission_decorator("query")
        async def endpoint(request):
            return {"ok": True}

        assert callable(endpoint)

    def test_wraps_preserves_function_name(self):
        """@wraps 应保留原函数名。"""
        @require_permission_decorator("reset")
        async def my_endpoint(request):
            return {"ok": True}

        assert my_endpoint.__name__ == "my_endpoint"

    def test_wraps_preserves_docstring(self):
        """@wraps 应保留原函数文档字符串。"""
        @require_permission_decorator("reset")
        async def documented_endpoint(request):
            """这是端点文档。"""
            return {"ok": True}

        assert "这是端点文档" in (documented_endpoint.__doc__ or "")


# ==================== require_permission_decorator: 权限检查测试 ====================

class TestDecoratorPermissionCheck:
    """装饰器版本权限检查测试。"""

    def test_admin_allowed_executes_function(self):
        """admin 权限充足时应执行原函数。"""
        @require_permission_decorator(Permission.CONFIG)
        async def config_endpoint(request):
            return {"result": "config_data"}

        user = _make_user(role=Role.ADMIN)
        request = _make_fastapi_request(user=user)

        result = _run_async(config_endpoint(request=request))
        assert result == {"result": "config_data"}

    def test_user_denied_raises_403(self):
        """user 权限不足时应抛出 403。"""
        @require_permission_decorator(Permission.DELETE)
        async def delete_endpoint(request):
            return {"deleted": True}

        user = _make_user(role=Role.USER)
        request = _make_fastapi_request(user=user)

        with pytest.raises(HTTPException) as exc_info:
            _run_async(delete_endpoint(request=request))

        assert exc_info.value.status_code == 403

    def test_unauthenticated_raises_401(self):
        """未认证时应抛出 401。"""
        @require_permission_decorator(Permission.QUERY)
        async def query_endpoint(request):
            return {"data": []}

        request = _make_fastapi_request(user=None)

        with pytest.raises(HTTPException) as exc_info:
            _run_async(query_endpoint(request=request))

        assert exc_info.value.status_code == 401

    def test_viewer_allowed_for_query(self):
        """viewer 应能执行 query 权限的端点。"""
        @require_permission_decorator(Permission.QUERY)
        async def query_endpoint(request):
            return {"results": ["doc1", "doc2"]}

        user = _make_user(role=Role.VIEWER)
        request = _make_fastapi_request(user=user)

        result = _run_async(query_endpoint(request=request))
        assert result == {"results": ["doc1", "doc2"]}

    def test_viewer_denied_for_ingest(self):
        """viewer 不应能执行 ingest 权限的端点。"""
        @require_permission_decorator(Permission.INGEST)
        async def ingest_endpoint(request):
            return {"ingested": True}

        user = _make_user(role=Role.VIEWER)
        request = _make_fastapi_request(user=user)

        with pytest.raises(HTTPException) as exc_info:
            _run_async(ingest_endpoint(request=request))

        assert exc_info.value.status_code == 403

    def test_function_receives_additional_args(self):
        """装饰后的函数应能接收除 request 外的其他参数。"""
        @require_permission_decorator(Permission.INGEST)
        async def ingest_text(request, text, metadata=None):
            return {"text": text, "metadata": metadata}

        user = _make_user(role=Role.USER)
        request = _make_fastapi_request(user=user)

        result = _run_async(
            ingest_text(request=request, text="hello", metadata={"source": "test"})
        )
        assert result == {"text": "hello", "metadata": {"source": "test"}}


# ==================== require_permission_decorator: Request 提取测试 ====================

class TestDecoratorRequestExtraction:
    """装饰器从参数中提取 Request 对象的测试。"""

    def test_request_from_kwargs(self):
        """应能从 kwargs 中提取 request。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(request):
            return {"ok": True}

        user = _make_user(role=Role.ADMIN)
        request = _make_fastapi_request(user=user)

        result = _run_async(endpoint(request=request))
        assert result == {"ok": True}

    def test_request_from_args(self):
        """应能从位置参数中提取 Request 对象。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(request):
            return {"ok": True}

        user = _make_user(role=Role.ADMIN)
        request = _make_fastapi_request(user=user)

        result = _run_async(endpoint(request))
        assert result == {"ok": True}

    def test_request_from_args_with_other_params(self):
        """应能从混合参数中提取 Request 对象。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(request, query_text, top_k=5):
            return {"query": query_text, "top_k": top_k}

        user = _make_user(role=Role.USER)
        request = _make_fastapi_request(user=user)

        result = _run_async(endpoint(request, "搜索内容", top_k=10))
        assert result == {"query": "搜索内容", "top_k": 10}

    def test_no_request_raises_500(self):
        """无法获取 Request 对象时应抛出 500。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(text):
            return {"text": text}

        with pytest.raises(HTTPException) as exc_info:
            _run_async(endpoint(text="no request here"))

        assert exc_info.value.status_code == 500
        assert "请求对象" in exc_info.value.detail

    def test_no_args_raises_500(self):
        """无任何参数时应抛出 500。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint():
            return {"ok": True}

        with pytest.raises(HTTPException) as exc_info:
            _run_async(endpoint())

        assert exc_info.value.status_code == 500

    def test_non_request_args_ignored(self):
        """非 Request 类型的参数应被忽略,继续查找。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(text, request, top_k):
            return {"text": text, "top_k": top_k}

        user = _make_user(role=Role.ADMIN)
        request = _make_fastapi_request(user=user)

        result = _run_async(endpoint("搜索", request, 5))
        assert result == {"text": "搜索", "top_k": 5}


# ==================== require_permission_decorator: 未知角色测试 ====================

class TestDecoratorUnknownRole:
    """装饰器版本未知角色边界测试。"""

    def test_unknown_role_denied(self):
        """未知角色应被装饰器拒绝(403)。"""
        @require_permission_decorator(Permission.QUERY)
        async def endpoint(request):
            return {"ok": True}

        user = _make_user(role="unknown_role")
        request = _make_fastapi_request(user=user)

        with pytest.raises(HTTPException) as exc_info:
            _run_async(endpoint(request=request))

        assert exc_info.value.status_code == 403

    def test_unknown_role_403_detail_shows_no_permissions(self):
        """未知角色的 403 详情应显示无权限。"""
        @require_permission_decorator(Permission.RESET)
        async def endpoint(request):
            return {"ok": True}

        user = _make_user(role="ghost")
        request = _make_fastapi_request(user=user)

        with pytest.raises(HTTPException) as exc_info:
            _run_async(endpoint(request=request))

        assert exc_info.value.status_code == 403
        assert "无" in exc_info.value.detail or "[]" in exc_info.value.detail


# ==================== 两版本一致性测试 ====================

class TestVersionConsistency:
    """依赖注入版本与装饰器版本行为一致性测试。"""

    @pytest.mark.parametrize("role,permission,should_pass", [
        (Role.ADMIN, Permission.CONFIG, True),
        (Role.ADMIN, Permission.DELETE, True),
        (Role.ADMIN, Permission.RESET, True),
        (Role.USER, Permission.INGEST, True),
        (Role.USER, Permission.QUERY, True),
        (Role.USER, Permission.CONFIG, False),
        (Role.USER, Permission.DELETE, False),
        (Role.VIEWER, Permission.QUERY, True),
        (Role.VIEWER, Permission.VIEW_HISTORY, True),
        (Role.VIEWER, Permission.INGEST, False),
        (Role.VIEWER, Permission.CONFIG, False),
    ])
    def test_both_versions_agree(self, role, permission, should_pass):
        """依赖注入版本与装饰器版本对同一角色-权限组合应给出一致结果。"""
        user = _make_user(role=role)

        # 依赖注入版本
        check_fn = _get_check_function(permission)
        dep_request = MockRequest(user=user)

        # 装饰器版本
        @require_permission_decorator(permission)
        async def endpoint(request):
            return {"ok": True}

        deco_request = _make_fastapi_request(user=user)

        if should_pass:
            # 两版本都应通过
            dep_result = check_fn(dep_request)
            assert dep_result is user

            deco_result = _run_async(endpoint(request=deco_request))
            assert deco_result == {"ok": True}
        else:
            # 两版本都应抛出 403
            with pytest.raises(HTTPException) as dep_exc:
                check_fn(dep_request)
            assert dep_exc.value.status_code == 403

            with pytest.raises(HTTPException) as deco_exc:
                _run_async(endpoint(request=deco_request))
            assert deco_exc.value.status_code == 403

    def test_both_versions_raise_401_for_unauthenticated(self):
        """两版本对未认证请求都应抛出 401。"""
        permission = Permission.QUERY

        # 依赖注入版本
        check_fn = _get_check_function(permission)
        dep_request = MockRequest(user=None)
        with pytest.raises(HTTPException) as dep_exc:
            check_fn(dep_request)
        assert dep_exc.value.status_code == 401

        # 装饰器版本
        @require_permission_decorator(permission)
        async def endpoint(request):
            return {"ok": True}

        deco_request = _make_fastapi_request(user=None)
        with pytest.raises(HTTPException) as deco_exc:
            _run_async(endpoint(request=deco_request))
        assert deco_exc.value.status_code == 401


# ==================== 权限继承层级验证 ====================

class TestPermissionInheritance:
    """权限继承层级验证(admin > user > viewer)。"""

    def test_admin_inherits_all_user_permissions(self):
        """admin 应包含 user 的所有权限。"""
        user_perms = RBAC_MATRIX[Role.USER]
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        assert user_perms.issubset(admin_perms)

    def test_user_inherits_all_viewer_permissions(self):
        """user 应包含 viewer 的所有权限。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        user_perms = RBAC_MATRIX[Role.USER]
        assert viewer_perms.issubset(user_perms)

    def test_admin_inherits_all_viewer_permissions(self):
        """admin 应包含 viewer 的所有权限(传递继承)。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        assert viewer_perms.issubset(admin_perms)

    def test_permission_count_decreases_down_hierarchy(self):
        """权限数量应沿层级递减。"""
        counts = {
            Role.ADMIN: len(RBAC_MATRIX[Role.ADMIN]),
            Role.USER: len(RBAC_MATRIX[Role.USER]),
            Role.VIEWER: len(RBAC_MATRIX[Role.VIEWER]),
        }
        assert counts[Role.ADMIN] > counts[Role.USER] > counts[Role.VIEWER]

    def test_shared_permissions_all_roles_have(self):
        """query 和 view_history 应是所有角色共有的权限。"""
        for role in Role.ALL_ROLES:
            perms = RBAC_MATRIX[role]
            assert Permission.QUERY in perms
            assert Permission.VIEW_HISTORY in perms
