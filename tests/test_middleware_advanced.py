# -*- coding: utf-8 -*-
"""
认证中间件高级单元测试
========================
覆盖 ``rag_pipeline/auth/middleware.py`` 的完整行为,包括:

- ``create_auth_middleware`` 工厂函数:中间件创建与注册
- ``_is_auth_enabled`` 认证开关:enabled 参数优先、环境变量回退
- ``_get_jwt_manager`` / ``_get_api_key_manager`` 延迟初始化
- ``auth_middleware`` 中间件核心逻辑:
  - 认证未启用 -> 直接放行
  - 白名单路径 -> 直接放行(含 /static/ 前缀)
  - JWT Bearer 认证成功 -> 设置 request.state.user
  - JWT 认证失败 -> 回退到 API Key
  - API Key 认证成功 -> 设置 request.state.user
  - API Key 认证失败 -> 返回 401
  - 无认证头 -> 返回 401
- ``get_current_user`` 辅助函数

测试策略:
- 构造 MockRequest 对象模拟 FastAPI Request,精确控制 path/headers/state
- 使用 ``asyncio.run`` 执行异步中间件(无需 pytest-asyncio 依赖)
- 通过 ``monkeypatch`` 模拟 JWTManager / APIKeyManager 延迟创建
- 使用真实 JWTManager / APIKeyManager 验证集成路径

运行: pytest tests/test_middleware_advanced.py -v
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from rag_pipeline.auth.middleware import (
    WHITELIST_PATHS,
    _AUTH_FAILED_MESSAGE,
    create_auth_middleware,
    get_current_user,
)
from rag_pipeline.auth.models import User, TokenData, Role
from rag_pipeline.auth.jwt_manager import JWTManager
from rag_pipeline.auth.api_key_manager import APIKeyManager


# ==================== Mock 辅助对象 ====================

class MockState:
    """模拟 request.state,允许动态设置 user 属性。"""

    def __init__(self):
        # 不预设 user 属性,模拟未认证状态
        pass


class MockHeaders:
    """模拟 request.headers,支持大小写不敏感的 get。"""

    def __init__(self, headers=None):
        self._headers = {}
        if headers:
            for key, value in headers.items():
                self._headers[key.lower()] = value

    def get(self, key, default=""):
        return self._headers.get(key.lower(), default)


class MockURL:
    """模拟 request.url。"""

    def __init__(self, path):
        self.path = path


class MockRequest:
    """模拟 FastAPI Request 对象。"""

    def __init__(self, path="/api/test", headers=None):
        self.url = MockURL(path)
        self.headers = MockHeaders(headers)
        self.state = MockState()


def _run_async(coro):
    """同步执行异步协程(无需 pytest-asyncio)。"""
    return asyncio.run(coro)


def _make_middleware(enabled=None, jwt_manager=None, api_key_manager=None):
    """
    创建中间件并返回 auth_middleware 函数。

    Args:
        enabled: 是否启用认证
        jwt_manager: JWT 管理器(None 时延迟创建)
        api_key_manager: API Key 管理器(None 时延迟创建)

    Returns:
        auth_middleware 异步函数
    """
    app = FastAPI()
    return create_auth_middleware(
        app,
        jwt_manager=jwt_manager,
        api_key_manager=api_key_manager,
        enabled=enabled,
    )


def _make_response():
    """创建模拟响应对象。"""
    return MagicMock(status_code=200, status="200 OK")


# ==================== 常量与工厂测试 ====================

class TestMiddlewareConstants:
    """中间件常量与工厂函数测试。"""

    def test_whitelist_paths_content(self):
        """白名单应包含首页、健康检查、令牌签发端点。"""
        assert "/" in WHITELIST_PATHS
        assert "/api/health" in WHITELIST_PATHS
        assert "/api/auth/token" in WHITELIST_PATHS

    def test_auth_failed_message_content(self):
        """认证失败消息应提示 Bearer 和 API Key 两种方式。"""
        assert "Bearer" in _AUTH_FAILED_MESSAGE
        assert "X-API-Key" in _AUTH_FAILED_MESSAGE

    def test_create_middleware_returns_callable(self):
        """create_auth_middleware 应返回可调用的中间件函数。"""
        app = FastAPI()
        mw = create_auth_middleware(app, enabled=False)
        assert callable(mw)

    def test_create_middleware_registers_to_app(self):
        """中间件应注册到 FastAPI 应用。"""
        app = FastAPI()
        create_auth_middleware(app, enabled=False)
        # FastAPI 中间件存储在 app.user_middleware 中
        assert len(app.user_middleware) >= 1

    def test_create_middleware_with_custom_managers(self, jwt_manager, api_key_manager):
        """应能使用自定义管理器创建中间件。"""
        app = FastAPI()
        mw = create_auth_middleware(
            app,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
            enabled=True,
        )
        assert callable(mw)


# ==================== _is_auth_enabled 测试 ====================

class TestIsAuthEnabled:
    """``_is_auth_enabled`` 认证开关逻辑测试(通过中间件行为间接验证)。"""

    def test_enabled_true_passes_through_auth_required(self, jwt_manager, api_key_manager):
        """enabled=True 时非白名单路径无认证应返回 401。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401
        # call_next 不应被调用(认证失败)
        call_next.assert_not_called()

    def test_enabled_false_passes_through(self, jwt_manager, api_key_manager):
        """enabled=False 时应直接放行,不检查认证。"""
        mw = _make_middleware(
            enabled=False,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        call_next.assert_called_once_with(request)

    def test_enabled_none_env_true(self, monkeypatch, jwt_manager, api_key_manager):
        """enabled=None 且 RAG_AUTH_ENABLED=true 时应启用认证。"""
        monkeypatch.setenv("RAG_AUTH_ENABLED", "true")
        mw = _make_middleware(
            enabled=None,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    def test_enabled_none_env_false(self, monkeypatch, jwt_manager, api_key_manager):
        """enabled=None 且 RAG_AUTH_ENABLED=false 时应关闭认证。"""
        monkeypatch.setenv("RAG_AUTH_ENABLED", "false")
        mw = _make_middleware(
            enabled=None,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response

    @pytest.mark.parametrize("env_value", ["true", "1", "yes", "TRUE", "Yes"])
    def test_env_var_truthy_values(self, monkeypatch, env_value, jwt_manager, api_key_manager):
        """环境变量接受 true/1/yes(不区分大小写)为启用。"""
        monkeypatch.setenv("RAG_AUTH_ENABLED", env_value)
        mw = _make_middleware(
            enabled=None,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    @pytest.mark.parametrize("env_value", ["false", "0", "no", "", "random"])
    def test_env_var_falsy_values(self, monkeypatch, env_value, jwt_manager, api_key_manager):
        """环境变量 false/0/no/空/其他值应为关闭。"""
        monkeypatch.setenv("RAG_AUTH_ENABLED", env_value)
        mw = _make_middleware(
            enabled=None,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response

    def test_enabled_param_overrides_env(self, monkeypatch, jwt_manager, api_key_manager):
        """enabled 参数应优先于环境变量。"""
        # 环境变量设为 true,但 enabled=False
        monkeypatch.setenv("RAG_AUTH_ENABLED", "true")
        mw = _make_middleware(
            enabled=False,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/protected")
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        # enabled=False 优先,直接放行
        assert response is expected_response


# ==================== 白名单路径测试 ====================

class TestWhitelistPaths:
    """白名单路径与静态资源放行测试。"""

    @pytest.mark.parametrize("path", ["/", "/api/health", "/api/auth/token"])
    def test_whitelist_paths_pass_through(self, path, jwt_manager, api_key_manager):
        """白名单路径应无需认证直接放行。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path=path)
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        call_next.assert_called_once_with(request)

    def test_static_path_pass_through(self, jwt_manager, api_key_manager):
        """/static/ 前缀路径应无需认证直接放行。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/static/css/style.css")
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response

    def test_non_whitelist_path_requires_auth(self, jwt_manager, api_key_manager):
        """非白名单路径应要求认证。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/query")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401


# ==================== JWT Bearer 认证测试 ====================

class TestJWTBearerAuth:
    """JWT Bearer Token 认证路径测试。"""

    def test_valid_jwt_sets_user(self, jwt_manager, api_key_manager):
        """有效的 Bearer JWT 应认证成功并设置 request.state.user。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": f"Bearer {token}"},
        )
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        # request.state.user 应被设置
        assert hasattr(request.state, "user")
        assert request.state.user.username == "alice"
        assert request.state.user.role == "admin"
        call_next.assert_called_once_with(request)

    def test_invalid_jwt_falls_through(self, jwt_manager, api_key_manager):
        """无效的 JWT 应被捕获异常并回退到 API Key 认证。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": "Bearer invalid.token.here"},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        # JWT 无效且无 API Key -> 401
        assert response.status_code == 401
        call_next.assert_not_called()

    def test_expired_jwt_falls_through(self, jwt_manager, api_key_manager):
        """过期的 JWT 应被捕获异常并回退。"""
        expired_token = jwt_manager.create_access_token(
            "u001", "alice", "admin", expires_hours=-1,
        )
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    def test_bearer_header_case_insensitive(self, jwt_manager, api_key_manager):
        """Authorization 头的 Bearer 前缀应不区分大小写。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": f"bearer {token}"},
        )
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        assert request.state.user.username == "alice"

    def test_bearer_empty_token_falls_through(self, jwt_manager, api_key_manager):
        """Bearer 后空 token 应回退到 API Key 认证。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": "Bearer "},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    def test_non_bearer_header_ignored(self, jwt_manager, api_key_manager):
        """非 Bearer 前缀的 Authorization 头应被忽略。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": "Basic dXNlcjpwYXNz"},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    def test_jwt_failure_then_api_key_success(self, jwt_manager, api_key_manager):
        """JWT 认证失败后应回退到 API Key 认证并成功。"""
        api_key = api_key_manager.create_key("bob", "user")
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={
                "Authorization": "Bearer invalid.token",
                "X-API-Key": api_key,
            },
        )
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        assert request.state.user.username == "bob"


# ==================== API Key 认证测试 ====================

class TestAPIKeyAuth:
    """API Key 认证路径测试。"""

    def test_valid_api_key_sets_user(self, jwt_manager, api_key_manager):
        """有效的 X-API-Key 应认证成功并设置 request.state.user。"""
        api_key = api_key_manager.create_key("carol", "viewer")
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"X-API-Key": api_key},
        )
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        assert request.state.user.username == "carol"
        assert request.state.user.role == "viewer"
        call_next.assert_called_once_with(request)

    def test_invalid_api_key_returns_401(self, jwt_manager, api_key_manager):
        """无效的 API Key 应返回 401。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"X-API-Key": "rag_invalid_key_000"},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401
        call_next.assert_not_called()

    def test_revoked_api_key_returns_401(self, jwt_manager, api_key_manager):
        """已撤销的 API Key 应返回 401。"""
        api_key = api_key_manager.create_key("dave", "user")
        api_key_manager.revoke_key(api_key)

        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"X-API-Key": api_key},
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401

    def test_api_key_header_case_insensitive(self, jwt_manager, api_key_manager):
        """X-API-Key 头应不区分大小写。"""
        api_key = api_key_manager.create_key("eve", "admin")
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"x-api-key": api_key},
        )
        expected_response = _make_response()
        call_next = AsyncMock(return_value=expected_response)

        response = _run_async(mw(request, call_next))
        assert response is expected_response
        assert request.state.user.username == "eve"


# ==================== 无认证 / 401 响应测试 ====================

class TestAuthFailureResponse:
    """认证失败响应测试。"""

    def test_no_auth_header_returns_401(self, jwt_manager, api_key_manager):
        """无任何认证头应返回 401。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/query")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401
        call_next.assert_not_called()

    def test_401_response_is_json(self, jwt_manager, api_key_manager):
        """401 响应应为 JSONResponse 格式。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/query")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert isinstance(response, JSONResponse)
        assert response.status_code == 401

    def test_401_response_content(self, jwt_manager, api_key_manager):
        """401 响应体应包含认证失败消息。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(path="/api/query")
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        # JSONResponse.body 是序列化后的字节串
        import json
        body = json.loads(response.body)
        assert body["detail"] == _AUTH_FAILED_MESSAGE

    def test_both_auth_methods_fail_returns_401(self, jwt_manager, api_key_manager):
        """JWT 和 API Key 都失败时应返回 401。"""
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={
                "Authorization": "Bearer bad.token.value",
                "X-API-Key": "rag_nonexistent_key",
            },
        )
        call_next = AsyncMock(return_value=_make_response())

        response = _run_async(mw(request, call_next))
        assert response.status_code == 401


# ==================== 延迟初始化测试 ====================

class TestLazyManagerInit:
    """``_get_jwt_manager`` / ``_get_api_key_manager`` 延迟初始化测试。"""

    def test_jwt_manager_lazy_created(self, monkeypatch, auth_env, api_key_manager):
        """未传入 jwt_manager 时应在首次认证时延迟创建 JWTManager。"""
        mock_jwt_instance = MagicMock()
        mock_jwt_instance.verify_token.return_value = TokenData(
            user_id="u001", username="alice", role="admin",
        )
        mock_jwt_class = MagicMock(return_value=mock_jwt_instance)

        # patch middleware 模块中的 JWTManager 引用
        import rag_pipeline.auth.middleware as mw_module
        monkeypatch.setattr(mw_module, "JWTManager", mock_jwt_class)

        mw = _make_middleware(
            enabled=True,
            jwt_manager=None,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": "Bearer some.token.here"},
        )
        call_next = AsyncMock(return_value=_make_response())

        _run_async(mw(request, call_next))

        # JWTManager() 应被调用一次(延迟创建)
        mock_jwt_class.assert_called_once()
        mock_jwt_instance.verify_token.assert_called_once_with("some.token.here")

    def test_api_key_manager_lazy_created(self, monkeypatch, auth_env, jwt_manager):
        """未传入 api_key_manager 时应在首次认证时延迟创建 APIKeyManager。"""
        mock_api_key_instance = MagicMock()
        mock_api_key_instance.verify_key.return_value = User(
            id="u001", username="bob", role="user",
        )
        mock_api_key_class = MagicMock(return_value=mock_api_key_instance)

        import rag_pipeline.auth.middleware as mw_module
        monkeypatch.setattr(mw_module, "APIKeyManager", mock_api_key_class)

        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=None,
        )
        request = MockRequest(
            path="/api/query",
            headers={"X-API-Key": "rag_some_key_value"},
        )
        call_next = AsyncMock(return_value=_make_response())

        _run_async(mw(request, call_next))

        # APIKeyManager() 应被调用一次(延迟创建)
        mock_api_key_class.assert_called_once()
        mock_api_key_instance.verify_key.assert_called_once_with("rag_some_key_value")

    def test_lazy_managers_cached(self, monkeypatch, auth_env):
        """延迟创建的管理器应被缓存,多次请求不重复创建。"""
        mock_jwt_instance = MagicMock()
        mock_jwt_instance.verify_token.return_value = TokenData(
            user_id="u001", username="alice", role="admin",
        )
        mock_jwt_class = MagicMock(return_value=mock_jwt_instance)

        mock_api_key_instance = MagicMock()
        mock_api_key_class = MagicMock(return_value=mock_api_key_instance)

        import rag_pipeline.auth.middleware as mw_module
        monkeypatch.setattr(mw_module, "JWTManager", mock_jwt_class)
        monkeypatch.setattr(mw_module, "APIKeyManager", mock_api_key_class)

        mw = _make_middleware(enabled=True, jwt_manager=None, api_key_manager=None)

        # 第一次请求
        request1 = MockRequest(
            path="/api/query",
            headers={"Authorization": "Bearer token1"},
        )
        _run_async(mw(request1, AsyncMock(return_value=_make_response())))

        # 第二次请求
        request2 = MockRequest(
            path="/api/query",
            headers={"Authorization": "Bearer token2"},
        )
        _run_async(mw(request2, AsyncMock(return_value=_make_response())))

        # JWTManager 应只被创建一次(缓存)
        mock_jwt_class.assert_called_once()


# ==================== get_current_user 测试 ====================

class TestGetCurrentUser:
    """``get_current_user`` 辅助函数测试。"""

    def test_returns_user_when_set(self):
        """request.state.user 已设置时应返回该用户。"""
        request = MockRequest(path="/api/test")
        user = User(id="u001", username="alice", role="admin")
        request.state.user = user

        result = get_current_user(request)
        assert result is user
        assert result.username == "alice"

    def test_returns_none_when_not_set(self):
        """request.state.user 未设置时应返回 None。"""
        request = MockRequest(path="/api/test")
        result = get_current_user(request)
        assert result is None

    def test_returns_none_on_empty_state(self):
        """空 state 对象应返回 None。"""
        request = MagicMock()
        request.state = MagicMock()
        del request.state.user  # 确保 user 属性不存在
        result = get_current_user(request)
        assert result is None


# ==================== 认证成功后继续处理测试 ====================

class TestAuthSuccessFlow:
    """认证成功后的请求处理流程测试。"""

    def test_user_set_before_call_next(self, jwt_manager, api_key_manager):
        """认证成功后应在 call_next 之前设置 request.state.user。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )

        captured_user = []

        async def inspect_call_next(request):
            # call_next 执行时应能看到已设置的 user
            captured_user.append(getattr(request.state, "user", None))
            return _make_response()

        request = MockRequest(
            path="/api/query",
            headers={"Authorization": f"Bearer {token}"},
        )
        _run_async(mw(request, inspect_call_next))

        assert len(captured_user) == 1
        assert captured_user[0] is not None
        assert captured_user[0].username == "alice"

    def test_response_passed_through(self, jwt_manager, api_key_manager):
        """认证成功后应原样返回 call_next 的响应。"""
        api_key = api_key_manager.create_key("bob", "user")
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        custom_response = MagicMock(status_code=200, body=b'{"result": "ok"}')
        call_next = AsyncMock(return_value=custom_response)

        request = MockRequest(
            path="/api/query",
            headers={"X-API-Key": api_key},
        )
        response = _run_async(mw(request, call_next))
        assert response is custom_response

    def test_admin_role_preserved(self, jwt_manager, api_key_manager):
        """JWT 中的 admin 角色应正确传递到 request.state.user。"""
        token = jwt_manager.create_access_token("u001", "admin_user", "admin", expires_hours=1)
        mw = _make_middleware(
            enabled=True,
            jwt_manager=jwt_manager,
            api_key_manager=api_key_manager,
        )
        request = MockRequest(
            path="/api/query",
            headers={"Authorization": f"Bearer {token}"},
        )
        _run_async(mw(request, AsyncMock(return_value=_make_response())))

        assert request.state.user.role == "admin"
        assert request.state.user.id == "u001"
