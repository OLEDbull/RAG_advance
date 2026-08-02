# -*- coding: utf-8 -*-
"""
认证授权模块单元测试
====================
覆盖: 用户/权限模型、JWT 令牌管理、API Key 管理、RBAC 权限检查、认证中间件。

运行: pytest tests/test_auth.py -v
"""

import os
import time
import pytest

from rag_pipeline.auth.models import (
    User, TokenData, Role, Permission,
    RBAC_MATRIX, has_permission, get_permissions,
)
from rag_pipeline.auth.jwt_manager import (
    JWTManager, JWTError, JWTExpiredError, JWTInvalidTokenError,
)
from rag_pipeline.auth.api_key_manager import (
    APIKeyManager, APIKeyError, APIKeyNotFoundError,
    APIKeyRevokedError, InvalidRoleError,
)


def _has_cryptography() -> bool:
    """检查 cryptography 库是否可用(需在类定义前声明,供 skipif 使用)。"""
    try:
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


# ==================== 模型测试 ====================

class TestRole:
    """角色常量测试。"""

    def test_role_constants(self):
        """角色常量应正确定义。"""
        assert Role.ADMIN == "admin"
        assert Role.USER == "user"
        assert Role.VIEWER == "viewer"

    def test_all_roles(self):
        """ALL_ROLES 应包含三种角色。"""
        assert Role.ALL_ROLES == {"admin", "user", "viewer"}

    def test_is_valid(self):
        """is_valid 应正确判断角色合法性。"""
        assert Role.is_valid("admin") is True
        assert Role.is_valid("user") is True
        assert Role.is_valid("viewer") is True
        assert Role.is_valid("superadmin") is False
        assert Role.is_valid("") is False


class TestPermission:
    """权限常量测试。"""

    def test_permission_constants(self):
        """权限常量应正确定义。"""
        assert Permission.INGEST == "ingest"
        assert Permission.QUERY == "query"
        assert Permission.CONFIG == "config"
        assert Permission.VIEW_CONFIG == "view_config"
        assert Permission.RESET == "reset"
        assert Permission.DELETE == "delete"
        assert Permission.VIEW_HISTORY == "view_history"

    def test_all_permissions(self):
        """ALL_PERMISSIONS 应包含所有权限。"""
        assert len(Permission.ALL_PERMISSIONS) == 7


class TestRBAC:
    """RBAC 权限矩阵测试。"""

    def test_admin_has_all_permissions(self):
        """admin 应拥有所有权限。"""
        admin_perms = get_permissions(Role.ADMIN)
        assert admin_perms == Permission.ALL_PERMISSIONS

    def test_user_permissions(self):
        """user 应拥有 ingest/query/view_config/view_history 权限。"""
        user_perms = get_permissions(Role.USER)
        assert Permission.INGEST in user_perms
        assert Permission.QUERY in user_perms
        assert Permission.VIEW_CONFIG in user_perms
        assert Permission.VIEW_HISTORY in user_perms
        # user 不应有 config/reset/delete 权限
        assert Permission.CONFIG not in user_perms
        assert Permission.RESET not in user_perms
        assert Permission.DELETE not in user_perms

    def test_viewer_permissions(self):
        """viewer 应仅拥有 query/view_history 权限。"""
        viewer_perms = get_permissions(Role.VIEWER)
        assert Permission.QUERY in viewer_perms
        assert Permission.VIEW_HISTORY in viewer_perms
        assert Permission.INGEST not in viewer_perms
        assert Permission.CONFIG not in viewer_perms

    def test_has_permission(self):
        """has_permission 应正确判断角色权限。"""
        assert has_permission("admin", "config") is True
        assert has_permission("admin", "delete") is True
        assert has_permission("user", "query") is True
        assert has_permission("user", "config") is False
        assert has_permission("viewer", "query") is True
        assert has_permission("viewer", "ingest") is False

    def test_has_permission_unknown_role(self):
        """未知角色应无任何权限。"""
        assert has_permission("unknown", "query") is False

    def test_get_permissions_returns_copy(self):
        """get_permissions 应返回副本,修改不影响原始矩阵。"""
        perms = get_permissions(Role.USER)
        perms.add("delete")
        assert "delete" not in get_permissions(Role.USER)


class TestUserModel:
    """用户模型测试。"""

    def test_create_user(self):
        """应能正确创建用户对象。"""
        user = User(id="u001", username="alice", role="admin")
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == "admin"
        assert user.is_active is True

    def test_user_to_dict(self):
        """to_dict 应正确序列化。"""
        user = User(id="u001", username="alice", role="admin", api_key="rag_xxx")
        d = user.to_dict()
        assert d["id"] == "u001"
        assert d["username"] == "alice"
        assert d["role"] == "admin"
        assert d["api_key"] == "rag_xxx"

    def test_user_from_dict(self):
        """from_dict 应正确反序列化。"""
        data = {"id": "u002", "username": "bob", "role": "user"}
        user = User.from_dict(data)
        assert user.id == "u002"
        assert user.username == "bob"
        assert user.role == "user"

    def test_user_default_role(self):
        """默认角色应为 user。"""
        user = User(id="u001", username="test")
        assert user.role == Role.USER


class TestTokenData:
    """令牌数据模型测试。"""

    def test_create_token_data(self):
        """应能正确创建 TokenData。"""
        td = TokenData(user_id="u001", username="alice", role="admin", exp=9999999999, iat=1000000000)
        assert td.user_id == "u001"
        assert td.role == "admin"
        assert td.exp == 9999999999

    def test_token_data_serialization(self):
        """TokenData 应可序列化/反序列化。"""
        td = TokenData(user_id="u001", username="alice", role="user")
        d = td.to_dict()
        td2 = TokenData.from_dict(d)
        assert td2.user_id == "u001"
        assert td2.role == "user"


# ==================== JWT 管理器测试 ====================

class TestJWTManagerHS256:
    """JWT 管理器 HS256 算法测试。"""

    def test_create_and_verify_token(self, jwt_manager):
        """创建令牌后应能成功验证。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        assert isinstance(token, str)
        assert len(token) > 0

        data = jwt_manager.verify_token(token)
        assert data.user_id == "u001"
        assert data.username == "alice"
        assert data.role == "admin"

    def test_token_contains_exp_and_iat(self, jwt_manager):
        """令牌应包含过期时间和签发时间。"""
        token = jwt_manager.create_access_token("u001", "alice", "user", expires_hours=2)
        data = jwt_manager.verify_token(token)
        assert data.exp > 0
        assert data.iat > 0
        assert data.exp > data.iat

    def test_expired_token(self, jwt_manager):
        """过期令牌应抛出 JWTExpiredError。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        with pytest.raises(JWTExpiredError):
            jwt_manager.verify_token(token)

    def test_invalid_signature(self, jwt_manager):
        """签名篡改应抛出 JWTInvalidTokenError。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        # 篡改签名部分
        tampered = token[:-4] + "XXXX"
        with pytest.raises(JWTInvalidTokenError):
            jwt_manager.verify_token(tampered)

    def test_malformed_token(self, jwt_manager):
        """格式错误的令牌应抛出 JWTInvalidTokenError。"""
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            jwt_manager.verify_token("not.a.valid.token.format")
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            jwt_manager.verify_token("onlyonepart")

    def test_refresh_token(self, jwt_manager):
        """刷新令牌应返回新的有效令牌。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        new_token = jwt_manager.refresh_token(token, expires_hours=2)

        data = jwt_manager.verify_token(new_token)
        assert data.user_id == "u001"
        assert data.username == "alice"

    def test_refresh_expired_token_within_grace(self, jwt_manager):
        """过期但未超过刷新宽限期的令牌应能刷新。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        new_token = jwt_manager.refresh_token(token)
        data = jwt_manager.verify_token(new_token)
        assert data.user_id == "u001"

    def test_different_secrets_produce_different_tokens(self):
        """不同密钥应生成不互通的令牌。"""
        mgr1 = JWTManager(secret_key="secret_one")
        mgr2 = JWTManager(secret_key="secret_two")

        token = mgr1.create_access_token("u001", "alice", "admin")
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            mgr2.verify_token(token)

    def test_backend_property(self, jwt_manager):
        """backend 属性应返回当前后端名称。"""
        backend = jwt_manager.backend
        assert backend in ("pyjwt", "jose", "stdlib")

    def test_repr(self, jwt_manager):
        """__repr__ 应包含算法和后端信息。"""
        r = repr(jwt_manager)
        assert "HS256" in r
        assert "JWTManager" in r


class TestJWTManagerRS256:
    """JWT 管理器 RS256 算法测试(需 cryptography)。"""

    @pytest.mark.skipif(
        not _has_cryptography(),
        reason="cryptography 库未安装,跳过 RS256 测试",
    )
    def test_rs256_create_and_verify(self):
        """RS256 令牌应能正确创建和验证。"""
        priv, pub = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(private_key=priv, public_key=pub, algorithm="RS256")

        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        data = mgr.verify_token(token)
        assert data.user_id == "u001"
        assert data.role == "admin"

    @pytest.mark.skipif(
        not _has_cryptography(),
        reason="cryptography 库未安装",
    )
    def test_rs256_invalid_signature(self):
        """RS256 签名篡改应被拒绝。"""
        priv, pub = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(private_key=priv, public_key=pub, algorithm="RS256")

        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        tampered = token[:-4] + "XXXX"
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            mgr.verify_token(tampered)

    @pytest.mark.skipif(
        not _has_cryptography(),
        reason="cryptography 库未安装",
    )
    def test_rs256_different_key_pairs(self):
        """不同 RSA 密钥对应不互通。"""
        priv1, pub1 = JWTManager.generate_rsa_key_pair()
        priv2, pub2 = JWTManager.generate_rsa_key_pair()

        mgr1 = JWTManager(private_key=priv1, public_key=pub1, algorithm="RS256")
        mgr2 = JWTManager(private_key=priv2, public_key=pub2, algorithm="RS256")

        token = mgr1.create_access_token("u001", "alice", "admin")
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            mgr2.verify_token(token)

    def test_unsupported_algorithm(self):
        """不支持的算法应抛出 ValueError。"""
        with pytest.raises(ValueError):
            JWTManager(algorithm="HS512")


class TestJWTProductionSecurity:
    """JWT 生产环境安全策略测试。"""

    def test_production_requires_secret(self, monkeypatch):
        """生产环境未设置 JWT 密钥应拒绝启动。"""
        monkeypatch.setenv("RAG_ENV", "production")
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        with pytest.raises(RuntimeError, match="生产环境"):
            JWTManager()

    def test_production_with_secret_ok(self, monkeypatch):
        """生产环境设置密钥后应正常工作。"""
        monkeypatch.setenv("RAG_ENV", "production")
        monkeypatch.setenv("RAG_JWT_SECRET", "prod-secret-key-for-testing")
        mgr = JWTManager()
        token = mgr.create_access_token("u001", "alice", "admin")
        data = mgr.verify_token(token)
        assert data.user_id == "u001"


# ==================== API Key 管理器测试 ====================

class TestAPIKeyManager:
    """API Key 管理器测试(内存模式)。"""

    def test_create_key(self, api_key_manager):
        """创建 Key 应返回格式正确的字符串。"""
        key = api_key_manager.create_key("alice", "admin")
        assert isinstance(key, str)
        assert key.startswith("rag_")
        assert len(key) > 20  # rag_ + 32 hex chars

    def test_verify_key(self, api_key_manager):
        """创建的 Key 应能成功验证。"""
        key = api_key_manager.create_key("alice", "admin")
        user = api_key_manager.verify_key(key)
        assert user.username == "alice"
        assert user.role == "admin"
        assert user.id.startswith("u_")

    def test_verify_nonexistent_key(self, api_key_manager):
        """不存在的 Key 应抛出 APIKeyNotFoundError。"""
        with pytest.raises(APIKeyNotFoundError):
            api_key_manager.verify_key("rag_nonexistent_key_12345")

    def test_revoke_key(self, api_key_manager):
        """撤销 Key 后验证应抛出 APIKeyRevokedError。"""
        key = api_key_manager.create_key("bob", "user")
        assert api_key_manager.revoke_key(key) is True

        with pytest.raises(APIKeyRevokedError):
            api_key_manager.verify_key(key)

    def test_revoke_already_revoked(self, api_key_manager):
        """重复撤销已撤销的 Key 应返回 False。"""
        key = api_key_manager.create_key("bob", "user")
        api_key_manager.revoke_key(key)
        assert api_key_manager.revoke_key(key) is False

    def test_revoke_nonexistent_key(self, api_key_manager):
        """撤销不存在的 Key 应返回 False。"""
        assert api_key_manager.revoke_key("rag_nonexistent") is False

    def test_list_keys(self, api_key_manager):
        """list_keys 应返回脱敏后的 Key 列表。"""
        api_key_manager.create_key("alice", "admin")
        api_key_manager.create_key("bob", "user")

        keys = api_key_manager.list_keys()
        assert len(keys) == 2

        for record in keys:
            # 不应包含完整 Key
            masked = record["api_key_masked"]
            assert "rag_" in masked
            assert "****" in masked
            # 应包含用户信息
            assert "username" in record
            assert "role" in record
            assert "is_active" in record

    def test_invalid_role(self, api_key_manager):
        """无效角色应抛出 InvalidRoleError。"""
        with pytest.raises(InvalidRoleError):
            api_key_manager.create_key("hacker", "superadmin")

    def test_multiple_keys_same_user(self, api_key_manager):
        """同一用户可以拥有多个 Key。"""
        key1 = api_key_manager.create_key("alice", "admin")
        key2 = api_key_manager.create_key("alice", "admin")
        assert key1 != key2

        user1 = api_key_manager.verify_key(key1)
        user2 = api_key_manager.verify_key(key2)
        assert user1.username == "alice"
        assert user2.username == "alice"

    def test_storage_mode_memory(self, api_key_manager):
        """内存模式应正确标识。"""
        assert api_key_manager.storage_mode == "memory"
        assert api_key_manager.db_path is None

    def test_key_hash_storage(self, api_key_manager):
        """API Key 应以哈希存储,不以明文存储。"""
        key = api_key_manager.create_key("alice", "admin")
        # 在内存模式下,store 的键应为哈希值,不是原始 Key
        for stored_key in api_key_manager._store.keys():
            assert stored_key != key
            assert stored_key != "rag_"
            # 哈希值应为 64 字符的十六进制字符串(SHA-256)
            assert len(stored_key) == 64

    def test_repr(self, api_key_manager):
        """__repr__ 应包含存储模式信息。"""
        r = repr(api_key_manager)
        assert "memory" in r


class TestAPIKeyManagerSQLite:
    """API Key 管理器 SQLite 模式测试。"""

    def test_sqlite_mode(self, tmp_db_path):
        """SQLite 模式应正确初始化。"""
        mgr = APIKeyManager(db_path=tmp_db_path)
        assert mgr.storage_mode == "sqlite"
        assert mgr.db_path == tmp_db_path

    def test_sqlite_create_and_verify(self, tmp_db_path):
        """SQLite 模式下应能创建和验证 Key。"""
        mgr = APIKeyManager(db_path=tmp_db_path)
        key = mgr.create_key("alice", "admin")
        user = mgr.verify_key(key)
        assert user.username == "alice"

    def test_sqlite_persistence(self, tmp_db_path):
        """SQLite 模式下 Key 应持久化(新实例能读取旧数据)。"""
        mgr1 = APIKeyManager(db_path=tmp_db_path)
        key = mgr1.create_key("alice", "admin")

        # 创建新实例读取同一数据库
        mgr2 = APIKeyManager(db_path=tmp_db_path)
        user = mgr2.verify_key(key)
        assert user.username == "alice"

    def test_sqlite_revoke(self, tmp_db_path):
        """SQLite 模式下撤销应生效。"""
        mgr = APIKeyManager(db_path=tmp_db_path)
        key = mgr.create_key("bob", "user")
        assert mgr.revoke_key(key) is True
        with pytest.raises(APIKeyRevokedError):
            mgr.verify_key(key)

    def test_sqlite_list_keys(self, tmp_db_path):
        """SQLite 模式下 list_keys 应返回脱敏列表。"""
        mgr = APIKeyManager(db_path=tmp_db_path)
        mgr.create_key("alice", "admin")
        mgr.create_key("bob", "user")

        keys = mgr.list_keys()
        assert len(keys) == 2
        for record in keys:
            assert "****" in record["api_key_masked"]


# ==================== 认证中间件测试 ====================

class TestAuthMiddleware:
    """认证中间件测试。"""

    def test_whitelist_paths(self):
        """白名单路径应包含基本端点。"""
        from rag_pipeline.auth.middleware import WHITELIST_PATHS
        assert "/" in WHITELIST_PATHS
        assert "/api/health" in WHITELIST_PATHS
        assert "/api/auth/token" in WHITELIST_PATHS

    def test_middleware_creation(self):
        """应能正确创建认证中间件。"""
        from rag_pipeline.auth.middleware import create_auth_middleware
        from fastapi import FastAPI

        app = FastAPI()
        result = create_auth_middleware(app, enabled=False)
        assert result is not None
        assert callable(result)

    def test_middleware_with_managers(self):
        """应能使用自定义管理器创建中间件。"""
        from rag_pipeline.auth.middleware import create_auth_middleware
        from fastapi import FastAPI

        app = FastAPI()
        jwt_mgr = JWTManager(secret_key="test-secret")
        api_key_mgr = APIKeyManager(db_path=":memory:")

        result = create_auth_middleware(
            app,
            jwt_manager=jwt_mgr,
            api_key_manager=api_key_mgr,
            enabled=True,
        )
        assert result is not None

    def test_get_current_user_no_user(self):
        """未认证请求应返回 None。"""
        from rag_pipeline.auth.middleware import get_current_user
        from fastapi import Request

        # 创建一个模拟 Request 对象
        class MockState:
            pass

        class MockRequest:
            def __init__(self):
                self.state = MockState()

        req = MockRequest()
        assert get_current_user(req) is None


# ==================== RBAC 权限检查测试 ====================

class TestRBACPermission:
    """RBAC 权限检查测试。"""

    def test_require_permission_returns_depends(self):
        """require_permission 应返回 Depends 对象。"""
        from rag_pipeline.auth.rbac import require_permission
        from fastapi import Depends

        dep = require_permission("ingest")
        # Depends 可能是类或函数,取决于 FastAPI 版本,用类型名或属性检查
        assert dep is not None
        assert type(dep).__name__ == "Depends" or isinstance(dep, Depends)

    def test_require_permission_decorator(self):
        """require_permission_decorator 应返回可调用装饰器。"""
        from rag_pipeline.auth.rbac import require_permission_decorator

        deco = require_permission_decorator("config")
        assert callable(deco)

        @deco
        async def dummy(request=None):
            return {"ok": True}

        assert callable(dummy)

    def test_rbac_matrix_completeness(self):
        """RBAC 矩阵应覆盖所有角色。"""
        for role in Role.ALL_ROLES:
            assert role in RBAC_MATRIX

    def test_admin_has_delete_permission(self):
        """仅 admin 应拥有 delete 权限。"""
        assert has_permission("admin", "delete") is True
        assert has_permission("user", "delete") is False
        assert has_permission("viewer", "delete") is False

    def test_admin_has_reset_permission(self):
        """仅 admin 应拥有 reset 权限。"""
        assert has_permission("admin", "reset") is True
        assert has_permission("user", "reset") is False
        assert has_permission("viewer", "reset") is False


# ==================== 端到端认证流程测试 ====================

class TestAuthE2E:
    """端到端认证流程测试。"""

    def test_jwt_and_api_key_independent(self, jwt_manager, api_key_manager):
        """JWT 和 API Key 应独立工作。"""
        # JWT 认证
        jwt_token = jwt_manager.create_access_token("u001", "alice", "admin")
        jwt_data = jwt_manager.verify_token(jwt_token)
        assert jwt_data.username == "alice"

        # API Key 认证
        api_key = api_key_manager.create_key("bob", "user")
        api_user = api_key_manager.verify_key(api_key)
        assert api_user.username == "bob"

    def test_full_auth_flow(self, jwt_manager, api_key_manager):
        """完整认证流程:创建凭证 → 验证 → 权限检查。"""
        # 1. 管理员通过 JWT 认证
        admin_token = jwt_manager.create_access_token("u001", "admin_user", "admin")
        admin_data = jwt_manager.verify_token(admin_token)
        assert has_permission(admin_data.role, "config") is True
        assert has_permission(admin_data.role, "delete") is True

        # 2. 普通用户通过 API Key 认证
        user_key = api_key_manager.create_key("normal_user", "user")
        user = api_key_manager.verify_key(user_key)
        assert has_permission(user.role, "query") is True
        assert has_permission(user.role, "config") is False

        # 3. 查看者权限受限
        viewer_key = api_key_manager.create_key("viewer_user", "viewer")
        viewer = api_key_manager.verify_key(viewer_key)
        assert has_permission(viewer.role, "query") is True
        assert has_permission(viewer.role, "ingest") is False
