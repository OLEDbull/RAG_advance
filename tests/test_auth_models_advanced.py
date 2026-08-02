# -*- coding: utf-8 -*-
"""
认证模型高级测试
================
覆盖 rag_pipeline.auth.models 的所有代码路径,重点测试 dataclass 回退实现
(覆盖行 26-30, 206-284),将 models.py 覆盖率从 64.20% 提升至 80%+。

覆盖范围:
- dataclass 回退路径(通过阻断 pydantic 导入模拟无 Pydantic 环境)
  - User dataclass:创建、to_dict、from_dict、默认值、字段缺失处理
  - TokenData dataclass:创建、to_dict、from_dict、默认值、字段缺失处理
- Pydantic 路径的补充测试(序列化往返、边界值)
- Role 常量与 is_valid 方法
- Permission 常量与 ALL_PERMISSIONS
- RBAC 权限矩阵完整性
- has_permission / get_permissions 函数
- _HAS_PYDANTIC 标志行为验证

运行: pytest tests/test_auth_models_advanced.py -v
"""

import os
import sys
import pytest
from datetime import datetime

from rag_pipeline.auth.models import (
    User, TokenData, Role, Permission,
    RBAC_MATRIX, has_permission, get_permissions,
)


# ==================== dataclass 回退实现加载器 ====================

def _load_dataclass_models():
    """
    通过 exec 加载 models.py 的 dataclass 回退实现。

    在 sys.modules 中将 'pydantic' 设为 None,使源码中的
    ``from pydantic import BaseModel, Field`` 触发 ImportError,
    从而执行 except 分支(行 26-30)和 dataclass 实现(行 206-284)。

    Returns:
        包含 dataclass 版本 User、TokenData 等符号的命名空间字典
    """
    source_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "rag_pipeline", "auth", "models.py",
    )
    with open(source_path, "r", encoding="utf-8") as f:
        source = f.read()

    namespace = {"__name__": "auth_models_dataclass_fallback", "__file__": source_path}

    # 阻断 pydantic 导入:sys.modules[name] = None 会使 import name 抛出 ImportError
    saved_pydantic = sys.modules.get("pydantic")
    saved_pydantic_core = sys.modules.get("pydantic_core")
    sys.modules["pydantic"] = None
    sys.modules["pydantic_core"] = None

    try:
        exec(compile(source, source_path, "exec"), namespace)
    finally:
        # 恢复原始 pydantic 模块
        if saved_pydantic is not None:
            sys.modules["pydantic"] = saved_pydantic
        else:
            sys.modules.pop("pydantic", None)
        if saved_pydantic_core is not None:
            sys.modules["pydantic_core"] = saved_pydantic_core
        else:
            sys.modules.pop("pydantic_core", None)

    return namespace


@pytest.fixture(scope="module")
def dc_models():
    """模块级固件:加载 dataclass 回退实现的模型类。"""
    return _load_dataclass_models()


# ==================== Role 常量测试 ====================

class TestRoleConstants:
    """Role 角色常量测试。"""

    def test_role_values(self):
        """角色常量值应正确。"""
        assert Role.ADMIN == "admin"
        assert Role.USER == "user"
        assert Role.VIEWER == "viewer"

    def test_all_roles_set(self):
        """ALL_ROLES 应为包含三种角色的集合。"""
        assert isinstance(Role.ALL_ROLES, set)
        assert Role.ALL_ROLES == {"admin", "user", "viewer"}
        assert len(Role.ALL_ROLES) == 3

    def test_is_valid_admin(self):
        """admin 应为合法角色。"""
        assert Role.is_valid("admin") is True

    def test_is_valid_user(self):
        """user 应为合法角色。"""
        assert Role.is_valid("user") is True

    def test_is_valid_viewer(self):
        """viewer 应为合法角色。"""
        assert Role.is_valid("viewer") is True

    def test_is_valid_unknown(self):
        """未知角色应为非法。"""
        assert Role.is_valid("superadmin") is False

    def test_is_valid_empty_string(self):
        """空字符串应为非法角色。"""
        assert Role.is_valid("") is False

    def test_is_valid_none(self):
        """None 应为非法角色。"""
        assert Role.is_valid(None) is False


# ==================== Permission 常量测试 ====================

class TestPermissionConstants:
    """Permission 权限常量测试。"""

    def test_permission_values(self):
        """权限常量值应正确。"""
        assert Permission.INGEST == "ingest"
        assert Permission.QUERY == "query"
        assert Permission.CONFIG == "config"
        assert Permission.VIEW_CONFIG == "view_config"
        assert Permission.RESET == "reset"
        assert Permission.DELETE == "delete"
        assert Permission.VIEW_HISTORY == "view_history"

    def test_all_permissions_count(self):
        """ALL_PERMISSIONS 应包含 7 项权限。"""
        assert len(Permission.ALL_PERMISSIONS) == 7

    def test_all_permissions_is_set(self):
        """ALL_PERMISSIONS 应为集合类型。"""
        assert isinstance(Permission.ALL_PERMISSIONS, set)

    def test_all_permissions_contains_all(self):
        """ALL_PERMISSIONS 应包含所有权限常量。"""
        expected = {
            "ingest", "query", "config", "view_config",
            "reset", "delete", "view_history",
        }
        assert Permission.ALL_PERMISSIONS == expected


# ==================== RBAC 权限矩阵测试 ====================

class TestRBACMatrix:
    """RBAC 权限矩阵测试。"""

    def test_matrix_has_all_roles(self):
        """矩阵应覆盖所有角色。"""
        for role in Role.ALL_ROLES:
            assert role in RBAC_MATRIX

    def test_admin_has_all_permissions(self):
        """admin 应拥有全部 7 项权限。"""
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        assert admin_perms == Permission.ALL_PERMISSIONS
        assert len(admin_perms) == 7

    def test_user_permissions_count(self):
        """user 应拥有 4 项权限。"""
        user_perms = RBAC_MATRIX[Role.USER]
        assert len(user_perms) == 4

    def test_user_permissions_content(self):
        """user 权限应包含 ingest/query/view_config/view_history。"""
        user_perms = RBAC_MATRIX[Role.USER]
        assert Permission.INGEST in user_perms
        assert Permission.QUERY in user_perms
        assert Permission.VIEW_CONFIG in user_perms
        assert Permission.VIEW_HISTORY in user_perms

    def test_user_no_admin_permissions(self):
        """user 不应有 config/reset/delete 权限。"""
        user_perms = RBAC_MATRIX[Role.USER]
        assert Permission.CONFIG not in user_perms
        assert Permission.RESET not in user_perms
        assert Permission.DELETE not in user_perms

    def test_viewer_permissions_count(self):
        """viewer 应拥有 2 项权限。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert len(viewer_perms) == 2

    def test_viewer_permissions_content(self):
        """viewer 权限应仅包含 query/view_history。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert Permission.QUERY in viewer_perms
        assert Permission.VIEW_HISTORY in viewer_perms

    def test_viewer_no_write_permissions(self):
        """viewer 不应有任何写入权限。"""
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert Permission.INGEST not in viewer_perms
        assert Permission.CONFIG not in viewer_perms
        assert Permission.RESET not in viewer_perms
        assert Permission.DELETE not in viewer_perms

    def test_permission_hierarchy(self):
        """权限应呈层级关系:admin > user > viewer。"""
        admin_perms = RBAC_MATRIX[Role.ADMIN]
        user_perms = RBAC_MATRIX[Role.USER]
        viewer_perms = RBAC_MATRIX[Role.VIEWER]
        assert viewer_perms.issubset(user_perms)
        assert user_perms.issubset(admin_perms)


# ==================== has_permission 函数测试 ====================

class TestHasPermission:
    """has_permission 函数测试。"""

    def test_admin_has_all(self):
        """admin 应拥有所有权限。"""
        for perm in Permission.ALL_PERMISSIONS:
            assert has_permission("admin", perm) is True

    def test_user_has_query(self):
        """user 应有 query 权限。"""
        assert has_permission("user", "query") is True

    def test_user_no_config(self):
        """user 不应有 config 权限。"""
        assert has_permission("user", "config") is False

    def test_viewer_has_query(self):
        """viewer 应有 query 权限。"""
        assert has_permission("viewer", "query") is True

    def test_viewer_no_ingest(self):
        """viewer 不应有 ingest 权限。"""
        assert has_permission("viewer", "ingest") is False

    def test_unknown_role(self):
        """未知角色应无任何权限。"""
        assert has_permission("unknown", "query") is False
        assert has_permission("hacker", "delete") is False

    def test_empty_role(self):
        """空角色字符串应无权限。"""
        assert has_permission("", "query") is False

    def test_unknown_permission(self):
        """未知权限应返回 False。"""
        assert has_permission("admin", "unknown_perm") is False

    def test_admin_reset(self):
        """仅 admin 应有 reset 权限。"""
        assert has_permission("admin", "reset") is True
        assert has_permission("user", "reset") is False
        assert has_permission("viewer", "reset") is False

    def test_admin_delete(self):
        """仅 admin 应有 delete 权限。"""
        assert has_permission("admin", "delete") is True
        assert has_permission("user", "delete") is False
        assert has_permission("viewer", "delete") is False


# ==================== get_permissions 函数测试 ====================

class TestGetPermissions:
    """get_permissions 函数测试。"""

    def test_returns_set(self):
        """应返回集合类型。"""
        result = get_permissions("admin")
        assert isinstance(result, set)

    def test_admin_returns_all(self):
        """admin 应返回全部权限。"""
        result = get_permissions("admin")
        assert result == Permission.ALL_PERMISSIONS

    def test_user_returns_four(self):
        """user 应返回 4 项权限。"""
        result = get_permissions("user")
        assert len(result) == 4

    def test_viewer_returns_two(self):
        """viewer 应返回 2 项权限。"""
        result = get_permissions("viewer")
        assert len(result) == 2

    def test_unknown_role_returns_empty(self):
        """未知角色应返回空集合。"""
        result = get_permissions("unknown")
        assert result == set()
        assert len(result) == 0

    def test_returns_copy(self):
        """应返回副本,修改不影响原始矩阵。"""
        perms = get_permissions("user")
        perms.add("delete")
        perms.add("config")
        assert "delete" not in get_permissions("user")
        assert "config" not in get_permissions("user")
        assert "delete" not in RBAC_MATRIX["user"]

    def test_empty_string_role(self):
        """空字符串角色应返回空集合。"""
        result = get_permissions("")
        assert result == set()


# ==================== Pydantic User 模型测试 ====================

class TestUserModelPydantic:
    """Pydantic User 模型测试(补充现有 test_auth.py 未覆盖的边界)。"""

    def test_create_with_all_fields(self):
        """应能创建包含所有字段的 User。"""
        user = User(
            id="u001", username="alice", role="admin",
            api_key="rag_test_key", is_active=False,
        )
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == "admin"
        assert user.api_key == "rag_test_key"
        assert user.is_active is False

    def test_create_minimal(self):
        """仅必填字段应能创建 User。"""
        user = User(id="u001", username="alice")
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == Role.USER
        assert user.api_key is None
        assert user.is_active is True

    def test_default_role_is_user(self):
        """默认角色应为 user。"""
        user = User(id="u001", username="test")
        assert user.role == "user"

    def test_default_is_active(self):
        """默认 is_active 应为 True。"""
        user = User(id="u001", username="test")
        assert user.is_active is True

    def test_default_api_key_is_none(self):
        """默认 api_key 应为 None。"""
        user = User(id="u001", username="test")
        assert user.api_key is None

    def test_created_at_is_iso_format(self):
        """created_at 应为 ISO 8601 格式字符串。"""
        user = User(id="u001", username="test")
        assert isinstance(user.created_at, str)
        # 应能被 datetime.fromisoformat 解析
        parsed = datetime.fromisoformat(user.created_at)
        assert parsed is not None

    def test_to_dict_keys(self):
        """to_dict 应包含所有字段键。"""
        user = User(id="u001", username="alice", role="admin")
        d = user.to_dict()
        assert "id" in d
        assert "username" in d
        assert "role" in d
        assert "api_key" in d
        assert "created_at" in d
        assert "is_active" in d

    def test_to_dict_values(self):
        """to_dict 应返回正确的字段值。"""
        user = User(
            id="u001", username="alice", role="admin",
            api_key="rag_key", is_active=False,
        )
        d = user.to_dict()
        assert d["id"] == "u001"
        assert d["username"] == "alice"
        assert d["role"] == "admin"
        assert d["api_key"] == "rag_key"
        assert d["is_active"] is False

    def test_from_dict_roundtrip(self):
        """to_dict → from_dict 往返应保持一致。"""
        original = User(
            id="u001", username="alice", role="admin",
            api_key="rag_key", is_active=False,
        )
        d = original.to_dict()
        restored = User.from_dict(d)
        assert restored.id == original.id
        assert restored.username == original.username
        assert restored.role == original.role
        assert restored.api_key == original.api_key
        assert restored.is_active == original.is_active
        assert restored.created_at == original.created_at

    def test_from_dict_with_extra_fields(self):
        """from_dict 应忽略多余字段(Pydantic 默认行为可能因配置而异)。"""
        data = {
            "id": "u001", "username": "alice",
            "role": "user", "extra_field": "ignored",
        }
        user = User.from_dict(data)
        assert user.id == "u001"
        assert user.username == "alice"

    def test_from_dict_missing_optional_fields(self):
        """from_dict 缺少可选字段时应使用默认值。"""
        data = {"id": "u001", "username": "alice"}
        user = User.from_dict(data)
        assert user.id == "u001"
        assert user.role == Role.USER
        assert user.is_active is True

    def test_to_dict_returns_dict_type(self):
        """to_dict 应返回 dict 类型。"""
        user = User(id="u001", username="test")
        assert isinstance(user.to_dict(), dict)


# ==================== Pydantic TokenData 模型测试 ====================

class TestTokenDataPydantic:
    """Pydantic TokenData 模型测试。"""

    def test_create_with_all_fields(self):
        """应能创建包含所有字段的 TokenData。"""
        td = TokenData(
            user_id="u001", username="alice", role="admin",
            exp=9999999999, iat=1000000000,
        )
        assert td.user_id == "u001"
        assert td.username == "alice"
        assert td.role == "admin"
        assert td.exp == 9999999999
        assert td.iat == 1000000000

    def test_create_minimal(self):
        """仅必填字段应能创建 TokenData。"""
        td = TokenData(user_id="u001", username="alice")
        assert td.user_id == "u001"
        assert td.username == "alice"
        assert td.role == Role.USER
        assert td.exp == 0
        assert td.iat == 0

    def test_default_role_is_user(self):
        """默认角色应为 user。"""
        td = TokenData(user_id="u001", username="test")
        assert td.role == "user"

    def test_default_exp_is_zero(self):
        """默认 exp 应为 0。"""
        td = TokenData(user_id="u001", username="test")
        assert td.exp == 0

    def test_default_iat_is_zero(self):
        """默认 iat 应为 0。"""
        td = TokenData(user_id="u001", username="test")
        assert td.iat == 0

    def test_to_dict_keys(self):
        """to_dict 应包含所有字段键。"""
        td = TokenData(user_id="u001", username="alice")
        d = td.to_dict()
        assert "user_id" in d
        assert "username" in d
        assert "role" in d
        assert "exp" in d
        assert "iat" in d

    def test_to_dict_values(self):
        """to_dict 应返回正确的字段值。"""
        td = TokenData(
            user_id="u001", username="alice", role="admin",
            exp=1234567890, iat=1111111111,
        )
        d = td.to_dict()
        assert d["user_id"] == "u001"
        assert d["username"] == "alice"
        assert d["role"] == "admin"
        assert d["exp"] == 1234567890
        assert d["iat"] == 1111111111

    def test_from_dict_roundtrip(self):
        """to_dict → from_dict 往返应保持一致。"""
        original = TokenData(
            user_id="u001", username="alice", role="admin",
            exp=9999999999, iat=1000000000,
        )
        d = original.to_dict()
        restored = TokenData.from_dict(d)
        assert restored.user_id == original.user_id
        assert restored.username == original.username
        assert restored.role == original.role
        assert restored.exp == original.exp
        assert restored.iat == original.iat

    def test_from_dict_missing_optional_fields(self):
        """from_dict 缺少可选字段时应使用默认值。"""
        data = {"user_id": "u001", "username": "alice"}
        td = TokenData.from_dict(data)
        assert td.user_id == "u001"
        assert td.role == Role.USER
        assert td.exp == 0
        assert td.iat == 0

    def test_to_dict_returns_dict_type(self):
        """to_dict 应返回 dict 类型。"""
        td = TokenData(user_id="u001", username="test")
        assert isinstance(td.to_dict(), dict)

    def test_exp_greater_than_iat(self):
        """过期时间应大于签发时间。"""
        td = TokenData(user_id="u001", username="test", exp=200, iat=100)
        assert td.exp > td.iat


# ==================== Dataclass 回退:User 模型测试 ====================

class TestDataclassUser:
    """dataclass 回退实现的 User 模型测试(覆盖行 26-30, 206-250)。"""

    def test_dc_has_pydantic_false(self, dc_models):
        """dataclass 回退时 _HAS_PYDANTIC 应为 False(覆盖行 30)。"""
        assert dc_models["_HAS_PYDANTIC"] is False

    def test_dc_user_is_dataclass(self, dc_models):
        """dataclass 回退时 User 应使用 dataclass 装饰器。"""
        DcUser = dc_models["User"]
        import dataclasses
        assert dataclasses.is_dataclass(DcUser)

    def test_dc_user_create_with_all_fields(self, dc_models):
        """dataclass User 应能创建包含所有字段的对象(覆盖行 220-227)。"""
        DcUser = dc_models["User"]
        user = DcUser(
            id="u001", username="alice", role="admin",
            api_key="rag_key", is_active=False,
        )
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == "admin"
        assert user.api_key == "rag_key"
        assert user.is_active is False

    def test_dc_user_create_minimal(self, dc_models):
        """dataclass User 仅必填字段应能创建(覆盖行 220-227)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="alice")
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == "user"
        assert user.api_key is None
        assert user.is_active is True

    def test_dc_user_default_role(self, dc_models):
        """dataclass User 默认角色应为 user(覆盖行 222)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="test")
        assert user.role == "user"

    def test_dc_user_default_api_key_none(self, dc_models):
        """dataclass User 默认 api_key 应为 None(覆盖行 223)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="test")
        assert user.api_key is None

    def test_dc_user_default_is_active(self, dc_models):
        """dataclass User 默认 is_active 应为 True(覆盖行 227)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="test")
        assert user.is_active is True

    def test_dc_user_default_created_at(self, dc_models):
        """dataclass User 默认 created_at 应为 ISO 格式(覆盖行 224-226)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="test")
        assert isinstance(user.created_at, str)
        parsed = datetime.fromisoformat(user.created_at)
        assert parsed is not None

    def test_dc_user_to_dict(self, dc_models):
        """dataclass User to_dict 应返回正确字典(覆盖行 229-238)。"""
        DcUser = dc_models["User"]
        user = DcUser(
            id="u001", username="alice", role="admin",
            api_key="rag_key", is_active=False,
        )
        d = user.to_dict()
        assert isinstance(d, dict)
        assert d["id"] == "u001"
        assert d["username"] == "alice"
        assert d["role"] == "admin"
        assert d["api_key"] == "rag_key"
        assert d["is_active"] is False
        assert "created_at" in d

    def test_dc_user_to_dict_all_keys(self, dc_models):
        """dataclass User to_dict 应包含所有 6 个键(覆盖行 229-238)。"""
        DcUser = dc_models["User"]
        user = DcUser(id="u001", username="test")
        d = user.to_dict()
        assert set(d.keys()) == {
            "id", "username", "role", "api_key", "created_at", "is_active",
        }

    def test_dc_user_from_dict_full(self, dc_models):
        """dataclass User from_dict 应从完整字典恢复(覆盖行 240-250)。"""
        DcUser = dc_models["User"]
        data = {
            "id": "u001", "username": "alice", "role": "admin",
            "api_key": "rag_key", "created_at": "2024-01-01T00:00:00",
            "is_active": False,
        }
        user = DcUser.from_dict(data)
        assert user.id == "u001"
        assert user.username == "alice"
        assert user.role == "admin"
        assert user.api_key == "rag_key"
        assert user.created_at == "2024-01-01T00:00:00"
        assert user.is_active is False

    def test_dc_user_from_dict_missing_role(self, dc_models):
        """dataclass User from_dict 缺少 role 时应使用默认值(覆盖行 246)。"""
        DcUser = dc_models["User"]
        data = {"id": "u001", "username": "alice"}
        user = DcUser.from_dict(data)
        assert user.role == "user"

    def test_dc_user_from_dict_missing_api_key(self, dc_models):
        """dataclass User from_dict 缺少 api_key 时应为 None(覆盖行 247)。"""
        DcUser = dc_models["User"]
        data = {"id": "u001", "username": "alice"}
        user = DcUser.from_dict(data)
        assert user.api_key is None

    def test_dc_user_from_dict_missing_created_at(self, dc_models):
        """dataclass User from_dict 缺少 created_at 时应自动生成(覆盖行 248)。"""
        DcUser = dc_models["User"]
        data = {"id": "u001", "username": "alice"}
        user = DcUser.from_dict(data)
        assert isinstance(user.created_at, str)
        datetime.fromisoformat(user.created_at)  # 不抛异常即可

    def test_dc_user_from_dict_missing_is_active(self, dc_models):
        """dataclass User from_dict 缺少 is_active 时应为 True(覆盖行 249)。"""
        DcUser = dc_models["User"]
        data = {"id": "u001", "username": "alice"}
        user = DcUser.from_dict(data)
        assert user.is_active is True

    def test_dc_user_roundtrip(self, dc_models):
        """dataclass User 序列化往返应保持一致(覆盖行 229-250)。"""
        DcUser = dc_models["User"]
        original = DcUser(
            id="u001", username="alice", role="admin",
            api_key="rag_key", is_active=False,
        )
        d = original.to_dict()
        restored = DcUser.from_dict(d)
        assert restored.id == original.id
        assert restored.username == original.username
        assert restored.role == original.role
        assert restored.api_key == original.api_key
        assert restored.is_active == original.is_active
        assert restored.created_at == original.created_at

    def test_dc_user_from_dict_missing_id_raises(self, dc_models):
        """dataclass User from_dict 缺少 id 应抛出 KeyError。"""
        DcUser = dc_models["User"]
        with pytest.raises(KeyError):
            DcUser.from_dict({"username": "alice"})

    def test_dc_user_from_dict_missing_username_raises(self, dc_models):
        """dataclass User from_dict 缺少 username 应抛出 KeyError。"""
        DcUser = dc_models["User"]
        with pytest.raises(KeyError):
            DcUser.from_dict({"id": "u001"})


# ==================== Dataclass 回退:TokenData 模型测试 ====================

class TestDataclassTokenData:
    """dataclass 回退实现的 TokenData 模型测试(覆盖行 252-290)。"""

    def test_dc_token_data_is_dataclass(self, dc_models):
        """dataclass 回退时 TokenData 应使用 dataclass 装饰器。"""
        DcTokenData = dc_models["TokenData"]
        import dataclasses
        assert dataclasses.is_dataclass(DcTokenData)

    def test_dc_token_data_create_full(self, dc_models):
        """dataclass TokenData 应能创建包含所有字段的对象(覆盖行 265-269)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(
            user_id="u001", username="alice", role="admin",
            exp=9999999999, iat=1000000000,
        )
        assert td.user_id == "u001"
        assert td.username == "alice"
        assert td.role == "admin"
        assert td.exp == 9999999999
        assert td.iat == 1000000000

    def test_dc_token_data_create_minimal(self, dc_models):
        """dataclass TokenData 仅必填字段应能创建(覆盖行 265-269)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(user_id="u001", username="alice")
        assert td.user_id == "u001"
        assert td.username == "alice"
        assert td.role == "user"
        assert td.exp == 0
        assert td.iat == 0

    def test_dc_token_data_default_role(self, dc_models):
        """dataclass TokenData 默认角色应为 user(覆盖行 267)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(user_id="u001", username="test")
        assert td.role == "user"

    def test_dc_token_data_default_exp(self, dc_models):
        """dataclass TokenData 默认 exp 应为 0(覆盖行 268)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(user_id="u001", username="test")
        assert td.exp == 0

    def test_dc_token_data_default_iat(self, dc_models):
        """dataclass TokenData 默认 iat 应为 0(覆盖行 269)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(user_id="u001", username="test")
        assert td.iat == 0

    def test_dc_token_data_to_dict(self, dc_models):
        """dataclass TokenData to_dict 应返回正确字典(覆盖行 271-279)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(
            user_id="u001", username="alice", role="admin",
            exp=1234567890, iat=1111111111,
        )
        d = td.to_dict()
        assert isinstance(d, dict)
        assert d["user_id"] == "u001"
        assert d["username"] == "alice"
        assert d["role"] == "admin"
        assert d["exp"] == 1234567890
        assert d["iat"] == 1111111111

    def test_dc_token_data_to_dict_all_keys(self, dc_models):
        """dataclass TokenData to_dict 应包含所有 5 个键(覆盖行 271-279)。"""
        DcTokenData = dc_models["TokenData"]
        td = DcTokenData(user_id="u001", username="test")
        d = td.to_dict()
        assert set(d.keys()) == {"user_id", "username", "role", "exp", "iat"}

    def test_dc_token_data_from_dict_full(self, dc_models):
        """dataclass TokenData from_dict 应从完整字典恢复(覆盖行 281-290)。"""
        DcTokenData = dc_models["TokenData"]
        data = {
            "user_id": "u001", "username": "alice", "role": "admin",
            "exp": 9999999999, "iat": 1000000000,
        }
        td = DcTokenData.from_dict(data)
        assert td.user_id == "u001"
        assert td.username == "alice"
        assert td.role == "admin"
        assert td.exp == 9999999999
        assert td.iat == 1000000000

    def test_dc_token_data_from_dict_missing_role(self, dc_models):
        """dataclass TokenData from_dict 缺少 role 时应使用默认值(覆盖行 287)。"""
        DcTokenData = dc_models["TokenData"]
        data = {"user_id": "u001", "username": "alice"}
        td = DcTokenData.from_dict(data)
        assert td.role == "user"

    def test_dc_token_data_from_dict_missing_exp(self, dc_models):
        """dataclass TokenData from_dict 缺少 exp 时应为 0(覆盖行 288)。"""
        DcTokenData = dc_models["TokenData"]
        data = {"user_id": "u001", "username": "alice"}
        td = DcTokenData.from_dict(data)
        assert td.exp == 0

    def test_dc_token_data_from_dict_missing_iat(self, dc_models):
        """dataclass TokenData from_dict 缺少 iat 时应为 0(覆盖行 289)。"""
        DcTokenData = dc_models["TokenData"]
        data = {"user_id": "u001", "username": "alice"}
        td = DcTokenData.from_dict(data)
        assert td.iat == 0

    def test_dc_token_data_roundtrip(self, dc_models):
        """dataclass TokenData 序列化往返应保持一致(覆盖行 271-290)。"""
        DcTokenData = dc_models["TokenData"]
        original = DcTokenData(
            user_id="u001", username="alice", role="admin",
            exp=9999999999, iat=1000000000,
        )
        d = original.to_dict()
        restored = DcTokenData.from_dict(d)
        assert restored.user_id == original.user_id
        assert restored.username == original.username
        assert restored.role == original.role
        assert restored.exp == original.exp
        assert restored.iat == original.iat

    def test_dc_token_data_from_dict_missing_user_id_raises(self, dc_models):
        """dataclass TokenData from_dict 缺少 user_id 应抛出 KeyError。"""
        DcTokenData = dc_models["TokenData"]
        with pytest.raises(KeyError):
            DcTokenData.from_dict({"username": "alice"})

    def test_dc_token_data_from_dict_missing_username_raises(self, dc_models):
        """dataclass TokenData from_dict 缺少 username 应抛出 KeyError。"""
        DcTokenData = dc_models["TokenData"]
        with pytest.raises(KeyError):
            DcTokenData.from_dict({"user_id": "u001"})


# ==================== Dataclass 回退:常量与函数测试 ====================

class TestDataclassConstants:
    """dataclass 回退实现中的常量和函数应与 Pydantic 路径一致。"""

    def test_dc_role_constants(self, dc_models):
        """dataclass 回退时 Role 常量应一致。"""
        dc_role = dc_models["Role"]
        assert dc_role.ADMIN == "admin"
        assert dc_role.USER == "user"
        assert dc_role.VIEWER == "viewer"
        assert dc_role.ALL_ROLES == {"admin", "user", "viewer"}
        assert dc_role.is_valid("admin") is True
        assert dc_role.is_valid("unknown") is False

    def test_dc_permission_constants(self, dc_models):
        """dataclass 回退时 Permission 常量应一致。"""
        dc_perm = dc_models["Permission"]
        assert dc_perm.INGEST == "ingest"
        assert dc_perm.QUERY == "query"
        assert dc_perm.CONFIG == "config"
        assert dc_perm.VIEW_CONFIG == "view_config"
        assert dc_perm.RESET == "reset"
        assert dc_perm.DELETE == "delete"
        assert dc_perm.VIEW_HISTORY == "view_history"
        assert len(dc_perm.ALL_PERMISSIONS) == 7

    def test_dc_rbac_matrix(self, dc_models):
        """dataclass 回退时 RBAC 矩阵应一致。"""
        dc_matrix = dc_models["RBAC_MATRIX"]
        dc_role = dc_models["Role"]
        dc_perm = dc_models["Permission"]
        assert dc_role.ADMIN in dc_matrix
        assert dc_role.USER in dc_matrix
        assert dc_role.VIEWER in dc_matrix
        assert dc_perm.DELETE in dc_matrix[dc_role.ADMIN]
        assert dc_perm.DELETE not in dc_matrix[dc_role.USER]

    def test_dc_has_permission(self, dc_models):
        """dataclass 回退时 has_permission 应正确工作。"""
        dc_has_permission = dc_models["has_permission"]
        assert dc_has_permission("admin", "config") is True
        assert dc_has_permission("user", "config") is False
        assert dc_has_permission("viewer", "query") is True
        assert dc_has_permission("unknown", "query") is False

    def test_dc_get_permissions(self, dc_models):
        """dataclass 回退时 get_permissions 应返回正确权限集合。"""
        dc_get_permissions = dc_models["get_permissions"]
        admin_perms = dc_get_permissions("admin")
        assert len(admin_perms) == 7
        user_perms = dc_get_permissions("user")
        assert len(user_perms) == 4
        viewer_perms = dc_get_permissions("viewer")
        assert len(viewer_perms) == 2
        assert dc_get_permissions("unknown") == set()


# ==================== _HAS_PYDANTIC 标志测试 ====================

class TestHasPydanticFlag:
    """_HAS_PYDANTIC 标志行为测试。"""

    def test_pydantic_available_in_test_env(self):
        """测试环境中 Pydantic 应可用(默认路径)。"""
        from rag_pipeline.auth.models import _HAS_PYDANTIC
        assert _HAS_PYDANTIC is True

    def test_pydantic_user_is_not_dataclass(self):
        """Pydantic 路径下 User 不应是 dataclass。"""
        import dataclasses
        assert not dataclasses.is_dataclass(User)

    def test_pydantic_token_data_is_not_dataclass(self):
        """Pydantic 路径下 TokenData 不应是 dataclass。"""
        import dataclasses
        assert not dataclasses.is_dataclass(TokenData)

    def test_dc_flag_is_false(self, dc_models):
        """dataclass 回退路径下 _HAS_PYDANTIC 应为 False。"""
        assert dc_models["_HAS_PYDANTIC"] is False

    def test_dc_user_not_pydantic_model(self, dc_models):
        """dataclass 回退路径下 User 不应是 Pydantic BaseModel。"""
        DcUser = dc_models["User"]
        assert not hasattr(DcUser, "model_dump")

    def test_dc_token_data_not_pydantic_model(self, dc_models):
        """dataclass 回退路径下 TokenData 不应是 Pydantic BaseModel。"""
        DcTokenData = dc_models["TokenData"]
        assert not hasattr(DcTokenData, "model_dump")

    def test_pydantic_user_has_model_dump(self):
        """Pydantic 路径下 User 应有 model_dump 方法。"""
        assert hasattr(User, "model_dump")

    def test_pydantic_token_data_has_model_dump(self):
        """Pydantic 路径下 TokenData 应有 model_dump 方法。"""
        assert hasattr(TokenData, "model_dump")


# ==================== monkeypatch 集成测试 ====================

class TestMonkeyPatchIntegration:
    """使用 monkeypatch 的集成测试。"""

    def test_user_role_can_be_changed(self, monkeypatch):
        """User 对象的 role 应可修改。"""
        user = User(id="u001", username="alice", role="viewer")
        assert user.role == "viewer"
        user.role = "admin"
        assert user.role == "admin"

    def test_token_data_fields_mutable(self, monkeypatch):
        """TokenData 对象字段应可修改。"""
        td = TokenData(user_id="u001", username="alice", exp=100, iat=50)
        td.exp = 200
        td.iat = 150
        assert td.exp == 200
        assert td.iat == 150

    def test_rbac_matrix_not_mutated_by_get_permissions(self, monkeypatch):
        """get_permissions 不应修改原始 RBAC 矩阵。"""
        original_user_perms = set(RBAC_MATRIX["user"])
        perms = get_permissions("user")
        perms.add("delete")
        perms.discard("query")
        assert RBAC_MATRIX["user"] == original_user_perms

    def test_user_with_monkeypatched_env(self, monkeypatch):
        """在 monkeypatch 环境变量后 User 应正常工作。"""
        monkeypatch.setenv("TEST_USER_ID", "u999")
        user = User(id="u999", username="test_env")
        assert user.id == "u999"
        assert user.username == "test_env"

    def test_dc_models_loaded_independently(self, monkeypatch):
        """dataclass 模型应与 Pydantic 模型独立(不互相影响)。"""
        # Pydantic User
        py_user = User(id="py001", username="py_user")
        assert py_user.id == "py001"

        # dataclass User
        ns = _load_dataclass_models()
        DcUser = ns["User"]
        dc_user = DcUser(id="dc001", username="dc_user")
        assert dc_user.id == "dc001"

        # 两者应不同
        assert type(py_user) is not type(dc_user)
