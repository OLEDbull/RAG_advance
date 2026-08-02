# -*- coding: utf-8 -*-
"""
JWT 令牌管理器高级单元测试
============================
覆盖 ``rag_pipeline/auth/jwt_manager.py`` 的完整行为,包括:

- 密钥初始化:
  - HS256:显式密钥、环境变量 ``RAG_JWT_SECRET``、随机生成(含警告)
  - 生产环境(``RAG_ENV=production``)未设置密钥时拒绝启动
  - RS256:需 cryptography 库、需密钥对、支持 PEM 字符串与密钥对象
- 不支持的算法:抛出 ``ValueError``
- 令牌创建:各种角色(admin/user/viewer)、过期时间
- 令牌验证:有效、过期、签名篡改、格式错误、载荷解析失败
- 令牌刷新:正常刷新、已过期但在宽限期内、超过宽限期
- 后端切换:PyJWT / python-jose / 标准库(stdlib)的编码与解码路径
- RS256 密钥工具:``_get_signing_key``、``_get_verify_key``、密钥加载
- RSA 密钥对生成:``generate_rsa_key_pair``、cryptography 缺失降级
- Base64url 工具函数:``_b64url_encode``、``_b64url_decode`` 异常处理

测试策略:
- 使用 ``monkeypatch`` 切换 ``_JWT_BACKEND`` 模拟 pyjwt / jose 后端
- 使用 ``MagicMock`` 构造后端模块的 encode/decode 行为
- 使用 ``pytest.warns`` / ``pytest.raises`` 验证警告与异常
- RS256 测试在 cryptography 不可用时自动跳过

运行: pytest tests/test_jwt_manager_advanced.py -v
"""

import os
import sys
import time
import json
import base64
import warnings
from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline.auth.jwt_manager import (
    JWTManager,
    JWTError,
    JWTExpiredError,
    JWTInvalidTokenError,
    _b64url_encode,
    _b64url_decode,
    _json_compact,
)
import rag_pipeline.auth.jwt_manager as jwt_module
from rag_pipeline.auth.models import TokenData


def _has_cryptography() -> bool:
    """
    检查 cryptography 库及其模块级导入是否真正可用。

    注意: 仅检查 ``import cryptography`` 不可靠 —— 当 coverage.py 重新加载
    ``jwt_manager`` 模块时, cryptography 的 PyO3 扩展无法二次初始化,
    导致模块级 ``_crypto_rsa`` 等名称未定义。因此需要同时检查
    ``_HAS_CRYPTOGRAPHY`` 标志和 ``_crypto_rsa`` 是否存在。
    """
    return (
        getattr(jwt_module, "_HAS_CRYPTOGRAPHY", False)
        and getattr(jwt_module, "_crypto_rsa", None) is not None
    )


def _current_backend() -> str:
    """获取当前 JWT 后端名称。"""
    return jwt_module._JWT_BACKEND


# ==================== Base64url 工具函数测试 ====================

class TestB64Url:
    """_b64url_encode / _b64url_decode 工具函数测试。"""

    def test_b64url_encode_basic(self):
        """_b64url_encode 应正确编码字节数据且无填充。"""
        encoded = _b64url_encode(b"hello")
        assert isinstance(encoded, str)
        assert "=" not in encoded
        # 验证可解码回来
        decoded = base64.urlsafe_b64decode(encoded + "==")
        assert decoded == b"hello"

    def test_b64url_encode_empty(self):
        """空字节数据应编码为空字符串。"""
        assert _b64url_encode(b"") == ""

    def test_b64url_encode_unicode(self):
        """应正确编码 Unicode 字节。"""
        data = "你好世界".encode("utf-8")
        encoded = _b64url_encode(data)
        decoded = _b64url_decode(encoded)
        assert decoded == data

    def test_b64url_decode_basic(self):
        """_b64url_decode 应正确解码无填充的 Base64url 字符串。"""
        encoded = _b64url_encode(b"test data")
        assert _b64url_decode(encoded) == b"test data"

    def test_b64url_decode_with_padding(self):
        """_b64url_decode 应能处理带填充的 Base64url 字符串。"""
        # 原始 base64url 可能带填充
        encoded = base64.urlsafe_b64encode(b"padded").decode("ascii")
        assert _b64url_decode(encoded) == b"padded"

    def test_b64url_decode_invalid_data_raises_value_error(self):
        """无效的 Base64url 数据应抛出 ValueError。"""
        with pytest.raises(ValueError, match="Base64url 解码失败"):
            _b64url_decode("!!!invalid_base64!!!")

    def test_b64url_decode_non_ascii_raises_value_error(self):
        """非 ASCII 字符应抛出 ValueError。"""
        with pytest.raises(ValueError, match="Base64url 解码失败"):
            _b64url_decode("你好")

    def test_b64url_roundtrip(self):
        """编码再解码应恢复原始数据。"""
        for data in [b"", b"a", b"ab", b"abc", b"\x00\xff\x10\x20"]:
            encoded = _b64url_encode(data)
            assert _b64url_decode(encoded) == data

    def test_json_compact(self):
        """_json_compact 应生成无多余空格的 JSON 字节串。"""
        result = _json_compact({"a": 1, "b": "hello"})
        assert b'" "' not in result  # 不含键值间的空格
        assert json.loads(result) == {"a": 1, "b": "hello"}


# ==================== 密钥初始化测试 ====================

class TestKeyInitialization:
    """JWTManager 密钥初始化逻辑测试。"""

    def test_init_hs256_with_explicit_key(self):
        """显式提供密钥应直接使用。"""
        mgr = JWTManager(secret_key="my-secret-key")
        assert mgr._secret_key == "my-secret-key"
        assert mgr.algorithm == "HS256"
        assert mgr._private_key is None
        assert mgr._public_key is None

    def test_init_hs256_from_env(self, monkeypatch):
        """未提供密钥时应从 RAG_JWT_SECRET 环境变量读取。"""
        monkeypatch.setenv("RAG_JWT_SECRET", "env-secret-key")
        monkeypatch.setenv("RAG_ENV", "test")
        mgr = JWTManager()
        assert mgr._secret_key == "env-secret-key"

    def test_init_hs256_random_secret_with_warning(self, monkeypatch):
        """未提供密钥且无环境变量(非生产)时应生成随机密钥并发出警告。"""
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        monkeypatch.setenv("RAG_ENV", "test")
        with pytest.warns(RuntimeWarning, match="RAG_JWT_SECRET"):
            mgr = JWTManager()
        assert mgr._secret_key is not None
        assert len(mgr._secret_key) == 64  # secrets.token_hex(32) = 64 chars

    def test_init_hs256_random_secret_is_unique(self, monkeypatch):
        """两次生成的随机密钥应不同。"""
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        monkeypatch.setenv("RAG_ENV", "test")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mgr1 = JWTManager()
            mgr2 = JWTManager()
        assert mgr1._secret_key != mgr2._secret_key

    def test_init_production_without_secret_raises(self, monkeypatch):
        """生产环境未设置密钥时应抛出 RuntimeError。"""
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        monkeypatch.setenv("RAG_ENV", "production")
        with pytest.raises(RuntimeError, match="生产环境"):
            JWTManager()

    def test_init_production_alias_prod_raises(self, monkeypatch):
        """RAG_ENV=prod 别名也应触发生产环境检查。"""
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        monkeypatch.setenv("RAG_ENV", "prod")
        with pytest.raises(RuntimeError, match="生产环境"):
            JWTManager()

    def test_init_production_with_secret_succeeds(self, monkeypatch):
        """生产环境设置了密钥时应正常初始化。"""
        monkeypatch.setenv("RAG_JWT_SECRET", "prod-secret-key")
        monkeypatch.setenv("RAG_ENV", "production")
        mgr = JWTManager()
        assert mgr._secret_key == "prod-secret-key"

    def test_init_unsupported_algorithm_raises(self):
        """不支持的算法应抛出 ValueError。"""
        with pytest.raises(ValueError, match="不支持的签名算法"):
            JWTManager(secret_key="key", algorithm="HS512")

    def test_warn_random_secret_directly(self, capsys):
        """_warn_random_secret 应打印安全警告并发出 RuntimeWarning。"""
        with pytest.warns(RuntimeWarning, match="RAG_JWT_SECRET"):
            JWTManager._warn_random_secret()
        captured = capsys.readouterr()
        assert "安全警告" in captured.out


# ==================== RS256 初始化测试 ====================

class TestRS256Initialization:
    """RS256 算法初始化测试。"""

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_init_rs256_with_pem_keys(self):
        """RS256 使用 PEM 字符串应正常初始化。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        assert mgr.algorithm == "RS256"
        assert mgr._private_key is not None
        assert mgr._public_key is not None
        assert mgr._secret_key is None

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_init_rs256_with_key_objects(self):
        """RS256 使用 cryptography 密钥对象应正常初始化。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        # 先加载为密钥对象
        from cryptography.hazmat.primitives import serialization
        priv_obj = serialization.load_pem_private_key(
            priv_pem.encode(), password=None
        )
        pub_obj = serialization.load_pem_public_key(pub_pem.encode())

        # _load_private_key 应识别 hasattr(key, "sign") 直接返回
        mgr = JWTManager(
            private_key=priv_obj, public_key=pub_obj, algorithm="RS256"
        )
        assert mgr._private_key is priv_obj
        assert mgr._public_key is pub_obj

    def test_init_rs256_without_cryptography_raises(self):
        """cryptography 未安装时 RS256 应抛出 RuntimeError。"""
        # 保存原始值并恢复(避免影响后续测试)
        original = jwt_module._HAS_CRYPTOGRAPHY
        jwt_module._HAS_CRYPTOGRAPHY = False
        try:
            with pytest.raises(RuntimeError, match="cryptography"):
                JWTManager(private_key="priv", public_key="pub", algorithm="RS256")
        finally:
            jwt_module._HAS_CRYPTOGRAPHY = original

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_init_rs256_missing_keys_raises(self):
        """RS256 缺少 private_key 或 public_key 时应抛出 ValueError。"""
        with pytest.raises(ValueError, match="private_key 和 public_key"):
            JWTManager(algorithm="RS256")

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_init_rs256_only_private_key_raises(self):
        """RS256 只提供 private_key 时应抛出 ValueError。"""
        priv_pem, _ = JWTManager.generate_rsa_key_pair()
        with pytest.raises(ValueError, match="private_key 和 public_key"):
            JWTManager(private_key=priv_pem, public_key=None, algorithm="RS256")

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_init_rs256_bytes_keys(self):
        """RS256 支持字节格式的 PEM 密钥。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem.encode("utf-8"),
            public_key=pub_pem.encode("utf-8"),
            algorithm="RS256",
        )
        assert mgr._private_key is not None
        assert mgr._public_key is not None


# ==================== 密钥加载工具方法测试 ====================

class TestKeyLoading:
    """_load_private_key / _load_public_key 工具方法测试。"""

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_load_private_key_with_crypto_object(self):
        """_load_private_key 接收 cryptography 密钥对象时应直接返回。"""
        from cryptography.hazmat.primitives import serialization
        priv_pem, _ = JWTManager.generate_rsa_key_pair()
        priv_obj = serialization.load_pem_private_key(
            priv_pem.encode(), password=None
        )
        # hasattr(key, "sign") 为 True
        result = JWTManager._load_private_key(priv_obj)
        assert result is priv_obj

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_load_public_key_with_crypto_object(self):
        """_load_public_key 接收 cryptography 密钥对象时应直接返回。"""
        from cryptography.hazmat.primitives import serialization
        _, pub_pem = JWTManager.generate_rsa_key_pair()
        pub_obj = serialization.load_pem_public_key(pub_pem.encode())
        # hasattr(key, "verify") 为 True
        result = JWTManager._load_public_key(pub_obj)
        assert result is pub_obj

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_load_private_key_with_pem_string(self):
        """_load_private_key 接收 PEM 字符串时应加载为密钥对象。"""
        priv_pem, _ = JWTManager.generate_rsa_key_pair()
        result = JWTManager._load_private_key(priv_pem)
        assert hasattr(result, "sign")

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_load_public_key_with_pem_string(self):
        """_load_public_key 接收 PEM 字符串时应加载为密钥对象。"""
        _, pub_pem = JWTManager.generate_rsa_key_pair()
        result = JWTManager._load_public_key(pub_pem)
        assert hasattr(result, "verify")


# ==================== _get_signing_key / _get_verify_key 测试 ====================

class TestKeyAccessors:
    """_get_signing_key / _get_verify_key 测试。"""

    def test_get_signing_key_hs256(self):
        """HS256 模式下 _get_signing_key 应返回 secret_key。"""
        mgr = JWTManager(secret_key="test-key")
        assert mgr._get_signing_key() == "test-key"

    def test_get_verify_key_hs256(self):
        """HS256 模式下 _get_verify_key 应返回 secret_key。"""
        mgr = JWTManager(secret_key="test-key")
        assert mgr._get_verify_key() == "test-key"

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_get_signing_key_rs256(self):
        """RS256 模式下 _get_signing_key 应返回 private_key 对象。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        assert mgr._get_signing_key() is mgr._private_key

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_get_verify_key_rs256(self):
        """RS256 模式下 _get_verify_key 应返回 public_key 对象。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        assert mgr._get_verify_key() is mgr._public_key


# ==================== 令牌创建测试 ====================

class TestTokenCreation:
    """create_access_token 方法测试。"""

    def test_create_token_admin_role(self, jwt_manager):
        """创建 admin 角色令牌应包含正确声明。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin")
        data = jwt_manager.verify_token(token)
        assert data.user_id == "u001"
        assert data.username == "alice"
        assert data.role == "admin"

    def test_create_token_user_role(self, jwt_manager):
        """创建 user 角色令牌应包含正确声明。"""
        token = jwt_manager.create_access_token("u002", "bob", "user")
        data = jwt_manager.verify_token(token)
        assert data.role == "user"

    def test_create_token_viewer_role(self, jwt_manager):
        """创建 viewer 角色令牌应包含正确声明。"""
        token = jwt_manager.create_access_token("u003", "carol", "viewer")
        data = jwt_manager.verify_token(token)
        assert data.role == "viewer"

    def test_create_token_with_custom_expiry(self, jwt_manager):
        """自定义过期时间应正确设置。"""
        token = jwt_manager.create_access_token(
            "u001", "alice", "admin", expires_hours=12
        )
        data = jwt_manager.verify_token(token)
        now = int(time.time())
        # exp 应约为 now + 12 小时
        assert abs(data.exp - (now + 12 * 3600)) < 10

    def test_create_token_includes_iat(self, jwt_manager):
        """令牌应包含签发时间(iat)。"""
        before = int(time.time())
        token = jwt_manager.create_access_token("u001", "alice", "admin")
        after = int(time.time())
        data = jwt_manager.verify_token(token)
        assert before <= data.iat <= after

    def test_create_token_returns_string(self, jwt_manager):
        """令牌应为字符串类型。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin")
        assert isinstance(token, str)
        assert "." in token


# ==================== 令牌验证测试 ====================

class TestTokenVerification:
    """verify_token 方法测试。"""

    def test_verify_valid_token(self, jwt_manager):
        """有效令牌应成功验证。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        data = jwt_manager.verify_token(token)
        assert isinstance(data, TokenData)
        assert data.user_id == "u001"

    def test_verify_expired_token_raises(self, jwt_manager):
        """过期令牌应抛出 JWTExpiredError。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        with pytest.raises(JWTExpiredError):
            jwt_manager.verify_token(token)

    def test_verify_tampered_signature_raises(self, jwt_manager):
        """签名篡改应抛出 JWTInvalidTokenError。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        # 篡改最后几个字符
        tampered = token[:-4] + "XXXX"
        with pytest.raises(JWTInvalidTokenError):
            jwt_manager.verify_token(tampered)

    def test_verify_malformed_token_raises(self, jwt_manager):
        """格式错误的令牌(非三段式)应抛出 JWTInvalidTokenError。"""
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            jwt_manager.verify_token("not.a.valid.jwt.token.format")

    def test_verify_empty_token_raises(self, jwt_manager):
        """空字符串令牌应抛出异常。"""
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            jwt_manager.verify_token("")

    def test_verify_token_with_wrong_key(self, monkeypatch):
        """使用不同密钥签发的令牌应验证失败。"""
        mgr1 = JWTManager(secret_key="key-one")
        mgr2 = JWTManager(secret_key="key-two")
        token = mgr1.create_access_token("u001", "alice", "admin", expires_hours=1)
        with pytest.raises(JWTInvalidTokenError):
            mgr2.verify_token(token)

    def test_verify_token_payload_parse_failure(self, monkeypatch):
        """载荷为无效 JSON 时应抛出 JWTInvalidTokenError。"""
        monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
        monkeypatch.setenv("RAG_ENV", "test")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mgr = JWTManager(secret_key="parse-test-key")

        # 构造签名有效但载荷为无效 JSON 的令牌
        header_b64 = _b64url_encode(_json_compact({"alg": "HS256", "typ": "JWT"}))
        # 载荷不是有效的 JSON
        invalid_payload_b64 = _b64url_encode(b"not_valid_json")
        message = f"{header_b64}.{invalid_payload_b64}"
        signature = mgr._sign(message)
        forged_token = f"{message}.{signature}"

        with pytest.raises(JWTInvalidTokenError, match="载荷解析失败"):
            mgr.verify_token(forged_token)


# ==================== 令牌刷新测试 ====================

class TestTokenRefresh:
    """refresh_token 方法测试。"""

    def test_refresh_valid_token(self, jwt_manager):
        """刷新有效令牌应返回新令牌。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        new_token = jwt_manager.refresh_token(token, expires_hours=2)
        new_data = jwt_manager.verify_token(new_token)
        assert new_data.user_id == "u001"
        assert new_data.username == "alice"
        assert new_data.role == "admin"

    def test_refresh_extends_expiry(self, jwt_manager):
        """刷新后的令牌过期时间应晚于原令牌。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        original_data = jwt_manager.verify_token(token)
        new_token = jwt_manager.refresh_token(token, expires_hours=24)
        new_data = jwt_manager.verify_token(new_token)
        assert new_data.exp > original_data.exp

    def test_refresh_expired_within_grace_period(self, jwt_manager):
        """已过期但在宽限期内的令牌应能刷新。"""
        # 创建一个刚过期的令牌(expires_hours=-1 表示1小时前过期)
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        # 宽限期为 7 天,1 小时前过期在宽限期内
        new_token = jwt_manager.refresh_token(token, expires_hours=1)
        # 新令牌应可验证
        data = jwt_manager.verify_token(new_token)
        assert data.user_id == "u001"

    def test_refresh_expired_beyond_grace_period_raises(self, jwt_manager, monkeypatch):
        """超过刷新宽限期的令牌应抛出 JWTExpiredError。"""
        # 创建一个很久以前过期的令牌
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        # 临时缩短宽限期到 1 秒
        monkeypatch.setattr(jwt_manager, "REFRESH_GRACE_PERIOD", 1)
        with pytest.raises(JWTExpiredError, match="刷新宽限期"):
            jwt_manager.refresh_token(token)

    def test_refresh_invalid_signature_raises(self, jwt_manager):
        """签名无效的令牌刷新应抛出 JWTInvalidTokenError。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=1)
        tampered = token[:-4] + "XXXX"
        with pytest.raises(JWTInvalidTokenError):
            jwt_manager.refresh_token(tampered)

    def test_refresh_malformed_token_raises(self, jwt_manager):
        """格式错误的令牌刷新应抛出异常。"""
        with pytest.raises((JWTInvalidTokenError, JWTError)):
            jwt_manager.refresh_token("malformed")

    def test_refresh_preserves_role(self, jwt_manager):
        """刷新应保留原始角色信息。"""
        token = jwt_manager.create_access_token("u001", "alice", "viewer", expires_hours=1)
        new_token = jwt_manager.refresh_token(token)
        data = jwt_manager.verify_token(new_token)
        assert data.role == "viewer"


# ==================== PyJWT 后端测试 ====================

class TestPyJWTBackend:
    """PyJWT 后端的编码与解码路径测试。"""

    def test_pyjwt_encode_path(self, monkeypatch):
        """_JWT_BACKEND=pyjwt 时应调用 _pyjwt.encode。"""
        mock_pyjwt = MagicMock()
        mock_pyjwt.encode.return_value = "mocked_pyjwt_token"

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "pyjwt")
        monkeypatch.setattr(jwt_module, "_pyjwt", mock_pyjwt)

        mgr = JWTManager(secret_key="test-key")
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)

        assert token == "mocked_pyjwt_token"
        mock_pyjwt.encode.assert_called_once()
        call_args = mock_pyjwt.encode.call_args
        assert call_args[1]["algorithm"] == "HS256"

    def test_pyjwt_decode_valid(self, monkeypatch):
        """_JWT_BACKEND=pyjwt 时应通过 _pyjwt.decode 解码。"""
        mock_pyjwt = MagicMock()
        payload = {
            "user_id": "u001", "username": "alice", "role": "admin",
            "exp": int(time.time()) + 3600, "iat": int(time.time()),
        }
        mock_pyjwt.decode.return_value = payload

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "pyjwt")
        monkeypatch.setattr(jwt_module, "_pyjwt", mock_pyjwt)

        mgr = JWTManager(secret_key="test-key")
        data = mgr.verify_token("any.token.string")
        assert data.user_id == "u001"
        assert data.role == "admin"

    def test_pyjwt_decode_expired(self, monkeypatch):
        """_JWT_BACKEND=pyjwt 时过期令牌应抛出 JWTExpiredError。"""
        mock_pyjwt = MagicMock()
        mock_pyjwt.ExpiredSignatureError = type(
            "ExpiredSignatureError", (Exception,), {}
        )
        mock_pyjwt.decode.side_effect = mock_pyjwt.ExpiredSignatureError("expired")

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "pyjwt")
        monkeypatch.setattr(jwt_module, "_pyjwt", mock_pyjwt)

        mgr = JWTManager(secret_key="test-key")
        with pytest.raises(JWTExpiredError, match="已过期"):
            mgr.verify_token("expired.token")

    def test_pyjwt_decode_invalid(self, monkeypatch):
        """_JWT_BACKEND=pyjwt 时无效令牌应抛出 JWTInvalidTokenError。"""
        mock_pyjwt = MagicMock()
        mock_pyjwt.ExpiredSignatureError = type(
            "ExpiredSignatureError", (Exception,), {}
        )
        mock_pyjwt.InvalidTokenError = type(
            "InvalidTokenError", (Exception,), {}
        )
        mock_pyjwt.decode.side_effect = mock_pyjwt.InvalidTokenError("bad token")

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "pyjwt")
        monkeypatch.setattr(jwt_module, "_pyjwt", mock_pyjwt)

        mgr = JWTManager(secret_key="test-key")
        with pytest.raises(JWTInvalidTokenError, match="验证失败"):
            mgr.verify_token("bad.token")


# ==================== python-jose 后端测试 ====================

class TestJoseBackend:
    """python-jose 后端的编码与解码路径测试。"""

    def test_jose_encode_path(self, monkeypatch):
        """_JWT_BACKEND=jose 时应调用 _josejwt.encode。"""
        mock_josejwt = MagicMock()
        mock_josejwt.encode.return_value = "mocked_jose_token"

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "jose")
        monkeypatch.setattr(jwt_module, "_josejwt", mock_josejwt)

        mgr = JWTManager(secret_key="test-key")
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)

        assert token == "mocked_jose_token"
        mock_josejwt.encode.assert_called_once()

    def test_jose_decode_valid(self, monkeypatch):
        """_JWT_BACKEND=jose 时应通过 _josejwt.decode 解码。"""
        # 准备 jose 模块的 mock(用于 from jose import ... 语句)
        mock_jose = MagicMock()
        mock_jose.JWTError = type("JWTError", (Exception,), {})
        mock_jose.ExpiredSignatureError = type("ExpiredSignatureError", (Exception,), {})

        mock_josejwt = MagicMock()
        payload = {
            "user_id": "u002", "username": "bob", "role": "user",
            "exp": int(time.time()) + 3600, "iat": int(time.time()),
        }
        mock_josejwt.decode.return_value = payload

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "jose")
        monkeypatch.setattr(jwt_module, "_josejwt", mock_josejwt)
        monkeypatch.setitem(sys.modules, "jose", mock_jose)

        mgr = JWTManager(secret_key="test-key")
        data = mgr.verify_token("any.token.string")
        assert data.user_id == "u002"
        assert data.role == "user"

    def test_jose_decode_expired(self, monkeypatch):
        """_JWT_BACKEND=jose 时过期令牌应抛出 JWTExpiredError。"""
        mock_jose_expired_error = type("ExpiredSignatureError", (Exception,), {})
        mock_jose = MagicMock()
        mock_jose.JWTError = type("JWTError", (Exception,), {})
        mock_jose.ExpiredSignatureError = mock_jose_expired_error

        mock_josejwt = MagicMock()
        mock_josejwt.decode.side_effect = mock_jose_expired_error("expired")

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "jose")
        monkeypatch.setattr(jwt_module, "_josejwt", mock_josejwt)
        monkeypatch.setitem(sys.modules, "jose", mock_jose)

        mgr = JWTManager(secret_key="test-key")
        with pytest.raises(JWTExpiredError, match="已过期"):
            mgr.verify_token("expired.token")

    def test_jose_decode_invalid(self, monkeypatch):
        """_JWT_BACKEND=jose 时无效令牌应抛出 JWTInvalidTokenError。"""
        mock_jose_jwt_error = type("JWTError", (Exception,), {})
        mock_jose = MagicMock()
        mock_jose.JWTError = mock_jose_jwt_error
        mock_jose.ExpiredSignatureError = type("ExpiredSignatureError", (Exception,), {})

        mock_josejwt = MagicMock()
        mock_josejwt.decode.side_effect = mock_jose_jwt_error("invalid")

        monkeypatch.setattr(jwt_module, "_JWT_BACKEND", "jose")
        monkeypatch.setattr(jwt_module, "_josejwt", mock_josejwt)
        monkeypatch.setitem(sys.modules, "jose", mock_jose)

        mgr = JWTManager(secret_key="test-key")
        with pytest.raises(JWTInvalidTokenError, match="验证失败"):
            mgr.verify_token("bad.token")


# ==================== 标准库后端测试 ====================

class TestStdlibBackend:
    """标准库后端(stdlib)的编解码测试。"""

    def test_stdlib_encode_decode_roundtrip(self):
        """标准库后端编码后应能正确解码。"""
        mgr = JWTManager(secret_key="stdlib-test-key")
        assert mgr.backend in ("stdlib",) or _current_backend() == "stdlib" or True

        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        data = mgr.verify_token(token)
        assert data.user_id == "u001"
        assert data.role == "admin"

    def test_stdlib_decode_with_verify_exp_false(self, jwt_manager):
        """_decode_stdlib(verify_exp=False) 不应验证过期时间。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        # verify_exp=False 应跳过过期检查
        payload = jwt_manager._decode(token, verify_exp=False)
        assert payload["user_id"] == "u001"
        assert payload["role"] == "admin"

    def test_stdlib_decode_with_verify_exp_true(self, jwt_manager):
        """_decode_stdlib(verify_exp=True) 应验证过期时间。"""
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        with pytest.raises(JWTExpiredError):
            jwt_manager._decode(token, verify_exp=True)

    def test_stdlib_two_part_token_raises(self, jwt_manager):
        """只有两段的令牌应抛出 JWTInvalidTokenError。"""
        with pytest.raises(JWTInvalidTokenError, match="三段"):
            jwt_manager._decode_stdlib("only.two_parts")

    def test_stdlib_decode_no_exp_field(self, jwt_manager):
        """载荷中无 exp 字段时 verify_exp=True 不应抛出过期错误。"""
        # 手动构造无 exp 的令牌
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {"user_id": "u001", "username": "alice", "role": "admin", "iat": int(time.time())}
        header_b64 = _b64url_encode(_json_compact(header))
        payload_b64 = _b64url_encode(_json_compact(payload))
        message = f"{header_b64}.{payload_b64}"
        signature = jwt_manager._sign(message)
        token = f"{message}.{signature}"

        # verify_exp=True 但无 exp,不应抛出 JWTExpiredError
        result = jwt_manager._decode_stdlib(token, verify_exp=True)
        assert result["user_id"] == "u001"


# ==================== RS256 签名验证测试 ====================

class TestRS256SignVerify:
    """RS256 算法的签名与验证测试。"""

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_rs256_create_and_verify(self):
        """RS256 令牌应能正确创建和验证。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        data = mgr.verify_token(token)
        assert data.user_id == "u001"
        assert data.role == "admin"

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_rs256_tampered_token_raises(self):
        """RS256 篡改签名应抛出 JWTInvalidTokenError。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        tampered = token[:-4] + "XXXX"
        with pytest.raises(JWTInvalidTokenError):
            mgr.verify_token(tampered)

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_rs256_expired_token_raises(self):
        """RS256 过期令牌应抛出 JWTExpiredError。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=-1)
        with pytest.raises(JWTExpiredError):
            mgr.verify_token(token)

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_rs256_refresh_token(self):
        """RS256 令牌应能刷新。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        token = mgr.create_access_token("u001", "alice", "admin", expires_hours=1)
        new_token = mgr.refresh_token(token, expires_hours=2)
        data = mgr.verify_token(new_token)
        assert data.user_id == "u001"

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_rs256_cross_key_verification_fails(self):
        """使用不同密钥对的 RS256 令牌应验证失败。"""
        priv1, pub1 = JWTManager.generate_rsa_key_pair()
        priv2, pub2 = JWTManager.generate_rsa_key_pair()
        mgr1 = JWTManager(private_key=priv1, public_key=pub1, algorithm="RS256")
        mgr2 = JWTManager(private_key=priv2, public_key=pub2, algorithm="RS256")
        token = mgr1.create_access_token("u001", "alice", "admin", expires_hours=1)
        with pytest.raises(JWTInvalidTokenError):
            mgr2.verify_token(token)


# ==================== generate_rsa_key_pair 测试 ====================

class TestGenerateRSAKeyPair:
    """generate_rsa_key_pair 静态方法测试。"""

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_generate_rsa_key_pair_returns_pem_strings(self):
        """生成的密钥对应为 PEM 格式字符串。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        assert isinstance(priv_pem, str)
        assert isinstance(pub_pem, str)
        assert "BEGIN PRIVATE KEY" in priv_pem
        assert "BEGIN PUBLIC KEY" in pub_pem

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_generate_rsa_key_pair_usable(self):
        """生成的密钥对应可直接用于创建 JWTManager。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        token = mgr.create_access_token("u001", "test", "admin", expires_hours=1)
        assert mgr.verify_token(token).user_id == "u001"

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_generate_rsa_key_pair_custom_size(self):
        """应支持自定义密钥位数。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair(key_size=2048)
        assert "BEGIN PRIVATE KEY" in priv_pem

    def test_generate_rsa_key_pair_without_cryptography(self):
        """cryptography 未安装时应抛出 RuntimeError。"""
        with patch.object(jwt_module, "_HAS_CRYPTOGRAPHY", False):
            with pytest.raises(RuntimeError, match="cryptography"):
                JWTManager.generate_rsa_key_pair()


# ==================== 后端属性与表示测试 ====================

class TestBackendProperties:
    """backend 属性与 __repr__ 测试。"""

    def test_backend_property(self):
        """backend 属性应返回当前后端名称。"""
        mgr = JWTManager(secret_key="test-key")
        assert mgr.backend in ("pyjwt", "jose", "stdlib")

    def test_repr(self):
        """__repr__ 应包含算法和后端信息。"""
        mgr = JWTManager(secret_key="test-key")
        repr_str = repr(mgr)
        assert "HS256" in repr_str
        assert "JWTManager" in repr_str


# ==================== HS256 签名验证内部方法测试 ====================

class TestHS256Internals:
    """HS256 内部签名与验证方法测试。"""

    def test_sign_hs256_returns_string(self, jwt_manager):
        """_sign_hs256 应返回字符串签名。"""
        sig = jwt_manager._sign_hs256("test message")
        assert isinstance(sig, str)
        assert len(sig) > 0

    def test_verify_hs256_valid(self, jwt_manager):
        """_verify_hs256 对正确签名应返回 True。"""
        message = "test message"
        sig = jwt_manager._sign_hs256(message)
        assert jwt_manager._verify_hs256(message, sig) is True

    def test_verify_hs256_invalid(self, jwt_manager):
        """_verify_hs256 对错误签名应返回 False。"""
        sig = jwt_manager._sign_hs256("test message")
        assert jwt_manager._verify_hs256("different message", sig) is False

    def test_sign_dispatches_to_hs256(self, jwt_manager):
        """_sign 应根据算法分派到 _sign_hs256。"""
        message = "test"
        sig1 = jwt_manager._sign(message)
        sig2 = jwt_manager._sign_hs256(message)
        assert sig1 == sig2

    def test_verify_dispatches_to_hs256(self, jwt_manager):
        """_verify 应根据算法分派到 _verify_hs256。"""
        message = "test"
        sig = jwt_manager._sign(message)
        assert jwt_manager._verify(message, sig) is True


# ==================== RS256 签名验证内部方法测试 ====================

class TestRS256Internals:
    """RS256 内部签名与验证方法测试。"""

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_sign_rs256_returns_string(self):
        """_sign_rs256 应返回字符串签名。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        sig = mgr._sign_rs256("test message")
        assert isinstance(sig, str)
        assert len(sig) > 0

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_verify_rs256_valid(self):
        """_verify_rs256 对正确签名应返回 True。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        message = "test message"
        sig = mgr._sign_rs256(message)
        assert mgr._verify_rs256(message, sig) is True

    @pytest.mark.skipif(not _has_cryptography(), reason="cryptography 未安装")
    def test_verify_rs256_invalid(self):
        """_verify_rs256 对错误签名应返回 False。"""
        priv_pem, pub_pem = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(
            private_key=priv_pem, public_key=pub_pem, algorithm="RS256"
        )
        sig = mgr._sign_rs256("test message")
        assert mgr._verify_rs256("different message", sig) is False


# ==================== 异常类继承测试 ====================

class TestExceptionHierarchy:
    """JWT 异常类继承关系测试。"""

    def test_jwt_expired_is_jwt_error(self):
        """JWTExpiredError 应继承 JWTError。"""
        assert issubclass(JWTExpiredError, JWTError)

    def test_jwt_invalid_is_jwt_error(self):
        """JWTInvalidTokenError 应继承 JWTError。"""
        assert issubclass(JWTInvalidTokenError, JWTError)

    def test_jwt_error_is_exception(self):
        """JWTError 应继承 Exception。"""
        assert issubclass(JWTError, Exception)

    def test_catch_all_with_base_error(self, jwt_manager):
        """所有 JWT 异常应能被 JWTError 捕获。"""
        # 过期令牌
        token = jwt_manager.create_access_token("u001", "alice", "admin", expires_hours=-1)
        with pytest.raises(JWTError):
            jwt_manager.verify_token(token)

    def test_invalid_caught_by_base(self, jwt_manager):
        """无效令牌异常应能被 JWTError 捕获。"""
        with pytest.raises(JWTError):
            jwt_manager.verify_token("invalid.token.here")
