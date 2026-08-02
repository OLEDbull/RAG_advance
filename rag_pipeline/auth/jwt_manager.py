# -*- coding: utf-8 -*-
"""
JWT 令牌管理
============
提供 JSON Web Token 的创建、验证与刷新功能。

后端策略（按优先级）：
1. PyJWT（如果已安装）—— 行业标准实现
2. python-jose（如果已安装）—— 另一主流库
3. 标准库自行实现 —— HMAC-SHA256（HS256）+ RSA-SHA256（RS256，需 cryptography）

签名算法：
- HS256（默认）：对称加密，使用共享密钥，适合单机/内部服务
- RS256（可选）：非对称加密，使用 RSA 密钥对，适合分布式/微服务架构

安全设计：
- 密钥从环境变量 RAG_JWT_SECRET 读取，不硬编码
- 未设置密钥时生成随机密钥并打印安全警告
- 令牌包含过期时间（exp）和签发时间（iat）
- 刷新令牌时验证签名但不强制检查过期（允许宽限期）
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import warnings
from typing import Any, Dict, Optional, Tuple, Union

from .models import TokenData

# ==================== 后端检测 ====================

# 尝试导入 PyJWT
try:
    import jwt as _pyjwt

    _JWT_BACKEND = "pyjwt"
except ImportError:
    _pyjwt = None
    # 尝试导入 python-jose
    try:
        from jose import jwt as _josejwt

        _JWT_BACKEND = "jose"
    except ImportError:
        _josejwt = None
        _JWT_BACKEND = "stdlib"

# 尝试导入 cryptography（用于 RS256）
try:
    from cryptography.hazmat.primitives import hashes as _crypto_hashes
    from cryptography.hazmat.primitives import serialization as _crypto_serial
    from cryptography.hazmat.primitives.asymmetric import padding as _crypto_padding
    from cryptography.hazmat.primitives.asymmetric import rsa as _crypto_rsa

    _HAS_CRYPTOGRAPHY = True
except ImportError:
    _HAS_CRYPTOGRAPHY = False


# ==================== 标准库 JWT 工具函数 ====================


def _b64url_encode(data: bytes) -> str:
    """
    Base64url 编码（无填充，符合 JWT 规范 RFC 7515）。

    Args:
        data: 原始字节数据

    Returns:
        Base64url 编码字符串（不含 '=' 填充）
    """
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    """
    Base64url 解码（自动补充填充）。

    Args:
        data: Base64url 编码字符串

    Returns:
        原始字节数据

    Raises:
        ValueError: 解码失败
    """
    # 补齐 Base64 填充
    padding_needed = 4 - len(data) % 4
    if padding_needed != 4:
        data += "=" * padding_needed
    try:
        return base64.urlsafe_b64decode(data.encode("ascii"))
    except Exception as e:
        raise ValueError(f"Base64url 解码失败: {e}")


def _json_compact(obj: Dict[str, Any]) -> bytes:
    """将字典序列化为紧凑 JSON 字节串（无多余空格）。"""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ==================== JWT 异常 ====================


class JWTError(Exception):
    """JWT 基础异常。"""


class JWTExpiredError(JWTError):
    """JWT 已过期。"""


class JWTInvalidTokenError(JWTError):
    """JWT 无效（格式错误或签名不匹配）。"""


# ==================== JWTManager ====================


class JWTManager:
    """
    JWT 令牌管理器。

    支持 HS256（默认）和 RS256（需提供密钥对）两种签名算法。
    自动选择最佳可用后端：PyJWT > python-jose > 标准库实现。

    Args:
        secret_key: HS256 共享密钥。None 时从环境变量 RAG_JWT_SECRET 读取，
                    仍未找到则生成随机密钥（并打印警告）。
        private_key: RS256 私钥（PEM 字符串或 cryptography 密钥对象）。
        public_key: RS256 公钥（PEM 字符串或 cryptography 密钥对象）。
        algorithm: 签名算法，"HS256"（默认）或 "RS256"。

    Examples:
        # HS256（最简用法）
        mgr = JWTManager()
        token = mgr.create_access_token("u001", "alice", "admin")
        data = mgr.verify_token(token)

        # RS256（分布式场景）
        priv, pub = JWTManager.generate_rsa_key_pair()
        mgr = JWTManager(private_key=priv, public_key=pub, algorithm="RS256")
    """

    #: 刷新令牌时允许的最大过期宽限期（秒），默认 7 天
    REFRESH_GRACE_PERIOD: int = 7 * 24 * 3600

    def __init__(
        self,
        secret_key: Optional[str] = None,
        private_key: Optional[Union[str, bytes]] = None,
        public_key: Optional[Union[str, bytes]] = None,
        algorithm: str = "HS256",
    ) -> None:
        self.algorithm = algorithm

        # ---------- 算法与密钥初始化 ----------
        if algorithm == "HS256":
            self._init_hs256(secret_key)
        elif algorithm == "RS256":
            self._init_rs256(private_key, public_key)
        else:
            raise ValueError(
                f"不支持的签名算法: {algorithm}，仅支持 'HS256' 和 'RS256'"
            )

    # ==================== 初始化方法 ====================

    def _init_hs256(self, secret_key: Optional[str]) -> None:
        """初始化 HS256 模式。

        安全策略:
        - 优先使用传入的密钥,其次从 RAG_JWT_SECRET 环境变量读取
        - 生产环境(RAG_ENV=production)未设置密钥时抛出异常,拒绝启动
        - 非生产环境未设置密钥时生成随机密钥并发出警告
        """
        # 优先使用传入的密钥，其次从环境变量读取
        if secret_key:
            self._secret_key = secret_key
        else:
            env_key = os.environ.get("RAG_JWT_SECRET")
            if env_key:
                self._secret_key = env_key
            else:
                # 检查是否为生产环境
                is_production = os.environ.get(
                    "RAG_ENV", ""
                ).lower() in ("production", "prod")
                if is_production:
                    raise RuntimeError(
                        "[安全错误] 生产环境(RAG_ENV=production)必须设置 RAG_JWT_SECRET 环境变量。\n"
                        "  生成方法: python -c \"import secrets; print(secrets.token_hex(32))\""
                    )
                # 非生产环境:生成随机密钥并发出安全警告
                self._secret_key = secrets.token_hex(32)
                self._warn_random_secret()

        self._private_key = None
        self._public_key = None

    def _init_rs256(
        self,
        private_key: Optional[Union[str, bytes]],
        public_key: Optional[Union[str, bytes]],
    ) -> None:
        """初始化 RS256 模式。"""
        if not _HAS_CRYPTOGRAPHY:
            raise RuntimeError(
                "RS256 算法需要 cryptography 库，但未安装。"
                "请执行 pip install cryptography，或使用 HS256 算法。"
            )

        if private_key is None or public_key is None:
            raise ValueError("RS256 算法需要同时提供 private_key 和 public_key")

        # 加载密钥（支持 PEM 字符串和 cryptography 密钥对象）
        self._private_key = self._load_private_key(private_key)
        self._public_key = self._load_public_key(public_key)
        self._secret_key = None

    @staticmethod
    def _warn_random_secret() -> None:
        """打印随机密钥安全警告。"""
        msg = (
            "[安全警告] RAG_JWT_SECRET 环境变量未设置，已生成临时随机密钥。\n"
            "  - 生产环境必须设置 RAG_JWT_SECRET 环境变量，否则：\n"
            "    1. 每次重启服务后旧令牌全部失效\n"
            "    2. 多实例部署时令牌不互通\n"
            "  - 建议生成方式: python -c \"import secrets; print(secrets.token_hex(32))\""
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        print(msg)

    @staticmethod
    def _load_private_key(
        key: Union[str, bytes, Any]
    ) -> Any:
        """
        加载 RSA 私钥。

        支持 PEM 格式字符串/字节，或 cryptography RSAPrivateKey 对象。
        """
        if hasattr(key, "sign"):
            # 已经是 cryptography 密钥对象
            return key
        if isinstance(key, str):
            key = key.encode("utf-8")
        return _crypto_serial.load_pem_private_key(key, password=None)

    @staticmethod
    def _load_public_key(
        key: Union[str, bytes, Any]
    ) -> Any:
        """
        加载 RSA 公钥。

        支持 PEM 格式字符串/字节，或 cryptography RSAPublicKey 对象。
        """
        if hasattr(key, "verify"):
            return key
        if isinstance(key, str):
            key = key.encode("utf-8")
        return _crypto_serial.load_pem_public_key(key)

    # ==================== 签名与验签（标准库后端） ====================

    def _sign_hs256(self, message: str) -> str:
        """HS256 签名：HMAC-SHA256。"""
        signature = hmac.new(
            self._secret_key.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return _b64url_encode(signature)

    def _verify_hs256(self, message: str, signature: str) -> bool:
        """HS256 验签（使用恒定时间比较防时序攻击）。"""
        expected = self._sign_hs256(message)
        return hmac.compare_digest(expected, signature)

    def _sign_rs256(self, message: str) -> str:
        """RS256 签名：RSA + PKCS1v15 + SHA256。"""
        signature = self._private_key.sign(
            message.encode("utf-8"),
            _crypto_padding.PKCS1v15(),
            _crypto_hashes.SHA256(),
        )
        return _b64url_encode(signature)

    def _verify_rs256(self, message: str, signature: str) -> bool:
        """RS256 验签。"""
        try:
            sig_bytes = _b64url_decode(signature)
            self._public_key.verify(
                sig_bytes,
                message.encode("utf-8"),
                _crypto_padding.PKCS1v15(),
                _crypto_hashes.SHA256(),
            )
            return True
        except Exception:
            return False

    def _sign(self, message: str) -> str:
        """根据当前算法签名。"""
        if self.algorithm == "HS256":
            return self._sign_hs256(message)
        return self._sign_rs256(message)

    def _verify(self, message: str, signature: str) -> bool:
        """根据当前算法验签。"""
        if self.algorithm == "HS256":
            return self._verify_hs256(message, signature)
        return self._verify_rs256(message, signature)

    # ==================== 标准库 JWT 编解码 ====================

    def _encode_stdlib(self, payload: Dict[str, Any]) -> str:
        """标准库 JWT 编码。"""
        header = {"alg": self.algorithm, "typ": "JWT"}
        header_b64 = _b64url_encode(_json_compact(header))
        payload_b64 = _b64url_encode(_json_compact(payload))
        message = f"{header_b64}.{payload_b64}"
        signature = self._sign(message)
        return f"{message}.{signature}"

    def _decode_stdlib(
        self, token: str, verify_exp: bool = True
    ) -> Dict[str, Any]:
        """
        标准库 JWT 解码与验证。

        Args:
            token: JWT 字符串
            verify_exp: 是否验证过期时间（刷新令牌时可设为 False）

        Returns:
            解码后的载荷字典

        Raises:
            JWTInvalidTokenError: 令牌格式错误或签名无效
            JWTExpiredError: 令牌已过期
        """
        parts = token.split(".")
        if len(parts) != 3:
            raise JWTInvalidTokenError("无效的 JWT 格式：应为 header.payload.signature 三段")

        header_b64, payload_b64, signature = parts

        # 验证签名
        message = f"{header_b64}.{payload_b64}"
        if not self._verify(message, signature):
            raise JWTInvalidTokenError("JWT 签名验证失败")

        # 解析载荷
        try:
            payload = json.loads(_b64url_decode(payload_b64))
        except Exception as e:
            raise JWTInvalidTokenError(f"JWT 载荷解析失败: {e}")

        # 验证过期时间
        if verify_exp:
            exp = payload.get("exp", 0)
            if exp and time.time() > exp:
                raise JWTExpiredError("JWT 已过期")

        return payload

    # ==================== 获取签名/验证密钥（PyJWT/jose 后端） ====================

    def _get_signing_key(self) -> Union[str, bytes]:
        """获取签名密钥（PyJWT/jose 后端使用）。"""
        if self.algorithm == "HS256":
            return self._secret_key
        # RS256：PyJWT/jose 接受 PEM 字符串或密钥对象
        return self._private_key

    def _get_verify_key(self) -> Union[str, bytes]:
        """获取验证密钥（PyJWT/jose 后端使用）。"""
        if self.algorithm == "HS256":
            return self._secret_key
        return self._public_key

    # ==================== 公开方法 ====================

    def create_access_token(
        self,
        user_id: str,
        username: str,
        role: str,
        expires_hours: float = 24.0,
    ) -> str:
        """
        创建访问令牌（JWT）。

        Args:
            user_id: 用户 ID
            username: 用户名
            role: 用户角色（admin/user/viewer）
            expires_hours: 过期时间（小时），默认 24 小时

        Returns:
            JWT 字符串

        Examples:
            token = mgr.create_access_token("u001", "alice", "admin", expires_hours=12)
        """
        now = int(time.time())
        payload = {
            "user_id": user_id,
            "username": username,
            "role": role,
            "iat": now,
            "exp": now + int(expires_hours * 3600),
        }

        if _JWT_BACKEND == "pyjwt":
            return _pyjwt.encode(
                payload, self._get_signing_key(), algorithm=self.algorithm
            )
        elif _JWT_BACKEND == "jose":
            return _josejwt.encode(
                payload, self._get_signing_key(), algorithm=self.algorithm
            )
        else:
            return self._encode_stdlib(payload)

    def verify_token(self, token: str) -> TokenData:
        """
        验证访问令牌。

        验证签名和过期时间，返回令牌载荷数据。

        Args:
            token: JWT 字符串

        Returns:
            TokenData 对象

        Raises:
            JWTExpiredError: 令牌已过期
            JWTInvalidTokenError: 令牌无效（签名错误或格式错误）

        Examples:
            data = mgr.verify_token(token)
            print(data.user_id, data.role)
        """
        payload = self._decode(token, verify_exp=True)
        return TokenData(
            user_id=payload["user_id"],
            username=payload["username"],
            role=payload["role"],
            exp=payload.get("exp", 0),
            iat=payload.get("iat", 0),
        )

    def refresh_token(self, token: str, expires_hours: float = 24.0) -> str:
        """
        刷新令牌。

        验证令牌签名（允许已过期，但不超过刷新宽限期），
        然后签发新的令牌。

        Args:
            token: 旧 JWT 字符串（可以已过期）
            expires_hours: 新令牌的过期时间（小时）

        Returns:
            新的 JWT 字符串

        Raises:
            JWTInvalidTokenError: 令牌签名无效
            JWTExpiredError: 令牌已超过刷新宽限期

        Examples:
            new_token = mgr.refresh_token(old_token)
        """
        # 解码（不验证过期时间）
        payload = self._decode(token, verify_exp=False)

        # 检查刷新宽限期
        exp = payload.get("exp", 0)
        if exp:
            elapsed = time.time() - exp
            if elapsed > self.REFRESH_GRACE_PERIOD:
                raise JWTExpiredError(
                    f"JWT 已过期超过刷新宽限期（{self.REFRESH_GRACE_PERIOD // 3600} 小时），"
                    "请重新登录"
                )

        # 签发新令牌
        return self.create_access_token(
            user_id=payload["user_id"],
            username=payload["username"],
            role=payload["role"],
            expires_hours=expires_hours,
        )

    def _decode(self, token: str, verify_exp: bool = True) -> Dict[str, Any]:
        """
        内部解码方法，统一处理不同后端。

        Args:
            token: JWT 字符串
            verify_exp: 是否验证过期时间

        Returns:
            载荷字典
        """
        if _JWT_BACKEND == "pyjwt":
            options = {"verify_exp": verify_exp}
            try:
                return _pyjwt.decode(
                    token,
                    self._get_verify_key(),
                    algorithms=[self.algorithm],
                    options=options,
                )
            except _pyjwt.ExpiredSignatureError:
                raise JWTExpiredError("JWT 已过期")
            except _pyjwt.InvalidTokenError as e:
                raise JWTInvalidTokenError(f"JWT 验证失败: {e}")

        elif _JWT_BACKEND == "jose":
            from jose import JWTError as _JoseJWTError
            from jose import ExpiredSignatureError as _JoseExpiredError

            options = {"verify_exp": verify_exp}
            try:
                return _josejwt.decode(
                    token,
                    self._get_verify_key(),
                    algorithms=[self.algorithm],
                    options=options,
                )
            except _JoseExpiredError:
                raise JWTExpiredError("JWT 已过期")
            except _JoseJWTError as e:
                raise JWTInvalidTokenError(f"JWT 验证失败: {e}")

        else:
            return self._decode_stdlib(token, verify_exp=verify_exp)

    # ==================== 工具方法 ====================

    @staticmethod
    def generate_rsa_key_pair(
        key_size: int = 2048,
    ) -> Tuple[str, str]:
        """
        生成 RSA 密钥对（PEM 格式）。

        用于 RS256 签名算法。生成的私钥用于签发令牌，
        公钥可分发给验证方。

        Args:
            key_size: 密钥位数，默认 2048（推荐最小值）

        Returns:
            (private_pem, public_pem) 元组，均为字符串

        Examples:
            priv, pub = JWTManager.generate_rsa_key_pair()
            mgr = JWTManager(private_key=priv, public_key=pub, algorithm="RS256")
        """
        if not _HAS_CRYPTOGRAPHY:
            raise RuntimeError(
                "生成 RSA 密钥对需要 cryptography 库，但未安装。"
                "请执行 pip install cryptography"
            )

        private_key = _crypto_rsa.generate_private_key(
            public_exponent=65537,
            key_size=key_size,
        )
        public_key = private_key.public_key()

        private_pem = private_key.private_bytes(
            encoding=_crypto_serial.Encoding.PEM,
            format=_crypto_serial.PrivateFormat.PKCS8,
            encryption_algorithm=_crypto_serial.NoEncryption(),
        ).decode("utf-8")

        public_pem = public_key.public_bytes(
            encoding=_crypto_serial.Encoding.PEM,
            format=_crypto_serial.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")

        return private_pem, public_pem

    @property
    def backend(self) -> str:
        """当前使用的 JWT 后端名称。"""
        return _JWT_BACKEND

    def __repr__(self) -> str:
        return (
            f"JWTManager(algorithm={self.algorithm!r}, "
            f"backend={_JWT_BACKEND!r})"
        )


# ==================== 模块自测 ====================

if __name__ == "__main__":
    print("=== JWT 管理器自测 ===")
    print(f"JWT 后端: {_JWT_BACKEND}")
    print(f"cryptography 可用: {_HAS_CRYPTOGRAPHY}")

    # ---------- HS256 测试 ----------
    print("\n--- HS256 测试 ---")
    mgr = JWTManager(secret_key="test_secret_key_for_testing_only")
    print(f"管理器: {mgr}")

    # 创建令牌
    token = mgr.create_access_token("u001", "testuser", "admin", expires_hours=1)
    print(f"令牌: {token[:60]}...")

    # 验证令牌
    data = mgr.verify_token(token)
    print(f"验证结果: user_id={data.user_id}, role={data.role}")

    # 刷新令牌
    new_token = mgr.refresh_token(token, expires_hours=2)
    print(f"刷新令牌: {new_token[:60]}...")
    new_data = mgr.verify_token(new_token)
    print(f"新令牌验证: user_id={new_data.user_id}, exp 延后={new_data.exp > data.exp}")

    # 过期令牌测试
    expired_token = mgr.create_access_token("u002", "expired", "user", expires_hours=-1)
    try:
        mgr.verify_token(expired_token)
        print("过期测试: 未抛出异常（错误！）")
    except JWTExpiredError:
        print("过期测试: 正确抛出 JWTExpiredError")

    # 刷新过期令牌
    refreshed = mgr.refresh_token(expired_token)
    print(f"刷新过期令牌: 成功")

    # 无效签名测试
    try:
        mgr.verify_token(token + "x")
        print("签名测试: 未抛出异常（错误！）")
    except JWTInvalidTokenError:
        print("签名测试: 正确抛出 JWTInvalidTokenError")

    # ---------- RS256 测试（如果 cryptography 可用） ----------
    if _HAS_CRYPTOGRAPHY:
        print("\n--- RS256 测试 ---")
        priv, pub = JWTManager.generate_rsa_key_pair()
        print(f"私钥前 50 字符: {priv[:50]}...")
        print(f"公钥前 50 字符: {pub[:50]}...")

        mgr_rs = JWTManager(private_key=priv, public_key=pub, algorithm="RS256")
        print(f"管理器: {mgr_rs}")

        rs_token = mgr_rs.create_access_token("u003", "rs256user", "viewer", expires_hours=1)
        print(f"RS256 令牌: {rs_token[:60]}...")

        rs_data = mgr_rs.verify_token(rs_token)
        print(f"验证结果: user_id={rs_data.user_id}, role={rs_data.role}")

    print("\n=== 自测完成 ===")
