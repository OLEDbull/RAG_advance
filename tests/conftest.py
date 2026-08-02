# -*- coding: utf-8 -*-
"""
pytest 全局固件
===============
为所有测试提供共享的 fixture 与路径配置。

位于 tests/ 根目录,pytest 自动发现并应用。
"""

import os
import sys
import tempfile
import pytest

# 确保项目根目录在 Python 路径中,使 `from rag_pipeline.xxx import` 可用
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 指向测试专用配置,与生产 config.yaml 完全隔离
# 测试始终使用 mock/local 模式,不受生产配置影响
_TEST_CONFIG = os.path.join(os.path.dirname(__file__), "test_config.yaml")
os.environ["RAG_CONFIG_PATH"] = _TEST_CONFIG

# 测试环境标记(非生产,允许 JWT 自动生成临时密钥)
os.environ.setdefault("RAG_ENV", "test")

# 测试默认关闭认证(避免 _auth_enabled 在 import 时被设为 True)
os.environ.setdefault("RAG_AUTH_ENABLED", "false")

# 示例文档路径(项目根目录下的 data/sample_doc.md)
SAMPLE_DOC_PATH = os.path.join(_PROJECT_ROOT, "data", "sample_doc.md")


@pytest.fixture(scope="session")
def project_root():
    """返回项目根目录路径。"""
    return _PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_doc_path():
    """返回示例文档路径,文件不存在则跳过测试。"""
    if not os.path.exists(SAMPLE_DOC_PATH):
        pytest.skip(f"示例文档不存在: {SAMPLE_DOC_PATH}")
    return SAMPLE_DOC_PATH


@pytest.fixture(scope="session", autouse=True)
def setup_logging():
    """全局日志初始化(会话级,仅一次)。"""
    from rag_pipeline.config import setup_logging
    setup_logging("WARNING")


@pytest.fixture(scope="session", autouse=True)
def clean_database():
    """
    测试会话开始前清理持久化数据库,确保测试隔离。

    DatabaseManager 是单例模式,且数据库文件跨会话持久化。
    若不清理,前次测试运行入库的文档会通过 _load_persisted_state()
    被加载,导致 ingest_text() 去重返回 0 等测试污染问题。
    """
    try:
        from rag_pipeline.storage import DatabaseManager
        DatabaseManager.reset_instance()

        from rag_pipeline.config import get_settings
        settings = get_settings()
        db_path = settings.db_path

        # 删除数据库文件及 WAL/SHM 附属文件
        for suffix in ("", "-wal", "-shm"):
            path = db_path + suffix
            if os.path.exists(path):
                os.remove(path)
    except Exception:
        pass
    yield


# ==================== 工厂型 Fixture ====================

@pytest.fixture
def make_chunk():
    """Chunk 工厂:灵活构造测试用切片。"""
    from rag_pipeline.core import Chunk

    def _make(
        content: str = "测试切片内容",
        chunk_id: str = "",
        chunk_index: int = 0,
        token_count: int = 0,
        structure_type: str = "paragraph",
        metadata: dict = None,
    ) -> Chunk:
        return Chunk(
            content=content,
            chunk_id=chunk_id or f"chunk_{chunk_index}",
            chunk_index=chunk_index,
            token_count=token_count or len(content),
            structure_type=structure_type,
            metadata=metadata or {},
        )
    return _make


@pytest.fixture
def sample_chunks(make_chunk):
    """标准测试切片列表(5 个)。"""
    return [
        make_chunk(
            content=f"这是第 {i} 个测试切片,包含一些中文和 English 内容。",
            chunk_id=f"test_chunk_{i}",
            chunk_index=i,
        )
        for i in range(5)
    ]


@pytest.fixture
def make_query():
    """Query 工厂:灵活构造测试用查询。"""
    from rag_pipeline.core import Query

    def _make(
        text: str = "测试查询",
        query_id: str = "",
        rewritten: str = "",
    ) -> Query:
        return Query(
            text=text,
            query_id=query_id,
            rewritten=rewritten,
        )
    return _make


# ==================== 数据库隔离 Fixture ====================

@pytest.fixture
def tmp_db_path(tmp_path):
    """临时 SQLite 数据库路径(每个测试独立,自动清理)。"""
    return str(tmp_path / "test.db")


# ==================== 认证模块 Fixture ====================

@pytest.fixture
def auth_env(monkeypatch):
    """认证测试环境:设置必要的环境变量。"""
    monkeypatch.setenv("RAG_AUTH_ENABLED", "true")
    monkeypatch.setenv("RAG_JWT_SECRET", "test-jwt-secret-for-testing-only")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "test-admin-password")
    monkeypatch.setenv("RAG_ENV", "test")
    return {
        "jwt_secret": "test-jwt-secret-for-testing-only",
        "admin_password": "test-admin-password",
    }


@pytest.fixture
def api_key_manager(tmp_db_path):
    """内存模式 API Key 管理器(测试隔离,不影响生产数据)。"""
    from rag_pipeline.auth.api_key_manager import APIKeyManager
    return APIKeyManager(db_path=":memory:")


@pytest.fixture
def jwt_manager(auth_env):
    """JWT 管理器(使用测试密钥)。"""
    from rag_pipeline.auth.jwt_manager import JWTManager
    return JWTManager(secret_key=auth_env["jwt_secret"])


# ==================== Web API 测试 Fixture ====================

@pytest.fixture
def test_client(monkeypatch, tmp_path):
    """
    FastAPI TestClient(认证关闭,使用 mock 模式)。

    使用 httpx.Client 包装 FastAPI app,支持直接调用 API 端点。
    """
    # 确保使用测试配置
    monkeypatch.setenv("RAG_AUTH_ENABLED", "false")
    monkeypatch.setenv("RAG_ENV", "test")

    # 重置全局状态
    from rag_pipeline.config import reset_settings
    reset_settings()

    # 直接 patch _auth_enabled(它在 import 时已根据环境变量确定,后续修改环境变量不会影响它)
    import web.app as web_app
    monkeypatch.setattr(web_app, "_auth_enabled", False)
    monkeypatch.setattr(web_app, "_jwt_manager", None)
    monkeypatch.setattr(web_app, "_api_key_manager", None)

    # 延迟导入,避免在模块加载时初始化
    from web.app import app
    try:
        from fastapi.testclient import TestClient
        return TestClient(app)
    except ImportError:
        pytest.skip("httpx 未安装,跳过 Web API 测试")


@pytest.fixture
def authed_client(monkeypatch, tmp_path):
    """
    带认证的 FastAPI TestClient。

    返回 (client, jwt_token) 元组,token 可用于 Authorization 头。
    注意: 由于中间件在 lifespan 中注册且无法移除,此固件通过 patch
    _require_perm 来模拟认证环境。如需完整中间件测试,请单独运行。
    """
    monkeypatch.setenv("RAG_AUTH_ENABLED", "true")
    monkeypatch.setenv("RAG_JWT_SECRET", "test-jwt-secret-for-testing-only")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "test-admin-password")
    monkeypatch.setenv("RAG_ENV", "test")

    from rag_pipeline.config import reset_settings
    reset_settings()

    import web.app as web_app
    # Patch _auth_enabled 为 True,使 _require_perm 生效
    monkeypatch.setattr(web_app, "_auth_enabled", True)

    # 创建 JWT 管理器并设置到模块
    from rag_pipeline.auth.jwt_manager import JWTManager
    jwt_mgr = JWTManager(secret_key="test-jwt-secret-for-testing-only")
    monkeypatch.setattr(web_app, "_jwt_manager", jwt_mgr)

    # 创建 API Key 管理器
    from rag_pipeline.auth.api_key_manager import APIKeyManager
    api_key_mgr = APIKeyManager(db_path=":memory:")
    monkeypatch.setattr(web_app, "_api_key_manager", api_key_mgr)

    # Patch _require_perm: 直接根据 Authorization 头验证 JWT
    original_require_perm = web_app._require_perm

    def _patched_require_perm(request, permission):
        """测试用权限检查:从 Authorization 头提取 JWT 并验证。"""
        from rag_pipeline.auth.models import RBAC_MATRIX
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            try:
                token_data = jwt_mgr.verify_token(token)
                # 检查权限
                allowed = RBAC_MATRIX.get(token_data.role, set())
                if permission not in allowed:
                    from fastapi import HTTPException
                    raise HTTPException(status_code=403, detail=f"权限不足:需要 '{permission}' 权限")
                return
            except HTTPException:
                raise
            except Exception:
                pass
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="未认证")

    monkeypatch.setattr(web_app, "_require_perm", _patched_require_perm)

    from web.app import app
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        pytest.skip("httpx 未安装,跳过 Web API 测试")

    client = TestClient(app)

    # 生成 JWT token(直接通过 JWT 管理器,不通过 /api/auth/token 端点)
    token = jwt_mgr.create_access_token(
        user_id="admin",
        username="admin",
        role="admin",
        expires_hours=24,
    )

    return client, token


# ==================== 清理 Fixture ====================

@pytest.fixture(autouse=True)
def cleanup_pipeline_state():
    """每个测试后重置流水线全局状态,避免测试间污染。"""
    yield
    # 测试后清理
    try:
        import web.app as web_app
        web_app._pipeline = None
        web_app._query_history = []
        # 重置认证状态(避免 authed_client 的 patch 残留)
        web_app._auth_enabled = os.environ.get("RAG_AUTH_ENABLED", "false").lower() in ("true", "1", "yes")
    except Exception:
        pass
