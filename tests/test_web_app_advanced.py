# -*- coding: utf-8 -*-
"""
Web App 高级测试(补全覆盖)
============================
聚焦 web/app.py 中尚未覆盖的代码路径,与 test_web_api.py 互补,不重复已有用例。

覆盖范围:
- 辅助函数: _smart_truncate / _add_query_history / _validate_file_magic / reset_pipeline
- 认证初始化与权限检查: _init_auth / _require_perm
- 限流: _check_rate_limit 清理逻辑、中间件 X-Forwarded-For / 429 / 500
- 生命周期: _lifespan 启动与关闭(含流水线释放失败)
- 健康检查异常路径
- 文档入库: 文件上传(Magic Number 校验、超大文件、不支持的类型、流水线异常)
- 查询: 空问题、未就绪、正常查询、会话查询
- 流式查询: 正常流、错误事件、空问题、未就绪
- 配置更新: 空更新、合法更新、忽略字段、校验失败回滚、敏感字段脱敏
- 切片管理: 未就绪空返回、分组返回、清除全部、按来源清除
- 历史与重置: 数据库历史、内存回退、reset、clear_history
- 追踪与缓存: has_tracing 关闭、clear_cache
- 认证端点: 令牌生成(各分支)、API Key 列表与创建(启用/未启用)
- 数据导出: 带数据的 CSV 导出
- 审计日志: 异常路径 500
- 静态文件: 首页未找到
- 错误处理装饰器: handle_errors 500 路径

运行: pytest tests/test_web_app_advanced.py -v
"""

import os
import asyncio
import shutil
from collections import defaultdict, deque

import pytest
from unittest.mock import AsyncMock, MagicMock

from fastapi import HTTPException

from rag_pipeline.core import GenerationResult, RetrievedItem, Chunk


# ==================== 跨测试限流状态隔离 ====================

@pytest.fixture(autouse=True)
def _reset_rate_limit_store(monkeypatch):
    """
    每个测试前重置全局限流存储,避免跨测试累积触发 429。

    _rate_limit_store 是模块级全局 defaultdict,conftest 的清理固件不重置它。
    当与 test_web_api.py 一起运行时,累计请求会超过 _RATE_LIMIT_MAX_REQUESTS,
    导致后续测试被误限流。此处通过 monkeypatch 在每个测试前替换为空存储。
    """
    import web.app as web_app
    monkeypatch.setattr(web_app, "_rate_limit_store", defaultdict(deque))


# ==================== 共享 Mock 流水线固件 ====================

@pytest.fixture
def mock_pipeline(monkeypatch):
    """
    注入 Mock 流水线到 web.app._pipeline,避免创建真实 RAGPipeline。

    通过 monkeypatch 设置模块全局 _pipeline,使 get_pipeline() 直接返回该 Mock,
    从而可控地测试各端点逻辑(切片、查询、历史、缓存等)。
    """
    import web.app as web_app

    pipeline = MagicMock()
    # 基础属性
    pipeline.is_ready = False
    pipeline.chunk_count = 0
    pipeline.has_tracing = False
    pipeline.has_db_manager = False

    # 统计与指标
    pipeline.get_stats = MagicMock(return_value={"is_ready": False, "chunk_count": 0})
    pipeline.get_metrics_text = MagicMock(return_value="# HELP rag_queries_total\n")
    pipeline.get_cache_stats = MagicMock(return_value={"hits": 0, "misses": 0})
    pipeline.clear_cache = MagicMock()
    pipeline.close = MagicMock()

    # 入库(异步)
    pipeline.async_ingest = AsyncMock(return_value=0)
    pipeline.async_ingest_text = AsyncMock(return_value=0)

    # 查询(异步 + 流式)
    default_chunk = Chunk(content="默认切片内容", chunk_id="default_c1",
                          chunk_index=0, token_count=5)
    default_item = RetrievedItem(chunk=default_chunk, score=0.88,
                                 source="bm25", rank=1)
    default_result = GenerationResult(
        answer="默认答案文本",
        citations=["default_c1"],
        confidence=0.88,
        retrieved_items=[default_item],
        metadata={
            "is_confident": True,
            "citation_list": ["default_c1"],
            "confidence_dimensions": {"faithfulness": 0.9},
            "model_name": "mock",
        },
        model_name="mock",
    )
    pipeline.async_query = AsyncMock(return_value=default_result)
    pipeline.query_stream = MagicMock(return_value=iter([]))

    # 切片管理
    pipeline.get_chunks_list = MagicMock(return_value=[])
    pipeline.get_chunks_grouped = MagicMock(return_value={})
    pipeline.clear_chunks = MagicMock(return_value=0)
    pipeline.clear_document_chunks = MagicMock(return_value=0)

    # 数据库历史
    pipeline.get_db_query_history = MagicMock(return_value=[])
    pipeline.clear_db_query_history = MagicMock(return_value=0)
    pipeline.add_db_query_history = MagicMock()

    # 追踪
    pipeline.get_traces = MagicMock(return_value=[])

    # 会话管理器
    cm = MagicMock()
    cm.create_session = MagicMock(return_value="test-session-id")
    cm.get_history = MagicMock(return_value=[])
    cm.close_session = MagicMock(return_value=0)
    cm.get_turn_count = MagicMock(return_value=0)
    cm.export_session = MagicMock(return_value=None)
    pipeline.conversation_manager = cm

    # 注入到模块全局
    monkeypatch.setattr(web_app, "_pipeline", pipeline)
    monkeypatch.setattr(web_app, "_query_history", [])
    return pipeline


# ==================== 辅助函数: _smart_truncate ====================

class TestSmartTruncate:
    """_smart_truncate 智能截断各分支测试。"""

    def test_short_text_returned_as_is(self):
        """短文本不超过 max_len 应原样返回。"""
        from web.app import _smart_truncate
        text = "短文本"
        assert _smart_truncate(text, max_len=500) == text

    def test_truncate_at_sentence_boundary(self):
        """应在 max_len 附近的句子结束符处截断。"""
        from web.app import _smart_truncate
        # 构造文本: 490 个 a + 句号 + 后续内容,总长 > 500
        text = "a" * 495 + "。剩下的后续内容"
        result = _smart_truncate(text, max_len=500)
        assert result.endswith("…") or result.endswith(" …")
        assert "。" in result

    def test_truncate_at_word_boundary(self):
        """无句子结束符时应在词边界(空格)处截断。"""
        from web.app import _smart_truncate
        # 490 个 x + 空格 + 后续,无句子结束符
        text = "x" * 490 + " " + "y" * 30
        result = _smart_truncate(text, max_len=500)
        assert result.endswith("…")
        # 截断点应在空格处
        assert " " in result

    def test_truncate_hard_cut_alnum_boundary(self):
        """全字母数字无边界时应避免在字母中间断开(向前找边界)。"""
        from web.app import _smart_truncate
        # 在 max_len 前 20 字符内有一个非字母字符 "."
        text = "a" * 490 + "." + "b" * 109
        result = _smart_truncate(text, max_len=500)
        assert result.endswith(" …")
        # 应在 "." 处截断(包含)
        assert result.rstrip(" …").endswith(".")

    def test_truncate_hard_cut_no_boundary(self):
        """全字母数字且无任何边界时硬切并追加省略号。"""
        from web.app import _smart_truncate
        text = "a" * 600
        result = _smart_truncate(text, max_len=500)
        assert result.endswith(" …")
        assert len(result) < len(text)


# ==================== 辅助函数: _add_query_history ====================

class TestAddQueryHistory:
    """_add_query_history 去重与溢出测试。"""

    def test_dedup_same_question_within_window(self, monkeypatch):
        """去重窗口内相同问题只保留最新一条。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_query_history", [])
        web_app._add_query_history("问题", "答案1", 0.9)
        assert len(web_app._query_history) == 1
        web_app._add_query_history("问题", "答案2", 0.8)
        assert len(web_app._query_history) == 1
        assert web_app._query_history[0]["answer"] == "答案2"

    def test_history_overflow_pop(self, monkeypatch):
        """超出 _MAX_HISTORY 上限应移除最旧记录。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_query_history", [])
        monkeypatch.setattr(web_app, "_MAX_HISTORY", 3)
        for i in range(5):
            web_app._add_query_history(f"问题{i}", f"答案{i}", 0.5)
        assert len(web_app._query_history) == 3
        # 最新记录在头部
        assert web_app._query_history[0]["question"] == "问题4"

    def test_answer_truncated_to_200(self, monkeypatch):
        """答案应截断到 200 字。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_query_history", [])
        long_answer = "答" * 300
        web_app._add_query_history("q", long_answer, 0.5)
        assert len(web_app._query_history[0]["answer"]) == 200


# ==================== 辅助函数: _validate_file_magic ====================

class TestValidateFileMagic:
    """_validate_file_magic Magic Number 校验测试。"""

    def test_txt_no_signature_returns_true(self, tmp_path):
        """.txt 无 Magic Number 应直接返回 True。"""
        from web.app import _validate_file_magic
        f = tmp_path / "a.txt"
        f.write_text("hello", encoding="utf-8")
        assert _validate_file_magic(str(f), ".txt") is True

    def test_md_no_signature_returns_true(self, tmp_path):
        """.md 无 Magic Number 应直接返回 True。"""
        from web.app import _validate_file_magic
        f = tmp_path / "a.md"
        f.write_text("# title", encoding="utf-8")
        assert _validate_file_magic(str(f), ".md") is True

    def test_pdf_valid_signature(self, tmp_path):
        """合法 PDF 头应返回 True。"""
        from web.app import _validate_file_magic
        f = tmp_path / "a.pdf"
        f.write_bytes(b"%PDF-1.4 rest of content")
        assert _validate_file_magic(str(f), ".pdf") is True

    def test_docx_valid_zip_signature(self, tmp_path):
        """合法 DOCX(ZIP)头应返回 True。"""
        from web.app import _validate_file_magic
        f = tmp_path / "a.docx"
        f.write_bytes(b"PK\x03\x04 docx content")
        assert _validate_file_magic(str(f), ".docx") is True

    def test_pdf_invalid_signature_raises(self, tmp_path):
        """伪装扩展名的 PDF 应抛出 400。"""
        from web.app import _validate_file_magic
        f = tmp_path / "fake.pdf"
        f.write_bytes(b"not a real pdf at all")
        with pytest.raises(HTTPException) as exc:
            _validate_file_magic(str(f), ".pdf")
        assert exc.value.status_code == 400
        assert "Magic Number" in exc.value.detail

    def test_read_failure_returns_true(self):
        """文件读取失败时应放行(不阻断)。"""
        from web.app import _validate_file_magic
        # 不存在的路径触发 OSError
        assert _validate_file_magic("/nonexistent/path/file.pdf", ".pdf") is True


# ==================== 辅助函数: reset_pipeline ====================

class TestResetPipeline:
    """reset_pipeline 全局状态重置测试。"""

    def test_reset_pipeline_clears_state(self, monkeypatch):
        """reset_pipeline 应清空流水线实例与历史。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_pipeline", "non-none")
        monkeypatch.setattr(web_app, "_query_history", [{"q": "x"}])
        web_app.reset_pipeline()
        assert web_app._pipeline is None
        assert web_app._query_history == []


# ==================== 认证初始化: _init_auth ====================

class TestInitAuth:
    """_init_auth 认证模块初始化各分支测试。"""

    def test_init_auth_disabled_returns_early(self, monkeypatch):
        """认证未启用时应直接返回,不初始化管理器。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", False)
        monkeypatch.setattr(web_app, "_jwt_manager", None)
        monkeypatch.setattr(web_app, "_api_key_manager", None)
        web_app._init_auth()
        assert web_app._jwt_manager is None
        assert web_app._api_key_manager is None

    def test_init_auth_enabled_success(self, monkeypatch):
        """认证启用且模块可用时应初始化管理器(不污染全局 app 中间件)。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", True)
        fake_jwt = MagicMock()
        fake_api = MagicMock()
        monkeypatch.setattr("rag_pipeline.auth.JWTManager",
                            MagicMock(return_value=fake_jwt))
        monkeypatch.setattr("rag_pipeline.auth.APIKeyManager",
                            MagicMock(return_value=fake_api))
        # 避免向全局 app 真实注册中间件
        monkeypatch.setattr("rag_pipeline.auth.create_auth_middleware",
                            lambda *a, **k: None)
        web_app._init_auth()
        assert web_app._jwt_manager is fake_jwt
        assert web_app._api_key_manager is fake_api

    def test_init_auth_failure_logs_warning(self, monkeypatch):
        """认证启用但初始化抛异常时应捕获并记录警告,不向上抛出。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", True)

        def broken_jwt(*a, **k):
            raise RuntimeError("jwt init boom")

        monkeypatch.setattr("rag_pipeline.auth.JWTManager", broken_jwt)
        monkeypatch.setattr(web_app, "_jwt_manager", None)
        monkeypatch.setattr(web_app, "_api_key_manager", None)
        # 不应抛出异常
        web_app._init_auth()
        assert web_app._jwt_manager is None


# ==================== 权限检查: _require_perm ====================

class TestRequirePerm:
    """_require_perm 权限检查各分支测试。"""

    def test_disabled_passes(self, monkeypatch):
        """认证未启用时应直接放行。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", False)
        req = MagicMock()
        # 不应抛出
        web_app._require_perm(req, "query")

    def test_no_user_raises_401(self, monkeypatch):
        """认证启用但无用户时应抛出 401。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", True)
        monkeypatch.setattr("rag_pipeline.auth.middleware.get_current_user",
                            lambda r: None)
        req = MagicMock()
        with pytest.raises(HTTPException) as exc:
            web_app._require_perm(req, "query")
        assert exc.value.status_code == 401

    def test_insufficient_permission_raises_403(self, monkeypatch):
        """用户角色无对应权限时应抛出 403。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", True)
        user = MagicMock()
        user.role = "viewer"  # viewer 没有 config 权限
        monkeypatch.setattr("rag_pipeline.auth.middleware.get_current_user",
                            lambda r: user)
        req = MagicMock()
        with pytest.raises(HTTPException) as exc:
            web_app._require_perm(req, "config")
        assert exc.value.status_code == 403
        assert "权限不足" in exc.value.detail

    def test_allowed_permission_passes(self, monkeypatch):
        """用户角色拥有权限时应放行。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", True)
        user = MagicMock()
        user.role = "admin"  # admin 拥有全部权限
        monkeypatch.setattr("rag_pipeline.auth.middleware.get_current_user",
                            lambda r: user)
        req = MagicMock()
        web_app._require_perm(req, "config")  # 不应抛出


# ==================== 限流: _check_rate_limit ====================

class TestCheckRateLimit:
    """_check_rate_limit 限流与清理逻辑测试。"""

    def test_under_limit_returns_true(self, monkeypatch):
        """未超限时应返回 True 并记录时间戳。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_rate_limit_store", defaultdict(deque))
        assert web_app._check_rate_limit("1.1.1.1") is True
        assert web_app._check_rate_limit("1.1.1.1") is True
        assert len(web_app._rate_limit_store["1.1.1.1"]) == 2

    def test_exceeded_returns_false(self, monkeypatch):
        """超过窗口最大请求数应返回 False。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_rate_limit_store", defaultdict(deque))
        monkeypatch.setattr(web_app, "_RATE_LIMIT_MAX_REQUESTS", 2)
        assert web_app._check_rate_limit("2.2.2.2") is True
        assert web_app._check_rate_limit("2.2.2.2") is True
        assert web_app._check_rate_limit("2.2.2.2") is False

    def test_stale_ip_cleanup(self, monkeypatch):
        """store 超过 10000 条时应清理空 IP 记录。"""
        import web.app as web_app
        store = defaultdict(deque)
        # 预置大量空 deque 触发清理阈值
        for i in range(10001):
            store[f"empty_{i}"] = deque()
        monkeypatch.setattr(web_app, "_rate_limit_store", store)
        web_app._check_rate_limit("active_ip")
        # 空 IP 应被清理
        assert len(web_app._rate_limit_store) < 10001
        assert "active_ip" in web_app._rate_limit_store

    def test_rate_limit_evicts_expired_entries(self, monkeypatch):
        """窗口外的过期时间戳应被弹出清理。"""
        import time
        import web.app as web_app
        store = defaultdict(deque)
        # 插入一个远早于窗口(60s)的时间戳
        store["old_ip"].append(time.time() - 120)
        monkeypatch.setattr(web_app, "_rate_limit_store", store)
        result = web_app._check_rate_limit("old_ip")
        assert result is True
        # 过期记录应被移除,仅保留本次新增的时间戳
        assert len(store["old_ip"]) == 1


# ==================== 限流中间件 ====================

class TestRateLimitMiddleware:
    """限流中间件 X-Forwarded-For / 429 / 500 测试。"""

    def test_429_via_forwarded_for(self, test_client, monkeypatch):
        """应使用 X-Forwarded-For 作为客户端 IP,超限返回 429。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_RATE_LIMIT_MAX_REQUESTS", 2)
        monkeypatch.setattr(web_app, "_rate_limit_store", defaultdict(deque))
        headers = {"X-Forwarded-For": "9.9.9.9"}
        r1 = test_client.get("/api/version", headers=headers)
        r2 = test_client.get("/api/version", headers=headers)
        r3 = test_client.get("/api/version", headers=headers)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert "请求过于频繁" in r3.json()["detail"]

    def test_middleware_500_on_endpoint_exception(self, mock_pipeline, monkeypatch):
        """端点抛出未处理异常时,中间件应捕获并返回 500。"""
        from fastapi.testclient import TestClient
        from web.app import app
        import web.app as web_app
        monkeypatch.setattr(web_app, "_auth_enabled", False)
        monkeypatch.setattr(web_app, "_rate_limit_store", defaultdict(deque))
        mock_pipeline.get_metrics_text = MagicMock(
            side_effect=RuntimeError("endpoint boom"))
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/api/metrics")
        assert response.status_code == 500


# ==================== 生命周期: _lifespan ====================

class TestLifespan:
    """_lifespan 启动与关闭(流水线资源释放)测试。"""

    def test_shutdown_releases_pipeline(self, monkeypatch):
        """关闭时应调用 pipeline.close() 并置空实例。"""
        import web.app as web_app
        from web.app import _lifespan, app

        closed = []

        class P:
            def close(self):
                closed.append(True)

        monkeypatch.setattr(web_app, "_pipeline", P())
        monkeypatch.setattr(web_app, "_auth_enabled", False)

        async def run():
            async with _lifespan(app):
                pass

        asyncio.run(run())
        assert closed == [True]
        assert web_app._pipeline is None

    def test_shutdown_close_failure_handled(self, monkeypatch):
        """关闭时 close() 抛异常应被捕获,不影响置空实例。"""
        import web.app as web_app
        from web.app import _lifespan, app

        class P:
            def close(self):
                raise RuntimeError("close boom")

        monkeypatch.setattr(web_app, "_pipeline", P())
        monkeypatch.setattr(web_app, "_auth_enabled", False)

        async def run():
            async with _lifespan(app):
                pass

        # 不应抛出异常
        asyncio.run(run())
        assert web_app._pipeline is None

    def test_shutdown_no_pipeline(self, monkeypatch):
        """关闭时无流水线实例应跳过释放逻辑。"""
        import web.app as web_app
        from web.app import _lifespan, app

        monkeypatch.setattr(web_app, "_pipeline", None)
        monkeypatch.setattr(web_app, "_auth_enabled", False)

        async def run():
            async with _lifespan(app):
                pass

        asyncio.run(run())
        assert web_app._pipeline is None


# ==================== 健康检查异常路径 ====================

class TestHealthCheckAdvanced:
    """健康检查端点异常路径测试。"""

    def test_health_check_exception_returns_503(self, test_client, monkeypatch):
        """健康检查器抛异常时应返回 503 unhealthy。"""
        def boom():
            raise RuntimeError("health check boom")

        monkeypatch.setattr(
            "rag_pipeline.observability.health.get_health_checker", boom)
        response = test_client.get("/api/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["service"] == "rag-server"


# ==================== 文档入库: 文件上传 ====================

class TestIngestFile:
    """/api/ingest/file 文件入库端点测试。"""

    def test_unsupported_file_type(self, test_client, mock_pipeline):
        """不支持的文件扩展名应返回 400。"""
        response = test_client.post("/api/ingest/file", files={
            "file": ("test.xyz", b"content", "application/octet-stream"),
        })
        assert response.status_code == 400
        assert "不支持的文件类型" in response.json()["detail"]

    def test_txt_upload_success(self, test_client, mock_pipeline):
        """合法 txt 文件应入库成功。"""
        mock_pipeline.async_ingest = AsyncMock(return_value=3)
        mock_pipeline.chunk_count = 5
        response = test_client.post("/api/ingest/file", files={
            "file": ("test.txt", b"hello world content", "text/plain"),
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["chunk_count"] == 3
        assert data["total_chunks"] == 5
        mock_pipeline.async_ingest.assert_called_once()

    def test_pdf_valid_upload(self, test_client, mock_pipeline):
        """合法 PDF 头应通过 Magic Number 校验并入库。"""
        mock_pipeline.async_ingest = AsyncMock(return_value=2)
        mock_pipeline.chunk_count = 2
        response = test_client.post("/api/ingest/file", files={
            "file": ("real.pdf", b"%PDF-1.4 fake pdf body", "application/pdf"),
        })
        assert response.status_code == 200
        assert response.json()["chunk_count"] == 2

    def test_pdf_magic_mismatch(self, test_client, mock_pipeline):
        """伪装 PDF 扩展名应被 Magic Number 校验拦截,返回 400。"""
        response = test_client.post("/api/ingest/file", files={
            "file": ("fake.pdf", b"plain text not a pdf", "application/pdf"),
        })
        assert response.status_code == 400
        assert "Magic Number" in response.json()["detail"]

    def test_html_valid_upload(self, test_client, mock_pipeline):
        """合法 HTML 头应通过校验并入库。"""
        mock_pipeline.async_ingest = AsyncMock(return_value=1)
        mock_pipeline.chunk_count = 1
        response = test_client.post("/api/ingest/file", files={
            "file": ("page.html", b"<!DOCTYPE html><html></html>", "text/html"),
        })
        assert response.status_code == 200

    def test_file_too_large(self, test_client, mock_pipeline, monkeypatch):
        """超过最大上传大小应返回 413。"""
        import web.app as web_app
        monkeypatch.setattr(web_app, "_MAX_UPLOAD_SIZE", 10)
        response = test_client.post("/api/ingest/file", files={
            "file": ("big.txt", b"x" * 100, "text/plain"),
        })
        assert response.status_code == 413

    def test_ingest_file_pipeline_error_500(self, test_client, mock_pipeline):
        """入库时流水线抛异常应被 handle_errors 转为 500。"""
        mock_pipeline.async_ingest = AsyncMock(
            side_effect=RuntimeError("pipeline boom"))
        response = test_client.post("/api/ingest/file", files={
            "file": ("test.txt", b"hello", "text/plain"),
        })
        assert response.status_code == 500


# ==================== 错误处理装饰器 handle_errors ====================

class TestHandleErrors:
    """handle_errors 装饰器 500 路径测试。"""

    def test_ingest_text_pipeline_error_500(self, test_client, mock_pipeline):
        """文本入库时流水线抛异常应转为 500。"""
        mock_pipeline.async_ingest_text = AsyncMock(
            side_effect=RuntimeError("text boom"))
        response = test_client.post("/api/ingest/text", json={
            "text": "一些内容", "label": "test",
        })
        assert response.status_code == 500


# ==================== 查询: /api/query ====================

class TestQueryAdvanced:
    """/api/query 查询端点边界与正常路径测试。"""

    def test_empty_question_returns_400(self, test_client, mock_pipeline):
        """空问题应返回 400。"""
        response = test_client.post("/api/query", json={"question": "   "})
        assert response.status_code == 400
        assert "问题不能为空" in response.json()["detail"]

    def test_not_ready_returns_400(self, test_client, mock_pipeline):
        """流水线未就绪应返回 400。"""
        mock_pipeline.is_ready = False
        response = test_client.post("/api/query", json={"question": "测试问题"})
        assert response.status_code == 400
        assert "未入库文档" in response.json()["detail"]

    def test_query_success(self, test_client, mock_pipeline):
        """正常查询应返回完整结果,含检索项。"""
        mock_pipeline.is_ready = True
        response = test_client.post("/api/query", json={"question": "测试问题"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "默认答案文本"
        assert data["confidence"] == 0.88
        assert data["is_confident"] is True
        assert len(data["retrieved_items"]) == 1
        item = data["retrieved_items"][0]
        assert item["chunk_id"] == "default_c1"
        assert item["score"] == 0.88
        assert item["source"] == "bm25"
        mock_pipeline.async_query.assert_awaited_once()

    def test_query_with_session_id(self, test_client, mock_pipeline):
        """带 session_id 的查询应透传到流水线。"""
        mock_pipeline.is_ready = True
        response = test_client.post("/api/query", json={
            "question": "测试", "session_id": "sess-123",
        })
        assert response.status_code == 200
        _, kwargs = mock_pipeline.async_query.call_args
        assert kwargs.get("session_id") == "sess-123"

    def test_query_records_history(self, test_client, mock_pipeline):
        """查询应记录到内存历史。"""
        import web.app as web_app
        mock_pipeline.is_ready = True
        test_client.post("/api/query", json={"question": "历史问题"})
        assert len(web_app._query_history) == 1
        assert web_app._query_history[0]["question"] == "历史问题"


# ==================== 流式查询: /api/query/stream ====================

class TestQueryStream:
    """/api/query/stream SSE 流式查询测试。"""

    def test_empty_question_returns_400(self, test_client, mock_pipeline):
        """空问题应返回 400。"""
        response = test_client.post("/api/query/stream",
                                    json={"question": "  "})
        assert response.status_code == 400

    def test_not_ready_returns_400(self, test_client, mock_pipeline):
        """流水线未就绪应返回 400。"""
        mock_pipeline.is_ready = False
        response = test_client.post("/api/query/stream",
                                    json={"question": "测试"})
        assert response.status_code == 400

    def test_stream_success(self, test_client, mock_pipeline):
        """正常流式查询应推送 retrieval/text/meta/done 事件。"""
        mock_pipeline.is_ready = True

        def gen(question, session_id=""):
            yield ("retrieval", {
                "count": 1,
                "items": [{"content": "c", "score": 0.9,
                           "source": "bm25", "rank": 1}],
            })
            yield ("text", {"content": "答案片段"})
            yield ("meta", {"citations": ["c1"], "confidence": 0.85})
            yield ("done", {})

        mock_pipeline.query_stream = gen
        response = test_client.post("/api/query/stream",
                                    json={"question": "测试"})
        assert response.status_code == 200
        text = response.text
        assert "event: retrieval" in text
        assert "event: text" in text
        assert "答案片段" in text
        assert "event: meta" in text
        assert "event: done" in text

    def test_stream_error_event(self, test_client, mock_pipeline):
        """流式生成抛异常时应推送 error 事件。"""
        mock_pipeline.is_ready = True

        def gen(question, session_id=""):
            raise RuntimeError("stream boom")
            yield  # 使其成为生成器

        mock_pipeline.query_stream = gen
        response = test_client.post("/api/query/stream",
                                    json={"question": "测试"})
        assert response.status_code == 200
        assert "event: error" in response.text

    def test_stream_timeout_continue_path(self, test_client, mock_pipeline):
        """流式生成慢于队列等待超时应触发续等路径并最终完成。"""
        import time
        mock_pipeline.is_ready = True

        def gen(question, session_id=""):
            # 超过 aqueue.get() 的 1.0s 超时,触发 TimeoutError 续等分支
            time.sleep(1.3)
            yield ("text", {"content": "延迟答案"})
            yield ("done", {})

        mock_pipeline.query_stream = gen
        response = test_client.post("/api/query/stream",
                                    json={"question": "测试"})
        assert response.status_code == 200
        text = response.text
        assert "延迟答案" in text
        assert "event: done" in text


# ==================== 配置管理: /api/config ====================

class TestConfigAdvanced:
    """/api/config 配置获取与更新测试。"""

    def test_get_config_masks_sensitive_keys(self, test_client, monkeypatch):
        """配置中的敏感字段应被脱敏。"""
        fake_settings = MagicMock()
        fake_settings.to_dict.return_value = {
            "llm_api_key": "sk-1234567890abcdef",
            "chunk_size": 512,
        }
        monkeypatch.setattr("web.app.get_settings", lambda: fake_settings)
        response = test_client.get("/api/config")
        assert response.status_code == 200
        data = response.json()
        assert "****" in data["llm_api_key"]
        assert data["chunk_size"] == 512

    def test_update_config_empty_returns_400(self, test_client, mock_pipeline):
        """空更新内容应返回 400。"""
        response = test_client.put("/api/config", json={"updates": {}})
        assert response.status_code == 400
        assert "不能为空" in response.json()["detail"]

    def test_update_config_success(self, test_client, mock_pipeline,
                                   tmp_path, monkeypatch):
        """合法字段更新应成功并返回更新键列表。"""
        test_config = os.path.join(os.path.dirname(__file__), "test_config.yaml")
        tmp_config = tmp_path / "config.yaml"
        shutil.copy(test_config, str(tmp_config))
        monkeypatch.setattr("web.app._DEFAULT_CONFIG_PATH", str(tmp_config))

        response = test_client.put("/api/config", json={
            "updates": {"chunk_size": 256},
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "chunk_size" in data["updated_keys"]

    def test_update_config_ignored_keys(self, test_client, mock_pipeline,
                                        tmp_path, monkeypatch):
        """不在白名单的字段应被忽略。"""
        test_config = os.path.join(os.path.dirname(__file__), "test_config.yaml")
        tmp_config = tmp_path / "config.yaml"
        shutil.copy(test_config, str(tmp_config))
        monkeypatch.setattr("web.app._DEFAULT_CONFIG_PATH", str(tmp_config))

        response = test_client.put("/api/config", json={
            "updates": {"unknown_field": "value"},
        })
        assert response.status_code == 200
        data = response.json()
        assert "unknown_field" in data["ignored_keys"]
        assert data["updated_keys"] == []

    def test_update_config_creates_new_section_with_list_value(
            self, test_client, mock_pipeline, tmp_path, monkeypatch):
        """更新字段所属 section 不存在时应创建,列表值应被转换。"""
        test_config = os.path.join(os.path.dirname(__file__), "test_config.yaml")
        tmp_config = tmp_path / "config.yaml"
        shutil.copy(test_config, str(tmp_config))
        monkeypatch.setattr("web.app._DEFAULT_CONFIG_PATH", str(tmp_config))

        # cache_ttl_response 属于 cache section,test_config.yaml 无 cache section
        # 传入 list 值以触发 list/tuple 转换分支
        response = test_client.put("/api/config", json={
            "updates": {"cache_ttl_response": [10, 20, 30]},
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "cache_ttl_response" in data["updated_keys"]

    def test_update_config_validation_failure_rollback(
            self, test_client, mock_pipeline, tmp_path, monkeypatch):
        """配置校验失败应回滚原配置并返回 422。"""
        test_config = os.path.join(os.path.dirname(__file__), "test_config.yaml")
        tmp_config = tmp_path / "config.yaml"
        shutil.copy(test_config, str(tmp_config))
        monkeypatch.setattr("web.app._DEFAULT_CONFIG_PATH", str(tmp_config))
        original_content = tmp_config.read_text(encoding="utf-8")

        # 让校验阶段的 get_settings 抛出异常
        def boom():
            raise ValueError("invalid config")
        monkeypatch.setattr("web.app.get_settings", boom)

        response = test_client.put("/api/config", json={
            "updates": {"chunk_size": 256},
        })
        assert response.status_code == 422
        assert "校验失败" in response.json()["detail"]
        # 原配置应已恢复
        assert tmp_config.read_text(encoding="utf-8") == original_content


# ==================== 切片管理: /api/chunks* ====================

class TestChunksAdvanced:
    """切片列表、分组、清除端点测试。"""

    def test_get_chunks_not_ready_returns_empty(self, test_client, mock_pipeline):
        """流水线未就绪时切片列表应返回空。"""
        mock_pipeline.is_ready = False
        response = test_client.get("/api/chunks")
        assert response.status_code == 200
        data = response.json()
        assert data["chunks"] == []
        assert data["total"] == 0

    def test_get_chunks_with_data(self, test_client, mock_pipeline, make_chunk):
        """有切片时应返回截断后的切片列表。"""
        mock_pipeline.is_ready = True
        mock_pipeline.chunk_count = 1
        chunk = make_chunk(content="切片内容", chunk_id="c1",
                           chunk_index=0, token_count=2,
                           metadata={"source_path": "a.md"})
        mock_pipeline.get_chunks_list = MagicMock(return_value=[chunk])
        response = test_client.get("/api/chunks?limit=10")
        assert response.status_code == 200
        data = response.json()
        assert len(data["chunks"]) == 1
        assert data["chunks"][0]["chunk_id"] == "c1"
        assert data["chunks"][0]["has_embedding"] is False

    def test_get_chunks_grouped_not_ready(self, test_client, mock_pipeline):
        """未就绪时分组切片应返回空。"""
        mock_pipeline.is_ready = False
        response = test_client.get("/api/chunks/grouped")
        assert response.status_code == 200
        data = response.json()
        assert data["documents"] == []
        assert data["total_chunks"] == 0
        assert data["total_documents"] == 0

    def test_get_chunks_grouped_with_data(self, test_client, mock_pipeline,
                                          make_chunk):
        """分组切片应按文档来源聚合。"""
        mock_pipeline.is_ready = True
        mock_pipeline.chunk_count = 2
        c1 = make_chunk(content="内容1", chunk_id="c1", chunk_index=0,
                        metadata={"source_path": "/docs/a.md", "file_type": "md"})
        c2 = make_chunk(content="内容2", chunk_id="c2", chunk_index=1,
                        metadata={"source_path": "/docs/a.md", "file_type": "md"})
        mock_pipeline.get_chunks_grouped = MagicMock(
            return_value={"/docs/a.md": [c1, c2]})
        response = test_client.get("/api/chunks/grouped")
        assert response.status_code == 200
        data = response.json()
        assert data["total_chunks"] == 2
        assert data["total_documents"] == 1
        doc = data["documents"][0]
        assert doc["filename"] == "a.md"
        assert doc["file_type"] == "md"
        assert doc["chunk_count"] == 2

    def test_clear_chunks_all(self, test_client, mock_pipeline):
        """不传 source 时应清除全部切片。"""
        mock_pipeline.clear_chunks = MagicMock(return_value=5)
        mock_pipeline.chunk_count = 0
        response = test_client.post("/api/chunks/clear")
        assert response.status_code == 200
        data = response.json()
        assert data["cleared_count"] == 5
        mock_pipeline.clear_chunks.assert_called_once()

    def test_clear_chunks_by_source(self, test_client, mock_pipeline):
        """传 source 时应仅清除指定文档切片。"""
        mock_pipeline.clear_document_chunks = MagicMock(return_value=3)
        mock_pipeline.chunk_count = 2
        response = test_client.post("/api/chunks/clear?source=/docs/a.md")
        assert response.status_code == 200
        data = response.json()
        assert data["cleared_count"] == 3
        assert data["source"] == "/docs/a.md"
        assert "a.md" in data["message"]
        mock_pipeline.clear_document_chunks.assert_called_once_with("/docs/a.md")


# ==================== 历史与重置: /api/history, /api/reset ====================

class TestHistoryAndReset:
    """查询历史与重置端点测试。"""

    def test_get_history_from_db(self, test_client, mock_pipeline):
        """数据库有历史时应返回数据库历史(转换格式)。"""
        mock_pipeline.get_db_query_history = MagicMock(return_value=[
            {"question": "q1", "answer": "a1", "confidence": 0.9,
             "created_at": "2024-01-01 10:00:00"},
        ])
        response = test_client.get("/api/history")
        assert response.status_code == 200
        data = response.json()
        assert len(data["history"]) == 1
        assert data["history"][0]["question"] == "q1"
        assert data["history"][0]["timestamp"] == "2024-01-01 10:00:00"

    def test_get_history_fallback_memory(self, test_client, mock_pipeline,
                                         monkeypatch):
        """数据库无历史时应回退到内存历史。"""
        import web.app as web_app
        mock_pipeline.get_db_query_history = MagicMock(return_value=[])
        monkeypatch.setattr(web_app, "_query_history", [
            {"question": "mq", "answer": "ma", "confidence": 0.5,
             "timestamp": "t1"},
        ])
        response = test_client.get("/api/history")
        assert response.status_code == 200
        data = response.json()
        assert len(data["history"]) == 1
        assert data["history"][0]["question"] == "mq"

    def test_reset_clears_history(self, test_client, mock_pipeline):
        """reset 应清空内存与数据库历史。"""
        import web.app as web_app
        mock_pipeline.clear_db_query_history = MagicMock(return_value=2)
        web_app._query_history = [{"q": "x"}]
        response = test_client.post("/api/reset")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["cleared_count"] == 2
        assert "对话记录" in data["message"]
        mock_pipeline.clear_db_query_history.assert_called_once()

    def test_clear_history_endpoint(self, test_client, mock_pipeline):
        """/api/history/clear 应清空查询历史。"""
        mock_pipeline.clear_db_query_history = MagicMock(return_value=3)
        response = test_client.post("/api/history/clear")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["cleared_count"] == 3
        assert "查询历史" in data["message"]


# ==================== 追踪与缓存 ====================

class TestTracesAndCache:
    """追踪与缓存端点测试。"""

    def test_get_traces_disabled(self, test_client, mock_pipeline):
        """has_tracing 为 False 时应返回空列表。"""
        mock_pipeline.has_tracing = False
        response = test_client.get("/api/traces")
        assert response.status_code == 200
        data = response.json()
        assert data["enabled"] is False
        assert data["traces"] == []

    def test_get_traces_enabled(self, test_client, mock_pipeline):
        """has_tracing 为 True 时应返回追踪记录。"""
        mock_pipeline.has_tracing = True
        mock_pipeline.get_traces = MagicMock(return_value=[{"trace_id": "t1"}])
        response = test_client.get("/api/traces?limit=10")
        assert response.status_code == 200
        data = response.json()
        assert data["enabled"] is True
        assert data["count"] == 1

    def test_clear_cache(self, test_client, mock_pipeline):
        """清空缓存端点应调用 pipeline.clear_cache。"""
        response = test_client.post("/api/cache/clear")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        mock_pipeline.clear_cache.assert_called_once()


# ==================== 认证: 令牌生成 ====================

class TestCreateToken:
    """/api/auth/token 令牌生成各分支测试。"""

    def test_token_auth_disabled_returns_503(self, test_client):
        """认证未启用时应返回 503。"""
        response = test_client.post("/api/auth/token", json={
            "username": "admin", "password": "x",
        })
        assert response.status_code == 503

    def test_token_no_admin_password_returns_503(self, authed_client, monkeypatch):
        """未配置管理员密码时应返回 503。"""
        client, _ = authed_client
        monkeypatch.delenv("RAG_ADMIN_PASSWORD", raising=False)
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "",
        })
        assert response.status_code == 503

    def test_token_wrong_password_returns_401(self, authed_client):
        """错误密码应返回 401。"""
        client, _ = authed_client
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "wrong", "role": "user",
        })
        assert response.status_code == 401
        assert "密码错误" in response.json()["detail"]

    def test_token_correct_password(self, authed_client):
        """正确密码应返回 JWT 令牌。"""
        client, _ = authed_client
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "test-admin-password",
            "role": "user",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["role"] == "user"

    def test_token_role_forced_to_user(self, authed_client):
        """默认不允许自选 admin 角色,应强制为 user。"""
        client, _ = authed_client
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "test-admin-password",
            "role": "admin",
        })
        assert response.status_code == 200
        assert response.json()["role"] == "user"

    def test_token_admin_role_allowed(self, authed_client, monkeypatch):
        """设置 RAG_ALLOW_ADMIN_ROLE=true 时允许创建 admin 令牌。"""
        client, _ = authed_client
        monkeypatch.setenv("RAG_ALLOW_ADMIN_ROLE", "true")
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "test-admin-password",
            "role": "admin",
        })
        assert response.status_code == 200
        assert response.json()["role"] == "admin"

    def test_token_audit_log_failure_silent(self, authed_client, monkeypatch):
        """令牌签发后审计日志记录失败时不应影响令牌返回。"""
        client, _ = authed_client
        audit = MagicMock()
        audit.log = MagicMock(side_effect=RuntimeError("audit log boom"))
        monkeypatch.setattr("rag_pipeline.observability.get_audit_logger",
                            lambda: audit)
        response = client.post("/api/auth/token", json={
            "username": "admin", "password": "test-admin-password",
            "role": "user",
        })
        assert response.status_code == 200
        assert "access_token" in response.json()


# ==================== 认证: API Key ====================

class TestApiKeys:
    """/api/auth/keys API Key 列表与创建测试。"""

    def test_list_keys_auth_disabled_returns_503(self, test_client):
        """认证未启用时列出 Key 应返回 503。"""
        response = test_client.get("/api/auth/keys")
        assert response.status_code == 503

    def test_create_key_auth_disabled_returns_503(self, test_client):
        """认证未启用时创建 Key 应返回 503。"""
        response = test_client.post("/api/auth/keys", json={
            "username": "u", "role": "user",
        })
        assert response.status_code == 503

    def test_list_keys_with_auth(self, authed_client):
        """管理员应能列出 API Key。"""
        client, token = authed_client
        response = client.get("/api/auth/keys",
                              headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200
        data = response.json()
        assert "keys" in data

    def test_create_key_with_auth(self, authed_client):
        """管理员应能创建 API Key,密钥仅显示一次。"""
        client, token = authed_client
        response = client.post(
            "/api/auth/keys",
            json={"username": "newuser", "role": "user"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "api_key" in data
        assert data["username"] == "newuser"

    def test_create_key_audit_log_failure_silent(self, authed_client, monkeypatch):
        """创建 API Key 后审计日志记录失败时不应影响返回。"""
        client, token = authed_client
        audit = MagicMock()
        audit.log = MagicMock(side_effect=RuntimeError("audit boom"))
        monkeypatch.setattr("rag_pipeline.observability.get_audit_logger",
                            lambda: audit)
        response = client.post(
            "/api/auth/keys",
            json={"username": "u2", "role": "user"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["success"] is True


# ==================== 数据导出: 带数据 CSV ====================

class TestExportWithData:
    """数据导出端点带数据的 CSV 路径测试。"""

    def test_export_history_csv_with_data(self, test_client, mock_pipeline):
        """带历史数据时应写入 CSV 表头与行。"""
        mock_pipeline.has_db_manager = True
        mock_pipeline.get_db_query_history = MagicMock(return_value=[
            {"question": "q1", "answer": "a1", "confidence": 0.9,
             "timestamp": "t1", "mode": "sync"},
        ])
        response = test_client.get("/api/export/history?format=csv")
        assert response.status_code == 200
        assert "text/csv" in response.headers.get("content-type", "")
        text = response.text
        assert "question" in text  # 表头
        assert "q1" in text  # 数据行

    def test_export_chunks_csv_with_data(self, test_client, mock_pipeline,
                                         make_chunk):
        """带切片数据时应写入 CSV 表头与行。"""
        chunk = make_chunk(content="内容", chunk_id="c1", chunk_index=0,
                           token_count=2, metadata={"source_path": "a.md"})
        mock_pipeline.get_chunks_list = MagicMock(return_value=[chunk])
        response = test_client.get("/api/export/chunks?format=csv")
        assert response.status_code == 200
        assert "text/csv" in response.headers.get("content-type", "")
        text = response.text
        assert "chunk_id" in text
        assert "c1" in text


# ==================== 审计日志: 异常路径 ====================

class TestAuditException:
    """审计日志端点异常路径测试。"""

    def test_audit_logs_exception_returns_500(self, authed_client, monkeypatch):
        """审计日志查询抛异常时应返回 500。"""
        client, token = authed_client

        def boom():
            raise RuntimeError("audit boom")

        monkeypatch.setattr("rag_pipeline.observability.get_audit_logger", boom)
        response = client.get("/api/audit/logs",
                              headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 500
        assert "审计日志查询失败" in response.json()["detail"]

    def test_audit_stats_exception_returns_500(self, authed_client, monkeypatch):
        """审计统计查询抛异常时应返回 500。"""
        client, token = authed_client

        def boom():
            raise RuntimeError("audit stats boom")

        monkeypatch.setattr("rag_pipeline.observability.get_audit_logger", boom)
        response = client.get("/api/audit/stats",
                              headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 500
        assert "审计统计查询失败" in response.json()["detail"]


# ==================== 静态文件: 首页未找到 ====================

class TestStaticFiles:
    """静态文件首页未找到路径测试。"""

    def test_index_page_not_found(self, test_client, monkeypatch, tmp_path):
        """index.html 不存在时应返回提示文本。"""
        monkeypatch.setattr("web.app._static_dir", str(tmp_path))
        response = test_client.get("/")
        assert response.status_code == 200
        assert "前端文件未找到" in response.text
