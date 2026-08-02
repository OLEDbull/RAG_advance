# -*- coding: utf-8 -*-
"""
健康检查模块高级单元测试
==========================
覆盖 ``rag_pipeline/observability/health.py`` 的完整行为,包括:

- ``HealthStatus`` 类:``to_dict`` 序列化、``__bool__`` 真值判断
- 检查项注册与注销:``register_check``、``unregister_check``
- 单项检查执行 ``_run_single_check``:
  - 正常返回 True/False
  - ``HealthStatus`` 结构化返回(degraded/unhealthy + message)
  - 检查函数抛异常时的错误捕获
  - 超时保护(检查函数阻塞超过 timeout)
- 状态聚合 ``_aggregate_status``:全 up→healthy、全 down→unhealthy、混合→degraded、空→healthy
- 内置检查方法:
  - ``check_database``:内存模式 degraded、真实数据库 healthy、异常 unhealthy
  - ``check_faiss_index``:ImportError 降级、异常降级、正常可用
  - ``check_llm``:mock 模式、api 模式、配置加载失败
  - ``check_embedding``:mock/local/api 模式、配置加载失败
- 便捷方法:``check_database_health``、``check_llm_health``、``_run_named_check``
- 全局单例 ``get_health_checker``

测试策略:
- 使用 ``monkeypatch`` 替换 ``get_settings`` 控制内置检查行为
- 使用 ``MagicMock`` 模拟检查函数返回值与异常
- 直接调用 ``_aggregate_status`` 静态方法验证聚合逻辑
- 注册自定义检查项覆盖超时、异常、degraded 等分支

运行: pytest tests/test_health_advanced.py -v
"""

import time
import sqlite3
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline.observability.health import (
    HealthChecker,
    HealthStatus,
    get_health_checker,
)


# ==================== 辅助 Fixture ====================

@pytest.fixture
def health_checker():
    """创建独立的 HealthChecker 实例(每个测试隔离)。"""
    return HealthChecker(timeout=3.0)


@pytest.fixture
def clean_global_checker(monkeypatch):
    """重置全局健康检查器单例,确保测试隔离。"""
    import rag_pipeline.observability.health as health_module
    monkeypatch.setattr(health_module, "_global_checker", None)
    yield
    monkeypatch.setattr(health_module, "_global_checker", None)


def _make_settings(**kwargs):
    """创建模拟 Settings 对象。"""
    defaults = {
        "db_path": "",
        "llm_mode": "mock",
        "llm_api_base": "",
        "llm_api_key": "",
        "embedding_mode": "mock",
        "embedding_api_base": "",
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


# ==================== HealthStatus 测试 ====================

class TestHealthStatus:
    """HealthStatus 数据类的单元测试。"""

    def test_to_dict_healthy(self):
        """to_dict 应正确序列化 healthy 状态。"""
        hs = HealthStatus(name="database", status="healthy", message="OK")
        d = hs.to_dict()
        assert d["name"] == "database"
        assert d["status"] == "healthy"
        assert d["message"] == "OK"

    def test_to_dict_degraded(self):
        """to_dict 应正确序列化 degraded 状态。"""
        hs = HealthStatus(name="cache", status="degraded", message="响应缓慢")
        d = hs.to_dict()
        assert d["status"] == "degraded"
        assert d["message"] == "响应缓慢"

    def test_to_dict_no_message(self):
        """无消息时 message 应为空字符串。"""
        hs = HealthStatus(name="api", status="unhealthy")
        d = hs.to_dict()
        assert d["message"] == ""

    def test_bool_healthy_is_true(self):
        """healthy 状态的 HealthStatus 应为真值。"""
        hs = HealthStatus(name="db", status="healthy")
        assert bool(hs) is True

    def test_bool_degraded_is_false(self):
        """degraded 状态的 HealthStatus 应为假值。"""
        hs = HealthStatus(name="db", status="degraded")
        assert bool(hs) is False

    def test_bool_unhealthy_is_false(self):
        """unhealthy 状态的 HealthStatus 应为假值。"""
        hs = HealthStatus(name="db", status="unhealthy")
        assert bool(hs) is False


# ==================== 检查项注册与注销测试 ====================

class TestCheckRegistration:
    """register_check / unregister_check 测试。"""

    def test_register_custom_check(self, health_checker):
        """注册自定义检查项后应出现在 check_health 结果中。"""
        health_checker.register_check("redis", lambda: True, "Redis 连接检查")
        assert "redis" in health_checker._checks
        check_func, desc = health_checker._checks["redis"]
        assert desc == "Redis 连接检查"

    def test_register_check_default_description(self, health_checker):
        """未提供描述时应使用检查项名称作为描述。"""
        health_checker.register_check("cache", lambda: True)
        _, desc = health_checker._checks["cache"]
        assert desc == "cache"

    def test_register_check_overwrites(self, health_checker):
        """注册同名检查项应覆盖旧的。"""
        health_checker.register_check("svc", lambda: True, "旧描述")
        health_checker.register_check("svc", lambda: False, "新描述")
        _, desc = health_checker._checks["svc"]
        assert desc == "新描述"

    def test_unregister_existing_check(self, health_checker):
        """注销已注册的检查项应将其移除。"""
        health_checker.register_check("temp", lambda: True)
        assert "temp" in health_checker._checks
        health_checker.unregister_check("temp")
        assert "temp" not in health_checker._checks

    def test_unregister_nonexistent_check(self, health_checker):
        """注销不存在的检查项不应报错。"""
        health_checker.unregister_check("never-registered")
        # 应无异常

    def test_unregister_builtin_check(self, health_checker):
        """应能注销内置检查项。"""
        assert "database" in health_checker._checks
        health_checker.unregister_check("database")
        assert "database" not in health_checker._checks


# ==================== _run_single_check 测试 ====================

class TestRunSingleCheck:
    """_run_single_check 方法测试(覆盖超时、异常、degraded 等分支)。"""

    def test_check_returns_true(self, health_checker):
        """检查函数返回 True 时状态应为 up。"""
        result = health_checker._run_single_check("ok", lambda: True)
        assert result["status"] == "up"
        assert "latency_ms" in result
        assert isinstance(result["latency_ms"], float)

    def test_check_returns_false(self, health_checker):
        """检查函数返回 False 时状态应为 down 且有默认错误消息。"""
        result = health_checker._run_single_check("bad", lambda: False)
        assert result["status"] == "down"
        assert result["error"] == "检查返回不健康状态"

    def test_check_raises_exception(self, health_checker):
        """检查函数抛异常时应捕获并记录错误信息。"""
        def raising_check():
            raise ConnectionError("连接被拒绝")

        result = health_checker._run_single_check("failing", raising_check)
        assert result["status"] == "down"
        assert "ConnectionError" in result["error"]
        assert "连接被拒绝" in result["error"]

    def test_check_returns_health_status_healthy(self, health_checker):
        """HealthStatus(healthy) 应映射为 up。"""
        def check():
            return HealthStatus(name="db", status="healthy", message="OK")

        result = health_checker._run_single_check("db", check)
        assert result["status"] == "up"

    def test_check_returns_health_status_degraded(self, health_checker):
        """HealthStatus(degraded) 应映射为 degraded 且保留消息。"""
        def check():
            return HealthStatus(name="db", status="degraded", message="内存模式")

        result = health_checker._run_single_check("db", check)
        assert result["status"] == "degraded"
        assert result["error"] == "内存模式"

    def test_check_returns_health_status_unhealthy(self, health_checker):
        """HealthStatus(unhealthy) 应映射为 down 且保留消息。"""
        def check():
            return HealthStatus(name="db", status="unhealthy", message="连接失败")

        result = health_checker._run_single_check("db", check)
        assert result["status"] == "down"
        assert result["error"] == "连接失败"

    def test_check_timeout(self):
        """检查函数超时应标记为 down 且错误信息包含超时提示。"""
        checker = HealthChecker(timeout=0.3)

        def slow_check():
            time.sleep(5)
            return True

        result = checker._run_single_check("slow", slow_check)
        assert result["status"] == "down"
        assert "超时" in result["error"]

    def test_check_latency_recorded(self, health_checker):
        """检查结果应包含 latency_ms 字段。"""
        def quick_check():
            return True

        result = health_checker._run_single_check("quick", quick_check)
        assert "latency_ms" in result
        assert result["latency_ms"] >= 0.0


# ==================== _aggregate_status 测试 ====================

class TestAggregateStatus:
    """_aggregate_status 静态方法测试。"""

    def test_empty_checks_returns_healthy(self):
        """无检查项时应返回 healthy。"""
        assert HealthChecker._aggregate_status({}) == "healthy"

    def test_all_up_returns_healthy(self):
        """全部 up 应返回 healthy。"""
        checks = {
            "db": {"status": "up"},
            "api": {"status": "up"},
        }
        assert HealthChecker._aggregate_status(checks) == "healthy"

    def test_all_down_returns_unhealthy(self):
        """全部 down 应返回 unhealthy。"""
        checks = {
            "db": {"status": "down"},
            "api": {"status": "down"},
        }
        assert HealthChecker._aggregate_status(checks) == "unhealthy"

    def test_mixed_up_down_returns_degraded(self):
        """部分 up 部分 down 应返回 degraded。"""
        checks = {
            "db": {"status": "up"},
            "api": {"status": "down"},
        }
        assert HealthChecker._aggregate_status(checks) == "degraded"

    def test_degraded_does_not_count_as_unhealthy(self):
        """degraded 状态不应使总体变为 unhealthy。"""
        checks = {
            "db": {"status": "down"},
            "api": {"status": "down"},
            "cache": {"status": "degraded"},
        }
        # 不是全部 down(有 degraded),所以应为 degraded
        assert HealthChecker._aggregate_status(checks) == "degraded"

    def test_single_up_returns_healthy(self):
        """单项 up 应返回 healthy。"""
        checks = {"only": {"status": "up"}}
        assert HealthChecker._aggregate_status(checks) == "healthy"

    def test_single_down_returns_unhealthy(self):
        """单项 down 应返回 unhealthy。"""
        checks = {"only": {"status": "down"}}
        assert HealthChecker._aggregate_status(checks) == "unhealthy"

    def test_single_degraded_returns_degraded(self):
        """单项 degraded 应返回 degraded。"""
        checks = {"only": {"status": "degraded"}}
        assert HealthChecker._aggregate_status(checks) == "degraded"


# ==================== check_health 集成测试 ====================

class TestCheckHealthIntegration:
    """check_health 完整流程测试。"""

    def test_check_health_all_healthy(self):
        """全部检查通过时总体状态应为 healthy。"""
        checker = HealthChecker(timeout=2.0)
        # 用全通过的检查替换内置检查
        checker._checks.clear()
        checker.register_check("svc1", lambda: True)
        checker.register_check("svc2", lambda: True)
        report = checker.check_health()
        assert report["status"] == "healthy"
        assert "timestamp" in report
        assert len(report["checks"]) == 2
        assert report["checks"]["svc1"]["status"] == "up"

    def test_check_health_degraded(self):
        """部分检查失败时总体状态应为 degraded。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        checker.register_check("good", lambda: True)
        checker.register_check("bad", lambda: False)
        report = checker.check_health()
        assert report["status"] == "degraded"

    def test_check_health_unhealthy(self):
        """全部检查失败时总体状态应为 unhealthy。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        checker.register_check("fail1", lambda: False)
        checker.register_check("fail2", lambda: False)
        report = checker.check_health()
        assert report["status"] == "unhealthy"

    def test_check_health_no_checks_returns_healthy(self):
        """无检查项时应返回 healthy。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        report = checker.check_health()
        assert report["status"] == "healthy"
        assert report["checks"] == {}

    def test_check_health_includes_timestamp(self):
        """健康报告应包含 ISO 格式时间戳。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        checker.register_check("svc", lambda: True)
        report = checker.check_health()
        assert "timestamp" in report
        assert "T" in report["timestamp"]


# ==================== check_database 测试 ====================

class TestCheckDatabase:
    """check_database 内置检查测试。"""

    def test_check_database_memory_mode_degraded(self, health_checker, monkeypatch):
        """数据库路径为 :memory: 时应返回 degraded。"""
        mock_settings = _make_settings(db_path=":memory:")
        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", lambda: mock_settings
        )
        result = health_checker.check_database()
        assert result.status == "degraded"
        assert "内存" in result.message or "未配置" in result.message

    def test_check_database_empty_path_degraded(self, health_checker, monkeypatch):
        """数据库路径为空时应返回 degraded。"""
        mock_settings = _make_settings(db_path="")
        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", lambda: mock_settings
        )
        result = health_checker.check_database()
        assert result.status == "degraded"

    def test_check_database_healthy(self, health_checker, monkeypatch, tmp_path):
        """真实数据库路径应返回 healthy。"""
        db_file = str(tmp_path / "test_health.db")
        # 先创建数据库文件
        conn = sqlite3.connect(db_file)
        conn.close()

        mock_settings = _make_settings(db_path=db_file)
        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", lambda: mock_settings
        )
        result = health_checker.check_database()
        assert result.status == "healthy"

    def test_check_database_exception_unhealthy(self, health_checker, monkeypatch):
        """get_settings 抛异常时应返回 unhealthy。"""
        def raising_get_settings():
            raise RuntimeError("配置加载失败")

        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", raising_get_settings
        )
        result = health_checker.check_database()
        assert result.status == "unhealthy"
        assert "数据库" in result.message or "失败" in result.message

    def test_check_database_connection_error_unhealthy(self, health_checker, monkeypatch, tmp_path):
        """数据库连接失败时应返回 unhealthy。"""
        # 使用一个无效路径(不可写的目录)来触发连接错误
        mock_settings = _make_settings(db_path="/nonexistent_dir/deep/path/db.sqlite")
        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", lambda: mock_settings
        )
        result = health_checker.check_database()
        assert result.status == "unhealthy"


# ==================== check_faiss_index 测试 ====================

class TestCheckFaissIndex:
    """check_faiss_index 内置检查测试。"""

    def test_check_faiss_index_returns_bool(self, health_checker):
        """check_faiss_index 应返回布尔值。"""
        result = health_checker.check_faiss_index()
        assert isinstance(result, bool)

    def test_check_faiss_index_import_error(self, monkeypatch):
        """faiss 未安装时应返回 False。"""
        checker = HealthChecker(timeout=2.0)
        # 模拟 faiss 导入失败
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "faiss":
                raise ImportError("No module named 'faiss'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        result = checker.check_faiss_index()
        assert result is False

    def test_check_faiss_index_exception(self, monkeypatch):
        """faiss 操作异常时应返回 False。"""
        checker = HealthChecker(timeout=2.0)
        # 模拟 faiss 存在但操作抛异常
        mock_faiss = MagicMock()
        mock_faiss.IndexFlatL2.side_effect = RuntimeError("FAISS 内部错误")

        import sys
        monkeypatch.setitem(sys.modules, "faiss", mock_faiss)
        result = checker.check_faiss_index()
        assert result is False


# ==================== check_llm 测试 ====================

class TestCheckLLM:
    """check_llm 内置检查测试。"""

    def test_check_llm_mock_mode(self, health_checker, monkeypatch):
        """mock 模式应返回 True。"""
        mock_settings = _make_settings(llm_mode="mock")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_llm() is True

    def test_check_llm_api_mode_with_config(self, health_checker, monkeypatch):
        """api 模式且配置完整时应返回 True。"""
        mock_settings = _make_settings(
            llm_mode="api",
            llm_api_base="http://localhost:8000",
            llm_api_key="sk-test",
        )
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_llm() is True

    def test_check_llm_api_mode_missing_config(self, health_checker, monkeypatch):
        """api 模式但缺少 api_base 或 api_key 时应返回 False。"""
        mock_settings = _make_settings(
            llm_mode="api",
            llm_api_base="",
            llm_api_key="",
        )
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_llm() is False

    def test_check_llm_api_mode_partial_config(self, health_checker, monkeypatch):
        """api 模式但有 api_base 无 api_key 时应返回 False。"""
        mock_settings = _make_settings(
            llm_mode="api",
            llm_api_base="http://localhost:8000",
            llm_api_key="",
        )
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_llm() is False

    def test_check_llm_config_load_failure(self, health_checker, monkeypatch):
        """配置加载失败(get_settings 抛异常)时应返回 False。"""
        def raising_get_settings():
            raise RuntimeError("配置加载失败")

        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", raising_get_settings
        )
        assert health_checker.check_llm() is False

    def test_check_llm_unknown_mode(self, health_checker, monkeypatch):
        """未知模式应返回 False。"""
        mock_settings = _make_settings(llm_mode="unknown")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_llm() is False


# ==================== check_embedding 测试 ====================

class TestCheckEmbedding:
    """check_embedding 内置检查测试。"""

    def test_check_embedding_mock_mode(self, health_checker, monkeypatch):
        """mock 模式应返回 True。"""
        mock_settings = _make_settings(embedding_mode="mock")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_embedding() is True

    def test_check_embedding_local_mode(self, health_checker, monkeypatch):
        """local 模式应返回 True。"""
        mock_settings = _make_settings(embedding_mode="local")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_embedding() is True

    def test_check_embedding_api_mode_with_config(self, health_checker, monkeypatch):
        """api 模式且配置完整时应返回 True。"""
        mock_settings = _make_settings(
            embedding_mode="api",
            embedding_api_base="http://localhost:9000",
        )
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_embedding() is True

    def test_check_embedding_api_mode_missing_config(self, health_checker, monkeypatch):
        """api 模式但缺少 api_base 时应返回 False。"""
        mock_settings = _make_settings(
            embedding_mode="api",
            embedding_api_base="",
        )
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_embedding() is False

    def test_check_embedding_config_load_failure(self, health_checker, monkeypatch):
        """配置加载失败时应返回 False。"""
        def raising_get_settings():
            raise RuntimeError("配置加载失败")

        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", raising_get_settings
        )
        assert health_checker.check_embedding() is False

    def test_check_embedding_unknown_mode(self, health_checker, monkeypatch):
        """未知模式应返回 False。"""
        mock_settings = _make_settings(embedding_mode="unknown")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        assert health_checker.check_embedding() is False


# ==================== 便捷方法测试 ====================

class TestConvenienceMethods:
    """check_database_health / check_llm_health / _run_named_check 测试。"""

    def test_check_database_health_returns_dict(self, health_checker, monkeypatch):
        """check_database_health 应返回检查结果字典。"""
        mock_settings = _make_settings(db_path=":memory:")
        monkeypatch.setattr(
            "rag_pipeline.config.get_settings", lambda: mock_settings
        )
        result = health_checker.check_database_health()
        assert isinstance(result, dict)
        assert "status" in result
        assert "latency_ms" in result

    def test_check_llm_health_returns_dict(self, health_checker, monkeypatch):
        """check_llm_health 应返回检查结果字典。"""
        mock_settings = _make_settings(llm_mode="mock")
        monkeypatch.setattr(
            "rag_pipeline.config.settings.get_settings", lambda: mock_settings
        )
        result = health_checker.check_llm_health()
        assert isinstance(result, dict)
        assert "status" in result

    def test_check_database_health_uses_registered_check(self, health_checker):
        """check_database_health 应优先使用注册的自定义检查。"""
        health_checker.register_check("database", lambda: True, "自定义数据库检查")
        result = health_checker.check_database_health()
        assert result["status"] == "up"

    def test_check_llm_health_uses_registered_check(self, health_checker):
        """check_llm_health 应优先使用注册的自定义检查。"""
        health_checker.register_check("llm_api", lambda: True, "自定义 LLM 检查")
        result = health_checker.check_llm_health()
        assert result["status"] == "up"

    def test_run_named_check_with_default(self, health_checker):
        """_run_named_check 在未注册时应使用默认检查函数。"""
        # 清除 database 注册,测试默认函数被使用
        health_checker.unregister_check("database")
        result = health_checker._run_named_check(
            "database", lambda: True, "默认数据库检查"
        )
        assert result["status"] == "up"

    def test_check_database_health_down(self, health_checker):
        """注册返回 False 的 database 检查应返回 down。"""
        health_checker.register_check("database", lambda: False)
        result = health_checker.check_database_health()
        assert result["status"] == "down"

    def test_check_llm_health_down(self, health_checker):
        """注册返回 False 的 llm_api 检查应返回 down。"""
        health_checker.register_check("llm_api", lambda: False)
        result = health_checker.check_llm_health()
        assert result["status"] == "down"


# ==================== 全局单例测试 ====================

class TestGlobalChecker:
    """get_health_checker 全局单例测试。"""

    def test_get_health_checker_returns_instance(self, clean_global_checker):
        """get_health_checker 应返回 HealthChecker 实例。"""
        checker = get_health_checker()
        assert isinstance(checker, HealthChecker)

    def test_get_health_checker_singleton(self, clean_global_checker):
        """多次调用应返回同一实例。"""
        checker1 = get_health_checker()
        checker2 = get_health_checker()
        assert checker1 is checker2

    def test_get_health_checker_thread_safe(self, clean_global_checker):
        """多线程并发获取应返回同一实例。"""
        checkers = []
        barrier = threading.Barrier(5)

        def get_checker():
            barrier.wait()
            checkers.append(get_health_checker())

        threads = [threading.Thread(target=get_checker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(checkers) == 5
        assert all(c is checkers[0] for c in checkers)


# ==================== 完整健康报告测试 ====================

class TestHealthReport:
    """健康报告生成与格式验证测试。"""

    def test_report_structure(self):
        """健康报告应包含 status、timestamp、checks 三个顶级键。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        checker.register_check("svc", lambda: True)
        report = checker.check_health()
        assert set(report.keys()) == {"status", "timestamp", "checks"}

    def test_report_check_item_structure(self):
        """每个检查项应包含 status 和 latency_ms。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()
        checker.register_check("svc", lambda: True)
        report = checker.check_health()
        check = report["checks"]["svc"]
        assert "status" in check
        assert "latency_ms" in check

    def test_report_with_failing_check_includes_error(self):
        """失败检查项应包含 error 字段。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()

        def failing():
            raise ValueError("服务不可用")

        checker.register_check("failing", failing)
        report = checker.check_health()
        assert "error" in report["checks"]["failing"]
        assert "服务不可用" in report["checks"]["failing"]["error"]

    def test_report_with_health_status_degraded(self):
        """HealthStatus(degraded) 检查项应在报告中标记为 degraded。"""
        checker = HealthChecker(timeout=2.0)
        checker._checks.clear()

        def degraded_check():
            return HealthStatus(name="svc", status="degraded", message="性能下降")

        checker.register_check("degraded_svc", degraded_check)
        report = checker.check_health()
        assert report["checks"]["degraded_svc"]["status"] == "degraded"
        assert report["status"] == "degraded"
