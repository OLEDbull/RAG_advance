# -*- coding: utf-8 -*-
"""
结构化日志模块高级单元测试
============================
覆盖 ``rag_pipeline/observability/logger.py`` 的完整行为,包括:

- 上下文变量读取与异常降级 (``_get_context``)
- 上下文合并 (``_merge_context``)
- ``JsonFormatter`` 格式化:基础字段、上下文注入、extra 字段、
  异常信息、堆栈信息、不可序列化值、格式化失败降级路径
- ``_safe_serialize`` 安全序列化
- ``log_context`` 上下文管理器:嵌套、合并、恢复、空参数
- ``setup_structured_logging`` 幂等初始化、文件日志、文件创建失败降级
- ``_parse_level`` 级别字符串解析
- ``get_logger`` 自动初始化
- ``_reset_logging`` 状态重置

测试策略:
- 直接构造 ``logging.LogRecord`` 对象,精确控制格式化器输入
- 通过 ``monkeypatch`` 模拟异常路径(如 contextvars 抛错、文件创建失败)
- 使用 ``_reset_logging`` 在每个测试前后重置全局状态,保证隔离

运行: pytest tests/test_logger_advanced.py -v
"""

import json
import logging
import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline.observability import logger as logger_module
from rag_pipeline.observability.logger import (
    JsonFormatter,
    _get_context,
    _merge_context,
    _parse_level,
    _reset_logging,
    get_logger,
    log_context,
    setup_structured_logging,
)


# ==================== 公共 Fixture ====================

@pytest.fixture(autouse=True)
def reset_logging_state():
    """每个测试前后重置日志系统全局状态,确保 _logging_initialized 隔离。"""
    _reset_logging()
    yield
    _reset_logging()


def _make_record(
    name="test.logger",
    level=logging.INFO,
    msg="测试日志消息",
    args=None,
    exc_info=None,
    sinfo=None,
):
    """构造一个 LogRecord 对象用于格式化测试。"""
    return logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=42,
        msg=msg,
        args=args,
        exc_info=exc_info,
        sinfo=sinfo,
    )


# ==================== _get_context 测试 ====================

class TestGetContext:
    """``_get_context`` 上下文快照读取测试。"""

    def test_no_context_returns_empty(self):
        """无上下文时应返回空字典。"""
        assert _get_context() == {}

    def test_with_context_returns_copy(self):
        """存在上下文时应返回其副本。"""
        with log_context(request_id="req-001", user="alice"):
            ctx = _get_context()
            assert ctx == {"request_id": "req-001", "user": "alice"}
            # 修改返回的副本不应影响内部状态
            ctx["request_id"] = "tampered"
            assert _get_context()["request_id"] == "req-001"

    def test_handles_exception_gracefully(self, monkeypatch):
        """contextvars 抛出异常时应降级返回空字典。"""
        fake_ctx_var = MagicMock()
        fake_ctx_var.get.side_effect = RuntimeError("contextvar 不可用")
        monkeypatch.setattr(logger_module, "_log_context", fake_ctx_var)
        assert _get_context() == {}

    def test_context_cleared_after_block(self):
        """退出 log_context 后上下文应被清除。"""
        with log_context(request_id="req-001"):
            assert _get_context() != {}
        assert _get_context() == {}


# ==================== _merge_context 测试 ====================

class TestMergeContext:
    """``_merge_context`` 上下文与 extra 合并测试。"""

    def test_no_context_no_extra(self):
        """无上下文且无 extra 时应返回空字典。"""
        assert _merge_context() == {}

    def test_context_only(self):
        """仅有上下文时应返回上下文字段。"""
        with log_context(request_id="req-001"):
            merged = _merge_context()
            assert merged == {"request_id": "req-001"}

    def test_extra_only(self):
        """无上下文仅有 extra 时应返回 extra 字段。"""
        merged = _merge_context(extra={"key": "value"})
        assert merged == {"key": "value"}

    def test_extra_overrides_context(self):
        """extra 字段应覆盖同名的上下文字段。"""
        with log_context(request_id="req-old", user="alice"):
            merged = _merge_context(extra={"request_id": "req-new", "op": "search"})
            assert merged == {
                "request_id": "req-new",
                "user": "alice",
                "op": "search",
            }

    def test_extra_none_explicit(self):
        """显式传入 extra=None 时应等同于无 extra。"""
        with log_context(user="bob"):
            merged = _merge_context(extra=None)
            assert merged == {"user": "bob"}


# ==================== JsonFormatter 测试 ====================

class TestJsonFormatter:
    """``JsonFormatter`` JSON 格式化器测试。"""

    def test_basic_fields(self):
        """基础字段(timestamp/level/logger/message)应正确输出。"""
        formatter = JsonFormatter()
        record = _make_record(name="my.module", level=logging.WARNING, msg="警告消息")
        output = formatter.format(record)
        data = json.loads(output)

        assert data["level"] == "WARNING"
        assert data["logger"] == "my.module"
        assert data["message"] == "警告消息"
        assert "timestamp" in data

    def test_timestamp_is_iso8601(self):
        """时间戳应为 ISO 8601 格式(含时区)。"""
        formatter = JsonFormatter()
        record = _make_record()
        output = formatter.format(record)
        data = json.loads(output)

        ts = data["timestamp"]
        # 应可被 fromisoformat 解析
        parsed = datetime.fromisoformat(ts)
        assert parsed.tzinfo is not None

    def test_message_with_args(self):
        """带参数的日志消息应正确格式化。"""
        formatter = JsonFormatter()
        record = _make_record(msg="用户 %s 执行了 %s", args=("alice", "查询"))
        output = formatter.format(record)
        data = json.loads(output)
        assert data["message"] == "用户 alice 执行了 查询"

    def test_context_fields_injected(self):
        """上下文字段应注入到日志条目中。"""
        formatter = JsonFormatter()
        record = _make_record()
        with log_context(request_id="req-123", user="bob"):
            output = formatter.format(record)
        data = json.loads(output)
        assert data["request_id"] == "req-123"
        assert data["user"] == "bob"

    def test_extra_fields_included(self):
        """LogRecord 中的非保留属性应作为 extra 字段输出。"""
        formatter = JsonFormatter()
        record = _make_record()
        record.custom_field = "custom_value"
        record.numeric_field = 42
        output = formatter.format(record)
        data = json.loads(output)
        assert data["custom_field"] == "custom_value"
        assert data["numeric_field"] == 42

    def test_reserved_attrs_excluded(self):
        """保留属性(如 name/levelname/lineno)不应出现在 extra 字段中。"""
        formatter = JsonFormatter()
        record = _make_record()
        output = formatter.format(record)
        data = json.loads(output)
        # 这些是保留属性,不应作为顶层 extra 字段出现
        for reserved in ("pathname", "filename", "lineno", "module", "funcName",
                         "thread", "threadName", "process", "processName"):
            assert reserved not in data, f"保留属性 {reserved} 不应出现在输出中"

    def test_private_attrs_excluded(self):
        """以下划线开头的属性不应出现在 extra 字段中。"""
        formatter = JsonFormatter()
        record = _make_record()
        record._private_field = "secret"
        output = formatter.format(record)
        data = json.loads(output)
        assert "_private_field" not in data

    def test_exc_info_included(self):
        """异常信息应以 exc_info 字段输出。"""
        formatter = JsonFormatter()
        try:
            raise ValueError("测试异常信息")
        except ValueError:
            exc_info = sys.exc_info()
        record = _make_record(exc_info=exc_info)
        output = formatter.format(record)
        data = json.loads(output)
        assert "exc_info" in data
        assert "ValueError" in data["exc_info"]
        assert "测试异常信息" in data["exc_info"]

    def test_stack_info_included(self):
        """堆栈信息应以 stack_info 字段输出。"""
        formatter = JsonFormatter()
        record = _make_record(sinfo="Stack trace line 1\nStack trace line 2")
        output = formatter.format(record)
        data = json.loads(output)
        assert "stack_info" in data
        assert "Stack trace" in data["stack_info"]

    def test_non_serializable_extra_via_safe_serialize(self):
        """不可 JSON 序列化的 extra 值应通过 _safe_serialize 转为字符串。"""
        formatter = JsonFormatter()
        record = _make_record()
        record.unserializable = object()
        output = formatter.format(record)
        data = json.loads(output)
        # 不可序列化的对象应被转为字符串表示
        assert "unserializable" in data
        assert isinstance(data["unserializable"], str)

    def test_format_fallback_on_exception(self, monkeypatch):
        """格式化内部异常时应降级输出含 error 字段的 JSON。"""
        # 让 _get_context 抛出异常,触发 format 的 except 分支
        monkeypatch.setattr(
            logger_module, "_get_context",
            MagicMock(side_effect=RuntimeError("模拟格式化失败")),
        )
        formatter = JsonFormatter()
        record = _make_record(name="fallback.module", level=logging.ERROR, msg="降级测试")
        output = formatter.format(record)
        data = json.loads(output)

        assert "error" in data
        assert data["level"] == "ERROR"
        assert data["logger"] == "fallback.module"
        assert data["message"] == "降级测试"

    def test_ensure_ascii_false(self):
        """输出 JSON 应保持中文字符(ensure_ascii=False)。"""
        formatter = JsonFormatter()
        record = _make_record(msg="中文消息内容")
        output = formatter.format(record)
        # ensure_ascii=False 时中文不会被转义为 \uXXXX
        assert "中文消息内容" in output


# ==================== _safe_serialize 测试 ====================

class TestSafeSerialize:
    """``JsonFormatter._safe_serialize`` 安全序列化测试。"""

    def test_serializable_string(self):
        """字符串应原样返回。"""
        assert JsonFormatter._safe_serialize("hello") == "hello"

    def test_serializable_int(self):
        """整数应原样返回。"""
        assert JsonFormatter._safe_serialize(42) == 42

    def test_serializable_list(self):
        """列表应原样返回。"""
        val = [1, 2, 3]
        assert JsonFormatter._safe_serialize(val) == val

    def test_serializable_dict(self):
        """字典应原样返回。"""
        val = {"key": "value"}
        assert JsonFormatter._safe_serialize(val) == val

    def test_serializable_none(self):
        """None 应原样返回。"""
        assert JsonFormatter._safe_serialize(None) is None

    def test_serializable_bool(self):
        """布尔值应原样返回。"""
        assert JsonFormatter._safe_serialize(True) is True

    def test_non_serializable_object(self):
        """不可序列化的对象应转为字符串。"""
        obj = object()
        result = JsonFormatter._safe_serialize(obj)
        assert isinstance(result, str)
        assert "object" in result

    def test_non_serializable_set(self):
        """集合不可被 JSON 序列化,应转为字符串。"""
        result = JsonFormatter._safe_serialize({1, 2, 3})
        assert isinstance(result, str)

    def test_non_serializable_custom_class(self):
        """自定义不可序列化类的实例应转为字符串。"""

        class Custom:
            def __str__(self):
                return "custom_repr"

        result = JsonFormatter._safe_serialize(Custom())
        assert result == "custom_repr"


# ==================== log_context 测试 ====================

class TestLogContext:
    """``log_context`` 上下文管理器测试。"""

    def test_basic_context(self):
        """基本上下文注入。"""
        with log_context(request_id="req-001"):
            assert _get_context() == {"request_id": "req-001"}

    def test_multiple_fields(self):
        """多字段上下文注入。"""
        with log_context(request_id="req-001", user="alice", operation="search"):
            ctx = _get_context()
            assert ctx["request_id"] == "req-001"
            assert ctx["user"] == "alice"
            assert ctx["operation"] == "search"

    def test_context_restored_after_block(self):
        """退出 with 块后上下文应恢复。"""
        with log_context(request_id="req-001"):
            pass
        assert _get_context() == {}

    def test_nested_contexts_merge(self):
        """嵌套上下文应合并字段。"""
        with log_context(request_id="req-001", user="alice"):
            with log_context(operation="search"):
                ctx = _get_context()
                assert ctx == {
                    "request_id": "req-001",
                    "user": "alice",
                    "operation": "search",
                }
            # 内层退出后恢复到外层
            ctx = _get_context()
            assert ctx == {"request_id": "req-001", "user": "alice"}

    def test_nested_overrides_parent(self):
        """内层上下文同名字段应覆盖外层。"""
        with log_context(user="alice"):
            with log_context(user="bob"):
                assert _get_context()["user"] == "bob"
            assert _get_context()["user"] == "alice"

    def test_empty_kwargs(self):
        """无参数调用应正常工作。"""
        with log_context():
            assert _get_context() == {}

    def test_yields_merged_dict(self):
        """应 yield 合并后的上下文字典。"""
        with log_context(request_id="req-001") as ctx:
            assert ctx == {"request_id": "req-001"}

    def test_yields_merged_with_parent(self):
        """嵌套时应 yield 包含父级字段的合并字典。"""
        with log_context(request_id="req-001", user="alice") as outer:
            assert outer == {"request_id": "req-001", "user": "alice"}
            with log_context(operation="search") as inner:
                assert inner == {
                    "request_id": "req-001",
                    "user": "alice",
                    "operation": "search",
                }

    def test_context_restored_even_on_exception(self):
        """with 块内抛出异常时上下文仍应恢复。"""
        with pytest.raises(RuntimeError, match="业务异常"):
            with log_context(request_id="req-001"):
                raise RuntimeError("业务异常")
        assert _get_context() == {}


# ==================== _parse_level 测试 ====================

class TestParseLevel:
    """``_parse_level`` 日志级别解析测试。"""

    @pytest.mark.parametrize("level_str,expected", [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("WARN", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("FATAL", logging.CRITICAL),
    ])
    def test_known_levels(self, level_str, expected):
        """已知级别字符串应映射到正确的 logging 常量。"""
        assert _parse_level(level_str) == expected

    def test_case_insensitive(self):
        """级别字符串应不区分大小写。"""
        assert _parse_level("info") == logging.INFO
        assert _parse_level("Debug") == logging.DEBUG
        assert _parse_level("WARNING") == logging.WARNING

    def test_unknown_level_defaults_to_info(self):
        """未知级别应默认返回 INFO。"""
        assert _parse_level("UNKNOWN") == logging.INFO
        assert _parse_level("trace") == logging.INFO

    def test_empty_string_defaults_to_info(self):
        """空字符串应默认返回 INFO。"""
        assert _parse_level("") == logging.INFO


# ==================== setup_structured_logging 测试 ====================

class TestSetupStructuredLogging:
    """``setup_structured_logging`` 日志系统初始化测试。"""

    def test_returns_root_logger(self):
        """应返回 root logger。"""
        root = setup_structured_logging(level="INFO")
        assert root is logging.getLogger()

    def test_sets_level(self):
        """应设置 root logger 的级别。"""
        root = setup_structured_logging(level="DEBUG")
        assert root.level == logging.DEBUG

    def test_adds_console_handler(self):
        """首次调用应添加控制台 handler。"""
        root = setup_structured_logging(level="INFO")
        assert len(root.handlers) >= 1
        # 应包含 StreamHandler
        has_stream = any(isinstance(h, logging.StreamHandler) for h in root.handlers)
        assert has_stream

    def test_handler_uses_json_formatter(self):
        """添加的 handler 应使用 JsonFormatter。"""
        root = setup_structured_logging(level="INFO")
        # pytest 可能注入自己的 LogCaptureHandler(使用 ColoredLevelFormatter),
        # 因此检查是否存在至少一个使用 JsonFormatter 的 handler
        has_json_formatter = any(
            isinstance(h.formatter, JsonFormatter)
            for h in root.handlers
            if h.formatter is not None
        )
        assert has_json_formatter

    def test_idempotent_no_duplicate_handlers(self):
        """多次调用不应重复添加 handler。"""
        setup_structured_logging(level="INFO")
        first_count = len(logging.getLogger().handlers)

        setup_structured_logging(level="DEBUG")
        second_count = len(logging.getLogger().handlers)

        assert first_count == second_count

    def test_idempotent_updates_level(self):
        """幂等调用应更新级别但不重新初始化。"""
        setup_structured_logging(level="WARNING")
        setup_structured_logging(level="ERROR")
        assert logging.getLogger().level == logging.ERROR

    def test_file_logging_creates_file(self, tmp_path):
        """log_to_file=True 时应创建日志文件。"""
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="DEBUG", log_to_file=True, log_dir=log_dir)

        log_file = tmp_path / "logs" / "rag_pipeline.json.log"
        assert log_file.exists()

    def test_file_logging_writes_json(self, tmp_path):
        """文件日志应为合法的 JSON 格式。"""
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="INFO", log_to_file=True, log_dir=log_dir)
        logger = get_logger("file_test")

        logger.info("文件日志测试消息")
        # 刷新所有 handler 确保写入
        for h in logging.getLogger().handlers:
            h.flush()

        log_file = tmp_path / "logs" / "rag_pipeline.json.log"
        content = log_file.read_text(encoding="utf-8").strip()
        # 每行应为合法 JSON
        for line in content.split("\n"):
            if line.strip():
                data = json.loads(line)
                assert "timestamp" in data
                assert "message" in data

    def test_file_logging_failure_fallback(self, monkeypatch, tmp_path, capsys):
        """文件 handler 创建失败时应降级为仅控制台输出。"""
        # 让 RotatingFileHandler 构造抛出异常
        def fake_handler(*args, **kwargs):
            raise OSError("模拟文件创建失败")

        monkeypatch.setattr(
            logger_module, "RotatingFileHandler", fake_handler
        )
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="INFO", log_to_file=True, log_dir=log_dir)

        # 应仍能正常工作(仅控制台输出)
        root = logging.getLogger()
        assert len(root.handlers) >= 1
        # 应有控制台 handler
        has_stream = any(isinstance(h, logging.StreamHandler) for h in root.handlers)
        assert has_stream
        # 不应有 RotatingFileHandler
        from logging.handlers import RotatingFileHandler as RFH
        has_file = any(isinstance(h, RFH) for h in root.handlers)
        assert not has_file

    def test_third_party_loggers_silenced(self):
        """第三方库(urllib3/sentence_transformers)日志应被降级到 WARNING。"""
        setup_structured_logging(level="DEBUG")
        assert logging.getLogger("urllib3").level == logging.WARNING
        assert logging.getLogger("sentence_transformers").level == logging.WARNING

    def test_log_dir_created_if_not_exists(self, tmp_path):
        """日志目录不存在时应自动创建。"""
        log_dir = str(tmp_path / "deep" / "nested" / "logs")
        setup_structured_logging(level="INFO", log_to_file=True, log_dir=log_dir)
        assert (tmp_path / "deep" / "nested" / "logs").exists()

    def test_initialization_message_logged(self, tmp_path):
        """初始化完成应记录一条日志。"""
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="INFO", log_to_file=True, log_dir=log_dir)

        log_file = tmp_path / "logs" / "rag_pipeline.json.log"
        for h in logging.getLogger().handlers:
            h.flush()
        content = log_file.read_text(encoding="utf-8")
        assert "结构化日志系统初始化完成" in content


# ==================== get_logger 测试 ====================

class TestGetLogger:
    """``get_logger`` 获取 logger 测试。"""

    def test_returns_named_logger(self):
        """应返回指定名称的 logger。"""
        logger = get_logger("my.test.module")
        assert logger.name == "my.test.module"

    def test_auto_initializes_if_not_initialized(self):
        """未初始化时应自动以默认配置初始化。"""
        # 此时 _logging_initialized 应为 False (被 fixture 重置)
        assert logger_module._logging_initialized is False
        logger = get_logger("auto_init_test")
        # 调用后应已自动初始化
        assert logger_module._logging_initialized is True
        # root logger 应有 handler
        assert len(logging.getLogger().handlers) >= 1

    def test_does_not_reinitialize_if_already_initialized(self):
        """已初始化时不应重复初始化。"""
        setup_structured_logging(level="INFO")
        handler_count = len(logging.getLogger().handlers)

        get_logger("another.module")
        # handler 数量不应增加
        assert len(logging.getLogger().handlers) == handler_count


# ==================== _reset_logging 测试 ====================

class TestResetLogging:
    """``_reset_logging`` 状态重置测试。"""

    def test_removes_all_handlers(self):
        """应移除 root logger 的所有 handler。"""
        setup_structured_logging(level="INFO")
        assert len(logging.getLogger().handlers) > 0

        _reset_logging()
        assert len(logging.getLogger().handlers) == 0

    def test_resets_initialization_flag(self):
        """应重置 _logging_initialized 标志为 False。"""
        setup_structured_logging(level="INFO")
        assert logger_module._logging_initialized is True

        _reset_logging()
        assert logger_module._logging_initialized is False

    def test_closes_handlers(self):
        """应关闭被移除的 handler(释放文件句柄等)。"""
        mock_handler = MagicMock(spec=logging.Handler)
        logging.getLogger().addHandler(mock_handler)

        _reset_logging()
        mock_handler.close.assert_called_once()
        assert mock_handler not in logging.getLogger().handlers

    def test_allows_reinitialization_after_reset(self):
        """重置后应能重新初始化。"""
        setup_structured_logging(level="INFO")
        _reset_logging()
        assert len(logging.getLogger().handlers) == 0

        setup_structured_logging(level="DEBUG")
        assert len(logging.getLogger().handlers) >= 1


# ==================== 集成:日志输出验证 ====================

class TestLoggerIntegration:
    """日志输出集成测试(端到端验证 JSON 输出)。"""

    def test_log_output_contains_context_and_extra(self, tmp_path):
        """完整日志应同时包含上下文字段和 extra 字段。"""
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="DEBUG", log_to_file=True, log_dir=log_dir)
        logger = get_logger("integration_test")

        with log_context(request_id="req-int-001", user="integration_user"):
            logger.info(
                "集成测试消息",
                extra={"latency_ms": 42, "status": "ok"},
            )

        for h in logging.getLogger().handlers:
            h.flush()

        log_file = tmp_path / "logs" / "rag_pipeline.json.log"
        content = log_file.read_text(encoding="utf-8")
        # 找到集成测试消息对应的行
        lines = [l for l in content.strip().split("\n") if "集成测试消息" in l]
        assert len(lines) >= 1

        data = json.loads(lines[-1])
        assert data["message"] == "集成测试消息"
        assert data["request_id"] == "req-int-001"
        assert data["user"] == "integration_user"
        assert data["latency_ms"] == 42
        assert data["status"] == "ok"
        assert data["level"] == "INFO"
        assert data["logger"] == "integration_test"

    def test_exception_logged_with_traceback(self, tmp_path):
        """异常日志应包含完整的 traceback 信息。"""
        log_dir = str(tmp_path / "logs")
        setup_structured_logging(level="ERROR", log_to_file=True, log_dir=log_dir)
        logger = get_logger("exc_test")

        try:
            raise ConnectionError("数据库连接失败")
        except ConnectionError:
            logger.error("操作失败", exc_info=True)

        for h in logging.getLogger().handlers:
            h.flush()

        log_file = tmp_path / "logs" / "rag_pipeline.json.log"
        content = log_file.read_text(encoding="utf-8")
        data = json.loads(content.strip().split("\n")[-1])
        assert "exc_info" in data
        assert "ConnectionError" in data["exc_info"]
        assert "数据库连接失败" in data["exc_info"]
