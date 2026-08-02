# -*- coding: utf-8 -*-
"""
结构化日志模块
==============
基于标准库 logging 实现 JSON 格式的结构化日志。

特性:
- 每行一个 JSON 对象,便于日志采集系统(ELK/Loki)解析
- 字段: timestamp, level, logger, message, 以及任意 extra 字段
- 上下文注入: 通过 contextvars 在协程/线程间安全传递请求上下文
- 日志轮转: RotatingFileHandler(可选)
- 幂等初始化: 多次调用不重复添加 handler

设计原则:
- 纯标准库实现,零外部依赖
- 上下文通过 contextvars 传递,线程/协程安全
- 异常时降级为普通日志,绝不阻断业务
"""

import json
import logging
import sys
import threading
import contextvars
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

__all__ = [
    "setup_structured_logging",
    "get_logger",
    "log_context",
    "JsonFormatter",
]


# ==================== 上下文变量 ====================

# 使用 contextvars 存储当前日志上下文,保证线程/协程安全
# 每个上下文是一个字典,记录 request_id、user 等字段
# 不使用可变默认值({}),避免跨上下文共享同一个 dict 对象
_log_context: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "rag_log_context", default=None
)

# 全局初始化锁(保护 _logging_initialized 的检查-then-act 操作)
_logging_init_lock = threading.Lock()

# 全局初始化标志
_logging_initialized: bool = False


def _get_context() -> Dict[str, Any]:
    """获取当前日志上下文快照。"""
    try:
        ctx = _log_context.get()
        return dict(ctx) if ctx else {}
    except Exception:
        return {}


def _merge_context(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    合并上下文字段与 extra 字段。

    extra 字段优先级高于上下文字段(同键覆盖)。

    Args:
        extra: 额外字段(可选)

    Returns:
        合并后的字段字典
    """
    ctx = _get_context()
    if extra:
        ctx.update(extra)
    return ctx


# ==================== JSON 格式化器 ====================

class JsonFormatter(logging.Formatter):
    """
    JSON 日志格式化器。

    将每条日志记录格式化为单行 JSON 对象,字段包括:
    - timestamp: ISO 8601 时间戳(含时区)
    - level: 日志级别
    - logger: logger 名称
    - message: 日志消息
    - <context fields>: 来自 log_context 的上下文字段
    - <extra fields>: 来自 logger.info(..., extra={...}) 的附加字段

    异常信息(traceback)以 exc_info 字段输出。
    """

    # 标准库 LogRecord 的内置属性,这些不应出现在 extra 字段中
    _RESERVED_ATTRS = frozenset({
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "taskName",
        "getMessage", "__dict__",
    })

    def format(self, record: logging.LogRecord) -> str:
        """
        格式化日志记录为 JSON 字符串。

        Args:
            record: 日志记录对象

        Returns:
            单行 JSON 字符串
        """
        try:
            # 时间戳: ISO 8601 格式(UTC,毫秒精度)
            dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
            timestamp = dt.isoformat(timespec="milliseconds")

            # 基础字段
            log_entry: Dict[str, Any] = {
                "timestamp": timestamp,
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }

            # 合并上下文字段(来自 log_context)
            ctx = _get_context()
            if ctx:
                log_entry.update(ctx)

            # 提取 extra 字段(LogRecord 中非保留属性)
            for key, value in record.__dict__.items():
                if key not in self._RESERVED_ATTRS and not key.startswith("_"):
                    log_entry[key] = self._safe_serialize(value)

            # 异常信息
            if record.exc_info:
                log_entry["exc_info"] = self.formatException(record.exc_info)
            if record.stack_info:
                log_entry["stack_info"] = self.formatStack(record.stack_info)

            return json.dumps(log_entry, ensure_ascii=False, default=str)
        except Exception:
            # 格式化失败时降级为纯文本,确保日志不丢失
            return json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "level": getattr(record, "levelname", "UNKNOWN"),
                    "logger": getattr(record, "name", "unknown"),
                    "message": getattr(record, "getMessage", lambda: "")(),
                    "error": "日志格式化失败,降级输出",
                },
                ensure_ascii=False,
            )

    @staticmethod
    def _safe_serialize(value: Any) -> Any:
        """
        安全序列化值,确保可被 JSON 编码。

        不可序列化的对象转为字符串表示。

        Args:
            value: 待序列化的值

        Returns:
            可被 JSON 编码的值
        """
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return str(value)


# ==================== 上下文管理器 ====================

@contextmanager
def log_context(**kwargs: Any) -> Iterator[Dict[str, Any]]:
    """
    日志上下文注入器。

    在 with 语句块内,所有日志自动携带指定的上下文字段。
    退出 with 块后自动恢复之前的上下文(支持嵌套)。

    使用 contextvars 实现,保证线程/协程安全。

    用法示例::

        with log_context(request_id="abc-123", user="alice"):
            logger.info("处理请求")  # 日志自动包含 request_id 与 user

            with log_context(operation="search"):
                logger.info("执行搜索")  # 包含 request_id, user, operation

    Args:
        **kwargs: 上下文字段(如 request_id="xxx", user="yyy")

    Yields:
        合并后的上下文字典
    """
    previous = _get_context()
    merged = {**previous, **kwargs}
    token = _log_context.set(merged)
    try:
        yield merged
    finally:
        _log_context.reset(token)


# ==================== 日志初始化 ====================

def setup_structured_logging(
    level: str = "INFO",
    log_to_file: bool = False,
    log_dir: str = "logs",
) -> logging.Logger:
    """
    初始化结构化 JSON 日志系统。

    幂等操作: 首次调用配置 root logger,后续调用仅调整级别。
    控制台始终输出;文件输出可选(RotatingFileHandler)。

    Args:
        level: 日志级别(DEBUG/INFO/WARNING/ERROR/CRITICAL)
        log_to_file: 是否写入文件(默认 False)
        log_dir: 日志目录(默认 "logs"),仅 log_to_file=True 时生效

    Returns:
        配置好的 root logger
    """
    global _logging_initialized

    level_num = _parse_level(level)
    root_logger = logging.getLogger()
    root_logger.setLevel(level_num)

    with _logging_init_lock:
        if _logging_initialized:
            return root_logger

        formatter = JsonFormatter()

        # 控制台 handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level_num)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # 文件 handler(滚动日志: 单文件 10MB,保留 5 个备份)
        if log_to_file:
            try:
                log_path = Path(log_dir)
                log_path.mkdir(parents=True, exist_ok=True)
                log_file = log_path / "rag_pipeline.json.log"
                file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=10 * 1024 * 1024,
                    backupCount=5,
                    encoding="utf-8",
                )
                file_handler.setLevel(level_num)
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)
            except Exception as e:
                # 文件 handler 创建失败,降级为仅控制台输出(输出到 stderr 避免静默失败)
                print(
                    f"[WARNING] 文件日志 handler 创建失败,降级为仅控制台输出: {e}",
                    file=sys.stderr,
                )

        # 降低第三方库的日志噪音
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

        _logging_initialized = True

    root_logger.info(
        "结构化日志系统初始化完成",
        extra={"level": level, "log_to_file": log_to_file},
    )
    return root_logger


def _parse_level(level: str) -> int:
    """
    解析日志级别字符串为 logging 常量。

    Args:
        level: 级别字符串(如 "INFO")

    Returns:
        logging 级别常量
    """
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.CRITICAL,
    }
    return level_map.get(level.upper(), logging.INFO)


def get_logger(name: str) -> logging.Logger:
    """
    获取指定模块的结构化 logger。

    建议在各模块顶部调用: get_logger(__name__)
    若日志系统未初始化,会自动以默认配置初始化。

    Args:
        name: logger 名称(通常传 __name__)

    Returns:
        Logger 实例(日志输出为 JSON 格式)
    """
    global _logging_initialized
    if not _logging_initialized:
        setup_structured_logging()
    return logging.getLogger(name)


def _reset_logging() -> None:
    """
    重置日志系统状态(仅供测试使用)。

    清除初始化标志,移除并关闭 root logger 的所有 handler(释放文件句柄)。
    """
    global _logging_initialized
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()  # 关闭 handler 释放底层资源(文件句柄等)
    _logging_initialized = False


if __name__ == "__main__":
    # ==================== 模块自测 ====================
    import tempfile

    print("=== 结构化日志自测 ===")

    # 使用临时目录测试文件日志
    tmp_dir = tempfile.mkdtemp()
    setup_structured_logging(level="DEBUG", log_to_file=True, log_dir=tmp_dir)
    logger = get_logger("test_module")

    # 普通日志
    logger.info("系统启动")
    logger.debug("调试信息")
    logger.warning("警告信息")

    # 带上下文的日志
    with log_context(request_id="req-001", user="alice"):
        logger.info("处理用户请求")
        logger.info("查询知识库", extra={"query": "RAG是什么", "top_k": 5})

        # 嵌套上下文
        with log_context(operation="retrieval"):
            logger.info("执行检索", extra={"retriever": "bm25"})

    # 退出上下文后,日志不再包含上下文字段
    logger.info("上下文已清除")

    # 异常日志
    try:
        raise ValueError("测试异常")
    except ValueError:
        logger.error("捕获到异常", exc_info=True)

    # 验证文件写入
    log_file = Path(tmp_dir) / "rag_pipeline.json.log"
    if log_file.exists():
        print(f"\n--- 日志文件内容({log_file.name}) ---")
        for line in log_file.read_text(encoding="utf-8").strip().split("\n"):
            parsed = json.loads(line)  # 验证每行都是合法 JSON
            print(json.dumps(parsed, ensure_ascii=False, indent=2))

    # 关闭所有 handler(释放文件句柄,Windows 下必需)
    _reset_logging()

    # 清理临时目录
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n=== 自测完成 ===")
