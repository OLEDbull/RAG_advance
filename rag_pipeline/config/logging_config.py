# -*- coding: utf-8 -*-
"""
日志配置管理
============
为 RAG 流水线提供统一的日志初始化与获取接口。

特性:
- 控制台 + 文件双输出
- 按模块名隔离 logger,便于分级控制
- 支持配置驱动(日志级别、格式、是否写文件)
- 幂等初始化:多次调用 setup_logging 不会重复添加 handler
"""

import logging
import os
import re
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from .settings import get_settings


# ==================== 日志脱敏过滤器 ====================

#: 需要脱敏的敏感字段名模式(不区分大小写)
_SENSITIVE_KEY_PATTERNS = re.compile(
    r"(api[_-]?key|secret|password|token|bearer|authorization)",
    re.IGNORECASE,
)

#: 敏感值的脱敏替换文本
_MASKED_VALUE = "***REDACTED***"

#: API Key 格式模式(rag_ 开头 + 十六进制)
_API_KEY_VALUE_PATTERN = re.compile(
    r"(rag_[0-9a-f]{8,})",
    re.IGNORECASE,
)

#: Bearer Token 模式
_BEARER_PATTERN = re.compile(
    r"(Bearer\s+)[A-Za-z0-9\-._~+\/]+=*",
    re.IGNORECASE,
)


class SanitizingFilter(logging.Filter):
    """
    日志脱敏过滤器。

    在日志记录写入前,扫描消息中的敏感信息并替换为脱敏文本:
    - API Key 值(rag_xxxx...) → rag_***REDACTED***
    - Bearer Token → Bearer ***REDACTED***
    - key=value 格式中的敏感字段 → key=***REDACTED***

    安装到所有 handler 上,确保日志文件不泄露敏感信息。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._sanitize(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self._sanitize(str(v)) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self._sanitize(str(arg)) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        return True

    @staticmethod
    def _sanitize(text: str) -> str:
        """脱敏文本中的敏感信息。"""
        # 1. 脱敏 API Key 值
        text = _API_KEY_VALUE_PATTERN.sub(
            lambda m: m.group(1)[:4] + "***REDACTED***", text
        )
        # 2. 脱敏 Bearer Token
        text = _BEARER_PATTERN.sub(r"\1***REDACTED***", text)
        # 3. 脱敏 key=value 格式中的敏感字段
        # 匹配: api_key=xxx, api-key: xxx, "password": "xxx" 等
        text = re.sub(
            r'(["\']?(?:api[_-]?key|secret|password|token|authorization)["\']?\s*[:=]\s*["\']?)[^"\',\s\]]+',
            lambda m: m.group(1) + _MASKED_VALUE,
            text,
            flags=re.IGNORECASE,
        )
        return text


# 全局脱敏过滤器实例(单例,所有 handler 共享)
_sanitizing_filter = SanitizingFilter()


# 全局标志:防止重复初始化
_logging_initialized: bool = False
# 模块级锁:保护 _logging_initialized 的检查-then-act 操作,
# 避免多线程并发首次调用重复添加 handler
_logging_lock = threading.Lock()


def setup_logging(level: Optional[str] = None,
                  log_to_file: Optional[bool] = None) -> None:
    """
    初始化全局日志配置。

    幂等操作:首次调用时配置 root logger,后续调用仅调整级别。
    线程安全:使用双重检查锁定模式(double-checked locking),
    保证多线程并发首次调用时只初始化一次,不会重复添加 handler。

    Args:
        level: 日志级别(DEBUG/INFO/WARNING/ERROR),默认从配置读取
        log_to_file: 是否写入文件,默认从配置读取
    """
    global _logging_initialized

    # 快速路径:已初始化时仅更新级别(无锁;bool 读取在 GIL 下原子)
    if _logging_initialized:
        settings = get_settings()
        log_level = level or settings.log_level
        logging.getLogger().setLevel(log_level)
        return

    with _logging_lock:
        # 双重检查:可能在等待锁期间已被其他线程完成初始化
        if _logging_initialized:
            settings = get_settings()
            log_level = level or settings.log_level
            logging.getLogger().setLevel(log_level)
            return

        settings = get_settings()
        log_level = level or settings.log_level
        write_file = log_to_file if log_to_file is not None else settings.log_to_file

        # 是否使用 JSON 结构化日志
        use_json = getattr(settings, 'log_json', False) or os.environ.get("RAG_LOG_JSON", "").lower() in ("true", "1", "yes")

        # 获取 root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)

        # 构建格式化器
        if use_json:
            from rag_pipeline.observability.logger import JsonFormatter
            formatter = JsonFormatter()
        else:
            formatter = logging.Formatter(settings.log_format, datefmt="%Y-%m-%d %H:%M:%S")

        # 控制台 handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(_sanitizing_filter)
        root_logger.addHandler(console_handler)

        # 文件 handler(滚动日志,单文件 50MB,保留 5 个备份)
        if write_file:
            log_dir = Path(settings.log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "rag_pipeline.log"
            file_handler = RotatingFileHandler(
                log_file, maxBytes=50 * 1024 * 1024, backupCount=5, encoding="utf-8",
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(_sanitizing_filter)
            root_logger.addHandler(file_handler)

        # 降低第三方库的日志噪音
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

        _logging_initialized = True
        root_logger.info("日志系统初始化完成 | 级别=%s | 写文件=%s", log_level, write_file)


def get_logger(name: str) -> logging.Logger:
    """
    获取指定模块的 logger。

    建议在各模块顶部调用:get_logger(__name__)

    Args:
        name: logger 名称(通常传 __name__)

    Returns:
        配置好的 Logger 实例
    """
    # 确保日志已初始化(若未手动调用 setup_logging)
    if not _logging_initialized:
        setup_logging()
    return logging.getLogger(name)


def _reset_logging() -> None:
    """
    重置日志系统状态(仅供测试使用)。

    清除初始化标志,移除并关闭 root logger 的所有 handler(释放文件句柄)。
    线程安全:通过 _logging_lock 保护,避免与并发 setup_logging 产生竞争。
    """
    global _logging_initialized
    with _logging_lock:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()  # 关闭 handler 释放底层资源(文件句柄等)
        _logging_initialized = False


if __name__ == "__main__":
    # 模块自测
    setup_logging("DEBUG")
    logger = get_logger("test_module")

    print("\n=== 日志模块自测 ===")
    logger.debug("这是一条 DEBUG 日志")
    logger.info("这是一条 INFO 日志")
    logger.warning("这是一条 WARNING 日志")
    logger.error("这是一条 ERROR 日志")
    print("=== 自测完成(检查控制台与 logs/rag_pipeline.log) ===")
