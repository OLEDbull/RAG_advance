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
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from .settings import get_settings


# 全局标志:防止重复初始化
_logging_initialized: bool = False


def setup_logging(level: Optional[str] = None,
                  log_to_file: Optional[bool] = None) -> None:
    """
    初始化全局日志配置。

    幂等操作:首次调用时配置 root logger,后续调用仅调整级别。

    Args:
        level: 日志级别(DEBUG/INFO/WARNING/ERROR),默认从配置读取
        log_to_file: 是否写入文件,默认从配置读取
    """
    global _logging_initialized

    settings = get_settings()
    log_level = level or settings.log_level
    write_file = log_to_file if log_to_file is not None else settings.log_to_file

    # 获取 root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    if _logging_initialized:
        # 已初始化,仅更新级别
        root_logger.setLevel(log_level)
        return

    # 构建格式化器
    formatter = logging.Formatter(settings.log_format, datefmt="%Y-%m-%d %H:%M:%S")

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件 handler(滚动日志,单文件 5MB,保留 3 个备份)
    if write_file:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "rag_pipeline.log"
        file_handler = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024,
            backupCount=3, encoding="utf-8",
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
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
