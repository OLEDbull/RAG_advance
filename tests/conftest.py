# -*- coding: utf-8 -*-
"""
pytest 全局固件
===============
为所有测试提供共享的 fixture 与路径配置。

位于 tests/ 根目录,pytest 自动发现并应用。
"""

import os
import sys
import pytest

# 确保项目根目录在 Python 路径中,使 `from rag_pipeline.xxx import` 可用
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 指向测试专用配置,与生产 config.yaml 完全隔离
# 测试始终使用 mock/local 模式,不受生产配置影响
_TEST_CONFIG = os.path.join(os.path.dirname(__file__), "test_config.yaml")
os.environ["RAG_CONFIG_PATH"] = _TEST_CONFIG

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
