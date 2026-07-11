# -*- coding: utf-8 -*-
"""
Phase 0 基础设施单元测试
========================
覆盖:配置管理、日志、数据模型、异常体系、通用工具。

运行: pytest rag_pipeline/tests/test_phase0_infra.py -v
"""

import os
import tempfile
from pathlib import Path

import pytest

from rag_pipeline.config import get_settings, reset_settings, setup_logging, get_logger
from rag_pipeline.core import (
    Document, Chunk, Query, RetrievedItem,
    GenerationResult, EvaluationMetrics, PipelineContext,
    RAGPipelineError, ConfigError, DocumentParseError,
    ChunkingError, RetrievalError, RerankingError,
    GenerationError, EvaluationError, ValidationError,
    generate_id, compute_hash, timed, safe_int_convert,
    truncate_text, merge_dicts, validate_non_empty,
    count_tokens_approx,
)


# ==================== 配置模块测试 ====================

class TestSettings:
    """测试全局配置管理。"""

    def setup_method(self):
        """每个测试前重置单例。"""
        reset_settings()

    def test_default_settings(self):
        """默认配置应可正常创建。"""
        settings = get_settings()
        assert settings.chunk_size == 512
        assert settings.llm_mode == "mock"
        assert settings.bm25_top_k == 20
        assert settings.embedding_dim == 384

    def test_singleton(self):
        """get_settings 应返回同一实例。"""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_reset_settings(self):
        """reset 后应创建新实例。"""
        s1 = get_settings()
        reset_settings()
        s2 = get_settings()
        assert s1 is not s2

    def test_ensure_dirs(self):
        """ensure_dirs 应创建目录。"""
        settings = get_settings()
        settings.ensure_dirs()
        assert Path(settings.data_dir).exists()
        assert Path(settings.output_dir).exists()
        assert Path(settings.log_dir).exists()

    def test_to_dict_hides_api_key(self):
        """to_dict 应隐藏 API Key。"""
        settings = get_settings()
        settings.llm_api_key = "secret-key-123"
        snap = settings.to_dict()
        assert snap["llm_api_key"] == "***"

    def test_path_resolution(self):
        """相对路径应解析为绝对路径。"""
        settings = get_settings()
        assert os.path.isabs(settings.data_dir)
        assert os.path.isabs(settings.output_dir)


# ==================== 日志模块测试 ====================

class TestLogging:
    """测试日志配置。"""

    def test_get_logger(self):
        """应返回有效 logger。"""
        logger = get_logger("test")
        assert logger is not None
        assert logger.name == "test"

    def test_setup_logging_idempotent(self):
        """多次调用 setup_logging 不应重复添加 handler。"""
        setup_logging("INFO")
        import logging
        root = logging.getLogger()
        count1 = len(root.handlers)
        setup_logging("DEBUG")
        count2 = len(root.handlers)
        assert count1 == count2


# ==================== 数据模型测试 ====================

class TestDataModels:
    """测试核心数据模型。"""

    def test_document_creation(self):
        """Document 应正确创建并自动生成 ID。"""
        doc = Document(source_path="test.pdf", content="内容", file_type="pdf")
        assert doc.doc_id  # 非空
        assert doc.content == "内容"
        assert doc.file_type == "pdf"
        assert "source_path" in doc.to_dict()

    def test_chunk_creation(self):
        """Chunk 应正确创建。"""
        chunk = Chunk(content="切片内容", doc_id="doc-001", chunk_index=0)
        assert chunk.chunk_id
        assert chunk.doc_id == "doc-001"
        assert chunk.structure_type == "paragraph"  # 默认值

    def test_chunk_serialization(self):
        """Chunk 应支持序列化与反序列化。"""
        original = Chunk(
            content="测试", doc_id="d1", chunk_index=2,
            structure_type="heading", token_count=10,
        )
        d = original.to_dict()
        restored = Chunk.from_dict(d)
        assert restored.content == original.content
        assert restored.doc_id == original.doc_id
        assert restored.chunk_index == original.chunk_index
        assert restored.structure_type == original.structure_type

    def test_query_effective_text(self):
        """Query.effective_text 应优先使用改写版本。"""
        q = Query(text="原始问题")
        assert q.effective_text == "原始问题"
        q.rewritten = "改写后问题"
        assert q.effective_text == "改写后问题"

    def test_retrieved_item(self):
        """RetrievedItem 应正确关联 Chunk。"""
        chunk = Chunk(content="片段")
        item = RetrievedItem(chunk=chunk, score=0.95, source="bm25", rank=1)
        assert item.score == 0.95
        assert item.chunk.content == "片段"

    def test_generation_result(self):
        """GenerationResult 应正确创建。"""
        result = GenerationResult(
            answer="答案", citations=["c1", "c2"], confidence=0.8,
        )
        assert result.answer == "答案"
        assert len(result.citations) == 2
        assert result.confidence == 0.8

    def test_evaluation_metrics_summary(self):
        """EvaluationMetrics.summary 应生成可读摘要。"""
        metrics = EvaluationMetrics(
            faithfulness=0.9, answer_relevancy=0.85,
        )
        summary = metrics.summary()
        assert "忠实度" in summary
        assert "0.9000" in summary

    def test_pipeline_context_timing(self):
        """PipelineContext 应记录阶段耗时。"""
        ctx = PipelineContext()
        ctx.record_timing("preprocessing", 1.23)
        assert ctx.stage_timings["preprocessing"] == 1.23
        assert ctx.to_dict()["num_chunks"] == 0


# ==================== 异常体系测试 ====================

class TestExceptions:
    """测试自定义异常。"""

    def test_root_exception(self):
        """RAGPipelineError 应包含消息与上下文。"""
        err = RAGPipelineError("出错", context={"module": "test"})
        assert "出错" in str(err)
        assert "module=test" in str(err)

    def test_exception_chain(self):
        """异常应支持链式 cause。"""
        original = ValueError("原始错误")
        err = DocumentParseError("解析失败", cause=original)
        assert "根因: ValueError" in str(err)

    def test_subclass_inheritance(self):
        """所有子类应继承自 RAGPipelineError。"""
        for exc_class in [ConfigError, DocumentParseError, ChunkingError,
                          RetrievalError, RerankingError, GenerationError,
                          EvaluationError, ValidationError]:
            assert issubclass(exc_class, RAGPipelineError)


# ==================== 工具函数测试 ====================

class TestUtils:
    """测试通用工具函数。"""

    def test_generate_id_with_prefix(self):
        """带前缀的 ID 应以前缀开头。"""
        uid = generate_id("chunk")
        assert uid.startswith("chunk-")

    def test_generate_id_unique(self):
        """连续生成的 ID 应不同。"""
        ids = {generate_id() for _ in range(100)}
        assert len(ids) == 100

    def test_compute_hash_consistent(self):
        """相同文本的哈希应一致。"""
        assert compute_hash("abc") == compute_hash("abc")

    def test_compute_hash_different(self):
        """不同文本的哈希应不同。"""
        assert compute_hash("abc") != compute_hash("xyz")

    def test_compute_hash_unsupported_algorithm(self):
        """不支持的算法应抛出 ValidationError。"""
        with pytest.raises(ValidationError):
            compute_hash("abc", algorithm="invalid")

    def test_timed_decorator(self):
        """计时装饰器应不改变返回值。"""
        @timed
        def add(a, b):
            return a + b
        assert add(1, 2) == 3

    def test_safe_int_convert_valid(self):
        """合法值应正确转换。"""
        assert safe_int_convert("123") == 123
        assert safe_int_convert(45.6) == 45

    def test_safe_int_convert_invalid(self):
        """非法值应返回默认值。"""
        assert safe_int_convert("abc") == 0
        assert safe_int_convert("abc", default=-1) == -1
        assert safe_int_convert(None) == 0

    def test_truncate_text_short(self):
        """短文本不应截断。"""
        assert truncate_text("短", 100) == "短"

    def test_truncate_text_long(self):
        """长文本应截断并加后缀。"""
        result = truncate_text("abcdefghij", 5)
        assert len(result) == 5
        assert result.endswith("...")

    def test_truncate_text_non_string(self):
        """非字符串应返回空串。"""
        assert truncate_text(123) == ""

    def test_merge_dicts(self):
        """合并字典时 extra 覆盖 base。"""
        result = merge_dicts({"a": 1, "b": 2}, {"b": 3, "c": 4})
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_merge_dicts_none_extra(self):
        """extra 为 None 时应返回 base 的副本。"""
        result = merge_dicts({"a": 1}, None)
        assert result == {"a": 1}

    def test_merge_dicts_no_mutation(self):
        """合并不应修改原字典。"""
        base = {"a": 1}
        merge_dicts(base, {"b": 2})
        assert base == {"a": 1}

    def test_validate_non_empty_string(self):
        """空字符串应抛异常。"""
        with pytest.raises(ValidationError):
            validate_non_empty("", "name")
        with pytest.raises(ValidationError):
            validate_non_empty("   ", "name")

    def test_validate_non_empty_none(self):
        """None 应抛异常。"""
        with pytest.raises(ValidationError):
            validate_non_empty(None)

    def test_validate_non_empty_list(self):
        """空列表应抛异常。"""
        with pytest.raises(ValidationError):
            validate_non_empty([])

    def test_validate_non_empty_valid(self):
        """合法值应原样返回。"""
        assert validate_non_empty("ok") == "ok"

    def test_count_tokens_chinese(self):
        """中文 token 估算应按字符计数。"""
        assert count_tokens_approx("你好世界") == 4

    def test_count_tokens_english(self):
        """英文 token 估算应按空格分词。"""
        assert count_tokens_approx("hello world") == 2

    def test_count_tokens_mixed(self):
        """中英混合应分别计数后求和。"""
        result = count_tokens_approx("hello 世界")
        assert result == 3  # 1 英文词 + 2 中文字

    def test_count_tokens_empty(self):
        """空文本 token 数应为 0。"""
        assert count_tokens_approx("") == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
