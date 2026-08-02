# -*- coding: utf-8 -*-
"""
Phase 4 生成层单元测试
======================
覆盖:LLM 生成器、引用溯源器、置信度判断器、生成层编排器。

运行: pytest rag_pipeline/tests/test_phase4_generation.py -v
"""

import pytest

from rag_pipeline.config import setup_logging
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, GenerationResult, GenerationError,
)
from rag_pipeline.generation import (
    BaseLLM, MockLLM, ApiLLM, create_llm,
    CitationTracer, ConfidenceJudge, Generator, generate,
)


@pytest.fixture(scope="module", autouse=True)
def setup_log():
    """模块级日志初始化。"""
    setup_logging("WARNING")


@pytest.fixture
def sample_chunks():
    """测试用切片。"""
    return [
        Chunk(
            content="RAG 是检索增强生成技术,结合了信息检索与文本生成。它通过从知识库检索相关文档,为 LLM 提供事实依据。",
            chunk_id="c0", metadata={"source_path": "rag.md"},
        ),
        Chunk(
            content="BM25 是基于词频与逆文档频率的稀疏检索算法,擅长精确关键词匹配。",
            chunk_id="c1", metadata={"source_path": "bm25.md"},
        ),
        Chunk(
            content="向量检索通过 Embedding 编码计算语义相似度。",
            chunk_id="c2", metadata={"source_path": "vector.md"},
        ),
    ]


@pytest.fixture
def sample_items(sample_chunks):
    """测试用检索结果。"""
    return [
        RetrievedItem(chunk=sample_chunks[0], score=0.95, source="rerank", rank=1),
        RetrievedItem(chunk=sample_chunks[1], score=0.80, source="rerank", rank=2),
        RetrievedItem(chunk=sample_chunks[2], score=0.70, source="rerank", rank=3),
    ]


# ==================== LLM 生成器测试 ====================

class TestMockLLM:
    """测试 Mock LLM 生成器。"""

    def test_generate_basic(self, sample_chunks):
        """应生成非空答案。"""
        llm = MockLLM()
        answer = llm.generate("什么是 RAG?", sample_chunks)
        assert answer
        assert isinstance(answer, str)
        assert len(answer) > 10

    def test_generate_with_citations(self, sample_chunks):
        """Mock 答案应包含引用标记。"""
        llm = MockLLM()
        answer = llm.generate("什么是 RAG?", sample_chunks)
        # Mock 生成应包含 [1] 等引用标记
        assert "[" in answer or "根据" in answer

    def test_generate_empty_context(self):
        """空上下文应返回兜底答案。"""
        llm = MockLLM()
        answer = llm.generate("测试问题", [])
        assert "无法" in answer or "未检索" in answer

    def test_generate_empty_question(self, sample_chunks):
        """空问题应抛异常。"""
        llm = MockLLM()
        with pytest.raises(Exception):
            llm.generate("", sample_chunks)

    def test_prompt_building(self, make_chunk):
        """应正确构建 Prompt。"""
        chunks = [
            make_chunk(
                content="RAG 是检索增强生成技术",
                metadata={"source_path": "rag.md"},
            ),
            make_chunk(
                content="BM25 是稀疏检索算法",
                metadata={"source_path": "bm25.md"},
            ),
        ]
        llm = MockLLM()
        prompt = llm.build_prompt("测试问题", chunks)
        assert "测试问题" in prompt
        assert "[资料1]" in prompt
        assert "rag.md" in prompt

    def test_prompt_empty_context(self):
        """无上下文时 Prompt 应包含提示。"""
        llm = MockLLM()
        prompt = llm.build_prompt("问题", [])
        assert "未检索到" in prompt or "问题" in prompt


class TestCreateLLM:
    """测试 LLM 工厂。"""

    def test_create_mock(self):
        """应创建 MockLLM。"""
        llm = create_llm("mock")
        assert isinstance(llm, MockLLM)

    def test_create_api_without_config(self):
        """API 模式无配置应抛异常。"""
        with pytest.raises(GenerationError):
            create_llm("api")

    def test_create_invalid_mode(self):
        """非法模式应抛异常。"""
        with pytest.raises(GenerationError):
            create_llm("invalid")


# ==================== 引用溯源器测试 ====================

class TestCitationTracer:
    """测试引用溯源器。"""

    def test_trace_basic(self, sample_chunks):
        """应正确解析引用编号。"""
        tracer = CitationTracer()
        answer = "RAG 是检索增强生成[1]。BM25 是检索算法[2]。"
        result = tracer.trace(answer, sample_chunks)
        assert result["citation_count"] == 2
        assert 1 in result["citations"]
        assert 2 in result["citations"]

    def test_trace_multi_citation(self, sample_chunks):
        """应解析多引用标记 [1,2]。"""
        tracer = CitationTracer()
        answer = "RAG 包含多个组件[1,2]。"
        result = tracer.trace(answer, sample_chunks)
        assert 1 in result["citations"]
        assert 2 in result["citations"]

    def test_trace_range_citation(self, sample_chunks):
        """应解析范围引用 [1-3]。"""
        tracer = CitationTracer()
        answer = "RAG 技术[1-3]包含多个组件。"
        result = tracer.trace(answer, sample_chunks)
        assert 1 in result["citations"]
        assert 2 in result["citations"]
        assert 3 in result["citations"]

    def test_trace_out_of_range(self, sample_chunks):
        """越界引用编号应安全处理。"""
        tracer = CitationTracer()
        answer = "引用[99]越界。"
        result = tracer.trace(answer, sample_chunks)
        assert 99 not in result["citation_map"]

    def test_trace_no_citation(self, sample_chunks):
        """无引用标记应返回空引用。"""
        tracer = CitationTracer()
        answer = "这是一段没有引用的答案。"
        result = tracer.trace(answer, sample_chunks)
        assert result["citation_count"] == 0
        assert result["coverage_rate"] == 0.0

    def test_trace_empty_answer(self, sample_chunks):
        """空答案应返回空结果。"""
        tracer = CitationTracer()
        result = tracer.trace("", sample_chunks)
        assert result["citation_count"] == 0

    def test_coverage_rate(self, sample_chunks):
        """覆盖率应正确计算。"""
        tracer = CitationTracer()
        answer = "RAG[1] 是一种技术。"
        result = tracer.trace(answer, sample_chunks)
        # 引用 1 个,共 3 个切片
        assert result["coverage_rate"] == pytest.approx(1/3, abs=0.01)

    def test_cited_and_uncited(self, sample_chunks):
        """应正确分类被引用与未被引用。"""
        tracer = CitationTracer()
        answer = "RAG[1] 和 BM25[2]。"
        result = tracer.trace(answer, sample_chunks)
        assert len(result["cited_chunks"]) == 2
        assert len(result["uncited_chunks"]) == 1

    def test_format_citations(self, sample_chunks):
        """应格式化引用清单。"""
        tracer = CitationTracer()
        answer = "RAG[1]。"
        result = tracer.trace(answer, sample_chunks)
        formatted = tracer.format_citations(result["citation_map"])
        assert "参考文献" in formatted or "[1]" in formatted

    def test_get_citation_list(self, sample_chunks):
        """应获取引用清单列表。"""
        tracer = CitationTracer()
        answer = "RAG[1] 和向量[3]。"
        result = tracer.trace(answer, sample_chunks)
        clist = tracer.get_citation_list(result["citation_map"])
        assert len(clist) == 2
        assert clist[0]["number"] == 1
        assert clist[1]["number"] == 3


# ==================== 置信度判断器测试 ====================

class TestConfidenceJudge:
    """测试置信度判断器。"""

    def test_judge_high_confidence(self, sample_items):
        """高质量答案应有较高置信度。"""
        judge = ConfidenceJudge()
        query = Query(text="什么是 RAG 技术?")
        answer = (
            "RAG 是检索增强生成技术,结合了信息检索与文本生成[1]。"
            "它通过从知识库检索相关文档,为 LLM 提供事实依据,"
            "从而提升生成答案的准确性与可溯源性。"
        )
        result = judge.judge(query, answer, sample_items, citation_count=1)
        assert result["confidence"] > 0.5
        assert result["is_confident"] is True

    def test_judge_low_confidence(self, sample_items):
        """不确定答案应有较低置信度。"""
        judge = ConfidenceJudge()
        query = Query(text="什么是 RAG?")
        answer = "根据现有资料无法回答该问题。"
        result = judge.judge(query, answer, sample_items, citation_count=0)
        assert result["confidence"] < 0.6
        assert "certainty" in result["dimensions"]

    def test_judge_dimensions(self, sample_items):
        """应返回所有维度分数。"""
        judge = ConfidenceJudge()
        query = Query(text="RAG")
        result = judge.judge(query, "测试答案", sample_items, citation_count=1)
        dims = result["dimensions"]
        assert "coverage" in dims
        assert "citation" in dims
        assert "completeness" in dims
        assert "certainty" in dims
        assert "relevance" in dims

    def test_judge_empty_answer(self, sample_items):
        """空答案置信度应低。"""
        judge = ConfidenceJudge()
        query = Query(text="测试")
        result = judge.judge(query, "", sample_items, citation_count=0)
        assert result["confidence"] < 0.5

    def test_judge_no_retrieval(self):
        """无检索结果置信度应低。"""
        judge = ConfidenceJudge()
        query = Query(text="测试")
        result = judge.judge(query, "答案", [], citation_count=0)
        assert result["confidence"] < 0.5

    def test_judge_reasoning(self, sample_items):
        """应包含可读评估说明。"""
        judge = ConfidenceJudge()
        query = Query(text="RAG")
        result = judge.judge(query, "测试答案", sample_items, citation_count=1)
        assert isinstance(result["reasoning"], str)
        assert len(result["reasoning"]) > 0

    def test_invalid_threshold(self):
        """非法阈值应抛异常。"""
        with pytest.raises(GenerationError):
            ConfidenceJudge(threshold=1.5)
        with pytest.raises(GenerationError):
            ConfidenceJudge(threshold=-0.1)

    def test_completeness_short_answer(self):
        """过短答案充实度应低。"""
        judge = ConfidenceJudge()
        score = judge._score_completeness("短")
        assert score < 0.3

    def test_completeness_long_answer(self):
        """长答案充实度应高。"""
        judge = ConfidenceJudge()
        long_answer = "这是一段足够长的答案文本," + "内容详细" * 50
        score = judge._score_completeness(long_answer)
        assert score > 0.8

    def test_certainty_with_signals(self):
        """包含不确定信号的确定性应低。"""
        judge = ConfidenceJudge()
        score = judge._score_certainty("根据现有资料无法回答")
        assert score < 0.8

    def test_certainty_without_signals(self):
        """无不确定信号的确定性应高。"""
        judge = ConfidenceJudge()
        score = judge._score_certainty("RAG 是检索增强生成技术。")
        assert score == 1.0


# ==================== 生成层编排器测试 ====================

class TestGenerator:
    """测试生成层编排器。"""

    def test_generate_full_pipeline(self, sample_items):
        """应完成完整生成流程。"""
        generator = Generator()
        query = Query(text="什么是 RAG 技术?")
        result = generator.generate(query, sample_items)

        assert isinstance(result, GenerationResult)
        assert result.answer
        assert result.confidence > 0
        assert result.query == query
        assert len(result.retrieved_items) > 0

    def test_generate_empty_query(self, sample_items):
        """空查询应抛异常。"""
        generator = Generator()
        with pytest.raises(GenerationError):
            generator.generate(Query(text=""), sample_items)

    def test_generate_empty_items(self):
        """空检索结果应仍能生成(兜底)。"""
        generator = Generator()
        query = Query(text="测试问题")
        result = generator.generate(query, [])
        assert result.answer
        assert "无法" in result.answer or "未检索" in result.answer

    def test_generate_metadata(self, sample_items):
        """结果应包含完整元数据。"""
        generator = Generator()
        query = Query(text="RAG")
        result = generator.generate(query, sample_items)
        assert "llm_mode" in result.metadata
        assert "citation_count" in result.metadata
        assert "is_confident" in result.metadata
        assert "confidence_dimensions" in result.metadata

    def test_generate_citations(self, sample_items):
        """结果应包含引用列表。"""
        generator = Generator()
        query = Query(text="什么是 RAG?")
        result = generator.generate(query, sample_items)
        assert isinstance(result.citations, list)

    def test_generate_simple(self, sample_chunks):
        """简化接口应返回答案文本。"""
        generator = Generator()
        query = Query(text="RAG")
        answer = generator.generate_simple(query, sample_chunks)
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_llm_mode_property(self):
        """应能查询 LLM 模式。"""
        generator = Generator()
        assert "LLM" in generator.llm_mode or "Mock" in generator.llm_mode

    def test_convenience_function(self, sample_items):
        """便捷函数应工作。"""
        query = Query(text="RAG")
        result = generate(query, sample_items)
        assert isinstance(result, GenerationResult)
        assert result.answer

    def test_context_chunk_limit(self, sample_items):
        """应限制上下文切片数量。"""
        generator = Generator()
        generator.max_context_chunks = 2
        query = Query(text="RAG")
        result = generator.generate(query, sample_items)
        assert len(result.retrieved_items) <= 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
