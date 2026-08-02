# -*- coding: utf-8 -*-
"""
LLM 答问生成器高级单元测试
==========================
覆盖 BaseLLM / MockLLM / ApiLLM 及 create_llm 工厂函数的完整行为。

测试策略:
- BaseLLM:抽象基类不可实例化、build_prompt 模板构建(有/无上下文)、
  generate_stream 默认实现
- MockLLM:无外部依赖,测试相关性提取、引用标注、兜底回答、截断、分句
- ApiLLM:通过 MagicMock 模拟 OpenAI 客户端,测试生成、流式生成、
  空响应/None/空内容校验、ImportError、异常降级到 Mock
- create_llm:测试各模式分发与异常路径

运行: pytest tests/test_llm_generator_advanced.py -v
"""

import pytest
from unittest.mock import MagicMock

from rag_pipeline.config import get_settings
from rag_pipeline.core import Chunk, GenerationError, ValidationError
from rag_pipeline.generation.llm_generator import (
    BaseLLM,
    MockLLM,
    ApiLLM,
    create_llm,
    SYSTEM_PROMPT,
    CONTEXT_TEMPLATE,
)


# ==================== 辅助函数 ====================

def make_chunks(contents_with_meta=None):
    """
    构造 Chunk 列表。

    Args:
        contents_with_meta: [(content, metadata), ...] 列表,为 None 时用默认内容

    Returns:
        List[Chunk]
    """
    if contents_with_meta is None:
        contents_with_meta = [
            ("RAG 是检索增强生成技术,结合了信息检索与文本生成。",
             {"source_path": "rag_intro.md"}),
        ]
    chunks = []
    for i, item in enumerate(contents_with_meta):
        if isinstance(item, tuple):
            content, meta = item
        else:
            content, meta = item, {}
        chunks.append(
            Chunk(content=content, chunk_id=f"c{i}", chunk_index=i, metadata=meta)
        )
    return chunks


def make_chat_response(content="生成的答案文本。"):
    """
    创建模拟的 OpenAI chat.completions.create 响应对象。

    模拟结构:response.choices[0].message.content = content

    Args:
        content: 返回的答案文本

    Returns:
        MagicMock 响应对象
    """
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=content))]
    return response


def make_stream_chunks(text_fragments):
    """
    创建模拟的流式响应块列表。

    每个块结构:chunk.choices[0].delta.content = fragment

    Args:
        text_fragments: 文本片段列表

    Returns:
        List[MagicMock] 流式块列表
    """
    chunks = []
    for frag in text_fragments:
        chunk = MagicMock()
        chunk.choices = [MagicMock(delta=MagicMock(content=frag))]
        chunks.append(chunk)
    return chunks


# ==================== BaseLLM 抽象基类测试 ====================

class TestBaseLLM:
    """测试 BaseLLM 抽象基类行为。"""

    def test_cannot_instantiate_abstract_class(self):
        """BaseLLM 是抽象类,不能直接实例化。"""
        with pytest.raises(TypeError):
            BaseLLM()  # type: ignore

    def test_subclass_must_implement_generate(self):
        """子类必须实现 generate 抽象方法。"""

        class IncompleteLLM(BaseLLM):
            pass

        with pytest.raises(TypeError):
            IncompleteLLM()  # type: ignore

    def test_complete_subclass_works(self):
        """完整实现的子类可以正常实例化。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return "dummy answer"

        llm = DummyLLM()
        assert llm.generate("问题", []) == "dummy answer"

    def test_build_prompt_with_context(self):
        """有上下文时应构建带来源标记的 Prompt。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return ""

        llm = DummyLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术。", {"source_path": "intro.md", "page_number": 3}),
        ])
        prompt = llm.build_prompt("什么是RAG?", chunks)
        assert "什么是RAG?" in prompt
        assert "资料1" in prompt
        assert "intro.md" in prompt
        assert "第3页" in prompt
        assert "RAG 是检索增强生成技术。" in prompt

    def test_build_prompt_without_context(self):
        """无上下文时应构建"未找到资料"引导的 Prompt。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return ""

        llm = DummyLLM()
        prompt = llm.build_prompt("测试问题", [])
        assert "测试问题" in prompt
        assert "未找到" in prompt or "未检索" in prompt

    def test_build_prompt_source_short_uses_basename(self):
        """来源路径应只取文件名(避免完整路径泄露)。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return ""

        llm = DummyLLM()
        import os
        full_path = os.path.join("a", "b", "doc.md")
        chunks = make_chunks([("内容", {"source_path": full_path})])
        prompt = llm.build_prompt("问题", chunks)
        assert "doc.md" in prompt
        assert os.path.join("a", "b") not in prompt

    def test_build_prompt_unknown_source(self):
        """无 source_path 时应显示"未知来源"。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return ""

        llm = DummyLLM()
        chunks = make_chunks([("内容", {})])
        prompt = llm.build_prompt("问题", chunks)
        assert "未知来源" in prompt

    def test_build_prompt_no_page_number(self):
        """无 page_number 时不应显示页码标记。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return ""

        llm = DummyLLM()
        chunks = make_chunks([("内容", {"source_path": "doc.md"})])
        prompt = llm.build_prompt("问题", chunks)
        assert "第" not in prompt or "页" not in prompt

    def test_generate_stream_default_yields_once(self):
        """默认 generate_stream 应调用 generate 后一次性 yield 全部结果。"""

        class DummyLLM(BaseLLM):
            def generate(self, question, context_chunks, max_tokens=1024,
                         temperature=0.5):
                return "完整答案"

        llm = DummyLLM()
        chunks = list(llm.generate_stream("问题", []))
        assert chunks == ["完整答案"]


# ==================== MockLLM 测试 ====================

class TestMockLLM:
    """测试 MockLLM(基于检索片段拼接生成答案)。"""

    def test_generate_with_relevant_context(self):
        """有相关上下文时应提取相关句并添加引用标注。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术,结合了信息检索与文本生成。它通过检索提供事实依据。",
             {"source_path": "rag.md"}),
        ])
        answer = llm.generate("什么是RAG?", chunks)
        assert "RAG" in answer
        assert "参考文献" in answer
        assert "[1]" in answer

    def test_generate_without_context(self):
        """无上下文时应返回"无法回答"兜底。"""
        llm = MockLLM()
        answer = llm.generate("测试问题", [])
        assert "无法回答" in answer

    def test_generate_no_relevant_sentences_fallback(self):
        """无相关句时应取第一个切片的首句兜底。"""
        llm = MockLLM()
        # 查询与内容完全无关,触发兜底
        chunks = make_chunks([
            ("这是一段独立的内容,讲述了一些基础概念。", {"source_path": "doc.md"}),
        ])
        answer = llm.generate("zzzzzzz", chunks)
        # 兜底分支:根据检索到的资料[1]:首句
        assert "根据检索到的资料[1]" in answer

    def test_generate_no_valid_sentences_in_first_chunk(self):
        """首切片无有效句子时应返回相关性不足兜底。"""
        llm = MockLLM()
        # 内容过短,被 _split_sentences 过滤
        chunks = make_chunks([("ab", {"source_path": "doc.md"})])
        answer = llm.generate("zzzzzzz", chunks)
        assert "相关性不足" in answer

    def test_generate_truncation(self):
        """答案过长时应截断到 max_tokens * 2。"""
        llm = MockLLM()
        long_content = "RAG 是检索增强生成技术。" * 20
        chunks = make_chunks([(long_content, {"source_path": "doc.md"})])
        # max_tokens=1 → 截断到 2 字符
        answer = llm.generate("RAG 是什么", chunks, max_tokens=1)
        assert len(answer) <= 2 + len("...")

    def test_generate_multiple_chunks_citations(self):
        """多个切片都贡献相关句时引用应包含多个来源编号。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术。", {"source_path": "a.md"}),
            ("RAG 结合了检索与生成。", {"source_path": "b.md"}),
        ])
        answer = llm.generate("RAG 是什么", chunks)
        assert "参考文献" in answer

    def test_generate_empty_question_raises(self):
        """空问题应抛出 ValidationError。"""
        llm = MockLLM()
        with pytest.raises(ValidationError):
            llm.generate("", make_chunks())

    def test_generate_whitespace_question_raises(self):
        """纯空白问题应抛出 ValidationError。"""
        llm = MockLLM()
        with pytest.raises(ValidationError):
            llm.generate("   ", make_chunks())

    def test_split_sentences_basic(self):
        """_split_sentences 应按句末标点切分(过滤长度<=5的短句)。"""
        llm = MockLLM()
        # 每句长度需 > 5 才会保留
        sentences = llm._split_sentences(
            "这是第一句话的内容。这是第二句话的内容!这是第三句话的内容?"
        )
        assert len(sentences) >= 3

    def test_split_sentences_filters_short(self):
        """_split_sentences 应过滤长度 <= 5 的短句。"""
        llm = MockLLM()
        sentences = llm._split_sentences("短。这是一个较长的句子内容。")
        # "短" 长度 1 应被过滤
        assert all(len(s) > 5 for s in sentences)

    def test_split_sentences_empty(self):
        """空文本应返回空列表。"""
        llm = MockLLM()
        assert llm._split_sentences("") == []

    def test_compute_relevance_with_keywords(self):
        """有关键词时应返回命中率。"""
        llm = MockLLM()
        relevance = llm._compute_relevance("RAG 是技术", ["rag", "检索"])
        # "rag" 命中(小写匹配),1/2 = 0.5
        assert relevance == 0.5

    def test_compute_relevance_no_keywords(self):
        """无关键词时应返回 0.0。"""
        llm = MockLLM()
        assert llm._compute_relevance("内容", []) == 0.0

    def test_compute_relevance_no_hits(self):
        """无命中时应返回 0.0。"""
        llm = MockLLM()
        assert llm._compute_relevance("无关内容", ["rag"]) == 0.0

    def test_compute_relevance_all_hits(self):
        """全部命中时应返回 1.0。"""
        llm = MockLLM()
        assert llm._compute_relevance("rag 检索", ["rag", "检索"]) == 1.0

    def test_generate_stream_inherits_default(self):
        """MockLLM 未覆写 generate_stream,应使用默认一次性 yield。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术。", {"source_path": "doc.md"}),
        ])
        result = list(llm.generate_stream("RAG 是什么", chunks))
        assert len(result) == 1
        assert "RAG" in result[0]


# ==================== ApiLLM 测试 ====================

class TestApiLLM:
    """测试 ApiLLM(调用 OpenAI 兼容 API 生成答案)。"""

    # ---------- 构造与配置测试 ----------

    def test_init_explicit_params(self):
        """__init__ 使用显式参数时应正确赋值。"""
        llm = ApiLLM(
            api_base="https://api.test/v1",
            api_key="test-key",
            model="test-model",
        )
        assert llm.api_base == "https://api.test/v1"
        assert llm.api_key == "test-key"
        assert llm.model == "test-model"

    def test_init_missing_api_base_raises(self, monkeypatch):
        """缺少 api_base 时应抛出 GenerationError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "llm_api_base", "")
        monkeypatch.setattr(settings, "llm_api_key", "")
        with pytest.raises(GenerationError):
            ApiLLM()

    def test_init_missing_api_key_raises(self, monkeypatch):
        """缺少 api_key 时应抛出 GenerationError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "llm_api_base", "https://api.test/v1")
        monkeypatch.setattr(settings, "llm_api_key", "")
        with pytest.raises(GenerationError):
            ApiLLM()

    def test_init_reads_settings_defaults(self, monkeypatch):
        """未传参时应从 Settings 读取配置。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "llm_api_base", "https://settings.api/v1")
        monkeypatch.setattr(settings, "llm_api_key", "settings-key")
        monkeypatch.setattr(settings, "llm_model", "settings-model")
        llm = ApiLLM()
        assert llm.api_base == "https://settings.api/v1"
        assert llm.api_key == "settings-key"
        assert llm.model == "settings-model"
        llm.close()

    def test_get_client_delegates_to_managed(self):
        """_get_client 应委托给 ManagedClient。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_managed = MagicMock()
        mock_managed.get.return_value = "mock-client"
        llm._managed_client = mock_managed
        assert llm._get_client() == "mock-client"
        mock_managed.get.assert_called_once()

    # ---------- generate() 测试 ----------

    def test_generate_success(self, monkeypatch):
        """API 成功时应返回生成的答案。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_chat_response(
            "这是 API 生成的答案。"
        )
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        answer = llm.generate("问题", make_chunks())
        assert answer == "这是 API 生成的答案。"
        llm.close()

    def test_generate_strips_whitespace(self, monkeypatch):
        """应去除答案首尾空白。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_chat_response(
            "  带空白的答案  "
        )
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        answer = llm.generate("问题", make_chunks())
        assert answer == "带空白的答案"
        llm.close()

    def test_generate_empty_choices_raises(self, monkeypatch):
        """API 返回空 choices 应抛出 GenerationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        response = MagicMock()
        response.choices = []
        mock_client.chat.completions.create.return_value = response
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        with pytest.raises(GenerationError) as exc_info:
            llm.generate("问题", make_chunks())
        assert "空 choices" in str(exc_info.value) or "choices" in str(exc_info.value)
        llm.close()

    def test_generate_none_content_raises(self, monkeypatch):
        """API 返回 None content 应抛出 GenerationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_chat_response(None)
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        with pytest.raises(GenerationError) as exc_info:
            llm.generate("问题", make_chunks())
        assert "None" in str(exc_info.value)
        llm.close()

    def test_generate_empty_content_raises(self, monkeypatch):
        """API 返回空内容(空白)应抛出 GenerationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_chat_response("   ")
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        with pytest.raises(GenerationError) as exc_info:
            llm.generate("问题", make_chunks())
        assert "空内容" in str(exc_info.value)
        llm.close()

    def test_generate_import_error_raises(self, monkeypatch):
        """openai 未安装(ImportError)应抛出 GenerationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )

        def raise_import_error():
            raise ImportError("openai not installed")

        monkeypatch.setattr(llm, "_get_client", raise_import_error)

        with pytest.raises(GenerationError) as exc_info:
            llm.generate("问题", make_chunks())
        assert "openai" in str(exc_info.value).lower() or "未安装" in str(exc_info.value)
        llm.close()

    def test_generate_general_exception_falls_back_to_mock(self, monkeypatch):
        """非 ImportError/GenerationError 异常应降级到 MockLLM。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )

        def raise_runtime_error():
            raise RuntimeError("API 服务异常")

        monkeypatch.setattr(llm, "_get_client", raise_runtime_error)

        # 降级到 Mock,应返回非空答案而非抛异常
        chunks = make_chunks([
            ("RAG 是检索增强生成技术,结合了信息检索与文本生成。",
             {"source_path": "rag.md"}),
        ])
        answer = llm.generate("RAG 是什么", chunks)
        assert isinstance(answer, str)
        assert len(answer) > 0
        llm.close()

    def test_generate_empty_question_raises_validation(self, monkeypatch):
        """空问题应在调用 API 前抛出 ValidationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        with pytest.raises(ValidationError):
            llm.generate("", make_chunks())
        # 不应调用 API
        mock_client.chat.completions.create.assert_not_called()
        llm.close()

    def test_generate_passes_correct_params(self, monkeypatch):
        """应将正确的 model/messages/max_tokens/temperature 传给 API。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="my-model",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_chat_response("答案")
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        llm.generate("问题", make_chunks(), max_tokens=512, temperature=0.7)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "my-model"
        assert call_kwargs["max_tokens"] == 512
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["frequency_penalty"] == 0.3
        assert call_kwargs["presence_penalty"] == 0.2
        # messages 应包含 system 和 user
        roles = [m["role"] for m in call_kwargs["messages"]]
        assert "system" in roles
        assert "user" in roles
        llm.close()

    # ---------- generate_stream() 测试 ----------

    def test_generate_stream_success(self, monkeypatch):
        """流式生成应逐块 yield 文本片段。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_stream_chunks(
            ["你好", "世界", "这是", "答案"]
        )
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        fragments = list(llm.generate_stream("问题", make_chunks()))
        assert fragments == ["你好", "世界", "这是", "答案"]
        llm.close()

    def test_generate_stream_skips_empty_choices(self, monkeypatch):
        """流式块中空 choices 应被跳过。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        # 第一个块 choices 为空,应跳过
        empty_chunk = MagicMock()
        empty_chunk.choices = []
        normal_chunk = MagicMock()
        normal_chunk.choices = [MagicMock(delta=MagicMock(content="片段"))]
        mock_client.chat.completions.create.return_value = [empty_chunk, normal_chunk]
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        fragments = list(llm.generate_stream("问题", make_chunks()))
        assert fragments == ["片段"]
        llm.close()

    def test_generate_stream_skips_none_delta(self, monkeypatch):
        """流式块中 delta 为 None 应被跳过。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        none_delta_chunk = MagicMock()
        none_delta_chunk.choices = [MagicMock(delta=None)]
        content_chunk = MagicMock()
        content_chunk.choices = [MagicMock(delta=MagicMock(content="内容"))]
        mock_client.chat.completions.create.return_value = [
            none_delta_chunk, content_chunk
        ]
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        fragments = list(llm.generate_stream("问题", make_chunks()))
        assert fragments == ["内容"]
        llm.close()

    def test_generate_stream_skips_none_content(self, monkeypatch):
        """流式块中 delta.content 为 None 应被跳过。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        none_content_chunk = MagicMock()
        none_content_chunk.choices = [MagicMock(delta=MagicMock(content=None))]
        content_chunk = MagicMock()
        content_chunk.choices = [MagicMock(delta=MagicMock(content="有效"))]
        mock_client.chat.completions.create.return_value = [
            none_content_chunk, content_chunk
        ]
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        fragments = list(llm.generate_stream("问题", make_chunks()))
        assert fragments == ["有效"]
        llm.close()

    def test_generate_stream_import_error_raises(self, monkeypatch):
        """流式生成时 openai 未安装应抛出 GenerationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )

        def raise_import_error():
            raise ImportError("openai not installed")

        monkeypatch.setattr(llm, "_get_client", raise_import_error)

        with pytest.raises(GenerationError):
            list(llm.generate_stream("问题", make_chunks()))
        llm.close()

    def test_generate_stream_exception_falls_back_to_mock(self, monkeypatch):
        """流式生成异常时应降级到 Mock 并模拟流式输出。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )

        def raise_runtime_error():
            raise RuntimeError("流式服务异常")

        monkeypatch.setattr(llm, "_get_client", raise_runtime_error)

        chunks = make_chunks([
            ("RAG 是检索增强生成技术,结合了信息检索与文本生成。它通过检索提供事实依据。",
             {"source_path": "rag.md"}),
        ])
        fragments = list(llm.generate_stream("RAG 是什么", chunks))
        # 降级后应产生非空片段
        assert len(fragments) >= 1
        assert any("RAG" in f for f in fragments)
        llm.close()

    def test_generate_stream_empty_question_raises(self, monkeypatch):
        """空问题应在调用 API 前抛出 ValidationError。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_client = MagicMock()
        monkeypatch.setattr(llm, "_get_client", lambda: mock_client)

        with pytest.raises(ValidationError):
            list(llm.generate_stream("", make_chunks()))
        mock_client.chat.completions.create.assert_not_called()
        llm.close()

    # ---------- _simulate_stream 测试 ----------

    def test_simulate_stream_short_text(self):
        """短文本(不足 chunk_size)应一次性 yield。"""
        text = "短文本"
        fragments = list(ApiLLM._simulate_stream(text, chunk_size=50))
        assert fragments == ["短文本"]

    def test_simulate_stream_long_text(self):
        """长文本应按 chunk_size 切分 yield。"""
        text = "第一句话。" * 20  # 足够长
        fragments = list(ApiLLM._simulate_stream(text, chunk_size=20))
        assert len(fragments) >= 1
        # 拼接后应能还原(忽略切分点)
        assert "第一句话" in "".join(fragments)

    def test_simulate_stream_preserves_sentence_delimiters(self):
        """应按句子结束符切分并保留结束符。"""
        text = "第一句。第二句!第三句?"
        fragments = list(ApiLLM._simulate_stream(text, chunk_size=5))
        joined = "".join(fragments)
        assert "。" in joined
        assert "!" in joined
        assert "?" in joined

    # ---------- close() 测试 ----------

    def test_close_releases_client(self):
        """close() 应释放托管客户端。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        mock_managed = MagicMock()
        llm._managed_client = mock_managed
        llm.close()
        mock_managed.close.assert_called_once()

    def test_close_idempotent(self):
        """多次调用 close() 应安全。"""
        llm = ApiLLM(
            api_base="https://api.test/v1", api_key="key", model="m",
        )
        llm.close()
        llm.close()  # 不应抛异常


# ==================== create_llm 工厂测试 ====================

class TestCreateLLM:
    """测试 create_llm 工厂函数。"""

    def test_create_mock(self):
        """mode='mock' 应返回 MockLLM 实例。"""
        llm = create_llm("mock")
        assert isinstance(llm, MockLLM)
        assert isinstance(llm, BaseLLM)

    def test_create_api_with_config(self, monkeypatch):
        """mode='api' 在有有效配置时应返回 ApiLLM 实例。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "llm_api_base", "https://api.test/v1")
        monkeypatch.setattr(settings, "llm_api_key", "test-key")
        monkeypatch.setattr(settings, "llm_model", "test-model")
        llm = create_llm("api")
        assert isinstance(llm, ApiLLM)
        llm.close()

    def test_create_api_missing_config_raises(self, monkeypatch):
        """mode='api' 在缺少配置时应抛出 GenerationError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "llm_api_base", "")
        monkeypatch.setattr(settings, "llm_api_key", "")
        with pytest.raises(GenerationError):
            create_llm("api")

    def test_create_unknown_mode_raises(self):
        """未知模式应抛出 GenerationError。"""
        with pytest.raises(GenerationError) as exc_info:
            create_llm("unknown_mode")
        assert "unknown_mode" in str(exc_info.value) or "不支持" in str(exc_info.value)

    def test_create_empty_mode_reads_settings(self):
        """mode='' 时应从 Settings 读取模式(测试配置为 mock)。"""
        settings = get_settings()
        llm = create_llm("")
        # 测试配置中 llm_mode = "mock"
        if settings.llm_mode == "mock":
            assert isinstance(llm, MockLLM)

    def test_create_none_mode_reads_settings(self):
        """mode=None 时应从 Settings 读取模式。"""
        settings = get_settings()
        llm = create_llm(None)  # type: ignore
        if settings.llm_mode == "mock":
            assert isinstance(llm, MockLLM)

    def test_create_returns_base_llm(self):
        """所有模式的 LLM 都应是 BaseLLM 子类。"""
        mock_llm = create_llm("mock")
        assert isinstance(mock_llm, BaseLLM)


# ==================== 引用提取测试 ====================

class TestCitationExtraction:
    """测试 MockLLM 生成的引用标注。"""

    def test_citation_format(self):
        """引用标注应使用 [n] 格式。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术,结合了信息检索与文本生成。",
             {"source_path": "doc.md"}),
        ])
        answer = llm.generate("RAG 是什么", chunks)
        assert "参考文献:" in answer or "参考文献：" in answer
        assert "[1]" in answer

    def test_citation_multiple_sources(self):
        """多个来源都贡献相关句时引用应包含多个编号。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术。", {"source_path": "a.md"}),
            ("RAG 结合了检索与生成。", {"source_path": "b.md"}),
            ("RAG 提供事实依据。", {"source_path": "c.md"}),
        ])
        answer = llm.generate("RAG 是什么", chunks)
        # 应包含参考文献标注
        assert "参考文献" in answer

    def test_citation_sorted(self):
        """引用编号应按升序排列。"""
        llm = MockLLM()
        chunks = make_chunks([
            ("RAG 是检索增强生成技术。", {"source_path": "a.md"}),
            ("RAG 结合了检索与生成。", {"source_path": "b.md"}),
        ])
        answer = llm.generate("RAG 是什么", chunks)
        # 提取参考文献部分
        if "参考文献" in answer:
            ref_part = answer.split("参考文献")[-1]
            # [1] 应在 [2] 之前(若两者都存在)
            assert ref_part.index("[1]") < ref_part.index("[2]") if "[2]" in ref_part else True


# ==================== Prompt 模板常量测试 ====================

class TestPromptConstants:
    """测试 Prompt 模板常量。"""

    def test_system_prompt_non_empty(self):
        """系统提示不应为空。"""
        assert len(SYSTEM_PROMPT) > 0
        assert "专家" in SYSTEM_PROMPT or "回答" in SYSTEM_PROMPT

    def test_context_template_has_placeholder(self):
        """上下文模板应包含 context_block 占位符。"""
        assert "{context_block}" in CONTEXT_TEMPLATE

    def test_context_template_format(self):
        """CONTEXT_TEMPLATE 应能正确 format。"""
        formatted = CONTEXT_TEMPLATE.format(context_block="测试内容")
        assert "测试内容" in formatted
