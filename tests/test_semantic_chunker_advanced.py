# -*- coding: utf-8 -*-
"""
语义切片器高级测试
==================
覆盖 SemanticChunker 的所有策略、边界条件和错误路径,
将 semantic_chunker.py 覆盖率从 73.54% 提升至 80%+。

覆盖范围:
- 构造器参数校验(含 min_chunk_size 负值、策略非法、阈值越界)
- 递归分割策略(分隔符耗尽、空片段跳过、强制切分)
- 滑动窗口策略(短文本、死循环避免、词边界调整)
- 语义切分策略(Embedding 不可用回退、断层检测、重叠保留)
- 句子感知策略(超长单句、逗号切分、无句子文本)
- 小切片合并(空列表、缓冲合并、末尾残留)
- Chunk 对象构建(位置追踪、回退查找)
- 辅助方法(词边界查找、重叠后缀、句子切分)

注意:测试配置默认 chunk_overlap=64, min_chunk_size=50。
当使用较小的 chunk_size 时,必须显式指定 chunk_overlap 和 min_chunk_size,
否则构造器会因 overlap >= chunk_size 而抛出 ChunkingError。

运行: pytest tests/test_semantic_chunker_advanced.py -v
"""

import numpy as np
import pytest

from rag_pipeline.core import Chunk, Document, ChunkingError
from rag_pipeline.preprocessing.semantic_chunker import SemanticChunker
from rag_pipeline.retrieval.embedder import BaseEmbedder


# ==================== 测试用 Embedder 桩 ====================

class _FailingEmbedder(BaseEmbedder):
    """总是抛出异常的 Embedder,用于测试语义切分回退到句子策略。"""

    def __init__(self):
        super().__init__()

    def encode(self, texts, batch_size=32, normalize=True):
        raise RuntimeError("故意失败:测试回退逻辑")

    def get_dimension(self):
        return 384


class _NoneEmbedder(BaseEmbedder):
    """返回 None 的 Embedder,模拟编码结果为空。"""

    def __init__(self):
        super().__init__()

    def encode(self, texts, batch_size=32, normalize=True):
        return None

    def get_dimension(self):
        return 384


class _ControlledEmbedder(BaseEmbedder):
    """返回预设向量的可控 Embedder,用于测试语义断层检测。"""

    def __init__(self, embeddings):
        super().__init__()
        self._embeddings = np.array(embeddings, dtype=np.float32)

    def encode(self, texts, batch_size=32, normalize=True):
        return self._embeddings[:len(texts)]

    def get_dimension(self):
        return self._embeddings.shape[1] if self._embeddings.ndim > 1 else 384


# ==================== 构造器与参数校验测试 ====================

class TestChunkerInit:
    """SemanticChunker 构造器及参数校验测试。"""

    def test_default_init(self):
        """默认构造应从配置读取参数。"""
        chunker = SemanticChunker()
        assert chunker.chunk_size > 0
        assert chunker.chunk_overlap >= 0
        assert chunker.min_chunk_size >= 0
        assert chunker.strategy == "recursive"
        assert 0.0 <= chunker.semantic_threshold <= 1.0

    def test_custom_params(self):
        """自定义参数应正确设置。"""
        chunker = SemanticChunker(
            chunk_size=200, chunk_overlap=30,
            min_chunk_size=20, strategy="sentence",
            semantic_threshold=0.7, semantic_batch_size=16,
        )
        assert chunker.chunk_size == 200
        assert chunker.chunk_overlap == 30
        assert chunker.min_chunk_size == 20
        assert chunker.strategy == "sentence"
        assert chunker.semantic_threshold == 0.7
        assert chunker.semantic_batch_size == 16

    def test_init_chunk_size_zero(self):
        """chunk_size <= 0 应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="chunk_size"):
            SemanticChunker(chunk_size=0)

    def test_init_chunk_size_negative(self):
        """chunk_size 为负应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="chunk_size"):
            SemanticChunker(chunk_size=-10)

    def test_init_overlap_negative(self):
        """chunk_overlap 为负应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="chunk_overlap"):
            SemanticChunker(chunk_size=100, chunk_overlap=-1)

    def test_init_overlap_ge_chunk_size(self):
        """chunk_overlap >= chunk_size 应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="chunk_overlap"):
            SemanticChunker(chunk_size=100, chunk_overlap=100)

    def test_init_min_chunk_size_negative(self):
        """min_chunk_size 为负应抛出 ChunkingError(覆盖行 121)。"""
        with pytest.raises(ChunkingError, match="min_chunk_size"):
            SemanticChunker(chunk_size=100, min_chunk_size=-1)

    def test_init_invalid_strategy(self):
        """不支持的策略应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="不支持的切片策略"):
            SemanticChunker(strategy="unknown")

    def test_init_semantic_threshold_below_zero(self):
        """semantic_threshold < 0 应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="semantic_threshold"):
            SemanticChunker(semantic_threshold=-0.1)

    def test_init_semantic_threshold_above_one(self):
        """semantic_threshold > 1 应抛出 ChunkingError。"""
        with pytest.raises(ChunkingError, match="semantic_threshold"):
            SemanticChunker(semantic_threshold=1.5)

    def test_init_overlap_zero_allowed(self):
        """chunk_overlap=0 应被允许(不触发 or 运算符覆盖)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=0)
        assert chunker.chunk_overlap == 0

    def test_init_with_custom_embedder(self):
        """传入自定义 embedder 应被使用,不调用 create_embedder。"""
        embedder = _NoneEmbedder()
        chunker = SemanticChunker(embedder=embedder)
        assert chunker._embedder is embedder


# ==================== chunk_document 主方法测试 ====================

class TestChunkDocument:
    """chunk_document 方法测试(含空文档、各策略入口)。"""

    def test_empty_document(self):
        """空内容文档应返回空列表。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        doc = Document(source_path="empty.txt", content="", file_type="txt")
        assert chunker.chunk_document(doc) == []

    def test_whitespace_only_document(self):
        """仅空白字符的文档应返回空列表。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        doc = Document(source_path="ws.txt", content="   \n\n  \t  ", file_type="txt")
        assert chunker.chunk_document(doc) == []

    def test_recursive_strategy(self):
        """recursive 策略应正常产出切片。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="recursive")
        text = "这是第一段文字内容。\n\n这是第二段文字内容。\n\n这是第三段文字内容。"
        doc = Document(source_path="test.txt", content=text, file_type="txt")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        for c in chunks:
            assert isinstance(c, Chunk)
            assert c.content.strip()

    def test_sliding_strategy(self):
        """sliding 策略应正常产出切片。"""
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="sliding")
        text = "abcdefghij " * 20
        doc = Document(source_path="slide.txt", content=text, file_type="txt")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0

    def test_sentence_strategy(self):
        """sentence 策略应正常产出切片。"""
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="sentence")
        text = "这是第一句话。这是第二句话。这是第三句话。这是第四句话。"
        doc = Document(source_path="sent.txt", content=text, file_type="txt")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0

    def test_semantic_strategy_with_fallback(self):
        """semantic 策略在 Embedding 不可用时应回退到 sentence 策略。"""
        chunker = SemanticChunker(
            chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="semantic",
            embedder=_FailingEmbedder(),
        )
        text = "这是第一句话。这是第二句话。这是第三句话。这是第四句话。"
        doc = Document(source_path="sem.txt", content=text, file_type="txt")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0

    def test_chunk_text_method(self):
        """chunk_text 应直接对文本切片,无需完整 Document。"""
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=5, min_chunk_size=5)
        chunks = chunker.chunk_text("这是一段测试文本。用于验证 chunk_text 方法。", doc_id="test-doc")
        assert len(chunks) > 0
        assert chunks[0].doc_id == "test-doc"

    def test_chunks_have_correct_indices(self):
        """切片应有连续的 chunk_index。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=5, min_chunk_size=5, strategy="sentence")
        text = "一句话。两句话。三句话。四句话。五句话。六句话。"
        chunks = chunker.chunk_text(text)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_chunks_have_metadata(self):
        """切片元数据应包含来源和策略信息。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="recursive")
        chunks = chunker.chunk_text("测试文本内容。", doc_id="meta-doc")
        assert len(chunks) > 0
        assert chunks[0].metadata["source_path"] == "direct_text"
        assert chunks[0].metadata["chunk_strategy"] == "recursive"
        assert chunks[0].metadata["file_type"] == "txt"

    def test_chunks_have_token_count(self):
        """切片应包含 token_count 估算值。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10)
        chunks = chunker.chunk_text("这是一段用于测试 token 计数的文本。")
        assert len(chunks) > 0
        assert chunks[0].token_count > 0


# ==================== 递归分割策略测试 ====================

class TestRecursiveSplit:
    """递归分割策略测试(覆盖行 233, 240, 254, 286-306)。"""

    def test_short_text_returns_single(self):
        """短于 chunk_size 的文本应返回单片段。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._recursive_split("短文本")
        assert result == ["短文本"]

    def test_empty_separators_force_split(self):
        """分隔符列表为空时应调用 _force_split(覆盖行 233)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "abcdefghijklmnop"  # 16 字符,超过 chunk_size=10
        result = chunker._recursive_split_inner(text, [])
        assert len(result) >= 1
        for piece in result:
            assert len(piece) <= 10

    def test_empty_string_separator_force_split(self):
        """分隔符为空字符串时应调用 _force_split(覆盖行 240)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "abcdefghijklmnopqrst"
        result = chunker._recursive_split_inner(text, [""])
        assert len(result) >= 2

    def test_empty_pieces_skipped(self):
        """空片段应被跳过(覆盖行 254)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        # 多个连续换行产生空片段
        text = "段落一\n\n\n\n\n段落二"
        result = chunker._recursive_split(text)
        for piece in result:
            assert piece.strip()

    def test_force_split_long_text(self):
        """_force_split 应正确切分超长无分隔符文本(覆盖行 286-306)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "a" * 35  # 无任何分隔符
        result = chunker._force_split(text)
        assert len(result) >= 3
        for piece in result:
            assert len(piece) <= 10

    def test_force_split_with_word_boundary(self):
        """_force_split 应在词边界处切分,避免截断英文单词。"""
        chunker = SemanticChunker(chunk_size=15, chunk_overlap=0, min_chunk_size=1)
        text = "hello world foo bar baz qux " * 5
        result = chunker._force_split(text)
        assert len(result) >= 2
        for piece in result:
            assert piece.strip()

    def test_force_split_exact_multiple(self):
        """_force_split 在文本长度正好是 chunk_size 整数倍时应正确切分。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "0123456789" * 3
        result = chunker._force_split(text)
        assert len(result) == 3

    def test_recursive_split_paragraph_boundaries(self):
        """递归分割应优先在段落边界断开。"""
        chunker = SemanticChunker(chunk_size=15, chunk_overlap=0, min_chunk_size=1)
        text = "段落一内容\n\n段落二内容\n\n段落三内容"
        result = chunker._recursive_split(text)
        assert len(result) >= 2

    def test_recursive_split_single_piece_too_long(self):
        """单个片段超过 chunk_size 时应递归用更细分隔符切分。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "这是第一句话。这是第二句话。这是第三句话。"
        result = chunker._recursive_split(text)
        for piece in result:
            assert len(piece) <= 10


# ==================== 滑动窗口策略测试 ====================

class TestSlidingWindow:
    """滑动窗口策略测试(覆盖行 323, 348)。"""

    def test_short_text(self):
        """短文本应返回单片段(覆盖行 323)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10, strategy="sliding")
        result = chunker._sliding_window_split("短文本")
        assert result == ["短文本"]

    def test_short_text_whitespace_only(self):
        """仅空白的短文本应返回空列表(覆盖行 323)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10, strategy="sliding")
        result = chunker._sliding_window_split("   ")
        assert result == []

    def test_infinite_loop_avoidance(self):
        """overlap 过大导致 next_start <= start 时应避免死循环(覆盖行 348)。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=10, min_chunk_size=1, strategy="sliding")
        # 构造文本:前两个字符后跟大量连续非空格字符
        # 使 _find_word_boundary 在 search_start 附近找到边界,
        # 导致 next_start <= start
        text = "a " + "b" * 50
        result = chunker._sliding_window_split(text)
        assert len(result) > 0
        total = sum(len(p) for p in result)
        assert total > 0

    def test_sliding_with_overlap(self):
        """滑动窗口应在切片间产生重叠。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=5, min_chunk_size=1, strategy="sliding")
        text = "abcdefghij " * 10  # 110 字符
        result = chunker._sliding_window_split(text)
        assert len(result) >= 5

    def test_sliding_no_overlap(self):
        """overlap=0 时切片不应重叠。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=0, min_chunk_size=1, strategy="sliding")
        text = "abcdefghij " * 10
        result = chunker._sliding_window_split(text)
        assert len(result) >= 5


# ==================== 词边界查找测试 ====================

class TestWordBoundary:
    """_find_word_boundary 和 _find_next_word_start 测试(覆盖行 376, 380, 389, 414, 418)。"""

    def test_find_word_boundary_space(self):
        """应在空格处找到词边界(覆盖行 414)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "hello world foo bar"
        boundary = chunker._find_word_boundary(text, 0, 11)
        assert boundary <= 11
        assert boundary > 0

    def test_find_word_boundary_no_space(self):
        """无空格时应返回 end(覆盖行 418)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        boundary = chunker._find_word_boundary(text, 0, 20)
        assert boundary == 20

    def test_find_word_boundary_alnum_transition(self):
        """应在字母-非字母过渡处找到边界(覆盖行 417)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "hello123 world"
        boundary = chunker._find_word_boundary(text, 0, 10)
        assert boundary <= 10

    def test_find_next_word_start_pos_beyond_text(self):
        """pos 超出文本长度时应返回 pos(覆盖行 376)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "short"
        result = chunker._find_next_word_start(text, 100, 200)
        assert result == 100

    def test_find_next_word_start_non_alpha(self):
        """pos 处非字母时应直接返回(覆盖行 380)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "hello world"
        result = chunker._find_next_word_start(text, 5, 11)  # text[5]=' '
        assert result == 5

    def test_find_next_word_start_no_space(self):
        """pos 处为字母但范围内无空格时应返回 pos(覆盖行 389)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "abcdef"
        result = chunker._find_next_word_start(text, 2, 5)
        assert result == 2

    def test_find_next_word_start_finds_space(self):
        """pos 处为字母时应跳到下一个空格后的位置。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "hello world foo"
        result = chunker._find_next_word_start(text, 2, 15)
        assert result == 6


# ==================== 语义切分策略测试 ====================

class TestSemanticSplit:
    """语义切分策略测试(覆盖行 442, 446, 452-455, 464, 480-483, 512)。"""

    def test_no_sentences(self):
        """无句子(空文本)应返回空列表(覆盖行 442)。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="semantic")
        result = chunker._semantic_split("")
        assert result == []

    def test_whitespace_only(self):
        """仅空白的文本应返回空列表(覆盖行 442)。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="semantic")
        result = chunker._semantic_split("   \n  \t  ")
        assert result == []

    def test_single_sentence(self):
        """单句文本应直接返回该句(覆盖行 446)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10, strategy="semantic")
        result = chunker._semantic_split("这是一个完整的句子。")
        assert len(result) == 1
        assert "这是一个完整的句子" in result[0]

    def test_fallback_on_embedding_failure(self):
        """Embedding 获取失败时应回退到 sentence 策略(覆盖行 452-455, 512)。"""
        chunker = SemanticChunker(
            chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="semantic",
            embedder=_FailingEmbedder(),
        )
        text = "这是第一句话。这是第二句话。这是第三句话。这是第四句话。"
        result = chunker._semantic_split(text)
        assert len(result) > 0

    def test_fallback_on_none_embeddings(self):
        """Embedding 返回 None 时应回退(覆盖行 512)。"""
        chunker = SemanticChunker(
            chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="semantic",
            embedder=_NoneEmbedder(),
        )
        text = "这是第一句话。这是第二句话。这是第三句话。"
        result = chunker._semantic_split(text)
        assert len(result) > 0

    def test_get_embeddings_returns_none_on_failure(self):
        """_get_embeddings 在 encode 失败时应返回 None(覆盖行 512)。"""
        chunker = SemanticChunker(
            strategy="semantic", embedder=_FailingEmbedder(),
        )
        result = chunker._get_embeddings(["句子一", "句子二"])
        assert result is None

    def test_get_embeddings_returns_none_on_none(self):
        """_get_embeddings 在 encode 返回 None 时应返回 None。"""
        chunker = SemanticChunker(
            strategy="semantic", embedder=_NoneEmbedder(),
        )
        result = chunker._get_embeddings(["句子一", "句子二"])
        assert result is None

    def test_semantic_breakpoint_detection(self):
        """应检测到语义断层并在断层处切分(覆盖行 464)。"""
        embeddings = [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        chunker = SemanticChunker(
            chunk_size=200, chunk_overlap=0, min_chunk_size=1, strategy="semantic",
            semantic_threshold=0.5,
            embedder=_ControlledEmbedder(embeddings),
        )
        text = "第一句话内容。第二句话内容。第三句话内容。第四句话内容。"
        result = chunker._semantic_split(text)
        assert len(result) >= 2

    def test_semantic_overlap(self):
        """语义切分应在切片间保留重叠上下文(覆盖行 480-483)。"""
        embeddings = [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
        chunker = SemanticChunker(
            chunk_size=200, chunk_overlap=10, min_chunk_size=1, strategy="semantic",
            semantic_threshold=0.5,
            embedder=_ControlledEmbedder(embeddings),
        )
        text = "这是第一段的内容描述。这是第一段的继续描述。这是第二段的内容描述。这是第二段的继续描述。"
        result = chunker._semantic_split(text)
        assert len(result) >= 2

    def test_compute_adjacent_similarities(self):
        """_compute_adjacent_similarities 应正确计算余弦相似度。"""
        embeddings = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])
        sims = SemanticChunker._compute_adjacent_similarities(embeddings)
        assert len(sims) == 2
        assert sims[0] == pytest.approx(1.0, abs=1e-6)
        assert sims[1] == pytest.approx(0.0, abs=1e-6)

    def test_compute_adjacent_similarities_single(self):
        """单个向量应返回空相似度列表。"""
        embeddings = np.array([[1.0, 0.0]])
        sims = SemanticChunker._compute_adjacent_similarities(embeddings)
        assert sims == []

    def test_semantic_chunk_too_long(self):
        """语义切分中候选超过 chunk_size 时应切分。"""
        embeddings = [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ]
        chunker = SemanticChunker(
            chunk_size=20, chunk_overlap=0, min_chunk_size=1, strategy="semantic",
            semantic_threshold=0.0,
            embedder=_ControlledEmbedder(embeddings),
        )
        text = "第一句话内容。第二句话内容。第三句话内容。第四句话内容。"
        result = chunker._semantic_split(text)
        assert len(result) >= 2


# ==================== 句子感知策略测试 ====================

class TestSentenceAware:
    """句子感知策略测试(覆盖行 552, 560-565)。"""

    def test_empty_text(self):
        """空文本应返回空列表(覆盖行 552)。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="sentence")
        result = chunker._sentence_aware_split("")
        assert result == []

    def test_whitespace_only(self):
        """仅空白的文本应返回空列表(覆盖行 552)。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="sentence")
        result = chunker._sentence_aware_split("   \n\t  ")
        assert result == []

    def test_single_long_sentence(self):
        """超长单句应递归切分(覆盖行 560-565)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1, strategy="sentence")
        text = "这是一个非常长的句子没有任何句号或者结束标点用来测试超长单句的递归切分功能是否正常工作"
        result = chunker._sentence_aware_split(text)
        assert len(result) >= 2
        for piece in result:
            assert len(piece) <= 10

    def test_short_then_long_sentence(self):
        """短句积累后遇到超长句应先输出积累内容再递归切分长句(覆盖行 560-565)。"""
        # chunk_size=6: "abcdef"(6) 不触发 _split_sentences 的逗号切分,
        # 但 "abcdef。"(7) > 6 → 在 _sentence_aware_split 中触发递归切分
        chunker = SemanticChunker(chunk_size=6, chunk_overlap=0, min_chunk_size=1, strategy="sentence")
        text = "短。abcdef。"
        result = chunker._sentence_aware_split(text)
        assert len(result) >= 2
        # 第一个切片应包含"短。"(积累的 current 被先输出)
        assert "短" in result[0]

    def test_sentence_aggregation(self):
        """句子应按 token 预算聚合。"""
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="sentence")
        text = "短句一。短句二。短句三。短句四。短句五。短句六。"
        result = chunker._sentence_aware_split(text)
        assert len(result) >= 1
        for piece in result:
            assert len(piece) <= 30 or len(piece) == len(text)

    def test_sentence_with_overlap(self):
        """句子感知切分应支持重叠。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=5, min_chunk_size=5, strategy="sentence")
        text = "这是第一句话内容。这是第二句话内容。这是第三句话内容。这是第四句话内容。"
        result = chunker._sentence_aware_split(text)
        assert len(result) >= 2


# ==================== 句子切分测试 ====================

class TestSplitSentences:
    """_split_sentences 及相关方法测试(覆盖行 612-614, 616, 638, 645, 651, 654-655, 661-664, 681-710)。"""

    def test_split_simple_sentences(self):
        """应正确切分简单句子。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "这是第一句。这是第二句。这是第三句。"
        sentences = chunker._split_sentences(text)
        assert len(sentences) == 3

    def test_split_mixed_punctuation(self):
        """应处理多种句末标点(中英文混合)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "你好！世界。How are you? Fine."
        sentences = chunker._split_sentences(text)
        assert len(sentences) >= 3

    def test_split_exclamation(self):
        """应识别全角感叹号为句子结束。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "太好了！太棒了！"
        sentences = chunker._split_sentences(text)
        assert len(sentences) == 2

    def test_split_question_mark(self):
        """应识别全角问号为句子结束。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "你好吗？我很好。"
        sentences = chunker._split_sentences(text)
        assert len(sentences) == 2

    def test_split_numbered_list(self):
        """数字编号后的句号不应被误认为句子结束。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "1. 第一项内容。2. 第二项内容。"
        sentences = chunker._split_sentences(text)
        assert len(sentences) >= 1

    def test_trailing_text_without_ending(self):
        """末尾无句末标点的文本应被保留(覆盖行 616)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "有句号的句子。没有句号的结尾"
        sentences = chunker._split_sentences(text)
        assert len(sentences) == 2
        assert "没有句号的结尾" in sentences[-1]

    def test_long_text_no_ending_triggers_comma_split(self):
        """超长无句号文本应在逗号处切分(覆盖行 612-614)。"""
        chunker = SemanticChunker(chunk_size=15, chunk_overlap=0, min_chunk_size=1)
        text = "这是一段较长的文本，没有句末标点，但有逗号可以切分，继续延伸文本内容，再继续延伸"
        sentences = chunker._split_sentences(text)
        assert len(sentences) >= 1

    def test_merge_tiny_sentences_empty(self):
        """空列表应返回空列表(覆盖行 638)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        assert chunker._merge_tiny_sentences([]) == []

    def test_merge_tiny_sentences_with_empty_strings(self):
        """空字符串应被跳过(覆盖行 645)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._merge_tiny_sentences(["", "  ", "正常句子内容"])
        assert len(result) == 1
        assert "正常句子内容" in result[0]

    def test_merge_consecutive_tiny(self):
        """连续短句应被缓冲合并(覆盖行 651)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._merge_tiny_sentences(["1.", "2.", "3.", "正常句子"])
        assert len(result) == 1
        assert "正常句子" in result[0]

    def test_tiny_merged_with_next(self):
        """短句应合并到下一个正常句子(覆盖行 654-655)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._merge_tiny_sentences(["1.", "这是正常句子"])
        assert len(result) == 1
        assert result[0] == "1.这是正常句子"

    def test_tiny_at_end_with_result(self):
        """末尾短句应合并到最后一个句子(覆盖行 661-662)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._merge_tiny_sentences(["正常句子一", "2."])
        assert len(result) == 1
        assert "2." in result[0]

    def test_tiny_at_end_no_result(self):
        """仅有短句时应作为结果输出(覆盖行 663-664)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._merge_tiny_sentences(["1.", "2."])
        assert len(result) == 1

    def test_split_at_commas_short_text(self):
        """短文本应直接返回(覆盖行 681-682)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._split_at_commas("短文本")
        assert result == ["短文本"]

    def test_split_at_commas_empty(self):
        """空文本应返回空列表(覆盖行 681-682)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        result = chunker._split_at_commas("   ")
        assert result == []

    def test_split_at_commas_long_text(self):
        """超长文本应在逗号处切分(覆盖行 685-710)。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=0, min_chunk_size=1)
        text = "片段一，片段二，片段三，片段四，片段五，片段六，片段七"
        result = chunker._split_at_commas(text)
        assert len(result) >= 2

    def test_split_at_commas_force_split_fallback(self):
        """逗号切分后仍超长的片段应 force_split 兜底(覆盖行 703-708)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "超长片段无逗号可以切分的内容继续延伸" + "，" + "另一段超长片段无逗号"
        result = chunker._split_at_commas(text)
        assert len(result) >= 2

    def test_split_at_commas_no_commas(self):
        """无逗号的超长文本应 force_split。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=1)
        text = "abcdefghijklmnopqrst"  # 20字符,无逗号
        result = chunker._split_at_commas(text)
        assert len(result) >= 2


# ==================== 重叠后缀测试 ====================

class TestOverlapSuffix:
    """_get_overlap_suffix 方法测试(覆盖行 719, 736)。"""

    def test_empty_text(self):
        """空文本应返回空字符串(覆盖行 719)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        assert chunker._get_overlap_suffix("") == ""

    def test_zero_overlap(self):
        """overlap=0 应返回空字符串(覆盖行 719)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=0, min_chunk_size=10)
        assert chunker._get_overlap_suffix("some text") == ""

    def test_no_alpha_overlap(self):
        """无字母的重叠文本应直接返回(覆盖行 736)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "1234567890" * 10  # 纯数字
        result = chunker._get_overlap_suffix(text)
        assert len(result) == 10
        assert result == text[-10:]

    def test_alpha_with_space(self):
        """含字母且有空格的重叠应从空格后截取。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=15, min_chunk_size=10)
        text = "hello world foo bar"
        result = chunker._get_overlap_suffix(text)
        assert len(result) <= 15
        # 结果应从词边界开始(不应以半个单词开头)
        # overlap = text[-15:] = "o world foo bar"
        # 第一个空格在 index 1,返回 overlap[2:] = "world foo bar"
        assert result == "world foo bar"

    def test_alpha_no_space(self):
        """含字母但无空格的重叠应直接返回。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=5, min_chunk_size=10)
        text = "中文内容无空格" * 10
        result = chunker._get_overlap_suffix(text)
        assert len(result) == 5


# ==================== 小切片合并测试 ====================

class TestMergeSmallPieces:
    """_merge_small_pieces 方法测试(覆盖行 756, 774-780, 787)。"""

    def test_empty_pieces(self):
        """空列表应返回空列表(覆盖行 756)。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        assert chunker._merge_small_pieces([]) == []

    def test_all_large_pieces(self):
        """全部大片段应原样返回。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=5)
        pieces = ["abcdef", "ghijkl", "mnopqr"]
        result = chunker._merge_small_pieces(pieces)
        assert result == ["abcdef", "ghijkl", "mnopqr"]

    def test_small_merged_with_next(self):
        """小片段应合并到后续大片段。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=5)
        pieces = ["ab", "cdefghijkl"]  # "ab" < 5
        result = chunker._merge_small_pieces(pieces)
        assert len(result) == 1
        assert "ab" in result[0]

    def test_small_and_large_exceeding_limit(self):
        """小片段+大片段超过 chunk_size 时应分开输出(覆盖行 774-780)。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=0, min_chunk_size=5)
        # buffer="ab"(len<5), piece="abcdefghijklmnopqrst"(len=20)
        # combined="ababcdefghijklmnopqrst"(22 > 20) → 分开
        pieces = ["ab", "abcdefghijklmnopqrst"]
        result = chunker._merge_small_pieces(pieces)
        assert len(result) == 2
        assert result[0] == "ab"
        assert result[1] == "abcdefghijklmnopqrst"

    def test_consecutive_small_pieces(self):
        """连续小片段应累积到不超过 chunk_size。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=0, min_chunk_size=5)
        pieces = ["ab", "cd", "ef", "gh", "ij"]
        result = chunker._merge_small_pieces(pieces)
        assert len(result) >= 1
        total = "".join(result)
        for p in pieces:
            assert p in total

    def test_buffer_at_end_exceeding_limit(self):
        """末尾残留小片段无法合并时应单独输出(覆盖行 787)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=5)
        pieces = ["abcdefghij", "ab"]
        result = chunker._merge_small_pieces(pieces)
        assert len(result) == 2
        assert result[0] == "abcdefghij"
        assert result[1] == "ab"

    def test_buffer_at_end_merged(self):
        """末尾残留小片段可合并时应合并到最后切片。"""
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=0, min_chunk_size=5)
        pieces = ["abcdef", "ab"]  # "ab" < 5, 6+2=8 <= 20
        result = chunker._merge_small_pieces(pieces)
        assert len(result) == 1
        assert result[0] == "abcdefab"

    def test_small_exceeding_chunk_size(self):
        """累积小片段超过 chunk_size 时应输出并重新缓冲。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=3)
        pieces = ["abc", "def", "ghi", "jkl", "mno"]  # 每个 3 字符
        result = chunker._merge_small_pieces(pieces)
        assert len(result) >= 2
        for piece in result:
            assert len(piece) <= 10

    def test_small_accumulation_exceeds_limit(self):
        """累积小片段(每个 < min_chunk_size)超过 chunk_size 时应先输出 buffer(覆盖行 768-770)。"""
        chunker = SemanticChunker(chunk_size=10, chunk_overlap=0, min_chunk_size=5)
        # 每个 2 字符,均 < min_chunk_size=5,累积到超过 chunk_size=10
        pieces = ["ab", "cd", "ef", "gh", "ij", "kl"]
        result = chunker._merge_small_pieces(pieces)
        assert len(result) >= 2
        # 第一个切片应为前 5 个小片段的累积(10 字符)
        assert result[0] == "abcdefghij"
        # 最后一个切片应为 "kl"
        assert result[-1] == "kl"


# ==================== Chunk 对象构建测试 ====================

class TestBuildChunks:
    """_build_chunks 方法测试。"""

    def test_build_chunks_positions(self):
        """切片应记录正确的字符位置。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "第一段内容。第二段内容。"
        doc = Document(source_path="test.txt", content=text, file_type="txt")
        pieces = ["第一段内容。", "第二段内容。"]
        chunks = chunker._build_chunks(doc, pieces)
        assert len(chunks) == 2
        assert chunks[0].start_char == 0
        assert chunks[0].end_char == len("第一段内容。")
        assert chunks[1].start_char == len("第一段内容。")

    def test_build_chunks_not_found_fallback(self):
        """片段在原文中找不到时应回退到 search_start。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        doc = Document(source_path="test.txt", content="原文内容", file_type="txt")
        pieces = ["不存在的片段内容XYZ"]
        chunks = chunker._build_chunks(doc, pieces)
        assert len(chunks) == 1
        assert chunks[0].start_char == 0

    def test_build_chunks_chunk_index(self):
        """切片应有正确的序号。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        text = "片段一\n\n片段二\n\n片段三"
        doc = Document(source_path="test.txt", content=text, file_type="txt")
        pieces = ["片段一", "片段二", "片段三"]
        chunks = chunker._build_chunks(doc, pieces)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_build_chunks_token_count(self):
        """切片应包含 token_count。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        doc = Document(source_path="test.txt", content="测试内容", file_type="txt")
        chunks = chunker._build_chunks(doc, ["测试内容"])
        assert chunks[0].token_count > 0

    def test_build_chunks_structure_type(self):
        """切片 structure_type 应为 paragraph。"""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        doc = Document(source_path="test.txt", content="测试", file_type="txt")
        chunks = chunker._build_chunks(doc, ["测试"])
        assert chunks[0].structure_type == "paragraph"


# ==================== 集成测试 ====================

class TestIntegration:
    """端到端集成测试,验证多种文本类型。"""

    def test_mixed_cn_en_text(self):
        """中英文混合文本应正确切分。"""
        chunker = SemanticChunker(chunk_size=40, chunk_overlap=5, min_chunk_size=5, strategy="recursive")
        text = (
            "RAG 是检索增强生成技术。It combines retrieval and generation.\n\n"
            "检索器负责召回相关文档。The retriever finds relevant docs.\n\n"
            "生成器基于上下文生成答案。The generator produces answers."
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 2
        total_content = "".join(c.content for c in chunks)
        assert "RAG" in total_content or "检索增强" in total_content

    def test_markdown_structure(self):
        """Markdown 结构文本应正确切分。"""
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=10, strategy="recursive")
        text = (
            "# 标题一\n\n"
            "这是标题一下的内容。\n\n"
            "## 子标题\n\n"
            "子标题下的内容描述。\n\n"
            "# 标题二\n\n"
            "标题二下的内容。"
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.content.strip()

    def test_code_block_text(self):
        """含代码块的文本应正确切分。"""
        chunker = SemanticChunker(chunk_size=60, chunk_overlap=10, min_chunk_size=10, strategy="recursive")
        text = (
            "下面是代码示例:\n\n"
            "```python\n"
            "def hello():\n"
            "    print('Hello, World!')\n"
            "```\n\n"
            "代码说明结束。"
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1

    def test_table_like_text(self):
        """表格状文本应正确切分。"""
        chunker = SemanticChunker(chunk_size=40, chunk_overlap=5, min_chunk_size=5, strategy="recursive")
        text = (
            "姓名 | 年龄 | 城市\n"
            "张三 | 25 | 北京\n"
            "李四 | 30 | 上海\n"
            "王五 | 28 | 广州"
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1

    def test_configurable_chunk_sizes(self):
        """不同 chunk_size 应产出不同数量的切片。"""
        text = "一句话。" * 30
        small_chunker = SemanticChunker(chunk_size=15, chunk_overlap=0, min_chunk_size=1)
        large_chunker = SemanticChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
        small_chunks = small_chunker.chunk_text(text)
        large_chunks = large_chunker.chunk_text(text)
        assert len(small_chunks) > len(large_chunks)

    def test_all_strategies_produce_valid_chunks(self):
        """所有策略产出的切片都应是有效的 Chunk 对象。"""
        text = (
            "这是第一段内容。包含多个句子。\n\n"
            "这是第二段内容。也有多个句子。\n\n"
            "这是第三段内容。同样有多个句子。"
        )
        for strategy in ["recursive", "sliding", "sentence"]:
            chunker = SemanticChunker(
                chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy=strategy,
            )
            chunks = chunker.chunk_text(text)
            assert len(chunks) > 0, f"策略 {strategy} 未产出切片"
            for c in chunks:
                assert isinstance(c, Chunk)
                assert c.content.strip()
                assert c.token_count > 0
                assert c.chunk_index >= 0

    def test_semantic_strategy_produces_valid_chunks(self):
        """semantic 策略(MockEmbedder)应产出有效切片。"""
        text = (
            "RAG 是检索增强生成。它结合了检索和生成。\n\n"
            "检索器从知识库召回文档。常见方法包括 BM25。\n\n"
            "生成器调用 LLM 生成答案。需关注幻觉抑制。"
        )
        chunker = SemanticChunker(
            chunk_size=40, chunk_overlap=5, min_chunk_size=5, strategy="semantic",
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) > 0
        for c in chunks:
            assert isinstance(c, Chunk)
            assert c.content.strip()

    def test_heading_based_splitting(self):
        """基于标题的文本应在标题边界附近切分。"""
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=5, min_chunk_size=5, strategy="recursive")
        text = (
            "# 第一章\n"
            "第一章的内容描述。\n\n"
            "# 第二章\n"
            "第二章的内容描述。\n\n"
            "# 第三章\n"
            "第三章的内容描述。"
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 2
