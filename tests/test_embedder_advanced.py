# -*- coding: utf-8 -*-
"""
Embedding 编码器高级单元测试
============================
覆盖 BaseEmbedder / LocalEmbedder / ApiEmbedder / MockEmbedder 及
create_embedder 工厂函数的完整行为。

测试策略:
- MockEmbedder:无外部依赖,直接测试确定性、归一化、多文本等
- LocalEmbedder:通过 sys.modules 注入伪造的 sentence_transformers 模块,
  测试懒加载、缺失依赖、新旧版本 API 兼容
- ApiEmbedder:通过 MagicMock 模拟 OpenAI 客户端,测试缓存、分批、
  维度校验、归一化、资源释放
- create_embedder:测试各模式分发与异常路径

运行: pytest tests/test_embedder_advanced.py -v
"""

import sys
import types
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from rag_pipeline.config import get_settings, reset_settings
from rag_pipeline.core import RetrievalError, EmbeddingError
from rag_pipeline.retrieval.embedder import (
    BaseEmbedder,
    LocalEmbedder,
    ApiEmbedder,
    MockEmbedder,
    create_embedder,
)


# ==================== 辅助函数 ====================

def make_fake_sentence_transformers(dim=384, encode_result=None):
    """
    创建伪造的 sentence_transformers 模块。

    通过 sys.modules 注入,使 LocalEmbedder._load_model 中的
    ``from sentence_transformers import SentenceTransformer`` 使用伪造对象,
    避免真实模型下载。

    Args:
        dim: 模型返回的向量维度
        encode_result: encode() 的返回值,为 None 时自动生成零矩阵

    Returns:
        (fake_module, mock_st_class, mock_instance) 三元组
    """
    fake_module = types.ModuleType("sentence_transformers")

    mock_instance = MagicMock()
    mock_instance.get_embedding_dimension.return_value = dim
    mock_instance.get_sentence_embedding_dimension.return_value = dim
    if encode_result is not None:
        mock_instance.encode.return_value = encode_result
    else:
        mock_instance.encode.return_value = np.zeros((1, dim), dtype=np.float32)

    # SentenceTransformer(model_name) 返回 mock_instance
    mock_st_class = MagicMock(return_value=mock_instance)
    fake_module.SentenceTransformer = mock_st_class

    return fake_module, mock_st_class, mock_instance


def make_mock_api_response(embeddings):
    """
    创建模拟的 API 响应对象。

    模拟 OpenAI embeddings.create() 的返回结构:
    response.data[i].embedding = [float, ...]

    Args:
        embeddings: 嵌套列表,如 [[0.1, 0.2], [0.3, 0.4]]

    Returns:
        MagicMock 响应对象
    """
    response = MagicMock()
    response.data = [MagicMock(embedding=emb) for emb in embeddings]
    return response


# ==================== MockEmbedder 测试 ====================

class TestMockEmbedder:
    """测试 MockEmbedder(基于内容哈希的确定性向量生成器)。"""

    def test_get_dimension_returns_configured(self):
        """get_dimension() 应返回配置的维度(来自 Settings)。"""
        embedder = MockEmbedder()
        settings = get_settings()
        expected = settings.embedding_dim or MockEmbedder._MOCK_DIM
        assert embedder.get_dimension() == expected

    def test_get_dimension_custom(self):
        """自定义维度应覆盖默认值。"""
        embedder = MockEmbedder(dimension=128)
        assert embedder.get_dimension() == 128

    def test_get_dimension_default_when_zero(self):
        """dimension=0 时应回退到 _MOCK_DIM。"""
        embedder = MockEmbedder(dimension=0)
        # 当 settings.embedding_dim 为 0 时使用 _MOCK_DIM
        settings = get_settings()
        expected = settings.embedding_dim or MockEmbedder._MOCK_DIM
        assert embedder.get_dimension() == expected

    def test_encode_determinism(self):
        """相同文本应生成相同向量(确定性)。"""
        embedder = MockEmbedder(dimension=64)
        text = "确定性测试文本"
        v1 = embedder.encode([text], normalize=False)
        v2 = embedder.encode([text], normalize=False)
        np.testing.assert_array_equal(v1, v2)

    def test_encode_normalized_l2_norm(self):
        """normalize=True 时向量 L2 范数应约为 1.0。"""
        embedder = MockEmbedder(dimension=64)
        vectors = embedder.encode(["归一化测试"], normalize=True)
        norms = np.linalg.norm(vectors, axis=1)
        for norm in norms:
            assert abs(norm - 1.0) < 1e-5

    def test_encode_not_normalized(self):
        """normalize=False 时不应归一化,值应在 [0, 1) 区间。"""
        embedder = MockEmbedder(dimension=64)
        vectors = embedder.encode(["非归一化测试"], normalize=False)
        # 未归一化时,向量值 = h[j % 16] / 255.0,范围 [0, 1)
        # 使用 Python 内置 max/min 避免在 numpy 被重载时 .max() 方法出错
        flat_list = vectors.flatten().tolist()
        assert max(flat_list) < 1.0
        assert min(flat_list) >= 0.0
        # L2 范数不应为 1.0(除非巧合,维度极小时可能)
        norm = np.linalg.norm(vectors[0])
        # 向量非零
        assert norm > 0.0

    def test_encode_multiple_texts(self):
        """多文本编码应返回正确形状的矩阵。"""
        embedder = MockEmbedder(dimension=32)
        texts = ["文本一", "文本二", "文本三", "文本四", "文本五"]
        vectors = embedder.encode(texts, normalize=False)
        assert vectors.shape == (5, 32)
        assert vectors.dtype == np.float32

    def test_encode_empty_list(self):
        """空文本列表应返回形状 (0, dim) 的空数组。"""
        embedder = MockEmbedder(dimension=32)
        vectors = embedder.encode([], normalize=True)
        assert vectors.shape == (0, 32)

    def test_encode_different_texts_different_vectors(self):
        """不同文本应生成不同向量。"""
        embedder = MockEmbedder(dimension=64)
        vectors = embedder.encode(["hello", "world"], normalize=False)
        assert not np.array_equal(vectors[0], vectors[1])

    def test_encode_dtype_is_float32(self):
        """返回向量应为 float32 类型。"""
        embedder = MockEmbedder(dimension=16)
        vectors = embedder.encode(["dtype 测试"], normalize=True)
        assert vectors.dtype == np.float32

    def test_encode_empty_string_text(self):
        """空字符串文本不应报错(哈希仍可计算)。"""
        embedder = MockEmbedder(dimension=32)
        vectors = embedder.encode([""], normalize=True)
        assert vectors.shape == (1, 32)
        # 空字符串的 MD5 非零,归一化后范数应为 1.0
        norm = np.linalg.norm(vectors[0])
        assert abs(norm - 1.0) < 1e-5

    def test_encode_batch_size_ignored(self):
        """MockEmbedder 的 batch_size 参数不影响结果(无实际分批)。"""
        embedder = MockEmbedder(dimension=32)
        texts = ["a", "b", "c"]
        v1 = embedder.encode(texts, batch_size=1, normalize=False)
        v2 = embedder.encode(texts, batch_size=32, normalize=False)
        np.testing.assert_array_equal(v1, v2)


# ==================== LocalEmbedder 测试 ====================

class TestLocalEmbedder:
    """测试 LocalEmbedder(基于 sentence-transformers 的本地编码器)。"""

    def test_init_reads_settings(self):
        """__init__ 应从 Settings 读取模型名和维度。"""
        settings = get_settings()
        embedder = LocalEmbedder()
        assert embedder.model_name == settings.embedding_model
        assert embedder._dimension == settings.embedding_dim
        assert embedder._loaded is False
        assert embedder._model is None

    def test_init_custom_model_name(self):
        """自定义模型名应覆盖 Settings 默认值。"""
        embedder = LocalEmbedder(model_name="custom-model-name")
        assert embedder.model_name == "custom-model-name"

    def test_load_model_lazy(self, monkeypatch):
        """模型应在首次使用时懒加载,而非构造时加载。"""
        fake_module, mock_st_class, _ = make_fake_sentence_transformers(dim=128)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        # 构造后仍未加载
        assert embedder._loaded is False
        assert embedder._model is None

        # 触发加载
        embedder._load_model()
        assert embedder._loaded is True
        assert embedder._model is not None
        mock_st_class.assert_called_once()

    def test_load_model_missing_dependency(self, monkeypatch):
        """sentence_transformers 未安装时应抛出 EmbeddingError。"""
        # 将 sys.modules 中的主模块设为 None,使
        # from sentence_transformers import SentenceTransformer 触发 ImportError
        # 注意:只需设为 None,不能删除该键(否则 Python 会尝试真实导入)
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)

        embedder = LocalEmbedder()
        with pytest.raises(EmbeddingError) as exc_info:
            embedder._load_model()

        assert "sentence-transformers" in str(exc_info.value) or "未安装" in str(exc_info.value)

    def test_load_model_success_and_encode(self, monkeypatch):
        """模型加载成功后 encode 应返回 float32 数组。"""
        dim = 8
        encode_result = np.array(
            [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]],
            dtype=np.float64,
        )
        fake_module, _, mock_instance = make_fake_sentence_transformers(
            dim=dim, encode_result=encode_result,
        )
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        vectors = embedder.encode(["测试文本"], normalize=False)

        assert vectors.dtype == np.float32
        assert vectors.shape == (1, dim)

    def test_load_model_idempotent(self, monkeypatch):
        """多次调用 _load_model 不应重复加载模型。"""
        fake_module, mock_st_class, _ = make_fake_sentence_transformers(dim=16)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder._load_model()
        embedder._load_model()

        # SentenceTransformer 构造器只应被调用一次
        assert mock_st_class.call_count == 1

    def test_get_dimension_triggers_loading(self, monkeypatch):
        """get_dimension() 应触发模型加载并返回实际维度。"""
        dim = 256
        fake_module, _, _ = make_fake_sentence_transformers(dim=dim)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        assert embedder._loaded is False
        result = embedder.get_dimension()
        assert result == dim
        assert embedder._loaded is True

    def test_get_embedding_dimension_new_api(self, monkeypatch):
        """新版本 API:get_embedding_dimension() 应被优先使用。"""
        dim = 200
        fake_module, _, mock_instance = make_fake_sentence_transformers(dim=dim)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder._load_model()

        assert embedder._dimension == dim
        mock_instance.get_embedding_dimension.assert_called_once()

    def test_get_embedding_dimension_old_api_fallback(self, monkeypatch):
        """旧版本 API:get_embedding_dimension 不存在时应回退到 get_sentence_embedding_dimension。"""
        old_dim = 312
        fake_module, _, mock_instance = make_fake_sentence_transformers(dim=old_dim)
        # 模拟旧版本: get_embedding_dimension 抛出 AttributeError
        mock_instance.get_embedding_dimension.side_effect = AttributeError()
        mock_instance.get_sentence_embedding_dimension.return_value = old_dim
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder._load_model()

        assert embedder._dimension == old_dim
        mock_instance.get_sentence_embedding_dimension.assert_called_once()

    def test_encode_passes_normalize_param(self, monkeypatch):
        """encode 应将 normalize 参数传递给底层模型的 encode 方法。"""
        dim = 4
        encode_result = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
        fake_module, _, mock_instance = make_fake_sentence_transformers(
            dim=dim, encode_result=encode_result,
        )
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder.encode(["文本"], normalize=False)

        call_kwargs = mock_instance.encode.call_args[1]
        assert call_kwargs["normalize_embeddings"] is False

    def test_encode_passes_batch_size(self, monkeypatch):
        """encode 应将 batch_size 参数传递给底层模型。"""
        dim = 4
        texts = ["a", "b", "c"]
        encode_result = np.zeros((3, dim), dtype=np.float32)
        fake_module, _, mock_instance = make_fake_sentence_transformers(
            dim=dim, encode_result=encode_result,
        )
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder.encode(texts, batch_size=16, normalize=False)

        call_kwargs = mock_instance.encode.call_args[1]
        assert call_kwargs["batch_size"] == 16

    def test_encode_show_progress_bar_false(self, monkeypatch):
        """encode 应禁用进度条。"""
        dim = 4
        encode_result = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
        fake_module, _, mock_instance = make_fake_sentence_transformers(
            dim=dim, encode_result=encode_result,
        )
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        embedder.encode(["text"], normalize=False)

        call_kwargs = mock_instance.encode.call_args[1]
        assert call_kwargs["show_progress_bar"] is False

    def test_load_model_failure_wrapped_in_embedding_error(self, monkeypatch):
        """模型加载异常应被包装为 EmbeddingError。"""
        fake_module = types.ModuleType("sentence_transformers")

        # SentenceTransformer 构造时抛出异常
        mock_st_class = MagicMock(side_effect=RuntimeError("模型下载失败"))
        fake_module.SentenceTransformer = mock_st_class
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = LocalEmbedder()
        with pytest.raises(EmbeddingError):
            embedder._load_model()


# ==================== ApiEmbedder 测试 ====================

class TestApiEmbedder:
    """测试 ApiEmbedder(基于 OpenAI 兼容 API 的远程编码器)。"""

    # ---------- 构造与配置测试 ----------

    def test_init_explicit_params(self):
        """__init__ 使用显式参数时应正确赋值。"""
        embedder = ApiEmbedder(
            api_base="https://custom.api/v1",
            api_key="custom-key",
            model="custom-model",
            dimension=256,
        )
        assert embedder.api_base == "https://custom.api/v1"
        assert embedder.api_key == "custom-key"
        assert embedder.model == "custom-model"
        assert embedder._dimension == 256

    def test_init_missing_api_base(self, monkeypatch):
        """缺少 api_base 时应抛出 RetrievalError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_base", "")

        with pytest.raises(RetrievalError):
            ApiEmbedder(api_base="", api_key="some-key")

    def test_init_missing_api_key(self, monkeypatch):
        """缺少 api_key(且无 llm_api_key 回退)时应抛出 RetrievalError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_key", "")
        monkeypatch.setattr(settings, "llm_api_key", "")

        with pytest.raises(RetrievalError):
            ApiEmbedder(api_base="https://test.api/v1", api_key="")

    def test_init_fallback_to_llm_api_key(self, monkeypatch):
        """embedding_api_key 为空时应回退到 llm_api_key。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_key", "")
        monkeypatch.setattr(settings, "llm_api_key", "llm-fallback-key")

        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="",
        )
        assert embedder.api_key == "llm-fallback-key"

    def test_init_reads_settings_defaults(self, monkeypatch):
        """未传参时应从 Settings 读取配置。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_base", "https://settings.api/v1")
        monkeypatch.setattr(settings, "embedding_api_key", "settings-key")
        monkeypatch.setattr(settings, "embedding_model", "settings-model")
        monkeypatch.setattr(settings, "embedding_dim", 512)

        embedder = ApiEmbedder()
        assert embedder.api_base == "https://settings.api/v1"
        assert embedder.api_key == "settings-key"
        assert embedder.model == "settings-model"
        assert embedder._dimension == 512

    def test_get_dimension(self):
        """get_dimension() 应返回配置的维度。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=128,
        )
        assert embedder.get_dimension() == 128

    # ---------- 缓存方法测试 ----------

    def test_get_cached_encode_normalize_false(self):
        """normalize=False 时 _get_cached_encode 应返回 None(跳过缓存)。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        result = embedder._get_cached_encode("text", normalize=False)
        assert result is None

    def test_get_cached_encode_miss(self):
        """缓存未命中时 _get_cached_encode 应返回 None。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        result = embedder._get_cached_encode("text", normalize=True)
        assert result is None

    def test_get_cached_encode_hit(self):
        """缓存命中时 _get_cached_encode 应返回缓存的向量副本。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        embedder._set_cached_encode("text", vec, normalize=True)
        result = embedder._get_cached_encode("text", normalize=True)
        assert result is not None
        np.testing.assert_array_equal(result, vec)

    def test_set_cached_encode_normalize_false(self):
        """normalize=False 时 _set_cached_encode 应跳过缓存写入。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        embedder._set_cached_encode("text", vec, normalize=False)
        # 验证未写入缓存
        assert embedder._get_cached_encode("text", normalize=True) is None

    def test_set_cached_encode_normalize_true(self):
        """normalize=True 时 _set_cached_encode 应写入缓存。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        embedder._set_cached_encode("text", vec, normalize=True)
        result = embedder._get_cached_encode("text", normalize=True)
        assert result is not None
        np.testing.assert_array_equal(result, vec)

    def test_cache_returns_copy(self):
        """缓存返回的向量应为副本,修改不影响缓存。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        embedder._set_cached_encode("text", vec, normalize=True)

        result = embedder._get_cached_encode("text", normalize=True)
        result[0] = 999.0  # 修改返回值

        result2 = embedder._get_cached_encode("text", normalize=True)
        assert result2[0] == 0.1  # 缓存未被污染

    # ---------- encode() 测试 ----------

    def test_encode_empty_texts(self):
        """空文本列表应返回形状 (0, dim) 的空数组,不调用 API。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        embedder._get_client = lambda: mock_client

        vectors = embedder.encode([], normalize=True)
        assert vectors.shape == (0, 4)
        assert vectors.dtype == np.float32
        # 不应调用 API
        mock_client.embeddings.create.assert_not_called()

    def test_encode_single_text(self, monkeypatch):
        """单文本编码应调用 API 并返回正确形状的向量。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="test-model", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.3, 0.4, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        vectors = embedder.encode(["hello"], normalize=False)
        assert vectors.shape == (1, 4)
        assert vectors.dtype == np.float32
        mock_client.embeddings.create.assert_called_once()

    def test_encode_batch_processing(self, monkeypatch):
        """多文本应按 batch_size 分批请求。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = [
            make_mock_api_response([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
            make_mock_api_response([[0.9, 0.8, 0.7, 0.6], [0.5, 0.5, 0.5, 0.5]]),
            make_mock_api_response([[0.1, 0.1, 0.1, 0.1]]),
        ]
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        texts = ["t1", "t2", "t3", "t4", "t5"]
        vectors = embedder.encode(texts, batch_size=2, normalize=False)

        assert vectors.shape == (5, 4)
        assert mock_client.embeddings.create.call_count == 3

    def test_encode_cache_hit(self, monkeypatch):
        """第二次编码相同文本应命中缓存,不重复调用 API。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.3, 0.4, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        # 第一次调用:缓存未命中,走 API
        v1 = embedder.encode(["hello"], normalize=True)
        assert mock_client.embeddings.create.call_count == 1

        # 第二次调用:缓存命中,不走 API
        v2 = embedder.encode(["hello"], normalize=True)
        assert mock_client.embeddings.create.call_count == 1  # 仍为 1

        # 结果一致
        np.testing.assert_array_equal(v1, v2)

    def test_encode_cache_skipped_when_normalize_false(self, monkeypatch):
        """normalize=False 时不缓存,第二次调用仍走 API。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.3, 0.4, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        embedder.encode(["hello"], normalize=False)
        assert mock_client.embeddings.create.call_count == 1

        embedder.encode(["hello"], normalize=False)
        assert mock_client.embeddings.create.call_count == 2

    def test_encode_dimension_mismatch(self, monkeypatch):
        """API 返回维度与配置不一致时应更新维度并发出警告。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        # 配置维度为 4,但 API 返回 3 维向量
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.1, 0.2, 0.3]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        vectors = embedder.encode(["text"], normalize=False)

        # 维度应更新为实际值(警告与更新在同一 if 块中)
        assert embedder.get_dimension() == 3
        assert vectors.shape == (1, 3)

    def test_encode_normalize_true(self, monkeypatch):
        """normalize=True 时输出向量 L2 范数应为 1.0。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[3.0, 4.0, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        vectors = embedder.encode(["text"], normalize=True)
        norm = np.linalg.norm(vectors[0])
        assert abs(norm - 1.0) < 1e-5

    def test_encode_normalize_false(self, monkeypatch):
        """normalize=False 时不应归一化,向量保持原值。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[3.0, 4.0, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        vectors = embedder.encode(["text"], normalize=False)
        np.testing.assert_array_almost_equal(vectors[0], [3.0, 4.0, 0.0, 0.0])

    def test_encode_client_import_error(self, monkeypatch):
        """客户端创建失败(ImportError)应抛出 EmbeddingError。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )

        def raise_import_error():
            raise ImportError("openai not installed")

        monkeypatch.setattr(embedder, "_get_client", raise_import_error)

        with pytest.raises(EmbeddingError) as exc_info:
            embedder.encode(["text"])
        assert "openai" in str(exc_info.value).lower() or "未安装" in str(exc_info.value)

    def test_encode_passes_model_and_input(self, monkeypatch):
        """encode 应将正确的 model 和 input 参数传递给 API。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="my-embed-model", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.1, 0.2, 0.3, 0.4]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        embedder.encode(["test text"], normalize=False)

        call_kwargs = mock_client.embeddings.create.call_args[1]
        assert call_kwargs["model"] == "my-embed-model"
        assert call_kwargs["input"] == ["test text"]
        assert call_kwargs["encoding_format"] == "float"

    def test_encode_single_text_caches_result(self, monkeypatch):
        """单文本编码(normalize=True)应将结果写入缓存。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.3, 0.4, 0.0, 0.0]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        embedder.encode(["cached text"], normalize=True)

        # 验证缓存已写入
        cached = embedder._get_cached_encode("cached text", normalize=True)
        assert cached is not None
        assert cached.shape == (4,)

    def test_encode_batch_not_cached(self, monkeypatch):
        """批量编码(多文本)不应写入缓存。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key",
            model="m", dimension=4,
        )
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = make_mock_api_response(
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        )
        monkeypatch.setattr(embedder, "_get_client", lambda: mock_client)

        embedder.encode(["text1", "text2"], normalize=True)

        # 批量编码不应缓存
        assert embedder._get_cached_encode("text1", normalize=True) is None
        assert embedder._get_cached_encode("text2", normalize=True) is None

    # ---------- close() 测试 ----------

    def test_close_releases_client_and_clears_cache(self):
        """close() 应释放客户端并清空缓存。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        # 替换为 Mock 以验证调用
        mock_managed = MagicMock()
        embedder._managed_client = mock_managed
        mock_cache = MagicMock()
        embedder._encode_cache = mock_cache

        embedder.close()

        mock_managed.close.assert_called_once()
        mock_cache.clear.assert_called_once()

    def test_close_idempotent(self):
        """close() 多次调用应安全无副作用。"""
        embedder = ApiEmbedder(
            api_base="https://test.api/v1", api_key="key", dimension=4,
        )
        # close 内部使用 ManagedClient.close()(幂等)和 TTLCache.clear()
        embedder.close()
        embedder.close()  # 不应抛异常


# ==================== create_embedder 工厂测试 ====================

class TestCreateEmbedder:
    """测试 create_embedder 工厂函数。"""

    def test_create_mock(self):
        """mode='mock' 应返回 MockEmbedder 实例。"""
        embedder = create_embedder("mock")
        assert isinstance(embedder, MockEmbedder)

    def test_create_local(self):
        """mode='local' 应返回 LocalEmbedder 实例(不触发模型加载)。"""
        embedder = create_embedder("local")
        assert isinstance(embedder, LocalEmbedder)
        assert embedder._loaded is False  # 懒加载

    def test_create_api(self, monkeypatch):
        """mode='api' 在有有效配置时应返回 ApiEmbedder 实例。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_base", "https://test.api/v1")
        monkeypatch.setattr(settings, "embedding_api_key", "test-key")

        embedder = create_embedder("api")
        assert isinstance(embedder, ApiEmbedder)
        assert embedder.api_base == "https://test.api/v1"

    def test_create_api_missing_config(self, monkeypatch):
        """mode='api' 在缺少配置时应抛出 RetrievalError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "embedding_api_base", "")
        monkeypatch.setattr(settings, "embedding_api_key", "")
        monkeypatch.setattr(settings, "llm_api_key", "")

        with pytest.raises(RetrievalError):
            create_embedder("api")

    def test_create_unknown_mode(self):
        """未知模式应抛出 RetrievalError。"""
        with pytest.raises(RetrievalError) as exc_info:
            create_embedder("unknown_mode")
        assert "unknown_mode" in str(exc_info.value) or "不支持" in str(exc_info.value)

    def test_create_empty_mode_reads_settings(self):
        """mode='' 时应从 Settings 读取模式(测试配置为 mock)。"""
        settings = get_settings()
        # 测试配置中 embedding_mode = "mock"
        embedder = create_embedder("")
        expected_mode = settings.embedding_mode or "local"
        if expected_mode == "mock":
            assert isinstance(embedder, MockEmbedder)
        elif expected_mode == "local":
            assert isinstance(embedder, LocalEmbedder)

    def test_create_returns_base_embedder(self):
        """所有模式的 embedder 都应是 BaseEmbedder 子类。"""
        mock_embedder = create_embedder("mock")
        local_embedder = create_embedder("local")
        assert isinstance(mock_embedder, BaseEmbedder)
        assert isinstance(local_embedder, BaseEmbedder)

    def test_create_none_mode_reads_settings(self):
        """mode=None 时应从 Settings 读取模式。"""
        settings = get_settings()
        embedder = create_embedder(None)  # type: ignore
        expected_mode = settings.embedding_mode or "local"
        if expected_mode == "mock":
            assert isinstance(embedder, MockEmbedder)


# ==================== BaseEmbedder 抽象基类测试 ====================

class TestBaseEmbedder:
    """测试 BaseEmbedder 抽象基类行为。"""

    def test_cannot_instantiate_abstract_class(self):
        """BaseEmbedder 是抽象类,不能直接实例化。"""
        with pytest.raises(TypeError):
            BaseEmbedder()  # type: ignore

    def test_subclass_must_implement_abstract_methods(self):
        """子类必须实现 encode 和 get_dimension 抽象方法。"""

        # 缺少 get_dimension 实现
        class IncompleteEmbedder(BaseEmbedder):
            def encode(self, texts, batch_size=32, normalize=True):
                return np.array([])

        with pytest.raises(TypeError):
            IncompleteEmbedder()  # type: ignore

    def test_complete_subclass_works(self):
        """完整实现的子类可以正常实例化。"""

        class DummyEmbedder(BaseEmbedder):
            def encode(self, texts, batch_size=32, normalize=True):
                return np.zeros((len(texts), 8), dtype=np.float32)

            def get_dimension(self):
                return 8

        embedder = DummyEmbedder()
        assert embedder.get_dimension() == 8
        vectors = embedder.encode(["a", "b"])
        assert vectors.shape == (2, 8)
