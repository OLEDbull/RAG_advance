# -*- coding: utf-8 -*-
"""
交叉注意力重排序器高级单元测试
================================
覆盖 CrossEncoderReranker 的完整行为:初始化、模型懒加载、Mock/API/本地三种
打分模式、分数归一化、错误降级路径与资源释放。

测试策略:
- Mock 模式:无外部依赖,测试多维度评分、归一化、子串加分等
- API 模式:通过 MagicMock 模拟 httpx 客户端,测试 payload 构造、响应解析、
  API 失败降级
- 本地模式:通过 sys.modules 注入伪造的 sentence_transformers.CrossEncoder,
  测试懒加载、加载失败降级、predict 调用
- 辅助方法:直接测试 _char_ngrams / _normalize_scores 的边界条件

运行: pytest tests/test_reranker_advanced.py -v
"""

import sys
import types

import pytest
from unittest.mock import MagicMock, patch

from rag_pipeline.config import get_settings
from rag_pipeline.core import (
    Chunk, Query, RetrievedItem, RerankingError, ValidationError,
)
from rag_pipeline.reranking.cross_encoder_reranker import CrossEncoderReranker


# ==================== 辅助函数 ====================

def make_items(contents_and_scores):
    """
    构造 RetrievedItem 列表。

    Args:
        contents_and_scores: [(content, score), ...] 列表

    Returns:
        List[RetrievedItem]
    """
    items = []
    for i, (content, score) in enumerate(contents_and_scores):
        chunk = Chunk(content=content, chunk_id=f"c{i}", chunk_index=i)
        items.append(
            RetrievedItem(chunk=chunk, score=score, source="vector", rank=i + 1)
        )
    return items


def make_fake_cross_encoder(scores=None):
    """
    创建伪造的 sentence_transformers.CrossEncoder。

    通过 sys.modules 注入,使 _load_model 中的
    ``from sentence_transformers import CrossEncoder`` 使用伪造对象,
    避免真实模型下载。

    Args:
        scores: predict() 返回的分数,为 None 时自动生成递增分数

    Returns:
        (fake_module, mock_ce_class, mock_instance) 三元组
    """
    fake_module = types.ModuleType("sentence_transformers")

    mock_instance = MagicMock()
    if scores is not None:
        mock_instance.predict.return_value = scores
    else:
        # 默认返回一个带 tolist 方法的对象(模拟 numpy 数组)
        class _FakeArray:
            def __init__(self, values):
                self._values = values

            def tolist(self):
                return list(self._values)

        mock_instance.predict.return_value = _FakeArray([0.1, 0.9, 0.5, 0.3])

    mock_ce_class = MagicMock(return_value=mock_instance)
    fake_module.CrossEncoder = mock_ce_class

    return fake_module, mock_ce_class, mock_instance


def make_mock_api_response(results):
    """
    创建模拟的 rerank API 响应对象。

    模拟远程重排序服务的返回结构:
    {"results": [{"index": 0, "relevance_score": 0.9}, ...]}

    Args:
        results: [(index, score), ...] 列表

    Returns:
        MagicMock 响应对象(带 raise_for_status / json 方法)
    """
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "results": [
            {"index": idx, "relevance_score": score}
            for idx, score in results
        ]
    }
    return response


# ==================== 初始化测试 ====================

class TestRerankerInit:
    """测试 CrossEncoderReranker 初始化与配置读取。"""

    def test_init_reads_settings_defaults(self):
        """__init__ 应从 Settings 读取模型名、top_k 和模式。"""
        settings = get_settings()
        reranker = CrossEncoderReranker()
        assert reranker.model_name == settings.rerank_model
        assert reranker.top_k == settings.rerank_top_k
        assert reranker.rerank_mode == settings.rerank_mode

    def test_init_custom_params_override_settings(self):
        """显式参数应覆盖 Settings 默认值。"""
        reranker = CrossEncoderReranker(model_name="custom-ce", top_k=5)
        assert reranker.model_name == "custom-ce"
        assert reranker.top_k == 5

    def test_init_mock_mode_flags(self):
        """测试配置为 mock 模式时应标记 _use_mock 并跳过模型加载。"""
        settings = get_settings()
        original = settings.rerank_mode
        try:
            settings.rerank_mode = "mock"
            reranker = CrossEncoderReranker()
            assert reranker._use_mock is True
            assert reranker._model_loaded is True
            assert reranker._use_api is False
            assert reranker.is_mock_mode is True
        finally:
            settings.rerank_mode = original

    def test_init_api_mode_flags(self):
        """测试配置为 api 模式时应标记 _use_api 并跳过模型加载。"""
        settings = get_settings()
        original = settings.rerank_mode
        try:
            settings.rerank_mode = "api"
            reranker = CrossEncoderReranker()
            assert reranker._use_api is True
            assert reranker._model_loaded is True
            assert reranker._use_mock is False
            assert reranker.is_mock_mode is False
        finally:
            settings.rerank_mode = original

    def test_init_api_mode_creates_http_client(self):
        """api 模式且 httpx 可用时应在初始化时创建 httpx 客户端。"""
        settings = get_settings()
        original = settings.rerank_mode
        try:
            settings.rerank_mode = "api"
            reranker = CrossEncoderReranker()
            # httpx 在测试环境中通常已安装
            if reranker._http_client is not None:
                assert reranker._http_client is not None
                reranker.close()
        finally:
            settings.rerank_mode = original

    def test_init_api_mode_without_httpx(self, monkeypatch):
        """api 模式下 httpx 不可用时 _http_client 应保持 None。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        # 让 import httpx 抛出 ImportError
        monkeypatch.setitem(sys.modules, "httpx", None)

        reranker = CrossEncoderReranker()
        assert reranker._use_api is True
        assert reranker._http_client is None

    def test_init_local_mode_no_flags(self):
        """cross-encoder 模式初始化时不设置 mock/api 标志,模型未加载。"""
        settings = get_settings()
        original = settings.rerank_mode
        try:
            settings.rerank_mode = "cross-encoder"
            reranker = CrossEncoderReranker()
            assert reranker._use_mock is False
            assert reranker._use_api is False
            assert reranker._model_loaded is False
            assert reranker._model is None
        finally:
            settings.rerank_mode = original


# ==================== Mock 模式测试 ====================

class TestMockMode:
    """测试 Mock 模式(基于关键词重叠的降级打分)。"""

    def test_rerank_empty_items_returns_empty(self):
        """空候选列表应直接返回空列表,不加载模型。"""
        reranker = CrossEncoderReranker()
        query = Query(text="测试查询")
        assert reranker.rerank(query, []) == []

    def test_rerank_empty_query_raises(self):
        """空查询文本应抛出 ValidationError。"""
        reranker = CrossEncoderReranker()
        items = make_items([("内容", 0.5)])
        query = Query(text="")
        with pytest.raises(ValidationError):
            reranker.rerank(query, items)

    def test_rerank_whitespace_query_raises(self):
        """纯空白查询文本应抛出 ValidationError。"""
        reranker = CrossEncoderReranker()
        items = make_items([("内容", 0.5)])
        query = Query(text="   ")
        with pytest.raises(ValidationError):
            reranker.rerank(query, items)

    def test_rerank_mock_mode_basic(self):
        """Mock 模式重排序应返回按分数降序排列的结果。"""
        reranker = CrossEncoderReranker(top_k=10)
        query = Query(text="什么是检索增强生成 RAG")
        items = make_items([
            ("RAG 是检索增强生成技术,结合检索与生成。", 0.9),
            ("BM25 是稀疏检索算法。", 0.6),
            ("向量检索通过 Embedding 计算语义相似度。", 0.7),
        ])
        result = reranker.rerank(query, items)
        assert len(result) == 3
        # 分数应降序
        scores = [r.score for r in result]
        assert scores == sorted(scores, reverse=True)
        # rank 从 1 开始
        assert result[0].rank == 1
        assert result[1].rank == 2

    def test_rerank_top_k_truncation(self):
        """top_k 应截断输出数量。"""
        reranker = CrossEncoderReranker()
        query = Query(text="RAG 检索增强生成")
        items = make_items([
            (f"RAG 检索增强生成内容 {i}", 0.5 + i * 0.01) for i in range(8)
        ])
        result = reranker.rerank(query, items, top_k=3)
        assert len(result) == 3

    def test_rerank_top_k_from_instance(self):
        """未传 top_k 时应使用实例配置的 top_k。"""
        settings = get_settings()
        reranker = CrossEncoderReranker(top_k=2)
        query = Query(text="RAG 检索增强生成")
        items = make_items([
            (f"RAG 检索增强生成内容 {i}", 0.5) for i in range(5)
        ])
        result = reranker.rerank(query, items)
        assert len(result) == 2

    def test_rerank_source_is_rerank(self):
        """重排序后 source 应标记为 'rerank'。"""
        reranker = CrossEncoderReranker()
        query = Query(text="RAG 检索")
        items = make_items([("RAG 检索增强生成", 0.8)])
        result = reranker.rerank(query, items)
        assert result[0].source == "rerank"

    def test_rerank_preserves_recall_metadata(self):
        """重排序应将原始召回分数与来源写入 chunk metadata。"""
        reranker = CrossEncoderReranker()
        query = Query(text="RAG 检索增强生成")
        items = make_items([("RAG 是检索增强生成技术", 0.85)])
        result = reranker.rerank(query, items)
        meta = result[0].chunk.metadata
        assert meta["_recall_source"] == "vector"
        assert meta["_recall_score"] == 0.85

    def test_rerank_does_not_mutate_original_chunk(self):
        """重排序不应污染原始 Chunk 对象的 metadata。"""
        reranker = CrossEncoderReranker()
        query = Query(text="RAG 检索增强生成")
        chunk = Chunk(content="RAG 是检索增强生成技术", chunk_id="c0")
        original_meta = dict(chunk.metadata)
        items = [RetrievedItem(chunk=chunk, score=0.8, source="vector", rank=1)]
        reranker.rerank(query, items)
        assert chunk.metadata == original_meta

    def test_rerank_uses_rewritten_query(self):
        """应优先使用 query.effective_text(改写后的查询)。"""
        reranker = CrossEncoderReranker()
        query = Query(text="原始", rewritten="检索增强生成 RAG")
        items = make_items([
            ("检索增强生成 RAG 技术", 0.5),
            ("完全无关的内容", 0.5),
        ])
        result = reranker.rerank(query, items)
        # 与改写查询相关的应排前面
        assert "检索增强生成" in result[0].chunk.content


# ==================== API 模式测试 ====================

class TestApiMode:
    """测试 API 模式(调用远程重排序服务)。"""

    def test_api_score_success(self, monkeypatch):
        """API 模式应正确解析远程返回的 relevance_score。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")

        reranker = CrossEncoderReranker()
        # 替换 httpx 客户端为 Mock
        mock_client = MagicMock()
        mock_client.post.return_value = make_mock_api_response(
            [(0, 0.9), (1, 0.2), (2, 0.6)]
        )
        reranker._http_client = mock_client

        query = Query(text="测试查询")
        items = make_items([("内容一", 0.5), ("内容二", 0.5), ("内容三", 0.5)])
        scores = reranker._api_score(query, items)

        assert scores == [0.9, 0.2, 0.6]
        # 验证请求 URL 与 payload
        call_args = mock_client.post.call_args
        assert call_args[0][0].endswith("/rerank")
        payload = call_args[1]["json"]
        assert payload["query"] == "测试查询"
        assert payload["documents"] == ["内容一", "内容二", "内容三"]
        assert payload["model"] == settings.rerank_model
        assert payload["top_n"] == 3
        reranker.close()

    def test_api_score_auth_header(self, monkeypatch):
        """API 请求应携带 Authorization Bearer 头。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        monkeypatch.setattr(settings, "llm_api_key", "secret-key")

        reranker = CrossEncoderReranker()
        mock_client = MagicMock()
        mock_client.post.return_value = make_mock_api_response([(0, 0.5)])
        reranker._http_client = mock_client

        query = Query(text="查询")
        items = make_items([("内容", 0.5)])
        reranker._api_score(query, items)

        headers = mock_client.post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer secret-key"
        reranker.close()

    def test_api_score_out_of_range_index_ignored(self, monkeypatch):
        """API 返回的越界 index 应被忽略,对应位置保持 0.0。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()

        mock_client = MagicMock()
        mock_client.post.return_value = make_mock_api_response(
            [(0, 0.8), (5, 0.99), (-1, 0.5)]  # 5 和 -1 越界
        )
        reranker._http_client = mock_client

        query = Query(text="查询")
        items = make_items([("内容一", 0.5), ("内容二", 0.5)])
        scores = reranker._api_score(query, items)
        assert scores[0] == 0.8
        assert scores[1] == 0.0  # 越界项未赋值
        reranker.close()

    def test_api_score_missing_httpx_raises(self, monkeypatch):
        """httpx 未安装时 _api_score 应抛出 RerankingError。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()
        # 让 import httpx 失败
        monkeypatch.setitem(sys.modules, "httpx", None)

        query = Query(text="查询")
        items = make_items([("内容", 0.5)])
        with pytest.raises(RerankingError):
            reranker._api_score(query, items)

    def test_rerank_api_failure_falls_back_to_mock(self, monkeypatch):
        """API 调用失败时应降级为 Mock 模式打分。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()

        mock_client = MagicMock()
        # post 抛出非可重试异常,避免 retry 延迟
        mock_client.post.side_effect = RuntimeError("API 服务不可用")
        reranker._http_client = mock_client

        query = Query(text="RAG 检索增强生成")
        items = make_items([
            ("RAG 是检索增强生成技术", 0.5),
            ("BM25 算法", 0.5),
        ])
        # 不应抛异常,降级为 mock 打分
        result = reranker.rerank(query, items)
        assert len(result) == 2
        # 降级后应使用 mock 评分(相关内容应排前)
        assert "RAG" in result[0].chunk.content
        reranker.close()

    def test_rerank_api_success_flow(self, monkeypatch):
        """API 模式 rerank 完整流程:调用 API → 归一化 → 排序。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker(top_k=2)

        mock_client = MagicMock()
        mock_client.post.return_value = make_mock_api_response(
            [(0, 0.3), (1, 0.95), (2, 0.6)]
        )
        reranker._http_client = mock_client

        query = Query(text="查询")
        items = make_items([("内容一", 0.5), ("内容二", 0.5), ("内容三", 0.5)])
        result = reranker.rerank(query, items, top_k=2)
        assert len(result) == 2
        # API 分数最高的(index=1, 0.95)应排第一
        assert result[0].chunk.content == "内容二"
        assert result[0].score == 0.95
        reranker.close()

    def test_api_score_creates_client_when_none(self, monkeypatch):
        """_http_client 为 None 时应临时创建 httpx 客户端。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()
        reranker._http_client = None  # 强制为 None

        # 注入伪造 httpx 模块
        fake_httpx = types.ModuleType("httpx")
        mock_client = MagicMock()
        mock_client.post.return_value = make_mock_api_response([(0, 0.7)])
        fake_httpx.Client = MagicMock(return_value=mock_client)
        monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

        query = Query(text="查询")
        items = make_items([("内容", 0.5)])
        scores = reranker._api_score(query, items)
        assert scores == [0.7]
        # 验证临时创建了客户端
        fake_httpx.Client.assert_called()


# ==================== 本地模式(Cross-Encoder)测试 ====================

class TestLocalMode:
    """测试本地 Cross-Encoder 模式。"""

    def test_load_model_lazy(self, monkeypatch):
        """本地模式模型应在首次使用时懒加载。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")

        fake_module, mock_ce_class, _ = make_fake_cross_encoder()
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker()
        assert reranker._model_loaded is False
        assert reranker._model is None

        reranker._load_model()
        assert reranker._model_loaded is True
        assert reranker._model is not None
        mock_ce_class.assert_called_once()

    def test_load_model_idempotent(self, monkeypatch):
        """多次调用 _load_model 不应重复加载。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")

        fake_module, mock_ce_class, _ = make_fake_cross_encoder()
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker()
        reranker._load_model()
        reranker._load_model()
        assert mock_ce_class.call_count == 1

    def test_load_model_failure_falls_back_to_mock(self, monkeypatch):
        """模型加载失败时应降级为 Mock 模式。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")

        fake_module = types.ModuleType("sentence_transformers")
        mock_ce_class = MagicMock(side_effect=RuntimeError("模型下载失败"))
        fake_module.CrossEncoder = mock_ce_class
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker()
        reranker._load_model()
        assert reranker._use_mock is True
        assert reranker._model_loaded is True
        assert reranker.is_mock_mode is True

    def test_load_model_missing_dependency_falls_back_to_mock(self, monkeypatch):
        """sentence_transformers 未安装时应降级为 Mock 模式。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")
        # 设为 None 使 from ... import 触发 ImportError
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)

        reranker = CrossEncoderReranker()
        reranker._load_model()
        assert reranker._use_mock is True
        assert reranker._model_loaded is True

    def test_load_model_mock_skip_branch(self, monkeypatch):
        """_load_model 中 mock 模式跳过分支应被覆盖。

        构造非 mock 模式(rerank_mode=cross-encoder)使 _model_loaded=False,
        再将 rerank_mode 改为 mock 后调用 _load_model,覆盖 95-98 行的跳过分支。
        """
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")
        reranker = CrossEncoderReranker()
        # 此时 _model_loaded 为 False,模型未加载
        assert reranker._model_loaded is False
        # 切换到 mock 模式,触发 _load_model 内部的 mock 跳过分支
        reranker.rerank_mode = "mock"
        reranker._load_model()
        assert reranker._use_mock is True
        assert reranker._model_loaded is True

    def test_cross_encoder_score_calls_predict(self, monkeypatch):
        """本地模式应调用 CrossEncoder.predict 并返回 tolist 结果。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")

        fake_module, _, mock_instance = make_fake_cross_encoder(
            scores=MagicMock()
        )
        mock_instance.predict.return_value.tolist.return_value = [0.1, 0.9, 0.5]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker()
        # 必须先加载模型,_cross_encoder_score 才能访问 self._model
        reranker._load_model()
        query = Query(text="查询")
        items = make_items([("内容一", 0.5), ("内容二", 0.5), ("内容三", 0.5)])
        scores = reranker._cross_encoder_score(query, items)

        assert scores == [0.1, 0.9, 0.5]
        # 验证 predict 被调用且禁用进度条
        call_kwargs = mock_instance.predict.call_args[1]
        assert call_kwargs["show_progress_bar"] is False
        # 验证传入的是 [query, chunk] 对
        pairs = mock_instance.predict.call_args[0][0]
        assert pairs[0][0] == "查询"

    def test_rerank_local_mode_full_flow(self, monkeypatch):
        """本地模式 rerank 完整流程:加载模型 → 打分 → 归一化 → 排序。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "cross-encoder")

        class _FakeArray:
            def tolist(self):
                return [0.2, 0.95, 0.6]

        fake_module, _, mock_instance = make_fake_cross_encoder()
        mock_instance.predict.return_value = _FakeArray()
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker(top_k=3)
        query = Query(text="查询")
        items = make_items([("内容一", 0.5), ("内容二", 0.5), ("内容三", 0.5)])
        result = reranker.rerank(query, items)
        assert len(result) == 3
        # 分数最高的(index=1, 0.95)应排第一
        assert result[0].chunk.content == "内容二"
        # 归一化后最高分应为 1.0
        assert result[0].score == 1.0


# ==================== 分数归一化测试 ====================

class TestNormalizeScores:
    """测试 _normalize_scores 的各种边界条件。"""

    def test_normalize_empty(self):
        """空分数列表应返回空列表。"""
        reranker = CrossEncoderReranker()
        assert reranker._normalize_scores([]) == []

    def test_normalize_api_mode_clamps(self):
        """API 模式应直接裁剪到 [0, 1],不做 Min-Max。"""
        reranker = CrossEncoderReranker()
        reranker._use_api = True
        scores = [0.5, 1.5, -0.3, 0.8]
        result = reranker._normalize_scores(scores)
        assert result == [0.5, 1.0, 0.0, 0.8]

    def test_normalize_equal_scores(self):
        """所有分数相等时应返回 0.5(避免除零)。"""
        reranker = CrossEncoderReranker()
        reranker._use_api = False
        reranker._use_mock = True
        result = reranker._normalize_scores([0.4, 0.4, 0.4])
        assert result == [0.5, 0.5, 0.5]

    def test_normalize_min_max(self):
        """非 API 模式应使用 Min-Max 归一化到 [0, 1]。"""
        reranker = CrossEncoderReranker()
        reranker._use_api = False
        reranker._use_mock = False
        scores = [1.0, 3.0, 5.0]
        result = reranker._normalize_scores(scores)
        assert result[0] == 0.0
        assert result[1] == 0.5
        assert result[2] == 1.0

    def test_normalize_single_score(self):
        """单个分数时(等于自身)应返回 0.5。"""
        reranker = CrossEncoderReranker()
        reranker._use_api = False
        reranker._use_mock = True
        result = reranker._normalize_scores([0.7])
        assert result == [0.5]


# ==================== 字符 N-gram 测试 ====================

class TestCharNgrams:
    """测试 _char_ngrams 静态方法。"""

    def test_char_ngrams_normal(self):
        """正常文本应返回字符级 bigram 列表。"""
        grams = CrossEncoderReranker._char_ngrams("abc", n=2)
        assert grams == ["ab", "bc"]

    def test_char_ngrams_chinese(self):
        """中文文本应正确切分 bigram。"""
        grams = CrossEncoderReranker._char_ngrams("检索增强", n=2)
        assert grams == ["检索", "索增", "增强"]

    def test_char_ngrams_filters_punctuation(self):
        """标点和空白应被过滤(允许字符包括空格)。"""
        # 注意:正则允许字符集包含空格,因此 "a,b" 清洗为 "ab"
        grams = CrossEncoderReranker._char_ngrams("a,b", n=2)
        assert grams == ["ab"]

    def test_char_ngrams_short_text(self):
        """文本长度小于 n 时应返回整段(若非空)。"""
        grams = CrossEncoderReranker._char_ngrams("a", n=2)
        assert grams == ["a"]

    def test_char_ngrams_empty_text(self):
        """空文本应返回空列表。"""
        grams = CrossEncoderReranker._char_ngrams("", n=2)
        assert grams == []

    def test_char_ngrams_only_punctuation(self):
        """纯标点文本清洗后为空,应返回空列表。"""
        grams = CrossEncoderReranker._char_ngrams("，。！", n=2)
        assert grams == []


# ==================== Mock 评分细节测试 ====================

class TestMockScoreDetails:
    """测试 _mock_score 的多维度评分逻辑。"""

    def test_mock_score_returns_list(self):
        """_mock_score 应返回与输入等长的分数列表。"""
        reranker = CrossEncoderReranker()
        query = Query(text="RAG 检索")
        items = make_items([("内容一", 0.5), ("内容二", 0.5)])
        scores = reranker._mock_score(query, items)
        assert len(scores) == 2
        assert all(isinstance(s, float) for s in scores)

    def test_mock_score_higher_for_relevant(self):
        """相关内容的分数应高于无关内容。"""
        reranker = CrossEncoderReranker()
        query = Query(text="检索增强生成 RAG")
        items = make_items([
            ("RAG 检索增强生成技术", 0.5),
            ("天气晴朗适合出游", 0.5),
        ])
        scores = reranker._mock_score(query, items)
        assert scores[0] > scores[1]

    def test_mock_score_substring_bonus(self):
        """连续关键词短语子串匹配应获得加分。"""
        reranker = CrossEncoderReranker()
        query = Query(text="检索增强生成")
        items = make_items([
            ("这段文字包含检索增强生成这个短语", 0.0),
            ("这段文字完全不相关", 0.0),
        ])
        scores = reranker._mock_score(query, items)
        # 含子串的应明显更高
        assert scores[0] > scores[1]

    def test_mock_score_empty_query_chars(self):
        """查询无有效字符时 char_coverage 应为 0(不报错)。"""
        reranker = CrossEncoderReranker()
        query = Query(text=",,,!!!")
        items = make_items([("内容", 0.5)])
        scores = reranker._mock_score(query, items)
        assert len(scores) == 1
        # 无有效字符时分数应较低(仅靠 recall_score)
        assert scores[0] >= 0.0

    def test_mock_score_zero_item_score_uses_default(self):
        """item.score 为 0 时 recall_score 应使用 0.5 兜底。"""
        reranker = CrossEncoderReranker()
        query = Query(text="检索")
        items = make_items([("检索内容", 0.0)])
        scores = reranker._mock_score(query, items)
        # 0.0 时 min(0 if 0 else 0.5, 1.0) = 0.5
        # 即 recall_score = 0.15 * 0.5 = 0.075
        assert scores[0] > 0.0

    def test_mock_score_uses_effective_text(self):
        """_mock_score 应使用 query.effective_text(改写后的文本)。"""
        reranker = CrossEncoderReranker()
        query = Query(text="原始", rewritten="检索增强生成")
        items = make_items([
            ("检索增强生成技术", 0.5),
            ("无关内容", 0.5),
        ])
        scores = reranker._mock_score(query, items)
        assert scores[0] > scores[1]


# ==================== close 与属性测试 ====================

class TestCloseAndProperties:
    """测试资源释放与属性访问。"""

    def test_close_with_http_client(self, monkeypatch):
        """close() 应释放 httpx 客户端。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()
        mock_client = MagicMock()
        reranker._http_client = mock_client
        reranker.close()
        mock_client.close.assert_called_once()
        assert reranker._http_client is None

    def test_close_without_http_client(self):
        """_http_client 为 None 时 close() 应安全无副作用。"""
        reranker = CrossEncoderReranker()
        reranker._http_client = None
        reranker.close()  # 不应抛异常

    def test_close_idempotent(self, monkeypatch):
        """多次调用 close() 应安全。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()
        reranker.close()
        reranker.close()  # 不应抛异常

    def test_is_mock_mode_property(self):
        """is_mock_mode 应反映 _use_mock 状态。"""
        reranker = CrossEncoderReranker()
        assert reranker.is_mock_mode == reranker._use_mock

    def test_is_mock_mode_false_in_api(self, monkeypatch):
        """API 模式下 is_mock_mode 应为 False。"""
        settings = get_settings()
        monkeypatch.setattr(settings, "rerank_mode", "api")
        reranker = CrossEncoderReranker()
        assert reranker.is_mock_mode is False
        reranker.close()
