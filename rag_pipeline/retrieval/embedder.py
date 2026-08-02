# -*- coding: utf-8 -*-
"""
Embedding 编码器抽象层
======================
支持本地 SentenceTransformer 与 API 调用两种模式。

设计模式:策略模式(对标 llm_generator.py)
- BaseEmbedder 为抽象基类,定义统一接口
- LocalEmbedder 使用 sentence-transformers 本地编码
- ApiEmbedder 调用 OpenAI 兼容 /v1/embeddings API
- create_embedder 工厂函数根据配置创建实例

特性:
- 统一接口:encode(texts, batch_size, normalize) -> np.ndarray
- API 模式无需下载模型,直接调用远程服务
- L2 归一化保证两种模式下行为一致
- 批量编码提升效率(API 模式自动分批请求)
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import RetrievalError, EmbeddingError, stage_error
from rag_pipeline.core.retry import retry_with_backoff, OPENAI_RETRYABLE
from rag_pipeline.core.cache_utils import TTLCache
from rag_pipeline.core.utils import l2_normalize, compute_hash
from rag_pipeline.core.api_client import ApiConfig, ManagedClient


# ==================== 抽象基类 ====================

class BaseEmbedder(ABC):
    """
    Embedding 编码器抽象基类。

    定义统一的文本编码接口,LocalEmbedder 与 ApiEmbedder 均实现此接口。
    """

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def encode(self, texts: List[str], batch_size: int = 32,
               normalize: bool = True) -> np.ndarray:
        """
        将文本列表编码为向量矩阵。

        Args:
            texts: 待编码的文本列表
            batch_size: 批量大小(local 模式控制 GPU/CPU 批处理,
                      api 模式控制单次请求数量)
            normalize: 是否对输出向量做 L2 归一化

        Returns:
            (N, dim) 的 float32 向量矩阵,N = len(texts)

        Raises:
            RetrievalError: 编码失败
        """
        ...

    @abstractmethod
    def get_dimension(self) -> int:
        """返回向量维度。"""
        ...


# ==================== 本地 Embedding ====================

class LocalEmbedder(BaseEmbedder):
    """
    本地 Embedding 编码器。

    基于 sentence-transformers 库加载并使用本地模型。
    首次使用需从 HuggingFace Hub 下载模型(后续有缓存)。
    """

    def __init__(self, model_name: str = ""):
        super().__init__()
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._dimension = settings.embedding_dim
        self._model = None
        self._loaded = False

    def _load_model(self) -> None:
        """懒加载 SentenceTransformer 模型。"""
        if self._loaded:
            return

        with stage_error(
            EmbeddingError,
            f"本地 Embedding 模型加载: {self.model_name}",
            logger=self.logger,
        ):
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise EmbeddingError(
                    "sentence-transformers 未安装,无法使用 local 模式",
                    context={"install": "pip install sentence-transformers"},
                    cause=e,
                ) from e

            self.logger.info("加载本地 Embedding 模型: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            # 更新实际维度(兼容新旧版本 API)
            try:
                self._dimension = self._model.get_embedding_dimension()
            except AttributeError:
                # 旧版本 API
                self._dimension = self._model.get_sentence_embedding_dimension()
            self._loaded = True
            self.logger.info(
                "本地模型加载成功,向量维度: %d", self._dimension,
            )

    def encode(self, texts: List[str], batch_size: int = 32,
               normalize: bool = True) -> np.ndarray:
        """使用本地 SentenceTransformer 编码文本列表。"""
        self._load_model()

        vectors = self._model.encode(
            texts, batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=normalize,
        )
        return np.array(vectors, dtype=np.float32)

    def get_dimension(self) -> int:
        """返回向量维度(首次调用时触发模型加载以获取实际维度)。"""
        self._load_model()
        return self._dimension


# ==================== API Embedding ====================

class ApiEmbedder(BaseEmbedder):
    """
    API Embedding 编码器。

    通过 OpenAI 兼容的 /v1/embeddings 接口调用远程服务。
    无需下载模型,但需要网络连接与有效 API Key。
    支持 Silicon Flow / OpenAI 等兼容服务。
    """

    def __init__(self, api_base: str = "", api_key: str = "",
                 model: str = "", dimension: int = 0):
        super().__init__()
        settings = get_settings()
        self.api_base = api_base or settings.embedding_api_base
        # 优先使用独立的 embedding_api_key,为空时回退到 llm_api_key
        self.api_key = api_key or settings.embedding_api_key or settings.llm_api_key
        self.model = model or settings.embedding_model
        self._dimension = dimension or settings.embedding_dim

        # 单条文本编码缓存(查询向量缓存),避免相同查询重复调用 API
        # 仅缓存单条文本(查询),批量编码(文档入库)不缓存
        self._encode_cache = TTLCache(ttl=300, max_entries=2000)

        if not self.api_base or not self.api_key:
            raise RetrievalError(
                "API Embedding 需要配置 api_base 与 api_key",
                context={
                    "api_base": self.api_base or "(空)",
                    "api_key": self.api_key or "(空)",
                    "model": self.model,
                },
            )

        # 使用托管式客户端(延迟创建 + 安全释放)
        api_config = ApiConfig(
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            timeout=settings.request_timeout or 60,
        )
        self._managed_client = ManagedClient(api_config)

    def _get_client(self):
        """获取复用的 OpenAI 客户端(委托给 ManagedClient)。"""
        return self._managed_client.get()

    def _get_cached_encode(self, text: str, normalize: bool) -> Optional[np.ndarray]:
        """从缓存获取单条文本编码结果(命中且未过期时返回向量副本)。"""
        if not normalize:
            return None
        return self._encode_cache.get(text)

    def _set_cached_encode(self, text: str, vec: np.ndarray, normalize: bool) -> None:
        """缓存单条文本编码结果。"""
        if not normalize:
            return
        self._encode_cache.set(text, vec)

    def encode(self, texts: List[str], batch_size: int = 32,
               normalize: bool = True) -> np.ndarray:
        """通过 API 编码文本列表,支持分批请求、重试和降级。"""
        with stage_error(
            EmbeddingError,
            "API Embedding 编码",
            context={"model": self.model, "text_count": len(texts)},
            logger=self.logger,
        ):
            if not texts:
                return np.array([], dtype=np.float32).reshape(0, self._dimension)

            # 单条文本(查询编码)走缓存,避免相同查询重复调用 API
            if len(texts) == 1:
                cached = self._get_cached_encode(texts[0], normalize)
                if cached is not None:
                    self.logger.debug("API Embedding 缓存命中: '%s'", texts[0][:30])
                    return cached.reshape(1, -1)

            try:
                client = self._get_client()
            except ImportError as e:
                raise EmbeddingError(
                    "openai 库未安装,无法使用 api 模式",
                    context={"install": "pip install openai"},
                    cause=e,
                ) from e

            self.logger.info("API Embedding 编码: %d 个文本, 模型=%s", len(texts), self.model)

            all_embeddings: List[List[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                # 带重试的 API 调用(仅对网络/限流异常重试)
                batch_vecs = retry_with_backoff(
                    lambda b=batch: client.embeddings.create(
                        model=self.model,
                        input=b,
                        encoding_format="float",
                    ),
                    retryable_exceptions=OPENAI_RETRYABLE,
                )
                all_embeddings.extend([item.embedding for item in batch_vecs.data])

            vectors = np.array(all_embeddings, dtype=np.float32)

            # 校验返回向量维度
            actual_dim = vectors.shape[1]
            if actual_dim != self._dimension:
                self.logger.warning(
                    "API 返回维度(%d)与配置维度(%d)不一致,使用实际值",
                    actual_dim, self._dimension,
                )
                self._dimension = actual_dim

            # L2 归一化(Silicon Flow API 不保证返回归一化向量)
            if normalize:
                vectors = l2_normalize(vectors)

            self.logger.info("API Embedding 编码完成: %d 个向量", len(vectors))

            # 单条文本(查询编码)写入缓存
            if len(texts) == 1:
                self._set_cached_encode(texts[0], vectors[0], normalize)

            return vectors

    def close(self):
        """释放客户端资源。"""
        self._managed_client.close()
        self._encode_cache.clear()

    def get_dimension(self) -> int:
        """返回向量维度(来自配置)。"""
        return self._dimension


# ==================== Mock Embedding(测试/无依赖环境) ====================

class MockEmbedder(BaseEmbedder):
    """
    Mock Embedding 编码器:基于内容哈希生成确定性向量。

    无需任何外部依赖(不下载模型、不调用 API),向量由文本 MD5
    哈希确定性生成,保证相同文本始终产生相同向量。
    用于测试环境或无网络/无 GPU 的最小化运行场景。
    """

    # Mock 默认维度(与 MiniLM-L6-v2 一致,保证兼容)
    _MOCK_DIM = 384

    def __init__(self, dimension: int = 0):
        super().__init__()
        settings = get_settings()
        self._dimension = dimension or settings.embedding_dim or self._MOCK_DIM

    def encode(self, texts: List[str], batch_size: int = 32,
               normalize: bool = True) -> np.ndarray:
        """基于 MD5 哈希生成确定性向量。"""
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            # compute_hash 返回十六进制字符串,转回原始字节以保持与
            # hashlib.md5(...).digest() 完全一致的确定性向量生成行为
            h = bytes.fromhex(compute_hash(text))
            for j in range(self._dimension):
                vectors[i][j] = h[j % len(h)] / 255.0

        if normalize:
            vectors = l2_normalize(vectors)

        return vectors

    def get_dimension(self) -> int:
        return self._dimension


# ==================== 工厂函数 ====================

def create_embedder(mode: str = "") -> BaseEmbedder:
    """
    根据模式创建 Embedding 编码器实例。

    Args:
        mode: 模式(local/api/mock),默认从配置读取

    Returns:
        BaseEmbedder 实例

    Raises:
        RetrievalError: 模式不支持或配置缺失
    """
    settings = get_settings()
    embed_mode = mode or settings.embedding_mode or "local"

    if embed_mode == "local":
        return LocalEmbedder()
    elif embed_mode == "api":
        return ApiEmbedder()
    elif embed_mode == "mock":
        return MockEmbedder()
    else:
        raise RetrievalError(
            f"不支持的 Embedding 模式: {embed_mode}",
            context={"supported": ["local", "api", "mock"]},
        )


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== Embedding 编码器自测 ===")
    print(f"当前模式: {get_settings().embedding_mode}")

    embedder = create_embedder()
    print(f"编码器类型: {embedder.__class__.__name__}")
    print(f"向量维度: {embedder.get_dimension()}")

    test_texts = [
        "RAG 是检索增强生成技术。",
        "BM25 是基于词频与逆文档频率的稀疏检索算法。",
        "向量检索通过 Embedding 编码计算语义相似度。",
    ]

    vectors = embedder.encode(test_texts, batch_size=32, normalize=True)
    print(f"\n编码结果: shape={vectors.shape}, dtype={vectors.dtype}")
    print(f"向量范数(L2): {[round(np.linalg.norm(v), 4) for v in vectors]}")

    print("\n=== 自测完成 ===")
