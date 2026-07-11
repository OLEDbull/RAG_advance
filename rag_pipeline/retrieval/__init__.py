# -*- coding: utf-8 -*-
"""召回层:BM25 稀疏检索、向量稠密检索、RRF 排序融合。"""

from .embedder import BaseEmbedder, LocalEmbedder, ApiEmbedder, MockEmbedder, create_embedder
from .bm25_retriever import BM25Retriever
from .vector_retriever import VectorRetriever
from .rrf_fusion import RRFFusion
from .retriever import Retriever, retrieve

__all__ = [
    # Embedding 编码器
    "BaseEmbedder", "LocalEmbedder", "ApiEmbedder", "MockEmbedder", "create_embedder",
    # 检索器
    "BM25Retriever",
    "VectorRetriever",
    "RRFFusion",
    # 组合检索器
    "Retriever",
    "retrieve",
]
