# -*- coding: utf-8 -*-
"""核心基础设施:数据模型、异常体系、通用工具。"""

from .exceptions import (
    RAGPipelineError,
    ConfigError,
    DocumentParseError,
    ChunkingError,
    RetrievalError,
    RerankingError,
    GenerationError,
    EvaluationError,
    ValidationError,
    StorageError,
    EmbeddingError,
    AuthError,
    stage_error,
)
from .data_models import (
    Document,
    Chunk,
    Query,
    RetrievedItem,
    GenerationResult,
    EvaluationMetrics,
    PipelineContext,
    Memory,
    clone_chunk_with_metadata,
)
from .utils import (
    generate_id,
    compute_hash,
    timed,
    safe_int_convert,
    safe_float,
    truncate_text,
    merge_dicts,
    validate_non_empty,
    count_tokens_approx,
    count_chinese_chars,
    tokenize_simple,
    token_jaccard,
    token_coverage,
    merge_tokens,
    l2_normalize,
    safe_call,
    optional_import,
    format_exception,
    get_settings_attr,
    safe_unlink,
)
from .api_client import ApiConfig, create_openai_client, close_client, ManagedClient

__all__ = [
    # 异常
    "RAGPipelineError", "ConfigError", "DocumentParseError", "ChunkingError",
    "RetrievalError", "RerankingError", "GenerationError", "EvaluationError",
    "ValidationError", "StorageError", "EmbeddingError", "AuthError",
    "stage_error",
    # 数据模型
    "Document", "Chunk", "Query", "RetrievedItem", "GenerationResult",
    "EvaluationMetrics", "PipelineContext", "Memory", "clone_chunk_with_metadata",
    # 工具
    "generate_id", "compute_hash", "timed", "safe_int_convert", "safe_float",
    "truncate_text", "merge_dicts", "validate_non_empty", "count_tokens_approx",
    "count_chinese_chars", "tokenize_simple", "token_jaccard", "token_coverage",
    "merge_tokens", "l2_normalize", "safe_call", "optional_import",
    "format_exception", "get_settings_attr", "safe_unlink",
    # API 客户端
    "ApiConfig", "create_openai_client", "close_client", "ManagedClient",
]
