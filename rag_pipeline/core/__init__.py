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
)
from .data_models import (
    Document,
    Chunk,
    Query,
    RetrievedItem,
    GenerationResult,
    EvaluationMetrics,
    PipelineContext,
)
from .utils import (
    generate_id,
    compute_hash,
    timed,
    safe_int_convert,
    truncate_text,
    merge_dicts,
    validate_non_empty,
    count_tokens_approx,
    tokenize_simple,
)

__all__ = [
    # 异常
    "RAGPipelineError", "ConfigError", "DocumentParseError", "ChunkingError",
    "RetrievalError", "RerankingError", "GenerationError", "EvaluationError",
    "ValidationError",
    # 数据模型
    "Document", "Chunk", "Query", "RetrievedItem", "GenerationResult",
    "EvaluationMetrics", "PipelineContext",
    # 工具
    "generate_id", "compute_hash", "timed", "safe_int_convert",
    "truncate_text", "merge_dicts", "validate_non_empty", "count_tokens_approx",
    "tokenize_simple",
]
