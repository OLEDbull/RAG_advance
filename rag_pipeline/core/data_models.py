# -*- coding: utf-8 -*-
"""
核心数据模型
============
定义 RAG 流水线各层级间传递的数据结构,使用 dataclass 保证类型清晰、可序列化。

数据流:
    Document -> [Chunk, Chunk, ...] -> RetrievedItem -> GenerationResult
    Query 贯穿召回/精排/生成;EvaluationMetrics 由评估体系产出。

设计原则:
- 字段全部带类型注解,可选字段用 Optional
- 提供 to_dict / from_dict 便于序列化与测试
- 元数据字段统一用 dict,灵活扩展
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
import copy

from .utils import generate_id


@dataclass
class Document:
    """
    原始文档:解析前的输入单元。

    Attributes:
        doc_id: 文档唯一标识(自动生成)
        source_path: 文档来源路径
        file_type: 文件类型(pdf/docx/md/txt)
        content: 原始文本内容
        metadata: 附加元数据(作者、创建时间等)
        created_at: 入库时间戳
        updated_at: 最后更新时间戳
        schema_version: 数据模型版本号(用于向后兼容迁移)
    """

    source_path: str
    content: str = ""
    file_type: str = ""
    doc_id: str = field(default_factory=generate_id)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    schema_version: int = 2

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "schema_version": self.schema_version,
        }


@dataclass
class Chunk:
    """
    文本切片:预处理层产出的最小检索单元。

    Attributes:
        chunk_id: 切片唯一标识(自动生成)
        doc_id: 所属文档 ID
        content: 切片文本内容
        start_char: 在原文档中的起始字符位置
        end_char: 在原文档中的结束字符位置
        chunk_index: 在文档内的序号(从 0 开始)
        token_count: 近似 token 数量
        structure_type: 结构类型(heading/paragraph/table/list)
        metadata: 元数据(标题层级、页码、来源等)
        embedding: 向量化后的嵌入向量(None 表示未向量化)
        schema_version: 数据模型版本号
    """

    content: str
    doc_id: str = ""
    chunk_id: str = field(default_factory=generate_id)
    start_char: int = 0
    end_char: int = 0
    chunk_index: int = 0
    token_count: int = 0
    structure_type: str = "paragraph"
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    schema_version: int = 2

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典(embedding 字段不序列化,避免过大)。"""
        # embedding 可能是 numpy 数组或 Python list,需兼容处理
        if self.embedding is not None:
            if hasattr(self.embedding, "tolist"):
                emb_serialized = self.embedding.tolist()
            else:
                emb_serialized = list(self.embedding)
        else:
            emb_serialized = None

        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "structure_type": self.structure_type,
            "metadata": self.metadata,
            "has_embedding": self.embedding is not None,
            "embedding": emb_serialized,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """从字典反序列化。"""
        return cls(
            content=data.get("content", ""),
            doc_id=data.get("doc_id", ""),
            chunk_id=data.get("chunk_id", generate_id()),
            start_char=data.get("start_char", 0),
            end_char=data.get("end_char", 0),
            chunk_index=data.get("chunk_index", 0),
            token_count=data.get("token_count", 0),
            structure_type=data.get("structure_type", "paragraph"),
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
            schema_version=data.get("schema_version", 2),
        )


@dataclass
class Query:
    """
    查询对象:用户提问及检索过程中的状态载体。

    Attributes:
        query_id: 查询唯一标识
        text: 原始问题文本
        rewritten: 改写后的问题(可选,用于查询扩展)
        metadata: 查询附加上下文
    """

    text: str
    query_id: str = field(default_factory=generate_id)
    rewritten: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def effective_text(self) -> str:
        """获取有效查询文本:优先使用改写后的版本。"""
        return self.rewritten if self.rewritten else self.text

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "query_id": self.query_id,
            "text": self.text,
            "rewritten": self.rewritten,
            "metadata": self.metadata,
        }


@dataclass
class RetrievedItem:
    """
    检索结果项:召回层或精排层产出的候选片段。

    Attributes: 
        chunk: 对应的文本切片
        score: 检索/排序得分(越高越相关)
        source: 得分来源(bm25/vector/rrf/rerank)
        rank: 排名位置(从 1 开始)
    """

    chunk: Chunk
    score: float = 0.0
    source: str = ""
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "source": self.source,
            "rank": self.rank,
        }


@dataclass
class GenerationResult:
    """
    生成结果:生成层最终产出。

    Attributes:
        answer: LLM 生成的答案文本
        citations: 引用溯源列表,每项为引用的 chunk_id
        confidence: 置信度(0-1)
        query: 原始查询
        retrieved_items: 参与生成的检索结果
        metadata: 附加信息(模型名、耗时等)
        model_name: 生成使用的 LLM 模型名称
        schema_version: 数据模型版本号
    """

    answer: str = ""
    citations: List[str] = field(default_factory=list)
    confidence: float = 0.0
    query: Optional[Query] = None
    retrieved_items: List[RetrievedItem] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    model_name: str = ""
    schema_version: int = 2

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "answer": self.answer,
            "citations": self.citations,
            "confidence": self.confidence,
            "query": self.query.to_dict() if self.query else None,
            "retrieved_items": [item.to_dict() for item in self.retrieved_items],
            "metadata": self.metadata,
            "model_name": self.model_name,
            "schema_version": self.schema_version,
        }


@dataclass
class EvaluationMetrics:
    """
    评估指标:Ragas 全指标量化结果。

    Attributes:
        faithfulness: 忠实度(答案是否基于检索内容)
        answer_relevancy: 答案相关性
        context_precision: 上下文精确率
        context_recall: 上下文召回率
        answer_correctness: 答案正确性
        custom_metrics: 自定义扩展指标
    """

    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_correctness: float = 0.0
    custom_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "answer_correctness": self.answer_correctness,
            "custom_metrics": self.custom_metrics,
        }

    def summary(self) -> str:
        """生成可读的指标摘要字符串。"""
        lines = [
            f"忠实度(Faithfulness):     {self.faithfulness:.4f}",
            f"答案相关性(Relevancy):    {self.answer_relevancy:.4f}",
            f"上下文精确率(Precision):  {self.context_precision:.4f}",
            f"上下文召回率(Recall):     {self.context_recall:.4f}",
            f"答案正确性(Correctness):  {self.answer_correctness:.4f}",
        ]
        for name, value in self.custom_metrics.items():
            if not isinstance(value, (int, float)):
                continue
            lines.append(f"{name}: {value:.4f}")
        return "\n".join(lines)


@dataclass
class PipelineContext:
    """
    流水线上下文:贯穿一次完整问答的全局状态。

    用于在流水线各阶段间传递中间结果与配置,避免隐式全局变量。

    Attributes:
        query: 当前查询
        documents: 输入文档列表
        chunks: 预处理产出的切片
        retrieved_items: 召回层产出
        reranked_items: 精排层产出
        result: 生成层产出
        metrics: 评估层产出
        stage_timings: 各阶段耗时记录(秒)
        config_snapshot: 运行时配置快照
        cache_hit: 是否命中缓存
        trace_id: 链路追踪 ID
    """

    query: Optional[Query] = None
    documents: List[Document] = field(default_factory=list)
    chunks: List[Chunk] = field(default_factory=list)
    retrieved_items: List[RetrievedItem] = field(default_factory=list)
    reranked_items: List[RetrievedItem] = field(default_factory=list)
    result: Optional[GenerationResult] = None
    metrics: Optional[EvaluationMetrics] = None
    stage_timings: Dict[str, float] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = False
    trace_id: str = ""

    def record_timing(self, stage: str, seconds: float) -> None:
        """记录某阶段耗时。"""
        self.stage_timings[stage] = round(seconds, 4)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典(不含完整内容,用于日志摘要)。"""
        return {
            "query": self.query.to_dict() if self.query else None,
            "num_documents": len(self.documents),
            "num_chunks": len(self.chunks),
            "num_retrieved": len(self.retrieved_items),
            "num_reranked": len(self.reranked_items),
            "has_result": self.result is not None,
            "has_metrics": self.metrics is not None,
            "stage_timings": self.stage_timings,
            "config_snapshot": self.config_snapshot,
            "cache_hit": self.cache_hit,
            "trace_id": self.trace_id,
        }


@dataclass
class Memory:
    """
    记忆条目:短期记忆和长期记忆的统一数据结构。

    短期记忆(memory_type="short"):
    - 关联特定会话(session_id),记录对话中的关键信息
    - TTL 过期后自动清理

    长期记忆(memory_type="long"):
    - 跨会话共享,从高价值问答中提取
    - 基于重要性评分和时效性检索

    Attributes:
        content: 记忆内容文本
        memory_type: 记忆类型(short/long)
        memory_id: 记忆唯一标识(自动生成)
        session_id: 关联会话 ID(短期记忆必填,长期记忆为空)
        importance: 重要性分数 0-1(越高越重要)
        created_at: 创建时间(ISO 格式)
        expires_at: 过期时间(ISO 格式,空表示永不过期)
        metadata: 附加元数据(来源、关键词等)
        schema_version: 数据模型版本号
    """

    content: str
    memory_type: str = "short"
    memory_id: str = field(default_factory=generate_id)
    session_id: str = ""
    importance: float = 0.5
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    expires_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "memory_type": self.memory_type,
            "session_id": self.session_id,
            "importance": self.importance,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "metadata": self.metadata,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Memory":
        """从字典反序列化。"""
        return cls(
            content=data.get("content", ""),
            memory_type=data.get("memory_type", "short"),
            memory_id=data.get("memory_id", generate_id()),
            session_id=data.get("session_id", ""),
            importance=data.get("importance", 0.5),
            created_at=data.get("created_at", datetime.now().isoformat()),
            expires_at=data.get("expires_at", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", 1),
        )

    @property
    def is_expired(self) -> bool:
        """检查记忆是否已过期。"""
        if not self.expires_at:
            return False
        try:
            return datetime.now().isoformat() > self.expires_at
        except Exception:
            return False


def clone_chunk_with_metadata(chunk: Chunk, **extra: Any) -> Chunk:
    """
    浅拷贝 Chunk 并扩展其 metadata 字段。

    统一了 cross_encoder_reranker / noise_filter 中重复的:
        new_chunk = copy.copy(item.chunk)
        new_chunk.metadata = dict(item.chunk.metadata)
        new_chunk.metadata["_xxx"] = ...

    Args:
        chunk: 原始 Chunk 对象
        **extra: 要注入到 metadata 中的键值对

    Returns:
        新的 Chunk 对象,metadata 为原 metadata 的副本并合并 extra
    """
    new_chunk = copy.copy(chunk)
    new_chunk.metadata = dict(chunk.metadata)
    new_chunk.metadata.update(extra)
    return new_chunk
