# -*- coding: utf-8 -*-
"""
可观测性模块
============
为 RAG 流水线提供生产级可观测性能力,涵盖四大支柱:

1. **指标收集 (metrics)**: 轻量级 Prometheus 指标收集器,纯标准库实现,
   支持 Counter / Gauge / Histogram 三种类型,输出标准 exposition 格式。

2. **结构化日志 (logger)**: JSON 格式结构化日志,支持上下文注入,
   便于 ELK / Loki 等日志采集系统解析。

3. **链路追踪 (tracing)**: 轻量级 span 追踪,支持嵌套、自动计时、
   属性记录与树形查询,最近 1000 条保存在内存中。

4. **健康检查 (health)**: 组件级健康检查,内置 database / faiss_index /
   llm_api / embedding_api 检查项,支持自定义注册与超时保护。

设计原则:
- 纯标准库实现,零外部依赖
- 线程安全,所有操作加锁保护
- 静默降级,可观测性操作失败绝不影响业务流程
- 完整类型注解,Python 3.11+

快速开始::

    from rag_pipeline.observability import (
        setup_structured_logging, get_logger, log_context,
        MetricsCollector, Tracer, trace_context,
        HealthChecker, get_health_checker,
    )

    # 1. 初始化结构化日志
    setup_structured_logging(level="INFO")

    # 2. 指标收集
    metrics = MetricsCollector()
    metrics.inc_counter("rag_queries_total")
    metrics.observe_histogram("rag_query_latency_seconds", 0.35)

    # 3. 链路追踪
    tracer = Tracer()
    with tracer.trace_context("query") as span:
        span.set_attribute("query", "什么是RAG")
        with tracer.trace_context("retrieval"):
            pass

    # 4. 健康检查
    checker = HealthChecker()
    health_report = checker.check_health()
"""

from .metrics import MetricsCollector
from .logger import (
    setup_structured_logging,
    get_logger,
    log_context,
    JsonFormatter,
)
from .tracing import (
    Tracer,
    Span,
    trace_context,
    get_tracer,
)
from .health import (
    HealthChecker,
    get_health_checker,
)
from .audit_logger import (
    AuditLogger,
    AuditRecord,
    AuditEventType,
    get_audit_logger,
    reset_audit_logger,
)

__all__ = [
    # 指标
    "MetricsCollector",
    # 日志
    "setup_structured_logging",
    "get_logger",
    "log_context",
    "JsonFormatter",
    # 追踪
    "Tracer",
    "Span",
    "trace_context",
    "get_tracer",
    # 健康检查
    "HealthChecker",
    "get_health_checker",
    # 审计日志
    "AuditLogger",
    "AuditRecord",
    "AuditEventType",
    "get_audit_logger",
    "reset_audit_logger",
]

__version__ = "1.1.0"
