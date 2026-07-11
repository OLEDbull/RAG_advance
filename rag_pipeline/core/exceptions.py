# -*- coding: utf-8 -*-
"""
自定义异常体系
==============
为 RAG 流水线各层级提供细粒度的异常类型,便于精准定位与统一兜底处理。

设计原则:
- 所有异常继承自 RAGPipelineError,形成统一根异常
- 每个层级一个专属异常,附带上下文信息
- 支持链式异常 (cause) 以保留原始堆栈
"""

from typing import Optional, Any


class RAGPipelineError(Exception):
    """RAG 流水线根异常,所有自定义异常的基类。"""

    def __init__(self, message: str, context: Optional[dict] = None,
                 cause: Optional[Exception] = None):
        """
        初始化异常。

        Args:
            message: 异常描述信息
            context: 附加上下文(如文件名、模块名、参数值),用于调试
            cause: 原始异常,用于异常链追踪
        """
        super().__init__(message)
        self.message = message
        self.context = context if context is not None else {}
        self.cause = cause

    def __str__(self) -> str:
        """格式化异常输出,包含上下文信息。"""
        parts = [self.message]
        if self.context:
            ctx_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            parts.append(f"[上下文: {ctx_str}]")
        if self.cause:
            parts.append(f"[根因: {type(self.cause).__name__}: {self.cause}]")
        return " | ".join(parts)


class ConfigError(RAGPipelineError):
    """配置错误:配置项缺失、类型错误或值非法。"""


class DocumentParseError(RAGPipelineError):
    """文档解析错误:文件格式不支持、解析失败、内容为空等。"""


class ChunkingError(RAGPipelineError):
    """切片错误:语义切片过程中出现异常(如参数非法、文本无法分割)。"""


class RetrievalError(RAGPipelineError):
    """检索错误:索引构建失败、查询异常、融合排序出错。"""


class RerankingError(RAGPipelineError):
    """精排错误:重排序模型加载失败、打分异常、噪声过滤出错。"""


class GenerationError(RAGPipelineError):
    """生成错误:LLM 调用失败、引用溯源失败、置信度计算异常。"""


class EvaluationError(RAGPipelineError):
    """评估错误:Ragas 指标计算失败、消融实验数据缺失。"""


class ValidationError(RAGPipelineError):
    """数据校验错误:输入数据不符合预期格式或约束。"""
