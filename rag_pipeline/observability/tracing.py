# -*- coding: utf-8 -*-
"""
链路追踪模块
============
基于纯标准库实现的轻量级链路追踪,记录请求在各处理阶段的耗时与状态。

特性:
- Span 记录: name, start_time, end_time, duration_ms, attributes, status
- 嵌套支持: span 可嵌套,自动维护父子关系
- 内存存储: 最近 1000 条 trace,超出自动淘汰最旧记录
- 上下文管理器: trace_context 自动记录进入/退出
- 线程安全: 通过 contextvars 隔离不同线程/协程的 span 栈

设计原则:
- 纯标准库实现,零外部依赖
- 追踪操作失败时静默降级,不影响业务
- span 栈通过 contextvars 传递,保证线程/协程安全
"""

import contextvars
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Dict, Iterator, List, Optional

__all__ = ["Tracer", "Span", "trace_context"]


def silent(default=None):
    """静默降级装饰器:捕获所有异常,返回默认值。"""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception:
                return default
        return wrapper
    return decorator


# ==================== 数据模型 ====================

@dataclass
class Span:
    """
    追踪 span: 记录一个操作的开始、结束、耗时与属性。

    Attributes:
        name: span 名称(如 "retrieval"、"generation")
        span_id: 唯一标识
        parent_id: 父 span 的 ID(无父则为 None)
        start_time: 开始时间戳(perf_counter)
        end_time: 结束时间戳(perf_counter)
        duration_ms: 持续时长(毫秒)
        attributes: 附加属性字典
        status: 状态(ok / error /未结束为 "active")
        error: 异常信息(若有)
    """
    name: str
    span_id: str
    parent_id: Optional[str] = None
    start_time: float = 0.0
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "active"
    error: Optional[str] = None

    def set_attribute(self, key: str, value: Any) -> None:
        """设置 span 属性。"""
        self.attributes[key] = value

    def finish(self) -> None:
        """结束 span,计算耗时。"""
        self.end_time = time.perf_counter()
        if self.start_time:
            self.duration_ms = round(
                (self.end_time - self.start_time) * 1000, 3
            )
        if self.status == "active":
            self.status = "ok"

    def to_dict(self) -> Dict[str, Any]:
        """转为字典(用于序列化展示)。"""
        return {
            "name": self.name,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
            "status": self.status,
            "error": self.error,
        }


# ==================== Span 栈(基于 contextvars) ====================

# 当前线程/协程的活动 span 栈
# 不使用可变默认值([]),避免跨上下文共享同一个 list 对象
_span_stack: contextvars.ContextVar[Optional[List[str]]] = contextvars.ContextVar(
    "rag_trace_span_stack", default=None
)

# 所有活动 span 的注册表(span_id -> Span),用于跨方法查找
# 注意:此注册表仅在当前上下文中有效
# 不使用可变默认值({}),避免跨上下文共享同一个 dict 对象
_active_spans: contextvars.ContextVar[Optional[Dict[str, Span]]] = contextvars.ContextVar(
    "rag_trace_active_spans", default=None
)


def _push_span(span_id: str) -> contextvars.Token:
    """将 span 压入当前上下文的栈,返回 token 用于恢复。"""
    stack = list(_span_stack.get() or [])
    stack.append(span_id)
    token = _span_stack.set(stack)
    return token


def _pop_span(token: contextvars.Token) -> None:
    """弹出栈顶 span,恢复到之前状态。"""
    _span_stack.reset(token)


def _current_stack() -> List[str]:
    """获取当前 span 栈的副本。"""
    return list(_span_stack.get() or [])


def _get_active_spans() -> Dict[str, Span]:
    """获取当前上下文活动 span 注册表的副本。"""
    return dict(_active_spans.get() or {})


# ==================== 追踪器 ====================

class Tracer:
    """
    链路追踪器。

    管理 span 的创建、嵌套与存储。最近 1000 条 trace 保存在内存中,
    超出后自动淘汰最旧记录。线程安全。

    用法示例::

        tracer = Tracer()

        # 方式一: 上下文管理器(推荐)
        with tracer.trace_context("query_processing") as span:
            span.set_attribute("query", "什么是 RAG")
            with tracer.trace_context("retrieval") as child:
                child.set_attribute("retriever", "bm25")
            with tracer.trace_context("generation") as child:
                pass

        # 方式二: 手动 start/end
        span_id = tracer.start_span("manual_operation")
        tracer.set_attribute(span_id, "key", "value")
        tracer.end_span(span_id)

        # 查询 traces
        traces = tracer.get_traces()
    """

    # 内存中保留的最大 trace 数
    MAX_TRACES = 1000

    def __init__(self) -> None:
        """初始化追踪器。"""
        self._lock = threading.Lock()
        # 已完成的 span 列表(双端队列,高效两端操作)
        self._traces: deque[Span] = deque(maxlen=self.MAX_TRACES)
        # span ID 计数器(用于生成唯一 ID)
        self._span_counter = 0
        self._counter_lock = threading.Lock()

    # ==================== Span 生命周期 ====================

    @silent(default="")
    def start_span(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        开始一个新 span。

        自动关联到当前上下文中的父 span(若存在)。

        Args:
            name: span 名称
            attributes: 初始属性(可选)

        Returns:
            span_id: 用于后续操作(如 end_span、set_attribute)
        """
        with self._counter_lock:
            self._span_counter += 1
            span_id = f"span-{self._span_counter}"

        # 获取父 span ID(当前栈顶)
        stack = _current_stack()
        parent_id = stack[-1] if stack else None

        span = Span(
            name=name,
            span_id=span_id,
            parent_id=parent_id,
            start_time=time.perf_counter(),
            attributes=dict(attributes) if attributes else {},
        )

        # 将 span 存入当前上下文的活动注册表
        active = _get_active_spans()
        active[span_id] = span
        _active_spans.set(active)

        # 压入栈
        _push_span(span_id)

        return span_id

    @silent(default=None)
    def end_span(
        self,
        name: str,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> None:
        """
        结束 span。

        支持按名称或 span_id 结束。会查找当前上下文中匹配的活动 span。

        Args:
            name: span 名称或 span_id
            status: 结束状态(ok/error)
            error: 异常信息(可选)
        """
        active = _get_active_spans()
        stack = _current_stack()

        # 查找匹配的 span: 优先匹配 span_id,其次匹配名称(取栈顶最近的)
        target_id: Optional[str] = None
        if name in active:
            target_id = name
        else:
            # 从栈顶向下查找名称匹配的 span
            for sid in reversed(stack):
                span = active.get(sid)
                if span and span.name == name:
                    target_id = sid
                    break

        if target_id is None:
            return

        span = active.get(target_id)
        if span is None:
            return

        span.finish()
        if status:
            span.status = status
        if error:
            span.error = error

        # 从活动注册表中移除
        del active[target_id]
        _active_spans.set(active)

        # 从栈中移除(及其上方的所有 span,保证栈一致性)
        new_stack = [sid for sid in stack if sid != target_id]
        _span_stack.set(new_stack)

        # 存入已完成的 traces
        with self._lock:
            self._traces.append(span)

    @contextmanager
    def trace_context(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Span]:
        """
        追踪上下文管理器。

        自动在进入时创建 span,退出时结束 span。
        若块内抛出异常,自动记录 error 状态。

        Args:
            name: span 名称
            attributes: 初始属性(可选)

        Yields:
            Span 对象(可在块内设置属性)

        用法::

            with tracer.trace_context("retrieval") as span:
                span.set_attribute("retriever", "bm25")
                results = search(query)
                span.set_attribute("result_count", len(results))
        """
        span_id = self.start_span(name, attributes)
        active = _get_active_spans()
        span = active.get(span_id, Span(name=name, span_id=span_id))

        status = "ok"
        error = None
        try:
            yield span
        except BaseException as e:
            # 异常退出(包括 KeyboardInterrupt/SystemExit): 记录 error 状态
            status = "error"
            error = f"{type(e).__name__}: {e}"
            span.status = "error"
            span.error = error
            raise
        finally:
            # 确保 span 始终被结束,即使在 BaseException 场景下也不会泄漏
            self.end_span(span_id, status=status, error=error)

    # ==================== 属性操作 ====================

    @silent(default=None)
    def set_attribute(
        self,
        span_id: str,
        key: str,
        value: Any,
    ) -> None:
        """
        为指定 span 设置属性。

        Args:
            span_id: span ID 或名称
            key: 属性键
            value: 属性值
        """
        active = _get_active_spans()
        span = active.get(span_id)
        if span is None:
            # 尝试按名称查找
            for sid, s in active.items():
                if s.name == span_id:
                    span = s
                    break
        if span:
            span.set_attribute(key, value)
            _active_spans.set(active)

    # ==================== 查询接口 ====================

    @silent(default=[])
    def get_traces(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        获取最近的 trace 记录。

        Args:
            limit: 返回的最大记录数(从最新开始)

        Returns:
            span 字典列表(按时间倒序)
        """
        with self._lock:
            traces = list(self._traces)
        # 倒序,取最近 limit 条
        if limit <= 0:
            return []
        traces = traces[-limit:][::-1]
        return [t.to_dict() for t in traces]

    @silent(default=None)
    def get_span(self, span_id: str) -> Optional[Dict[str, Any]]:
        """
        根据 span_id 查询单个 span。

        Args:
            span_id: span ID

        Returns:
            span 字典(若存在),否则 None
        """
        with self._lock:
            for span in self._traces:
                if span.span_id == span_id:
                    return span.to_dict()
        return None

    @silent(default=[])
    def get_trace_tree(self) -> List[Dict[str, Any]]:
        """
        获取 trace 的树形结构。

        将扁平的 span 列表组织为嵌套树(按 parent_id 关联)。

        Returns:
            树形字典列表,每个节点包含 span 信息与 children
        """
        with self._lock:
            all_spans = list(self._traces)

        # 构建 span_id -> 节点 的映射
        nodes: Dict[str, Dict[str, Any]] = {}
        roots: List[Dict[str, Any]] = []
        for span in all_spans:
            node = span.to_dict()
            node["children"] = []
            nodes[span.span_id] = node

        # 组装父子关系
        for span in all_spans:
            node = nodes[span.span_id]
            if span.parent_id and span.parent_id in nodes:
                nodes[span.parent_id]["children"].append(node)
            else:
                roots.append(node)

        return roots

    @silent(default=None)
    def clear(self) -> None:
        """清空所有 trace 记录。"""
        with self._lock:
            self._traces.clear()


# ==================== 全局追踪器实例 ====================

_global_tracer: Optional[Tracer] = None
_global_tracer_lock = threading.Lock()


def get_tracer() -> Tracer:
    """
    获取全局 Tracer 单例。

    首次调用时创建实例,后续返回同一实例。

    Returns:
        Tracer 单例
    """
    global _global_tracer
    if _global_tracer is None:
        with _global_tracer_lock:
            if _global_tracer is None:
                _global_tracer = Tracer()
    return _global_tracer


@contextmanager
def trace_context(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Span]:
    """
    全局追踪上下文管理器(便捷函数)。

    使用全局 Tracer 实例,无需手动获取 tracer。

    Args:
        name: span 名称
        attributes: 初始属性(可选)

    Yields:
        Span 对象

    用法::

        with trace_context("query") as span:
            span.set_attribute("query", "什么是 RAG")
    """
    tracer = get_tracer()
    with tracer.trace_context(name, attributes) as span:
        yield span


if __name__ == "__main__":
    # ==================== 模块自测 ====================
    print("=== 链路追踪自测 ===")

    tracer = Tracer()

    # 测试嵌套 span(上下文管理器方式)
    with tracer.trace_context("query_processing") as root:
        root.set_attribute("query", "什么是RAG")
        root.set_attribute("user", "alice")

        with tracer.trace_context("retrieval") as retrieval:
            retrieval.set_attribute("retriever", "bm25")
            retrieval.set_attribute("top_k", 10)
            time.sleep(0.01)  # 模拟耗时

        with tracer.trace_context("reranking") as rerank:
            rerank.set_attribute("model", "cross-encoder")
            time.sleep(0.005)

        with tracer.trace_context("generation") as gen:
            gen.set_attribute("model", "gpt-4")
            time.sleep(0.008)

    # 测试异常 span
    try:
        with tracer.trace_context("failing_operation") as span:
            span.set_attribute("step", "validation")
            raise ValueError("故意触发的异常")
    except ValueError:
        pass

    # 测试手动 start/end
    span_id = tracer.start_span("manual_span", {"type": "manual"})
    time.sleep(0.003)
    tracer.end_span(span_id)

    # 查询结果
    print("\n--- 最近 traces(扁平) ---")
    for t in tracer.get_traces(limit=10):
        print(f"  {t['name']}: duration={t['duration_ms']}ms, "
              f"status={t['status']}, parent={t['parent_id']}")
        if t.get("attributes"):
            print(f"    attributes={t['attributes']}")
        if t.get("error"):
            print(f"    error={t['error']}")

    print("\n--- trace 树形结构 ---")
    import json
    tree = tracer.get_trace_tree()
    for root_node in tree:
        print(json.dumps(root_node, ensure_ascii=False, indent=2))

    # 全局便捷函数
    print("\n--- 全局 trace_context ---")
    with trace_context("global_operation") as span:
        span.set_attribute("source", "global")
        print(f"  span: {span.name} (id={span.span_id})")

    print(f"\n总 trace 数: {len(tracer.get_traces(limit=10000))}")
    print("=== 自测完成 ===")
