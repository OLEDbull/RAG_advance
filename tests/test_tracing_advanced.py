# -*- coding: utf-8 -*-
"""
链路追踪模块高级单元测试
============================
覆盖 ``rag_pipeline/observability/tracing.py`` 的完整行为,包括:

- ``silent`` 静默降级装饰器:正常返回与异常捕获路径
- ``Span`` 数据模型:属性设置、结束计时、字典序列化
- Span 栈辅助函数: ``_push_span`` / ``_pop_span`` / ``_current_stack`` / ``_get_active_spans``
- ``Tracer.start_span``: 基本创建、带属性、父子关系
- ``Tracer.end_span``: 按 ID 结束、按名称结束、不存在 span、error 状态、span 为 None 的防御
- ``Tracer.trace_context``: 上下文管理器正常与异常路径
- ``Tracer.set_attribute``: 按 ID / 按名称设置、不存在 span
- ``Tracer.get_traces``: 正常查询、limit<=0 边界
- ``Tracer.get_span``: 命中与未命中
- ``Tracer.get_trace_tree``: 嵌套树形结构构建
- ``Tracer.clear``: 清空记录
- ``get_tracer`` 单例与全局 ``trace_context`` 便捷函数
- MAX_TRACES 淘汰与线程安全

测试策略:
- 通过 autouse fixture 在每个测试前后重置 contextvars,保证上下文隔离
- 使用 monkeypatch 模拟异常路径与内部状态不一致场景
- 直接调用模块级辅助函数覆盖底层逻辑

运行: pytest tests/test_tracing_advanced.py -v
"""

import threading
import time

import pytest

from rag_pipeline.observability import tracing
from rag_pipeline.observability.tracing import (
    Span,
    Tracer,
    _current_stack,
    _get_active_spans,
    _pop_span,
    _push_span,
    get_tracer,
    silent,
    trace_context as global_trace_context,
)


# ==================== 公共 Fixture ====================

@pytest.fixture(autouse=True)
def reset_tracing_context():
    """每个测试前后重置追踪上下文(contextvars),保证 span 栈隔离。"""
    tracing._span_stack.set(None)
    tracing._active_spans.set(None)
    yield
    tracing._span_stack.set(None)
    tracing._active_spans.set(None)


@pytest.fixture
def tracer():
    """提供全新的 Tracer 实例(独立于全局单例)。"""
    return Tracer()


# ==================== silent 装饰器测试 ====================

class TestSilentDecorator:
    """测试 ``silent`` 静默降级装饰器。"""

    def test_normal_return(self):
        """正常执行时返回函数结果。"""
        @silent(default="fallback")
        def good():
            return "success"

        assert good() == "success"

    def test_exception_returns_default(self):
        """函数抛出异常时返回默认值(覆盖 line 39-40)。"""
        @silent(default="fallback")
        def bad():
            raise ValueError("故意出错")

        assert bad() == "fallback"

    def test_default_none(self):
        """未指定默认值时返回 None。"""
        @silent()
        def bad():
            raise RuntimeError("error")

        assert bad() is None

    def test_preserves_function_metadata(self):
        """装饰器保留原函数的元数据。"""
        @silent()
        def my_func():
            """我的函数。"""
            return 42

        assert my_func.__name__ == "my_func"
        assert my_func.__doc__ == "我的函数。"


# ==================== Span 数据模型测试 ====================

class TestSpan:
    """测试 ``Span`` 数据模型。"""

    def test_set_attribute(self):
        """测试设置 span 属性。"""
        span = Span(name="test", span_id="span-1")
        span.set_attribute("key1", "value1")
        span.set_attribute("key2", 42)
        assert span.attributes == {"key1": "value1", "key2": 42}

    def test_finish_with_start_time(self):
        """测试结束 span 时计算耗时。"""
        span = Span(name="test", span_id="span-1", start_time=time.perf_counter())
        time.sleep(0.01)
        span.finish()
        assert span.end_time is not None
        assert span.duration_ms is not None
        assert span.duration_ms > 0
        assert span.status == "ok"

    def test_finish_without_start_time(self):
        """start_time 为 0 时 finish 不计算耗时。"""
        span = Span(name="test", span_id="span-1", start_time=0.0)
        span.finish()
        assert span.end_time is not None
        assert span.duration_ms is None

    def test_finish_already_ended_status(self):
        """span 已有非 active 状态时 finish 不覆盖。"""
        span = Span(name="test", span_id="span-1", start_time=time.perf_counter())
        span.status = "error"
        span.finish()
        assert span.status == "error"

    def test_to_dict(self):
        """测试 span 转字典。"""
        span = Span(
            name="test_span",
            span_id="span-1",
            parent_id="span-0",
            start_time=time.perf_counter(),
        )
        span.set_attribute("retriever", "bm25")
        span.finish()
        span.status = "ok"
        span.error = None

        d = span.to_dict()
        assert d["name"] == "test_span"
        assert d["span_id"] == "span-1"
        assert d["parent_id"] == "span-0"
        assert d["duration_ms"] is not None
        assert d["attributes"] == {"retriever": "bm25"}
        assert d["status"] == "ok"
        assert d["error"] is None

    def test_to_dict_attributes_is_copy(self):
        """to_dict 返回的 attributes 是副本,修改不影响原 span。"""
        span = Span(name="test", span_id="span-1")
        span.set_attribute("key", "value")
        d = span.to_dict()
        d["attributes"]["new_key"] = "new_value"
        assert "new_key" not in span.attributes


# ==================== Span 栈辅助函数测试 ====================

class TestSpanStackHelpers:
    """测试 span 栈与活动注册表的辅助函数。"""

    def test_push_and_pop_span(self):
        """测试压栈与弹栈(覆盖 line 126)。"""
        token = _push_span("span-A")
        assert _current_stack() == ["span-A"]

        _pop_span(token)
        assert _current_stack() == []

    def test_push_multiple_spans(self):
        """测试压入多个 span。"""
        t1 = _push_span("span-1")
        t2 = _push_span("span-2")
        assert _current_stack() == ["span-1", "span-2"]

        _pop_span(t2)
        assert _current_stack() == ["span-1"]
        _pop_span(t1)
        assert _current_stack() == []

    def test_current_stack_empty(self):
        """空栈时返回空列表。"""
        assert _current_stack() == []

    def test_current_stack_is_copy(self):
        """_current_stack 返回副本,修改不影响内部状态。"""
        _push_span("span-1")
        stack = _current_stack()
        stack.append("fake-span")
        assert _current_stack() == ["span-1"]

    def test_get_active_spans_empty(self):
        """空注册表时返回空字典。"""
        assert _get_active_spans() == {}

    def test_get_active_spans_is_copy(self):
        """_get_active_spans 返回副本。"""
        from rag_pipeline.observability.tracing import _active_spans
        span = Span(name="test", span_id="span-1")
        _active_spans.set({"span-1": span})

        spans = _get_active_spans()
        spans["fake"] = Span(name="fake", span_id="fake")
        assert "fake" not in (_active_spans.get() or {})


# ==================== Tracer.start_span 测试 ====================

class TestTracerStartSpan:
    """测试 ``Tracer.start_span``。"""

    def test_basic_start_span(self, tracer):
        """测试基本 span 创建。"""
        span_id = tracer.start_span("operation")
        assert span_id != ""
        assert span_id.startswith("span-")

    def test_start_span_with_attributes(self, tracer):
        """测试带初始属性的 span。"""
        attrs = {"retriever": "bm25", "top_k": 10}
        span_id = tracer.start_span("retrieval", attributes=attrs)

        active = _get_active_spans()
        span = active[span_id]
        assert span.attributes == attrs

    def test_start_span_no_attributes(self, tracer):
        """不带属性时 attributes 为空字典。"""
        span_id = tracer.start_span("op")
        active = _get_active_spans()
        assert active[span_id].attributes == {}

    def test_start_span_increments_id(self, tracer):
        """span ID 递增。"""
        id1 = tracer.start_span("op1")
        id2 = tracer.start_span("op2")
        assert id1 != id2

    def test_start_span_parent_relationship(self, tracer):
        """嵌套 span 自动建立父子关系。"""
        parent_id = tracer.start_span("parent")
        child_id = tracer.start_span("child")

        active = _get_active_spans()
        assert active[child_id].parent_id == parent_id
        assert active[parent_id].parent_id is None

    def test_start_span_silent_failure(self, tracer, monkeypatch):
        """start_span 内部异常时静默返回空字符串(覆盖 silent 装饰器)。"""
        monkeypatch.setattr(tracing, "_current_stack", lambda: (_ for _ in ()).throw(RuntimeError("mock")))
        result = tracer.start_span("op")
        assert result == ""


# ==================== Tracer.end_span 测试 ====================

class TestTracerEndSpan:
    """测试 ``Tracer.end_span``。"""

    def test_end_span_by_id(self, tracer):
        """按 span_id 结束 span。"""
        span_id = tracer.start_span("operation")
        tracer.end_span(span_id)

        traces = tracer.get_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["name"] == "operation"
        assert traces[0]["status"] == "ok"
        assert traces[0]["duration_ms"] is not None

    def test_end_span_by_name(self, tracer):
        """按名称结束 span(覆盖 lines 253-257 栈遍历)。"""
        span_id = tracer.start_span("named_operation")
        tracer.end_span("named_operation")

        traces = tracer.get_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["span_id"] == span_id

    def test_end_span_nonexistent_name(self, tracer):
        """结束不存在的 span 名称时静默返回(覆盖 line 260)。"""
        tracer.end_span("nonexistent_span")
        traces = tracer.get_traces(limit=10)
        assert len(traces) == 0

    def test_end_span_nonexistent_id(self, tracer):
        """结束不存在的 span_id 时静默返回。"""
        tracer.end_span("span-9999")
        assert len(tracer.get_traces()) == 0

    def test_end_span_with_error(self, tracer):
        """带 error 状态结束 span(覆盖 line 270)。"""
        span_id = tracer.start_span("failing_op")
        tracer.end_span(span_id, status="error", error="something went wrong")

        traces = tracer.get_traces(limit=10)
        assert traces[0]["status"] == "error"
        assert traces[0]["error"] == "something went wrong"

    def test_end_span_with_status_only(self, tracer):
        """仅指定 status 不指定 error。"""
        span_id = tracer.start_span("op")
        tracer.end_span(span_id, status="error")
        traces = tracer.get_traces(limit=10)
        assert traces[0]["status"] == "error"
        assert traces[0]["error"] is None

    def test_end_span_removes_from_active(self, tracer):
        """结束后 span 从活动注册表移除。"""
        span_id = tracer.start_span("op")
        assert span_id in _get_active_spans()
        tracer.end_span(span_id)
        assert span_id not in _get_active_spans()

    def test_end_span_removes_from_stack(self, tracer):
        """结束后 span 从栈中移除。"""
        span_id = tracer.start_span("op")
        assert span_id in _current_stack()
        tracer.end_span(span_id)
        assert span_id not in _current_stack()

    def test_end_span_nested_cleanup(self, tracer):
        """结束父 span 时父从栈中移除,子仍在栈中。"""
        parent_id = tracer.start_span("parent")
        child_id = tracer.start_span("child")
        assert _current_stack() == [parent_id, child_id]

        tracer.end_span(parent_id)
        # 父从栈中移除
        assert parent_id not in _current_stack()
        # 子仍在栈中(end_span 仅移除目标 span 本身)
        assert child_id in _current_stack()
        # 清理子 span
        tracer.end_span(child_id)

    def test_end_span_with_none_value_in_active(self, tracer, monkeypatch):
        """活动注册表中 span 为 None 时的防御性返回(覆盖 line 264)。"""
        span_id = tracer.start_span("test_span")
        original = tracing._get_active_spans

        def mock_get_active():
            result = original()
            if span_id in result:
                result[span_id] = None
            return result

        monkeypatch.setattr(tracing, "_get_active_spans", mock_get_active)
        tracer.end_span(span_id)

        # 清理栈
        stack = _current_stack()
        tracing._span_stack.set([s for s in stack if s != span_id])

    def test_end_span_empty_status(self, tracer):
        """status 为空字符串时不覆盖。"""
        span_id = tracer.start_span("op")
        tracer.end_span(span_id, status="")
        traces = tracer.get_traces(limit=10)
        # finish() 设置 status 为 "ok",空字符串不覆盖
        assert traces[0]["status"] == "ok"


# ==================== Tracer.trace_context 测试 ====================

class TestTracerTraceContext:
    """测试 ``Tracer.trace_context`` 上下文管理器。"""

    def test_normal_usage(self, tracer):
        """正常使用上下文管理器(覆盖 lines 310-327)。"""
        with tracer.trace_context("query_processing") as span:
            span.set_attribute("query", "什么是 RAG")
            span.set_attribute("user", "alice")

        traces = tracer.get_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["name"] == "query_processing"
        assert traces[0]["status"] == "ok"
        assert traces[0]["attributes"]["query"] == "什么是 RAG"
        assert traces[0]["attributes"]["user"] == "alice"
        assert traces[0]["duration_ms"] is not None

    def test_exception_in_block(self, tracer):
        """块内抛出异常时记录 error 状态(覆盖 lines 318-324)。"""
        with pytest.raises(ValueError, match="故意触发"):
            with tracer.trace_context("failing_operation") as span:
                span.set_attribute("step", "validation")
                raise ValueError("故意触发")

        traces = tracer.get_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["status"] == "error"
        assert "ValueError" in traces[0]["error"]
        assert "故意触发" in traces[0]["error"]

    def test_nested_context(self, tracer):
        """嵌套上下文管理器。"""
        with tracer.trace_context("root") as root:
            root.set_attribute("level", 0)
            with tracer.trace_context("child1") as c1:
                c1.set_attribute("retriever", "bm25")
            with tracer.trace_context("child2") as c2:
                c2.set_attribute("model", "gpt-4")

        traces = tracer.get_traces(limit=10)
        # root, child2, child1 (倒序)
        assert len(traces) == 3
        names = [t["name"] for t in traces]
        assert "root" in names
        assert "child1" in names
        assert "child2" in names

    def test_context_with_attributes(self, tracer):
        """上下文管理器带初始属性。"""
        with tracer.trace_context("op", attributes={"type": "test"}) as span:
            pass

        traces = tracer.get_traces(limit=10)
        assert traces[0]["attributes"]["type"] == "test"

    def test_context_span_object_is_usable(self, tracer):
        """上下文管理器 yield 的 Span 对象可操作。"""
        with tracer.trace_context("op") as span:
            assert span.name == "op"
            assert span.span_id.startswith("span-")
            span.set_attribute("custom", "value")

        traces = tracer.get_traces(limit=10)
        assert traces[0]["attributes"]["custom"] == "value"

    def test_context_cleanup_on_exception(self, tracer):
        """异常退出后 span 栈被正确清理。"""
        try:
            with tracer.trace_context("op"):
                raise RuntimeError("error")
        except RuntimeError:
            pass

        assert _current_stack() == []
        assert _get_active_spans() == {}

    def test_keyboard_interrupt_in_block(self, tracer):
        """BaseException(如 KeyboardInterrupt)也正确记录 error。"""
        with pytest.raises(KeyboardInterrupt):
            with tracer.trace_context("op") as span:
                raise KeyboardInterrupt()

        traces = tracer.get_traces(limit=10)
        assert traces[0]["status"] == "error"
        assert "KeyboardInterrupt" in traces[0]["error"]


# ==================== Tracer.set_attribute 测试 ====================

class TestTracerSetAttribute:
    """测试 ``Tracer.set_attribute``。"""

    def test_set_attribute_by_id(self, tracer):
        """按 span_id 设置属性。"""
        span_id = tracer.start_span("op")
        tracer.set_attribute(span_id, "key", "value")

        active = _get_active_spans()
        assert active[span_id].attributes["key"] == "value"

    def test_set_attribute_by_name(self, tracer):
        """按名称设置属性(覆盖 lines 350-353)。"""
        tracer.start_span("named_op")
        tracer.set_attribute("named_op", "key", "value")

        active = _get_active_spans()
        for sid, span in active.items():
            if span.name == "named_op":
                assert span.attributes["key"] == "value"
                break

    def test_set_attribute_nonexistent(self, tracer):
        """为不存在的 span 设置属性时静默返回。"""
        result = tracer.set_attribute("nonexistent", "key", "value")
        assert result is None

    def test_set_multiple_attributes(self, tracer):
        """设置多个属性。"""
        span_id = tracer.start_span("op")
        tracer.set_attribute(span_id, "k1", "v1")
        tracer.set_attribute(span_id, "k2", 42)
        tracer.set_attribute(span_id, "k3", [1, 2, 3])

        active = _get_active_spans()
        attrs = active[span_id].attributes
        assert attrs == {"k1": "v1", "k2": 42, "k3": [1, 2, 3]}


# ==================== Tracer.get_traces 测试 ====================

class TestTracerGetTraces:
    """测试 ``Tracer.get_traces``。"""

    def test_get_traces_empty(self, tracer):
        """空 tracer 返回空列表。"""
        assert tracer.get_traces() == []

    def test_get_traces_with_limit(self, tracer):
        """limit 参数限制返回数量。"""
        for i in range(5):
            sid = tracer.start_span(f"op_{i}")
            tracer.end_span(sid)

        traces = tracer.get_traces(limit=3)
        assert len(traces) == 3
        # 倒序,最新在前
        assert traces[0]["name"] == "op_4"
        assert traces[2]["name"] == "op_2"

    def test_get_traces_zero_limit(self, tracer):
        """limit=0 返回空列表(覆盖 line 375)。"""
        sid = tracer.start_span("op")
        tracer.end_span(sid)
        assert tracer.get_traces(limit=0) == []

    def test_get_traces_negative_limit(self, tracer):
        """limit 为负数返回空列表(覆盖 line 375)。"""
        sid = tracer.start_span("op")
        tracer.end_span(sid)
        assert tracer.get_traces(limit=-1) == []

    def test_get_traces_default_limit(self, tracer):
        """默认 limit=100。"""
        for i in range(3):
            sid = tracer.start_span(f"op_{i}")
            tracer.end_span(sid)
        traces = tracer.get_traces()
        assert len(traces) == 3

    def test_get_traces_returns_dicts(self, tracer):
        """返回的是字典列表。"""
        sid = tracer.start_span("op")
        tracer.end_span(sid)
        traces = tracer.get_traces()
        assert isinstance(traces[0], dict)
        assert "name" in traces[0]
        assert "span_id" in traces[0]
        assert "duration_ms" in traces[0]


# ==================== Tracer.get_span 测试 ====================

class TestTracerGetSpan:
    """测试 ``Tracer.get_span`` (覆盖 lines 390-394)。"""

    def test_get_span_found(self, tracer):
        """查询存在的 span。"""
        sid = tracer.start_span("op")
        tracer.set_attribute(sid, "key", "val")
        tracer.end_span(sid)

        result = tracer.get_span(sid)
        assert result is not None
        assert result["span_id"] == sid
        assert result["name"] == "op"
        assert result["attributes"]["key"] == "val"

    def test_get_span_not_found(self, tracer):
        """查询不存在的 span 返回 None。"""
        result = tracer.get_span("span-9999")
        assert result is None

    def test_get_span_after_clear(self, tracer):
        """clear 后查询返回 None。"""
        sid = tracer.start_span("op")
        tracer.end_span(sid)
        tracer.clear()
        assert tracer.get_span(sid) is None


# ==================== Tracer.get_trace_tree 测试 ====================

class TestTracerGetTraceTree:
    """测试 ``Tracer.get_trace_tree`` (覆盖 lines 406-425)。"""

    def test_empty_tree(self, tracer):
        """空 tracer 返回空列表。"""
        assert tracer.get_trace_tree() == []

    def test_flat_tree(self, tracer):
        """无父子关系的 span 形成多个根节点。"""
        s1 = tracer.start_span("op1")
        tracer.end_span(s1)
        s2 = tracer.start_span("op2")
        tracer.end_span(s2)

        tree = tracer.get_trace_tree()
        assert len(tree) == 2

    def test_nested_tree(self, tracer):
        """嵌套 span 形成树形结构。"""
        with tracer.trace_context("root") as root:
            with tracer.trace_context("child1"):
                pass
            with tracer.trace_context("child2"):
                pass

        tree = tracer.get_trace_tree()
        assert len(tree) == 1
        root_node = tree[0]
        assert root_node["name"] == "root"
        assert len(root_node["children"]) == 2
        child_names = {c["name"] for c in root_node["children"]}
        assert child_names == {"child1", "child2"}

    def test_tree_children_empty(self, tracer):
        """叶子节点 children 为空列表。"""
        sid = tracer.start_span("leaf")
        tracer.end_span(sid)

        tree = tracer.get_trace_tree()
        assert len(tree) == 1
        assert tree[0]["children"] == []

    def test_deeply_nested_tree(self, tracer):
        """三层嵌套树。"""
        with tracer.trace_context("level0"):
            with tracer.trace_context("level1"):
                with tracer.trace_context("level2"):
                    pass

        tree = tracer.get_trace_tree()
        assert len(tree) == 1
        node = tree[0]
        assert node["name"] == "level0"
        assert len(node["children"]) == 1
        assert node["children"][0]["name"] == "level1"
        assert len(node["children"][0]["children"]) == 1
        assert node["children"][0]["children"][0]["name"] == "level2"


# ==================== Tracer.clear 测试 ====================

class TestTracerClear:
    """测试 ``Tracer.clear`` (覆盖 lines 430-431)。"""

    def test_clear_empty(self, tracer):
        """空 tracer clear 不报错。"""
        tracer.clear()
        assert tracer.get_traces() == []

    def test_clear_with_data(self, tracer):
        """有数据时 clear 清空。"""
        for i in range(5):
            sid = tracer.start_span(f"op_{i}")
            tracer.end_span(sid)
        assert len(tracer.get_traces()) == 5

        tracer.clear()
        assert tracer.get_traces() == []

    def test_clear_then_add(self, tracer):
        """clear 后仍可正常添加。"""
        sid = tracer.start_span("op1")
        tracer.end_span(sid)
        tracer.clear()

        sid2 = tracer.start_span("op2")
        tracer.end_span(sid2)
        traces = tracer.get_traces()
        assert len(traces) == 1
        assert traces[0]["name"] == "op2"


# ==================== get_tracer 单例测试 ====================

class TestGetTracer:
    """测试 ``get_tracer`` 全局单例(覆盖 lines 450-454)。"""

    def test_singleton(self):
        """多次调用返回同一实例。"""
        t1 = get_tracer()
        t2 = get_tracer()
        assert t1 is t2

    def test_singleton_is_tracer(self):
        """返回 Tracer 实例。"""
        assert isinstance(get_tracer(), Tracer)

    def test_singleton_thread_safety(self):
        """多线程并发获取单例。"""
        instances = []
        barrier = threading.Barrier(5)

        def worker():
            barrier.wait()
            instances.append(get_tracer())

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(inst is instances[0] for inst in instances)


# ==================== 全局 trace_context 测试 ====================

class TestGlobalTraceContext:
    """测试全局 ``trace_context`` 便捷函数(覆盖 lines 479-481)。"""

    def test_global_trace_context(self):
        """全局 trace_context 正常使用。"""
        with global_trace_context("global_op") as span:
            span.set_attribute("source", "global")

        tracer = get_tracer()
        traces = tracer.get_traces(limit=10)
        found = [t for t in traces if t["name"] == "global_op"]
        assert len(found) == 1
        assert found[0]["attributes"]["source"] == "global"

    def test_global_trace_context_nested(self):
        """全局 trace_context 嵌套使用。"""
        with global_trace_context("global_root") as root:
            root.set_attribute("level", 0)
            with global_trace_context("global_child") as child:
                child.set_attribute("level", 1)

        tracer = get_tracer()
        tree = tracer.get_trace_tree()
        root_nodes = [n for n in tree if n["name"] == "global_root"]
        assert len(root_nodes) == 1
        assert len(root_nodes[0]["children"]) >= 1


# ==================== MAX_TRACES 淘汰测试 ====================

class TestMaxTracesEviction:
    """测试 MAX_TRACES 上限淘汰。"""

    def test_max_traces_eviction(self):
        """超过 MAX_TRACES 时最旧记录被淘汰。"""
        tracer = Tracer()
        total = Tracer.MAX_TRACES + 100

        for i in range(total):
            sid = tracer.start_span(f"op_{i}")
            tracer.end_span(sid)

        traces = tracer.get_traces(limit=total)
        assert len(traces) == Tracer.MAX_TRACES
        # 最新的在前面
        assert traces[0]["name"] == f"op_{total - 1}"


# ==================== 计时与持续时间测试 ====================

class TestTimingAndDuration:
    """测试 span 的计时与持续时间计算。"""

    def test_duration_positive(self, tracer):
        """span 持续时间大于零。"""
        sid = tracer.start_span("timed_op")
        time.sleep(0.02)
        tracer.end_span(sid)

        traces = tracer.get_traces()
        assert traces[0]["duration_ms"] > 0

    def test_duration_reasonable(self, tracer):
        """持续时间在合理范围内。"""
        sid = tracer.start_span("timed_op")
        time.sleep(0.05)
        tracer.end_span(sid)

        traces = tracer.get_traces()
        duration = traces[0]["duration_ms"]
        # 50ms ± 容差
        assert 20 < duration < 200

    def test_child_shorter_than_parent(self, tracer):
        """子 span 持续时间不超过父 span。"""
        with tracer.trace_context("parent"):
            time.sleep(0.01)
            with tracer.trace_context("child"):
                time.sleep(0.01)

        tree = tracer.get_trace_tree()
        parent = tree[0]
        child = parent["children"][0]
        assert parent["duration_ms"] >= child["duration_ms"]


# ==================== 线程安全测试 ====================

class TestTracerThreadSafety:
    """测试 Tracer 的线程安全性。"""

    def test_concurrent_spans(self, tracer):
        """多线程并发创建 span 不崩溃。"""
        results = []
        errors = []

        def worker(idx):
            try:
                with tracer.trace_context(f"thread_op_{idx}") as span:
                    span.set_attribute("thread_id", idx)
                    time.sleep(0.001)
                results.append(idx)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 20
        # 所有 trace 都应被记录
        traces = tracer.get_traces(limit=100)
        assert len(traces) >= 20

    def test_concurrent_start_end(self, tracer):
        """多线程并发 start/end span。"""
        span_ids = []
        lock = threading.Lock()

        def worker(idx):
            sid = tracer.start_span(f"op_{idx}")
            with lock:
                span_ids.append(sid)
            time.sleep(0.001)
            tracer.end_span(sid)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        traces = tracer.get_traces(limit=100)
        assert len(traces) == 10


# ==================== 错误处理综合测试 ====================

class TestErrorHandling:
    """测试追踪中的错误处理。"""

    def test_silent_decorator_on_get_traces(self, tracer, monkeypatch):
        """get_traces 内部异常时返回空列表(silent 装饰器)。"""
        monkeypatch.setattr(
            tracing.time, "perf_counter",
            lambda: (_ for _ in ()).throw(RuntimeError("mock"))
        )
        # 不直接触发,而是通过 lock 异常
        original_lock = tracer._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        tracer._lock = FailingLock()
        result = tracer.get_traces()
        assert result == []
        tracer._lock = original_lock

    def test_silent_decorator_on_get_span(self, tracer):
        """get_span 内部异常时返回 None。"""
        original_lock = tracer._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        tracer._lock = FailingLock()
        result = tracer.get_span("any-id")
        assert result is None
        tracer._lock = original_lock

    def test_silent_decorator_on_clear(self, tracer):
        """clear 内部异常时静默返回 None。"""
        original_lock = tracer._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        tracer._lock = FailingLock()
        result = tracer.clear()
        assert result is None
        tracer._lock = original_lock

    def test_silent_decorator_on_get_trace_tree(self, tracer):
        """get_trace_tree 内部异常时返回空列表。"""
        original_lock = tracer._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        tracer._lock = FailingLock()
        result = tracer.get_trace_tree()
        assert result == []
        tracer._lock = original_lock

    def test_silent_decorator_on_set_attribute(self, tracer, monkeypatch):
        """set_attribute 内部异常时返回 None。"""
        monkeypatch.setattr(
            tracing, "_get_active_spans",
            lambda: (_ for _ in ()).throw(RuntimeError("mock"))
        )
        result = tracer.set_attribute("any", "k", "v")
        assert result is None
