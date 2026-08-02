# -*- coding: utf-8 -*-
"""
轻量级 Prometheus 指标收集器高级单元测试
============================================
覆盖 ``rag_pipeline/observability/metrics.py`` 的完整行为,包括:

- ``silent`` 静默降级装饰器:正常返回与异常捕获路径
- ``_labels_to_key``: 标签字典转有序键、空标签、None 值过滤
- ``_format_labels``: Prometheus 标签文本格式化
- ``_format_value``: 整数/浮点/NaN/Inf 格式化
- ``MetricsCollector`` 单例模式: ``__new__`` / ``__init__`` 双重检查锁定
- 指标注册: 默认指标、自定义注册、重复注册忽略
- Counter: 递增、带标签、负值拒绝
- Gauge: 设置、递增、带标签
- Histogram: 观测、桶分布、带标签
- ``_ensure_registered``: 自动注册、类型匹配
- ``get_metrics``: 字典快照(Counter/Gauge/Histogram)
- ``get_prometheus_text``: Prometheus exposition 格式
- ``_emit_histogram`` 空数据输出
- ``_format_bucket_line``: 带标签与不带标签
- ``reset``: 清空值保留定义
- ``_reset_singleton``: 重置单例

测试策略:
- 通过 autouse fixture 在每个测试前后 reset 指标值,保证隔离
- 使用 ``_reset_singleton`` 创建全新实例测试单例逻辑
- 直接调用模块级辅助函数覆盖格式化逻辑

运行: pytest tests/test_metrics_advanced.py -v
"""

import threading

import pytest

from rag_pipeline.observability.metrics import (
    MetricsCollector,
    _format_labels,
    _format_value,
    _labels_to_key,
    silent,
)


# ==================== 公共 Fixture ====================

@pytest.fixture(autouse=True)
def reset_metrics():
    """每个测试前后重置指标收集器状态,保证测试隔离。"""
    collector = MetricsCollector()
    collector.reset()
    yield
    collector.reset()


@pytest.fixture
def collector():
    """提供 MetricsCollector 单例实例(已重置)。"""
    c = MetricsCollector()
    c.reset()
    return c


@pytest.fixture
def fresh_collector():
    """提供全新的 MetricsCollector 实例(重置单例后创建)。"""
    MetricsCollector._reset_singleton()
    c = MetricsCollector()
    return c


# ==================== silent 装饰器测试 ====================

class TestSilentDecorator:
    """测试 ``silent`` 静默降级装饰器(覆盖 lines 45-46)。"""

    def test_normal_return(self):
        """正常执行时返回函数结果。"""
        @silent(default="fallback")
        def good():
            return "success"

        assert good() == "success"

    def test_exception_returns_default(self):
        """函数抛出异常时返回默认值(覆盖 lines 45-46)。"""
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


# ==================== _labels_to_key 测试 ====================

class TestLabelsToKey:
    """测试 ``_labels_to_key`` 标签字典转有序键。"""

    def test_empty_dict(self):
        """空字典返回空元组。"""
        assert _labels_to_key({}) == ()

    def test_none(self):
        """None 返回空元组。"""
        assert _labels_to_key(None) == ()

    def test_single_label(self):
        """单个标签。"""
        result = _labels_to_key({"model": "gpt-4"})
        assert result == (("model", "gpt-4"),)

    def test_multiple_labels_sorted(self):
        """多个标签按名称排序。"""
        result = _labels_to_key({"status": "ok", "model": "gpt-4"})
        assert result == (("model", "gpt-4"), ("status", "ok"))

    def test_none_value_filtered(self):
        """None 值的标签被过滤。"""
        result = _labels_to_key({"model": "gpt-4", "status": None})
        assert result == (("model", "gpt-4"),)

    def test_values_converted_to_string(self):
        """标签值转换为字符串。"""
        result = _labels_to_key({"count": 42})
        assert result == (("count", "42"),)

    def test_keys_converted_to_string(self):
        """标签键转换为字符串。"""
        result = _labels_to_key({42: "value"})
        assert result == (("42", "value"),)

    def test_deterministic(self):
        """相同输入总是产生相同输出。"""
        labels = {"b": "2", "a": "1", "c": "3"}
        result1 = _labels_to_key(labels)
        result2 = _labels_to_key(labels)
        assert result1 == result2


# ==================== _format_labels 测试 ====================

class TestFormatLabels:
    """测试 ``_format_labels`` Prometheus 标签格式化。"""

    def test_empty(self):
        """空标签返回空字符串。"""
        assert _format_labels(()) == ""

    def test_single_label(self):
        """单个标签。"""
        result = _format_labels((("model", "gpt-4"),))
        assert result == '{model="gpt-4"}'

    def test_multiple_labels(self):
        """多个标签。"""
        result = _format_labels((("model", "gpt-4"), ("status", "ok")))
        assert result == '{model="gpt-4",status="ok"}'


# ==================== _format_value 测试 ====================

class TestFormatValue:
    """测试 ``_format_value`` 数值格式化(覆盖 lines 103, 105, 107)。"""

    def test_integer(self):
        """整数值。"""
        assert _format_value(42) == "42"

    def test_float_integer_value(self):
        """浮点但实际为整数的值。"""
        assert _format_value(100.0) == "100"

    def test_float(self):
        """浮点值。"""
        result = _format_value(3.141592653)
        assert "3.141593" in result

    def test_nan(self):
        """NaN 值(覆盖 line 103)。"""
        assert _format_value(float("nan")) == "NaN"

    def test_positive_inf(self):
        """正无穷(覆盖 line 105)。"""
        assert _format_value(float("inf")) == "+Inf"

    def test_negative_inf(self):
        """负无穷(覆盖 line 107)。"""
        assert _format_value(float("-inf")) == "-Inf"

    def test_zero(self):
        """零值。"""
        assert _format_value(0) == "0"

    def test_negative_integer(self):
        """负整数。"""
        assert _format_value(-5) == "-5"

    def test_very_small_float(self):
        """很小的浮点数。"""
        result = _format_value(0.000001)
        assert "1e-06" in result or "0.000001" in result


# ==================== 单例模式测试 ====================

class TestSingleton:
    """测试 ``MetricsCollector`` 单例模式。"""

    def test_singleton_identity(self):
        """多次调用返回同一实例。"""
        c1 = MetricsCollector()
        c2 = MetricsCollector()
        assert c1 is c2

    def test_reset_singleton(self, fresh_collector):
        """_reset_singleton 后创建新实例(覆盖 lines 605-606)。"""
        c1 = fresh_collector
        MetricsCollector._reset_singleton()
        c2 = MetricsCollector()
        assert c1 is not c2

    def test_singleton_thread_safety(self):
        """多线程并发获取单例。"""
        instances = []
        barrier = threading.Barrier(5)

        def worker():
            barrier.wait()
            instances.append(MetricsCollector())

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(inst is instances[0] for inst in instances)

    def test_init_only_once(self, fresh_collector):
        """__init__ 仅执行一次(覆盖 line 166 双重检查)。"""
        c = fresh_collector
        # 手动设置 _initialized = True,再次调用 __init__ 不应重置
        original_counters = c._counters
        c.inc_counter("rag_queries_total")
        c.__init__()  # 应被跳过
        assert c._counters is original_counters


# ==================== 指标注册测试 ====================

class TestMetricRegistration:
    """测试指标注册。"""

    def test_default_metrics_registered(self, collector):
        """默认指标已注册。"""
        metrics = collector.get_metrics()
        assert "rag_queries_total" in metrics
        assert "rag_ingest_total" in metrics
        assert "rag_errors_total" in metrics
        assert "rag_llm_calls_total" in metrics
        assert "rag_retrieval_total" in metrics
        assert "rag_query_latency_seconds" in metrics
        assert "rag_chunks_count" in metrics
        assert "rag_active_connections" in metrics
        assert "rag_cache_hits" in metrics
        assert "rag_cache_misses" in metrics

    def test_default_metric_types(self, collector):
        """默认指标类型正确。"""
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["type"] == "counter"
        assert metrics["rag_chunks_count"]["type"] == "gauge"
        assert metrics["rag_query_latency_seconds"]["type"] == "histogram"

    def test_register_custom_metric(self, collector):
        """注册自定义指标(覆盖 lines 260-263)。"""
        collector.register("custom_counter", "counter", "自定义计数器")
        metrics = collector.get_metrics()
        assert "custom_counter" in metrics
        assert metrics["custom_counter"]["type"] == "counter"
        assert metrics["custom_counter"]["help"] == "自定义计数器"

    def test_register_duplicate_ignored(self, collector):
        """重复注册同名指标被忽略(覆盖 lines 260-263)。"""
        collector.register("custom_metric", "counter", "第一个")
        collector.register("custom_metric", "gauge", "第二个")
        metrics = collector.get_metrics()
        assert metrics["custom_metric"]["type"] == "counter"
        assert metrics["custom_metric"]["help"] == "第一个"

    def test_register_histogram_with_buckets(self, collector):
        """注册带自定义桶的 histogram。"""
        collector.register(
            "custom_latency", "histogram", "自定义延迟",
            buckets=(0.01, 0.1, 1.0),
        )
        collector.observe_histogram("custom_latency", 0.05)
        text = collector.get_prometheus_text()
        assert "custom_latency_bucket" in text


# ==================== Counter 测试 ====================

class TestCounter:
    """测试 Counter 指标操作。"""

    def test_inc_default(self, collector):
        """默认递增 1。"""
        collector.inc_counter("rag_queries_total")
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["values"][0]["value"] == 1.0

    def test_inc_with_value(self, collector):
        """指定增量。"""
        collector.inc_counter("rag_queries_total", value=5)
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["values"][0]["value"] == 5.0

    def test_inc_multiple_times(self, collector):
        """多次递增累加。"""
        collector.inc_counter("rag_queries_total")
        collector.inc_counter("rag_queries_total")
        collector.inc_counter("rag_queries_total", value=3)
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["values"][0]["value"] == 5.0

    def test_inc_with_labels(self, collector):
        """带标签递增。"""
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "success"},
        )
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "error"},
        )
        metrics = collector.get_metrics()
        values = metrics["rag_llm_calls_total"]["values"]
        assert len(values) == 2
        success_val = [v for v in values if v["labels"].get("status") == "success"]
        assert success_val[0]["value"] == 1.0

    def test_inc_negative_rejected(self, collector):
        """负值被拒绝(覆盖 line 283)。"""
        collector.inc_counter("rag_queries_total", value=-1)
        metrics = collector.get_metrics()
        # 值仍为 0(无数据)
        assert len(metrics["rag_queries_total"]["values"]) == 0

    def test_inc_auto_register(self, collector):
        """未注册的 counter 自动注册。"""
        collector.inc_counter("auto_counter")
        metrics = collector.get_metrics()
        assert "auto_counter" in metrics
        assert metrics["auto_counter"]["type"] == "counter"

    def test_inc_silent_failure(self, collector, monkeypatch):
        """inc_counter 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.inc_counter("rag_queries_total")
        assert result is None
        collector._lock = original_lock


# ==================== Gauge 测试 ====================

class TestGauge:
    """测试 Gauge 指标操作。"""

    def test_set_gauge(self, collector):
        """设置 gauge 值。"""
        collector.set_gauge("rag_chunks_count", 1024)
        metrics = collector.get_metrics()
        assert metrics["rag_chunks_count"]["values"][0]["value"] == 1024.0

    def test_set_gauge_overwrite(self, collector):
        """覆盖设置 gauge。"""
        collector.set_gauge("rag_chunks_count", 100)
        collector.set_gauge("rag_chunks_count", 200)
        metrics = collector.get_metrics()
        assert metrics["rag_chunks_count"]["values"][0]["value"] == 200.0

    def test_set_gauge_with_labels(self, collector):
        """带标签设置 gauge。"""
        collector.set_gauge(
            "rag_active_connections",
            5,
            labels={"server": "api-1"},
        )
        metrics = collector.get_metrics()
        values = metrics["rag_active_connections"]["values"]
        assert len(values) == 1
        assert values[0]["labels"]["server"] == "api-1"
        assert values[0]["value"] == 5.0

    def test_set_gauge_float(self, collector):
        """浮点值。"""
        collector.set_gauge("rag_chunks_count", 3.14)
        metrics = collector.get_metrics()
        assert metrics["rag_chunks_count"]["values"][0]["value"] == 3.14

    def test_set_gauge_auto_register(self, collector):
        """未注册的 gauge 自动注册。"""
        collector.set_gauge("auto_gauge", 42)
        metrics = collector.get_metrics()
        assert "auto_gauge" in metrics
        assert metrics["auto_gauge"]["type"] == "gauge"

    def test_inc_gauge(self, collector):
        """递增 gauge(覆盖 lines 327-331)。"""
        collector.inc_gauge("rag_cache_hits")
        collector.inc_gauge("rag_cache_hits")
        collector.inc_gauge("rag_cache_hits", value=5)
        metrics = collector.get_metrics()
        assert metrics["rag_cache_hits"]["values"][0]["value"] == 7.0

    def test_inc_gauge_with_labels(self, collector):
        """带标签递增 gauge(覆盖 lines 327-331)。"""
        collector.inc_gauge("rag_cache_hits", labels={"type": "response"})
        collector.inc_gauge("rag_cache_hits", value=3, labels={"type": "response"})
        collector.inc_gauge("rag_cache_hits", labels={"type": "embedding"})
        metrics = collector.get_metrics()
        values = metrics["rag_cache_hits"]["values"]
        assert len(values) == 2
        resp_val = [v for v in values if v["labels"].get("type") == "response"]
        assert resp_val[0]["value"] == 4.0

    def test_inc_gauge_negative(self, collector):
        """gauge 可递减。"""
        collector.set_gauge("rag_active_connections", 10)
        collector.inc_gauge("rag_active_connections", value=-3)
        metrics = collector.get_metrics()
        assert metrics["rag_active_connections"]["values"][0]["value"] == 7.0

    def test_inc_gauge_auto_register(self, collector):
        """未注册的 gauge inc 时自动注册。"""
        collector.inc_gauge("auto_inc_gauge")
        metrics = collector.get_metrics()
        assert "auto_inc_gauge" in metrics


# ==================== Histogram 测试 ====================

class TestHistogram:
    """测试 Histogram 指标操作。"""

    def test_observe_single(self, collector):
        """单个观测值。"""
        collector.observe_histogram("rag_query_latency_seconds", 0.05)
        metrics = collector.get_metrics()
        hist = metrics["rag_query_latency_seconds"]["values"][0]
        assert hist["count"] == 1
        assert hist["sum"] == 0.05

    def test_observe_multiple(self, collector):
        """多个观测值。"""
        for v in [0.05, 0.3, 0.8, 1.5, 3.0]:
            collector.observe_histogram("rag_query_latency_seconds", v)
        metrics = collector.get_metrics()
        hist = metrics["rag_query_latency_seconds"]["values"][0]
        assert hist["count"] == 5
        assert abs(hist["sum"] - 5.65) < 0.001

    def test_observe_bucket_distribution(self, collector):
        """桶分布正确。"""
        # 默认桶: 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0
        collector.observe_histogram("rag_query_latency_seconds", 0.05)  # <=0.1
        collector.observe_histogram("rag_query_latency_seconds", 0.3)   # <=0.5
        collector.observe_histogram("rag_query_latency_seconds", 0.8)   # <=1.0
        collector.observe_histogram("rag_query_latency_seconds", 15.0)  # <=30.0

        metrics = collector.get_metrics()
        hist = metrics["rag_query_latency_seconds"]["values"][0]
        # 0.1 桶: 1 (0.05)
        assert hist["buckets"]["0.1"] == 1
        # 0.5 桶: 2 (0.05, 0.3)
        assert hist["buckets"]["0.5"] == 2
        # 1.0 桶: 3 (0.05, 0.3, 0.8)
        assert hist["buckets"]["1.0"] == 3
        # 30.0 桶: 4 (all)
        assert hist["buckets"]["30.0"] == 4

    def test_observe_with_labels(self, collector):
        """带标签观测。"""
        collector.observe_histogram(
            "rag_query_latency_seconds", 0.1,
            labels={"model": "gpt-4"},
        )
        collector.observe_histogram(
            "rag_query_latency_seconds", 0.5,
            labels={"model": "gpt-4"},
        )
        collector.observe_histogram(
            "rag_query_latency_seconds", 0.3,
            labels={"model": "claude"},
        )
        metrics = collector.get_metrics()
        values = metrics["rag_query_latency_seconds"]["values"]
        assert len(values) == 2

    def test_observe_auto_register(self, collector):
        """未注册的 histogram 自动注册(带默认桶)。"""
        collector.observe_histogram("auto_histogram", 1.0)
        metrics = collector.get_metrics()
        assert "auto_histogram" in metrics
        assert metrics["auto_histogram"]["type"] == "histogram"

    def test_observe_zero(self, collector):
        """观测零值。"""
        collector.observe_histogram("rag_query_latency_seconds", 0.0)
        metrics = collector.get_metrics()
        hist = metrics["rag_query_latency_seconds"]["values"][0]
        assert hist["count"] == 1
        assert hist["sum"] == 0.0


# ==================== _ensure_registered 测试 ====================

class TestEnsureRegistered:
    """测试 ``_ensure_registered`` 自动注册。"""

    def test_auto_register_counter(self, collector):
        """自动注册 counter。"""
        collector._ensure_registered("test_counter", "counter")
        assert "test_counter" in collector._definitions
        assert collector._definitions["test_counter"]["type"] == "counter"

    def test_auto_register_gauge(self, collector):
        """自动注册 gauge。"""
        collector._ensure_registered("test_gauge", "gauge")
        assert "test_gauge" in collector._definitions
        assert collector._definitions["test_gauge"]["type"] == "gauge"

    def test_auto_register_histogram_with_buckets(self, collector):
        """自动注册 histogram 带默认桶。"""
        collector._ensure_registered("test_hist", "histogram")
        assert "test_hist" in collector._definitions
        assert collector._definitions["test_hist"]["type"] == "histogram"
        assert len(collector._definitions["test_hist"]["buckets"]) > 0

    def test_already_registered_no_overwrite(self, collector):
        """已注册的指标不被覆盖。"""
        collector.register("my_metric", "counter", "original")
        original_help = collector._definitions["my_metric"]["help"]
        collector._ensure_registered("my_metric", "counter")
        assert collector._definitions["my_metric"]["help"] == original_help


# ==================== get_metrics 测试 ====================

class TestGetMetrics:
    """测试 ``get_metrics`` 字典快照(覆盖 lines 420-460)。"""

    def test_empty_metrics(self, collector):
        """空指标快照。"""
        metrics = collector.get_metrics()
        # 所有默认指标存在但无值
        assert metrics["rag_queries_total"]["values"] == []
        assert metrics["rag_chunks_count"]["values"] == []
        assert metrics["rag_query_latency_seconds"]["values"] == []

    def test_counter_in_metrics(self, collector):
        """Counter 出现在快照中(覆盖 lines 429-436)。"""
        collector.inc_counter("rag_queries_total", 5)
        metrics = collector.get_metrics()
        entry = metrics["rag_queries_total"]
        assert entry["type"] == "counter"
        assert len(entry["values"]) == 1
        assert entry["values"][0]["value"] == 5.0
        assert entry["values"][0]["labels"] == {}

    def test_counter_with_labels_in_metrics(self, collector):
        """带标签的 Counter 出现在快照中。"""
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "success"},
        )
        metrics = collector.get_metrics()
        entry = metrics["rag_llm_calls_total"]
        assert len(entry["values"]) == 1
        assert entry["values"][0]["labels"]["model"] == "gpt-4"
        assert entry["values"][0]["labels"]["status"] == "success"

    def test_gauge_in_metrics(self, collector):
        """Gauge 出现在快照中(覆盖 lines 437-444)。"""
        collector.set_gauge("rag_chunks_count", 512)
        metrics = collector.get_metrics()
        entry = metrics["rag_chunks_count"]
        assert entry["type"] == "gauge"
        assert entry["values"][0]["value"] == 512.0

    def test_histogram_in_metrics(self, collector):
        """Histogram 出现在快照中(覆盖 lines 445-458)。"""
        collector.observe_histogram("rag_query_latency_seconds", 0.5)
        metrics = collector.get_metrics()
        entry = metrics["rag_query_latency_seconds"]
        assert entry["type"] == "histogram"
        assert len(entry["values"]) == 1
        val = entry["values"][0]
        assert "buckets" in val
        assert "sum" in val
        assert "count" in val
        assert val["count"] == 1
        assert val["sum"] == 0.5

    def test_metrics_include_help_text(self, collector):
        """快照包含 help 文本。"""
        metrics = collector.get_metrics()
        assert "help" in metrics["rag_queries_total"]
        assert isinstance(metrics["rag_queries_total"]["help"], str)

    def test_metrics_sorted(self, collector):
        """标签组合按排序输出。"""
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "z-model", "status": "ok"},
        )
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "a-model", "status": "ok"},
        )
        metrics = collector.get_metrics()
        values = metrics["rag_llm_calls_total"]["values"]
        # 按标签排序,a-model 应在前
        assert values[0]["labels"]["model"] == "a-model"
        assert values[1]["labels"]["model"] == "z-model"


# ==================== get_prometheus_text 测试 ====================

class TestPrometheusText:
    """测试 ``get_prometheus_text`` Prometheus 格式输出。"""

    def test_empty_output(self, collector):
        """空指标输出仍包含 HELP/TYPE 行。"""
        text = collector.get_prometheus_text()
        assert "# HELP rag_queries_total" in text
        assert "# TYPE rag_queries_total counter" in text
        # Counter 无数据时输出零值
        assert "rag_queries_total 0" in text

    def test_counter_output(self, collector):
        """Counter 输出。"""
        collector.inc_counter("rag_queries_total", 42)
        text = collector.get_prometheus_text()
        assert "rag_queries_total 42" in text

    def test_counter_with_labels_output(self, collector):
        """带标签的 Counter 输出。"""
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "success"},
        )
        text = collector.get_prometheus_text()
        assert 'rag_llm_calls_total{model="gpt-4",status="success"}' in text

    def test_gauge_output(self, collector):
        """Gauge 输出。"""
        collector.set_gauge("rag_chunks_count", 1024)
        text = collector.get_prometheus_text()
        assert "rag_chunks_count 1024" in text

    def test_histogram_output(self, collector):
        """Histogram 输出含 bucket/sum/count。"""
        collector.observe_histogram("rag_query_latency_seconds", 0.5)
        text = collector.get_prometheus_text()
        assert "rag_query_latency_seconds_bucket" in text
        assert "rag_query_latency_seconds_sum" in text
        assert "rag_query_latency_seconds_count" in text
        assert 'le="' in text

    def test_histogram_empty_output(self, collector):
        """无数据的 histogram 输出零值(覆盖 lines 526-531)。"""
        text = collector.get_prometheus_text()
        # 应包含所有桶的零值
        assert 'rag_query_latency_seconds_bucket{le="0.1"} 0' in text
        assert 'rag_query_latency_seconds_bucket{le="+Inf"} 0' in text
        assert "rag_query_latency_seconds_sum 0" in text
        assert "rag_query_latency_seconds_count 0" in text

    def test_histogram_with_labels_output(self, collector):
        """带标签的 histogram 输出(覆盖 line 581)。"""
        collector.observe_histogram(
            "rag_query_latency_seconds", 0.3,
            labels={"model": "gpt-4"},
        )
        text = collector.get_prometheus_text()
        # 桶行应包含 model 标签
        assert 'model="gpt-4"' in text
        # le 标签应插入到已有标签中
        lines = [l for l in text.split("\n") if "rag_query_latency_seconds_bucket" in l]
        assert any('le="' in l for l in lines)
        # 验证格式: {model="gpt-4",le="0.1"}
        assert any('model="gpt-4",le="' in l for l in lines)

    def test_help_and_type_lines(self, collector):
        """每个指标都有 HELP 和 TYPE 行。"""
        text = collector.get_prometheus_text()
        lines = text.split("\n")
        help_lines = [l for l in lines if l.startswith("# HELP")]
        type_lines = [l for l in lines if l.startswith("# TYPE")]
        # 10 个默认指标
        assert len(help_lines) >= 10
        assert len(type_lines) >= 10

    def test_output_ends_with_newline(self, collector):
        """输出以换行结尾。"""
        text = collector.get_prometheus_text()
        assert text.endswith("\n")


# ==================== _format_bucket_line 测试 ====================

class TestFormatBucketLine:
    """测试 ``_format_bucket_line`` 桶行格式化(覆盖 line 581)。"""

    def test_without_base_labels(self):
        """无基础标签时创建新标签。"""
        result = MetricsCollector._format_bucket_line(
            "metric", "", "0.1", 5
        )
        assert result == 'metric_bucket{le="0.1"} 5'

    def test_with_base_labels(self):
        """有基础标签时插入 le(覆盖 line 581)。"""
        result = MetricsCollector._format_bucket_line(
            "metric", '{model="gpt-4"}', "0.1", 5
        )
        assert result == 'metric_bucket{model="gpt-4",le="0.1"} 5'

    def test_with_multiple_base_labels(self):
        """多个基础标签时插入 le。"""
        result = MetricsCollector._format_bucket_line(
            "metric", '{model="gpt-4",status="ok"}', "1.0", 10
        )
        assert result == 'metric_bucket{model="gpt-4",status="ok",le="1.0"} 10'


# ==================== _emit_simple_metric 测试 ====================

class TestEmitSimpleMetric:
    """测试 ``_emit_simple_metric`` / ``_emit_counter`` / ``_emit_gauge``。"""

    def test_emit_counter_empty(self, collector):
        """Counter 无数据时输出零值。"""
        lines = []
        collector._emit_counter("rag_queries_total", lines)
        assert "rag_queries_total 0" in lines[0]

    def test_emit_counter_with_data(self, collector):
        """Counter 有数据时输出值。"""
        collector.inc_counter("rag_queries_total", 5)
        lines = []
        collector._emit_counter("rag_queries_total", lines)
        assert "rag_queries_total 5" in lines[0]

    def test_emit_gauge_empty(self, collector):
        """Gauge 无数据时输出零值。"""
        lines = []
        collector._emit_gauge("rag_chunks_count", lines)
        assert "rag_chunks_count 0" in lines[0]

    def test_emit_gauge_with_data(self, collector):
        """Gauge 有数据时输出值。"""
        collector.set_gauge("rag_chunks_count", 100)
        lines = []
        collector._emit_gauge("rag_chunks_count", lines)
        assert "rag_chunks_count 100" in lines[0]


# ==================== reset 测试 ====================

class TestReset:
    """测试 ``reset`` 清空指标值(覆盖 lines 593-596)。"""

    def test_reset_clears_counters(self, collector):
        """reset 清空 counter 值。"""
        collector.inc_counter("rag_queries_total", 10)
        collector.reset()
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["values"] == []

    def test_reset_clears_gauges(self, collector):
        """reset 清空 gauge 值。"""
        collector.set_gauge("rag_chunks_count", 100)
        collector.reset()
        metrics = collector.get_metrics()
        assert metrics["rag_chunks_count"]["values"] == []

    def test_reset_clears_histograms(self, collector):
        """reset 清空 histogram 值。"""
        collector.observe_histogram("rag_query_latency_seconds", 0.5)
        collector.reset()
        metrics = collector.get_metrics()
        assert metrics["rag_query_latency_seconds"]["values"] == []

    def test_reset_preserves_definitions(self, collector):
        """reset 保留指标定义。"""
        collector.reset()
        metrics = collector.get_metrics()
        # 定义仍在
        assert "rag_queries_total" in metrics
        assert "rag_chunks_count" in metrics
        assert "rag_query_latency_seconds" in metrics

    def test_reset_preserves_custom_metrics(self, collector):
        """reset 保留自定义指标定义。"""
        collector.register("custom_metric", "counter", "custom")
        collector.reset()
        metrics = collector.get_metrics()
        assert "custom_metric" in metrics

    def test_reset_allows_reuse(self, collector):
        """reset 后仍可正常使用。"""
        collector.inc_counter("rag_queries_total", 5)
        collector.reset()
        collector.inc_counter("rag_queries_total", 3)
        metrics = collector.get_metrics()
        assert metrics["rag_queries_total"]["values"][0]["value"] == 3.0


# ==================== 标签与聚合综合测试 ====================

class TestLabelsAndAggregation:
    """测试标签过滤与指标聚合。"""

    def test_multiple_label_combinations(self, collector):
        """多种标签组合独立计数。"""
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "success"},
        )
        collector.inc_counter(
            "rag_llm_calls_total", value=3,
            labels={"model": "gpt-4", "status": "success"},
        )
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "error"},
        )
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "claude", "status": "success"},
        )

        metrics = collector.get_metrics()
        values = metrics["rag_llm_calls_total"]["values"]
        assert len(values) == 3

        # 验证各组合的值
        for v in values:
            if v["labels"]["model"] == "gpt-4" and v["labels"]["status"] == "success":
                assert v["value"] == 4.0
            elif v["labels"]["model"] == "gpt-4" and v["labels"]["status"] == "error":
                assert v["value"] == 1.0
            elif v["labels"]["model"] == "claude":
                assert v["value"] == 1.0

    def test_same_label_different_values(self, collector):
        """相同标签多次递增累加。"""
        for _ in range(5):
            collector.inc_counter(
                "rag_retrieval_total",
                labels={"retriever": "bm25", "status": "success"},
            )
        metrics = collector.get_metrics()
        values = metrics["rag_retrieval_total"]["values"]
        assert len(values) == 1
        assert values[0]["value"] == 5.0

    def test_histogram_aggregation(self, collector):
        """Histogram 聚合 sum 和 count。"""
        values_list = [0.1, 0.2, 0.3, 0.4, 0.5]
        for v in values_list:
            collector.observe_histogram("rag_query_latency_seconds", v)

        metrics = collector.get_metrics()
        hist = metrics["rag_query_latency_seconds"]["values"][0]
        assert hist["count"] == 5
        assert abs(hist["sum"] - 1.5) < 0.001

    def test_prometheus_text_complete(self, collector):
        """完整的 Prometheus 文本包含所有指标类型。"""
        collector.inc_counter("rag_queries_total", 10)
        collector.inc_counter(
            "rag_llm_calls_total",
            labels={"model": "gpt-4", "status": "success"},
        )
        collector.set_gauge("rag_chunks_count", 500)
        collector.inc_gauge("rag_cache_hits", 3)
        collector.observe_histogram("rag_query_latency_seconds", 0.3)

        text = collector.get_prometheus_text()

        # Counter
        assert "rag_queries_total 10" in text
        assert 'rag_llm_calls_total{model="gpt-4",status="success"}' in text
        # Gauge
        assert "rag_chunks_count 500" in text
        assert "rag_cache_hits 3" in text
        # Histogram
        assert "rag_query_latency_seconds_bucket" in text
        assert "rag_query_latency_seconds_sum 0.3" in text
        assert "rag_query_latency_seconds_count 1" in text


# ==================== 静默降级综合测试 ====================

class TestSilentDegradation:
    """测试各操作的静默降级行为。"""

    def test_set_gauge_silent_failure(self, collector):
        """set_gauge 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.set_gauge("rag_chunks_count", 100)
        assert result is None
        collector._lock = original_lock

    def test_inc_gauge_silent_failure(self, collector):
        """inc_gauge 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.inc_gauge("rag_cache_hits")
        assert result is None
        collector._lock = original_lock

    def test_observe_histogram_silent_failure(self, collector):
        """observe_histogram 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.observe_histogram("rag_query_latency_seconds", 0.5)
        assert result is None
        collector._lock = original_lock

    def test_register_silent_failure(self, collector):
        """register 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.register("new_metric", "counter", "test")
        assert result is None
        collector._lock = original_lock

    def test_get_metrics_silent_failure(self, collector):
        """get_metrics 内部异常时返回空字典。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.get_metrics()
        assert result == {}
        collector._lock = original_lock

    def test_get_prometheus_text_silent_failure(self, collector):
        """get_prometheus_text 内部异常时返回空字符串。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.get_prometheus_text()
        assert result == ""
        collector._lock = original_lock

    def test_reset_silent_failure(self, collector):
        """reset 内部异常时静默返回 None。"""
        original_lock = collector._lock

        class FailingLock:
            def __enter__(self):
                raise RuntimeError("lock failed")

            def __exit__(self, *args):
                pass

        collector._lock = FailingLock()
        result = collector.reset()
        assert result is None
        collector._lock = original_lock
