# -*- coding: utf-8 -*-
"""
轻量级 Prometheus 指标收集器
============================
纯标准库实现,不依赖 prometheus_client。

支持指标类型:
- Counter(计数器): 单调递增,如请求总数
- Gauge(仪表盘): 可增可减,如当前连接数
- Histogram(直方图): 分布统计,如请求延迟

设计原则:
- 单例模式: 全局唯一收集器实例,保证指标聚合
- 线程安全: 所有读写操作加锁保护
- 静默降级: 收集操作失败时绝不影响业务流程
- 标准 exposition: 输出符合 Prometheus 文本格式的指标
"""

import threading
import time
from collections import defaultdict
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["MetricsCollector"]


# ==================== 指标类型常量 ====================

_TYPE_COUNTER = "counter"
_TYPE_GAUGE = "gauge"
_TYPE_HISTOGRAM = "histogram"

# 默认直方图桶边界(秒)
_DEFAULT_HISTOGRAM_BUCKETS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)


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


def _labels_to_key(labels: Optional[Dict[str, str]]) -> Tuple[Tuple[str, str], ...]:
    """
    将标签字典转为可哈希的有序键。

    用于在内部字典中以标签组合作为键存储指标值。
    标签按名称排序,保证同一组标签始终映射到同一键。

    Args:
        labels: 标签字典,如 {"model": "gpt-4", "status": "ok"}

    Returns:
        有序标签元组,如 (("model", "gpt-4"), ("status", "ok"))
    """
    if not labels:
        return ()
    # 过滤空值并排序,保证键的确定性
    filtered = {str(k): str(v) for k, v in labels.items() if v is not None}
    return tuple(sorted(filtered.items()))


def _format_labels(label_key: Tuple[Tuple[str, str], ...]) -> str:
    """
    将标签键格式化为 Prometheus 标签文本。

    Args:
        label_key: 有序标签元组

    Returns:
        Prometheus 标签字符串,如 {model="gpt-4",status="ok"}
        无标签时返回空字符串
    """
    if not label_key:
        return ""
    parts = [f'{k}="{v}"' for k, v in label_key]
    return "{" + ",".join(parts) + "}"


def _format_value(value: float) -> str:
    """
    格式化数值为 Prometheus 文本。

    整数显示为整数,浮点数保留必要精度。
    特殊值 Inf/NaN 按 Prometheus 规范输出。

    Args:
        value: 数值

    Returns:
        格式化后的字符串
    """
    # 处理特殊浮点值,避免 int() 抛出 OverflowError/ValueError
    if value != value:  # NaN 检测(NaN != NaN)
        return "NaN"
    if value == float("inf"):
        return "+Inf"
    if value == float("-inf"):
        return "-Inf"
    if value == int(value):
        return str(int(value))
    return repr(round(value, 6))


class MetricsCollector:
    """
    轻量级指标收集器(单例)。

    线程安全,所有操作均加锁保护。
    收集操作失败时静默降级,不影响调用方业务流程。

    预注册指标:
        Counter:
            - rag_queries_total: RAG 查询总数
            - rag_ingest_total: 文档摄入总数
            - rag_errors_total: 错误总数
            - rag_llm_calls_total{model, status}: LLM 调用数(按模型与状态)
            - rag_retrieval_total{retriever, status}: 检索次数(按检索器与状态)
        Histogram:
            - rag_query_latency_seconds: 查询延迟(秒)
              buckets: 0.1, 0.5, 1, 2, 5, 10, 30
        Gauge:
            - rag_chunks_count: 当前索引中 chunk 数量
            - rag_active_connections: 当前活跃连接数
            - rag_cache_hits: 缓存命中数
            - rag_cache_misses: 缓存未命中数

    用法示例::

        collector = MetricsCollector()
        collector.inc_counter("rag_queries_total")
        collector.inc_counter("rag_llm_calls_total",
                              labels={"model": "gpt-4", "status": "success"})
        collector.observe_histogram("rag_query_latency_seconds", 0.35)
        collector.set_gauge("rag_chunks_count", 1024)
        print(collector.get_prometheus_text())
    """

    _instance: Optional["MetricsCollector"] = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> "MetricsCollector":
        """单例创建:全局唯一实例。"""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """初始化指标注册表与存储结构(仅首次执行)。"""
        if getattr(self, "_initialized", False):
            return
        # 使用双重检查锁定,防止多线程下重复初始化
        with self._instance_lock:
            if getattr(self, "_initialized", False):
                return
            self._lock = threading.RLock()
            # 指标定义: name -> MetricDefinition 信息
            self._definitions: Dict[str, Dict[str, Any]] = {}
            # Counter / Gauge 存储: name -> {label_key -> value}
            self._counters: Dict[str, Dict[Tuple, float]] = defaultdict(dict)
            self._gauges: Dict[str, Dict[Tuple, float]] = defaultdict(dict)
            # Histogram 存储: name -> {label_key -> {"buckets": [counts], "sum": float, "count": int}}
            self._histograms: Dict[str, Dict[Tuple, Dict[str, Any]]] = defaultdict(dict)
            # 注册预定义指标
            self._register_default_metrics()
            self._initialized = True

    # ==================== 指标注册 ====================

    def _register_default_metrics(self) -> None:
        """注册任务要求的全部预定义指标。"""
        # ---- Counter(无标签)----
        self._register("rag_queries_total", _TYPE_COUNTER,
                       "Total number of RAG queries processed")
        self._register("rag_ingest_total", _TYPE_COUNTER,
                       "Total number of documents ingested")
        self._register("rag_errors_total", _TYPE_COUNTER,
                       "Total number of errors encountered")

        # ---- Counter(带标签)----
        self._register("rag_llm_calls_total", _TYPE_COUNTER,
                       "Total number of LLM API calls",
                       label_names=("model", "status"))
        self._register("rag_retrieval_total", _TYPE_COUNTER,
                       "Total number of retrieval operations",
                       label_names=("retriever", "status"))

        # ---- Histogram ----
        self._register("rag_query_latency_seconds", _TYPE_HISTOGRAM,
                       "RAG query latency in seconds",
                       buckets=_DEFAULT_HISTOGRAM_BUCKETS)

        # ---- Gauge ----
        self._register("rag_chunks_count", _TYPE_GAUGE,
                       "Current number of chunks in the index")
        self._register("rag_active_connections", _TYPE_GAUGE,
                       "Current number of active connections")
        self._register("rag_cache_hits", _TYPE_GAUGE,
                       "Total cache hit count")
        self._register("rag_cache_misses", _TYPE_GAUGE,
                       "Total cache miss count")

    def _register(
        self,
        name: str,
        metric_type: str,
        help_text: str,
        label_names: Tuple[str, ...] = (),
        buckets: Tuple[float, ...] = (),
    ) -> None:
        """
        注册指标定义(内部方法)。

        Args:
            name: 指标名称
            metric_type: 指标类型(counter/gauge/histogram)
            help_text: 帮助说明文本
            label_names: 标签名元组
            buckets: 直方图桶边界(histogram 类型专用)
        """
        self._definitions[name] = {
            "type": metric_type,
            "help": help_text,
            "label_names": tuple(label_names),
            "buckets": tuple(buckets),
        }

    @silent(default=None)
    def register(
        self,
        name: str,
        metric_type: str,
        help_text: str,
        label_names: Tuple[str, ...] = (),
        buckets: Tuple[float, ...] = (),
    ) -> None:
        """
        注册自定义指标(公开接口)。

        允许业务代码扩展指标集。重复注册同名指标将被忽略。

        Args:
            name: 指标名称
            metric_type: 指标类型(counter/gauge/histogram)
            help_text: 帮助说明文本
            label_names: 标签名元组
            buckets: 直方图桶边界(histogram 类型专用)
        """
        with self._lock:
            if name in self._definitions:
                return
            self._register(name, metric_type, help_text, label_names, buckets)

    # ==================== Counter 操作 ====================

    @silent(default=None)
    def inc_counter(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        递增计数器。

        Args:
            name: 指标名称
            value: 增量值(默认 1.0,必须为正数)
            labels: 标签字典(可选)
        """
        if value < 0:
            return  # Counter 不允许递减
        key = _labels_to_key(labels)
        with self._lock:
            self._ensure_registered(name, _TYPE_COUNTER)
            current = self._counters[name].get(key, 0.0)
            self._counters[name][key] = current + value

    # ==================== Gauge 操作 ====================

    @silent(default=None)
    def set_gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        设置仪表盘值。

        Args:
            name: 指标名称
            value: 当前值
            labels: 标签字典(可选)
        """
        key = _labels_to_key(labels)
        with self._lock:
            self._ensure_registered(name, _TYPE_GAUGE)
            self._gauges[name][key] = float(value)

    @silent(default=None)
    def inc_gauge(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        递增仪表盘值(便于跟踪缓存命中/未命中等)。

        Args:
            name: 指标名称
            value: 增量值
            labels: 标签字典(可选)
        """
        key = _labels_to_key(labels)
        with self._lock:
            self._ensure_registered(name, _TYPE_GAUGE)
            current = self._gauges[name].get(key, 0.0)
            self._gauges[name][key] = current + value

    # ==================== Histogram 操作 ====================

    @silent(default=None)
    def observe_histogram(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        观测直方图值(记录到对应桶)。

        Args:
            name: 指标名称
            value: 观测值(如延迟秒数)
            labels: 标签字典(可选)
        """
        key = _labels_to_key(labels)
        with self._lock:
            self._ensure_registered(name, _TYPE_HISTOGRAM)
            buckets: Tuple[float, ...] = self._definitions[name]["buckets"]
            # 获取或初始化该标签组合的直方图状态
            if key not in self._histograms[name]:
                self._histograms[name][key] = {
                    "buckets": [0] * len(buckets),
                    "sum": 0.0,
                    "count": 0,
                }
            state = self._histograms[name][key]
            # 累加到所有 >= value 的桶(累积分布)
            for i, bound in enumerate(buckets):
                if value <= bound:
                    state["buckets"][i] += 1
            state["sum"] += value
            state["count"] += 1

    # ==================== 内部辅助 ====================

    def _ensure_registered(self, name: str, expected_type: str) -> None:
        """
        确保指标已注册且类型匹配。

        未注册时自动创建一个通用定义;类型不匹配时忽略操作。

        Args:
            name: 指标名称
            expected_type: 期望的指标类型
        """
        if name not in self._definitions:
            buckets = () if expected_type != _TYPE_HISTOGRAM else \
                _DEFAULT_HISTOGRAM_BUCKETS
            self._register(
                name, expected_type,
                help_text=f"Auto-registered metric: {name}",
                buckets=buckets,
            )
        # 类型不匹配时不做处理,避免数据结构错乱

    # ==================== 指标查询 ====================

    @silent(default={})
    def get_metrics(self) -> Dict[str, Any]:
        """
        获取所有指标的字典快照。

        Returns:
            嵌套字典,结构为::

                {
                    "rag_queries_total": {
                        "type": "counter",
                        "help": "...",
                        "values": [{"labels": {}, "value": 42}],
                    },
                    "rag_query_latency_seconds": {
                        "type": "histogram",
                        "help": "...",
                        "values": [{
                            "labels": {},
                            "buckets": {"0.1": 5, "0.5": 10, ...},
                            "sum": 12.34,
                            "count": 40,
                        }],
                    },
                    ...
                }
        """
        with self._lock:
            result: Dict[str, Any] = {}
            for name, defn in self._definitions.items():
                mtype = defn["type"]
                entry: Dict[str, Any] = {
                    "type": mtype,
                    "help": defn["help"],
                    "values": [],
                }
                if mtype == _TYPE_COUNTER:
                    for label_key, val in sorted(
                        self._counters.get(name, {}).items()
                    ):
                        entry["values"].append({
                            "labels": dict(label_key),
                            "value": val,
                        })
                elif mtype == _TYPE_GAUGE:
                    for label_key, val in sorted(
                        self._gauges.get(name, {}).items()
                    ):
                        entry["values"].append({
                            "labels": dict(label_key),
                            "value": val,
                        })
                elif mtype == _TYPE_HISTOGRAM:
                    buckets = defn["buckets"]
                    for label_key, state in sorted(
                        self._histograms.get(name, {}).items()
                    ):
                        bucket_dict = {}
                        for i, bound in enumerate(buckets):
                            bucket_dict[str(bound)] = state["buckets"][i]
                        entry["values"].append({
                            "labels": dict(label_key),
                            "buckets": bucket_dict,
                            "sum": state["sum"],
                            "count": state["count"],
                        })
                result[name] = entry
            return result

    @silent(default="")
    def get_prometheus_text(self) -> str:
        """
        生成 Prometheus exposition 格式文本。

        输出符合 Prometheus 标准文本格式,可直接被 Prometheus server 抓取。

        Returns:
            Prometheus 格式的多行文本
        """
        with self._lock:
            lines: List[str] = []
            for name in sorted(self._definitions.keys()):
                defn = self._definitions[name]
                mtype = defn["type"]
                help_text = defn["help"]
                # HELP 与 TYPE 行
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {mtype}")

                if mtype == _TYPE_COUNTER:
                    self._emit_counter(name, lines)
                elif mtype == _TYPE_GAUGE:
                    self._emit_gauge(name, lines)
                elif mtype == _TYPE_HISTOGRAM:
                    self._emit_histogram(name, defn, lines)
                # 指标组之间空行分隔
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

    def _emit_simple_metric(
        self,
        name: str,
        data: Dict[Tuple, float],
        lines: List[str],
    ) -> None:
        """输出 Counter / Gauge 指标行(逻辑相同,合并实现)。"""
        if not data:
            # 无数据时输出零值
            lines.append(f"{name} 0")
            return
        for label_key in sorted(data.keys()):
            val = data[label_key]
            lines.append(f"{name}{_format_labels(label_key)} {_format_value(val)}")

    def _emit_counter(self, name: str, lines: List[str]) -> None:
        """输出 Counter 指标行。"""
        self._emit_simple_metric(name, self._counters.get(name, {}), lines)

    def _emit_gauge(self, name: str, lines: List[str]) -> None:
        """输出 Gauge 指标行。"""
        self._emit_simple_metric(name, self._gauges.get(name, {}), lines)

    def _emit_histogram(
        self,
        name: str,
        defn: Dict[str, Any],
        lines: List[str],
    ) -> None:
        """输出 Histogram 指标行(含 bucket/sum/count)。"""
        buckets: Tuple[float, ...] = defn["buckets"]
        data = self._histograms.get(name, {})
        if not data:
            # 无数据时输出空直方图
            for bound in buckets:
                lines.append(f'{name}_bucket{{le="{_format_value(bound)}"}} 0')
            lines.append(f'{name}_bucket{{le="+Inf"}} 0')
            lines.append(f"{name}_sum 0")
            lines.append(f"{name}_count 0")
            return
        for label_key in sorted(data.keys()):
            state = data[label_key]
            base_labels = _format_labels(label_key)
            # 构造桶行(需在已有标签后追加 le 标签)
            for i, bound in enumerate(buckets):
                le_val = _format_value(bound)
                count = state["buckets"][i]
                lines.append(
                    self._format_bucket_line(name, base_labels, le_val, count)
                )
            # +Inf 桶(等于总 count)
            lines.append(
                self._format_bucket_line(
                    name, base_labels, "+Inf", state["count"]
                )
            )
            # sum 与 count
            lines.append(
                f"{name}_sum{base_labels} {_format_value(state['sum'])}"
            )
            lines.append(
                f"{name}_count{base_labels} {state['count']}"
            )

    @staticmethod
    def _format_bucket_line(
        name: str,
        base_labels: str,
        le_val: str,
        count: int,
    ) -> str:
        """
        格式化直方图桶行。

        在已有标签中插入 le 标签,或新建标签。

        Args:
            name: 指标名称
            base_labels: 基础标签字符串(可能为空)
            le_val: 桶上界值
            count: 桶内累积计数

        Returns:
            格式化后的桶行,如:
            rag_query_latency_seconds_bucket{le="0.1"} 5
            rag_query_latency_seconds_bucket{model="gpt-4",le="0.1"} 5
        """
        if base_labels:
            # 在标签内插入 le
            return f'{name}_bucket{base_labels[:-1]},le="{le_val}"}} {count}'
        return f'{name}_bucket{{le="{le_val}"}} {count}'

    # ==================== 管理接口 ====================

    @silent(default=None)
    def reset(self) -> None:
        """
        清空所有指标值(保留指标定义)。

        主要用于测试场景重置状态。
        """
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()

    @classmethod
    def _reset_singleton(cls) -> None:
        """
        重置单例实例(仅供测试使用)。

        清除全局单例,使下次调用返回全新实例。
        """
        with cls._instance_lock:
            cls._instance = None


if __name__ == "__main__":
    # ==================== 模块自测 ====================
    print("=== 指标收集器自测 ===")

    collector = MetricsCollector()

    # 模拟 RAG 查询
    for i in range(10):
        collector.inc_counter("rag_queries_total")
        collector.observe_histogram("rag_query_latency_seconds", 0.05 + i * 0.3)

    # 模拟文档摄入与错误
    collector.inc_counter("rag_ingest_total", 5)
    collector.inc_counter("rag_errors_total", 2)

    # 模拟带标签的 LLM 调用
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

    # 模拟带标签的检索
    collector.inc_counter(
        "rag_retrieval_total",
        labels={"retriever": "bm25", "status": "success"},
    )
    collector.inc_counter(
        "rag_retrieval_total",
        labels={"retriever": "vector", "status": "success"},
    )

    # 模拟 Gauge
    collector.set_gauge("rag_chunks_count", 1024)
    collector.set_gauge("rag_active_connections", 8)
    collector.inc_gauge("rag_cache_hits")
    collector.inc_gauge("rag_cache_hits")
    collector.inc_gauge("rag_cache_misses")

    # 输出 Prometheus 格式
    print("\n--- Prometheus Exposition 格式 ---")
    print(collector.get_prometheus_text())

    # 输出字典快照(部分)
    print("--- 指标字典快照(部分) ---")
    metrics = collector.get_metrics()
    for name in ["rag_queries_total", "rag_llm_calls_total",
                 "rag_query_latency_seconds", "rag_chunks_count"]:
        print(f"{name}: {metrics.get(name)}")

    print("=== 自测完成 ===")
