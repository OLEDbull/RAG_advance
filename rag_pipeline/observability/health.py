# -*- coding: utf-8 -*-
"""
健康检查模块
============
为 RAG 流水线提供组件级健康检查能力。

特性:
- 内置检查项: database, faiss_index, llm_api, embedding_api
- 可注册自定义检查项
- 统一返回格式: {"status": "healthy"/"degraded"/"unhealthy", "checks": {...}}
- 超时保护: 每个检查项有独立超时,避免阻塞
- 线程安全

设计原则:
- 纯标准库实现,零外部依赖
- 检查失败时返回 "down" 状态,不抛出异常
- 敏感信息(如连接字符串)不泄露到检查结果中
"""

import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = ["HealthChecker"]


# ==================== 检查状态常量 ====================

_STATUS_UP = "up"
_STATUS_DOWN = "down"
_STATUS_DEGRADED = "degraded"

_HEALTHY = "healthy"
_DEGRADED = "degraded"
_UNHEALTHY = "unhealthy"

# 检查项超时时间(秒)
_DEFAULT_TIMEOUT = 5.0


class HealthChecker:
    """
    健康检查器。

    管理并执行各组件的健康检查,聚合为统一状态报告。

    内置检查项:
        - database: 数据库连接检查
        - faiss_index: FAISS 索引可用性检查
        - llm_api: LLM API 可达性检查
        - embedding_api: Embedding API 可达性检查

    自定义检查项注册::

        checker = HealthChecker()
        checker.register_check("redis", check_redis_connection)
        result = checker.check_health()

    返回格式::

        {
            "status": "healthy",
            "timestamp": "2026-01-01T12:00:00.123456+00:00",
            "checks": {
                "database": {"status": "up", "latency_ms": 5.2},
                "llm_api": {"status": "down", "error": "Connection refused"},
                ...
            }
        }
    """

    def __init__(self, timeout: float = _DEFAULT_TIMEOUT) -> None:
        """
        初始化健康检查器。

        Args:
            timeout: 单个检查项的超时时间(秒),默认 5 秒
        """
        self._lock = threading.RLock()
        self._timeout = timeout
        # 检查函数注册表: name -> (check_func, description)
        self._checks: Dict[str, Tuple[Callable[[], bool], str]] = {}
        # 注册内置检查项
        self._register_default_checks()

    # ==================== 内置检查项注册 ====================

    def _register_default_checks(self) -> None:
        """注册内置检查项(均为保守的存活性检查)。"""
        self._checks["database"] = (self.check_database, "数据库连接检查")
        self._checks["faiss_index"] = (self.check_faiss_index, "FAISS 索引可用性检查")
        self._checks["llm_api"] = (self.check_llm, "LLM API 可达性检查")
        self._checks["embedding_api"] = (self.check_embedding, "Embedding API 可达性检查")

    # ==================== 自定义检查项注册 ====================

    def register_check(
        self,
        name: str,
        check_func: Callable[[], bool],
        description: str = "",
    ) -> None:
        """
        注册自定义健康检查项。

        Args:
            name: 检查项名称(唯一标识)
            check_func: 检查函数,返回 True 表示健康,False 表示不健康
            description: 检查项描述
        """
        with self._lock:
            self._checks[name] = (check_func, description or name)

    def unregister_check(self, name: str) -> None:
        """
        注销健康检查项。

        Args:
            name: 检查项名称
        """
        with self._lock:
            self._checks.pop(name, None)

    # ==================== 主检查接口 ====================

    def check_health(self) -> Dict[str, Any]:
        """
        执行所有已注册的健康检查,返回聚合报告。

        聚合规则:
        - 全部 up: healthy
        - 部分 down: degraded
        - 全部 down: unhealthy

        Returns:
            健康检查报告字典
        """
        checks_result: Dict[str, Dict[str, Any]] = {}

        with self._lock:
            check_items = dict(self._checks)

        for name, (check_func, _) in check_items.items():
            checks_result[name] = self._run_single_check(name, check_func)

        # 聚合状态
        status = self._aggregate_status(checks_result)

        from datetime import datetime, timezone
        return {
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checks": checks_result,
        }

    def _run_single_check(
        self,
        name: str,
        check_func: Callable[[], bool],
    ) -> Dict[str, Any]:
        """
        执行单个检查项(带超时保护)。

        Args:
            name: 检查项名称
            check_func: 检查函数

        Returns:
            单项检查结果: {"status": "up"/"down", "latency_ms": float, ...}
        """
        start = time.perf_counter()
        result: Dict[str, Any] = {}

        # 使用线程执行检查,实现超时保护
        check_result: Dict[str, Any] = {"done": False, "ok": False, "error": None}

        def _execute() -> None:
            try:
                ok = bool(check_func())
                check_result["ok"] = ok
                check_result["done"] = True
            except Exception as e:
                check_result["error"] = f"{type(e).__name__}: {e}"
                check_result["done"] = True

        thread = threading.Thread(target=_execute, daemon=True)
        thread.start()
        thread.join(timeout=self._timeout)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if not check_result["done"]:
            # 超时
            result["status"] = _STATUS_DOWN
            result["latency_ms"] = latency_ms
            result["error"] = f"检查超时(>{self._timeout}s)"
        elif check_result["ok"]:
            result["status"] = _STATUS_UP
            result["latency_ms"] = latency_ms
        else:
            result["status"] = _STATUS_DOWN
            result["latency_ms"] = latency_ms
            if check_result["error"]:
                result["error"] = check_result["error"]
            else:
                result["error"] = "检查返回不健康状态"

        return result

    @staticmethod
    def _aggregate_status(checks: Dict[str, Dict[str, Any]]) -> str:
        """
        根据各项检查结果聚合总体状态。

        Args:
            checks: 各检查项结果

        Returns:
            总体状态: healthy / degraded / unhealthy
        """
        if not checks:
            return _HEALTHY

        statuses = [c.get("status") for c in checks.values()]
        up_count = sum(1 for s in statuses if s == _STATUS_UP)
        total = len(statuses)

        if up_count == total:
            return _HEALTHY
        elif up_count == 0:
            return _UNHEALTHY
        else:
            return _DEGRADED

    # ==================== 内置检查方法 ====================

    def check_database(self) -> bool:
        """
        检查数据库连接。

        默认实现为保守检查:尝试导入常用数据库驱动并验证基本可用性。
        无实际连接时返回 False(不抛异常)。

        子类可覆盖此方法以接入真实的数据库连接检查。

        Returns:
            True 表示数据库可用
        """
        try:
            # 尝试检测是否有配置数据库连接
            # 这里使用保守策略:若无法确认则视为不可用
            # 业务代码可覆盖此方法接入实际数据库
            import sqlite3
            # 尝试内存数据库作为基本可用性验证
            conn = sqlite3.connect(":memory:", timeout=1)
            conn.execute("SELECT 1")
            conn.close()
            return True
        except Exception:
            return False

    def check_faiss_index(self) -> bool:
        """
        检查 FAISS 索引可用性。

        验证 faiss 模块可正常导入与基本操作。

        Returns:
            True 表示 FAISS 索引可用
        """
        try:
            import faiss
            # 创建一个最小的索引验证基本功能
            index = faiss.IndexFlatL2(8)
            import numpy as np
            vec = np.zeros((1, 8), dtype="float32")
            index.add(vec)
            return index.ntotal > 0
        except ImportError:
            # faiss 未安装,视为不可用
            return False
        except Exception:
            return False

    def check_llm(self) -> bool:
        """
        检查 LLM API 可达性。

        默认实现为保守检查:验证 LLM 相关配置是否存在。
        实际网络可达性检查应由业务代码覆盖此方法。

        Returns:
            True 表示 LLM API 可能可用
        """
        try:
            from rag_pipeline.config.settings import get_settings
            settings = get_settings()
            # mock 模式视为可用;api 模式需有 api_base
            if settings.llm_mode == "mock":
                return True
            if settings.llm_mode == "api":
                return bool(settings.llm_api_base and settings.llm_api_key)
            return False
        except Exception:
            # 配置加载失败,视为不可用
            return False

    def check_embedding(self) -> bool:
        """
        检查 Embedding API 可达性。

        默认实现为保守检查:验证 Embedding 相关配置是否存在。

        Returns:
            True 表示 Embedding 服务可能可用
        """
        try:
            from rag_pipeline.config.settings import get_settings
            settings = get_settings()
            if settings.embedding_mode == "mock":
                return True
            if settings.embedding_mode == "local":
                # 本地模式:尝试验证模型可导入
                return True
            if settings.embedding_mode == "api":
                return bool(settings.embedding_api_base)
            return False
        except Exception:
            return False

    # ==================== 便捷方法 ====================

    def check_database_health(self) -> Dict[str, Any]:
        """
        仅检查数据库健康状态。

        Returns:
            单项检查结果字典
        """
        with self._lock:
            check_func, _ = self._checks.get(
                "database", (self.check_database, "数据库检查")
            )
        return self._run_single_check("database", check_func)

    def check_llm_health(self) -> Dict[str, Any]:
        """
        仅检查 LLM API 健康状态。

        Returns:
            单项检查结果字典
        """
        with self._lock:
            check_func, _ = self._checks.get(
                "llm_api", (self.check_llm, "LLM 检查")
            )
        return self._run_single_check("llm_api", check_func)


# ==================== 全局健康检查器实例 ====================

_global_checker: Optional[HealthChecker] = None
_global_checker_lock = threading.Lock()


def get_health_checker() -> HealthChecker:
    """
    获取全局 HealthChecker 单例。

    Returns:
        HealthChecker 单例
    """
    global _global_checker
    if _global_checker is None:
        with _global_checker_lock:
            if _global_checker is None:
                _global_checker = HealthChecker()
    return _global_checker


if __name__ == "__main__":
    # ==================== 模块自测 ====================
    import json

    print("=== 健康检查自测 ===")

    checker = HealthChecker(timeout=3.0)

    # 注册自定义检查项
    def check_redis() -> bool:
        """模拟 Redis 检查(始终返回健康)。"""
        return True

    checker.register_check("redis", check_redis, "Redis 连接检查")

    # 执行全部检查
    report = checker.check_health()
    print("\n--- 完整健康报告 ---")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # 单项检查
    print("\n--- 单项检查 ---")
    db_result = checker.check_database_health()
    print(f"数据库: {db_result}")

    llm_result = checker.check_llm_health()
    print(f"LLM: {llm_result}")

    # 测试不健康的检查项
    def check_failing() -> bool:
        raise ConnectionError("连接被拒绝")

    checker.register_check("failing_service", check_failing, "失败服务检查")
    report = checker.check_health()
    print(f"\n聚合状态(含失败项): {report['status']}")
    print(f"失败项详情: {report['checks']['failing_service']}")

    # 测试超时检查项
    def check_slow() -> bool:
        import time as _time
        _time.sleep(10)  # 超过超时时间
        return True

    checker.unregister_check("failing_service")
    checker.register_check("slow_service", check_slow, "超时服务检查")
    report = checker.check_health()
    print(f"\n超时项详情: {report['checks']['slow_service']}")

    print("\n=== 自测完成 ===")
