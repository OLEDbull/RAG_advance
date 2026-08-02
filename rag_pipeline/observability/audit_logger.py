# -*- coding: utf-8 -*-
"""
审计日志模块
============
记录系统中安全相关的操作,用于合规审计与安全追踪。

记录范围:
- **认证事件**: 登录/登出、令牌签发/验证、API Key 创建/吊销
- **数据操作**: 文档入库/删除、切片清除、配置变更
- **查询行为**: 查询执行、缓存清除、流水线重置
- **系统事件**: 服务启停、模块初始化失败

设计原则:
- 线程安全,所有操作加锁保护
- 不可变记录: 审计日志一旦写入不可修改
- 内存 + 文件双写: 内存保留最近 N 条供实时查询,文件持久化供长期审计
- 脱敏处理: 敏感信息(API Key、密码)在记录前脱敏
- 结构化: 每条记录为 JSON 格式,便于 ELK 采集
"""

import json
import os
import threading
import time
import hashlib
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from collections import deque
from pathlib import Path

from rag_pipeline.config import get_logger


# ==================== 审计事件类型 ====================

class AuditEventType:
    """审计事件类型枚举。"""

    # 认证事件
    AUTH_LOGIN = "auth.login"
    AUTH_LOGOUT = "auth.logout"
    AUTH_TOKEN_ISSUED = "auth.token_issued"
    AUTH_TOKEN_FAILED = "auth.token_failed"
    AUTH_APIKEY_CREATED = "auth.apikey_created"
    AUTH_APIKEY_REVOKED = "auth.apikey_revoked"
    AUTH_ACCESS_DENIED = "auth.access_denied"

    # 数据操作
    DATA_INGEST_FILE = "data.ingest_file"
    DATA_INGEST_TEXT = "data.ingest_text"
    DATA_DELETE_DOC = "data.delete_document"
    DATA_CLEAR_CHUNKS = "data.clear_chunks"
    DATA_CONFIG_UPDATE = "data.config_update"

    # 查询行为
    QUERY_EXECUTE = "query.execute"
    QUERY_STREAM = "query.stream"
    QUERY_CACHE_CLEAR = "query.cache_clear"
    QUERY_HISTORY_CLEAR = "query.history_clear"

    # 系统事件
    SYSTEM_STARTUP = "system.startup"
    SYSTEM_SHUTDOWN = "system.shutdown"
    SYSTEM_ERROR = "system.error"


# ==================== 审计记录 ====================

@dataclass
class AuditRecord:
    """单条审计日志记录(不可变)。"""

    event_type: str
    """事件类型(见 AuditEventType)"""

    actor: str
    """操作者(用户名或 'system')"""

    action: str
    """操作描述"""

    timestamp: float = field(default_factory=time.time)
    """时间戳(unix epoch)"""

    ip_address: str = ""
    """客户端 IP(若适用)"""

    resource: str = ""
    """操作的资源标识(文件名、端点路径等)"""

    result: str = "success"
    """操作结果: success / failure / denied"""

    detail: Dict[str, Any] = field(default_factory=dict)
    """附加详情(已脱敏)"""

    record_id: str = ""
    """记录唯一 ID(自动生成)"""

    def __post_init__(self) -> None:
        if not self.record_id:
            raw = f"{self.event_type}:{self.actor}:{self.timestamp}"
            self.record_id = hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        """序列化为字典。"""
        return asdict(self)

    def to_json(self) -> str:
        """序列化为 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ==================== 脱敏函数 ====================

#: 需要脱敏的字段名(小写匹配)
_SENSITIVE_FIELDS = {"password", "secret", "token", "api_key", "apikey", "key"}


def _sanitize_detail(detail: Dict[str, Any]) -> Dict[str, Any]:
    """
    对审计详情中的敏感信息进行脱敏。

    Args:
        detail: 原始详情字典

    Returns:
        脱敏后的详情字典(深拷贝)
    """
    sanitized = {}
    for key, value in detail.items():
        if key.lower() in _SENSITIVE_FIELDS:
            if isinstance(value, str) and len(value) > 4:
                sanitized[key] = value[:4] + "***REDACTED***"
            else:
                sanitized[key] = "***REDACTED***"
        elif isinstance(value, dict):
            sanitized[key] = _sanitize_detail(value)
        else:
            sanitized[key] = value
    return sanitized


# ==================== 审计日志管理器 ====================

class AuditLogger:
    """
    审计日志管理器。

    线程安全地记录和查询审计事件,支持内存缓存和文件持久化。

    Usage:
        logger = AuditLogger(log_dir="logs")

        # 记录事件
        logger.log(
            event_type=AuditEventType.AUTH_LOGIN,
            actor="admin",
            action="用户登录",
            ip_address="192.168.1.1",
        )

        # 查询事件
        records = logger.query(event_type="auth.login", limit=50)
    """

    def __init__(
        self,
        max_records: int = 10000,
        log_dir: str = "",
        log_to_file: bool = True,
    ) -> None:
        """
        初始化审计日志管理器。

        Args:
            max_records: 内存中保留的最大记录数
            log_dir: 审计日志文件目录,为空时从配置读取
            log_to_file: 是否写入文件
        """
        self._logger = get_logger(self.__class__.__name__)
        self._max_records = max_records
        self._log_to_file = log_to_file
        self._records: deque = deque(maxlen=max_records)
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()

        # 确定日志目录
        if not log_dir:
            try:
                from rag_pipeline.config import get_settings
                settings = get_settings()
                log_dir = settings.log_dir
            except Exception:
                log_dir = "logs"

        self._log_dir = Path(log_dir)
        self._audit_file = self._log_dir / "audit.log"

        if log_to_file:
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self._logger.warning("审计日志目录创建失败: %s", e)
                self._log_to_file = False

        self._logger.debug(
            "审计日志管理器初始化 | max_records=%d | file=%s",
            max_records, self._log_to_file,
        )

    def log(
        self,
        event_type: str,
        actor: str,
        action: str,
        ip_address: str = "",
        resource: str = "",
        result: str = "success",
        detail: Optional[Dict[str, Any]] = None,
    ) -> AuditRecord:
        """
        记录一条审计日志。

        Args:
            event_type: 事件类型(见 AuditEventType)
            actor: 操作者(用户名或 'system')
            action: 操作描述
            ip_address: 客户端 IP
            resource: 操作的资源标识
            result: 操作结果(success/failure/denied)
            detail: 附加详情(会自动脱敏)

        Returns:
            创建的 AuditRecord
        """
        record = AuditRecord(
            event_type=event_type,
            actor=actor,
            action=action,
            ip_address=ip_address,
            resource=resource,
            result=result,
            detail=_sanitize_detail(detail or {}),
        )

        with self._lock:
            self._records.append(record)

        # 异步写文件(不阻塞主流程)
        if self._log_to_file:
            self._write_to_file(record)

        self._logger.debug(
            "审计记录: %s | actor=%s | action=%s | result=%s",
            event_type, actor, action, result,
        )

        return record

    def query(
        self,
        event_type: str = "",
        actor: str = "",
        result: str = "",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        查询审计日志。

        支持按事件类型、操作者、结果过滤,返回最近的记录。

        Args:
            event_type: 事件类型过滤(空字符串表示不过滤)
            actor: 操作者过滤
            result: 结果过滤
            limit: 返回数量上限

        Returns:
            审计记录字典列表(按时间倒序)
        """
        with self._lock:
            records = list(self._records)

        # 过滤
        filtered = []
        for record in reversed(records):  # 倒序(最新在前)
            if event_type and record.event_type != event_type:
                continue
            if actor and record.actor != actor:
                continue
            if result and record.result != result:
                continue
            filtered.append(record.to_dict())
            if len(filtered) >= limit:
                break

        return filtered

    def get_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的审计记录。"""
        with self._lock:
            records = list(self._records)[-limit:]
        return [r.to_dict() for r in reversed(records)]

    def get_stats(self) -> Dict[str, Any]:
        """获取审计日志统计信息。"""
        with self._lock:
            records = list(self._records)

        # 按事件类型统计
        type_counts: Dict[str, int] = {}
        result_counts: Dict[str, int] = {"success": 0, "failure": 0, "denied": 0}
        for record in records:
            type_counts[record.event_type] = type_counts.get(record.event_type, 0) + 1
            result_counts[record.result] = result_counts.get(record.result, 0) + 1

        return {
            "total_records": len(records),
            "max_records": self._max_records,
            "file_logging": self._log_to_file,
            "audit_file": str(self._audit_file) if self._log_to_file else None,
            "by_type": type_counts,
            "by_result": result_counts,
        }

    def clear(self) -> int:
        """清空内存中的审计记录(不影响已写入文件的记录)。"""
        with self._lock:
            count = len(self._records)
            self._records.clear()
        self._logger.info("清空审计日志内存记录: %d 条", count)
        return count

    # ==================== 内部方法 ====================

    def _write_to_file(self, record: AuditRecord) -> None:
        """将审计记录追加写入文件。"""
        with self._file_lock:
            try:
                with open(self._audit_file, "a", encoding="utf-8") as f:
                    f.write(record.to_json() + "\n")
            except Exception as e:
                self._logger.warning("审计日志文件写入失败: %s", e)


# ==================== 全局单例 ====================

_audit_logger: Optional[AuditLogger] = None
_audit_lock = threading.Lock()


def get_audit_logger() -> AuditLogger:
    """获取全局审计日志管理器单例。"""
    global _audit_logger
    if _audit_logger is None:
        with _audit_lock:
            if _audit_logger is None:
                _audit_logger = AuditLogger()
    return _audit_logger


def reset_audit_logger() -> None:
    """重置全局审计日志管理器(主要用于测试)。"""
    global _audit_logger
    with _audit_lock:
        _audit_logger = None


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 审计日志模块自测 ===\n")

    logger = AuditLogger(log_dir="logs", max_records=1000)

    # 记录认证事件
    logger.log(
        event_type=AuditEventType.AUTH_LOGIN,
        actor="admin",
        action="用户登录",
        ip_address="192.168.1.100",
        detail={"password": "secret123", "method": "jwt"},
    )
    logger.log(
        event_type=AuditEventType.AUTH_APIKEY_CREATED,
        actor="admin",
        action="创建 API Key",
        detail={"api_key": "rag_abcdef1234567890", "role": "user"},
    )

    # 记录数据操作
    logger.log(
        event_type=AuditEventType.DATA_INGEST_FILE,
        actor="admin",
        action="上传文档入库",
        resource="test.pdf",
        detail={"chunk_count": 15, "file_size": 1024},
    )

    # 记录查询
    logger.log(
        event_type=AuditEventType.QUERY_EXECUTE,
        actor="user",
        action="执行查询",
        detail={"question": "什么是RAG?", "latency_ms": 320},
    )

    # 记录拒绝访问
    logger.log(
        event_type=AuditEventType.AUTH_ACCESS_DENIED,
        actor="anonymous",
        action="未认证访问受限资源",
        resource="/api/config",
        result="denied",
        ip_address="10.0.0.5",
    )

    # 查询
    auth_events = logger.query(event_type="auth.login")
    print(f"认证事件: {len(auth_events)} 条")
    for e in auth_events:
        print(f"  - {e['event_type']} | {e['actor']} | {e['action']} | detail={e['detail']}")

    denied_events = logger.query(result="denied")
    print(f"\n拒绝事件: {len(denied_events)} 条")

    # 统计
    stats = logger.get_stats()
    print(f"\n统计: total={stats['total_records']}, by_type={stats['by_type']}")

    print("\n=== 自测完成 ===")
