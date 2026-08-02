# -*- coding: utf-8 -*-
"""
RAG Web API 服务(生产级)
========================
为前端界面提供 RESTful API,封装 RAG 流水线的所有功能,
集成认证授权、限流、CORS、SSE 流式输出、可观测性等生产级能力。

启动:
    python web/app.py
    或
    .venv\\Scripts\\uvicorn web.app:app --host 0.0.0.0 --port 8000 --reload

API 端点:
    GET  /api/health         - 健康检查(容器探针)
    GET  /api/version        - API 版本信息(架构演进)
    GET  /api/stats          - 流水线状态
    POST /api/ingest/file    - 上传文档入库
    POST /api/ingest/text    - 文本入库
    POST /api/query          - 查询问答(支持 session_id 多轮对话)
    POST /api/query/stream   - SSE 流式查询
    GET  /api/config         - 当前配置
    PUT  /api/config         - 更新配置
    GET  /api/chunks         - 已入库切片列表
    GET  /api/chunks/grouped - 按文档分组获取切片
    POST /api/chunks/clear   - 清除所有切片(保留流水线实例)
    POST /api/reset          - 清空对话记录(不清除切片)
    GET  /api/history        - 查询历史
    POST /api/history/clear  - 清空查询历史
    GET  /api/metrics        - Prometheus 指标
    GET  /api/traces         - 链路追踪
    GET  /api/cache/stats    - 缓存统计
    POST /api/cache/clear    - 清空缓存
    POST /api/auth/token     - 生成 JWT 令牌
    GET  /api/auth/keys      - 列出 API Keys
    POST /api/auth/keys      - 创建 API Key
    POST /api/session        - 创建对话会话(架构演进)
    GET  /api/session/{id}   - 获取会话历史(架构演进)
    DELETE /api/session/{id} - 关闭会话(架构演进)
    GET  /api/export/history - 导出查询历史(JSON/CSV)(架构演进)
    GET  /api/export/chunks  - 导出切片数据(JSON/CSV)(架构演进)
    GET  /api/export/session/{id} - 导出会话数据(架构演进)
    GET  /api/audit/logs     - 查询审计日志(架构演进)
    GET  /api/audit/stats    - 审计日志统计(架构演进)
"""

import os
import sys
import json
import re
import time
import hmac
import asyncio
import tempfile
import shutil
import functools
from collections import defaultdict, deque
from typing import Optional

# 确保项目根目录在路径中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Depends, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import (
    HTMLResponse, JSONResponse, StreamingResponse, PlainTextResponse,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager

import yaml

from rag_pipeline.config import get_settings, setup_logging, reset_settings, get_logger
from rag_pipeline.pipeline import RAGPipeline
from rag_pipeline.config.settings import _DEFAULT_CONFIG_PATH

# RBAC 权限模块导入（try/except 防止循环依赖或模块缺失导致启动失败）
try:
    from rag_pipeline.auth.rbac import require_permission
    from rag_pipeline.auth.models import Permission
except Exception:  # pragma: no cover - 认证模块不可用时降级
    require_permission = None
    Permission = None

# ==================== 初始化 ====================

# 日志(需在 app 创建前定义,供 lifespan 使用)
_logger = get_logger("web.app")

# 生产环境关闭 API 文档
_docs_enabled = os.environ.get("RAG_API_DOCS", "false").lower() in ("true", "1", "yes")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """应用生命周期管理(替代废弃的 @app.on_event)。"""
    # Startup
    _logger.info("RAG Web API 启动中...")
    _init_auth()
    _logger.info("RAG Web API 启动完成 (认证=%s)", "启用" if _auth_enabled else "未启用")
    yield
    # Shutdown: 链式释放流水线资源
    _logger.info("RAG Web API 正在关闭...")
    global _pipeline
    if _pipeline is not None:
        try:
            _pipeline.close()
            _logger.info("流水线资源已释放")
        except Exception as e:
            _logger.warning("流水线资源释放失败: %s", e)
        finally:
            _pipeline = None


app = FastAPI(
    title="RAG 智能问答系统",
    version="2.0.0",
    description="生产级 RAG 智能问答系统 API",
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
    lifespan=_lifespan,
)

# CORS 中间件(生产环境限制来源)
_cors_origins = os.environ.get("RAG_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)

# GZip 响应压缩中间件(压缩大于 1000 字节的 JSON/文本响应,减少网络传输时间)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# 全局流水线实例
_pipeline: Optional[RAGPipeline] = None
_pipeline_lock = asyncio.Lock()
_query_history: list = []
_MAX_HISTORY = 50
_HISTORY_DEDUP_WINDOW = 300  # 历史去重窗口: 5 分钟内相同问题只保留最新

# 支持的文件类型
_SUPPORTED_TYPES = {".pdf", ".docx", ".docm", ".md", ".txt", ".html"}

# 限流配置
_RATE_LIMIT_WINDOW = 60  # 窗口大小(秒)
_RATE_LIMIT_MAX_REQUESTS = 60  # 每窗口最大请求数
_rate_limit_store: dict = defaultdict(deque)  # client_ip -> deque[timestamps]


# ==================== 工具函数 ====================

# 句子结束符正则(中英文)
_SENTENCE_END_RE = re.compile(r'[。！？!?\n]')


def _smart_truncate(text: str, max_len: int = 500) -> str:
    """
    智能截断文本:在 max_len 附近的句子/词边界处截断,避免截断单词。

    策略:
    1. 文本不超过 max_len → 原样返回
    2. 在 [max_len-120, max_len] 范围内查找最后一个句子结束符
    3. 找不到则查找最后一个空格/逗号/分号(词边界)
    4. 都找不到则硬切,但至少不在 ASCII 字母/数字中间断开

    截断时追加 "…" 表示有后续内容。
    """
    if len(text) <= max_len:
        return text

    # 在 max_len 附近向前搜索句子结束符
    search_start = max(max_len - 120, 0)
    search_region = text[search_start:max_len]

    # 优先在句子结束符处截断
    last_sentence_end = -1
    for i in range(len(search_region) - 1, -1, -1):
        if _SENTENCE_END_RE.match(search_region[i]):
            last_sentence_end = search_start + i + 1  # 包含结束符
            break

    if last_sentence_end > 0:
        return text[:last_sentence_end] + " …"

    # 其次在词边界(空格/逗号)处截断
    for i in range(max_len - 1, max(max_len - 40, 0), -1):
        ch = text[i] if i < len(text) else ''
        if ch in (' ', '\n', '\t', '，', '；', '、'):
            return text[:i + 1] + "…"

    # 兜底:避免在 ASCII 字母/数字中间断开
    if max_len < len(text):
        # 如果截断点在字母/数字中间,向前找边界
        if text[max_len - 1].isalnum() and text[max_len].isalnum():
            for i in range(max_len - 1, max(max_len - 20, 0), -1):
                if not text[i].isalnum():
                    return text[:i + 1] + " …"
        return text[:max_len] + " …"

    return text


def _add_query_history(question: str, answer: str, confidence: float,
                       mode: str = "sync") -> None:
    """
    添加查询历史(带去重)。

    相同问题在 _HISTORY_DEDUP_WINDOW(5 分钟)内只保留最新一条,
    避免短时间内重复查询产生大量重复历史记录。

    Args:
        question: 查询问题
        answer: 答案文本(会截断到 200 字)
        confidence: 置信度
        mode: 查询模式(sync/stream)
    """
    now = time.time()
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    cutoff = now - _HISTORY_DEDUP_WINDOW

    # 移除去重窗口内的相同问题记录(保留旧记录)
    _query_history[:] = [
        e for e in _query_history
        if not (e.get("question") == question and e.get("_ts", 0) > cutoff)
    ]

    # 插入新记录到头部
    _query_history.insert(0, {
        "question": question,
        "answer": answer[:200] if answer else "",
        "confidence": confidence,
        "timestamp": now_str,
        "_ts": now,
        "mode": mode,
    })

    # 超出上限时移除最旧记录
    if len(_query_history) > _MAX_HISTORY:
        _query_history.pop()


# ==================== 错误处理装饰器 ====================

def handle_errors(operation: str):
    """统一的端点错误处理装饰器。

    捕获端点函数抛出的异常:
    - HTTPException 原样上抛(保留业务状态码)
    - 其他异常记录日志并转换为 500 错误

    Args:
        operation: 操作名称(用于日志与错误提示,如 "文件入库")
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except HTTPException:
                raise
            except Exception as e:
                _logger.error("%s失败: %s", operation, e, exc_info=True)
                raise HTTPException(status_code=500, detail=f"{operation}失败") from e
        return wrapper
    return decorator


# ==================== 认证初始化 ====================

_jwt_manager = None
_api_key_manager = None
_auth_enabled = os.environ.get("RAG_AUTH_ENABLED", "false").lower() in ("true", "1", "yes")


def _init_auth():
    """初始化认证模块。"""
    global _jwt_manager, _api_key_manager
    if not _auth_enabled:
        return
    try:
        from rag_pipeline.auth import JWTManager, APIKeyManager, create_auth_middleware
        _jwt_manager = JWTManager()
        _api_key_manager = APIKeyManager()
        create_auth_middleware(
            app,
            jwt_manager=_jwt_manager,
            api_key_manager=_api_key_manager,
            enabled=True,
        )
        _logger.info("认证模块已启用")
    except Exception as e:
        _logger.warning("认证模块初始化失败,认证未启用: %s", e)


def _require_perm(request: Request, permission: str) -> None:
    """权限检查，认证未启用时放行。"""
    if not _auth_enabled:
        return
    from rag_pipeline.auth.middleware import get_current_user
    from rag_pipeline.auth.models import RBAC_MATRIX
    user = get_current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="未认证")
    allowed = RBAC_MATRIX.get(user.role, set())
    if permission not in allowed:
        raise HTTPException(status_code=403, detail=f"权限不足：需要 '{permission}' 权限")


# ==================== 限流 ====================

def _check_rate_limit(client_ip: str) -> bool:
    """检查客户端是否超过速率限制。"""
    now = time.time()
    window_start = now - _RATE_LIMIT_WINDOW

    # 清理过期记录
    store = _rate_limit_store[client_ip]
    while store and store[0] < window_start:
        store.popleft()

    if len(store) >= _RATE_LIMIT_MAX_REQUESTS:
        return False

    store.append(now)

    # 定期清理已停止访问的 IP（每 1000 次调用清理一次）
    if len(_rate_limit_store) > 10000:
        stale_ips = [ip for ip, stamps in _rate_limit_store.items() if not stamps]
        for ip in stale_ips:
            del _rate_limit_store[ip]

    return True


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """限流中间件 + 全局异常处理。"""
    # 白名单路径不限流(含静态资源)
    whitelist = {"/", "/api/health", "/docs", "/openapi.json", "/redoc"}
    path = request.url.path
    if path in whitelist or path.startswith("/static/"):
        return await call_next(request)

    # 限流检查(优先读取 X-Forwarded-For 获取真实客户端 IP)
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        client_ip = forwarded.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": f"请求过于频繁,请 {_RATE_LIMIT_WINDOW} 秒后重试"},
            headers={"Retry-After": str(_RATE_LIMIT_WINDOW)},
        )

    # 全局异常捕获
    try:
        response = await call_next(request)
        return response
    except Exception as e:
        _logger.error("未处理的异常: %s", e, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "服务器内部错误"},
        )


# ==================== 流水线管理 ====================

async def get_pipeline() -> RAGPipeline:
    """获取或创建流水线实例(线程安全)。"""
    global _pipeline
    if _pipeline is None:
        async with _pipeline_lock:
            if _pipeline is None:
                setup_logging("INFO")
                _pipeline = RAGPipeline()
    return _pipeline


def reset_pipeline() -> None:
    """重置流水线。"""
    global _pipeline, _query_history
    _pipeline = None
    _query_history = []


# ==================== 请求/响应模型 ====================

class TextIngestRequest(BaseModel):
    text: str
    label: str = "web_input"


class QueryRequest(BaseModel):
    question: str
    evaluate: bool = False
    ground_truth: str = ""
    session_id: str = ""


class StreamQueryRequest(BaseModel):
    question: str
    session_id: str = ""


class ResetRequest(BaseModel):
    pass


class ConfigUpdateRequest(BaseModel):
    """配置更新请求,key 为扁平字段名(如 chunk_size, llm_mode)。"""
    updates: dict


class TokenRequest(BaseModel):
    """JWT 令牌请求。"""
    username: str
    password: str = ""
    role: str = "user"
    expires_hours: int = 24


class CreateApiKeyRequest(BaseModel):
    """API Key 创建请求。"""
    username: str
    role: str = "user"


# ==================== 健康检查 ====================

@app.get("/api/health")
async def health_check():
    """
    健康检查端点(供容器编排与负载均衡探针使用)。

    组件级健康状态写入响应体;非健康状态返回 503,让负载均衡摘除流量。
    该端点位于认证白名单中,无需认证即可访问。
    """
    try:
        from rag_pipeline.observability.health import get_health_checker
        checker = get_health_checker()
        report = checker.check_health()
        status = report.get("status", "healthy")
        # 非健康状态返回 503，让负载均衡摘除流量
        http_status = 200 if status == "healthy" else 503
        return JSONResponse(
            status_code=http_status,
            content={
                "status": status,
                "service": "rag-server",
                "version": "2.0.0",
                "health": report,
            },
        )
    except Exception as e:
        _logger.error("健康检查失败: %s", e, exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "rag-server",
                "error": "健康检查执行失败",
            },
        )


# ==================== 流水线状态 ====================

@app.get("/api/stats")
async def get_stats(request: Request):
    """获取流水线状态(含生产模块状态)。"""
    _require_perm(request, "view_config")
    p = await get_pipeline()
    return p.get_stats()


# ==================== 文档入库 ====================

_MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB

#: 文件类型 Magic Number 签名表(前 N 字节 → 文件类型)
_FILE_MAGIC_NUMBERS = {
    ".pdf":  [(b"%PDF", 0)],
    ".docx": [(b"PK\x03\x04", 0)],  # ZIP 容器(OOXML)
    ".docm": [(b"PK\x03\x04", 0)],
    ".html": [(b"<!DOCTYPE", 0), (b"<html", 0), (b"<HTML", 0)],
    ".md":   [],   # Markdown 纯文本,无固定 Magic Number
    ".txt":  [],   # 纯文本,无固定 Magic Number
}


def _validate_file_magic(filepath: str, ext: str) -> bool:
    """
    校验文件实际内容与扩展名是否匹配(Magic Number 校验)。

    防止攻击者将恶意文件重命名为合法扩展名绕过类型检查。

    Args:
        filepath: 文件路径
        ext: 文件扩展名(含点,如 .pdf)

    Returns:
        True 如果文件内容与扩展名匹配或该类型无 Magic Number

    Raises:
        HTTPException: 文件内容与扩展名不匹配时抛出 400 错误
    """
    signatures = _FILE_MAGIC_NUMBERS.get(ext, [])
    if not signatures:
        # 纯文本类型(.md/.txt)或未知类型不校验 Magic Number
        return True

    try:
        with open(filepath, "rb") as f:
            header = f.read(16)  # 读取前 16 字节足够覆盖所有签名
    except OSError:
        return True  # 读取失败时不阻断(已有其他校验)

    for magic_bytes, offset in signatures:
        if len(header) >= offset + len(magic_bytes):
            if header[offset:offset + len(magic_bytes)] == magic_bytes:
                return True

    raise HTTPException(
        status_code=400,
        detail=f"文件内容与扩展名 {ext} 不匹配(Magic Number 校验失败),请检查文件是否损坏或被篡改",
    )

@app.post("/api/ingest/file")
@handle_errors("文件入库")
async def ingest_file(file: UploadFile = File(...), request: Request = None):
    """上传文档文件并入库。"""
    _require_perm(request, "ingest")
    # 安全的文件名提取（仅取扩展名）
    original_name = file.filename or "upload"
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in _SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {ext}, 支持: {', '.join(sorted(_SUPPORTED_TYPES))}",
        )

    # 使用 UUID 生成安全的临时文件名，防止路径遍历
    import uuid
    safe_filename = f"rag_upload_{uuid.uuid4().hex}{ext}"
    tmp_path = os.path.join(tempfile.gettempdir(), safe_filename)
    try:
        # 分块读取，检查文件大小
        total_size = 0
        with open(tmp_path, "wb") as f:
            while True:
                chunk_data = await file.read(1024 * 1024)  # 1MB chunks
                if not chunk_data:
                    break
                total_size += len(chunk_data)
                if total_size > _MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件过大，最大支持 {_MAX_UPLOAD_SIZE // (1024*1024)}MB",
                    )
                f.write(chunk_data)

        _logger.info("开始入库文件: %s (大小=%d bytes)", original_name, total_size)

        # Magic Number 校验: 防止恶意文件伪装扩展名
        _validate_file_magic(tmp_path, ext)

        p = await get_pipeline()
        count = await p.async_ingest(tmp_path)

        _logger.info("文件入库成功: %s → %d 个切片", original_name, count)
        return {
            "success": True,
            "filename": original_name,
            "chunk_count": count,
            "total_chunks": p.chunk_count,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/ingest/text")
@handle_errors("文本入库")
async def ingest_text(req: TextIngestRequest, request: Request = None):
    """文本直接入库。"""
    _require_perm(request, "ingest")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="文本不能为空")

    p = await get_pipeline()
    count = await p.async_ingest_text(req.text, req.label)
    return {
        "success": True,
        "label": req.label,
        "chunk_count": count,
        "total_chunks": p.chunk_count,
    }


# ==================== 查询 ====================

@app.post("/api/query")
@handle_errors("查询处理")
async def query(req: QueryRequest, request: Request = None):
    """执行查询(同步返回完整结果)。"""
    _require_perm(request, "query")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    p = await get_pipeline()
    if not p.is_ready:
        raise HTTPException(status_code=400, detail="未入库文档,请先上传文档")

    result = await p.async_query(req.question, evaluate=req.evaluate,
                                    ground_truth=req.ground_truth,
                                    session_id=req.session_id)

    response_data = {
        "answer": result.answer,
        "confidence": result.confidence,
        "is_confident": result.metadata.get("is_confident", False),
        "citations": result.citations,
        "citation_list": result.metadata.get("citation_list", []),
        "confidence_dimensions": result.metadata.get("confidence_dimensions", {}),
        "model_name": result.model_name,
        "retrieved_items": [
            {
                "content": _smart_truncate(item.chunk.content, 300),
                "full_content": item.chunk.content,
                "score": round(item.score, 4),
                "source": item.chunk.metadata.get("source_path", item.source),
                "rank": item.rank,
                "chunk_id": item.chunk.chunk_id,
                "metadata": item.chunk.metadata,
            }
            for item in result.retrieved_items
        ],
        "metadata": {
            k: v for k, v in result.metadata.items()
            if k not in ("citation_list", "confidence_dimensions", "is_confident")
        },
    }

    # 记录历史(带去重: 5 分钟内相同问题只保留最新)
    # 注意: 数据库持久化已由 pipeline.query() 内部处理,
    # 此处仅记录内存历史作为 fallback(数据库不可用时仍可展示)
    _add_query_history(req.question, result.answer, result.confidence)

    return response_data


@app.post("/api/query/stream")
async def query_stream(req: StreamQueryRequest, request: Request):
    """
    SSE 流式查询:逐 token 推送答案。

    返回 Server-Sent Events 流:
    - event: retrieval  data: {"count": N, "items": [...]}
    - event: text       data: {"content": "片段"}
    - event: meta       data: {"citations": [...], "confidence": 0.9}
    - event: done       data: {}
    - event: error      data: {"message": "..."}
    """
    _require_perm(request, "query")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    p = await get_pipeline()
    if not p.is_ready:
        raise HTTPException(status_code=400, detail="未入库文档,请先上传文档")

    async def event_generator(request: Request):
        """SSE 事件生成器。"""
        try:
            import threading

            # 使用 asyncio.Queue 实现高效跨线程通信
            # 替代原先的 queue.Queue + asyncio.to_thread 短轮询(0.1s)方案
            # 数据就绪时立即返回(零延迟),减少 CPU 唤醒开销
            loop = asyncio.get_running_loop()
            aqueue: asyncio.Queue = asyncio.Queue()
            sentinel = object()
            stop_event = threading.Event()

            # 收集完整答案和元数据用于历史记录
            full_answer_parts: list = []
            stream_confidence: float = 0.0

            def run_stream():
                try:
                    for event_type, payload in p.query_stream(req.question, session_id=req.session_id):
                        if stop_event.is_set():
                            break
                        loop.call_soon_threadsafe(aqueue.put_nowait, (event_type, payload))
                except Exception as e:
                    _logger.error("流式查询处理失败: %s", e, exc_info=True)
                    loop.call_soon_threadsafe(
                        aqueue.put_nowait,
                        ("error", {"message": "查询处理失败，请稍后重试"}),
                    )
                finally:
                    loop.call_soon_threadsafe(aqueue.put_nowait, sentinel)

            thread = threading.Thread(target=run_stream, daemon=True)
            thread.start()

            while True:
                try:
                    # 高效等待:数据就绪时立即返回(零延迟),
                    # 最多等 1 秒后检查客户端断连状态
                    item = await asyncio.wait_for(aqueue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    # 超时:检查客户端是否断开连接
                    if await request.is_disconnected():
                        _logger.info("客户端断开连接,停止流式生成")
                        stop_event.set()
                        break
                    # 线程已结束且队列空,退出循环
                    if not thread.is_alive() and aqueue.empty():
                        break
                    continue

                if item is sentinel:
                    break

                event_type, payload = item

                # 收集答案文本和置信度
                if event_type == "text":
                    content = payload.get("content", "")
                    if content:
                        full_answer_parts.append(content)
                elif event_type == "meta":
                    stream_confidence = payload.get("confidence", 0.0)

                yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 等待线程结束(最多 2 秒),避免线程泄漏
            thread.join(timeout=2.0)

            # 记录流式查询历史(带去重: 5 分钟内相同问题只保留最新)
            # 注意: 数据库持久化已由 pipeline.query_stream() 内部处理,
            # 此处仅记录内存历史作为 fallback(数据库不可用时仍可展示)
            full_answer = "".join(full_answer_parts)

            _add_query_history(
                req.question, full_answer, stream_confidence, mode="stream",
            )

        except Exception as e:
            _logger.error("流式查询生成器异常: %s", e, exc_info=True)
            yield f"event: error\ndata: {json.dumps({'message': '查询处理失败，请稍后重试'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ==================== 配置管理 ====================

@app.get("/api/config")
async def get_config():
    """获取当前配置(脱敏)。"""
    settings = get_settings()
    data = settings.to_dict()
    # 脱敏:隐藏 API Key 等敏感字段(使用模块级 _SENSITIVE_KEYS)
    for key in _SENSITIVE_KEYS:
        if key in data and data[key]:
            val = str(data[key])
            data[key] = val[:4] + "****" + val[-4:] if len(val) > 8 else "****"
    return data


_SENSITIVE_KEYS = {"llm_api_key", "embedding_api_key"}

_CONFIG_FIELD_SECTIONS = {
    # paths 相关字段不允许通过 API 修改（安全考虑）
    # "data_dir": "paths", "output_dir": "paths", "log_dir": "paths", "index_dir": "paths",
    "chunk_strategy": "preprocessing", "chunk_size": "preprocessing",
    "chunk_overlap": "preprocessing", "min_chunk_size": "preprocessing",
    "semantic_threshold": "preprocessing", "semantic_batch_size": "preprocessing",
    "extract_tables": "preprocessing", "extract_headings": "preprocessing",
    "bm25_top_k": "retrieval", "vector_top_k": "retrieval", "rrf_k": "retrieval",
    "embedding_model": "retrieval", "embedding_dim": "retrieval",
    "embedding_mode": "retrieval", "embedding_api_base": "retrieval",
    "use_faiss": "retrieval",
    "rerank_top_k": "reranking", "rerank_model": "reranking", "rerank_mode": "reranking", "noise_threshold": "reranking",
    "llm_mode": "generation", "llm_api_base": "generation", "llm_model": "generation",
    "llm_max_tokens": "generation", "llm_temperature": "generation",
    "confidence_threshold": "generation", "max_context_chunks": "generation",
    "eval_sample_size": "evaluation",
    "log_level": "logging", "log_format": "logging", "log_to_file": "logging",
    "log_json": "logging",
    "batch_size": "performance", "request_timeout": "performance",
    "enable_cache": "runtime", "debug_mode": "runtime",
    "cache_ttl_response": "cache", "cache_ttl_embedding": "cache",
    "cache_ttl_retrieval": "cache",
}


@app.put("/api/config")
@handle_errors("配置更新")
async def update_config(req: ConfigUpdateRequest, request: Request):
    """更新配置并写回 YAML 文件。"""
    _require_perm(request, "config")
    if not req.updates:
        raise HTTPException(status_code=400, detail="更新内容不能为空")

    config_path = _DEFAULT_CONFIG_PATH

    with open(config_path, "r", encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f) or {}

    updated_keys = []
    ignored_keys = []
    for key, value in req.updates.items():
        section = _CONFIG_FIELD_SECTIONS.get(key)
        if section is None:
            ignored_keys.append(key)
            continue

        if section not in yaml_data:
            yaml_data[section] = {}

        if isinstance(value, (list, tuple)):
            value = list(value)

        yaml_data[section][key] = value
        updated_keys.append(key)

    # 先写入临时文件
    tmp_config = config_path + ".tmp"
    with open(tmp_config, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, allow_unicode=True, default_flow_style=False,
                  sort_keys=False)

    # 备份原配置，校验失败时恢复
    backup_path = config_path + ".bak"
    shutil.copy2(config_path, backup_path)
    try:
        shutil.move(tmp_config, config_path)
        reset_settings()
        new_settings = get_settings()  # 校验
        reset_pipeline()
        # 校验成功，删除备份
        os.remove(backup_path)
    except Exception as e:
        # 校验失败，恢复原配置
        shutil.move(backup_path, config_path)
        reset_settings()
        raise HTTPException(
            status_code=422,
            detail=f"配置校验失败: {str(e)}。原配置已恢复。"
        )

    return {
        "success": True,
        "updated_keys": updated_keys,
        "ignored_keys": ignored_keys,
        "config": {k: ("****" if k in _SENSITIVE_KEYS and v else v) for k, v in new_settings.to_dict().items()},
    }


# ==================== 切片与历史 ====================

@app.get("/api/chunks")
async def get_chunks(request: Request, limit: int = Query(default=50, ge=1, le=500)):
    """获取已入库的切片列表。"""
    _require_perm(request, "view_config")
    p = await get_pipeline()
    if not p.is_ready:
        return {"chunks": [], "total": 0}

    chunks = []
    for chunk in p.get_chunks_list(limit):
        chunks.append({
            "chunk_id": chunk.chunk_id,
            "content": _smart_truncate(chunk.content, 500),
            "full_content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "structure_type": chunk.structure_type,
            "metadata": chunk.metadata,
            "has_embedding": chunk.embedding is not None,
        })

    return {"chunks": chunks, "total": p.chunk_count}


@app.get("/api/chunks/grouped")
async def get_chunks_grouped(request: Request):
    """
    按文档来源分组获取切片。

    返回结构:
    {
        "documents": [
            {
                "source": "文件路径",
                "filename": "文件名",
                "chunk_count": N,
                "chunks": [{ chunk_id, content, chunk_index, ... }]
            },
            ...
        ],
        "total_chunks": M,
        "total_documents": D
    }
    """
    _require_perm(request, "view_config")
    p = await get_pipeline()
    if not p.is_ready:
        return {"documents": [], "total_chunks": 0, "total_documents": 0}

    groups = p.get_chunks_grouped()
    documents = []

    for source, chunks in groups.items():
        # 从路径中提取文件名
        filename = os.path.basename(source) if source else "unknown"
        # 从第一个切片的 metadata 中获取文件类型
        file_type = chunks[0].metadata.get("file_type", "") if chunks else ""

        documents.append({
            "source": source,
            "filename": filename,
            "file_type": file_type,
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "content": _smart_truncate(c.content, 500),
                    "full_content": c.content,
                    "chunk_index": c.chunk_index,
                    "token_count": c.token_count,
                    "structure_type": c.structure_type,
                    "metadata": c.metadata,
                    "has_embedding": c.embedding is not None,
                }
                for c in chunks
            ],
        })

    return {
        "documents": documents,
        "total_chunks": p.chunk_count,
        "total_documents": len(documents),
    }


@app.post("/api/chunks/clear")
async def clear_chunks(source: str = "", request: Request = None):
    """
    清除已入库切片(不重置流水线实例)。

    - 不传 source:清除所有切片(用于修改配置后重新入库)
    - 传 source:仅清除指定文档的切片(保留其他文档)

    用于修改配置后重新入库文档的场景:
    清除旧切片 → 重新上传文档 → 使用新配置切片。

    Args:
        source: 文档来源路径,为空时清除所有切片
    """
    _require_perm(request, "reset")
    p = await get_pipeline()

    if source:
        # 按文档清除
        cleared = p.clear_document_chunks(source)
        return {
            "success": True,
            "cleared_count": cleared,
            "source": source,
            "remaining": p.chunk_count,
            "message": f"已清除文档 {os.path.basename(source)} 的 {cleared} 个切片"
                       f"(剩余 {p.chunk_count} 个)",
        }
    else:
        # 清除全部
        cleared = p.clear_chunks()
        return {
            "success": True,
            "cleared_count": cleared,
            "message": f"已清除 {cleared} 个切片,可以重新上传文档",
        }


async def _clear_history_internal(operation: str) -> dict:
    """清空查询历史的公共逻辑(内存 + 数据库)。

    Args:
        operation: 操作名称,用于拼接返回提示(如 "对话记录" / "查询历史")

    Returns:
        包含 success / message / cleared_count 的响应字典
    """
    global _query_history
    cleared = len(_query_history)
    _query_history = []

    # 同时清除数据库中的查询历史 - 使用公开接口
    p = await get_pipeline()
    db_cleared = p.clear_db_query_history()
    cleared = max(cleared, db_cleared)

    return {"success": True, "message": f"{operation}已清空", "cleared_count": cleared}


@app.post("/api/reset")
async def reset(request: Request):
    """清空对话记录(不清除已入库切片)。"""
    _require_perm(request, "reset")
    return await _clear_history_internal("对话记录")


@app.get("/api/history")
async def get_history(request: Request):
    """
    获取查询历史。

    优先从数据库读取持久化历史(跨会话保留),
    数据库不可用时回退到内存历史。
    """
    _require_perm(request, "view_history")
    p = await get_pipeline()

    # 尝试从数据库读取 - 使用公开接口
    db_history = p.get_db_query_history(limit=_MAX_HISTORY)
    if db_history:
        # 转换为前端期望的格式
        history = [
            {
                "question": item.get("question", ""),
                "answer": item.get("answer", "")[:200],
                "confidence": item.get("confidence", 0),
                "timestamp": item.get("created_at", ""),
            }
            for item in db_history
        ]
        return {"history": history}

    # 回退到内存历史
    return {"history": _query_history}


@app.post("/api/history/clear")
async def clear_history(request: Request):
    """清空查询历史。"""
    _require_perm(request, "reset")
    return await _clear_history_internal("查询历史")


# ==================== 可观测性端点 ====================

@app.get("/api/metrics")
async def get_metrics():
    """Prometheus 格式指标端点。"""
    p = await get_pipeline()
    metrics_text = p.get_metrics_text()
    return PlainTextResponse(
        content=metrics_text,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/api/traces")
@handle_errors("获取追踪记录")
async def get_traces(limit: int = Query(default=50, ge=1, le=500)):
    """获取最近的链路追踪记录。"""
    p = await get_pipeline()
    if not p.has_tracing:
        return {"traces": [], "enabled": False}

    traces = p.get_traces(limit=limit)
    return {"traces": traces, "enabled": True, "count": len(traces)}


# ==================== 缓存管理 ====================

@app.get("/api/cache/stats")
async def get_cache_stats():
    """获取多级缓存统计信息。"""
    p = await get_pipeline()
    return p.get_cache_stats()


@app.post("/api/cache/clear")
async def clear_cache(request: Request):
    """清空所有缓存。"""
    _require_perm(request, "reset")
    p = await get_pipeline()
    p.clear_cache()
    return {"success": True, "message": "所有缓存已清空"}


# ==================== 认证端点 ====================

@app.post("/api/auth/token")
@handle_errors("令牌生成")
async def create_token(req: TokenRequest):
    """
    生成 JWT 令牌。

    仅在认证启用时可用。需要提供管理员密码(RAG_ADMIN_PASSWORD)进行验证。
    """
    if not _jwt_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用,设置 RAG_AUTH_ENABLED=true 后可用",
        )

    # 密码验证
    _admin_password = os.environ.get("RAG_ADMIN_PASSWORD", "")
    if not _admin_password:
        raise HTTPException(
            status_code=503,
            detail="未配置管理员密码(RAG_ADMIN_PASSWORD)，令牌签发功能不可用",
        )
    if not hmac.compare_digest(req.password, _admin_password):
        # 审计日志: 认证失败
        try:
            from rag_pipeline.observability import get_audit_logger, AuditEventType
            get_audit_logger().log(
                event_type=AuditEventType.AUTH_TOKEN_FAILED,
                actor=req.username,
                action="令牌签发失败(密码错误)",
                result="failure",
            )
        except Exception:
            pass
        raise HTTPException(status_code=401, detail="密码错误")

    # 密码验证通过后，限制角色不能超过 user（防止自选 admin）
    # 首次配置时可通过环境变量 RAG_INITIAL_ADMIN_ROLE=admin 允许创建 admin
    allowed_role = req.role if os.environ.get("RAG_ALLOW_ADMIN_ROLE", "false").lower() in ("true", "1", "yes") else "user"

    token = _jwt_manager.create_access_token(
        user_id=req.username,
        username=req.username,
        role=allowed_role,
        expires_hours=req.expires_hours,
    )

    # 审计日志: 令牌签发成功
    try:
        from rag_pipeline.observability import get_audit_logger, AuditEventType
        get_audit_logger().log(
            event_type=AuditEventType.AUTH_TOKEN_ISSUED,
            actor=req.username,
            action="签发 JWT 令牌",
            detail={"role": allowed_role, "expires_hours": req.expires_hours},
        )
    except Exception:
        pass

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": req.expires_hours * 3600,
        "role": allowed_role,
    }


@app.get("/api/auth/keys")
@handle_errors("获取 API Key 列表")
async def list_api_keys(request: Request):
    """列出所有 API Key(脱敏)。"""
    _require_perm(request, "config")
    if not _api_key_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用",
        )

    keys = _api_key_manager.list_keys()
    # list_keys() 已脱敏,直接返回
    return {"keys": keys}


@app.post("/api/auth/keys")
@handle_errors("创建 API Key")
async def create_api_key(req: CreateApiKeyRequest, request: Request):
    """创建新的 API Key。"""
    _require_perm(request, "config")
    if not _api_key_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用",
        )

    key = _api_key_manager.create_key(username=req.username, role=req.role)

    # 审计日志
    try:
        from rag_pipeline.observability import get_audit_logger, AuditEventType
        get_audit_logger().log(
            event_type=AuditEventType.AUTH_APIKEY_CREATED,
            actor=req.username,
            action="创建 API Key",
            detail={"role": req.role},
        )
    except Exception:
        pass

    return {
        "success": True,
        "api_key": key,
        "username": req.username,
        "role": req.role,
        "message": "请妥善保存,此密钥仅显示一次",
    }


# ==================== API 版本信息(架构演进) ====================

_API_VERSION = "v1"
_API_VERSIONS = ["v1"]


@app.get("/api/version")
async def api_version():
    """API 版本信息(供客户端协商)。"""
    return {
        "current": _API_VERSION,
        "supported": _API_VERSIONS,
        "service": "rag-server",
        "server_version": "2.1.0",
    }


# ==================== 会话管理(架构演进: 多轮对话) ====================

@app.post("/api/session")
@handle_errors("创建会话")
async def create_session():
    """创建新的对话会话,返回 session_id。"""
    p = await get_pipeline()
    session_id = p.conversation_manager.create_session()
    return {"session_id": session_id, "created": True}


@app.get("/api/session/{session_id}")
@handle_errors("获取会话历史")
async def get_session_history(session_id: str, limit: int = 0):
    """获取指定会话的对话历史。"""
    p = await get_pipeline()
    history = p.conversation_manager.get_history(session_id, limit=limit)
    return {"session_id": session_id, "turns": history, "count": len(history)}


@app.delete("/api/session/{session_id}")
@handle_errors("关闭会话")
async def close_session(session_id: str):
    """关闭并清除会话。"""
    p = await get_pipeline()
    cleared = p.conversation_manager.close_session(session_id)
    return {"session_id": session_id, "cleared_turns": cleared, "closed": True}


@app.get("/api/session/{session_id}/stats")
@handle_errors("会话统计")
async def session_stats(session_id: str):
    """获取会话统计信息。"""
    p = await get_pipeline()
    count = p.conversation_manager.get_turn_count(session_id)
    return {"session_id": session_id, "turn_count": count}


# ==================== 数据导出(架构演进) ====================

@app.get("/api/export/history")
@handle_errors("导出查询历史")
async def export_history(format: str = "json", limit: int = 100):
    """
    导出查询历史。

    Args:
        format: 导出格式(json / csv)
        limit: 导出记录上限
    """
    p = await get_pipeline()

    # 优先从数据库获取
    history = []
    if p.has_db_manager:
        history = p.get_db_query_history(limit=limit)

    # 数据库不可用时从内存历史获取
    if not history:
        history = [
            {
                "question": e.get("question", ""),
                "answer": e.get("answer", ""),
                "confidence": e.get("confidence", 0),
                "timestamp": e.get("timestamp", ""),
                "mode": e.get("mode", ""),
            }
            for e in _query_history[:limit]
        ]

    if format.lower() == "csv":
        import csv
        import io
        output = io.StringIO()
        if history:
            writer = csv.DictWriter(
                output,
                fieldnames=["question", "answer", "confidence", "timestamp", "mode"],
            )
            writer.writeheader()
            for row in history:
                writer.writerow({
                    "question": row.get("question", ""),
                    "answer": row.get("answer", ""),
                    "confidence": row.get("confidence", 0),
                    "timestamp": row.get("timestamp", ""),
                    "mode": row.get("mode", ""),
                })
        return PlainTextResponse(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=query_history.csv"},
        )

    return {"format": "json", "count": len(history), "data": history}


@app.get("/api/export/chunks")
@handle_errors("导出切片数据")
async def export_chunks(format: str = "json", limit: int = 0):
    """
    导出已入库的切片数据。

    Args:
        format: 导出格式(json / csv)
        limit: 导出切片上限(0 表示全部)
    """
    p = await get_pipeline()
    chunks = p.get_chunks_list(limit=limit if limit > 0 else 999999)

    chunk_data = [
        {
            "chunk_id": c.chunk_id,
            "chunk_index": c.chunk_index,
            "content": c.content,
            "token_count": c.token_count,
            "structure_type": c.structure_type,
            "source_path": c.metadata.get("source_path", ""),
        }
        for c in chunks
    ]

    if format.lower() == "csv":
        import csv
        import io
        output = io.StringIO()
        if chunk_data:
            writer = csv.DictWriter(
                output,
                fieldnames=["chunk_id", "chunk_index", "content", "token_count",
                            "structure_type", "source_path"],
            )
            writer.writeheader()
            writer.writerows(chunk_data)
        return PlainTextResponse(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=chunks.csv"},
        )

    return {"format": "json", "count": len(chunk_data), "data": chunk_data}


@app.get("/api/export/session/{session_id}")
@handle_errors("导出会话数据")
async def export_session(session_id: str):
    """导出指定会话的完整对话数据为 JSON。"""
    p = await get_pipeline()
    data = p.conversation_manager.export_session(session_id)
    if data is None:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")
    return data


# ==================== 审计日志查询(架构演进) ====================

@app.get("/api/audit/logs")
@handle_errors("查询审计日志")
async def get_audit_logs(
    event_type: str = "",
    actor: str = "",
    result: str = "",
    limit: int = 50,
    request: Request = None,
):
    """
    查询审计日志(需要 admin 权限)。

    Args:
        event_type: 事件类型过滤
        actor: 操作者过滤
        result: 结果过滤
        limit: 返回数量上限
    """
    _require_perm(request, "config")
    try:
        from rag_pipeline.observability import get_audit_logger
        audit = get_audit_logger()
        records = audit.query(
            event_type=event_type,
            actor=actor,
            result=result,
            limit=limit,
        )
        return {"count": len(records), "records": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"审计日志查询失败: {e}")


@app.get("/api/audit/stats")
@handle_errors("审计日志统计")
async def get_audit_stats(request: Request = None):
    """获取审计日志统计信息(需要 admin 权限)。"""
    _require_perm(request, "config")
    try:
        from rag_pipeline.observability import get_audit_logger
        audit = get_audit_logger()
        return audit.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"审计统计查询失败: {e}")


# ==================== 前端静态文件 ====================

_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面。"""
    index_path = os.path.join(_static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>前端文件未找到,请检查 web/static/index.html</h1>"

# ==================== 启动 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
