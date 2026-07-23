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
    GET  /api/stats          - 流水线状态
    POST /api/ingest/file    - 上传文档入库
    POST /api/ingest/text    - 文本入库
    POST /api/query          - 查询问答
    POST /api/query/stream   - SSE 流式查询
    GET  /api/config         - 当前配置
    PUT  /api/config         - 更新配置
    GET  /api/chunks         - 已入库切片列表
    GET  /api/chunks/grouped - 按文档分组获取切片
    POST /api/chunks/clear   - 清除所有切片(保留流水线实例)
    POST /api/reset          - 重置流水线
    GET  /api/history        - 查询历史
    GET  /api/metrics        - Prometheus 指标
    GET  /api/traces         - 链路追踪
    GET  /api/cache/stats    - 缓存统计
    POST /api/cache/clear    - 清空缓存
    POST /api/auth/token     - 生成 JWT 令牌
    GET  /api/auth/keys      - 列出 API Keys
    POST /api/auth/keys      - 创建 API Key
"""

import os
import sys
import json
import time
import asyncio
import tempfile
from collections import defaultdict, deque
from typing import Optional

# 确保项目根目录在路径中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import (
    HTMLResponse, JSONResponse, StreamingResponse, PlainTextResponse,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import yaml

from rag_pipeline.config import get_settings, setup_logging, reset_settings, get_logger
from rag_pipeline.pipeline import RAGPipeline
from rag_pipeline.config.settings import _DEFAULT_CONFIG_PATH

# ==================== 初始化 ====================

app = FastAPI(
    title="RAG 智能问答系统",
    version="2.0.0",
    description="生产级 RAG 智能问答系统 API",
)

# CORS 中间件(生产环境应限制 allow_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境替换为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局流水线实例
_pipeline: Optional[RAGPipeline] = None
_pipeline_lock = asyncio.Lock()
_query_history: list = []
_MAX_HISTORY = 50

# 支持的文件类型
_SUPPORTED_TYPES = {".pdf", ".docx", ".docm", ".md", ".txt", ".html"}

# 限流配置
_RATE_LIMIT_WINDOW = 60  # 窗口大小(秒)
_RATE_LIMIT_MAX_REQUESTS = 60  # 每窗口最大请求数
_rate_limit_store: dict = defaultdict(deque)  # client_ip -> deque[timestamps]

# 日志
_logger = get_logger("web.app")


# ==================== 认证初始化 ====================

_jwt_manager = None
_api_key_manager = None
_auth_enabled = os.environ.get("RAG_AUTH_ENABLED", "").lower() in ("true", "1", "yes")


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
    return True


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """限流中间件 + 全局异常处理。"""
    # 白名单路径不限流
    whitelist = {"/", "/api/health", "/docs", "/openapi.json", "/redoc"}
    if request.url.path in whitelist:
        return await call_next(request)

    # 限流检查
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
            content={"detail": "服务器内部错误", "error": str(e)},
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


class StreamQueryRequest(BaseModel):
    question: str


class ResetRequest(BaseModel):
    pass


class ConfigUpdateRequest(BaseModel):
    """配置更新请求,key 为扁平字段名(如 chunk_size, llm_mode)。"""
    updates: dict


class TokenRequest(BaseModel):
    """JWT 令牌请求。"""
    username: str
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

    始终返回 HTTP 200 表示服务存活,组件级健康状态写入响应体。
    该端点位于认证白名单中,无需认证即可访问。
    """
    try:
        from rag_pipeline.observability.health import get_health_checker
        checker = get_health_checker()
        report = checker.check_health()
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": "rag-server",
                "version": "2.0.0",
                "health": report,
            },
        )
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": "rag-server",
                "error": str(e),
            },
        )


# ==================== 流水线状态 ====================

@app.get("/api/stats")
async def get_stats():
    """获取流水线状态(含生产模块状态)。"""
    p = await get_pipeline()
    return p.get_stats()


# ==================== 文档入库 ====================

@app.post("/api/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """上传文档文件并入库。"""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in _SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {ext}, 支持: {', '.join(sorted(_SUPPORTED_TYPES))}",
        )

    tmp_path = os.path.join(tempfile.gettempdir(), f"rag_upload_{file.filename}")
    try:
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        _logger.info("开始入库文件: %s (大小=%d bytes)", file.filename, len(content))
        p = await get_pipeline()
        count = await p.async_ingest(tmp_path)

        _logger.info("文件入库成功: %s → %d 个切片", file.filename, count)
        return {
            "success": True,
            "filename": file.filename,
            "chunk_count": count,
            "total_chunks": p.chunk_count,
        }
    except Exception as e:
        import traceback
        _logger.error("文件入库失败: %s\n%s", file.filename, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/ingest/text")
async def ingest_text(req: TextIngestRequest):
    """文本直接入库。"""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="文本不能为空")

    try:
        p = await get_pipeline()
        count = await p.async_ingest_text(req.text, req.label)
        return {
            "success": True,
            "label": req.label,
            "chunk_count": count,
            "total_chunks": p.chunk_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 查询 ====================

@app.post("/api/query")
async def query(req: QueryRequest):
    """执行查询(同步返回完整结果)。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    p = await get_pipeline()
    if not p.is_ready:
        raise HTTPException(status_code=400, detail="未入库文档,请先上传文档")

    try:
        result = await p.async_query(req.question, evaluate=req.evaluate,
                                        ground_truth=req.ground_truth)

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
                    "content": item.chunk.content[:300],
                    "score": round(item.score, 4),
                    "source": item.source,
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

        # 记录历史
        _query_history.insert(0, {
            "question": req.question,
            "answer": result.answer[:200],
            "confidence": result.confidence,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        if len(_query_history) > _MAX_HISTORY:
            _query_history.pop()

        return response_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query/stream")
async def query_stream(req: StreamQueryRequest):
    """
    SSE 流式查询:逐 token 推送答案。

    返回 Server-Sent Events 流:
    - event: retrieval  data: {"count": N, "items": [...]}
    - event: text       data: {"content": "片段"}
    - event: meta       data: {"citations": [...], "confidence": 0.9}
    - event: done       data: {}
    - event: error      data: {"message": "..."}
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    p = await get_pipeline()
    if not p.is_ready:
        raise HTTPException(status_code=400, detail="未入库文档,请先上传文档")

    async def event_generator():
        """SSE 事件生成器。"""
        try:
            import queue
            import threading

            q: queue.Queue = queue.Queue()
            sentinel = object()

            def run_stream():
                try:
                    for event_type, payload in p.query_stream(req.question):
                        q.put((event_type, payload))
                except Exception as e:
                    q.put(("error", {"message": str(e)}))
                finally:
                    q.put(sentinel)

            thread = threading.Thread(target=run_stream, daemon=True)
            thread.start()

            while True:
                try:
                    # 短轮询:每 0.1 秒检查一次队列,避免长时间阻塞
                    item = await asyncio.to_thread(q.get, True, 0.1)
                except Exception:
                    # 队列为空且线程仍在运行,继续等待
                    if not thread.is_alive():
                        # 线程已结束,检查是否有遗留数据
                        try:
                            item = await asyncio.to_thread(q.get_nowait)
                        except Exception:
                            break
                    else:
                        continue

                if item is sentinel:
                    break

                event_type, payload = item
                yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 记录流式查询历史
            _query_history.insert(0, {
                "question": req.question,
                "answer": "(流式查询)",
                "confidence": 0,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "stream",
            })
            if len(_query_history) > _MAX_HISTORY:
                _query_history.pop()

        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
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
    # 脱敏:隐藏 API Key 等敏感字段
    _SENSITIVE_KEYS = {"llm_api_key", "embedding_api_key"}
    for key in _SENSITIVE_KEYS:
        if key in data and data[key]:
            val = str(data[key])
            data[key] = val[:4] + "****" + val[-4:] if len(val) > 8 else "****"
    return data


_SENSITIVE_KEYS = {"llm_api_key", "embedding_api_key"}

_CONFIG_FIELD_SECTIONS = {
    "data_dir": "paths", "output_dir": "paths", "log_dir": "paths", "index_dir": "paths",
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
    "batch_size": "performance", "request_timeout": "performance",
    "enable_cache": "runtime", "debug_mode": "runtime",
    "cache_ttl_response": "cache", "cache_ttl_embedding": "cache",
    "cache_ttl_retrieval": "cache",
}


@app.put("/api/config")
async def update_config(req: ConfigUpdateRequest):
    """更新配置并写回 YAML 文件。"""
    if not req.updates:
        raise HTTPException(status_code=400, detail="更新内容不能为空")

    config_path = _DEFAULT_CONFIG_PATH

    try:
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

        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, allow_unicode=True, default_flow_style=False,
                      sort_keys=False)

        reset_settings()
        reset_pipeline()

        try:
            new_settings = get_settings()
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"配置校验失败: {str(e)}。YAML 已写入,请手动检查 config.yaml"
            )

        return {
            "success": True,
            "updated_keys": updated_keys,
            "ignored_keys": ignored_keys,
            "config": {k: ("****" if k in _SENSITIVE_KEYS and v else v) for k, v in new_settings.to_dict().items()},
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"配置更新失败: {str(e)}")


# ==================== 切片与历史 ====================

@app.get("/api/chunks")
async def get_chunks(limit: int = 50):
    """获取已入库的切片列表。"""
    p = await get_pipeline()
    if not p.is_ready:
        return {"chunks": [], "total": 0}

    chunks = []
    for chunk in p.get_chunks_list(limit):
        chunks.append({
            "chunk_id": chunk.chunk_id,
            "content": chunk.content[:500],
            "full_content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "structure_type": chunk.structure_type,
            "metadata": chunk.metadata,
            "has_embedding": chunk.embedding is not None,
        })

    return {"chunks": chunks, "total": p.chunk_count}


@app.get("/api/chunks/grouped")
async def get_chunks_grouped():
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
                    "content": c.content[:500],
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
async def clear_chunks(source: str = ""):
    """
    清除已入库切片(不重置流水线实例)。

    - 不传 source:清除所有切片(用于修改配置后重新入库)
    - 传 source:仅清除指定文档的切片(保留其他文档)

    用于修改配置后重新入库文档的场景:
    清除旧切片 → 重新上传文档 → 使用新配置切片。

    Args:
        source: 文档来源路径,为空时清除所有切片
    """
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


@app.post("/api/reset")
async def reset():
    """重置流水线(清空已入库文档)。"""
    reset_pipeline()
    return {"success": True, "message": "流水线已重置"}


@app.get("/api/history")
async def get_history():
    """获取查询历史。"""
    return {"history": _query_history}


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
async def get_traces(limit: int = 50):
    """获取最近的链路追踪记录。"""
    p = await get_pipeline()
    if not p.has_tracing:
        return {"traces": [], "enabled": False}

    try:
        traces = p.get_traces(limit=limit)
        return {"traces": traces, "enabled": True, "count": len(traces)}
    except Exception as e:
        return {"traces": [], "enabled": True, "error": str(e)}


# ==================== 缓存管理 ====================

@app.get("/api/cache/stats")
async def get_cache_stats():
    """获取多级缓存统计信息。"""
    p = await get_pipeline()
    return p.get_cache_stats()


@app.post("/api/cache/clear")
async def clear_cache():
    """清空所有缓存。"""
    p = await get_pipeline()
    p.clear_cache()
    return {"success": True, "message": "所有缓存已清空"}


# ==================== 认证端点 ====================

@app.post("/api/auth/token")
async def create_token(req: TokenRequest):
    """
    生成 JWT 令牌。

    仅在认证启用时可用。生产环境应增加用户名/密码验证。
    """
    if not _jwt_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用,设置 RAG_AUTH_ENABLED=true 后可用",
        )

    try:
        token = _jwt_manager.create_access_token(
            user_id=req.username,
            username=req.username,
            role=req.role,
            expires_hours=req.expires_hours,
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": req.expires_hours * 3600,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"令牌生成失败: {str(e)}")


@app.get("/api/auth/keys")
async def list_api_keys():
    """列出所有 API Key(脱敏)。"""
    if not _api_key_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用",
        )

    try:
        keys = _api_key_manager.list_keys()
        # list_keys() 已脱敏,直接返回
        return {"keys": keys}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/auth/keys")
async def create_api_key(req: CreateApiKeyRequest):
    """创建新的 API Key。"""
    if not _api_key_manager:
        raise HTTPException(
            status_code=503,
            detail="认证未启用",
        )

    try:
        key = _api_key_manager.create_key(username=req.username, role=req.role)
        return {
            "success": True,
            "api_key": key,
            "username": req.username,
            "role": req.role,
            "message": "请妥善保存,此密钥仅显示一次",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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


# ==================== 启动事件 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时初始化。"""
    _logger.info("RAG Web API 启动中...")
    _init_auth()
    _logger.info("RAG Web API 启动完成 (认证=%s)", "启用" if _auth_enabled else "未启用")


# ==================== 启动 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
