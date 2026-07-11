# -*- coding: utf-8 -*-
"""
RAG Web API 服务
================
为前端界面提供 RESTful API,封装 RAG 流水线的所有功能。

启动:
    python web/app.py
    或
    .venv\\Scripts\\uvicorn web.app:app --host 0.0.0.0 --port 8000 --reload

API 端点:
    GET  /api/stats        - 流水线状态
    POST /api/ingest/file  - 上传文档入库
    POST /api/ingest/text  - 文本入库
    POST /api/query        - 查询问答
    GET  /api/config        - 当前配置
    GET  /api/chunks        - 已入库切片列表
    POST /api/reset         - 重置流水线
    GET  /api/history       - 查询历史
"""

import os
import sys
import shutil
import tempfile
import traceback
from typing import Optional

# 确保项目根目录在路径中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from rag_pipeline.config import get_settings, setup_logging, reset_settings, get_logger
from rag_pipeline.pipeline import RAGPipeline

# ==================== 初始化 ====================

app = FastAPI(title="RAG 智能问答系统", version="1.0.0")

# 全局流水线实例
_pipeline: Optional[RAGPipeline] = None
_query_history: list = []
_MAX_HISTORY = 50

# 支持的文件类型
_SUPPORTED_TYPES = {".pdf", ".docx", ".md", ".txt", ".html"}


def get_pipeline() -> RAGPipeline:
    """获取或创建流水线实例。"""
    global _pipeline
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


class ResetRequest(BaseModel):
    pass


# ==================== API 端点 ====================

@app.get("/api/stats")
async def get_stats():
    """获取流水线状态。"""
    p = get_pipeline()
    return p.get_stats()


@app.post("/api/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """上传文档文件并入库。"""
    # 校验文件类型
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in _SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {ext}, 支持: {', '.join(sorted(_SUPPORTED_TYPES))}",
        )

    # 保存到临时文件
    tmp_path = os.path.join(tempfile.gettempdir(), f"rag_upload_{file.filename}")
    try:
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        p = get_pipeline()
        count = p.ingest(tmp_path)

        return {
            "success": True,
            "filename": file.filename,
            "chunk_count": count,
            "total_chunks": p.chunk_count,
        }
    except Exception as e:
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
        p = get_pipeline()
        count = p.ingest_text(req.text, req.label)
        return {
            "success": True,
            "label": req.label,
            "chunk_count": count,
            "total_chunks": p.chunk_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query")
async def query(req: QueryRequest):
    """执行查询。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    p = get_pipeline()
    if not p.is_ready:
        raise HTTPException(status_code=400, detail="未入库文档,请先上传文档")

    try:
        result = p.query(req.question, evaluate=req.evaluate, ground_truth=req.ground_truth)

        # 序列化结果
        response_data = {
            "answer": result.answer,
            "confidence": result.confidence,
            "is_confident": result.metadata.get("is_confident", False),
            "citations": result.citations,
            "citation_list": result.metadata.get("citation_list", []),
            "confidence_dimensions": result.metadata.get("confidence_dimensions", {}),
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
        })
        if len(_query_history) > _MAX_HISTORY:
            _query_history.pop()

        return response_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/config")
async def get_config():
    """获取当前配置(脱敏)。"""
    settings = get_settings()
    return settings.to_dict()


@app.get("/api/chunks")
async def get_chunks(limit: int = 50):
    """获取已入库的切片列表。"""
    p = get_pipeline()
    if not p.is_ready:
        return {"chunks": [], "total": 0}

    chunks = []
    for chunk in p._chunks[:limit]:
        chunks.append({
            "chunk_id": chunk.chunk_id,
            "content": chunk.content[:500],
            "full_content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "structure_type": chunk.structure_type,
            "metadata": chunk.metadata,
        })

    return {"chunks": chunks, "total": p.chunk_count}


@app.post("/api/reset")
async def reset():
    """重置流水线(清空已入库文档)。"""
    reset_pipeline()
    return {"success": True, "message": "流水线已重置"}


@app.get("/api/history")
async def get_history():
    """获取查询历史。"""
    return {"history": _query_history}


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
