# ============================================================
# RAG 智能问答系统 - 生产级 Dockerfile(多阶段构建)
# ============================================================
# 构建镜像:
#   docker build -t rag-server:latest .
# 运行容器:
#   docker run -p 8000:8000 rag-server:latest
# ------------------------------------------------------------

# ==================== 阶段 1: 构建器(安装依赖) ====================
FROM python:3.11-slim AS builder

# 构建期系统依赖: build-essential 编译 C 扩展(numpy/faiss 等)
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# 创建独立虚拟环境,便于阶段间整体复制
RUN python -m venv /opt/venv
# 使后续 RUN 指令默认使用虚拟环境的 pip/python
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# 先复制依赖清单,利用 Docker 层缓存(依赖变动少时跳过重装)
COPY requirements.txt .

# 升级 pip 并安装依赖(国内构建可加 -i 镜像源加速)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


# ==================== 阶段 2: 运行时(精简镜像) ====================
FROM python:3.11-slim AS runtime

# 运行时系统依赖: curl 用于 HEALTHCHECK, libgomp1 用于 numpy/faiss 运行
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 环境变量: Python 运行优化 + 虚拟环境路径
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

# 创建非特权用户运行应用(安全加固:避免容器以 root 运行)
RUN groupadd -r ragapp && useradd -r -g ragapp -d /app -s /sbin/nologin ragapp

# 从构建器复制已装好依赖的虚拟环境
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# 复制应用代码(遵循 .dockerignore 过滤无关文件)
COPY --chown=ragapp:ragapp rag_pipeline/ ./rag_pipeline/
COPY --chown=ragapp:ragapp web/ ./web/
COPY --chown=ragapp:ragapp configs/ ./configs/
COPY --chown=ragapp:ragapp main.py ./
COPY --chown=ragapp:ragapp pyproject.toml ./

# 创建数据/输出目录并赋权(卷挂载点)
RUN mkdir -p /app/data /app/output /app/logs \
    && chown -R ragapp:ragapp /app/data /app/output /app/logs

# 切换到非特权用户
USER ragapp

# 暴露 FastAPI 服务端口
EXPOSE 8000

# 健康检查: 探测 /api/health 端点
# --start-period 给予模型加载/初始化宽限时间
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# 启动 uvicorn 服务
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
