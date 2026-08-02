# 工业级 RAG 智能问答系统

五级流水线架构的检索增强生成(RAG)系统，支持 Mock 模式零配置运行，可接入硅基流动等 OpenAI 兼容 API。

## 🌟 核心特性

- **五级流水线**: 预处理 → 召回 → 精排 → 生成 → 评估
- **双模式支持**: Mock 模式零配置运行，API 模式接入真实大模型
- **Embedding 双模式**: 本地 SentenceTransformer / 远程 API（无需下载模型）
- **精排三模式**: 本地 Cross-Encoder / 远程 API / Mock（关键词重叠降级）
- **混合检索**: BM25 稀疏检索 + 向量稠密检索 + RRF 融合排序
- **中文优化**: PDF 乱码清理、中文断行修复、DOC/DOCX/DOCM 全格式支持
- **置信度评估**: 多维度置信度判断，低置信答案自动标记
- **引用追踪**: 答案引用来源标注，可追溯至原始文档位置
- **Web 界面**: FastAPI 后端 + 前端页面，支持文件上传与问答

## 🏗️ 架构

```
文档输入 → 预处理层 → 召回层 → 精排层 → 生成层 → 评估体系
         解析+切片    BM25+向量   Cross-Encoder   LLM+引用    Ragas+消融
         结构提取     RRF融合     API/Mock降级    置信度判断
         元数据增强   双模式编码  噪声过滤
```

## 🚀 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

### 2. 系统自检

```bash
python main.py --selftest
```

### 3. 交互式问答(Mock 模式，零配置)

```bash
# 自动加载示例文档
python main.py

# 入库指定文档
python main.py --ingest data/sample_doc.md
```

### 4. 接入 API（硅基流动）

```bash
# 步骤1: 复制配置模板
cp configs/config.example.yaml configs/config.yaml

# 步骤2: 编辑 configs/config.yaml，修改生成层和召回层配置
# generation:
#   llm_mode: api
#   llm_api_base: "https://api.siliconflow.cn/v1"
#   llm_model: "Qwen/Qwen2.5-7B-Instruct"
# retrieval:
#   embedding_mode: api
#   embedding_api_base: "https://api.siliconflow.cn/v1"

# 步骤3: 设置 API Key 环境变量
# Windows PowerShell (临时):
$env:RAG_LLM_API_KEY = "sk-你的硅基流动密钥"
# Linux/Mac:
# export RAG_LLM_API_KEY="sk-你的硅基流动密钥"

# 步骤4: 启动问答
python main.py --ingest 你的文档.pdf
```

### 5. Web 界面

```bash
pip install fastapi uvicorn
python web/app.py
# 浏览器打开 http://127.0.0.1:8000
```

## ⚙️ 配置说明

配置优先级(从高到低):

1. **环境变量** — `RAG_LLM_API_KEY` / `RAG_LLM_MODE` / `RAG_EMBEDDING_MODE` 等
2. **YAML 配置文件** — `configs/config.yaml`，所有非敏感参数
3. **代码默认值** — 零配置 Mock 模式可运行

| 文件 | 用途 | 是否纳入 Git |
|------|------|:---:|
| `configs/config.yaml` | 主配置文件(含个人配置) | ❌ |
| `configs/config.example.yaml` | 示例配置(供参考) | ✅ |
| `configs/.env.example` | 环境变量模板 | ✅ |
| `.env` | 实际环境变量(含 API Key) | ❌ |

### 环境变量列表

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `RAG_LLM_API_KEY` | LLM/Embedding/Reranker API 密钥 | 空(API模式必需) |
| `RAG_LLM_API_BASE` | LLM API 地址 | `https://api.siliconflow.cn/v1` |
| `RAG_LLM_MODE` | LLM 模式 | `mock` |
| `RAG_EMBEDDING_MODE` | Embedding 模式(local/api/mock) | `local` |
| `RAG_EMBEDDING_API_BASE` | Embedding API 地址 | `https://api.siliconflow.cn/v1` |
| `RAG_RERANK_MODE` | 精排模式(cross-encoder/api/mock) | `mock` |
| `RAG_AUTH_ENABLED` | Web 认证开关 | `false` |

## 📁 项目结构

```
RAG_advance/
├── configs/                    # 配置文件
│   ├── config.example.yaml     # 示例配置(供参考,已纳入 Git)
│   └── .env.example            # 环境变量模板
├── data/                       # 输入文档目录
│   └── sample_doc.md           # 示例文档(已纳入 Git)
├── docs/                       # 项目文档
├── logs/                       # 运行日志(自动生成,不入 Git)
├── output/                     # 输出结果(自动生成,不入 Git)
├── rag_pipeline/               # 核心代码包
│   ├── config/                 # 配置加载器(settings/logging)
│   ├── core/                   # 数据模型/异常/工具函数
│   ├── preprocessing/          # 预处理层(文档解析/切片/结构提取/元数据增强)
│   ├── retrieval/              # 召回层(BM25/向量检索/RRF融合/Embedding编码器)
│   ├── reranking/              # 精排层(Cross-Encoder/噪声过滤)
│   ├── generation/             # 生成层(LLM/引用追踪/置信度判断)
│   ├── evaluation/             # 评估层(Ragas指标/消融实验)
│   └── pipeline/               # 流水线编排
├── tests/                      # 单元测试与集成测试
├── web/                        # Web 界面(FastAPI + 前端)
│   ├── app.py                  # 后端 API
│   └── static/                 # 前端静态文件
├── .gitignore
├── pyproject.toml              # 项目元数据
├── README.md
├── main.py                     # CLI 入口
└── requirements.txt
```

## 🔪 切片策略

| 策略 | 说明 |
|------|------|
| `recursive` | 递归分割，按分隔符层级切分，优先在段落边界断开(默认) |
| `sliding` | 滑动窗口，固定窗口+重叠 |
| `sentence` | 句子感知，以句子为最小单元聚合 |
| `semantic` | 语义切分，基于 Embedding 相似度断层检测，切片内语义高度连贯 |

## 🧠 Embedding 模式

| 模式 | 说明 | 是否需要下载模型 |
|------|------|:---:|
| `local` | 本地 SentenceTransformer 编码 | 是(~2.27GB for bge-m3) |
| `api` | 调用硅基流动 `/v1/embeddings` API | 否，需联网 |
| `mock` | 内容哈希生成确定性向量(测试用) | 否 |

## 🎯 精排模式

| 模式 | 说明 | 是否需要下载模型 |
|------|------|:---:|
| `cross-encoder` | 本地 Cross-Encoder 模型 | 是(~2GB for bge-reranker-v2-m3) |
| `api` | 调用硅基流动 `/v1/rerank` API | 否，需联网 |
| `mock` | 基于关键词重叠打分(默认) | 否 |

## 🧪 测试

```bash
# 全量测试
python -m pytest tests/ -v

# 生成测试报告
python tests/generate_test_report.py
```

## 🌐 API 接口

启动 Web 服务后，可用以下 REST API：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/stats` | 获取流水线状态 |
| POST | `/api/ingest/file` | 上传文档入库 |
| POST | `/api/ingest/text` | 文本入库 |
| POST | `/api/query` | 查询问答 |
| GET | `/api/config` | 当前配置 |
| GET | `/api/chunks` | 已入库切片列表 |
| POST | `/api/reset` | 重置流水线 |
| GET | `/api/history` | 查询历史 |

### API 使用示例

```bash
# 上传文档
curl -X POST http://127.0.0.1:8000/api/ingest/file \
  -F "file=@your_document.pdf"

# 查询问答
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是 RAG？"}'
```

## 🛠️ 技术栈

- **预处理**: pdfplumber, python-docx, beautifulsoup4
- **召回**: rank-bm25, sentence-transformers, faiss-cpu
- **Embedding**: sentence-transformers(local) / OpenAI 兼容 API(api) / 内容哈希(mock)
- **精排**: cross-encoder(local) / OpenAI 兼容 `/v1/rerank` API(api) / 关键词重叠(mock)
- **生成**: openai(兼容硅基流动/DeepSeek/通义等)
- **评估**: ragas
- **Web**: FastAPI, Uvicorn (认证默认关闭,可通过 `RAG_AUTH_ENABLED=true` 开启)
- **测试**: pytest

## 📝 更新日志

### v0.1.1
- 精排层新增 API 模式，调用硅基流动 `/v1/rerank` 接口
- Embedding 新增 mock 模式(内容哈希,测试用)
- 支持宏启用 Word 文档(.docm)解析
- Web 认证默认关闭,通过 `RAG_AUTH_ENABLED=true` 开启
- 中文字符串匹配精确加分

### v0.1.0
- 五级流水线架构完成
- Mock 模式零配置运行
- API 模式接入硅基流动
- Embedding 双模式支持(local/api)
- Web 界面上线
- PDF 中文乱码清理优化
- 中文论文适配(chunk_size=1024)

## 📄 License

MIT
