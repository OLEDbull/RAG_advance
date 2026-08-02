# -*- coding: utf-8 -*-
"""
全局配置管理
============
集中管理 RAG 流水线的所有可配置参数。

设计原则(企业级):
1. **YAML 唯一真相源**: 所有业务默认值定义在 configs/config.yaml,
   dataclass 只定义结构,不含业务默认值
2. **环境变量覆盖**: 敏感信息(API Key)通过 .env / 环境变量注入
3. **启动时校验**: 所有参数在加载时做类型与范围校验,非法值立即报错
4. **零手工映射**: 通过 dataclasses.fields() 自动映射 YAML → dataclass

配置优先级(从高到低):
1. 环境变量 / .env 文件
2. YAML 配置文件(configs/config.yaml)
3. YAML 内的默认值(即 YAML 本身就是默认值来源)
"""

import os
import sys
import threading
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from rag_pipeline.core import ConfigError


# ==================== 路径常量 ====================

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "config.yaml")
_DEFAULT_ENV_PATH = os.path.join(_PROJECT_ROOT, ".env")


# ==================== .env 加载 ====================

def _load_env_file(env_path: str = "") -> None:
    """
    加载 .env 文件,将键值对写入 os.environ(不覆盖已存在的环境变量)。

    纯标准库实现,不依赖 python-dotenv。

    Args:
        env_path: .env 文件路径,默认为项目根目录下的 .env
    """
    path = env_path or _DEFAULT_ENV_PATH
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value


# ==================== YAML 加载 ====================

def _load_yaml(config_path: str) -> dict:
    """
    加载 YAML 配置文件。

    Args:
        config_path: YAML 文件路径

    Returns:
        配置字典;文件不存在时抛出 ConfigError

    Raises:
        ConfigError: 配置文件不存在或解析失败
    """
    if not config_path or not os.path.exists(config_path):
        raise ConfigError(
            f"配置文件不存在: {config_path or '(未指定)'}",
            context={"default_path": _DEFAULT_CONFIG_PATH},
        )
    try:
        import yaml
    except ImportError as e:
        raise ConfigError(
            "PyYAML 未安装,无法加载配置文件",
            context={"install": "pip install PyYAML"},
            cause=e,
        ) from e
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ConfigError(
            f"YAML 解析失败: {config_path}",
            context={"file": config_path},
            cause=e,
        ) from e


# ==================== YAML → dataclass 自动映射 ====================

def _flatten_yaml(config: dict) -> dict:
    """
    将嵌套 YAML 字典展平为 dataclass 构造参数。

    自动遍历 YAML 顶层分组(paths/preprocessing/retrieval 等),
    将各分组下的键提取为扁平字段名,与 dataclass 字段自动匹配。
    新增配置项时只需在 YAML 和 dataclass 中同步添加,无需维护映射表。

    Args:
        config: YAML 加载后的嵌套字典

    Returns:
        扁平化的字段字典
    """
    flat: Dict[str, Any] = {}
    for section_name, section_data in config.items():
        if not isinstance(section_data, dict):
            # 顶层非分组标量(如 version),跳过
            continue
        for key, value in section_data.items():
            # list → tuple 转换(dataclass 中 tuple 类型字段)
            if isinstance(value, list):
                value = tuple(value)
            flat[key] = value
    return flat


# ==================== Settings 数据类 ====================

@dataclass
class Settings:
    """
    全局配置类:RAG 流水线所有层级的参数集合。

    设计说明:
    - **不含业务默认值**: 所有默认值定义在 configs/config.yaml
    - dataclass 字段使用 `field(default=None)` 哨兵,
      若 YAML 未提供该值则在校验阶段报错(必需项)或使用类型默认值(可选项)
    - 路径字段在 __post_init__ 中解析为绝对路径
    - 敏感字段(llm_api_key)从环境变量读取,不写入 YAML
    """

    # ========== 项目路径 ==========
    project_root: str = field(default_factory=lambda: os.environ.get(
        "RAG_PROJECT_ROOT", _PROJECT_ROOT
    ))
    data_dir: str = ""
    output_dir: str = ""
    log_dir: str = ""
    index_dir: str = ""
    db_path: str = ""                       # SQLite 数据库路径,默认 index_dir/rag.db

    # ========== 预处理层 ==========
    chunk_strategy: str = ""
    chunk_size: int = 0
    chunk_overlap: int = 0
    min_chunk_size: int = 0
    supported_file_types: tuple = ()
    extract_tables: bool = True
    extract_headings: bool = True
    semantic_threshold: float = 0.0
    semantic_batch_size: int = 0

    # ========== 召回层 ==========
    bm25_top_k: int = 0
    vector_top_k: int = 0
    rrf_k: int = 0
    embedding_model: str = ""
    embedding_dim: int = 0
    embedding_mode: str = ""           # Embedding 模式: local / api
    embedding_api_base: str = ""       # Embedding API 地址(api 模式时生效)
    embedding_api_key: str = ""        # Embedding API 密钥(独立配置,为空时复用 llm_api_key)
    use_faiss: bool = True

    # ========== 精排层 ==========
    rerank_top_k: int = 0
    rerank_model: str = ""
    rerank_mode: str = "api"           # 精排模式: api / cross-encoder / mock
    noise_threshold: float = 0.0

    # ========== 生成层 ==========
    llm_mode: str = ""
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_max_tokens: int = 0
    llm_temperature: float = 0.0
    confidence_threshold: float = 0.0
    max_context_chunks: int = 0

    # ========== 评估体系 ==========
    eval_sample_size: int = 0
    eval_metrics: tuple = ()
    ablation_variants: tuple = ()

    # ========== 日志 ==========
    log_level: str = ""
    log_format: str = ""
    log_to_file: bool = True
    log_json: bool = False                # 是否启用 JSON 结构化日志(生产环境推荐)

    # ========== 性能 ==========
    batch_size: int = 0
    request_timeout: int = 0

    # ========== 运行时 ==========
    enable_cache: bool = True
    debug_mode: bool = False

    # ========== 缓存 TTL(秒) ==========
    cache_ttl_response: int = 3600          # L1 语义响应缓存 TTL(1 小时)
    cache_ttl_embedding: int = 86400        # L2 Embedding 缓存 TTL(24 小时)
    cache_ttl_retrieval: int = 1800         # L3 检索结果缓存 TTL(30 分钟)

    # ========== 缓存容量上限 ==========
    cache_max_entries: int = 5000           # 每层最大缓存条目数
    cache_max_bytes: int = 268435456        # 每层最大内存占用(256MB)

    # ========== 记忆机制 ==========
    memory_enabled: bool = True             # 是否启用记忆机制
    memory_max_short_term_turns: int = 10   # 短期记忆最大保留轮数
    memory_max_long_term_items: int = 500   # 长期记忆最大条目数
    memory_extraction_threshold: float = 0.7  # 长期记忆提取的置信度阈值
    memory_retrieval_top_k: int = 5         # 记忆检索返回的最大条目数
    memory_decay_rate: float = 0.01         # 长期记忆重要性衰减率(每天)
    memory_session_ttl: int = 3600          # 短期记忆会话 TTL(秒)

    def __post_init__(self) -> None:
        """初始化后处理:环境变量覆盖、路径解析、参数校验。"""
        # 1. 环境变量覆盖敏感配置
        self._apply_env_overrides()

        # 2. 路径解析(相对路径 → 绝对路径)
        self._resolve_paths()

        # 3. 启动时参数校验(非法值立即报错)
        self._validate()

    def _apply_env_overrides(self) -> None:
        """从环境变量读取敏感配置,优先级高于 YAML。"""
        env_api_key = os.environ.get("RAG_LLM_API_KEY", "")
        if env_api_key:
            self.llm_api_key = env_api_key
        env_api_base = os.environ.get("RAG_LLM_API_BASE", "")
        if env_api_base:
            self.llm_api_base = env_api_base
        env_llm_mode = os.environ.get("RAG_LLM_MODE", "")
        if env_llm_mode:
            self.llm_mode = env_llm_mode
        env_embedding_mode = os.environ.get("RAG_EMBEDDING_MODE", "")
        if env_embedding_mode:
            self.embedding_mode = env_embedding_mode
        env_embedding_api_base = os.environ.get("RAG_EMBEDDING_API_BASE", "")
        if env_embedding_api_base:
            self.embedding_api_base = env_embedding_api_base
        env_embedding_api_key = os.environ.get("RAG_EMBEDDING_API_KEY", "")
        if env_embedding_api_key:
            self.embedding_api_key = env_embedding_api_key

    def _resolve_paths(self) -> None:
        """将相对路径解析为基于 project_root 的绝对路径。"""
        for attr in ("data_dir", "output_dir", "log_dir", "index_dir"):
            value = getattr(self, attr)
            if not value:
                continue
            p = Path(value)
            if not p.is_absolute():
                setattr(self, attr, str(Path(self.project_root) / value))

        # db_path: 未显式配置时默认 index_dir/rag.db
        if not self.db_path:
            self.db_path = str(Path(self.index_dir) / "rag.db") if self.index_dir else "output/index/rag.db"
        db_p = Path(self.db_path)
        if not db_p.is_absolute():
            self.db_path = str(Path(self.project_root) / self.db_path)

    def _validate(self) -> None:
        """
        启动时参数校验。

        所有校验失败立即抛出 ConfigError,避免运行时才暴露配置错误。
        """
        errors: List[str] = []

        # 枚举值校验
        if self.chunk_strategy and self.chunk_strategy not in (
            "recursive", "sliding", "sentence", "semantic"
        ):
            errors.append(
                f"chunk_strategy 必须为 recursive/sliding/sentence/semantic, "
                f"当前值: {self.chunk_strategy}"
            )

        if self.llm_mode and self.llm_mode not in ("mock", "api"):
            errors.append(
                f"llm_mode 必须为 mock/api, 当前值: {self.llm_mode}"
            )

        if self.embedding_mode and self.embedding_mode not in ("local", "api", "mock"):
            errors.append(
                f"embedding_mode 必须为 local/api/mock, 当前值: {self.embedding_mode}"
            )

        # 数值范围校验
        if self.chunk_size <= 0:
            errors.append(f"chunk_size 必须大于 0, 当前值: {self.chunk_size}")
        if self.chunk_overlap < 0:
            errors.append(f"chunk_overlap 不能为负, 当前值: {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            errors.append(
                f"chunk_overlap({self.chunk_overlap}) 必须小于 "
                f"chunk_size({self.chunk_size})"
            )
        if self.min_chunk_size < 0:
            errors.append(
                f"min_chunk_size 不能为负, 当前值: {self.min_chunk_size}"
            )
        if self.bm25_top_k <= 0:
            errors.append(f"bm25_top_k 必须大于 0, 当前值: {self.bm25_top_k}")
        if self.vector_top_k <= 0:
            errors.append(f"vector_top_k 必须大于 0, 当前值: {self.vector_top_k}")
        if self.rrf_k <= 0:
            errors.append(f"rrf_k 必须大于 0, 当前值: {self.rrf_k}")
        if self.embedding_dim <= 0:
            errors.append(f"embedding_dim 必须大于 0, 当前值: {self.embedding_dim}")
        if self.rerank_top_k <= 0:
            errors.append(f"rerank_top_k 必须大于 0, 当前值: {self.rerank_top_k}")
        if self.llm_max_tokens <= 0:
            errors.append(f"llm_max_tokens 必须大于 0, 当前值: {self.llm_max_tokens}")
        if self.max_context_chunks <= 0:
            errors.append(
                f"max_context_chunks 必须大于 0, 当前值: {self.max_context_chunks}"
            )

        # 浮点数范围校验
        if not 0.0 <= self.llm_temperature <= 2.0:
            errors.append(
                f"llm_temperature 必须在 [0, 2] 范围内, "
                f"当前值: {self.llm_temperature}"
            )
        if not 0.0 <= self.noise_threshold <= 1.0:
            errors.append(
                f"noise_threshold 必须在 [0, 1] 范围内, "
                f"当前值: {self.noise_threshold}"
            )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            errors.append(
                f"confidence_threshold 必须在 [0, 1] 范围内, "
                f"当前值: {self.confidence_threshold}"
            )
        if not 0.0 <= self.semantic_threshold <= 1.0:
            errors.append(
                f"semantic_threshold 必须在 [0, 1] 范围内, "
                f"当前值: {self.semantic_threshold}"
            )

        # 必填字符串校验
        if not self.embedding_model:
            errors.append("embedding_model 不能为空")
        if not self.rerank_model:
            errors.append("rerank_model 不能为空")
        if self.rerank_mode not in ("cross-encoder", "mock", "api"):
            errors.append(
                f"rerank_mode 必须为 cross-encoder、mock 或 api, 当前值: {self.rerank_mode}"
            )
        if not self.log_level:
            errors.append("log_level 不能为空")

        # 缓存 TTL 校验
        if self.cache_ttl_response <= 0:
            errors.append(
                f"cache_ttl_response 必须大于 0, 当前值: {self.cache_ttl_response}"
            )
        if self.cache_ttl_embedding <= 0:
            errors.append(
                f"cache_ttl_embedding 必须大于 0, 当前值: {self.cache_ttl_embedding}"
            )
        if self.cache_ttl_retrieval <= 0:
            errors.append(
                f"cache_ttl_retrieval 必须大于 0, 当前值: {self.cache_ttl_retrieval}"
            )

        # 缓存容量上限校验
        if self.cache_max_entries <= 0:
            errors.append(
                f"cache_max_entries 必须大于 0, 当前值: {self.cache_max_entries}"
            )
        if self.cache_max_bytes < 1024 * 1024:  # 至少 1MB
            errors.append(
                f"cache_max_bytes 不能小于 1MB(1048576), 当前值: {self.cache_max_bytes}"
            )

        # API 模式下的额外校验
        if self.llm_mode == "api":
            if not self.llm_api_base:
                errors.append("llm_mode=api 时 llm_api_base 不能为空")
            if not self.llm_api_key:
                errors.append("llm_mode=api 时 llm_api_key 不能为空(请设置 RAG_LLM_API_KEY)")
            if not self.llm_model:
                errors.append("llm_mode=api 时 llm_model 不能为空")

        # Embedding API 模式下的额外校验
        if self.embedding_mode == "api":
            if not self.embedding_api_base:
                errors.append("embedding_mode=api 时 embedding_api_base 不能为空")
            # embedding_api_key 独立配置,为空时回退到 llm_api_key
            effective_key = self.embedding_api_key or self.llm_api_key
            if not effective_key:
                errors.append(
                    "embedding_mode=api 时需设置 RAG_EMBEDDING_API_KEY 或 RAG_LLM_API_KEY"
                )

        if errors:
            raise ConfigError(
                "配置校验失败",
                context={"errors": errors},
            )

    def ensure_dirs(self) -> None:
        """确保所有输出目录存在(不存在则创建)。"""
        for dir_path in [self.data_dir, self.output_dir,
                         self.log_dir, self.index_dir]:
            if dir_path:
                Path(dir_path).mkdir(parents=True, exist_ok=True)
        # 确保数据库文件所在目录存在
        if self.db_path:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        """
        导出配置快照(自动包含所有字段,敏感字段脱敏)。

        使用 dataclasses.asdict() 自动序列化,新增字段无需手工维护。
        """
        snapshot = asdict(self)
        # 敏感字段脱敏
        if snapshot.get("llm_api_key"):
            snapshot["llm_api_key"] = "***"
        if snapshot.get("embedding_api_key"):
            snapshot["embedding_api_key"] = "***"
        return snapshot

    # ==================== 工厂方法 ====================

    @classmethod
    def from_config_file(cls, config_path: str = "",
                         env_path: str = "") -> "Settings":
        """
        从 YAML 配置文件创建 Settings 实例。

        加载流程:
        1. 加载 .env 文件(注入环境变量)
        2. 加载 YAML 配置文件(唯一业务默认值来源)
        3. 展平 YAML 嵌套结构,自动匹配 dataclass 字段
        4. 创建 Settings 实例
        5. __post_init__ 中:环境变量覆盖 + 路径解析 + 参数校验

        Args:
            config_path: YAML 配置文件路径,默认为 configs/config.yaml
            env_path: .env 文件路径,默认为项目根目录下 .env

        Returns:
            Settings 实例

        Raises:
            ConfigError: 配置文件不存在、解析失败或校验不通过
        """
        # 1. 加载 .env 文件
        _load_env_file(env_path)

        # 2. 确定配置文件路径(环境变量 > 参数 > 默认值)
        if not config_path:
            config_path = os.environ.get(
                "RAG_CONFIG_PATH", _DEFAULT_CONFIG_PATH
            )

        # 3. 加载 YAML 并展平
        config_data = _load_yaml(config_path)
        flat_config = _flatten_yaml(config_data)

        # 4. 过滤:只传入 dataclass 中实际定义的字段
        valid_field_names = {f.name for f in fields(cls)}
        filtered = {
            k: v for k, v in flat_config.items()
            if k in valid_field_names
        }

        # 5. 创建实例(__post_init__ 中做环境变量覆盖与校验)
        return cls(**filtered)


# ==================== 单例管理 ====================

_settings_instance: Optional[Settings] = None
# 模块级锁:保护单例的检查-then-act 操作,避免多线程并发首次调用创建多个实例
_settings_lock = threading.Lock()


def get_settings() -> Settings:
    """
    获取全局配置单例。

    首次调用时从 YAML 配置文件加载,后续返回同一实例。
    线程安全:使用双重检查锁定模式(double-checked locking),
    保证多线程并发首次调用时只创建一个实例。

    Returns:
        Settings 单例

    Raises:
        ConfigError: 配置加载或校验失败
    """
    global _settings_instance
    # 快速路径:已初始化时直接返回(无锁;bool 读取在 GIL 下原子)
    if _settings_instance is not None:
        return _settings_instance
    with _settings_lock:
        # 双重检查:可能在等待锁期间已被其他线程完成初始化
        if _settings_instance is None:
            _settings_instance = Settings.from_config_file()
    return _settings_instance


def reset_settings() -> None:
    """
    重置配置单例(主要用于测试场景)。

    线程安全:通过 _settings_lock 保护,避免与并发的 get_settings 产生竞争。
    """
    global _settings_instance
    with _settings_lock:
        _settings_instance = None


if __name__ == "__main__":
    print("=== 配置模块自测 ===")
    s = get_settings()
    print(f"项目根目录: {s.project_root}")
    print(f"LLM 模式:   {s.llm_mode}")
    print(f"切片策略:   {s.chunk_strategy}")
    print(f"切片大小:   {s.chunk_size}")
    print(f"配置快照:   {s.to_dict()}")
    print("=== 自测完成 ===")
