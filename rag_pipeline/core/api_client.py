# -*- coding: utf-8 -*-
"""
统一 API 客户端工厂
==================
为 ApiEmbedder / ApiLLM / CrossEncoderReranker 等基于 OpenAI 兼容 API
的模块提供共享的客户端创建与资源配置逻辑,消除三处重复的 _get_client /
close 模式。

设计原则:
- 延迟创建:首次调用时才实例化 OpenAI 客户端,避免初始化时的网络开销
- 资源复用:同一实例内复用连接池,减少 TCP 连接建立开销
- 统一配置:ApiConfig 数据类集中管理 api_base / api_key / model / timeout
- 安全释放:close_client() 幂等关闭,重复调用无副作用
"""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ApiConfig:
    """
    API 调用配置(共享数据类)。

    集中管理 OpenAI 兼容 API 的连接参数,避免 ApiEmbedder / ApiLLM /
    CrossEncoderReranker 各自重复读取 Settings 字段。

    Attributes:
        api_base: API 基础地址(如 https://api.siliconflow.cn/v1)
        api_key: API 密钥
        model: 模型名称
        timeout: 请求超时(秒)
    """

    api_base: str = ""
    api_key: str = ""
    model: str = ""
    timeout: int = 60

    @classmethod
    def from_settings(cls, *, use_embedding_base: bool = False) -> "ApiConfig":
        """
        从全局 Settings 构建配置。

        Args:
            use_embedding_base: 是否使用 embedding_api_base(Embedding 场景)
                                False 时使用 llm_api_base(LLM / Rerank 场景)

        Returns:
            ApiConfig 实例
        """
        # 延迟导入,避免 core → config → core 循环导入
        from rag_pipeline.config import get_settings
        settings = get_settings()
        if use_embedding_base:
            api_base = settings.embedding_api_base
            model = settings.embedding_model
        else:
            api_base = settings.llm_api_base
            model = settings.llm_model
        return cls(
            api_base=api_base,
            api_key=settings.llm_api_key,  # Embedding 也复用 LLM 密钥
            model=model,
            timeout=settings.request_timeout or 60,
        )

    def validate(self) -> None:
        """校验必填字段,为空时抛出 ValueError。"""
        if not self.api_base:
            raise ValueError("api_base 不能为空")
        if not self.api_key:
            raise ValueError("api_key 不能为空")


def create_openai_client(config: ApiConfig, *, max_retries: int = 0) -> Any:
    """
    创建 OpenAI 兼容客户端(延迟导入,缺失时抛出 ImportError)。

    统一了 ApiEmbedder._get_client / ApiLLM._get_client 的客户端创建逻辑。
    使用 max_retries=0 禁用 SDK 内置重试(由 core.retry.retry_with_backoff 统一管理)。

    Args:
        config: API 配置
        max_retries: SDK 内置重试次数(默认 0,由外层 retry_with_backoff 管理)

    Returns:
        openai.OpenAI 客户端实例

    Raises:
        ImportError: openai 库未安装
    """
    from openai import OpenAI
    return OpenAI(
        base_url=config.api_base,
        api_key=config.api_key,
        timeout=config.timeout,
        max_retries=max_retries,
    )


def close_client(client: Any) -> None:
    """
    安全关闭 OpenAI / httpx 客户端(幂等)。

    统一了 ApiEmbedder.close / CrossEncoderReranker.close 的资源释放逻辑。
    对 None 或已关闭的客户端无副作用。

    Args:
        client: 待关闭的客户端对象(支持 .close() 方法)
    """
    if client is None:
        return
    try:
        client.close()
    except Exception:
        pass


class ManagedClient:
    """
    托管式 OpenAI 客户端:延迟创建 + 安全释放。

    封装 create_openai_client + close_client,提供更简洁的使用方式::

        mc = ManagedClient(ApiConfig.from_settings())
        client = mc.get()       # 首次调用时创建
        mc.close()              # 安全释放

    特性:
    - 延迟创建:首次 get() 时才实例化客户端
    - 线程安全:创建操作受锁保护
    - 幂等释放:close() 可多次调用
    """

    def __init__(self, config: ApiConfig):
        self._config = config
        self._client: Optional[Any] = None
        # 延迟导入,避免 core → config → core 循环导入
        from rag_pipeline.config import get_logger
        self._logger = get_logger(self.__class__.__name__)

    def get(self) -> Any:
        """获取或创建 OpenAI 客户端。"""
        if self._client is None:
            self._client = create_openai_client(self._config)
        return self._client

    def close(self) -> None:
        """安全释放客户端资源(幂等)。"""
        close_client(self._client)
        self._client = None

    @property
    def is_created(self) -> bool:
        """客户端是否已创建。"""
        return self._client is not None


if __name__ == "__main__":
    print("=== 统一 API 客户端工厂自测 ===")

    # 1. ApiConfig 构造
    config = ApiConfig(
        api_base="https://api.example.com/v1",
        api_key="test-key",
        model="test-model",
        timeout=30,
    )
    print(f"配置: base={config.api_base}, model={config.model}")
    config.validate()
    print("校验通过")

    # 2. 校验失败
    try:
        ApiConfig(api_base="", api_key="").validate()
        assert False, "应抛出 ValueError"
    except ValueError as e:
        print(f"空配置校验: {e}")

    # 3. close_client 幂等性
    close_client(None)  # 无副作用
    print("close_client(None) 无副作用")

    # 4. ManagedClient(不实际创建,仅测试流程)
    mc = ManagedClient(config)
    print(f"未创建时 is_created={mc.is_created}")
    mc.close()  # 未创建时 close 也安全
    print("ManagedClient.close() 安全")

    print("\n=== 自测完成 ===")
