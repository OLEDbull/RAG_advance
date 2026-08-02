# -*- coding: utf-8 -*-
"""
统一重试工具
============
为 API 调用提供带指数退避的重试机制,消除 embedder / llm_generator /
cross_encoder_reranker 等模块中重复的重试逻辑。

设计原则:
- 通用重试函数 retry_with_backoff 适用于任何无参可调用对象
- 预定义常用可重试异常元组(OPENAI_RETRYABLE / HTTP_RETRYABLE)
- 仅对可重试异常(网络/限流/超时)重试,其他异常立即抛出
- 指数退避:base_delay * (2 ** attempt)
"""

import time
from typing import Callable, Optional, Tuple, Type


# ==================== 预定义可重试异常 ====================

def _build_openai_retryable() -> Tuple[Type[Exception], ...]:
    """构建 OpenAI 相关可重试异常元组(可选依赖缺失时降级为基础异常)。"""
    base: Tuple[Type[Exception], ...] = (ConnectionError, TimeoutError, OSError)
    try:
        from openai import RateLimitError, APITimeoutError, APIConnectionError
        return base + (RateLimitError, APITimeoutError, APIConnectionError)
    except ImportError:
        return base


def _build_http_retryable() -> Tuple[Type[Exception], ...]:
    """构建 HTTP(httpcore)相关可重试异常元组(可选依赖缺失时降级为基础异常)。"""
    base: Tuple[Type[Exception], ...] = (ConnectionError, TimeoutError, OSError)
    try:
        import httpcore
        return base + (httpcore.ConnectError, httpcore.ReadTimeout)
    except ImportError:
        return base


# OpenAI API 可重试异常:网络错误 + OpenAI 限流/超时/连接错误
OPENAI_RETRYABLE: Tuple[Type[Exception], ...] = _build_openai_retryable()

# HTTP(httpx/httpcore)可重试异常:网络错误 + httpcore 连接/读超时错误
HTTP_RETRYABLE: Tuple[Type[Exception], ...] = _build_http_retryable()


# ==================== 通用重试函数 ====================

def retry_with_backoff(
    func: Callable,
    max_retries: int = 3,
    base_delay: float = 1.0,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
):
    """
    带指数退避的重试,仅对可重试异常进行重试。

    不可重试异常(认证失败、参数错误等)立即抛出,避免无效重试。
    指数退避策略:第 attempt 次重试前等待 ``base_delay * (2 ** attempt)`` 秒。

    Args:
        func: 无参可调用对象(通常用 lambda 包装带参调用)
        max_retries: 最大重试次数(含首次调用,必须为正数)
        base_delay: 基础退避延迟(秒),实际延迟 = base_delay * 2^attempt
        retryable_exceptions: 可重试异常类型元组。
            为 None 时默认使用 OPENAI_RETRYABLE。

    Returns:
        func() 的返回值

    Raises:
        ValueError: max_retries 非正数
        Exception: 重试耗尽后抛出最后一次异常;不可重试异常立即抛出

    Examples:
        >>> from rag_pipeline.core.retry import retry_with_backoff, OPENAI_RETRYABLE
        >>> result = retry_with_backoff(
        ...     lambda: client.embeddings.create(model=..., input=...),
        ...     retryable_exceptions=OPENAI_RETRYABLE,
        ... )
    """
    if max_retries <= 0:
        raise ValueError("max_retries must be positive")

    if retryable_exceptions is None:
        retryable_exceptions = OPENAI_RETRYABLE

    last_error = None
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            last_error = e
            # 非可重试异常立即抛出,不浪费重试次数
            if not isinstance(e, retryable_exceptions):
                raise
            if attempt < max_retries - 1:
                time.sleep(base_delay * (2 ** attempt))
    raise last_error


if __name__ == "__main__":
    # 模块自测
    print("=== 统一重试工具自测 ===")

    # 1. 正常调用(无重试)
    call_count = 0

    def success_func():
        global call_count
        call_count += 1
        return "ok"

    result = retry_with_backoff(success_func, max_retries=3)
    print(f"正常调用: result={result}, 调用次数={call_count}")
    assert result == "ok" and call_count == 1

    # 2. 可重试异常:重试后成功
    call_count = 0

    def retry_then_success():
        global call_count
        call_count += 1
        if call_count < 2:
            raise ConnectionError("网络错误")
        return "recovered"

    result = retry_with_backoff(
        retry_then_success, max_retries=3, base_delay=0.01,
    )
    print(f"重试后成功: result={result}, 调用次数={call_count}")
    assert result == "recovered" and call_count == 2

    # 3. 不可重试异常:立即抛出
    call_count = 0

    def non_retryable():
        global call_count
        call_count += 1
        raise ValueError("参数错误(不可重试)")

    try:
        retry_with_backoff(non_retryable, max_retries=3, base_delay=0.01)
        assert False, "应抛出 ValueError"
    except ValueError:
        print(f"不可重试异常: 立即抛出, 调用次数={call_count}")
        assert call_count == 1

    # 4. 重试耗尽:抛出最后一次异常
    call_count = 0

    def always_fail():
        global call_count
        call_count += 1
        raise ConnectionError("持续网络错误")

    try:
        retry_with_backoff(always_fail, max_retries=3, base_delay=0.01)
        assert False, "应抛出 ConnectionError"
    except ConnectionError:
        print(f"重试耗尽: 调用次数={call_count}")
        assert call_count == 3

    # 5. max_retries 校验
    try:
        retry_with_backoff(lambda: None, max_retries=0)
        assert False, "应抛出 ValueError"
    except ValueError:
        print("max_retries=0 校验通过")

    # 6. 预定义异常元组
    print(f"OPENAI_RETRYABLE 包含 {len(OPENAI_RETRYABLE)} 种异常")
    print(f"HTTP_RETRYABLE 包含 {len(HTTP_RETRYABLE)} 种异常")

    print("\n=== 自测完成 ===")
