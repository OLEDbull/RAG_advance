# -*- coding: utf-8 -*-
"""
通用工具函数
============
为全流水线提供基础设施级工具:ID 生成、哈希、计时、类型转换、文本处理等。

设计原则:
- 纯函数,无副作用,可独立测试
- 所有函数带完整类型注解
- 异常场景返回安全默认值而非抛出异常(除 validate_non_empty 外)
"""

import hashlib
import time
import uuid
from functools import wraps
from typing import Any, Callable, Dict, Optional

from .exceptions import ValidationError


def generate_id(prefix: str = "") -> str:
    """
    生成唯一标识符。

    使用 UUID4 保证全局唯一性,可选添加前缀便于识别。

    Args:
        prefix: 标识前缀(如 "doc"、"chunk")

    Returns:
        带前缀的唯一 ID 字符串

    Examples:
        >>> generate_id("chunk")
        'chunk-a1b2c3d4e5f6...'
    """
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}-{uid}" if prefix else uid


def compute_hash(text: str, algorithm: str = "md5") -> str:
    """
    计算文本哈希值,用于去重与内容指纹。

    Args:
        text: 待哈希的文本
        algorithm: 哈希算法(md5/sha1/sha256)

    Returns:
        十六进制哈希字符串

    Raises:
        ValidationError: 不支持的算法
    """
    supported = {"md5", "sha1", "sha256"}
    if algorithm not in supported:
        raise ValidationError(
            f"不支持的哈希算法: {algorithm}",
            context={"supported": list(supported)},
        )
    hasher = hashlib.new(algorithm)
    hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def timed(func: Callable) -> Callable:
    """
    函数计时装饰器:记录函数执行耗时并打印日志。

    被装饰函数的返回值不变,耗时通过 print 输出(供调试)。
    也可通过返回值附加 _elapsed 属性获取。

    Args:
        func: 被装饰的函数

    Returns:
        包装后的函数
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = None
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start
            # 将耗时挂载到返回值上(若返回值是对象且非 None)
            if result is not None:
                try:
                    setattr(result, "_elapsed", round(elapsed, 4))
                except (AttributeError, TypeError):
                    pass
            print(f"[计时] {func.__name__} 耗时 {elapsed:.4f}s")
    return wrapper


def safe_int_convert(value: Any, default: int = 0) -> int:
    """
    安全转换为整数,失败时返回默认值。

    Args:
        value: 待转换的值
        default: 转换失败时的默认值

    Returns:
        转换后的整数
    """
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def truncate_text(text: str, max_length: int = 200,
                  suffix: str = "...") -> str:
    """
    截断文本到指定长度,超出部分用省略号替代。

    Args:
        text: 原始文本
        max_length: 最大保留长度(含后缀)
        suffix: 截断后缀

    Returns:
        截断后的文本
    """
    if not isinstance(text, str):
        return ""
    if len(text) <= max_length:
        return text
    # 预留后缀长度
    cut = max(max_length - len(suffix), 0)
    return text[:cut] + suffix


def merge_dicts(base: Dict[str, Any], extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    合并两个字典,extra 中的键覆盖 base 中的同名键(浅合并)。

    Args:
        base: 基础字典
        extra: 额外字典(None 视为空字典)

    Returns:
        合并后的新字典(不修改原字典)
    """
    if extra is None:
        return dict(base) if base else {}
    result = dict(base) if base else {}
    result.update(extra)
    return result


def validate_non_empty(value: Any, name: str = "value") -> Any:
    """
    校验值非空,为空时抛出 ValidationError。

    支持 None、空字符串、空列表、空字典的检测。

    Args:
        value: 待校验的值
        name: 参数名称(用于错误信息)

    Returns:
        校验通过的值

    Raises:
        ValidationError: 值为空时
    """
    if value is None:
        raise ValidationError(f"{name} 不能为 None")
    if isinstance(value, str) and value.strip() == "":
        raise ValidationError(f"{name} 不能为空字符串")
    if isinstance(value, (list, dict, set)) and len(value) == 0:
        raise ValidationError(f"{name} 不能为空集合")
    return value


def count_tokens_approx(text: str) -> int:
    """
    近似估算文本的 token 数量。

    采用中文按字符计、英文按空格分词的混合策略,
    适用于快速估算,非精确 token 计算。

    Args:
        text: 待估算的文本

    Returns:
        近似 token 数
    """
    if not text:
        return 0
    # 中文字符数(含全角标点)
    chinese_chars = sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')
    # 非中文部分按空格分词
    non_chinese = text
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff':
            non_chinese = non_chinese.replace(ch, " ")
    english_words = len(non_chinese.split())
    return chinese_chars + english_words


def tokenize_simple(text: str) -> list:
    """
    简易中英文分词(Mock 模式通用分词器)。

    分词策略:
    - 英文:提取长度≥2的字母序列,转小写
    - 中文:连续中文段按2-gram切分(长度≤2的整段保留)

    此函数被 confidence_judge / ragas_evaluator / noise_filter /
    cross_encoder_reranker 共用,避免在各模块中重复定义。

    Args:
        text: 原始文本

    Returns:
        token 列表
    """
    if not text:
        return []
    import re
    tokens = []
    # 英文单词(长度≥2)
    en_words = re.findall(r"[a-zA-Z]{2,}", text)
    tokens.extend(w.lower() for w in en_words)
    # 中文 2-gram
    chinese_segs = re.findall(r"[\u4e00-\u9fff]+", text)
    for seg in chinese_segs:
        if len(seg) <= 2:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i:i + 2])
    return tokens


if __name__ == "__main__":
    # 模块自测:验证各工具函数基本功能
    print("=== 通用工具自测 ===")

    # ID 生成
    uid = generate_id("chunk")
    print(f"生成 ID: {uid}")

    # 哈希
    h = compute_hash("hello world")
    print(f"MD5 哈希: {h}")

    # 计时装饰器
    @timed
    def _demo_sleep():
        time.sleep(0.1)
        return "done"
    _demo_sleep()

    # 类型转换
    print(f"安全转换 '123': {safe_int_convert('123')}")
    print(f"安全转换 'abc': {safe_int_convert('abc')}")

    # 截断
    long_text = "这是一段很长的文本" * 20
    print(f"截断后: {truncate_text(long_text, max_length=30)}")

    # 合并字典
    merged = merge_dicts({"a": 1}, {"b": 2, "a": 3})
    print(f"合并字典: {merged}")

    # token 估算
    print(f"token 估算(中英混合): {count_tokens_approx('Hello 世界, this is a test 测试')}")

    print("=== 自测完成 ===")
