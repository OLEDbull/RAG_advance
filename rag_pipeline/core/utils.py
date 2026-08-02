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
import importlib
import re
import time
import uuid
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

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
    if text is None:
        text = ""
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
        from rag_pipeline.config import get_logger
        _logger = get_logger(__name__)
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
            _logger.debug("[计时] %s 耗时 %.4fs", func.__name__, elapsed)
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
    except (ValueError, TypeError, OverflowError):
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
    if max_length <= 0:
        return ""
    if len(text) <= max_length:
        return text
    # 预留后缀长度
    cut = max(max_length - len(suffix), 0)
    if cut <= 0:
        return text[:max_length]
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
    if isinstance(value, (list, dict, set, tuple, frozenset)) and len(value) == 0:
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
    # 非中文部分按空格分词(一次性正则替换,含 CJK 标点)
    non_chinese = re.sub(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]', ' ', text)
    english_words = len(non_chinese.split())
    return chinese_chars + english_words


def tokenize_simple(text: str) -> List[str]:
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


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    对向量矩阵进行 L2 归一化(按行)。

    对每行向量除以其 L2 范数,使每行成为单位向量。
    零向量(范数为 0)保持为零向量,避免除零错误。

    此函数统一了 ApiEmbedder / MockEmbedder 中重复的归一化逻辑。

    Args:
        vectors: (N, dim) 的向量矩阵

    Returns:
        L2 归一化后的向量矩阵(与输入形状一致)

    Examples:
        >>> import numpy as np
        >>> v = np.array([[3.0, 4.0]], dtype=np.float32)
        >>> l2_normalize(v)
        array([[0.6, 0.8]], dtype=float32)
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # 避免除零
    return vectors / norms


def safe_call(obj: Any, method_name: str, *args,
              default: Any = None,
              logger: Any = None,
              warn_msg: str = "",
              **kwargs) -> Any:
    """
    安全调用对象方法,失败时返回默认值(优雅降级)。

    消除全代码库中重复的"检查对象存在 → try/except → 返回默认值"模式:
        if not self._metrics:
            return
        try:
            fn = getattr(self._metrics, method, None)
            if fn:
                fn(name, *args, **kwargs)
        except Exception:
            pass

    用法:
        # 无返回值(如指标记录)
        safe_call(self._metrics, "inc_counter", "rag_queries_total",
                  labels={"cache": "hit"})

        # 有返回值(如缓存读取)
        result = safe_call(self._cache_manager, "get_response_cache",
                           question, default=None)

    Args:
        obj: 目标对象(为 None 时直接返回 default)
        method_name: 方法名
        *args: 位置参数
        default: 失败时返回的默认值
        logger: 可选日志器,提供时在失败时记录 warning
        warn_msg: 自定义警告前缀(为空时自动生成)
        **kwargs: 关键字参数

    Returns:
        方法返回值,或失败时的 default
    """
    if obj is None:
        return default
    try:
        fn = getattr(obj, method_name, None)
        if fn is None:
            return default
        return fn(*args, **kwargs)
    except Exception as e:
        if logger is not None:
            prefix = warn_msg or f"safe_call({method_name})"
            logger.warning("%s 失败: %s", prefix, e)
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    """
    安全转换为浮点数,失败时返回默认值。

    处理 None、NaN、非数值字符串等异常输入,统一返回安全默认值。
    与 ``safe_int_convert`` 配合提供完整的数值安全转换工具链。

    Args:
        value: 待转换的值
        default: 转换失败时的默认值

    Returns:
        转换后的浮点数
    """
    if value is None:
        return default
    try:
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            return default
        return result
    except (ValueError, TypeError, OverflowError):
        return default


def token_jaccard(text1: str, text2: str) -> float:
    """
    计算两段文本的 token 级 Jaccard 相似度。

    统一了 noise_filter / cross_encoder_reranker / generator / ragas_evaluator
    中重复的 ``set(tokenize_simple(t1)) & set(tokenize_simple(t2))`` 逻辑。

    Args:
        text1: 第一段文本
        text2: 第二段文本

    Returns:
        Jaccard 相似度 [0, 1],空集时返回 0
    """
    set1: Set[str] = set(tokenize_simple(text1))
    set2: Set[str] = set(tokenize_simple(text2))
    if not set1 and not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


def token_coverage(query_text: str, content_text: str) -> float:
    """
    计算查询文本对内容文本的 token 覆盖率。

    即查询 token 集合中有多大比例出现在内容中,用于快速评估相关性。
    统一了 noise_filter / cross_encoder_reranker / confidence_judge /
    ragas_evaluator 中重复的覆盖率计算逻辑。

    Args:
        query_text: 查询文本
        content_text: 内容文本

    Returns:
        覆盖率 [0, 1],查询为空时返回 0
    """
    query_tokens: Set[str] = set(tokenize_simple(query_text))
    if not query_tokens:
        return 0.0
    content_tokens: Set[str] = set(tokenize_simple(content_text))
    return len(query_tokens & content_tokens) / len(query_tokens)


def merge_tokens(texts: List[str]) -> Set[str]:
    """
    合并多段文本的 token 集合。

    统一了 confidence_judge / ragas_evaluator 中重复的
    ``all_tokens = set(); for t in texts: all_tokens.update(tokenize_simple(t))`` 逻辑。

    Args:
        texts: 文本列表

    Returns:
        合并后的 token 集合
    """
    result: Set[str] = set()
    for text in texts:
        result.update(tokenize_simple(text))
    return result


def count_chinese_chars(text: str) -> int:
    """
    统计文本中的中文字符数量。

    统一了 count_tokens_approx / metadata_enhancer 中重复的
    ``sum(1 for ch in text if '\\u4e00' <= ch <= '\\u9fff')`` 逻辑。

    Args:
        text: 原始文本

    Returns:
        中文字符数
    """
    if not text:
        return 0
    return sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')


def optional_import(module_name: str,
                    install_hint: str = "",
                    description: str = "",
                    error_cls: Optional[type] = None) -> Any:
    """
    安全导入可选依赖模块,失败时抛出带安装提示的异常或返回 None。

    统一了 document_parser / embedder / bm25_retriever / llm_generator /
    cross_encoder_reranker 中重复的 ``try: import xxx; except ImportError: raise XxxError`` 模式。

    Args:
        module_name: 模块名(如 "pdfplumber"、"jieba")
        install_hint: 安装提示(如 "pip install pdfplumber")
        description: 用途描述(如 "PDF 文件解析"),用于错误消息
        error_cls: 异常类(为 None 时返回 None 而非抛异常)

    Returns:
        导入的模块对象

    Raises:
        error_cls: 当模块不可用且 error_cls 不为 None 时
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        if error_cls is not None:
            hint = install_hint or f"pip install {module_name}"
            desc = description or module_name
            raise error_cls(
                f"{module_name} 库未安装,无法{desc}",
                context={"install": hint},
                cause=e,
            ) from e
        return None


def format_exception(e: Exception) -> str:
    """
    将异常格式化为 "异常类型名: 消息" 的简洁字符串。

    统一了 health / tracing 中重复的 ``f"{type(e).__name__}: {e}"`` 模式。

    Args:
        e: 异常对象

    Returns:
        格式化后的异常描述字符串
    """
    return f"{type(e).__name__}: {e}"


def get_settings_attr(attr: str, default: Any = None) -> Any:
    """
    安全读取 Settings 属性,失败时返回默认值。

    统一了 cache / database / vector_store 中重复的
    ``try: from config import get_settings; return get_settings().xxx; except: return default`` 模式。

    Args:
        attr: Settings 属性名
        default: 读取失败时的默认值

    Returns:
        属性值或默认值
    """
    try:
        from rag_pipeline.config import get_settings
        value = getattr(get_settings(), attr, None)
        return value if value is not None else default
    except Exception:
        return default


def safe_unlink(path: Any) -> bool:
    """
    安全删除文件,失败时返回 False 而非抛异常。

    统一了 vector_store 中重复的 ``try: path.unlink(); except: pass`` 模式。
    支持 pathlib.Path 和字符串路径。

    Args:
        path: 文件路径(pathlib.Path 或 str)

    Returns:
        True 表示删除成功,False 表示失败或文件不存在
    """
    try:
        if isinstance(path, str):
            from pathlib import Path
            path = Path(path)
        if hasattr(path, "unlink"):
            path.unlink(missing_ok=True)
            return True
    except Exception:
        pass
    return False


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
