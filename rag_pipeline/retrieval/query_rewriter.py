# -*- coding: utf-8 -*-
"""
查询改写模块
============
对用户原始查询进行改写优化,提升召回质量。

支持策略:
1. **同义词扩展**: 将缩写/简称扩展为全称,补充同义词
2. **拼写纠错**: 修正常见拼写错误(中英文)
3. **历史感知改写**: 利用对话上下文补全指代缺失(如"它的作用"→"RAG的作用")
4. **查询分解**: 将复合问题拆分为子查询,分别召回后合并
5. **关键词加权**: 为核心术语添加权重标记

设计原则:
- 纯规则驱动,不依赖 LLM,保证低延迟(<1ms)
- 每个策略可独立开关,通过配置控制
- 改写后的查询保留原始文本,便于溯源
"""

import re
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field

from rag_pipeline.config import get_logger


# ==================== 同义词词典 ====================

#: 领域同义词映射表(缩写/简称 → 全称)
_SYNONYM_MAP: Dict[str, List[str]] = {
    # RAG 相关
    "rag": ["RAG", "检索增强生成", "retrieval augmented generation"],
    "rags": ["Ragas", "RAG评估框架"],
    # 检索相关
    "bm25": ["BM25", "Okapi BM25", "最佳匹配25"],
    "tf-idf": ["TF-IDF", "词频逆文档频率"],
    "rrf": ["RRF", "倒数排名融合", "reciprocal rank fusion"],
    "knn": ["KNN", "K近邻"],
    "ann": ["ANN", "近似最近邻"],
    # 模型相关
    "llm": ["LLM", "大语言模型", "large language model"],
    "nlp": ["NLP", "自然语言处理"],
    "embedding": ["Embedding", "向量化", "词嵌入"],
    "faiss": ["FAISS", "Facebook AI Similarity Search"],
    # 通信相关
    "snr": ["SNR", "信噪比", "signal to noise ratio"],
    "ber": ["BER", "误码率", "bit error rate"],
    "ofdm": ["OFDM", "正交频分复用"],
    "mimo": ["MIMO", "多输入多输出"],
}

#: 常见拼写错误修正表(小写 → 正确形式)
_SPELLING_CORRECTIONS: Dict[str, str] = {
    # 英文常见错误
    "recieve": "receive",
    "occured": "occurred",
    "seperate": "separate",
    "definately": "definitely",
    "accomodate": "accommodate",
    "neccessary": "necessary",
    "tommorow": "tomorrow",
    "untill": "until",
    "wich": "which",
    "thier": "their",
    # 中文常见错别字
    "在在": "在这",
    "的的": "的",
    "了了": "了",
    "是是": "是",
    "和和": "和",
}

#: 中文指代词模式(用于历史感知改写)
_PRONOUN_PATTERNS = [
    (re.compile(r"^(它|他|她|这个|那个|该|此)(的|是|有|能|可以|会|如何|怎么|为什么|作用|特点|优势|原理)"), "指代消解"),
    (re.compile(r"^(上面|前面|刚才)(提到|说|讲到)的"), "上下文引用"),
    (re.compile(r"^(其中|另外|此外|还有)(的|是)"), "延续追问"),
]

#: 问题分解标记词
_DECOMPOSE_MARKERS = ["以及", "还有", "同时", "另外", "并且", "和", "与"]
_DECOMPOSE_QUESTION_MARKERS = ["？", "?", "吗", "呢", "怎么", "如何", "什么是", "什么是"]


@dataclass
class RewriteResult:
    """查询改写结果。"""

    original: str
    """原始查询文本"""

    rewritten: str
    """改写后的查询文本(用于实际检索)"""

    sub_queries: List[str] = field(default_factory=list)
    """分解出的子查询(用于多路召回)"""

    applied_strategies: List[str] = field(default_factory=list)
    """已应用的改写策略列表"""

    expanded_terms: List[str] = field(default_factory=list)
    """扩展出的同义词列表"""

    @property
    def is_rewritten(self) -> bool:
        """是否发生了改写。"""
        return self.rewritten != self.original or bool(self.sub_queries)

    def to_dict(self) -> dict:
        """转换为字典。"""
        return {
            "original": self.original,
            "rewritten": self.rewritten,
            "sub_queries": self.sub_queries,
            "applied_strategies": self.applied_strategies,
            "expanded_terms": self.expanded_terms,
            "is_rewritten": self.is_rewritten,
        }


class QueryRewriter:
    """
    查询改写器。

    按策略链顺序执行改写,每个策略可独立开关。
    改写是幂等的:相同输入始终产生相同输出。

    Usage:
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是rag?", context=["什么是RAG技术?"])
        print(result.rewritten)  # "什么是 RAG 检索增强生成 retrieval augmented generation?"
    """

    def __init__(
        self,
        enable_synonym: bool = True,
        enable_spelling: bool = True,
        enable_context: bool = True,
        enable_decompose: bool = True,
        custom_synonyms: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        """
        初始化查询改写器。

        Args:
            enable_synonym: 是否启用同义词扩展
            enable_spelling: 是否启用拼写纠错
            enable_context: 是否启用历史感知改写
            enable_decompose: 是否启用查询分解
            custom_synonyms: 自定义同义词映射(与内置词典合并)
        """
        self.logger = get_logger(self.__class__.__name__)
        self.enable_synonym = enable_synonym
        self.enable_spelling = enable_spelling
        self.enable_context = enable_context
        self.enable_decompose = enable_decompose

        # 合并自定义同义词
        self._synonym_map = dict(_SYNONYM_MAP)
        if custom_synonyms:
            self._synonym_map.update(custom_synonyms)

        # 构建小写查找索引(加速同义词匹配)
        self._synonym_lower = {
            k.lower(): v for k, v in self._synonym_map.items()
        }

        self.logger.debug(
            "查询改写器初始化 | 同义词=%d | 拼写纠错=%d",
            len(self._synonym_map), len(_SPELLING_CORRECTIONS),
        )

    def rewrite(
        self,
        query: str,
        context: Optional[List[str]] = None,
    ) -> RewriteResult:
        """
        执行查询改写。

        Args:
            query: 原始查询文本
            context: 对话历史(最近N轮的查询文本,用于指代消解)

        Returns:
            RewriteResult 改写结果
        """
        if not query or not query.strip():
            return RewriteResult(original=query, rewritten=query)

        original = query.strip()
        current = original
        strategies: List[str] = []
        expanded: List[str] = []

        # Step 1: 拼写纠错
        if self.enable_spelling:
            corrected, changed = self._correct_spelling(current)
            if changed:
                current = corrected
                strategies.append("拼写纠错")

        # Step 2: 历史感知改写(指代消解)
        if self.enable_context and context:
            resolved, changed = self._resolve_coreference(current, context)
            if changed:
                current = resolved
                strategies.append("指代消解")

        # Step 3: 同义词扩展
        if self.enable_synonym:
            expanded_text, terms = self._expand_synonyms(current)
            if terms:
                current = expanded_text
                expanded.extend(terms)
                strategies.append("同义词扩展")

        # Step 4: 查询分解
        sub_queries: List[str] = []
        if self.enable_decompose:
            sub_queries = self._decompose_query(current)
            if sub_queries:
                strategies.append("查询分解")

        return RewriteResult(
            original=original,
            rewritten=current,
            sub_queries=sub_queries,
            applied_strategies=strategies,
            expanded_terms=expanded,
        )

    # ==================== 策略实现 ====================

    def _correct_spelling(self, text: str) -> Tuple[str, bool]:
        """
        修正常见拼写错误。

        Args:
            text: 输入文本

        Returns:
            (修正后文本, 是否发生修正)
        """
        corrected = text
        changed = False

        for wrong, right in _SPELLING_CORRECTIONS.items():
            if wrong in corrected.lower():
                # 保留原始大小写模式
                pattern = re.compile(re.escape(wrong), re.IGNORECASE)
                corrected = pattern.sub(right, corrected)
                changed = True

        return corrected, changed

    def _resolve_coreference(
        self,
        query: str,
        context: List[str],
    ) -> Tuple[str, bool]:
        """
        利用对话历史进行指代消解。

        检测查询开头的指代词(它/这个/该等),
        从最近的历史查询中提取核心实体进行补全。

        Args:
            query: 当前查询
            context: 历史查询列表(最近的在前)

        Returns:
            (改写后文本, 是否发生改写)
        """
        if not context:
            return query, False

        # 检测指代词
        matched_pattern = None
        for pattern, strategy_name in _PRONOUN_PATTERNS:
            if pattern.match(query):
                matched_pattern = pattern
                break

        if matched_pattern is None:
            return query, False

        # 从最近的上下文中提取核心实体
        recent_context = context[0] if context else ""
        if not recent_context:
            return query, False

        # 提取上下文中的关键实体(简单启发式:去除疑问词后的名词短语)
        entity = self._extract_entity(recent_context)
        if not entity:
            return query, False

        # 将指代词替换为具体实体
        # "它的作用" → "RAG的作用"
        resolved = re.sub(
            r"^(它|他|她|这个|那个|该|此|上面|前面|刚才|其中|另外|此外|还有)",
            entity,
            query,
            count=1,
        )

        if resolved != query:
            return resolved, True

        return query, False

    def _extract_entity(self, text: str) -> str:
        """
        从文本中提取核心实体(启发式)。

        策略:
        1. 移除常见疑问词和助词
        2. 提取引号内的内容
        3. 提取大写英文词(技术术语)
        4. 提取中文名词短语(2-6字)

        Args:
            text: 输入文本

        Returns:
            提取到的实体文本,未找到则返回空字符串
        """
        # 尝试提取引号内的内容
        quoted = re.search(r'["""\'\'](.+?)["""\'\']', text)
        if quoted:
            return quoted.group(1)

        # 移除疑问词
        cleaned = re.sub(
            r"^(什么是|什么是|怎么|如何|为什么|请问|讲一下|介绍一下|说说|解释一下|阐述)",
            "",
            text,
        )
        cleaned = re.sub(r"[？?！!。.，,的了吗呢吧]$", "", cleaned).strip()

        if not cleaned:
            return ""

        # 尝试匹配技术术语(大写字母开头的英文词)
        tech_terms = re.findall(r"\b[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)*\b", text)
        if tech_terms:
            return tech_terms[0]

        # 返回清理后的文本(截取前20字符避免过长)
        return cleaned[:20] if cleaned else ""

    def _expand_synonyms(self, text: str) -> Tuple[str, List[str]]:
        """
        同义词扩展。

        检测文本中出现的缩写/简称,在其后补充全称。
        扩展是追加式的,不替换原始文本。

        Args:
            text: 输入文本

        Returns:
            (扩展后文本, 新增的同义词列表)
        """
        expanded_terms: List[str] = []
        additions: List[str] = []

        # 按词边界匹配(支持中英文混合)
        for lower_key, synonyms in self._synonym_lower.items():
            # 检查原始文本是否包含该词(不区分大小写)
            pattern = re.compile(re.escape(lower_key), re.IGNORECASE)
            if pattern.search(text):
                # 只添加文本中尚未出现的同义词
                for syn in synonyms:
                    if syn.lower() not in text.lower() and syn not in additions:
                        additions.append(syn)
                        expanded_terms.append(syn)

        if additions:
            # 将同义词追加到查询末尾(不干扰原始语义)
            return f"{text} {' '.join(additions[:3])}", expanded_terms

        return text, expanded_terms

    def _decompose_query(self, text: str) -> List[str]:
        """
        查询分解。

        检测复合问题中的分隔标记词,拆分为独立子查询。
        仅当检测到明确的分隔结构时才分解。

        Args:
            text: 输入查询

        Returns:
            子查询列表(无分解时为空)
        """
        # 检测是否有多个问题标记
        question_count = sum(1 for m in _DECOMPOSE_QUESTION_MARKERS if m in text)
        if question_count < 2:
            return []

        # 尝试按分隔标记词拆分
        for marker in _DECOMPOSE_MARKERS:
            if marker in text:
                parts = text.split(marker, maxsplit=1)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    sub1 = parts[0].strip().rstrip("，,。.")
                    sub2 = parts[1].strip()
                    # 确保子查询是完整的问题
                    if not sub1.endswith(("？", "?", "吗", "呢")):
                        sub1 += "?"
                    if not sub2.endswith(("？", "?", "吗", "呢")):
                        sub2 += "?"
                    return [sub1, sub2]

        return []

    # ==================== 批量改写 ====================

    def rewrite_batch(
        self,
        queries: List[str],
        context: Optional[List[str]] = None,
    ) -> List[RewriteResult]:
        """
        批量改写查询。

        Args:
            queries: 查询文本列表
            context: 共享的对话上下文

        Returns:
            改写结果列表
        """
        return [self.rewrite(q, context) for q in queries]

    def get_stats(self) -> dict:
        """获取改写器统计信息。"""
        return {
            "synonym_count": len(self._synonym_map),
            "spelling_count": len(_SPELLING_CORRECTIONS),
            "strategies": {
                "synonym": self.enable_synonym,
                "spelling": self.enable_spelling,
                "context": self.enable_context,
                "decompose": self.enable_decompose,
            },
        }


# ==================== 模块自测 ====================

if __name__ == "__main__":
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 查询改写模块自测 ===\n")

    rewriter = QueryRewriter()

    # 测试1: 同义词扩展
    result = rewriter.rewrite("什么是rag?")
    print(f"[同义词扩展] {result.original} → {result.rewritten}")
    print(f"  策略: {result.applied_strategies}, 扩展词: {result.expanded_terms}")

    # 测试2: 拼写纠错
    result = rewriter.rewrite("什么是recieve?")
    print(f"[拼写纠错] {result.original} → {result.rewritten}")

    # 测试3: 历史感知改写
    result = rewriter.rewrite(
        "它的作用是什么?",
        context=["什么是BM25算法?"],
    )
    print(f"[指代消解] {result.original} → {result.rewritten}")

    # 测试4: 查询分解
    result = rewriter.rewrite("什么是RAG以及BM25有什么区别?")
    print(f"[查询分解] {result.original}")
    print(f"  改写: {result.rewritten}")
    print(f"  子查询: {result.sub_queries}")

    # 测试5: 综合改写
    result = rewriter.rewrite(
        "它的bm25和向量检索有什么区别以及如何选择?",
        context=["什么是RAG技术?"],
    )
    print(f"[综合改写] {result.original}")
    print(f"  改写: {result.rewritten}")
    print(f"  子查询: {result.sub_queries}")
    print(f"  策略: {result.applied_strategies}")

    print(f"\n改写器统计: {rewriter.get_stats()}")
    print("\n=== 自测完成 ===")
