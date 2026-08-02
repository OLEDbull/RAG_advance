# -*- coding: utf-8 -*-
"""
查询改写器高级单元测试
======================
覆盖 QueryRewriter 的全部改写策略与 RewriteResult 数据结构。

注:本模块为纯规则驱动的查询改写器(不依赖 LLM),测试覆盖:
- 同义词扩展(内置词典 + 自定义词典合并)
- 拼写纠错(中英文常见错误)
- 历史感知改写(指代消解,基于对话上下文)
- 查询分解(复合问题拆分为子查询)
- 实体提取(引号内容 / 技术术语 / 清理后文本)
- 批量改写、统计信息、边界与错误路径

运行: pytest tests/test_query_rewriter_advanced.py -v
"""

import pytest

from rag_pipeline.retrieval.query_rewriter import (
    QueryRewriter,
    RewriteResult,
    _SYNONYM_MAP,
    _SPELLING_CORRECTIONS,
    _PRONOUN_PATTERNS,
    _DECOMPOSE_MARKERS,
    _DECOMPOSE_QUESTION_MARKERS,
)


# ==================== RewriteResult 数据结构测试 ====================

class TestRewriteResult:
    """测试 RewriteResult 数据类。"""

    def test_is_rewritten_false_when_unchanged(self):
        """未发生改写时 is_rewritten 应为 False。"""
        result = RewriteResult(original="查询", rewritten="查询")
        assert result.is_rewritten is False

    def test_is_rewritten_true_when_changed(self):
        """改写后文本不同时 is_rewritten 应为 True。"""
        result = RewriteResult(original="查询", rewritten="改写后的查询")
        assert result.is_rewritten is True

    def test_is_rewritten_true_when_has_sub_queries(self):
        """有子查询时 is_rewritten 应为 True(即使文本未变)。"""
        result = RewriteResult(
            original="查询", rewritten="查询", sub_queries=["子查询1"]
        )
        assert result.is_rewritten is True

    def test_default_fields_empty(self):
        """默认构造时 sub_queries 等列表字段应为空。"""
        result = RewriteResult(original="a", rewritten="a")
        assert result.sub_queries == []
        assert result.applied_strategies == []
        assert result.expanded_terms == []

    def test_to_dict_contains_all_fields(self):
        """to_dict 应包含全部字段及 is_rewritten 计算属性。"""
        result = RewriteResult(
            original="原始",
            rewritten="改写",
            sub_queries=["子1"],
            applied_strategies=["同义词扩展"],
            expanded_terms=["扩展词"],
        )
        d = result.to_dict()
        assert d["original"] == "原始"
        assert d["rewritten"] == "改写"
        assert d["sub_queries"] == ["子1"]
        assert d["applied_strategies"] == ["同义词扩展"]
        assert d["expanded_terms"] == ["扩展词"]
        assert d["is_rewritten"] is True


# ==================== 初始化与配置测试 ====================

class TestRewriterInit:
    """测试 QueryRewriter 初始化与策略开关。"""

    def test_init_default_all_enabled(self):
        """默认初始化应启用全部策略。"""
        rewriter = QueryRewriter()
        assert rewriter.enable_synonym is True
        assert rewriter.enable_spelling is True
        assert rewriter.enable_context is True
        assert rewriter.enable_decompose is True

    def test_init_disable_strategies(self):
        """应支持独立开关各策略。"""
        rewriter = QueryRewriter(
            enable_synonym=False,
            enable_spelling=False,
            enable_context=False,
            enable_decompose=False,
        )
        assert rewriter.enable_synonym is False
        assert rewriter.enable_spelling is False
        assert rewriter.enable_context is False
        assert rewriter.enable_decompose is False

    def test_init_custom_synonyms_merged(self):
        """自定义同义词应与内置词典合并。"""
        rewriter = QueryRewriter(
            custom_synonyms={"abc": ["ABC", "自定义术语"]}
        )
        assert "abc" in rewriter._synonym_map
        assert rewriter._synonym_map["abc"] == ["ABC", "自定义术语"]
        # 内置词典仍存在
        assert "rag" in rewriter._synonym_map

    def test_init_custom_synonyms_override_builtin(self):
        """自定义同义词同键时应覆盖内置值。"""
        rewriter = QueryRewriter(
            custom_synonyms={"rag": ["自定义RAG含义"]}
        )
        assert rewriter._synonym_map["rag"] == ["自定义RAG含义"]

    def test_synonym_lower_index_built(self):
        """应构建小写查找索引以加速匹配。"""
        rewriter = QueryRewriter()
        assert "rag" in rewriter._synonym_lower
        assert "bm25" in rewriter._synonym_lower


# ==================== rewrite 主流程测试 ====================

class TestRewrite:
    """测试 rewrite 主流程与策略链。"""

    def test_rewrite_empty_query(self):
        """空查询应原样返回,不应用任何策略。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("")
        assert result.rewritten == ""
        assert result.applied_strategies == []
        assert result.is_rewritten is False

    def test_rewrite_whitespace_query(self):
        """纯空白查询应原样返回。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("   ")
        assert result.rewritten == "   "
        assert result.applied_strategies == []

    def test_rewrite_none_query(self):
        """None 查询应原样返回(不报错)。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(None)  # type: ignore
        assert result.rewritten is None
        assert result.applied_strategies == []

    def test_rewrite_strips_whitespace(self):
        """非空查询应去除首尾空白后处理。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("  rag  ")
        assert result.original == "rag"
        assert result.rewritten != ""

    def test_rewrite_no_change_when_no_strategy_applies(self):
        """无策略可应用时改写文本应等于原始文本。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("普通文本没有任何特殊标记")
        assert result.rewritten == "普通文本没有任何特殊标记"
        assert result.applied_strategies == []
        assert result.is_rewritten is False

    def test_rewrite_idempotent(self):
        """相同输入应产生相同输出(幂等)。"""
        rewriter = QueryRewriter()
        r1 = rewriter.rewrite("什么是rag?")
        r2 = rewriter.rewrite("什么是rag?")
        assert r1.rewritten == r2.rewritten
        assert r1.expanded_terms == r2.expanded_terms


# ==================== 拼写纠错测试 ====================

class TestSpellingCorrection:
    """测试拼写纠错策略。"""

    def test_correct_spelling_english(self):
        """应修正英文常见拼写错误。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("如何 recieve 邮件?")
        assert "recieve" not in result.rewritten
        assert "receive" in result.rewritten
        assert "拼写纠错" in result.applied_strategies

    def test_correct_spelling_chinese(self):
        """应修正中文常见错别字。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("在在这个的的句子中")
        assert "在在" not in result.rewritten
        assert "的的" not in result.rewritten

    def test_correct_spelling_no_change(self):
        """无拼写错误时应返回原文本且 changed=False。"""
        rewriter = QueryRewriter()
        corrected, changed = rewriter._correct_spelling("正常文本")
        assert corrected == "正常文本"
        assert changed is False

    def test_correct_spelling_preserves_case_pattern(self):
        """纠错应使用词典中的修正形式替换(IGNORECASE 匹配)。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("Recieve 是错误的拼写")
        # 词典中 receive 为小写,IGNORECASE 匹配后替换为小写形式
        assert "receive" in result.rewritten.lower()
        assert "recieve" not in result.rewritten.lower()

    def test_spelling_disabled(self):
        """禁用拼写纠错时不应修正。"""
        rewriter = QueryRewriter(enable_spelling=False)
        result = rewriter.rewrite("如何 recieve 邮件?")
        assert "recieve" in result.rewritten
        assert "拼写纠错" not in result.applied_strategies

    def test_correct_spelling_multiple_errors(self):
        """应同时修正多个拼写错误。"""
        rewriter = QueryRewriter()
        corrected, changed = rewriter._correct_spelling("recieve and seperate")
        assert changed is True
        assert "receive" in corrected
        assert "separate" in corrected


# ==================== 同义词扩展测试 ====================

class TestSynonymExpansion:
    """测试同义词扩展策略。"""

    def test_expand_synonyms_rag(self):
        """应扩展 RAG 缩写为全称。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是rag?")
        assert "同义词扩展" in result.applied_strategies
        # 扩展词应包含 RAG / 检索增强生成 等
        assert "RAG" in result.expanded_terms or "检索增强生成" in result.expanded_terms

    def test_expand_synonyms_bm25(self):
        """应扩展 BM25 缩写。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("bm25 算法原理")
        assert "同义词扩展" in result.applied_strategies
        assert "BM25" in result.expanded_terms or "Okapi BM25" in result.expanded_terms

    def test_expand_synonyms_case_insensitive(self):
        """同义词匹配应不区分大小写。"""
        rewriter = QueryRewriter()
        result_lower = rewriter.rewrite("什么是llm?")
        result_upper = rewriter.rewrite("什么是LLM?")
        # 两者都应触发扩展
        assert "同义词扩展" in result_lower.applied_strategies
        assert "同义词扩展" in result_upper.applied_strategies

    def test_expand_synonyms_no_duplicates(self):
        """扩展词不应重复添加已存在的同义词。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("RAG 检索增强生成技术")
        # "RAG" 和 "检索增强生成" 已在文本中,不应重复出现在 expanded_terms
        assert "RAG" not in result.expanded_terms

    def test_expand_synonyms_appends_to_end(self):
        """扩展词应追加到查询末尾,不替换原始文本。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是rag?")
        assert result.rewritten.startswith("什么是rag?") or result.rewritten.startswith("什么是RAG")

    def test_expand_synonyms_no_match(self):
        """无匹配缩写时不应扩展。"""
        rewriter = QueryRewriter()
        expanded_text, terms = rewriter._expand_synonyms("完全普通的中文句子")
        assert expanded_text == "完全普通的中文句子"
        assert terms == []

    def test_expand_synonyms_custom(self):
        """自定义同义词应能被扩展。"""
        rewriter = QueryRewriter(
            custom_synonyms={"k8s": ["Kubernetes", "k8s编排系统"]}
        )
        result = rewriter.rewrite("k8s 部署")
        assert "Kubernetes" in result.expanded_terms

    def test_synonym_disabled(self):
        """禁用同义词扩展时不应扩展。"""
        rewriter = QueryRewriter(enable_synonym=False)
        result = rewriter.rewrite("什么是rag?")
        assert "同义词扩展" not in result.applied_strategies


# ==================== 历史感知改写(指代消解)测试 ====================

class TestCoreferenceResolution:
    """测试历史感知改写(指代消解)。"""

    def test_resolve_coreference_basic(self):
        """应将指代词替换为上下文中的实体。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "它的作用是什么?",
            context=["什么是BM25算法?"],
        )
        assert "指代消解" in result.applied_strategies
        assert "它" not in result.rewritten or result.rewritten != "它的作用是什么?"

    def test_resolve_coreference_no_context(self):
        """无上下文时不应进行指代消解。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("它的作用是什么?")
        assert "指代消解" not in result.applied_strategies

    def test_resolve_coreference_no_pronoun(self):
        """查询无指代词时不应改写。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "RAG 的作用是什么?",
            context=["什么是RAG?"],
        )
        assert "指代消解" not in result.applied_strategies

    def test_resolve_coreference_empty_context_list(self):
        """空上下文列表应直接返回不改写。"""
        rewriter = QueryRewriter()
        resolved, changed = rewriter._resolve_coreference("它的作用", [])
        assert resolved == "它的作用"
        assert changed is False

    def test_resolve_coreference_no_pattern_match(self):
        """不匹配任何指代模式时应返回不改写。"""
        rewriter = QueryRewriter()
        resolved, changed = rewriter._resolve_coreference(
            "RAG是什么", ["什么是RAG?"]
        )
        assert changed is False

    def test_resolve_coreference_empty_recent_context(self):
        """最近上下文为空字符串时应返回不改写。"""
        rewriter = QueryRewriter()
        resolved, changed = rewriter._resolve_coreference(
            "它的作用", [""]
        )
        assert changed is False

    def test_resolve_coreference_no_entity_extracted(self):
        """无法从上下文提取实体时应返回不改写。"""
        rewriter = QueryRewriter()
        # "什么是？" 经清理后为空字符串,无法提取实体
        resolved, changed = rewriter._resolve_coreference(
            "它的作用", ["什么是？"]
        )
        assert changed is False

    def test_resolve_coreference_zhijiao_pattern(self):
        """应匹配 '这个' / '该' / '此' 等指代词。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "这个的原理是什么?",
            context=["什么是FAISS?"],
        )
        assert "指代消解" in result.applied_strategies

    def test_resolve_coreference_shangmian_pattern(self):
        """应匹配 '上面提到的' 上下文引用模式。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "上面提到的内容是什么?",
            context=["什么是MIMO技术?"],
        )
        assert "指代消解" in result.applied_strategies

    def test_resolve_coreference_qizhong_pattern(self):
        """应匹配 '其中' / '另外' 等延续追问模式。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "其中的特点是?",
            context=["什么是OFDM?"],
        )
        assert "指代消解" in result.applied_strategies

    def test_context_disabled(self):
        """禁用历史感知改写时不应消解指代。"""
        rewriter = QueryRewriter(enable_context=False)
        result = rewriter.rewrite(
            "它的作用是什么?",
            context=["什么是BM25算法?"],
        )
        assert "指代消解" not in result.applied_strategies


# ==================== 实体提取测试 ====================

class TestExtractEntity:
    """测试 _extract_entity 实体提取启发式。"""

    def test_extract_entity_quoted(self):
        """应优先提取引号内的内容。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity('什么是"检索增强生成"技术?')
        assert entity == "检索增强生成"

    def test_extract_entity_single_quoted(self):
        """应提取单引号内的内容。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity("什么是'BM25'算法?")
        assert entity == "BM25"

    def test_extract_entity_tech_term(self):
        """应提取大写字母开头的技术术语。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity("什么是 FAISS 库?")
        assert entity == "FAISS"

    def test_extract_entity_strips_question_words(self):
        """应移除疑问词后返回清理文本。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity("什么是检索增强生成")
        # 移除 "什么是" 后清理
        assert "检索增强生成" in entity

    def test_extract_entity_strips_punctuation(self):
        """应移除末尾标点。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity("介绍一下BM25算法？")
        assert "？" not in entity

    def test_extract_entity_empty_text(self):
        """空文本应返回空字符串。"""
        rewriter = QueryRewriter()
        assert rewriter._extract_entity("") == ""

    def test_extract_entity_truncated_to_20_chars(self):
        """提取结果应截取前 20 字符避免过长。"""
        rewriter = QueryRewriter()
        long_text = "这是一个非常非常非常非常非常非常非常非常非常长的实体描述文本"
        entity = rewriter._extract_entity(long_text)
        assert len(entity) <= 20

    def test_extract_entity_multi_word_tech_term(self):
        """应提取多词技术术语(如 'Machine Learning')。"""
        rewriter = QueryRewriter()
        entity = rewriter._extract_entity("什么是 Machine Learning 技术?")
        assert "Machine" in entity


# ==================== 查询分解测试 ====================

class TestQueryDecomposition:
    """测试查询分解策略。"""

    def test_decompose_query_basic(self):
        """应将复合问题拆分为子查询。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是RAG以及BM25有什么区别?")
        assert "查询分解" in result.applied_strategies
        assert len(result.sub_queries) == 2

    def test_decompose_query_adds_question_mark(self):
        """子查询应以问号结尾。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是RAG以及BM25有什么区别?")
        for sub in result.sub_queries:
            assert sub.endswith(("？", "?", "吗", "呢"))

    def test_decompose_no_split_when_single_question(self):
        """单问题不应分解。"""
        rewriter = QueryRewriter()
        sub_queries = rewriter._decompose_query("什么是RAG?")
        assert sub_queries == []

    def test_decompose_no_split_when_no_marker(self):
        """无分隔标记词时不应分解。"""
        rewriter = QueryRewriter()
        # 两个问号但无分隔词
        sub_queries = rewriter._decompose_query("什么是RAG？什么是BM25？")
        assert sub_queries == []

    def test_decompose_with_haiyou_marker(self):
        """应按 '还有' 标记拆分。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是RAG还有向量检索是什么?")
        assert "查询分解" in result.applied_strategies
        assert len(result.sub_queries) == 2

    def test_decompose_with_tongshi_marker(self):
        """应按 '同时' 标记拆分。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是RAG同时BM25是什么?")
        assert len(result.sub_queries) == 2

    def test_decompose_disabled(self):
        """禁用查询分解时不应拆分。"""
        rewriter = QueryRewriter(enable_decompose=False)
        result = rewriter.rewrite("什么是RAG以及BM25有什么区别?")
        assert "查询分解" not in result.applied_strategies
        assert result.sub_queries == []

    def test_decompose_strips_trailing_punctuation(self):
        """拆分后的第一部分应去除末尾逗号/句号。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是RAG，以及BM25是什么?")
        if result.sub_queries:
            assert not result.sub_queries[0].endswith(("，", ","))

    def test_decompose_insufficient_question_markers(self):
        """问题标记不足 2 个时不应分解。"""
        rewriter = QueryRewriter()
        # 仅一个问号 + 分隔词,question_count < 2
        sub_queries = rewriter._decompose_query("RAG以及BM25")
        assert sub_queries == []


# ==================== 批量改写测试 ====================

class TestRewriteBatch:
    """测试 rewrite_batch 批量改写。"""

    def test_rewrite_batch_returns_list(self):
        """批量改写应返回与输入等长的结果列表。"""
        rewriter = QueryRewriter()
        queries = ["什么是rag?", "bm25原理", "普通文本"]
        results = rewriter.rewrite_batch(queries)
        assert len(results) == 3
        assert all(isinstance(r, RewriteResult) for r in results)

    def test_rewrite_batch_with_context(self):
        """批量改写应支持共享上下文。"""
        rewriter = QueryRewriter()
        queries = ["它的作用是什么?", "它的原理是什么?"]
        results = rewriter.rewrite_batch(queries, context=["什么是BM25?"])
        assert len(results) == 2
        # 至少部分应用了指代消解
        assert any("指代消解" in r.applied_strategies for r in results)

    def test_rewrite_batch_empty_list(self):
        """空查询列表应返回空列表。"""
        rewriter = QueryRewriter()
        assert rewriter.rewrite_batch([]) == []

    def test_rewrite_batch_consistent_with_single(self):
        """批量改写结果应与逐条改写一致。"""
        rewriter = QueryRewriter()
        queries = ["什么是rag?", "bm25原理"]
        batch_results = rewriter.rewrite_batch(queries)
        single_results = [rewriter.rewrite(q) for q in queries]
        for br, sr in zip(batch_results, single_results):
            assert br.rewritten == sr.rewritten


# ==================== 统计信息测试 ====================

class TestGetStats:
    """测试 get_stats 统计信息。"""

    def test_get_stats_default(self):
        """默认改写器的统计信息应正确。"""
        rewriter = QueryRewriter()
        stats = rewriter.get_stats()
        assert stats["synonym_count"] == len(_SYNONYM_MAP)
        assert stats["spelling_count"] == len(_SPELLING_CORRECTIONS)
        assert stats["strategies"]["synonym"] is True
        assert stats["strategies"]["spelling"] is True
        assert stats["strategies"]["context"] is True
        assert stats["strategies"]["decompose"] is True

    def test_get_stats_with_custom_synonyms(self):
        """自定义同义词应反映在统计数量中。"""
        rewriter = QueryRewriter(
            custom_synonyms={"a": ["A"], "b": ["B"]}
        )
        stats = rewriter.get_stats()
        assert stats["synonym_count"] == len(_SYNONYM_MAP) + 2

    def test_get_stats_disabled_strategies(self):
        """禁用的策略应反映在统计中。"""
        rewriter = QueryRewriter(
            enable_synonym=False, enable_decompose=False
        )
        stats = rewriter.get_stats()
        assert stats["strategies"]["synonym"] is False
        assert stats["strategies"]["decompose"] is False
        assert stats["strategies"]["spelling"] is True


# ==================== 综合改写测试 ====================

class TestCompositeRewrite:
    """测试多策略组合的复杂改写场景。"""

    def test_composite_spelling_then_synonym(self):
        """拼写纠错应在同义词扩展之前执行。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite("什么是rag的recieve?")
        assert "拼写纠错" in result.applied_strategies
        assert "同义词扩展" in result.applied_strategies
        # 拼写纠错策略应排在同义词扩展之前
        idx_spelling = result.applied_strategies.index("拼写纠错")
        idx_synonym = result.applied_strategies.index("同义词扩展")
        assert idx_spelling < idx_synonym

    def test_composite_all_strategies(self):
        """综合场景:指代消解 + 拼写纠错 + 同义词扩展 + 查询分解。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "它的bm25和向量检索有什么区别以及如何选择?",
            context=["什么是RAG技术?"],
        )
        # 应应用了多个策略
        assert len(result.applied_strategies) >= 2
        assert result.is_rewritten is True
        assert len(result.sub_queries) >= 1

    def test_composite_context_then_synonym(self):
        """指代消解在同义词扩展之前,扩展应基于消解后的文本。"""
        rewriter = QueryRewriter()
        result = rewriter.rewrite(
            "它的作用是什么?",
            context=["什么是bm25算法?"],
        )
        if "指代消解" in result.applied_strategies and "同义词扩展" in result.applied_strategies:
            idx_context = result.applied_strategies.index("指代消解")
            idx_synonym = result.applied_strategies.index("同义词扩展")
            assert idx_context < idx_synonym


# ==================== 模块级常量测试 ====================

class TestModuleConstants:
    """测试模块级常量的完整性。"""

    def test_synonym_map_non_empty(self):
        """同义词词典不应为空。"""
        assert len(_SYNONYM_MAP) > 0
        assert "rag" in _SYNONYM_MAP

    def test_spelling_corrections_non_empty(self):
        """拼写纠错表不应为空。"""
        assert len(_SPELLING_CORRECTIONS) > 0
        assert "recieve" in _SPELLING_CORRECTIONS

    def test_pronoun_patterns_compiled(self):
        """指代模式应为已编译的正则表达式。"""
        assert len(_PRONOUN_PATTERNS) > 0
        for pattern, name in _PRONOUN_PATTERNS:
            assert hasattr(pattern, "match")
            assert isinstance(name, str)

    def test_decompose_markers_non_empty(self):
        """分解标记词列表不应为空。"""
        assert len(_DECOMPOSE_MARKERS) > 0
        assert "以及" in _DECOMPOSE_MARKERS

    def test_decompose_question_markers_non_empty(self):
        """问题标记词列表不应为空。"""
        assert len(_DECOMPOSE_QUESTION_MARKERS) > 0
