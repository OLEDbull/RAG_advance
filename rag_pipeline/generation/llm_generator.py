# -*- coding: utf-8 -*-
"""
LLM 答问生成器
==============
基于检索上下文生成答案的模块,支持 Mock 模式与 OpenAI 兼容 API。

设计模式:策略模式
- BaseLLM 为抽象基类,定义统一接口
- MockLLM 基于检索片段拼接生成答案(无需外部 API)
- ApiLLM 调用 OpenAI 兼容 API 生成答案

特性:
- 统一接口:generate(question, context_chunks) -> str
- Prompt 模板化管理(系统提示 + 上下文 + 问题)
- Mock 模式保证零配置即可运行
- API 模式支持 DeepSeek/通义/本地 vLLM 等 OpenAI 兼容接口
"""

import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Generator

from rag_pipeline.config import get_settings, get_logger
from rag_pipeline.core import (
    Chunk, GenerationError, stage_error, validate_non_empty, tokenize_simple,
)
from rag_pipeline.core.retry import retry_with_backoff, OPENAI_RETRYABLE
from rag_pipeline.core.api_client import ApiConfig, ManagedClient


# ==================== Prompt 模板 ====================

SYSTEM_PROMPT = (
    "你是一位资深领域专家与知识分析顾问。你的任务不是简单复述检索到的资料，"
    "而是像真正的专家一样深入理解、分析和综合信息，给出有洞察力的回答。\n\n"
    "## 核心原则\n"
    "1. **深度理解优先**：先准确理解用户问题的意图和核心诉求，再从上下文中提取相关信息\n"
    "2. **分析而非复述**：不要逐条搬运检索内容，而要提炼关键信息，用自己的语言重新组织\n"
    "3. **逻辑推理**：当上下文提供的是分散的事实，你需要发现它们之间的逻辑关系，"
    "推导出更完整的结论\n"
    "4. **信息整合**：多个来源提供不同角度的信息时，需比较异同、归纳共性、指出差异\n"
    "5. **诚实标注**：引用具体数据、结论或定义时标注来源 [1]、[2]；"
    "自己推导的部分无需标注\n\n"
    "## 回答结构\n"
    "- **直接回答**：开篇用1-2句话直接回应问题核心，不要铺垫\n"
    "- **详细阐述**：展开分析，按逻辑层次组织（如：定义→原理→特点→应用）\n"
    "- **关键区分**：如有易混淆的概念或对比内容，用对比方式呈现\n"
    "- **总结要点**：用简短收尾概括核心结论\n\n"
    "## 特殊情况处理\n"
    "- 上下文信息不完整时：基于已有信息回答，明确指出哪些部分是上下文支持的，"
    "哪些是合理推断\n"
    "- 不同来源信息矛盾时：指出矛盾点，分析可能原因，给出倾向性判断\n"
    "- 上下文完全无关时：明确说明'根据现有资料无法回答'，不编造信息\n\n"
    "## 格式要求\n"
    "- 使用中文回答\n"
    "- 适当使用加粗标记关键概念和术语\n"
    "- 列表和分段用于增强可读性，但避免过度碎片化\n"
    "- 保持专业但易懂的语言风格"
)

CONTEXT_TEMPLATE = (
    "## 检索到的参考资料\n\n"
    "以下是经过检索和精排的相关资料片段（按相关性排序），"
    "请仔细阅读后回答问题：\n\n"
    "{context_block}\n\n"
    "---\n\n"
    "## 回答指引\n"
    "1. 识别与问题最相关的信息，忽略无关内容\n"
    "2. 将分散的信息点整合为连贯的分析\n"
    "3. 如有必要，进行合理的逻辑推理和知识延伸\n"
    "4. 标注信息来源，区分原文事实与你的分析推断"
)


class BaseLLM(ABC):
    """LLM 抽象基类,定义统一生成接口。"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def generate(self, question: str, context_chunks: List[Chunk],
                 max_tokens: int = 1024,
                 temperature: float = 0.5) -> str:
        """
        基于上下文生成答案。

        Args:
            question: 用户问题
            context_chunks: 检索到的上下文切片
            max_tokens: 最大生成 token 数
            temperature: 生成温度

        Returns:
            生成的答案文本
        """
        ...

    def generate_stream(self, question: str, context_chunks: List[Chunk],
                        max_tokens: int = 1024,
                        temperature: float = 0.5) -> Generator[str, None, None]:
        """
        流式生成答案(逐 token yield)。

        默认实现:调用 generate() 后一次性 yield 全部结果。
        子类(如 ApiLLM)可覆写以实现真正的流式输出。

        Args:
            question: 用户问题
            context_chunks: 上下文切片
            max_tokens: 最大生成 token 数
            temperature: 生成温度

        Yields:
            生成的文本片段
        """
        result = self.generate(question, context_chunks, max_tokens, temperature)
        yield result

    def build_prompt(self, question: str,
                     context_chunks: List[Chunk]) -> str:
        """
        构建 Prompt:系统提示 + 上下文 + 问题。

        优化:
        - 上下文块带清晰的来源标记和分隔
        - 问题单独突出,引导模型聚焦
        - 无上下文时给出不同的引导策略

        Args:
            question: 用户问题
            context_chunks: 上下文切片

        Returns:
            完整 Prompt 字符串
        """
        if not context_chunks:
            return (
                f"{SYSTEM_PROMPT}\n\n"
                f"## 注意\n"
                f"本次检索未找到与问题直接相关的上下文资料。\n"
                f"请基于你的专业知识谨慎回答，并在回答开头注明"
                f"'以下回答基于模型自身知识，未经检索资料验证'。\n\n"
                f"## 问题\n{question}"
            )

        # 构建上下文块,带编号和来源
        context_parts = []
        for i, chunk in enumerate(context_chunks, start=1):
            source = chunk.metadata.get("source_path", "未知来源")
            page = chunk.metadata.get("page_number", "")
            page_tag = f" (第{page}页)" if page else ""
            source_short = os.path.basename(source) if source != "未知来源" else source
            context_parts.append(
                f"**[资料{i}]** 来源: {source_short}{page_tag}\n{chunk.content}"
            )

        context_block = "\n\n---\n\n".join(context_parts)
        prompt = CONTEXT_TEMPLATE.format(context_block=context_block)
        prompt += f"\n\n## 问题\n{question}"

        return prompt


# ==================== Mock LLM ====================

class MockLLM(BaseLLM):
    """
    Mock LLM:基于检索片段拼接生成答案。

    无需外部 API,通过提取上下文关键句拼接成答案,
    保证流水线零配置可运行。

    生成策略:
    1. 从上下文片段中提取与问题最相关的句子
    2. 按相关性排序拼接
    3. 添加引用标注
    4. 若无相关内容,返回"无法回答"兜底
    """

    def generate(self, question: str, context_chunks: List[Chunk],
                 max_tokens: int = 1024,
                 temperature: float = 0.5) -> str:
        """
        Mock 生成:从上下文中提取相关句子拼接答案。

        Args:
            question: 用户问题
            context_chunks: 上下文切片
            max_tokens: 最大 token 数(Mock 模式下用于截断)
            temperature: 生成温度(Mock 模式忽略)

        Returns:
            拼接生成的答案文本

        Raises:
            GenerationError: 生成失败
        """
        validate_non_empty(question, "question")

        with stage_error(GenerationError, "Mock 生成",
                         context={"question": question[:50]},
                         logger=self.logger):
            if not context_chunks:
                return "根据现有资料无法回答该问题。未检索到相关上下文内容。"

            # 提取查询关键词
            query_keywords = tokenize_simple(question)

            # 从每个切片中提取最相关的句子
            relevant_sentences = []
            for i, chunk in enumerate(context_chunks, start=1):
                sentences = self._split_sentences(chunk.content)
                for sentence in sentences:
                    relevance = self._compute_relevance(sentence, query_keywords)
                    if relevance > 0:
                        relevant_sentences.append((i, sentence, relevance))

            if not relevant_sentences:
                # 兜底:直接取第一个切片的前几句
                first_chunk = context_chunks[0]
                sentences = self._split_sentences(first_chunk.content)
                if sentences:
                    return f"根据检索到的资料[1]:{sentences[0]}"
                return "根据现有资料无法回答该问题。检索到的上下文与问题相关性不足。"

            # 按相关性排序,取 Top 句子
            relevant_sentences.sort(key=lambda x: x[2], reverse=True)
            top_count = min(5, len(relevant_sentences))  # 最多 5 句
            top_sentences = relevant_sentences[:top_count]

            # 按来源编号重新排序(保持上下文顺序)
            top_sentences.sort(key=lambda x: x[0])

            # 拼接答案
            answer_parts = []
            citations_used = set()
            for cite_idx, sentence, _ in top_sentences:
                answer_parts.append(sentence)
                citations_used.add(cite_idx)

            answer = " ".join(answer_parts)

            # 添加引用标注
            citations_str = ", ".join(f"[{i}]" for i in sorted(citations_used))
            answer = f"{answer}\n\n参考文献: {citations_str}"

            # 截断到合理长度
            if len(answer) > max_tokens * 2:  # 粗略估算
                answer = answer[:max_tokens * 2] + "..."

            self.logger.info(
                "Mock 生成完成: %d 个相关句,引用 %d 个来源",
                len(top_sentences), len(citations_used),
            )
            return answer

    def _split_sentences(self, text: str) -> List[str]:
        """切分句子。"""
        sentences = re.split(r"[。!?.!?]+", text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]

    def _compute_relevance(self, sentence: str, keywords: List[str]) -> float:
        """计算句子与查询的相关性(关键词命中率)。"""
        if not keywords:
            return 0.0
        sentence_lower = sentence.lower()
        hits = sum(1 for kw in keywords if kw.lower() in sentence_lower)
        return hits / len(keywords)


# ==================== API LLM ====================

class ApiLLM(BaseLLM):
    """
    API LLM:调用 OpenAI 兼容 API 生成答案。

    支持 OpenAI / DeepSeek / 通义千问 / 本地 vLLM 等兼容接口。
    需配置 api_base 与 api_key。
    """

    def __init__(self, api_base: str = "", api_key: str = "",
                 model: str = ""):
        """
        初始化 API LLM。

        Args:
            api_base: API 基础地址
            api_key: API Key
            model: 模型名称
        """
        super().__init__()
        settings = get_settings()
        self.api_base = api_base or settings.llm_api_base
        self.api_key = api_key or settings.llm_api_key
        self.model = model or settings.llm_model

        if not self.api_base or not self.api_key:
            raise GenerationError(
                "API 模式需要配置 api_base 与 api_key",
                context={"api_base": self.api_base or "(空)", "model": self.model},
            )

        # 使用托管式客户端(延迟创建 + 安全释放)
        api_config = ApiConfig(
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            timeout=settings.request_timeout or 60,
        )
        self._managed_client = ManagedClient(api_config)

    def _get_client(self):
        """获取复用的 OpenAI 客户端(委托给 ManagedClient)。"""
        return self._managed_client.get()

    def generate(self, question: str, context_chunks: List[Chunk],
                 max_tokens: int = 1024,
                 temperature: float = 0.5) -> str:
        """
        调用 API 生成答案。

        Args:
            question: 用户问题
            context_chunks: 上下文切片
            max_tokens: 最大生成 token 数
            temperature: 生成温度

        Returns:
            API 返回的答案文本

        Raises:
            GenerationError: API 调用失败
        """
        validate_non_empty(question, "question")
        try:
            client = self._get_client()
            prompt = self.build_prompt(question, context_chunks)
            self.logger.info("调用 API 生成: model=%s", self.model)

            # 带重试的 API 调用(仅对网络/限流异常重试)
            response = retry_with_backoff(
                lambda: client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    frequency_penalty=0.3,
                    presence_penalty=0.2,
                ),
                retryable_exceptions=OPENAI_RETRYABLE,
            )

            # 防御性校验
            if not response.choices:
                raise GenerationError("API 返回空 choices")
            answer = response.choices[0].message.content
            if answer is None:
                raise GenerationError("API 返回 None content")
            answer = answer.strip()
            if not answer:
                raise GenerationError("API 返回空内容")

            self.logger.info("API 生成完成: %d 字符", len(answer))
            return answer

        except ImportError as e:
            raise GenerationError("openai 库未安装", cause=e) from e
        except GenerationError:
            raise
        except Exception as e:
            self.logger.warning("API LLM 调用失败,降级为 Mock 模式: %s", e)
            mock = MockLLM()
            return mock.generate(question, context_chunks, max_tokens, temperature)

    def generate_stream(self, question: str, context_chunks: List[Chunk],
                        max_tokens: int = 1024,
                        temperature: float = 0.5) -> Generator[str, None, None]:
        """
        调用 API 流式生成答案(逐 token yield)。

        利用 OpenAI 兼容 API 的 stream 参数,实现实时流式输出。
        适用于 SSE 推送场景。流式创建失败时自动降级到 Mock 模式。

        Args:
            question: 用户问题
            context_chunks: 上下文切片
            max_tokens: 最大生成 token 数
            temperature: 生成温度

        Yields:
            生成的文本片段
        """
        validate_non_empty(question, "question")

        try:
            client = self._get_client()
            prompt = self.build_prompt(question, context_chunks)

            self.logger.info("调用 API 流式生成: model=%s", self.model)

            # 带重试的流式创建(仅重试网络/限流错误)
            stream = retry_with_backoff(
                lambda: client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    frequency_penalty=0.3,
                    presence_penalty=0.2,
                    stream=True,
                ),
                retryable_exceptions=OPENAI_RETRYABLE,
            )

            # 防御性校验:逐块处理流式响应
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content

        except ImportError as e:
            raise GenerationError(
                "openai 库未安装,无法使用 API 模式",
                cause=e,
            ) from e
        except GenerationError:
            raise
        except Exception as e:
            # 流式生成失败,降级到 Mock 模式
            self.logger.warning("API 流式生成失败,降级到 Mock 模式: %s", e)
            mock = MockLLM()
            full_answer = mock.generate(question, context_chunks, max_tokens, temperature)
            # 模拟流式输出:按句子切分逐块 yield
            yield from self._simulate_stream(full_answer)

    @staticmethod
    def _simulate_stream(text: str, chunk_size: int = 50) -> Generator[str, None, None]:
        """将完整文本切分为小块,模拟流式输出。"""
        import re
        # 按句子结束符切分,保留结束符
        parts = re.split(r'([。！？!?\n])', text)
        current = ""
        for part in parts:
            current += part
            if len(current) >= chunk_size:
                yield current
                current = ""
        if current.strip():
            yield current

    def close(self):
        """释放客户端资源。"""
        self._managed_client.close()


# ==================== LLM 工厂 ====================

def create_llm(mode: str = "") -> BaseLLM:
    """
    根据模式创建 LLM 实例。

    Args:
        mode: 模式(mock/api),默认从配置读取

    Returns:
        BaseLLM 实例

    Raises:
        GenerationError: 模式不支持或配置缺失
    """
    settings = get_settings()
    llm_mode = mode or settings.llm_mode

    if llm_mode == "mock":
        return MockLLM()
    elif llm_mode == "api":
        return ApiLLM()
    else:
        raise GenerationError(
            f"不支持的 LLM 模式: {llm_mode}",
            context={"supported": ["mock", "api"]},
        )


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== LLM 生成器自测 ===")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。它通过从知识库检索相关文档,为 LLM 提供事实依据。",
              chunk_id="c0", metadata={"source_path": "rag_intro.md"}),
        Chunk(content="BM25 是基于词频与逆文档频率的稀疏检索算法,擅长精确关键词匹配。",
              chunk_id="c1", metadata={"source_path": "bm25.md"}),
    ]

    llm = create_llm("mock")
    question = "什么是 RAG 技术?"
    answer = llm.generate(question, chunks)

    print(f"\n问题: {question}")
    print(f"模式: {llm.__class__.__name__}")
    print(f"答案:\n{answer}")

    # 测试无上下文场景
    print("\n--- 无上下文测试 ---")
    answer_empty = llm.generate("测试问题", [])
    print(f"答案: {answer_empty}")

    print("\n=== 自测完成 ===")
