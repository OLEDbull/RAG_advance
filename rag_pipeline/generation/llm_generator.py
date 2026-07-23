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
    Chunk, GenerationError, validate_non_empty, tokenize_simple,
)


# ==================== Prompt 模板 ====================

SYSTEM_PROMPT = (
    "你是一个专业的知识问答助手。请基于以下检索到的上下文片段,综合回答用户问题。\n\n"
    "回答要求:\n"
    "1. 综合所有相关上下文片段的信息,组织成连贯、完整的回答\n"
    "2. 尽可能详细地回答问题,包括定义、原理、特点、应用场景等\n"
    "3. 如果上下文中有相关信息,请充分利用,不要轻易说'无法回答'\n"
    "4. 只有当上下文确实完全没有相关内容时,才说明'根据现有资料无法回答'\n"
    "5. 在引用具体信息时,标注来源编号 [1]、[2] 等\n"
    "6. 如果多个片段提供了不同角度的信息,请整合呈现\n"
    "7. 回答使用中文,条理清晰,适当使用列表和分段"
)

CONTEXT_TEMPLATE = (
    "以下是检索到的相关上下文片段(按相关性排序):\n\n"
    "{context_block}\n\n"
    "请综合以上上下文信息,详细回答以下问题。"
)


class BaseLLM(ABC):
    """LLM 抽象基类,定义统一生成接口。"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def generate(self, question: str, context_chunks: List[Chunk],
                 max_tokens: int = 1024,
                 temperature: float = 0.3) -> str:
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
                        temperature: float = 0.3) -> Generator[str, None, None]:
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

        Args:
            question: 用户问题
            context_chunks: 上下文切片

        Returns:
            完整 Prompt 字符串
        """
        if not context_chunks:
            return (
                f"{SYSTEM_PROMPT}\n\n"
                f"注意:未检索到相关上下文,请根据你的知识谨慎回答。\n\n"
                f"问题: {question}"
            )

        # 构建上下文块,带编号
        context_parts = []
        for i, chunk in enumerate(context_chunks, start=1):
            source = chunk.metadata.get("source_path", "未知来源")
            page = chunk.metadata.get("page_number", "")
            page_tag = f" (第{page}页)" if page else ""
            source_short = os.path.basename(source) if source != "未知来源" else source
            context_parts.append(f"[{i}] (来源: {source_short}{page_tag})\n{chunk.content}")

        context_block = "\n\n---\n\n".join(context_parts)
        prompt = CONTEXT_TEMPLATE.format(context_block=context_block)
        prompt += f"\n\n问题: {question}"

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
                 temperature: float = 0.3) -> str:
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

        try:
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

        except GenerationError:
            raise
        except Exception as e:
            raise GenerationError(
                f"Mock 生成失败: {question[:50]}",
                cause=e,
            ) from e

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

    def generate(self, question: str, context_chunks: List[Chunk],
                 max_tokens: int = 1024,
                 temperature: float = 0.3) -> str:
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
            from openai import OpenAI

            # 构建 Prompt
            prompt = self.build_prompt(question, context_chunks)

            # 创建客户端
            client = OpenAI(
                base_url=self.api_base,
                api_key=self.api_key,
            )

            self.logger.info("调用 API 生成: model=%s", self.model)

            # 调用 Chat Completion
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                frequency_penalty=0.3,
                presence_penalty=0.2,
            )

            answer = response.choices[0].message.content.strip()
            self.logger.info("API 生成完成: %d 字符", len(answer))
            return answer

        except ImportError as e:
            raise GenerationError(
                "openai 库未安装,无法使用 API 模式",
                cause=e,
            ) from e
        except GenerationError:
            raise
        except Exception as e:
            raise GenerationError(
                f"API 调用失败: {question[:50]}",
                cause=e,
            ) from e

    def generate_stream(self, question: str, context_chunks: List[Chunk],
                        max_tokens: int = 1024,
                        temperature: float = 0.3) -> Generator[str, None, None]:
        """
        调用 API 流式生成答案(逐 token yield)。

        利用 OpenAI 兼容 API 的 stream 参数,实现实时流式输出。
        适用于 SSE 推送场景。

        Args:
            question: 用户问题
            context_chunks: 上下文切片
            max_tokens: 最大生成 token 数
            temperature: 生成温度

        Yields:
            生成的文本片段

        Raises:
            GenerationError: API 调用失败
        """
        validate_non_empty(question, "question")

        try:
            from openai import OpenAI

            prompt = self.build_prompt(question, context_chunks)
            client = OpenAI(base_url=self.api_base, api_key=self.api_key)

            self.logger.info("调用 API 流式生成: model=%s", self.model)

            stream = client.chat.completions.create(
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
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except ImportError as e:
            raise GenerationError(
                "openai 库未安装,无法使用 API 模式",
                cause=e,
            ) from e
        except GenerationError:
            raise
        except Exception as e:
            raise GenerationError(
                f"API 流式调用失败: {question[:50]}",
                cause=e,
            ) from e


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
