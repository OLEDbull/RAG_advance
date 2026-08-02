# -*- coding: utf-8 -*-
"""
引用溯源器
==========
从生成答案中提取引用标注,关联到具体的检索来源切片。

功能:
1. 解析答案中的引用标记([1]、[2] 等)
2. 将引用编号映射到对应的 Chunk
3. 构建引用关系链(答案段落 -> 来源切片)
4. 生成可读的引用清单

设计原则:
- 容错处理:答案中引用编号可能缺失或越界,需安全降级
- 双向映射:既支持从答案提取引用,也支持从切片查找被引用位置
"""

import re
from typing import List, Dict, Any

from rag_pipeline.config import get_logger
from rag_pipeline.core import Chunk, GenerationError, stage_error


class CitationTracer:
    """
    引用溯源器:解析答案中的引用标记,关联来源切片。

    用法:
        tracer = CitationTracer()
        citations = tracer.trace(answer, context_chunks)
    """

    # 引用标记正则:[1] [1,2] [1-3] [1, 2, 3]
    _CITATION_PATTERN = re.compile(
        r"\[(\d+(?:\s*[-,，]\s*\d+)*)\]"
    )

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def trace(self, answer: str,
              context_chunks: List[Chunk]) -> Dict[str, Any]:
        """
        解析答案中的引用标记,关联到来源切片。

        Args:
            answer: LLM 生成的答案文本
            context_chunks: 提供给 LLM 的上下文切片(按编号顺序)

        Returns:
            引用溯源结果字典:
            {
                "citations": [1, 2, 3],       # 引用编号列表
                "citation_map": {1: Chunk},    # 编号 -> Chunk 映射
                "cited_chunks": [Chunk, ...],  # 被引用的 Chunk 列表
                "uncited_chunks": [Chunk, ...],# 未被引用的 Chunk 列表
                "citation_count": 3,           # 引用总数
                "coverage_rate": 0.6,          # 引用覆盖率
            }

        Raises:
            GenerationError: 溯源失败
        """
        if not answer:
            return self._empty_result(context_chunks)

        with stage_error(GenerationError, "引用溯源失败", logger=self.logger):
            # 提取所有引用编号
            citation_nums = self._extract_citations(answer)

            # 构建编号 -> Chunk 映射
            citation_map: Dict[int, Chunk] = {}
            for num in citation_nums:
                if 1 <= num <= len(context_chunks):
                    citation_map[num] = context_chunks[num - 1]
                else:
                    self.logger.warning(
                        "引用编号 %d 越界(上下文共 %d 个切片)",
                        num, len(context_chunks),
                    )

            # 分类被引用与未被引用的切片
            cited_chunks = list(citation_map.values())
            cited_ids = {c.chunk_id for c in cited_chunks}
            uncited_chunks = [
                c for c in context_chunks if c.chunk_id not in cited_ids
            ]

            # 计算覆盖率
            coverage_rate = (
                len(citation_map) / len(context_chunks)
                if context_chunks else 0.0
            )

            result = {
                "citations": sorted(citation_map.keys()),
                "citation_map": citation_map,
                "cited_chunks": cited_chunks,
                "uncited_chunks": uncited_chunks,
                "citation_count": len(citation_map),
                "coverage_rate": round(coverage_rate, 3),
            }

            self.logger.info(
                "引用溯源完成: %d 个引用,覆盖率 %.1f%%",
                result["citation_count"], coverage_rate * 100,
            )
            return result

    def _extract_citations(self, text: str) -> List[int]:
        """
        从文本中提取所有引用编号。

        支持:[1] [2] [1,2] [1-3] [1, 2, 3] [1-3,5] 等混合格式

        Args:
            text: 答案文本

        Returns:
            去重后的引用编号列表
        """
        numbers = set()
        for match in self._CITATION_PATTERN.finditer(text):
            raw = match.group(1)
            # 先按逗号(中英文)拆分,再处理每段中的范围
            parts = re.split(r"[,，]", raw)
            for part in parts:
                part = part.strip()
                if "-" in part:
                    # 范围格式 [1-3]
                    range_parts = part.split("-")
                    if len(range_parts) == 2:
                        try:
                            start = int(range_parts[0].strip())
                            end = int(range_parts[1].strip())
                            if start <= end:
                                for n in range(start, end + 1):
                                    numbers.add(n)
                        except ValueError:
                            pass
                else:
                    try:
                        numbers.add(int(part))
                    except ValueError:
                        pass
        return sorted(numbers)

    def get_citation_list(self, citation_map: Dict[int, Chunk]) -> List[Dict]:
        """
        生成可读的引用清单。

        Args:
            citation_map: 编号 -> Chunk 映射

        Returns:
            引用清单列表,每项 {number, source, content_preview, page}
        """
        citation_list = []
        for num in sorted(citation_map.keys()):
            chunk = citation_map[num]
            source = chunk.metadata.get("source_path", "未知来源")
            page = chunk.metadata.get("page_number", "")
            preview = chunk.content[:80].replace("\n", " ") + "..."
            citation_list.append({
                "number": num,
                "source": source,
                "page": page,
                "content_preview": preview,
                "chunk_id": chunk.chunk_id,
            })
        return citation_list

    def format_citations(self, citation_map: Dict[int, Chunk]) -> str:
        """
        格式化引用清单为可读字符串。

        Args:
            citation_map: 编号 -> Chunk 映射

        Returns:
            格式化的引用清单字符串
        """
        items = self.get_citation_list(citation_map)
        if not items:
            return "无引用"

        lines = ["参考文献:"]
        for item in items:
            page_tag = f" 第{item['page']}页" if item["page"] else ""
            lines.append(f"  [{item['number']}] {item['source']}{page_tag}")
            lines.append(f"      {item['content_preview']}")
        return "\n".join(lines)

    def _empty_result(self, context_chunks: List[Chunk]) -> Dict[str, Any]:
        """构建空结果。"""
        return {
            "citations": [],
            "citation_map": {},
            "cited_chunks": [],
            "uncited_chunks": list(context_chunks),
            "citation_count": 0,
            "coverage_rate": 0.0,
        }


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    setup_logging("INFO")

    print("=== 引用溯源器自测 ===")

    chunks = [
        Chunk(content="RAG 是检索增强生成技术,结合了信息检索与文本生成。", chunk_id="c0",
              metadata={"source_path": "rag.md"}),
        Chunk(content="BM25 是基于词频的稀疏检索算法。", chunk_id="c1",
              metadata={"source_path": "bm25.md"}),
        Chunk(content="向量检索通过 Embedding 计算语义相似度。", chunk_id="c2",
              metadata={"source_path": "vector.md"}),
    ]

    answer = (
        "RAG 是检索增强生成技术[1]。"
        "常见的检索方法包括 BM25 稀疏检索[1,2]和向量稠密检索[3]。"
        "参考文献: [1, 2, 3]"
    )

    tracer = CitationTracer()
    result = tracer.trace(answer, chunks)

    print(f"\n答案: {answer}")
    print(f"引用编号: {result['citations']}")
    print(f"引用数: {result['citation_count']}")
    print(f"覆盖率: {result['coverage_rate']:.1%}")

    print(f"\n{tracer.format_citations(result['citation_map'])}")

    # 测试范围引用 [1-3]
    print("\n--- 范围引用测试 ---")
    answer2 = "RAG 技术[1-3]包含多个组件。"
    result2 = tracer.trace(answer2, chunks)
    print(f"引用编号: {result2['citations']}")

    print("\n=== 自测完成 ===")
