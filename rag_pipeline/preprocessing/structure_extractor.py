# -*- coding: utf-8 -*-
"""
结构化提取器
============
从 Chunk 内容中识别文档结构信息,标注结构类型与层级。

功能:
1. 标题识别:识别 Markdown 标题(#/##)、中文编号标题(一、第一章)
2. 表格识别:识别管道符分隔的表格行(| col1 | col2 |)
3. 列表识别:识别有序/无序列表(- */1. 2.)
4. 代码块识别:识别缩进代码或 ``` 代码块

输出:
- 为每个 Chunk 标注 structure_type(heading/paragraph/table/list/code)
- 为标题类 Chunk 补充 heading_level 元数据
- 为表格类 Chunk 补充 table_rows 元数据
"""

import re
from typing import List, Optional, Tuple

from rag_pipeline.config import get_logger
from rag_pipeline.core import Chunk


class StructureExtractor:
    """
    结构化提取器:分析 Chunk 内容,标注结构类型与元数据。

    纯分析模块,不修改 Chunk 内容文本,仅更新 structure_type 与 metadata。
    """

    # Markdown 标题正则:# ~ ######
    _MD_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")

    # 中文编号标题:一、二、第一章、第一节、第一部分
    # 注意:"部分"是双字符后缀,必须用交替匹配,不能放入字符类
    _CN_HEADING = re.compile(
        r"^(第[一二三四五六七八九十百]+(?:部分|[章节条款项])|"
        r"[一二三四五六七八九十]+[、.．])\s*(.+)$"
    )

    # 数字编号标题:1. 1.1 1.1.1  1.1 Title(无尾部分隔符的多级编号也允许)
    # 尾部分隔符([.、])可选,支持 "1.1 系统架构" 和 "1.1. 系统架构" 两种格式
    _NUM_HEADING = re.compile(r"^(\d+(?:\.\d+)*)(?:[.、])?\s+(.+)$")

    # 表格行:| col1 | col2 |
    _TABLE_ROW = re.compile(r"^\|.*\|$")

    # 无序列表项:- * + •
    _UNORDERED_LIST = re.compile(r"^\s*[-*+•]\s+(.+)$")

    # 有序列表项:1. 2. (1) (2)
    _ORDERED_LIST = re.compile(r"^\s*(\d+[.)]|[（(]\d+[)）])\s+(.+)$")

    # 代码块标记
    _CODE_FENCE = re.compile(r"^```")

    def __init__(self, extract_tables: bool = True,
                 extract_headings: bool = True):
        """
        初始化结构提取器。

        Args:
            extract_tables: 是否提取表格结构
            extract_headings: 是否提取标题层级
        """
        self.extract_tables = extract_tables
        self.extract_headings = extract_headings
        self.logger = get_logger(self.__class__.__name__)

    def extract(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        对 Chunk 列表进行结构化分析并更新元数据。

        原地更新传入的 Chunk 对象,同时返回引用便于链式调用。

        Args:
            chunks: 待分析的 Chunk 列表

        Returns:
            更新后的 Chunk 列表(同一批对象)
        """
        if not chunks:
            return chunks

        self.logger.info("开始结构化提取,共 %d 个切片", len(chunks))

        heading_stack = []  # 标题层级栈,用于维护上下文

        for chunk in chunks:
            struct_type, level, extra = self._analyze_chunk(chunk.content)

            # 更新结构类型
            chunk.structure_type = struct_type

            # 更新元数据
            if level is not None:
                chunk.metadata["heading_level"] = level
                chunk.metadata["heading_text"] = chunk.content.split("\n")[0].strip()
            if extra:
                chunk.metadata.update(extra)

            # 维护标题上下文栈
            if struct_type == "heading" and level is not None:
                heading_stack = self._update_heading_stack(heading_stack, level, chunk)
                # 为后续非标题切片记录所属标题路径
            else:
                # 记录当前所属的标题路径
                if heading_stack:
                    chunk.metadata["heading_path"] = " > ".join(
                        h[2] for h in heading_stack
                    )

        stats = self._collect_stats(chunks)
        self.logger.info("结构化提取完成: %s", stats)
        return chunks

    def _analyze_chunk(self, content: str) -> Tuple[str, Optional[int], dict]:
        """
        分析单个切片的结构类型。

        Args:
            content: 切片文本

        Returns:
            (结构类型, 标题级别或None, 额外元数据)
        """
        if not content or not content.strip():
            return "paragraph", None, {}

        lines = content.strip().split("\n")
        first_line = lines[0].strip()

        # 1. 代码块检测(最高优先级)
        if self._CODE_FENCE.match(first_line):
            return "code", None, {"code_lang": self._extract_code_lang(first_line)}

        # 2. 表格检测
        if self.extract_tables and self._is_table(lines):
            return "table", None, self._extract_table_meta(lines)

        # 3. 列表检测(提前到标题前,避免数字编号列表被误判为标题)
        #    仅当首行是列表项时才优先判定为列表,否则保留标题优先级
        list_info = self._detect_list(lines)
        if list_info and (self._UNORDERED_LIST.match(first_line) or self._ORDERED_LIST.match(first_line)):
            return "list", None, list_info

        # 4. 标题检测
        if self.extract_headings:
            heading = self._detect_heading(first_line)
            if heading:
                return "heading", heading[0], {"heading_text": heading[1]}

        # 5. 列表检测(兜底:首行非列表项但整体为列表结构)
        if list_info:
            return "list", None, list_info

        # 5. 默认段落
        return "paragraph", None, {}

    def _detect_heading(self, line: str) -> Optional[Tuple[int, str]]:
        """
        检测标题,返回 (级别, 标题文本)。

        Args:
            line: 待检测的行

        Returns:
            (级别1-6, 标题文本) 或 None
        """
        # Markdown 标题
        m = self._MD_HEADING.match(line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            return (level, text)

        # 中文编号标题(仅当行较短时判定为标题)
        if len(line) < 40:
            m = self._CN_HEADING.match(line)
            if m:
                # 根据编号推断层级
                prefix = m.group(1)
                if "部分" in prefix:
                    level = 1  # "部分"是最高层级
                elif "章" in prefix:
                    level = 1
                elif "节" in prefix:
                    level = 2
                else:
                    level = 2  # 一、二、 默认二级
                return (level, m.group(2).strip())

            # 数字编号标题
            m = self._NUM_HEADING.match(line)
            if m:
                num = m.group(1)
                level = num.count(".") + 1
                level = min(level, 6)
                return (level, m.group(2).strip())

        return None

    def _is_table(self, lines: List[str]) -> bool:
        """
        判断是否为表格:至少 2 行管道符格式。

        Args:
            lines: 文本行列表

        Returns:
            True 表示是表格
        """
        table_lines = [l for l in lines if self._TABLE_ROW.match(l.strip())]
        return len(table_lines) >= 2

    def _extract_table_meta(self, lines: List[str]) -> dict:
        """
        提取表格元数据:行数、列数、表头。

        Args:
            lines: 表格行

        Returns:
            元数据字典
        """
        table_lines = [l.strip() for l in lines if self._TABLE_ROW.match(l.strip())]
        if not table_lines:
            return {}

        # 解析表头(第一行)
        header_cells = [c.strip() for c in table_lines[0].split("|") if c.strip()]
        col_count = len(header_cells)

        return {
            "table_rows": len(table_lines),
            "table_cols": col_count,
            "table_header": header_cells,
        }

    def _extract_code_lang(self, line: str) -> str:
        """提取代码块语言标识。"""
        parts = line.replace("```", "").strip().split()
        return parts[0] if parts else ""

    def _detect_list(self, lines: List[str]) -> Optional[dict]:
        """
        检测列表结构。

        Args:
            lines: 文本行

        Returns:
            列表元数据 或 None
        """
        unordered_count = sum(1 for l in lines if self._UNORDERED_LIST.match(l.strip()))
        ordered_count = sum(1 for l in lines if self._ORDERED_LIST.match(l.strip()))
        total_lines = len(lines)

        # 列表项占比超过 50% 判定为列表
        if total_lines > 0:
            list_ratio = (unordered_count + ordered_count) / total_lines
            if list_ratio >= 0.5 and (unordered_count + ordered_count) >= 2:
                list_type = "ordered" if ordered_count > unordered_count else "unordered"
                return {
                    "list_type": list_type,
                    "list_items": unordered_count + ordered_count,
                }
        return None

    def _update_heading_stack(self, stack: List[Tuple[int, int, str]],
                              level: int, chunk: Chunk) -> List[Tuple[int, int, str]]:
        """
        更新标题层级栈。

        栈中元素:(级别, chunk_index, 标题文本)
        规则:弹出所有级别 >= 当前的标题,再压入当前标题。

        Args:
            stack: 当前栈
            level: 当前标题级别
            chunk: 当前 Chunk

        Returns:
            更新后的栈
        """
        # 弹出同级或更深层级的标题
        while stack and stack[-1][0] >= level:
            stack.pop()
        # 使用已提取的干净标题文本(不含 #、编号等标记),避免污染 heading_path
        heading_text = chunk.metadata.get("heading_text", chunk.content.split("\n")[0].strip())
        stack.append((level, chunk.chunk_index, heading_text))
        return stack

    def _collect_stats(self, chunks: List[Chunk]) -> dict:
        """统计各结构类型数量。"""
        stats = {}
        for c in chunks:
            stats[c.structure_type] = stats.get(c.structure_type, 0) + 1
        return stats

    def get_heading_outline(self, chunks: List[Chunk]) -> List[dict]:
        """
        提取文档标题大纲。

        Args:
            chunks: 所有切片

        Returns:
            大纲列表,每项 {level, text, chunk_index}
        """
        outline = []
        for chunk in chunks:
            if chunk.structure_type == "heading":
                outline.append({
                    "level": chunk.metadata.get("heading_level", 1),
                    "text": chunk.metadata.get("heading_text", chunk.content[:30]),
                    "chunk_index": chunk.chunk_index,
                })
        return outline


if __name__ == "__main__":
    # 模块自测
    from rag_pipeline.config import setup_logging
    from rag_pipeline.core import Chunk

    setup_logging("INFO")
    print("=== 结构化提取器自测 ===")

    test_chunks = [
        Chunk(content="# RAG 系统概述", chunk_index=0),
        Chunk(content="## 检索器\n\n检索器负责从知识库召回相关文档。", chunk_index=1),
        Chunk(content="### BM25 算法\n\n基于词频与逆文档频率的统计匹配。", chunk_index=2),
        Chunk(content="| 指标 | 含义 |\n|------|------|\n| Faithfulness | 忠实度 |\n| Precision | 精确率 |", chunk_index=3),
        Chunk(content="- 第一项\n- 第二项\n- 第三项", chunk_index=4),
        Chunk(content="这是一段普通正文,描述 RAG 系统的工作流程。", chunk_index=5),
    ]

    extractor = StructureExtractor()
    extractor.extract(test_chunks)

    print("\n结构类型分布:")
    for c in test_chunks:
        print(f"  [{c.chunk_index}] {c.structure_type:10s} | {c.content[:40]}...")
        if c.metadata:
            print(f"         元数据: {c.metadata}")

    print("\n标题大纲:")
    for item in extractor.get_heading_outline(test_chunks):
        print(f"  {'  ' * (item['level']-1)}L{item['level']}: {item['text']}")

    print("\n=== 自测完成 ===")
