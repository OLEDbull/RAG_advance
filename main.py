# -*- coding: utf-8 -*-
"""
RAG 智能问答系统 - 主入口
========================
提供命令行交互式问答与系统自检功能。

用法:
    python main.py                      # 启动交互式问答
    python main.py --ingest doc.pdf     # 入库文档后进入问答
    python main.py --selftest           # 运行系统自检
    python main.py --version            # 查看版本
"""

import argparse
import os
import sys

from rag_pipeline import __version__
from rag_pipeline.config import get_settings, setup_logging, get_logger
from rag_pipeline.core import PipelineContext
from rag_pipeline.pipeline import RAGPipeline


def run_selftest() -> bool:
    """
    系统自检:验证基础设施模块是否正常加载。

    Returns:
        True 表示自检通过
    """
    print("=" * 60)
    print("RAG 流水线系统自检")
    print("=" * 60)

    ok = True

    # 1. 配置模块
    try:
        settings = get_settings()
        settings.ensure_dirs()
        print(f"[OK] 配置模块  | LLM模式={settings.llm_mode} | 切片={settings.chunk_size}")
    except Exception as e:
        print(f"[FAIL] 配置模块 | {e}")
        ok = False

    # 2. 日志模块
    try:
        setup_logging("INFO")
        logger = get_logger("selftest")
        logger.info("日志系统正常工作")
        print("[OK] 日志模块  | 控制台+文件输出")
    except Exception as e:
        print(f"[FAIL] 日志模块 | {e}")
        ok = False

    # 3. 数据模型
    try:
        from rag_pipeline.core import Document, Chunk, Query
        doc = Document(source_path="test.txt", content="测试内容")
        chunk = Chunk(content="测试切片", doc_id=doc.doc_id)
        query = Query(text="测试问题")
        print(f"[OK] 数据模型  | Document/Chunk/Query 实例化成功")
    except Exception as e:
        print(f"[FAIL] 数据模型 | {e}")
        ok = False

    # 4. 异常体系
    try:
        from rag_pipeline.core import RAGPipelineError, DocumentParseError
        err = DocumentParseError("测试异常", context={"file": "test.pdf"})
        assert "测试异常" in str(err)
        print(f"[OK] 异常体系  | 自定义异常实例化成功")
    except Exception as e:
        print(f"[FAIL] 异常体系 | {e}")
        ok = False

    # 5. 工具函数
    try:
        from rag_pipeline.core import generate_id, compute_hash, truncate_text
        assert generate_id("test").startswith("test-")
        assert len(compute_hash("abc")) == 32
        assert truncate_text("abcdef", 4) == "a..."
        print(f"[OK] 工具函数  | ID/哈希/截断 验证通过")
    except Exception as e:
        print(f"[FAIL] 工具函数 | {e}")
        ok = False

    # 6. 流水线模块
    try:
        from rag_pipeline.preprocessing import Preprocessor
        from rag_pipeline.retrieval import Retriever
        from rag_pipeline.reranking import Reranker
        from rag_pipeline.generation import Generator
        from rag_pipeline.evaluation import Evaluator
        print(f"[OK] 流水线模块 | 五级模块均可导入")
    except Exception as e:
        print(f"[FAIL] 流水线模块 | {e}")
        ok = False

    # 7. 端到端流水线
    try:
        pipeline = RAGPipeline()
        # 文本入库测试
        count = pipeline.ingest_text("RAG 是检索增强生成技术。", "selftest")
        assert count > 0
        result = pipeline.query("什么是 RAG?")
        assert result.answer
        print(f"[OK] 端到端流水线 | 入库{count}切片,查询成功")
    except Exception as e:
        print(f"[FAIL] 端到端流水线 | {e}")
        ok = False

    print("=" * 60)
    if ok:
        print("自检结果: 全部通过")
    else:
        print("自检结果: 存在失败项")
    print("=" * 60)
    return ok


def run_interactive(ingest_files: list = None) -> None:
    """
    启动交互式问答循环。

    Args:
        ingest_files: 启动时入库的文件列表
    """
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging()
    logger = get_logger("main")

    print("\n" + "=" * 60)
    print(f"  RAG 智能问答系统 v{__version__}")
    print(f"  LLM 模式: {settings.llm_mode}")
    print("  输入 'quit' 或 'exit' 退出")
    print("=" * 60 + "\n")

    # 创建流水线
    pipeline = RAGPipeline()

    # 入库指定文件
    if ingest_files:
        for file_path in ingest_files:
            if os.path.exists(file_path):
                try:
                    count = pipeline.ingest(file_path)
                    print(f"[入库] {file_path} → {count} 个切片")
                except Exception as e:
                    print(f"[错误] 入库失败 {file_path}: {e}")
            else:
                print(f"[警告] 文件不存在: {file_path}")

    # 尝试入库默认示例文档
    if not pipeline.is_ready:
        sample_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data", "sample_doc.md"
        )
        if os.path.exists(sample_path):
            try:
                count = pipeline.ingest(sample_path)
                print(f"[入库] 示例文档 → {count} 个切片")
            except Exception as e:
                print(f"[警告] 示例文档入库失败: {e}")

    if pipeline.is_ready:
        print(f"\n[就绪] 已入库 {pipeline.chunk_count} 个切片,可以开始提问\n")
    else:
        print("\n[提示] 未入库文档,请使用 --ingest 指定文件\n")
        return

    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if question.lower() in ("quit", "exit", "q"):
            print("再见!")
            break
        if not question:
            continue

        try:
            result = pipeline.query(question)

            print(f"\n{'='*60}")
            print(f"答案: {result.answer}")
            print(f"{'='*60}")
            print(f"置信度: {result.confidence:.2%} "
                  f"({'高置信' if result.metadata.get('is_confident') else '低置信'})")
            print(f"引用: {len(result.citations)} 个来源")

            # 显示引用清单
            citation_list = result.metadata.get("citation_list", [])
            if citation_list:
                print("\n参考文献:")
                for c in citation_list:
                    page = f" 第{c['page']}页" if c["page"] else ""
                    print(f"  [{c['number']}] {c['source']}{page}")

            # 显示置信度维度
            dims = result.metadata.get("confidence_dimensions", {})
            if dims:
                print(f"\n置信度维度: 覆盖={dims.get('coverage',0):.2f} "
                      f"引用={dims.get('citation',0):.2f} "
                      f"充实={dims.get('completeness',0):.2f} "
                      f"确定={dims.get('certainty',0):.2f} "
                      f"相关={dims.get('relevance',0):.2f}")
            print()

        except Exception as e:
            print(f"\n[错误] 查询失败: {e}\n")


def main() -> None:
    """命令行入口:解析参数并分发到对应功能。"""
    parser = argparse.ArgumentParser(
        description="工业级 RAG 智能问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ingest", nargs="*", default=None,
        help="入库文档文件(支持多个),后进入交互问答",
    )
    parser.add_argument(
        "--selftest", action="store_true",
        help="运行系统自检,验证所有模块",
    )
    parser.add_argument(
        "--version", action="store_true",
        help="显示版本号",
    )
    args = parser.parse_args()

    if args.version:
        print(f"RAG Pipeline v{__version__}")
        return

    if args.selftest:
        success = run_selftest()
        sys.exit(0 if success else 1)

    run_interactive(ingest_files=args.ingest)


if __name__ == "__main__":
    main()
