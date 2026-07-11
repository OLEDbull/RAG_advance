# -*- coding: utf-8 -*-
"""
测试文档生成器
==============
运行全量测试并生成测试报告。

用法: python tests/generate_test_report.py
"""

import os
import sys
import subprocess
from datetime import datetime


def run_tests():
    """运行全量测试并收集结果。"""
    test_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(test_dir)

    print("=" * 60)
    print("RAG 流水线全量测试")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 运行 pytest
    result = subprocess.run(
        [sys.executable, "-m", "pytest", test_dir, "-v", "--tb=short"],
        capture_output=True, text=True, cwd=project_root,
    )

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)

    return result.stdout


def generate_report(test_output: str):
    """生成 Markdown 测试报告。"""
    report_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs"
    )
    os.makedirs(report_dir, exist_ok=True)

    report_path = os.path.join(report_dir, "test_report.md")

    # 统计测试结果
    lines = test_output.split("\n")
    passed = sum(1 for l in lines if "PASSED" in l)
    failed = sum(1 for l in lines if "FAILED" in l)
    errors = sum(1 for l in lines if "ERROR" in l)
    total = passed + failed + errors

    # 提取各测试文件结果
    test_files = {}
    current_file = ""
    for line in lines:
        if "test_phase" in line and "::" in line:
            parts = line.split("::")
            if len(parts) >= 2:
                current_file = parts[0].strip().split("/")[-1]
                if current_file not in test_files:
                    test_files[current_file] = {"passed": 0, "failed": 0}
                if "PASSED" in line:
                    test_files[current_file]["passed"] += 1
                elif "FAILED" in line:
                    test_files[current_file]["failed"] += 1

    # 生成报告
    report = f"""# RAG 智能问答系统 - 测试报告

**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 测试概览

| 指标 | 数值 |
|------|------|
| 总测试数 | {total} |
| 通过 | {passed} |
| 失败 | {failed} |
| 错误 | {errors} |
| 通过率 | {passed/max(total,1)*100:.1f}% |

## 各模块测试结果

| 模块 | 通过 | 失败 | 状态 |
|------|------|------|------|
"""

    for file_name, counts in sorted(test_files.items()):
        status = "全部通过" if counts["failed"] == 0 else f"失败{counts['failed']}"
        report += f"| {file_name} | {counts['passed']} | {counts['failed']} | {status} |\n"

    report += f"""
## 测试覆盖的模块

1. **Phase 0 - 基础设施**: 配置管理、日志、数据模型、异常体系、工具函数
2. **Phase 1 - 预处理层**: 文档解析(PDF/DOCX/MD/TXT/HTML)、语义切片(3策略)、结构提取、元数据增强
3. **Phase 2 - 召回层**: BM25稀疏检索、向量稠密检索、RRF排序融合
4. **Phase 3 - 精排层**: Cross-Encoder重排序、噪声过滤(阈值/相关性/去重)
5. **Phase 4 - 生成层**: LLM生成(Mock+API)、引用溯源、置信度判断(5维度)
6. **Phase 5 - 评估体系**: Ragas五大指标、消融对比实验
7. **Phase 6 - 端到端**: 完整流水线集成测试、消融对比验证

## 原始测试输出

```
{test_output}
```
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n测试报告已生成: {report_path}")
    return report_path


if __name__ == "__main__":
    output = run_tests()
    generate_report(output)
