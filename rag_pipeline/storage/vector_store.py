# -*- coding: utf-8 -*-
"""
向量索引持久化
==============
封装 FAISS 索引与向量矩阵的持久化能力,支持增量追加。

特性:
- **FAISS 优先**: 安装 FAISS 时使用 faiss.write_index / faiss.read_index
- **NumPy 兜底**: 无 FAISS 时退化为 numpy save / load
- **增量追加**: add_vectors 将新向量追加到已有索引
- **切片同步**: 索引文件与切片元数据一并持久化,保证可恢复

文件布局(index_dir 目录下):
    faiss_index.bin   — FAISS 索引文件(或 numpy 向量矩阵 .npy)
    faiss_chunks.pkl  — 切片元数据(pickle 序列化)
    faiss_vectors.npy — 原始向量矩阵(numpy 兜底模式)
"""

import os
import pickle
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from rag_pipeline.config import get_logger
from rag_pipeline.core import safe_unlink

# 尝试导入 FAISS(可选依赖)
try:
    import faiss
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False


class VectorStore:
    """
    FAISS 向量索引持久化管理器。

    负责 FAISS 索引(或 NumPy 向量矩阵)与关联切片的序列化存储,
    支持增量追加新向量到已有索引。

    Usage:
        store = VectorStore(index_dir="output/index")
        store.save_index(faiss_index, chunks)
        index, chunks = store.load_index()
        store.add_vectors(new_vectors, new_chunks)
    """

    # 索引文件名
    INDEX_FILENAME = "faiss_index.bin"
    CHUNKS_FILENAME = "faiss_chunks.pkl"
    VECTORS_FILENAME = "faiss_vectors.npy"

    def __init__(self, index_dir: str = "") -> None:
        """
        初始化向量存储管理器。

        Args:
            index_dir: 索引存储目录。为空时从 Settings 的 index_dir 读取,
                       默认 output/index
        """
        self.logger = get_logger(self.__class__.__name__)
        self._lock = threading.Lock()

        # 确定索引目录
        if not index_dir:
            try:
                from rag_pipeline.config import get_settings
                index_dir = get_settings().index_dir
            except Exception:
                index_dir = "output/index"

        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / self.INDEX_FILENAME
        self.chunks_path = self.index_dir / self.CHUNKS_FILENAME
        self.vectors_path = self.index_dir / self.VECTORS_FILENAME

        self.logger.debug(
            "VectorStore 初始化 | dir=%s | faiss=%s",
            self.index_dir, _HAS_FAISS,
        )

    # ==================== 索引持久化 ====================

    def save_index(
        self,
        faiss_index: Any,
        chunks: List[Any],
        path: str = "",
    ) -> bool:
        """
        保存 FAISS 索引与切片元数据到磁盘(原子写入)。

        先写入临时文件,全部成功后再原子替换目标文件,
        避免中途崩溃导致索引与切片不一致。

        Args:
            faiss_index: FAISS 索引对象(faiss.Index 实例)。
                         无 FAISS 时可为 None,仅保存切片。
            chunks: 关联的切片列表(Chunk 对象或可 pickle 的对象)
            path: 自定义索引文件路径(为空时使用默认路径)

        Returns:
            是否保存成功
        """
        index_file = Path(path) if path else self.index_path
        chunks_file = index_file.parent / self.CHUNKS_FILENAME

        try:
            index_file.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self.logger.error("创建索引目录失败: %s", e)
            return False

        # 原子写入:先写临时文件,成功后 rename
        tmp_chunks = chunks_file.with_suffix(".tmp")
        tmp_index = index_file.with_suffix(".tmp")

        # Step 1: 写入切片元数据到临时文件
        try:
            with open(tmp_chunks, "wb") as f:
                pickle.dump(chunks, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            self.logger.error("保存切片元数据失败: %s", e)
            self._cleanup_tmp_files(tmp_chunks)
            return False

        # Step 2: 写入 FAISS 索引到临时文件
        if faiss_index is not None and _HAS_FAISS:
            try:
                faiss.write_index(faiss_index, str(tmp_index))
            except Exception as e:
                self.logger.error("FAISS 索引保存失败: %s", e)
                self._cleanup_tmp_files(tmp_chunks, tmp_index)
                return False

        # Step 3: 原子替换
        try:
            os.replace(str(tmp_chunks), str(chunks_file))
        except Exception as e:
            self.logger.error("切片文件原子替换失败: %s", e)
            self._cleanup_tmp_files(tmp_chunks, tmp_index)
            return False

        if faiss_index is not None and _HAS_FAISS:
            try:
                os.replace(str(tmp_index), str(index_file))
                self.logger.info(
                    "FAISS 索引已保存: %s (%d 个向量)",
                    index_file, faiss_index.ntotal,
                )
            except Exception as e:
                self.logger.error("FAISS 索引文件原子替换失败: %s", e)
                self._cleanup_tmp_files(tmp_index)
                return False
        elif faiss_index is None:
            self.logger.info("仅保存切片元数据(无 FAISS 索引)")

        return True

    def load_index(
        self,
        path: str = "",
    ) -> Tuple[Optional[Any], List[Any]]:
        """
        从磁盘加载 FAISS 索引与切片元数据。

        Args:
            path: 自定义索引文件路径(为空时使用默认路径)

        Returns:
            (faiss_index, chunks) 元组:
            - faiss_index: FAISS 索引对象,加载失败或无 FAISS 时为 None
            - chunks: 切片列表,加载失败时为空列表
        """
        index_file = Path(path) if path else self.index_path
        chunks_file = index_file.parent / self.CHUNKS_FILENAME

        # 加载切片元数据
        chunks: List[Any] = []
        if chunks_file.exists():
            try:
                with open(chunks_file, "rb") as f:
                    chunks = pickle.load(f)
            except Exception as e:
                self.logger.error("加载切片元数据失败: %s", e)
        else:
            self.logger.warning("切片元数据文件不存在: %s", chunks_file)

        # 加载 FAISS 索引
        faiss_index = None
        if index_file.exists() and _HAS_FAISS:
            try:
                faiss_index = faiss.read_index(str(index_file))
                self.logger.info(
                    "FAISS 索引已加载: %s (%d 个向量)",
                    index_file, faiss_index.ntotal,
                )
            except Exception as e:
                self.logger.error("FAISS 索引加载失败: %s", e)

        return faiss_index, chunks

    # ==================== 向量矩阵持久化 ====================

    def save_vectors(
        self,
        vectors: np.ndarray,
        path: str = "",
    ) -> bool:
        """
        保存原始向量矩阵到磁盘(NumPy 格式)。

        在无 FAISS 的环境下作为索引的替代方案,
        也可用于保存原始向量供后续重建索引。

        Args:
            vectors: (N, dim) 的向量矩阵
            path: 自定义文件路径(为空时使用默认路径)

        Returns:
            是否保存成功
        """
        vec_file = Path(path) if path else self.vectors_path

        try:
            vec_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(vec_file), vectors)
            self.logger.info(
                "向量矩阵已保存: %s (shape=%s)", vec_file, vectors.shape,
            )
            return True
        except Exception as e:
            self.logger.error("向量矩阵保存失败: %s", e)
            return False

    def load_vectors(self, path: str = "") -> Optional[np.ndarray]:
        """
        从磁盘加载向量矩阵。

        Args:
            path: 自定义文件路径(为空时使用默认路径)

        Returns:
            向量矩阵 np.ndarray,加载失败时返回 None
        """
        vec_file = Path(path) if path else self.vectors_path

        if not vec_file.exists():
            self.logger.warning("向量矩阵文件不存在: %s", vec_file)
            return None

        try:
            vectors = np.load(str(vec_file))
            self.logger.info(
                "向量矩阵已加载: %s (shape=%s)", vec_file, vectors.shape,
            )
            return vectors
        except Exception as e:
            self.logger.error("向量矩阵加载失败: %s", e)
            return None

    # ==================== 增量追加 ====================

    def add_vectors(
        self,
        new_vectors: np.ndarray,
        new_chunks: List[Any],
        dimension: int = 0,
    ) -> int:
        """
        将新向量增量追加到已有索引。

        若已有 FAISS 索引则直接 add;若无 FAISS 则合并向量矩阵后保存。
        切片元数据同步追加。

        Args:
            new_vectors: 新向量矩阵 (M, dim)
            new_chunks: 新切片列表(长度需与 new_vectors 行数一致)
            dimension: 向量维度(仅在新建索引时使用,为 0 时自动推断)

        Returns:
            追加后的索引总量,失败时返回 -1
        """
        if new_vectors is None or len(new_vectors) == 0:
            self.logger.warning("新增向量为空,跳过追加")
            return -1

        new_vectors = np.asarray(new_vectors, dtype=np.float32)
        if new_vectors.ndim == 1:
            new_vectors = new_vectors.reshape(1, -1)

        with self._lock:
            if _HAS_FAISS:
                return self._add_to_faiss_index(new_vectors, new_chunks, dimension)
            else:
                return self._add_to_numpy_vectors(new_vectors, new_chunks)

    def _add_to_faiss_index(
        self,
        new_vectors: np.ndarray,
        new_chunks: List[Any],
        dimension: int,
    ) -> int:
        """FAISS 模式: 增量追加向量到索引。"""
        try:
            # 加载已有索引
            faiss_index, existing_chunks = self.load_index()

            if faiss_index is None:
                # 新建索引
                dim = dimension or new_vectors.shape[1]
                faiss_index = faiss.IndexFlatIP(dim)
                self.logger.info("创建新 FAISS 索引: dim=%d", dim)
            else:
                dim = faiss_index.d

            # 维度校验
            if not self._validate_dimension(new_vectors.shape[1], dim, "FAISS 索引"):
                return -1

            # 追加向量
            faiss_index.add(new_vectors)

            # 合并切片
            all_chunks = existing_chunks + list(new_chunks)

            # 持久化
            success = self.save_index(faiss_index, all_chunks)
            if success:
                total = faiss_index.ntotal
                self.logger.info(
                    "FAISS 索引增量追加完成: +%d, 总计=%d",
                    len(new_vectors), total,
                )
                return total
            return -1
        except Exception as e:
            self.logger.error("FAISS 索引增量追加失败: %s", e)
            return -1

    def _add_to_numpy_vectors(
        self,
        new_vectors: np.ndarray,
        new_chunks: List[Any],
    ) -> int:
        """NumPy 兜底模式: 合并向量矩阵后保存。"""
        try:
            existing_vectors = self.load_vectors()
            _, existing_chunks = self.load_index()

            if existing_vectors is not None:
                # 维度校验
                if not self._validate_dimension(
                    new_vectors.shape[1], existing_vectors.shape[1], "已有向量矩阵",
                ):
                    return -1
                merged_vectors = np.vstack([existing_vectors, new_vectors])
            else:
                merged_vectors = new_vectors

            # 合并切片
            all_chunks = existing_chunks + list(new_chunks)

            # 持久化
            self.save_vectors(merged_vectors)
            # 同时保存切片元数据(复用 save_index 的切片保存逻辑)
            try:
                self.index_dir.mkdir(parents=True, exist_ok=True)
                with open(self.chunks_path, "wb") as f:
                    pickle.dump(all_chunks, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as e:
                self.logger.error("切片元数据保存失败: %s", e)

            total = merged_vectors.shape[0]
            self.logger.info(
                "NumPy 向量增量追加完成: +%d, 总计=%d",
                len(new_vectors), total,
            )
            return total
        except Exception as e:
            self.logger.error("NumPy 向量增量追加失败: %s", e)
            return -1

    # ==================== 辅助方法 ====================

    def _cleanup_tmp_files(self, *paths: Path) -> None:
        """
        清理临时文件(忽略不存在或删除失败)。

        统一 save_index 中重复的临时文件清理逻辑,内部使用 safe_unlink 保证安全。

        Args:
            *paths: 待清理的文件路径列表
        """
        for path in paths:
            if path:
                safe_unlink(path)

    def _validate_dimension(self, actual: int, expected: int, context: str) -> bool:
        """
        校验向量维度是否匹配(统一两处维度校验逻辑)。

        Args:
            actual: 实际维度
            expected: 期望维度
            context: 校验场景描述(用于日志)

        Returns:
            True 表示维度匹配,False 表示不匹配(已记录错误日志)
        """
        if actual != expected:
            self.logger.error(
                "向量维度不匹配: %s | 期望=%d, 实际=%d", context, expected, actual,
            )
            return False
        return True

    @property
    def has_faiss(self) -> bool:
        """是否可用 FAISS。"""
        return _HAS_FAISS

    def index_exists(self) -> bool:
        """索引文件是否存在。"""
        if _HAS_FAISS:
            return self.index_path.exists()
        return self.vectors_path.exists()

    def clear(self) -> bool:
        """
        清除所有索引文件。

        Returns:
            是否清除成功
        """
        cleared = True
        for file_path in [self.index_path, self.chunks_path, self.vectors_path]:
            if file_path.exists() and not safe_unlink(file_path):
                self.logger.error("删除文件失败: %s", file_path)
                cleared = False
        if cleared:
            self.logger.info("索引文件已清除: %s", self.index_dir)
        return cleared

    def get_index_info(self) -> dict:
        """
        获取当前索引状态信息。

        Returns:
            包含索引类型、文件存在状态、向量数量等信息的字典
        """
        info = {
            "index_dir": str(self.index_dir),
            "has_faiss": _HAS_FAISS,
            "index_exists": self.index_exists(),
            "index_file": str(self.index_path),
            "chunks_file": str(self.chunks_path),
            "vectors_file": str(self.vectors_path),
            "vector_count": 0,
        }

        if _HAS_FAISS and self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                info["vector_count"] = idx.ntotal
                info["dimension"] = idx.d
            except Exception as e:
                self.logger.warning("读取 FAISS 索引信息失败: %s | %s", self.index_path, e)
        elif self.vectors_path.exists():
            try:
                vecs = np.load(str(self.vectors_path))
                info["vector_count"] = vecs.shape[0]
                info["dimension"] = vecs.shape[1] if vecs.ndim > 1 else 0
            except Exception as e:
                self.logger.warning("加载向量矩阵信息失败: %s | %s", self.vectors_path, e)

        return info


# ==================== 模块自测 ====================

if __name__ == "__main__":
    import tempfile

    from rag_pipeline.config import setup_logging
    setup_logging("DEBUG")

    print("=== VectorStore 自测 ===")

    # 使用临时目录
    tmp_dir = tempfile.mkdtemp(prefix="rag_vec_test_")
    store = VectorStore(index_dir=tmp_dir)
    print(f"索引目录: {tmp_dir}")
    print(f"FAISS 可用: {store.has_faiss}")

    # 创建测试向量与切片
    dim = 128
    vectors = np.random.rand(10, dim).astype(np.float32)
    chunks = [f"chunk-{i}" for i in range(10)]

    # 测试保存向量矩阵
    store.save_vectors(vectors)
    loaded = store.load_vectors()
    if loaded is not None:
        print(f"向量保存/加载: shape={loaded.shape}, 一致={np.array_equal(vectors, loaded)}")

    # 测试增量追加
    new_vectors = np.random.rand(5, dim).astype(np.float32)
    new_chunks = [f"chunk-new-{i}" for i in range(5)]
    total = store.add_vectors(new_vectors, new_chunks, dimension=dim)
    print(f"增量追加后总量: {total}")

    # 查看索引信息
    info = store.get_index_info()
    print(f"索引信息: {info}")

    # 清除
    store.clear()
    print(f"清除后索引是否存在: {store.index_exists()}")

    print("=== 自测完成 ===")
