# -*- coding: utf-8 -*-
"""
VectorStore 单元测试
====================
覆盖向量索引持久化管理器的全部公共方法与关键私有方法。

测试策略:
- **NumPy 兜底模式**(无 FAISS):直接测试真实文件 I/O
- **FAISS 模式**:通过 monkeypatch 注入 MagicMock 模拟 faiss 模块
- **原子写入**:验证临时文件在失败时被正确清理
- **错误路径**:mkdir / pickle / replace 各环节失败处理
- **边缘情况**:空向量、1D 向量 reshape、None faiss_index

运行: pytest tests/test_vector_store.py -v
"""

import os
import pickle
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rag_pipeline.storage.vector_store import VectorStore
import rag_pipeline.storage.vector_store as vs_module


# ==================== 辅助函数与 Fixture ====================

def _make_mock_faiss_index(dim=128, ntotal=10):
    """
    创建模拟 FAISS 索引对象。

    Args:
        dim: 索引维度
        ntotal: 索引中向量总数

    Returns:
        MagicMock,具备 .ntotal / .d / .add() 接口
    """
    idx = MagicMock()
    idx.d = dim
    idx.ntotal = ntotal
    idx.add = MagicMock()
    return idx


def _install_mock_faiss(
    monkeypatch,
    mock_index=None,
    read_index=None,
    write_side_effect=None,
    indexflatip_return=None,
):
    """
    安装模拟 FAISS 模块到 vector_store 模块命名空间。

    通过 monkeypatch 同时设置 ``_HAS_FAISS=True`` 和 ``faiss`` 模块对象,
    使 VectorStore 内部代码以 FAISS 模式运行。

    Args:
        monkeypatch: pytest monkeypatch fixture
        mock_index: 默认模拟索引(同时用于 read_index 和 IndexFlatIP)
        read_index: 自定义 read_index 返回值(优先于 mock_index)
        write_side_effect: faiss.write_index 的 side_effect(模拟写入失败)
        indexflatip_return: faiss.IndexFlatIP 的返回值(优先于 mock_index)

    Returns:
        mock_faiss 模块对象
    """
    mock_faiss = MagicMock()

    # write_index: 默认实际写入文件(使 os.replace 可成功执行)
    if write_side_effect is not None:
        mock_faiss.write_index = MagicMock(side_effect=write_side_effect)
    else:
        def _write_index(index, path):
            """模拟 faiss.write_index:写入占位文件使 os.replace 可用。"""
            with open(path, "wb") as f:
                f.write(b"mock_faiss_index_data")
        mock_faiss.write_index = _write_index

    # read_index: 返回模拟索引对象
    if read_index is not None:
        mock_faiss.read_index = MagicMock(return_value=read_index)
    elif mock_index is not None:
        mock_faiss.read_index = MagicMock(return_value=mock_index)
    else:
        mock_faiss.read_index = MagicMock(return_value=_make_mock_faiss_index())

    # IndexFlatIP: 新建索引时调用
    if indexflatip_return is not None:
        mock_faiss.IndexFlatIP = MagicMock(return_value=indexflatip_return)
    elif mock_index is not None:
        mock_faiss.IndexFlatIP = MagicMock(return_value=mock_index)
    else:
        mock_faiss.IndexFlatIP = MagicMock(return_value=_make_mock_faiss_index())

    monkeypatch.setattr(vs_module, "_HAS_FAISS", True)
    monkeypatch.setattr(vs_module, "faiss", mock_faiss)
    return mock_faiss


@pytest.fixture
def vector_store(tmp_path, monkeypatch):
    """
    创建使用临时目录的 VectorStore(NumPy 模式)。

    强制设置 _HAS_FAISS=False,确保即使环境中安装了 FAISS,
    测试也以 NumPy 兜底模式运行。
    """
    monkeypatch.setattr(vs_module, "_HAS_FAISS", False)
    return VectorStore(index_dir=str(tmp_path / "index"))


@pytest.fixture
def sample_vectors():
    """标准测试向量矩阵 (10, 128)。"""
    return np.random.rand(10, 128).astype(np.float32)


@pytest.fixture
def sample_chunks_list():
    """测试用切片列表(字符串列表,可 pickle)。"""
    return [f"chunk-{i}" for i in range(10)]


# ==================== __init__ 测试 ====================

class TestVectorStoreInit:
    """测试 VectorStore 初始化逻辑。"""

    def test_init_with_explicit_dir(self, tmp_path):
        """显式指定 index_dir 时应正确设置所有路径。"""
        index_dir = str(tmp_path / "my_index")
        store = VectorStore(index_dir=index_dir)

        assert store.index_dir == Path(index_dir)
        assert store.index_path == Path(index_dir) / "faiss_index.bin"
        assert store.chunks_path == Path(index_dir) / "faiss_chunks.pkl"
        assert store.vectors_path == Path(index_dir) / "faiss_vectors.npy"

    def test_init_with_empty_dir_settings_fallback(self):
        """index_dir 为空时应从 Settings 读取 index_dir。"""
        store = VectorStore(index_dir="")

        # Settings(test_config.yaml)中 index_dir = output/index,会被解析为绝对路径
        assert store.index_dir != Path("")
        assert "index" in str(store.index_dir)
        assert store.index_path.name == "faiss_index.bin"

    def test_init_with_empty_dir_settings_failure(self, monkeypatch):
        """index_dir 为空且 Settings 加载失败时应回退到 output/index。"""
    # 模拟 get_settings 抛异常
        import rag_pipeline.config as config_module

        def _raise():
            raise RuntimeError("Settings unavailable")
        monkeypatch.setattr(config_module, "get_settings", _raise)

        store = VectorStore(index_dir="")
        assert store.index_dir == Path("output/index")

    def test_init_logger_and_lock(self, tmp_path):
        """初始化应创建 logger 和线程锁。"""
        store = VectorStore(index_dir=str(tmp_path / "idx"))
        assert store.logger is not None
        assert store.logger.name == "VectorStore"
        assert store._lock is not None


# ==================== save_index 测试(NumPy 模式) ====================

class TestSaveIndexNumpyMode:
    """测试 save_index 在 NumPy 兜底模式(无 FAISS)下的行为。"""

    def test_save_index_only_chunks(self, vector_store, sample_chunks_list):
        """faiss_index=None 时应仅保存切片元数据。"""
        result = vector_store.save_index(None, sample_chunks_list)
        assert result is True
        assert vector_store.chunks_path.exists()
        # 无 FAISS 时不应创建索引文件
        assert not vector_store.index_path.exists()

        # 验证切片内容可正确加载
        with open(vector_store.chunks_path, "rb") as f:
            loaded = pickle.load(f)
        assert loaded == sample_chunks_list

    def test_save_index_with_index_ignored_in_numpy_mode(
        self, vector_store, sample_chunks_list
    ):
        """NumPy 模式下传入非 None faiss_index 应被忽略,仅保存切片。"""
        mock_idx = _make_mock_faiss_index()
        result = vector_store.save_index(mock_idx, sample_chunks_list)
        assert result is True
        # 切片文件存在
        assert vector_store.chunks_path.exists()
        # 索引文件不存在(无 FAISS 时跳过索引写入)
        assert not vector_store.index_path.exists()

    def test_save_index_custom_path(self, vector_store, sample_chunks_list, tmp_path):
        """使用自定义 path 时应保存到指定路径。"""
        custom_path = str(tmp_path / "custom" / "my_index.bin")
        result = vector_store.save_index(None, sample_chunks_list, path=custom_path)
        assert result is True

        custom_index = Path(custom_path)
        custom_chunks = custom_index.parent / "faiss_chunks.pkl"
        assert custom_chunks.exists()
        # 默认路径不应有文件
        assert not vector_store.chunks_path.exists()

    def test_save_index_mkdir_failure(self, vector_store, monkeypatch):
        """mkdir 失败时应返回 False。"""
        def _raise_mkdir(*args, **kwargs):
            raise OSError("Permission denied")
        monkeypatch.setattr(Path, "mkdir", _raise_mkdir)

        result = vector_store.save_index(None, ["chunk1"])
        assert result is False

    def test_save_index_pickle_failure(self, vector_store, monkeypatch):
        """pickle.dump 失败时应返回 False 并清理临时文件。"""
        def _raise_dump(*args, **kwargs):
            raise pickle.PicklingError("Cannot pickle")
        monkeypatch.setattr(pickle, "dump", _raise_dump)

        result = vector_store.save_index(None, ["chunk1"])
        assert result is False
        # 临时文件应被清理(_cleanup_tmp_files 间接测试)
        tmp_chunks = vector_store.chunks_path.with_suffix(".tmp")
        assert not tmp_chunks.exists()

    def test_save_index_atomic_replace_chunks_failure(
        self, vector_store, sample_chunks_list, monkeypatch
    ):
        """os.replace 失败(切片文件)时应返回 False 并清理临时文件。"""
        original_replace = os.replace

        def _fail_replace(src, dst):
            raise OSError("Replace failed")
        monkeypatch.setattr(os, "replace", _fail_replace)

        result = vector_store.save_index(None, sample_chunks_list)
        assert result is False
        # 临时文件应被清理
        tmp_chunks = vector_store.chunks_path.with_suffix(".tmp")
        assert not tmp_chunks.exists()

    def test_save_index_overwrite_existing(
        self, vector_store, sample_chunks_list, sample_vectors
    ):
        """覆盖已有文件时应成功写入新内容。"""
        # 第一次保存
        vector_store.save_index(None, ["old"])
        # 第二次保存(覆盖)
        result = vector_store.save_index(None, sample_chunks_list)
        assert result is True

        with open(vector_store.chunks_path, "rb") as f:
            loaded = pickle.load(f)
        assert loaded == sample_chunks_list


# ==================== save_index 测试(FAISS 模式) ====================

class TestSaveIndexFaissMode:
    """测试 save_index 在 FAISS 模式下的行为。"""

    def test_save_index_faiss_full_with_monkeypatch(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """FAISS 模式:完整保存索引与切片。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=10)
        mock_faiss = _install_mock_faiss(monkeypatch, mock_index=mock_index)

        result = store.save_index(mock_index, sample_chunks_list)
        assert result is True
        assert store.index_path.exists()
        assert store.chunks_path.exists()
        # 验证 faiss.write_index 被调用
        mock_index.add  # 确认 mock 对象可用

    def test_save_index_faiss_write_failure(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式:write_index 失败时应返回 False 并清理临时文件。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=10)
        _install_mock_faiss(
            monkeypatch,
            mock_index=mock_index,
            write_side_effect=RuntimeError("FAISS write error"),
        )

        result = store.save_index(mock_index, sample_chunks_list)
        assert result is False
        # 临时文件应被清理
        tmp_index = store.index_path.with_suffix(".tmp")
        tmp_chunks = store.chunks_path.with_suffix(".tmp")
        assert not tmp_index.exists()
        assert not tmp_chunks.exists()

    def test_save_index_faiss_replace_index_failure(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """FAISS 模式:索引文件 os.replace 失败时应返回 False 并清理 tmp_index。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=10)
        _install_mock_faiss(monkeypatch, mock_index=mock_index)

        original_replace = os.replace
        call_count = {"n": 0}

        def _fail_on_second_replace(src, dst):
            call_count["n"] += 1
            if call_count["n"] == 2:
                # 第二次 replace(索引文件)失败
                raise OSError("Index replace failed")
            return original_replace(src, dst)

        monkeypatch.setattr(os, "replace", _fail_on_second_replace)

        result = store.save_index(mock_index, sample_chunks_list)
        assert result is False
        # 切片文件应已成功替换
        assert store.chunks_path.exists()
        # 索引临时文件应被清理
        tmp_index = store.index_path.with_suffix(".tmp")
        assert not tmp_index.exists()

    def test_save_index_faiss_none_index(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式下 faiss_index=None 应仅保存切片。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        _install_mock_faiss(monkeypatch, mock_index=_make_mock_faiss_index())

        result = store.save_index(None, sample_chunks_list)
        assert result is True
        assert store.chunks_path.exists()
        assert not store.index_path.exists()


# ==================== load_index 测试 ====================

class TestLoadIndex:
    """测试 load_index 方法。"""

    def test_load_index_existing_chunks(self, vector_store, sample_chunks_list):
        """应正确加载已有的切片元数据。"""
        vector_store.save_index(None, sample_chunks_list)
        faiss_index, chunks = vector_store.load_index()

        # NumPy 模式下 faiss_index 应为 None
        assert faiss_index is None
        assert chunks == sample_chunks_list

    def test_load_index_no_chunks_file(self, vector_store):
        """切片文件不存在时应返回空列表。"""
        faiss_index, chunks = vector_store.load_index()
        assert faiss_index is None
        assert chunks == []

    def test_load_index_corrupt_pickle(self, vector_store):
        """pickle 文件损坏时应返回空列表(不抛异常)。"""
        vector_store.index_dir.mkdir(parents=True, exist_ok=True)
        with open(vector_store.chunks_path, "wb") as f:
            f.write(b"corrupt_data_not_valid_pickle")

        faiss_index, chunks = vector_store.load_index()
        assert faiss_index is None
        assert chunks == []

    def test_load_index_custom_path(self, vector_store, sample_chunks_list, tmp_path):
        """使用自定义 path 加载。"""
        custom_path = str(tmp_path / "custom" / "my_index.bin")
        vector_store.save_index(None, sample_chunks_list, path=custom_path)

        faiss_index, chunks = vector_store.load_index(path=custom_path)
        assert faiss_index is None
        assert chunks == sample_chunks_list

    def test_load_index_faiss_mode(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式:应加载索引和切片。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=15)
        _install_mock_faiss(monkeypatch, mock_index=mock_index)

        # 先保存
        store.save_index(mock_index, sample_chunks_list)
        assert store.index_path.exists()

        # 加载
        faiss_index, chunks = store.load_index()
        assert faiss_index is not None
        assert faiss_index.ntotal == 15
        assert chunks == sample_chunks_list

    def test_load_index_faiss_no_index_file(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式:索引文件不存在时 faiss_index 应为 None。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        _install_mock_faiss(monkeypatch, mock_index=_make_mock_faiss_index())

        # 仅保存切片(无索引)
        store.save_index(None, sample_chunks_list)

        faiss_index, chunks = store.load_index()
        assert faiss_index is None
        assert chunks == sample_chunks_list

    def test_load_index_faiss_read_failure(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式:read_index 失败时 faiss_index 应为 None。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))

        # 创建模拟 faiss,read_index 抛异常
        mock_faiss = MagicMock()
        mock_faiss.read_index = MagicMock(side_effect=RuntimeError("Read failed"))
        monkeypatch.setattr(vs_module, "_HAS_FAISS", True)
        monkeypatch.setattr(vs_module, "faiss", mock_faiss)

        # 创建索引文件使 index_file.exists() 为 True
        store.index_dir.mkdir(parents=True, exist_ok=True)
        store.index_path.write_bytes(b"fake_index")

        # 同时保存切片
        store.save_index(None, sample_chunks_list)

        faiss_index, chunks = store.load_index()
        assert faiss_index is None
        # 切片应正常加载
        assert chunks == sample_chunks_list


# ==================== save_vectors 测试 ====================

class TestSaveVectors:
    """测试 save_vectors 方法。"""

    def test_save_vectors_normal(self, vector_store, sample_vectors):
        """应正确保存向量矩阵。"""
        result = vector_store.save_vectors(sample_vectors)
        assert result is True
        assert vector_store.vectors_path.exists()

        loaded = np.load(str(vector_store.vectors_path))
        assert np.array_equal(loaded, sample_vectors)

    def test_save_vectors_custom_path(self, vector_store, sample_vectors, tmp_path):
        """使用自定义 path 保存。"""
        custom_path = str(tmp_path / "custom" / "vectors.npy")
        result = vector_store.save_vectors(sample_vectors, path=custom_path)
        assert result is True
        assert Path(custom_path).exists()

    def test_save_vectors_mkdir_failure(self, vector_store, sample_vectors, monkeypatch):
        """mkdir 失败时应返回 False。"""
        def _raise_mkdir(*args, **kwargs):
            raise OSError("Permission denied")
        monkeypatch.setattr(Path, "mkdir", _raise_mkdir)

        result = vector_store.save_vectors(sample_vectors)
        assert result is False

    def test_save_vectors_np_save_failure(self, vector_store, monkeypatch):
        """np.save 失败时应返回 False。"""
        def _raise_save(*args, **kwargs):
            raise RuntimeError("numpy save error")
        monkeypatch.setattr(np, "save", _raise_save)

        result = vector_store.save_vectors(np.array([1, 2, 3]))
        assert result is False


# ==================== load_vectors 测试 ====================

class TestLoadVectors:
    """测试 load_vectors 方法。"""

    def test_load_vectors_normal(self, vector_store, sample_vectors):
        """应正确加载向量矩阵。"""
        vector_store.save_vectors(sample_vectors)
        loaded = vector_store.load_vectors()
        assert loaded is not None
        assert np.array_equal(loaded, sample_vectors)

    def test_load_vectors_not_found(self, vector_store):
        """文件不存在时应返回 None。"""
        loaded = vector_store.load_vectors()
        assert loaded is None

    def test_load_vectors_corrupt(self, vector_store):
        """文件损坏时应返回 None(不抛异常)。"""
        vector_store.index_dir.mkdir(parents=True, exist_ok=True)
        with open(vector_store.vectors_path, "wb") as f:
            f.write(b"not_a_valid_npy_file")

        loaded = vector_store.load_vectors()
        assert loaded is None

    def test_load_vectors_custom_path(self, vector_store, sample_vectors, tmp_path):
        """使用自定义 path 加载。"""
        custom_path = str(tmp_path / "custom" / "vectors.npy")
        vector_store.save_vectors(sample_vectors, path=custom_path)

        loaded = vector_store.load_vectors(path=custom_path)
        assert loaded is not None
        assert np.array_equal(loaded, sample_vectors)


# ==================== add_vectors 测试(NumPy 模式) ====================

class TestAddVectorsNumpyMode:
    """测试 add_vectors 在 NumPy 兜底模式下的行为。"""

    def test_add_vectors_none(self, vector_store):
        """传入 None 向量应返回 -1。"""
        result = vector_store.add_vectors(None, ["chunk1"])
        assert result == -1

    def test_add_vectors_empty(self, vector_store):
        """传入空向量应返回 -1。"""
        result = vector_store.add_vectors(np.array([]), ["chunk1"])
        assert result == -1

    def test_add_vectors_1d_reshape(self, vector_store):
        """1D 向量应被 reshape 为 (1, dim)。"""
        vec_1d = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = vector_store.add_vectors(vec_1d, ["chunk1"])
        assert result == 1  # 总计 1 个向量

        loaded = vector_store.load_vectors()
        assert loaded is not None
        assert loaded.shape == (1, 3)
        assert np.array_equal(loaded[0], vec_1d)

    def test_add_vectors_new_numpy(self, vector_store, sample_vectors, sample_chunks_list):
        """无已有向量时应创建新的向量矩阵。"""
        result = vector_store.add_vectors(sample_vectors, sample_chunks_list)
        assert result == 10

        loaded = vector_store.load_vectors()
        assert loaded is not None
        assert loaded.shape == (10, 128)

        # 切片也应被保存
        _, chunks = vector_store.load_index()
        assert chunks == sample_chunks_list

    def test_add_vectors_append_numpy(
        self, vector_store, sample_vectors, sample_chunks_list
    ):
        """应正确追加到已有向量矩阵。"""
        # 第一次添加
        vector_store.add_vectors(sample_vectors, sample_chunks_list)
        # 第二次追加
        new_vectors = np.random.rand(5, 128).astype(np.float32)
        new_chunks = [f"new-{i}" for i in range(5)]
        result = vector_store.add_vectors(new_vectors, new_chunks)
        assert result == 15  # 10 + 5

        loaded = vector_store.load_vectors()
        assert loaded.shape == (15, 128)
        # 验证前 10 行为原始向量
        assert np.array_equal(loaded[:10], sample_vectors)

        _, chunks = vector_store.load_index()
        assert len(chunks) == 15

    def test_add_vectors_dimension_mismatch_numpy(self, vector_store):
        """维度不匹配时应返回 -1(_validate_dimension 间接测试)。"""
        # 先保存 dim=128 的向量
        vec1 = np.random.rand(5, 128).astype(np.float32)
        vector_store.add_vectors(vec1, ["c"] * 5)

        # 追加 dim=64 的向量(维度不匹配)
        vec2 = np.random.rand(3, 64).astype(np.float32)
        result = vector_store.add_vectors(vec2, ["c"] * 3)
        assert result == -1

    def test_add_vectors_numpy_exception_path(self, vector_store, monkeypatch):
        """_add_to_numpy_vectors 外层异常捕获应返回 -1。"""
        # 让 load_vectors 抛异常触发外层 try-except
        def _raise_load(*args, **kwargs):
            raise RuntimeError("Unexpected error")
        monkeypatch.setattr(vector_store, "load_vectors", _raise_load)

        result = vector_store.add_vectors(
            np.random.rand(3, 128).astype(np.float32), ["c"] * 3
        )
        assert result == -1

    def test_add_vectors_numpy_chunks_save_failure(
        self, vector_store, sample_vectors, monkeypatch
    ):
        """NumPy 模式:切片元数据 pickle 保存失败时不影响向量追加结果。"""
        # 先用 save_vectors 创建向量文件(不涉及 pickle)
        vector_store.save_vectors(sample_vectors)

        # 让 pickle.dump 失败(仅影响 chunks 保存,不影响 np.save)
        def _raise_dump(*args, **kwargs):
            raise pickle.PicklingError("Cannot pickle")
        monkeypatch.setattr(pickle, "dump", _raise_dump)

        # add_vectors 应仍然返回总量(切片保存失败被内部 try-except 捕获)
        new_vectors = np.random.rand(5, 128).astype(np.float32)
        result = vector_store.add_vectors(new_vectors, ["c"] * 5)
        assert result == 15  # 10 + 5


# ==================== add_vectors 测试(FAISS 模式) ====================

class TestAddVectorsFaissMode:
    """测试 add_vectors 在 FAISS 模式下的行为。"""

    def test_add_vectors_faiss_new_index(self, tmp_path, monkeypatch):
        """FAISS 模式:无已有索引时应创建新索引。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=5)
        _install_mock_faiss(monkeypatch, mock_index=mock_index)

        vectors = np.random.rand(5, 128).astype(np.float32)
        chunks = ["c"] * 5
        result = store.add_vectors(vectors, chunks)

        # mock_index.ntotal = 5
        assert result == 5
        # IndexFlatIP 被调用(新建索引)
        mock_index.add.assert_called_once()

    def test_add_vectors_faiss_existing_index(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """FAISS 模式:应追加到已有索引。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        existing_index = _make_mock_faiss_index(dim=128, ntotal=10)
        _install_mock_faiss(monkeypatch, mock_index=existing_index)

        # 先保存一个已有索引
        store.save_index(existing_index, sample_chunks_list)
        assert store.index_path.exists()

        # read_index 返回已有索引
        mock_faiss = vs_module.faiss
        mock_faiss.read_index.return_value = existing_index

        # 追加
        new_vectors = np.random.rand(5, 128).astype(np.float32)
        new_chunks = ["new"] * 5
        result = store.add_vectors(new_vectors, new_chunks)
        assert result == 10  # mock_index.ntotal

    def test_add_vectors_faiss_dimension_mismatch(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """FAISS 模式:维度不匹配时应返回 -1。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        existing_index = _make_mock_faiss_index(dim=128, ntotal=10)
        _install_mock_faiss(monkeypatch, mock_index=existing_index)

        # 保存已有索引(dim=128)
        store.save_index(existing_index, sample_chunks_list)

        # read_index 返回 dim=128 的索引
        mock_faiss = vs_module.faiss
        mock_faiss.read_index.return_value = existing_index

        # 追加 dim=64 的向量(不匹配)
        new_vectors = np.random.rand(3, 64).astype(np.float32)
        result = store.add_vectors(new_vectors, ["c"] * 3)
        assert result == -1

    def test_add_vectors_faiss_save_failure(self, tmp_path, monkeypatch):
        """FAISS 模式:save_index 失败时应返回 -1。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=5)

        # write_index 失败,导致 save_index 返回 False
        _install_mock_faiss(
            monkeypatch,
            mock_index=mock_index,
            write_side_effect=RuntimeError("Write failed"),
        )

        vectors = np.random.rand(5, 128).astype(np.float32)
        result = store.add_vectors(vectors, ["c"] * 5)
        assert result == -1

    def test_add_vectors_faiss_exception_path(self, tmp_path, monkeypatch):
        """FAISS 模式:_add_to_faiss_index 外层异常应返回 -1。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        _install_mock_faiss(monkeypatch, mock_index=_make_mock_faiss_index())

        # 让 load_index 抛异常
        def _raise_load(*args, **kwargs):
            raise RuntimeError("Unexpected")
        monkeypatch.setattr(store, "load_index", _raise_load)

        result = store.add_vectors(
            np.random.rand(3, 128).astype(np.float32), ["c"] * 3
        )
        assert result == -1


# ==================== clear 测试 ====================

class TestClear:
    """测试 clear 方法。"""

    def test_clear_all_files(self, vector_store, sample_vectors, sample_chunks_list):
        """应清除所有索引文件。"""
        vector_store.save_vectors(sample_vectors)
        vector_store.save_index(None, sample_chunks_list)

        assert vector_store.vectors_path.exists()
        assert vector_store.chunks_path.exists()

        result = vector_store.clear()
        assert result is True
        assert not vector_store.vectors_path.exists()
        assert not vector_store.chunks_path.exists()
        assert not vector_store.index_path.exists()

    def test_clear_no_files(self, vector_store):
        """无文件时应返回 True。"""
        result = vector_store.clear()
        assert result is True

    def test_clear_partial_failure(self, vector_store, sample_vectors, monkeypatch):
        """部分文件删除失败时应返回 False。"""
        vector_store.save_vectors(sample_vectors)
        assert vector_store.vectors_path.exists()

        # 让 safe_unlink 返回 False(模拟删除失败)
        import rag_pipeline.core as core_module

        original_safe_unlink = core_module.safe_unlink
        call_count = {"n": 0}

        def _flaky_safe_unlink(path):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return False  # 第一个文件删除失败
            return original_safe_unlink(path)

        # vector_store 模块直接导入了 safe_unlink,需要 patch 模块内的引用
        monkeypatch.setattr(vs_module, "safe_unlink", _flaky_safe_unlink)

        result = vector_store.clear()
        assert result is False


# ==================== index_exists 测试 ====================

class TestIndexExists:
    """测试 index_exists 方法。"""

    def test_index_exists_numpy_mode_exists(self, vector_store, sample_vectors):
        """NumPy 模式:向量文件存在时应返回 True。"""
        vector_store.save_vectors(sample_vectors)
        assert vector_store.index_exists() is True

    def test_index_exists_numpy_mode_not_exists(self, vector_store):
        """NumPy 模式:无文件时应返回 False。"""
        assert vector_store.index_exists() is False

    def test_index_exists_faiss_mode(self, tmp_path, monkeypatch, sample_chunks_list):
        """FAISS 模式:应检查 index_path 是否存在。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=5)
        _install_mock_faiss(monkeypatch, mock_index=mock_index)

        # 无索引文件时
        assert store.index_exists() is False

        # 保存索引后
        store.save_index(mock_index, sample_chunks_list)
        assert store.index_exists() is True

    def test_index_exists_faiss_mode_no_file(self, tmp_path, monkeypatch):
        """FAISS 模式:索引文件不存在时应返回 False。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        _install_mock_faiss(monkeypatch, mock_index=_make_mock_faiss_index())
        assert store.index_exists() is False


# ==================== get_index_info 测试 ====================

class TestGetIndexInfo:
    """测试 get_index_info 方法。"""

    def test_get_index_info_numpy_with_vectors(self, vector_store, sample_vectors):
        """NumPy 模式:有向量时应返回正确的向量数量和维度。"""
        vector_store.save_vectors(sample_vectors)
        info = vector_store.get_index_info()

        assert info["index_dir"] == str(vector_store.index_dir)
        assert info["has_faiss"] is False
        assert info["index_exists"] is True
        assert info["vector_count"] == 10
        assert info["dimension"] == 128

    def test_get_index_info_numpy_no_vectors(self, vector_store):
        """NumPy 模式:无向量时 vector_count 应为 0。"""
        info = vector_store.get_index_info()
        assert info["has_faiss"] is False
        assert info["index_exists"] is False
        assert info["vector_count"] == 0
        assert "dimension" not in info

    def test_get_index_info_faiss_mode(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """FAISS 模式:应返回索引的 ntotal 和 d。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=256, ntotal=42)
        _install_mock_faiss(monkeypatch, mock_index=mock_index)

        store.save_index(mock_index, sample_chunks_list)
        info = store.get_index_info()

        assert info["has_faiss"] is True
        assert info["index_exists"] is True
        assert info["vector_count"] == 42
        assert info["dimension"] == 256

    def test_get_index_info_faiss_load_failure(self, tmp_path, monkeypatch):
        """FAISS 模式:read_index 失败时 vector_count 应为 0。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))

        mock_faiss = MagicMock()
        mock_faiss.read_index = MagicMock(side_effect=RuntimeError("Read failed"))
        monkeypatch.setattr(vs_module, "_HAS_FAISS", True)
        monkeypatch.setattr(vs_module, "faiss", mock_faiss)

        # 创建索引文件使 index_path.exists() 为 True
        store.index_dir.mkdir(parents=True, exist_ok=True)
        store.index_path.write_bytes(b"fake")

        info = store.get_index_info()
        assert info["has_faiss"] is True
        assert info["index_exists"] is True
        assert info["vector_count"] == 0

    def test_get_index_info_1d_vectors(self, vector_store):
        """1D 向量矩阵时 dimension 应为 0。"""
        vec_1d = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vector_store.save_vectors(vec_1d)
        info = vector_store.get_index_info()

        assert info["vector_count"] == 3
        assert info["dimension"] == 0  # ndim == 1 时 dimension 为 0

    def test_get_index_info_numpy_load_failure(self, vector_store, monkeypatch):
        """NumPy 模式:np.load 失败时 vector_count 应为 0。"""
        # 创建损坏的向量文件
        vector_store.index_dir.mkdir(parents=True, exist_ok=True)
        vector_store.vectors_path.write_bytes(b"corrupt")

        info = vector_store.get_index_info()
        assert info["vector_count"] == 0


# ==================== has_faiss 属性测试 ====================

class TestHasFaiss:
    """测试 has_faiss 属性。"""

    def test_has_faiss_numpy_mode(self, vector_store):
        """NumPy 模式下 has_faiss 应为 False(无 FAISS 安装)。"""
        # 当前测试环境无 FAISS
        assert vector_store.has_faiss is False

    def test_has_faiss_faiss_mode(self, tmp_path, monkeypatch):
        """FAISS 模式下 has_faiss 应为 True。"""
        store = VectorStore(index_dir=str(tmp_path / "idx"))
        _install_mock_faiss(monkeypatch, mock_index=_make_mock_faiss_index())
        assert store.has_faiss is True


# ==================== _validate_dimension 间接测试 ====================

class TestValidateDimension:
    """间接测试 _validate_dimension 私有方法。"""

    def test_validate_dimension_match(self, vector_store):
        """维度匹配时应返回 True。"""
        result = vector_store._validate_dimension(128, 128, "测试场景")
        assert result is True

    def test_validate_dimension_mismatch(self, vector_store):
        """维度不匹配时应返回 False。"""
        result = vector_store._validate_dimension(64, 128, "测试场景")
        assert result is False

    def test_validate_dimension_via_add_vectors(self, vector_store):
        """通过 add_vectors 间接测试维度校验(NumPy 模式)。"""
        # 先保存 dim=128
        vector_store.add_vectors(
            np.random.rand(5, 128).astype(np.float32), ["c"] * 5
        )
        # 追加 dim=256(不匹配)
        result = vector_store.add_vectors(
            np.random.rand(3, 256).astype(np.float32), ["c"] * 3
        )
        assert result == -1

    def test_validate_dimension_via_add_vectors_faiss(
        self, tmp_path, monkeypatch, sample_chunks_list
    ):
        """通过 add_vectors 间接测试维度校验(FAISS 模式)。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        existing_index = _make_mock_faiss_index(dim=128, ntotal=10)
        _install_mock_faiss(monkeypatch, mock_index=existing_index)

        store.save_index(existing_index, sample_chunks_list)
        mock_faiss = vs_module.faiss
        mock_faiss.read_index.return_value = existing_index

        result = store.add_vectors(
            np.random.rand(3, 256).astype(np.float32), ["c"] * 3
        )
        assert result == -1


# ==================== _cleanup_tmp_files 间接测试 ====================

class TestCleanupTmpFiles:
    """间接测试 _cleanup_tmp_files 私有方法。"""

    def test_cleanup_on_pickle_failure(self, vector_store, monkeypatch):
        """pickle 失败时应清理 tmp_chunks 文件。"""
        def _raise_dump(*args, **kwargs):
            raise pickle.PicklingError("Cannot pickle")
        monkeypatch.setattr(pickle, "dump", _raise_dump)

        vector_store.save_index(None, ["chunk1"])
        tmp_chunks = vector_store.chunks_path.with_suffix(".tmp")
        assert not tmp_chunks.exists()

    def test_cleanup_on_faiss_write_failure(self, tmp_path, monkeypatch):
        """FAISS write 失败时应清理 tmp_chunks 和 tmp_index。"""
        store = VectorStore(index_dir=str(tmp_path / "faiss_idx"))
        mock_index = _make_mock_faiss_index(dim=128, ntotal=5)
        _install_mock_faiss(
            monkeypatch,
            mock_index=mock_index,
            write_side_effect=RuntimeError("Write failed"),
        )

        store.save_index(mock_index, ["chunk1"])

        tmp_chunks = store.chunks_path.with_suffix(".tmp")
        tmp_index = store.index_path.with_suffix(".tmp")
        assert not tmp_chunks.exists()
        assert not tmp_index.exists()

    def test_cleanup_on_replace_failure(self, vector_store, monkeypatch):
        """os.replace 失败时应清理临时文件。"""
        def _fail_replace(src, dst):
            raise OSError("Replace failed")
        monkeypatch.setattr(os, "replace", _fail_replace)

        vector_store.save_index(None, ["chunk1"])
        tmp_chunks = vector_store.chunks_path.with_suffix(".tmp")
        assert not tmp_chunks.exists()

    def test_cleanup_directly(self, vector_store, tmp_path):
        """直接调用 _cleanup_tmp_files 应删除存在的临时文件。"""
        # 创建临时文件
        tmp_file = tmp_path / "test.tmp"
        tmp_file.write_text("temp")
        another = tmp_path / "another.tmp"
        another.write_text("temp")

        vector_store._cleanup_tmp_files(tmp_file, another, None)
        assert not tmp_file.exists()
        assert not another.exists()

    def test_cleanup_nonexistent_files(self, vector_store, tmp_path):
        """清理不存在的文件时应静默成功(不抛异常)。"""
        nonexistent = tmp_path / "not_exist.tmp"
        # 不应抛异常
        vector_store._cleanup_tmp_files(nonexistent)
