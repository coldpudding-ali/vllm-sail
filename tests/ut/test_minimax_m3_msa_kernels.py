# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniMax M3 SAIL-MSA per-token top-k helpers.

The CPU-only tier has neither torch nor Triton, so ``kernels`` is imported with
a fake ``triton.jit`` that runs the kernel body once per program id on NumPy
storage. This covers the launcher contract and the kernel's masking math; it
does not test Triton compilation or native SAIL variable-length plan support.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

import vllm_sail.models.minimax_m3_msa  # noqa: F401  (marks the parent package)

np = pytest.importorskip("numpy")

_MODULE = "vllm_sail.models.minimax_m3_msa.kernels"
_NEG_INF = float("-inf")


class _Tensor:
    """Minimal tensor surface, including offset views and row-strided tables."""

    def __init__(self, array, device: str = "cuda:0") -> None:
        self.array = array
        self.device = device
        self.shape = array.shape
        self.dtype = array.dtype

    def is_contiguous(self) -> bool:
        return bool(self.array.flags.c_contiguous)

    def stride(self, dim: int | None = None):
        strides = tuple(s // self.array.itemsize for s in self.array.strides)
        return strides if dim is None else strides[dim]

    def numel(self) -> int:
        return int(self.array.size)

    def pointer(self) -> _Pointer:
        storage = self.array
        while isinstance(storage.base, np.ndarray):
            storage = storage.base
        assert storage.flags.c_contiguous
        offset = (self.array.ctypes.data - storage.ctypes.data) // storage.itemsize
        return _Pointer(storage.reshape(-1), offset)


class _Pointer:
    def __init__(self, storage, offset=0) -> None:
        self.storage, self.offset = storage, offset

    def __add__(self, offset) -> _Pointer:
        return _Pointer(self.storage, self.offset + offset)


def _load(pointer: _Pointer, mask=True, other=0):
    offset, mask = np.broadcast_arrays(pointer.offset, mask)
    result = np.full(offset.shape, other, dtype=pointer.storage.dtype)
    result[mask] = pointer.storage[offset[mask]]
    return result


def _store(pointer: _Pointer, value, mask=True) -> None:
    offset, value, mask = np.broadcast_arrays(pointer.offset, value, mask)
    pointer.storage[offset[mask]] = value[mask]


class _Kernel:
    """``triton.jit`` stand-in: ``kernel[grid](...)`` loops over the grid."""

    def __init__(self, fn, tl) -> None:
        self.fn, self.tl, self.launches = fn, tl, []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, kwargs))
            args = [a.pointer() if isinstance(a, _Tensor) else a for a in args]
            body_kwargs = {
                key: value for key, value in kwargs.items() if key != "num_warps"
            }
            for pid in np.ndindex(*grid):
                self.tl.program_id = lambda axis, pid=pid: pid[axis]
                self.fn(*args, **body_kwargs)

        return launch


@pytest.fixture
def kernels(monkeypatch: pytest.MonkeyPatch):
    tl = types.ModuleType("triton.language")
    tl.constexpr = object()
    tl.arange = lambda start, stop: np.arange(start, stop)
    tl.load = _load
    tl.cumsum = lambda value: np.cumsum(value, dtype=value.dtype)
    tl.cast = lambda value, dtype: np.asarray(value, dtype=dtype)
    tl.full = lambda shape, value, dtype: np.full(shape, value, dtype=dtype)
    tl.where = np.where
    tl.int32 = np.int32
    tl.int64 = np.int64
    tl.store = _store
    tl.minimum = np.minimum
    tl.maximum = np.maximum

    triton = types.ModuleType("triton")
    triton.language = tl
    triton.jit = lambda fn: _Kernel(fn, tl)
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton.cdiv = lambda n, d: -(-n // d)

    torch = types.ModuleType("torch")
    torch.bfloat16 = np.float16
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    monkeypatch.delitem(sys.modules, _MODULE, raising=False)
    module = importlib.import_module(_MODULE)
    yield module
    sys.modules.pop(_MODULE, None)


def _scores(heads: int, tiles: int, tokens: int) -> _Tensor:
    return _Tensor(np.full((heads, tiles, tokens), _NEG_INF, dtype=np.float32))


def _pages(values) -> _Tensor:
    return _Tensor(np.asarray(values, dtype=np.int32))


def _expected(pages, heads: int, tiles: int, init: int, local: int, module):
    expected = np.full((heads, tiles, len(pages)), _NEG_INF, dtype=np.float32)
    for token, count in enumerate(pages):
        expected[:, : min(init, count), token] = module._INIT_SCORE
        # The local window is stored second and wins where the two overlap.
        expected[:, max(count - local, 0) : count, token] = module._LOCAL_SCORE
    return expected


@pytest.mark.parametrize(
    ("init", "local"), [(1, 4), (2, 3), (3, 0), (0, 2), (5, 5)], ids=str
)
def test_forces_per_token_init_and_local_tiles(kernels, init: int, local: int):
    # Causal page counts below, at and above both windows; the extra trailing
    # entry mirrors the padded positions buffer, which must not be read.
    pages = [1, 2, 3, 5, 9, 10]
    heads, tiles, tokens = 2, 10, 5
    scores = _scores(heads, tiles, tokens)
    kernels.force_init_local_scores(scores, _pages(pages), init, local)
    np.testing.assert_array_equal(
        scores.array, _expected(pages[:tokens], heads, tiles, init, local, kernels)
    )
    [(grid, kwargs)] = kernels._force_init_local_scores_kernel.launches
    assert grid == (tokens, heads)
    assert kwargs["BLOCK"] == 1 << (max(init, local, 1) - 1).bit_length()


def test_no_forced_tiles_skips_the_launch(kernels):
    scores = _scores(1, 4, 2)
    kernels.force_init_local_scores(scores, _pages([1, 2]), 0, 0)
    assert np.all(scores.array == _NEG_INF)
    assert not kernels._force_init_local_scores_kernel.launches


@pytest.mark.parametrize(
    ("shape", "transpose", "pages", "needle"),
    [
        ((1, 3, 4), True, [1] * 3, "contiguous"),
        ((1, 4, 3), False, [1, 1], "< tokens"),
        ((1, 4, 2), False, [1, 1], "pages on cpu"),
    ],
    ids=["non-contiguous", "short-pages", "device-mismatch"],
)
def test_rejects_inputs_the_kernel_cannot_address(
    kernels, shape, transpose: bool, pages, needle: str
):
    array = np.zeros(shape, np.float32)
    scores = _Tensor(array.transpose(0, 2, 1) if transpose else array)
    num_valid_pages = _pages(pages)
    if needle == "pages on cpu":
        num_valid_pages.device = "cpu"
    with pytest.raises(AssertionError, match=needle):
        kernels.force_init_local_scores(scores, num_valid_pages, 1, 1)
    assert not kernels._force_init_local_scores_kernel.launches


def _native_decode_offsets(qo, kv, tokens, sparse):
    """Model the planner layout, without calling or validating native SAIL."""
    qo = np.asarray(qo, dtype=np.int32)
    kv = np.asarray(kv, dtype=np.int32)
    offsets = np.concatenate(([0], np.cumsum(qo))).astype(np.int32)
    request_pages = np.concatenate(([0], np.cumsum((kv + 127) // 128)))
    if sparse:
        kvptr = np.full(tokens + 1, request_pages[-1], dtype=np.int32)
        kvptr[: offsets[-1]] = np.repeat(request_pages[:-1], qo)
    else:
        kvptr = request_pages.astype(np.int32)
    return offsets, kvptr


def _decode_buffers(qo, kv, max_pages, tokens, *, sparse, write_pages):
    offsets, kvptr = _native_decode_offsets(qo, kv, tokens, sparse)
    table = np.arange(len(qo) * max_pages, dtype=np.int32).reshape(len(qo), max_pages)
    return (
        _pages(offsets),
        _pages(kv),
        _Tensor(table),
        _pages(kvptr),
        _pages([-7] * table.size),
        _pages([-7] * tokens) if write_pages else None,
    )


@pytest.mark.parametrize("width", [128, 600])
def test_stage_decode_inputs_copies_active_pages_into_bucket(kernels, width):
    from types import SimpleNamespace

    rows = 3
    src = np.arange(rows * 1230, dtype=np.int32).reshape(rows, 1230)[:, 1::2]
    dst = np.full((rows, 640), -17, np.int32)
    offsets = np.array([0, 8, 8, 9], dtype=np.int32)
    counts = [width, 3, 2]
    lengths = np.array(counts, dtype=np.int32) * 128
    state = SimpleNamespace(
        rows=rows,
        qo_offsets=_pages([-1] * 4),
        qo_lens=_pages([-1] * 3),
        kv_lens=_pages([-1] * 3),
        table=_Tensor(dst[:, :width]),
    )
    metadata = SimpleNamespace(
        block_table_tensor=_Tensor(src),
        seq_lens=_Tensor(lengths),
        query_start_loc=_Tensor(offsets),
    )
    kernels.stage_decode_inputs(metadata, state)
    expected = np.full_like(dst, -17)
    for row in (0, 2):
        expected[row, : counts[row]] = src[row, : counts[row]]
    np.testing.assert_array_equal(dst, expected)
    np.testing.assert_array_equal(state.qo_offsets.array, offsets)
    np.testing.assert_array_equal(state.qo_lens.array, np.diff(offsets))
    np.testing.assert_array_equal(state.kv_lens.array, lengths)
    [(grid, _)] = kernels._stage_decode_inputs_kernel.launches
    assert grid == (rows, (width + 255) // 256)


def _check_decode_metadata(kernels, monkeypatch, *args, sparse, max_query_len):
    qo_offsets, kv_lens, table, kvptr, indices, pages = args
    inputs = [(tensor, tensor.array.copy()) for tensor in args[:4]]
    qo = np.diff(qo_offsets.array)
    kv = kv_lens.array
    starts = np.concatenate(([0], np.cumsum((kv + 127) // 128)))
    expected_indices = indices.array.copy()
    expected_pages = np.zeros(pages.numel(), dtype=np.int32) if pages else None
    for row, qlen in enumerate(qo):
        if qlen:
            count = min((kv[row] + 127) // 128, table.shape[1])
            expected_indices[starts[row] : starts[row] + count] = table.array[
                row, :count
            ]
            if pages is not None:
                begin, end = qo_offsets.array[row : row + 2]
                expected_pages[begin:end] = (
                    np.arange(kv[row] - qlen, kv[row]) // 128 + 1
                )

    kernel = kernels._prepare_decode_metadata_kernel
    tl = kernel.tl
    tasks_per_req = -(-max(table.shape[1], max_query_len) // 256)
    normal_tasks = len(qo) * tasks_per_req
    writes = np.zeros(pages.numel(), dtype=np.int32) if pages else None

    def checked_load(pointer, mask=True, other=0):
        offset, valid = np.broadcast_arrays(pointer.offset, mask)
        selected = offset[valid]
        if selected.size and np.shares_memory(pointer.storage, kvptr.array):
            row = int(tl.program_id(0)) // tasks_per_req
            assert row < len(qo) and qo[row] > 0, "empty requests must not read kvptr"
            index = qo_offsets.array[row] if sparse else row
            np.testing.assert_array_equal(selected, [kvptr.pointer().offset + index])
        if selected.size and np.shares_memory(pointer.storage, table.array):
            row = int(tl.program_id(0)) // tasks_per_req
            assert row < len(qo) and qo[row] > 0, "empty requests must not read table"
        return _load(pointer, mask, other)

    def checked_store(pointer, value, mask=True):
        if pages is not None and np.shares_memory(pointer.storage, pages.array):
            offset, valid = np.broadcast_arrays(pointer.offset, mask)
            tokens = offset[valid] - pages.pointer().offset
            assert np.all((tokens >= 0) & (tokens < pages.numel()))
            if int(tl.program_id(0)) >= normal_tasks:
                assert np.all(tokens >= qo_offsets.array[-1])
            else:
                assert np.all(tokens < qo_offsets.array[-1])
            np.add.at(writes, tokens, 1)
        _store(pointer, value, mask)

    before = sum(
        len(k.launches) for k in vars(kernels).values() if isinstance(k, _Kernel)
    )
    with monkeypatch.context() as patch:
        patch.setattr(tl, "load", checked_load)
        patch.setattr(tl, "store", checked_store)
        kernels.prepare_decode_metadata(
            *args, sparse=sparse, max_query_len=max_query_len
        )
    after = sum(
        len(k.launches) for k in vars(kernels).values() if isinstance(k, _Kernel)
    )
    assert after - before == 1
    grid, kwargs = kernel.launches[-1]
    tail_tasks = -(-pages.numel() // 256) if pages is not None else 0
    assert grid == (normal_tasks + tail_tasks,)
    assert kwargs["WRITE_PAGES"] is (pages is not None)
    assert kwargs["SPARSE"] is sparse
    assert kwargs["TASKS_PER_REQ"] == tasks_per_req
    assert kwargs["NUM_TOKENS"] == (pages.numel() if pages is not None else 0)
    np.testing.assert_array_equal(indices.array, expected_indices)
    if pages is not None:
        np.testing.assert_array_equal(pages.array, expected_pages)
        np.testing.assert_array_equal(writes, np.ones(pages.numel(), dtype=np.int32))
    for tensor, snapshot in inputs:
        np.testing.assert_array_equal(tensor.array, snapshot)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("write_pages", [False, True], ids=["no-pages", "causal-pages"])
@pytest.mark.parametrize("rows", [1, 3, 4, 33])
@pytest.mark.parametrize("query_len", [1, 8])
def test_decode_metadata_uses_one_launch_and_native_offsets(
    kernels, monkeypatch, sparse, write_pages, rows, query_len
):
    qo = np.full(rows, query_len, dtype=np.int32)
    kv = np.arange(rows, dtype=np.int32) * 127 + query_len
    args = _decode_buffers(
        qo, kv, 40, rows * query_len + 3, sparse=sparse, write_pages=write_pages
    )
    _check_decode_metadata(
        kernels, monkeypatch, *args, sparse=sparse, max_query_len=query_len
    )


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("write_pages", [False, True])
@pytest.mark.parametrize(
    ("qo", "kv", "padding"),
    [
        ([0, 8, 0, 8], [384, 129, 256, 384], 5),
        ([1, 0, 8, 0], [128, 384, 265, 512], 257),
        ([0, 8, 0], [0, 384, 0], 0),
        ([0, 0, 0], [384, 128, 256], 5),
        ([0, 0, 0], [0, 0, 0], 0),
    ],
    ids=["middle-holes", "trailing-holes", "zero-kv", "all-empty-holes", "all-empty"],
)
def test_decode_metadata_skips_empty_requests_without_repacking_holes(
    kernels, monkeypatch, sparse, write_pages, qo, kv, padding
):
    args = _decode_buffers(
        qo, kv, 4, sum(qo) + padding, sparse=sparse, write_pages=write_pages
    )
    _check_decode_metadata(
        kernels, monkeypatch, *args, sparse=sparse, max_query_len=max(qo)
    )


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("write_pages", [False, True])
@pytest.mark.parametrize(
    ("qo", "kv", "max_pages"),
    [
        ([8, 0, 8], [128 * 257 + 1, 128 * 260, 128 * 300], 300),
        ([513, 0, 8], [641, 128, 265], 6),
    ],
    ids=["multiple-page-chunks", "multiple-query-chunks"],
)
def test_decode_metadata_covers_flattened_page_and_query_chunks(
    kernels, monkeypatch, sparse, write_pages, qo, kv, max_pages
):
    args = _decode_buffers(
        qo, kv, max_pages, sum(qo) + 259, sparse=sparse, write_pages=write_pages
    )
    _check_decode_metadata(
        kernels, monkeypatch, *args, sparse=sparse, max_query_len=max(qo)
    )


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("write_pages", [False, True])
def test_decode_metadata_updates_reused_buffers_and_clears_only_padding(
    kernels, monkeypatch, sparse, write_pages
):
    args = _decode_buffers(
        [8, 0, 8], [265, 256, 129], 4, 24, sparse=sparse, write_pages=write_pages
    )
    qo_offsets, kv_lens, table, kvptr, _, _ = args
    for qo, kv in [
        ([8, 0, 8], [265, 256, 129]),
        ([0, 1, 8], [384, 128, 8]),
        ([0, 0, 0], [128, 256, 384]),
        ([8, 8, 0], [129, 265, 128]),
    ]:
        offsets, planned = _native_decode_offsets(qo, kv, 24, sparse)
        qo_offsets.array[:] = offsets
        kv_lens.array[:] = kv
        kvptr.array[:] = planned
        table.array[:] += 20
        _check_decode_metadata(
            kernels, monkeypatch, *args, sparse=sparse, max_query_len=8
        )
    assert len(kernels._prepare_decode_metadata_kernel.launches) == 4


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("write_pages", [False, True])
def test_decode_metadata_respects_offset_views_strides_and_sentinels(
    kernels, monkeypatch, sparse, write_pages
):
    args = list(
        _decode_buffers(
            [8, 0, 1, 0],
            [265, 256, 129, 384],
            4,
            24,
            sparse=sparse,
            write_pages=write_pages,
        )
    )
    guarded = []
    for index, tensor in enumerate(args):
        if tensor is None:
            continue
        if index == 2:
            storage = np.full((6, 7), -99, dtype=np.int32)
            view = storage[1:5, 1:5]
        else:
            storage = np.full(tensor.numel() + 4, -99, dtype=np.int32)
            view = storage[1 : tensor.numel() + 1]
        view[:] = tensor.array
        guards = storage == -99
        guarded.append((storage, guards))
        args[index] = _Tensor(view)
        assert args[index].pointer().offset > 0
    assert args[2].stride(0) == 7
    _check_decode_metadata(kernels, monkeypatch, *args, sparse=sparse, max_query_len=8)
    for storage, guards in guarded:
        assert np.all(storage[guards] == -99)


@pytest.mark.parametrize("count", [0, 1, 16, 17, 8192])
def test_native_sorted_clamp_masks_only_the_causal_tail(kernels, count):
    indices = np.array(
        [0, 1, 3, 5, 10, 15, 16, 127, 128, 1816, 1817, 2048, 4096, 8191, -1, -1],
        dtype=np.int32,
    )
    original = np.tile(indices, (3, 2, 1))
    storage = np.full(original.size + 32, -77, dtype=np.int32)
    storage[16:-16] = original.ravel()
    output = _Tensor(storage[16:-16].reshape(original.shape))
    counts = np.array([count, count // 2, 0], dtype=np.int32)
    pages = _pages(counts)
    kernels.clamp_sorted_topk_to_causal(output, pages)
    expected = np.where(
        (original >= 0) & (original < counts[:, None, None]), original, -1
    )
    np.testing.assert_array_equal(output.array, expected)
    np.testing.assert_array_equal(pages.array, counts)
    assert np.all(storage[:16] == -77) and np.all(storage[-16:] == -77)
    assert kernels._clamp_sorted_topk_to_causal_kernel.launches == [
        ((6,), {"NUM_HEADS": 2, "num_warps": 1})
    ]


def test_clamp_keeps_ascending_causal_ids_with_a_negative_tail():
    torch = pytest.importorskip("torch")
    from vllm_sail.models.minimax_m3_msa.common import clamp_topk_to_causal

    topk = torch.tensor(
        [[[3, 0, 7, 1]], [[5, -1, 2, 6]], [[9, 8, 7, 6]]], dtype=torch.int32
    )
    clamp_topk_to_causal(topk, torch.tensor([4, 3, 2], dtype=torch.int32))
    assert topk.tolist() == [
        [[0, 1, 3, -1]],
        [[2, -1, -1, -1]],
        [[-1, -1, -1, -1]],
    ]
