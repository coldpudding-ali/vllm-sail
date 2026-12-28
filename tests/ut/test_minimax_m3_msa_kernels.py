# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniMax M3 SAIL-MSA decode metadata and per-token top-k helpers.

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
    tl.cast = lambda value, dtype: np.asarray(value, dtype=dtype)
    tl.where = np.where
    tl.int64 = np.int64
    tl.store = _store
    tl.minimum = np.minimum
    tl.maximum = np.maximum

    triton = types.ModuleType("triton")
    triton.language = tl
    triton.jit = lambda fn: _Kernel(fn, tl)
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton.cdiv = lambda n, d: -(-n // d)

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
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


@pytest.mark.parametrize("width", [128, 300])
@pytest.mark.parametrize("sparse", [False, True], ids=["indexer", "attend"])
def test_stage_and_compact_decode_pages(kernels, width, sparse):
    # A strided source, a narrower graph view, and an inactive middle row
    # whose three reserved pages must remain a hole in the compacted output.
    src = np.arange(3 * 1280, dtype=np.int32).reshape(3, 1280)[:, 1::2]
    dst = np.full((3, 640), -17, np.int32)
    offsets = [0, 8, 8, 16]
    lengths = [width * 128, 384, 132]
    md = types.SimpleNamespace(
        block_table_tensor=_Tensor(src),
        seq_lens=_pages(lengths),
        query_start_loc=_pages(offsets),
    )
    state = types.SimpleNamespace(
        rows=3,
        qo_offsets=_pages([-1] * 4),
        qo_lens=_pages([-1] * 3),
        kv_lens=_pages([-1] * 3),
        table=_Tensor(dst[:, :width]),
    )
    kernels.stage_decode_inputs(md, state)
    expected = np.full_like(dst, -17)
    expected[0, :width] = src[0, :width]
    expected[2, :2] = src[2, :2]
    np.testing.assert_array_equal(dst, expected)
    np.testing.assert_array_equal(state.qo_offsets.array, offsets)
    np.testing.assert_array_equal(state.qo_lens.array, [8, 0, 8])
    np.testing.assert_array_equal(state.kv_lens.array, lengths)
    [(grid, _)] = kernels._stage_decode_inputs_kernel.launches
    assert grid == (3, (width + 255) // 256)

    # SAIL returns offsets per request for OnlyScore and per query for attend.
    padding = 257
    if sparse:
        indptr = [0] * 8 + [width + 3] * 8 + [width + 5] * (padding + 1)
        pages = None
    else:
        indptr = [0, width, width + 3, width + 5]
        pages = _pages([-7] * (16 + padding))
    storage = np.full(width + 7, -7, np.int32)
    kernels.prepare_decode_metadata(
        state.qo_offsets,
        state.kv_lens,
        state.table,
        _pages(indptr),
        _Tensor(storage[1:-1]),
        pages,
        sparse=sparse,
        max_query_len=8,
    )
    np.testing.assert_array_equal(
        storage, [-7, *src[0, :width], -7, -7, -7, *src[2, :2], -7]
    )
    if pages is not None:
        np.testing.assert_array_equal(
            pages.array, [width] * 8 + [1] * 4 + [2] * 4 + [0] * padding
        )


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


@pytest.mark.requires_runtime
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
