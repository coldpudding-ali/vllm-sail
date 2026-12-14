# SPDX-License-Identifier: Apache-2.0
"""CPU-only lifetime and dispatch tests; CUDA replay requires device coverage."""

from __future__ import annotations

import ast
import sys
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import ClassVar

import numpy as np
import pytest

from tests.support.source import definition

_SOURCE = Path(__file__).resolve().parents[2] / "vllm_sail/models/minimax_m3_msa"
_DEVICE = NS(type="cuda", index=3)
_STREAM = 12345
_STORAGE = (
    "workspace",
    "qo_lens",
    "kv_lens",
    "qo_offsets",
    "table",
    "indices",
    "pages",
    "score",
    "topk_workspace",
)


def _forbidden(*args, **kwargs):
    raise AssertionError("decode must not use host conversion or global workspace")


class _Tensor:
    """Only the view/copy surface used by the production decode paths."""

    def __init__(self, array, device=_DEVICE):
        self.array = array
        self.device = device

    @property
    def shape(self):
        return self.array.shape

    @property
    def dtype(self):
        return self.array.dtype

    def data_ptr(self):
        return self.array.ctypes.data

    def numel(self):
        return self.array.size

    def __getitem__(self, index):
        return _Tensor(self.array[index], self.device)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], type | np.dtype):
            return _Tensor(self.array.view(shape[0]), self.device)
        return _Tensor(self.array.reshape(shape), self.device)

    def copy_(self, other):
        assert self.device == other.device
        np.copyto(self.array, other.array)
        return self

    def fill_(self, value):
        self.array.fill(value)
        return self

    def element_size(self):
        return self.array.itemsize

    def split(self, size, dim):
        assert self.shape[dim] == size * 2
        return tuple(_Tensor(a, self.device) for a in np.split(self.array, 2, dim))

    def permute(self, *dims):
        return _Tensor(self.array.transpose(dims), self.device)

    cpu = item = numpy = tolist = to = __int__ = __bool__ = _forbidden


class _Torch:
    int32 = np.int32
    uint8 = float8_e4m3fn = np.uint8
    float32 = np.float32
    # A two-byte dtype double; these tests do not evaluate BF16 arithmetic.
    bfloat16 = np.float16
    cuda = NS(current_stream=lambda: NS(cuda_stream=_STREAM))

    def __init__(self):
        self.allocations = []

    def _allocate(self, shape, dtype, device, zero):
        array = (np.zeros if zero else np.empty)(shape, dtype=dtype)
        tensor = _Tensor(array, device)
        self.allocations.append(tensor)
        return tensor

    def zeros(self, shape, *, dtype, device):
        return self._allocate(shape, dtype, device, True)

    def empty(self, shape, *, dtype, device):
        return self._allocate(shape, dtype, device, False)

    def zeros_like(self, tensor):
        return self.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device)

    def empty_like(self, tensor):
        return self.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)

    def sub(self, left, right, *, out):
        np.subtract(left.array, right.array, out=out.array)
        return out


@dataclass
class _BaseMetadata:
    seq_lens: object
    max_seq_len: int
    slot_mapping: object
    num_actual_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    prefill: object
    decode: object
    page16_slot_mapping: object = None


class _BaseBuilder:
    @classmethod
    def supports_varlen_decode(cls):
        return True

    def __init__(self, spec, layer_names, config, device):
        self.varlen_decode = type(self).supports_varlen_decode()
        assert self.varlen_decode is False
        self.num_index_heads = (
            config.model_config.hf_text_config.index_n_heads
            // config.parallel_config.tensor_parallel_size
        )

    build = _forbidden


class _CGSupport(Enum):
    UNIFORM_BATCH = "uniform"


class _CommonMetadata(NS):
    @property
    def query_start_loc_cpu(self):
        return _forbidden()

    @property
    def seq_lens_cpu(self):
        return _forbidden()

    @property
    def positions(self):
        return _forbidden()


class _Ops:
    def __init__(self):
        self.plans = []
        self.attention = []

    def fmha_sail_plan(self, qo, kv, heads, **kwargs):
        workspace = kwargs["given_workspace"]
        # Model the SDK carving plan data out of its supplied workspace.
        # A shared/global workspace would corrupt the other builder's plan.
        offsets = np.r_[0, np.cumsum((kv.array + 127) // 128)]
        if kwargs["kv_block_num"] > 0:
            values = np.full(kwargs["max_total_q"] + 1, offsets[-1], np.int32)
            values[: qo.array.sum()] = np.repeat(offsets[:-1], qo.array)
        else:
            values = offsets
        page_indptr = workspace[: len(values) * 4].view(np.int32)
        page_indptr.array[:] = values
        plan = (
            False,
            0,
            qo.numel(),
            {"workspace": workspace, "kv_page_indptr": page_indptr},
            None,
        )
        self.plans.append((qo, kv, heads, kwargs, plan))
        return plan

    def fmha_sail(self, *args, **kwargs):
        self.attention.append((args, kwargs))
        if "out" in kwargs:
            kwargs["out"].fill_(7)

    sparse_topk_select = _forbidden


def _load_classes(filename, names, namespace):
    path = _SOURCE / filename
    nodes = [definition(path, name) for name in names]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


@pytest.fixture
def runtime(monkeypatch):
    torch, ops, context = _Torch(), _Ops(), NS(attn_metadata=None)
    allocated, prepared, selected, forced, clamped = [], [], [], [], []
    workspace_sizes = {}

    def allocate_graph_workspace(rows, heads, **kwargs):
        allocated.append((rows, heads, kwargs))
        query_len = kwargs["max_qo_len"]
        return torch.zeros(
            workspace_sizes.get(query_len, 256 + query_len),
            dtype=torch.uint8,
            device=_DEVICE,
        )

    def prepare_decode_metadata(
        qo_off, kv, table, page_indptr, indices, pages, *, sparse, max_query_len
    ):
        assert page_indptr is ops.plans[-1][-1][3]["kv_page_indptr"]
        assert sparse == (ops.plans[-1][3]["kv_block_num"] > 0)
        assert max_query_len == ops.plans[-1][3]["max_qo_len_override"]
        prepared.append((qo_off, kv, table, page_indptr, indices, pages))
        if pages is not None:
            pages.fill_(0)
        for row, kv_len in enumerate(kv.array):
            begin, end = qo_off.array[row : row + 2]
            if begin == end:
                continue
            start = page_indptr.array[begin if sparse else row]
            count = (kv_len + 127) // 128
            indices.array[start : start + count] = table.array[row, :count]
            if pages is not None:
                pages.array[begin:end] = (
                    np.arange(kv_len - (end - begin), kv_len) // 128 + 1
                )

    def native_select(score, output, workspace, topk, max_k_tiles, init, local, stream):
        assert len(forced) == len(selected) + 1
        assert forced[-1][0] is score
        assert output.shape == (score.shape[2], score.shape[0], 16)
        assert type(max_k_tiles) is int and max_k_tiles == score.shape[1]
        assert score.array.flags.c_contiguous
        assert score.array.strides == (
            max_k_tiles * score.shape[2] * score.element_size(),
            score.shape[2] * score.element_size(),
            score.element_size(),
        )
        assert workspace.dtype == score.dtype
        assert workspace.numel() >= score.numel()
        selected.append(
            (score, output, workspace, topk, max_k_tiles, init, local, stream)
        )
        output.fill_(0)

    def force_init_local_scores(*args):
        forced.append(args)

    def clamp_topk_to_causal(output, pages):
        assert len(selected) == len(clamped) + 1
        assert selected[-1][1] is output
        clamped.append((output, pages))

    api = ModuleType("msa_for_sail.api")
    api.allocate_graph_workspace = allocate_graph_workspace
    api.get_sparse_topk_module = lambda: NS(sparse_topk_select=native_select)
    api.sparse_topk_select = _forbidden
    msa = ModuleType("msa_for_sail")
    msa.__path__ = []
    msa.api = api
    adapter = ModuleType("vllm_sail.models.minimax_m3_msa.adapter")
    adapter.require_sail_msa_ops = lambda: ops
    kernels = ModuleType("vllm_sail.models.minimax_m3_msa.kernels")

    def stage_decode_inputs(metadata, state):
        offsets = metadata.query_start_loc.array[: state.rows + 1]
        lengths = metadata.seq_lens.array[: state.rows]
        state.qo_offsets.array[:] = offsets
        state.qo_lens.array[:] = np.diff(offsets)
        state.kv_lens.array[:] = lengths
        for row, (query, kv) in enumerate(zip(np.diff(offsets), lengths, strict=False)):
            if query:
                cols = min(
                    (kv + 127) // 128,
                    state.table.shape[1],
                    metadata.block_table_tensor.shape[1],
                )
                state.table.array[row, :cols] = metadata.block_table_tensor.array[
                    row, :cols
                ]

    kernels.stage_decode_inputs = stage_decode_inputs
    kernels.prepare_decode_metadata = prepare_decode_metadata
    kernels.force_init_local_scores = force_init_local_scores
    kernels.clamp_sorted_topk_to_causal = clamp_topk_to_causal
    for module in (msa, api, adapter, kernels):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for dependency in ("torch", "vllm", "triton"):
        monkeypatch.setitem(sys.modules, dependency, None)

    selection = NS(
        enable=True, score_dtype=np.float16, indexer_fp8=False, attend_fp8=False
    )
    namespace = {
        "__name__": __name__,
        "dataclass": dataclass,
        "ClassVar": ClassVar,
        "contextmanager": contextmanager,
        "GRAPH_CAPACITY": ContextVar("sail_msa_graph_capacity", default=None),
        "torch": torch,
        "PAGE_SIZE": 128,
        "AttentionCGSupport": _CGSupport,
        "MiniMaxM3IndexerMetadata": _BaseMetadata,
        "MiniMaxM3SparseMetadata": _BaseMetadata,
        "MiniMaxM3IndexerTritonMetadataBuilder": _BaseBuilder,
        "MiniMaxM3SparseMetadataBuilder": _BaseBuilder,
        "MiniMaxM3IndexerImpl": object,
        "MiniMaxM3SparseImpl": object,
        "MiniMaxM3IndexerSailMSABackend": object,
        "decide_from_config": lambda *args, **kwargs: selection,
        "require_sail_msa_ops": lambda: ops,
        "get_forward_context": lambda: context,
        "force_init_local_scores": force_init_local_scores,
        "clamp_topk_to_causal": clamp_topk_to_causal,
    }
    _load_classes(
        "common.py",
        [
            "graph_capacity",
            "select_graph_capacity",
            "PlanWorkspacePool",
            "DecodeGraphBuffers",
            "DecodeGraphState",
        ],
        namespace,
    )
    for filename, prefix in (
        ("indexer.py", "MiniMaxM3Indexer"),
        ("attention.py", "MiniMaxM3Sparse"),
    ):
        _load_classes(
            filename,
            [
                prefix + "SailMSAMetadata",
                prefix + "SailMSAMetadataBuilder",
                prefix + "SailMSAImpl",
            ],
            namespace,
        )
    return NS(
        torch=torch,
        ops=ops,
        context=context,
        allocated=allocated,
        workspace_sizes=workspace_sizes,
        prepared=prepared,
        selected=selected,
        forced=forced,
        clamped=clamped,
        classes=NS(**namespace),
        config=_config(),
        selection=selection,
    )


def _config(spec_tokens=7, capture=40):
    return NS(
        scheduler_config=NS(max_num_batched_tokens=32, max_num_seqs=4),
        compilation_config=NS(max_cudagraph_capture_size=capture),
        model_config=NS(
            max_model_len=129 * 128 + 1,
            hf_text_config=NS(
                num_attention_heads=8, index_n_heads=4, index_topk_blocks=16
            ),
        ),
        parallel_config=NS(tensor_parallel_size=2),
        speculative_config=(
            None if spec_tokens is None else NS(num_speculative_tokens=spec_tokens)
        ),
    )


def _builder(runtime, kind, layers=None):
    prefix = "MiniMaxM3Indexer" if kind == "indexer" else "MiniMaxM3Sparse"
    layers = layers or ["model.layers.1." + kind, "model.layers.11." + kind]
    cls = getattr(runtime.classes, prefix + "SailMSAMetadataBuilder")
    spec = NS(dtype=np.float32, num_kv_heads=1)
    return cls(spec, layers, runtime.config, _DEVICE)


def _metadata(qo, kv, *, tokens=None, query_len=None, epoch=0, cols=5):
    rows = len(qo)
    tokens = sum(qo) if tokens is None else tokens
    return _CommonMetadata(
        num_reqs=rows,
        num_actual_tokens=tokens,
        max_query_len=max(qo) if query_len is None else query_len,
        query_start_loc=_Tensor(np.array([0, *np.cumsum(qo), 999, 999], np.int32)),
        seq_lens=_Tensor(np.array([*kv, 999], np.int32)),
        max_seq_len=max(kv),
        block_table_tensor=_Tensor(
            np.arange(epoch, epoch + (rows + 1) * cols, dtype=np.int32).reshape(
                rows + 1, cols
            )
        ),
        slot_mapping=_Tensor(np.arange(tokens + 2, dtype=np.int32)),
    )


def _anchors(buffers):
    return {
        name: (getattr(buffers, name), getattr(buffers, name).data_ptr())
        for name in _STORAGE
        if getattr(buffers, name) is not None
    }


def _assert_anchors(buffers, anchors):
    for name, (tensor, pointer) in anchors.items():
        assert getattr(buffers, name) is tensor
        assert getattr(buffers, name).data_ptr() == pointer


def _assert_plan_constants(runtime, state):
    qo, kv, heads, kw, plan = runtime.ops.plans[-1]
    assert qo is state.qo_lens and kv is state.kv_lens
    assert heads == state.buffers.num_heads
    assert state.max_kv_len == min(
        runtime.config.model_config.max_model_len, state.max_k_tiles * 128
    )
    assert plan is state.plan
    assert kw == {
        "num_kv_heads": state.buffers.num_kv_heads,
        "page_size": 128,
        "kv_block_num": state.buffers.kv_block_num,
        "output_maxscore": state.score is not None,
        "causal": True,
        "use_fp8_kvcache": state.buffers.use_fp8,
        "num_kv_splits": 1,
        "sparse_kernel_mode": "decode",
        "given_workspace": state.buffers.workspace,
        "graph_safe": True,
        "max_total_q": state.tokens,
        "max_qo_len_override": state.query_len,
        "qo_len_uniform_override": False,
        "max_kv_len_override": state.max_kv_len,
        "device": 3,
    }


@pytest.mark.parametrize("kind", ["indexer", "attend"])
def test_workspace_capacity_covers_smaller_query_bucket(runtime, kind):
    runtime.config = _config(spec_tokens=1)
    runtime.workspace_sizes.update({1: 1024, 2: 512})
    buffers = _builder(runtime, kind)._graphs
    assert buffers.workspace.numel() == 1024
    assert [kwargs["max_qo_len"] for _, _, kwargs in runtime.allocated] == [1, 2]
    pointers = _anchors(buffers)
    for query_len in (1, 2, 1):
        buffers.get(_metadata([query_len] * 2, [260, 133])).prepare()
        _assert_anchors(buffers, pointers)


def test_graph_buckets_share_fixed_bases_without_growing_allocations(runtime):
    buffers = _builder(runtime, "indexer")._graphs
    anchors = _anchors(buffers)
    allocations = len(runtime.torch.allocations)
    assert (buffers.max_reqs, buffers.max_tokens, buffers.max_query_len) == (40, 40, 8)
    assert (buffers.max_pages, buffers.max_k_tiles) == (130, 256)
    assert buffers.indices.numel() == 40 * 130
    assert buffers.score.numel() == 2 * 256 * 40
    assert [kwargs["max_qo_len"] for _, _, kwargs in runtime.allocated] == list(
        range(1, 9)
    )
    for rows, heads, kwargs in runtime.allocated:
        assert (rows, heads) == (40, 2)
        assert kwargs == dict(
            num_kv_heads=1,
            max_qo_len=kwargs["max_qo_len"],
            page_size=128,
            kv_block_num=0,
            num_kv_splits=1,
            output_maxscore=True,
            use_fp8_kvcache=False,
            device=3,
        )
    assert buffers.workspace.numel() == 264

    buckets = [(1, 1, 1), (3, 3, 1), (2, 16, 8), (3, 24, 8), (3, 24, 4)]
    states = []
    for rows, tokens, query_len in buckets:
        metadata = _metadata([query_len] * rows, [260] * rows, tokens=tokens)
        state = buffers.get(metadata)
        states.append(state)
        assert (state.rows, state.tokens, state.query_len) == (rows, tokens, query_len)
        for name in (
            "qo_lens",
            "kv_lens",
            "qo_offsets",
            "table",
            "indices",
            "pages",
            "score",
        ):
            view, base = getattr(state, name), getattr(buffers, name)
            assert view.data_ptr() == base.data_ptr()
            assert np.shares_memory(view.array, base.array)
        assert state.score.shape == (2, 256, tokens)
        assert state.table.shape == (rows, 130)
        assert state.indices.shape == (rows * 130,)
        _assert_anchors(buffers, anchors)
        _assert_plan_constants(runtime, state)
        plans = len(runtime.ops.plans)
        assert buffers.get(metadata) is state
        assert len(runtime.ops.plans) == plans
    assert len({id(state) for state in states}) == len(buckets)
    assert set(buffers.states) == {(*bucket, buffers.max_k_tiles) for bucket in buckets}
    assert len(runtime.allocated) == 8
    assert len(runtime.torch.allocations) == allocations


@pytest.mark.parametrize(
    "max_seq_len,max_tiles,expected",
    [
        (0, 256, 128),
        (16383, 256, 128),
        (128 * 128, 256, 128),
        (128 * 128 + 1, 256, 256),
        (1048576, 8192, 8192),
        (128 * 128, 8192, 128),
        (384, 128, 128),
        (384, 64, 64),
        (16385, 128, 128),
    ],
)
def test_graph_capacity_selects_safe_k128_boundary_and_full_fallback(
    runtime, max_seq_len, max_tiles, expected
):
    assert runtime.classes.select_graph_capacity(max_seq_len, max_tiles) == expected


def test_graph_capacity_scope_restores_nested_exception_and_context(runtime):
    capacity, scope = runtime.classes.GRAPH_CAPACITY, runtime.classes.graph_capacity
    assert isinstance(capacity, ContextVar)
    assert capacity.get() is None
    with scope(128):
        assert capacity.get() == 128
        with pytest.raises(RuntimeError, match="abort capture"):
            with scope(256):
                assert capacity.get() == 256
                raise RuntimeError("abort capture")
        assert capacity.get() == 128
        isolated = copy_context()
        isolated.run(capacity.set, 256)
        assert isolated.run(capacity.get) == 256
        assert capacity.get() == 128
    assert capacity.get() is None
    with scope(None):
        assert capacity.get() is None


@pytest.mark.parametrize("kind", ["indexer", "attend"])
@pytest.mark.parametrize("query_len", [1, 8])
def test_same_shape_capacity_buckets_reuse_bases_without_allocating(
    runtime, kind, query_len
):
    builder = _builder(runtime, kind)
    buffers = builder._graphs
    anchors = _anchors(buffers)
    allocations = len(runtime.torch.allocations)
    workspaces = len(runtime.allocated)
    shape = (2, 2 * query_len, query_len)
    default = buffers.get(_metadata([query_len, query_len], [260, 133]))
    assert default.max_k_tiles == buffers.max_k_tiles == 256
    states = {256: default}
    for step, kv_len in enumerate((16383, 16384, 16385, buffers.max_kv_len, 260)):
        metadata = _metadata(
            [query_len, 0],
            [kv_len, 0],
            tokens=shape[1],
            cols=buffers.max_pages,
            epoch=step * 1000,
        )
        tiles = runtime.classes.select_graph_capacity(
            metadata.max_seq_len, buffers.max_k_tiles
        )
        assert tiles == (128 if kv_len <= 16384 else 256)
        buffers.table.fill_(-17)
        with runtime.classes.graph_capacity(tiles):
            md = builder.build_for_cudagraph_capture(metadata)
            state = md.sail_graph_state
            states.setdefault(tiles, state)
            assert state is states[tiles]
            assert buffers.get(metadata) is state
        assert runtime.classes.GRAPH_CAPACITY.get() is None
        assert (state.rows, state.tokens, state.query_len) == shape
        assert state.max_k_tiles == tiles
        assert state.max_kv_len == min(buffers.max_kv_len, tiles * 128)
        cols = min(tiles, buffers.max_pages)
        assert state.table.shape == (state.rows, cols)
        active = (kv_len + 127) // 128
        np.testing.assert_array_equal(
            state.table.array[0, :active], metadata.block_table_tensor.array[0, :active]
        )
        assert np.all(state.table.array[0, active:] == -17)
        assert np.all(state.table.array[1] == -17)
        assert np.all(buffers.table.array[: state.rows, cols:] == -17)
        assert state.prepared is False
        if buffers.score is not None:
            buffers.score.fill_(19)
        state.prepare()
        _assert_plan_constants(runtime, state)
        count = (kv_len + 127) // 128
        np.testing.assert_array_equal(
            state.indices.array[:count], metadata.block_table_tensor.array[0, :count]
        )
        if kind == "indexer":
            assert md.sail_max_k_tiles == tiles
            assert md.sail_max_score is state.score
            assert state.score.shape == (buffers.num_heads, tiles, shape[1])
            assert state.score.array.flags.c_contiguous
            assert state.score.data_ptr() == buffers.score.data_ptr()
            assert np.isneginf(state.score.array).all()
            assert np.all(buffers.score.array[state.score.numel() :] == 19)
            expected_pages = [
                position // 128 + 1 for position in range(kv_len - query_len, kv_len)
            ] + [0] * query_len
            np.testing.assert_array_equal(state.pages.array, expected_pages)
            output = _Tensor(
                np.full((state.tokens, buffers.num_heads, 16), -7, np.int32)
            )
            state.select_topk(output, 16, 1, 4)
            assert runtime.selected[-1][4] == tiles == state.score.shape[1]
            assert runtime.selected[-1][2] is buffers.topk_workspace
        else:
            assert state.score is state.pages is None
        for name in ("qo_lens", "kv_lens", "qo_offsets", "table", "indices"):
            assert np.shares_memory(
                getattr(state, name).array, getattr(buffers, name).array
            )
        _assert_anchors(buffers, anchors)
        assert len(runtime.torch.allocations) == allocations
        assert len(runtime.allocated) == workspaces
    assert states[128] is not states[256]
    assert states[128].plan is not states[256].plan
    assert set(buffers.states) == {(*shape, 128), (*shape, 256)}
    # Unscoped calls stay full, even for short KV, and reuse the cached state.
    assert buffers.get(_metadata([query_len, query_len], [260, 133])) is default
    assert len(runtime.torch.allocations) == allocations


@pytest.mark.parametrize("kind", ["indexer", "attend"])
def test_capacity_is_clamped_to_model_length_for_single_bucket(runtime, kind):
    runtime.config.model_config.max_model_len = 384
    buffers = _builder(runtime, kind)._graphs
    metadata = _metadata([1], [384])
    default = buffers.get(metadata)
    with runtime.classes.graph_capacity(
        runtime.classes.select_graph_capacity(metadata.max_seq_len, buffers.max_k_tiles)
    ):
        assert buffers.get(metadata) is default
    assert (default.max_k_tiles, default.max_kv_len) == (128, 384)
    assert set(buffers.states) == {(1, 1, 1, 128)}
    _assert_plan_constants(runtime, default)


@pytest.mark.parametrize("tiles", [-128, 257])
def test_invalid_graph_capacity_rejects_before_planning_or_allocating(runtime, tiles):
    buffers = _builder(runtime, "indexer")._graphs
    allocations = len(runtime.torch.allocations)
    with runtime.classes.graph_capacity(tiles), pytest.raises(AssertionError):
        buffers.get(_metadata([1], [260]))
    assert buffers.states == {} and runtime.ops.plans == []
    assert len(runtime.torch.allocations) == allocations
    assert runtime.classes.GRAPH_CAPACITY.get() is None


@pytest.mark.parametrize("kind", ["indexer", "attend"])
def test_switching_batch_and_query_geometry_regenerates_shared_layout(runtime, kind):
    buffers = _builder(runtime, kind)._graphs
    anchors = _anchors(buffers)
    a = buffers.get(_metadata([1, 1, 0], [128, 257, 0], tokens=3, epoch=10))
    b = buffers.get(_metadata([8, 8], [133, 260], epoch=50))
    np.testing.assert_array_equal(b.indices.array[:5], [50, 51, 55, 56, 57])
    if kind == "indexer":
        np.testing.assert_array_equal(
            b.pages.array, [1] * 3 + [2] * 5 + [2] * 4 + [3] * 4
        )
        previous_layout = a.pages.array.copy()
    else:
        assert a.pages is b.pages is None
    plans = len(runtime.ops.plans)
    assert buffers.get(_metadata([1, 0, 1], [257, 0, 128], tokens=3, epoch=90)) is a
    assert len(runtime.ops.plans) == plans  # input copy only for a cached bucket
    np.testing.assert_array_equal(a.qo_lens.array, [1, 0, 1])
    np.testing.assert_array_equal(a.kv_lens.array, [257, 0, 128])
    np.testing.assert_array_equal(a.qo_offsets.array, [0, 1, 1, 2])
    if kind == "indexer":
        np.testing.assert_array_equal(a.pages.array, previous_layout)
    a.prepare()
    np.testing.assert_array_equal(
        a.plan[3]["kv_page_indptr"].array,
        [0, 3, 3, 4] if kind == "indexer" else [0, 3, 4, 4],
    )
    np.testing.assert_array_equal(a.indices.array[:4], [90, 91, 92, 100])
    if kind == "indexer":
        np.testing.assert_array_equal(a.pages.array, [3, 1, 0])
    _assert_plan_constants(runtime, a)

    assert buffers.get(_metadata([8, 0], [128, 0], tokens=16, epoch=150)) is b
    b.prepare()
    np.testing.assert_array_equal(b.qo_offsets.array, [0, 8, 8])
    np.testing.assert_array_equal(
        b.plan[3]["kv_page_indptr"].array,
        [0, 1, 1] if kind == "indexer" else [0] * 8 + [1] * 9,
    )
    np.testing.assert_array_equal(b.indices.array[:1], [150])
    if kind == "indexer":
        np.testing.assert_array_equal(b.pages.array, [1] * 8 + [0] * 8)
    _assert_plan_constants(runtime, b)
    _assert_anchors(buffers, anchors)


@pytest.mark.parametrize("fp8", [False, True])
def test_indexer_and_attend_builders_own_independent_plan_storage(runtime, fp8):
    runtime.selection.indexer_fp8 = runtime.selection.attend_fp8 = fp8
    indexer, attend = _builder(runtime, "indexer"), _builder(runtime, "attend")
    left, right = indexer._graphs, attend._graphs
    assert indexer._plans is not attend._plans
    for name in _STORAGE:
        a, b = getattr(left, name), getattr(right, name)
        if a is not None and b is not None:
            assert a.data_ptr() != b.data_ptr()
            assert not np.shares_memory(a.array, b.array)
    assert left.pages is not None and left.score is not None
    assert right.pages is None and right.score is None
    assert not hasattr(left, "page_offsets") and not hasattr(right, "page_offsets")
    md = _metadata([8, 8], [133, 260])
    index_state = indexer.build_for_cudagraph_capture(md).sail_graph_state
    before = left.workspace.array.copy()
    attend_state = attend.build_for_cudagraph_capture(md).sail_graph_state
    attend_state.kv_lens.array[:] = [128, 129]
    attend_state.prepare()
    np.testing.assert_array_equal(left.workspace.array, before)
    assert index_state.plan[3]["workspace"] is left.workspace
    assert attend_state.plan[3]["workspace"] is right.workspace
    assert left.kv_block_num == 0 and right.kv_block_num == 16
    assert left.use_fp8 == right.use_fp8 == fp8
    assert len(runtime.allocated) == 16
    _assert_plan_constants(runtime, attend_state)


@pytest.mark.parametrize("score_dtype", [np.float32, np.float16])
def test_prepare_clears_all_score_padding_on_every_step(runtime, score_dtype):
    runtime.selection.score_dtype = score_dtype
    buffers = _builder(runtime, "indexer")._graphs
    large = buffers.get(_metadata([8, 8], [260, 133]))
    small = buffers.get(_metadata([1, 0, 1], [257, 0, 128], tokens=3))
    for state in (large, small, large, small):
        buffers.score.fill_(19)
        state.prepare()
        assert np.isneginf(state.score.array).all()
        # Padded tile lanes and tokens are part of the reset, not just valid KV.
        assert np.isneginf(state.score.array[:, 3:, :]).all()
        active = state.score.numel()
        assert np.all(buffers.score.array[active:] == 19)
        assert state.score.dtype == score_dtype


@pytest.mark.parametrize("score_dtype", [np.float32, np.float16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 1), (1, 4)])
def test_topk_uses_native_fixed_workspace_with_per_token_forcing_and_clamp(
    runtime, score_dtype, init_blocks, local_blocks
):
    runtime.selection.score_dtype = score_dtype
    buffers = _builder(runtime, "indexer")._graphs
    workspace = buffers.topk_workspace
    assert workspace.dtype == score_dtype
    assert workspace.shape == buffers.score.shape
    assert workspace.data_ptr() != buffers.score.data_ptr()
    assert not np.shares_memory(workspace.array, buffers.score.array)
    anchors = _anchors(buffers)
    allocations = len(runtime.torch.allocations)
    for step, (query_len, tiles) in enumerate(
        ((1, 128), (8, 256), (1, 256), (8, 128), (1, 128)), start=1
    ):
        with runtime.classes.graph_capacity(tiles):
            state = buffers.get(
                _metadata(
                    [query_len, 0, query_len], [133, 0, 260], tokens=3 * query_len
                )
            )
        state.prepare()
        expected_pages = (
            [2, 3, 0]
            if query_len == 1
            else [1] * 3 + [2] * 5 + [2] * 4 + [3] * 4 + [0] * 8
        )
        np.testing.assert_array_equal(state.pages.array, expected_pages)
        score_before = state.score.array.copy()
        output = _Tensor(np.full((state.tokens, buffers.num_heads, 16), -7, np.int32))
        state.select_topk(output, 16, init_blocks, local_blocks)
        args = runtime.selected[-1]
        assert len(args) == 8
        assert args == (
            state.score,
            output,
            workspace,
            16,
            state.max_k_tiles,
            0,
            0,
            _STREAM,
        )
        assert type(args[4]) is int and args[4] == state.score.shape[1] == tiles
        assert runtime.forced[-1] == (
            state.score,
            state.pages,
            init_blocks,
            local_blocks,
        )
        assert runtime.clamped[-1] == (output, state.pages)
        assert state.pages.data_ptr() == buffers.pages.data_ptr()
        np.testing.assert_array_equal(runtime.forced[-1][1].array, expected_pages)
        np.testing.assert_array_equal(runtime.clamped[-1][1].array, expected_pages)
        np.testing.assert_array_equal(state.score.array, score_before)
        assert np.all(output.array == 0)
        assert (
            len(runtime.selected) == len(runtime.forced) == len(runtime.clamped) == step
        )
        _assert_anchors(buffers, anchors)
        assert len(runtime.torch.allocations) == allocations
    assert buffers.topk_workspace is workspace


@pytest.mark.parametrize("topk", [0, 15, 17, 32])
def test_decode_topk_rejects_non_16_before_kernel_dispatch(runtime, topk):
    buffers = _builder(runtime, "indexer")._graphs
    state = buffers.get(_metadata([1], [260]))
    output = _Tensor(np.full((state.tokens, buffers.num_heads, topk), -7, np.int32))
    anchors = _anchors(buffers)
    allocations = len(runtime.torch.allocations)
    with pytest.raises(AssertionError):
        state.select_topk(output, topk, 1, 4)
    assert runtime.selected == runtime.forced == runtime.clamped == []
    assert len(runtime.torch.allocations) == allocations
    _assert_anchors(buffers, anchors)


@pytest.mark.parametrize("kind", ["indexer", "attend"])
@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("capture", [False, True], ids=["build", "capture"])
@pytest.mark.parametrize("tiles", [128, 256], ids=["short", "full"])
def test_decode_metadata_build_is_gpu_only_and_bypasses_super(
    runtime, kind, query_len, capture, tiles
):
    builder = _builder(runtime, kind)
    builder._plans.get = _forbidden
    assert builder._cudagraph_support is _CGSupport.UNIFORM_BATCH
    assert builder.supports_draft_decode_metadata_update is False
    assert type(builder).supports_varlen_decode() is False
    assert builder.supports_varlen_decode() is False
    assert builder.varlen_decode is False
    metadata = _metadata([query_len, 0, query_len], [133, 0, 260], tokens=3 * query_len)
    allocations = len(runtime.torch.allocations)
    with runtime.classes.graph_capacity(tiles):
        if capture:
            md = builder.build_for_cudagraph_capture(metadata)
        else:
            md = builder.build(17, metadata, fast_build=True)
    state = md.sail_graph_state
    assert state.max_k_tiles == tiles
    assert md.seq_lens is metadata.seq_lens
    assert md.slot_mapping is metadata.slot_mapping
    assert md.max_seq_len == metadata.max_seq_len
    assert md.sail_plan is state.plan
    assert md.sail_kv_indices is state.indices
    np.testing.assert_array_equal(
        state.qo_offsets.array, metadata.query_start_loc.array[: metadata.num_reqs + 1]
    )
    assert not np.shares_memory(state.qo_offsets.array, metadata.query_start_loc.array)
    assert state.prepared is False
    assert (md.num_actual_tokens, md.num_decodes, md.num_decode_tokens) == (
        3 * query_len,
        3,
        3 * query_len,
    )
    assert md.num_prefills == md.num_prefill_tokens == 0
    assert md.prefill is None and md.decode is None
    if kind == "indexer":
        assert md.sail_max_score is state.score
        assert md.sail_num_valid_pages is state.pages
        assert md.sail_max_k_tiles == state.max_k_tiles == md.sail_max_score.shape[1]
    else:
        assert md.page16_slot_mapping is None
    assert len(runtime.torch.allocations) == allocations
    _assert_plan_constants(runtime, state)


@pytest.mark.parametrize("kind", ["indexer", "attend"])
def test_non_speculative_capture_reserves_query_len_one_and_rejects_longer(
    runtime, kind
):
    runtime.config = _config(spec_tokens=None, capture=None)
    builder = _builder(runtime, kind)
    assert (
        builder._graphs.max_query_len,
        builder._graphs.max_reqs,
        builder._graphs.max_tokens,
    ) == (1, 4, 32)
    assert builder.build_for_cudagraph_capture(_metadata([1], [128])).num_decodes == 1
    with pytest.raises(AssertionError):
        builder.build_for_cudagraph_capture(_metadata([8], [128]))


@pytest.mark.parametrize("kind", ["indexer", "attend"])
@pytest.mark.parametrize("score_dtype", [np.float32, np.float16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize(
    "execution",
    [[0, 1, 2], [2, 0, 1], [1, 2]],
    ids=["ordered", "unordered", "draft-subset"],
)
def test_warmup_and_fresh_capture_prepare_at_first_executed_layer(
    runtime, kind, score_dtype, query_len, execution
):
    runtime.selection.score_dtype = score_dtype
    first = "model.layers.1." + kind
    layers = [first, first + ".extra", "model.layers.11." + kind]
    builder = _builder(runtime, kind, layers)
    heads = builder.num_index_heads if kind == "indexer" else builder.num_q_heads
    prefix = "MiniMaxM3Indexer" if kind == "indexer" else "MiniMaxM3Sparse"
    impl_cls = getattr(runtime.classes, prefix + "SailMSAImpl")
    topk_heads = heads if kind == "indexer" else builder._graphs.num_kv_heads
    topk = _Tensor(np.full((32, topk_heads, 16), -1, np.int32))
    query = _Tensor(np.zeros((2 * query_len + 2, heads, 2), np.float32))
    output = _Tensor(np.full(query.shape, -9, np.float32))
    kv = _Tensor(
        np.zeros((4, 128, 2) if kind == "indexer" else (4, 1, 128, 4), np.float32)
    )
    impls = []
    for name in layers:
        impl = impl_cls.__new__(impl_cls)
        impl._ops, impl.scale, impl.topk_blocks = runtime.ops, 0.125, 16
        impl.num_index_heads, impl.index_head_dim = heads, 2
        impl.num_heads, impl.head_size, impl.use_fp8_kv = heads, 2, False
        impl.init_blocks, impl.local_blocks = 1, 4
        impl.topk_indices_buffer = topk
        impl.index_cache = NS(prefix=name, kv_cache=kv, dtype=np.float32)
        impls.append(impl)

    anchors = _anchors(builder._graphs)
    allocations = len(runtime.torch.allocations)
    for phase, epoch, lengths in (
        ("warmup", 10, [133, 260]),
        ("capture", 10, [133, 260]),
        ("runtime", 50, [128, 257]),
    ):
        md = builder.build_for_cudagraph_capture(
            _metadata([query_len] * 2, lengths, epoch=epoch)
        )
        runtime.context.attn_metadata = dict.fromkeys(layers, md)
        state = md.sail_graph_state
        stale_plan = md.sail_plan
        plans, prepared = len(runtime.ops.plans), len(runtime.prepared)
        if state.score is not None:
            state.score.fill_(19)
        assert state.prepared is False
        passes = 3 if phase == "warmup" else 1
        selections = len(runtime.selected)
        for step, index in enumerate(execution * passes, start=1):
            name, impl = layers[index], impls[index]
            if kind == "indexer":
                assert impl.forward(query) == (None, None)
            else:
                layer = NS(layer_name=name, topk_indices_buffer=topk)
                assert impl.forward(layer, query, kv, output) is output
            assert len(runtime.ops.plans) == plans + 1
            assert len(runtime.prepared) == prepared + 1
            assert state.prepared is True
            args, kwargs = runtime.ops.attention[-1]
            assert args[3] is state.plan and args[3] is not stale_plan
            assert kwargs["kv_indices"] is state.indices
            if kind == "indexer":
                assert kwargs["max_score"] is state.score
                assert np.isneginf(state.score.array).all()
                selected = runtime.selected[-1]
                assert len(selected) == 8
                assert selected[0] is state.score
                assert selected[1].shape == (state.tokens, topk_heads, 16)
                assert selected[1].data_ptr() == topk.data_ptr()
                assert np.shares_memory(selected[1].array, topk.array)
                assert selected[2] is builder._graphs.topk_workspace
                assert selected[2].dtype == score_dtype
                assert selected[3:] == (16, state.max_k_tiles, 0, 0, _STREAM)
                assert runtime.forced[-1] == (
                    state.score,
                    state.pages,
                    impl.init_blocks,
                    impl.local_blocks,
                )
                assert runtime.clamped[-1] == (selected[1], state.pages)
                expected_pages = [
                    position // 128 + 1
                    for length in lengths
                    for position in range(length - query_len, length)
                ]
                np.testing.assert_array_equal(
                    runtime.forced[-1][1].array, expected_pages
                )
                np.testing.assert_array_equal(
                    runtime.clamped[-1][1].array, expected_pages
                )
                assert np.all(topk.array[: 2 * query_len] == 0)
                assert np.all(topk.array[2 * query_len :] == -1)
                assert (
                    len(runtime.selected)
                    == len(runtime.forced)
                    == len(runtime.clamped)
                    == selections + step
                )
            else:
                assert kwargs["kv_block_indexes"].data_ptr() == topk.data_ptr()
        np.testing.assert_array_equal(
            state.indices.array[: ((state.kv_lens.array + 127) // 128).sum()],
            [10, 11, 15, 16, 17] if epoch == 10 else [50, 55, 56, 57],
        )
        _assert_plan_constants(runtime, state)
        _assert_anchors(builder._graphs, anchors)
        assert len(runtime.torch.allocations) == allocations
    if kind == "indexer":
        assert len(runtime.selected) == len(runtime.forced) == len(runtime.clamped)
        assert len(runtime.selected) == len(execution) * 5
    else:
        assert runtime.selected == runtime.forced == runtime.clamped == []
        assert np.all(output.array[: 2 * query_len] == 7)
        assert np.all(output.array[2 * query_len :] == -9)


@pytest.mark.parametrize(
    "is_ppu,enabled,force_triton",
    [
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (True, True, True),
    ],
)
def test_backend_selectors_do_not_downgrade_graph_mode(is_ppu, enabled, force_triton):
    path = _SOURCE.parents[2] / "vllm_sail/patch/enhancement/models/minimax_m3_msa.py"
    config = NS(compilation_config=NS(cudagraph_mode="FULL_AND_PIECEWISE"))
    namespace = {
        "current_platform": NS(is_ppu=lambda: is_ppu),
        "envs": NS(
            VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON=force_triton,
            VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON=force_triton,
        ),
        "decide_from_current_config": lambda **kwargs: NS(
            enable=enabled, reason="test", score_dtype="bf16", attend_fp8=True
        ),
        "get_current_vllm_config": lambda: config,
        "logger": NS(info_once=lambda *args: None),
    }
    nodes = [
        definition(path, name)
        for name in ("_select_sail_indexer", "_select_sail_attend")
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    expected = is_ppu and enabled and not force_triton
    assert namespace["_select_sail_indexer"]("fp8", "upstream") is expected
    assert namespace["_select_sail_attend"](16, "fp8", "upstream") is expected
    assert config.compilation_config.cudagraph_mode == "FULL_AND_PIECEWISE"
