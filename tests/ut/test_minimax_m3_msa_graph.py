# SPDX-License-Identifier: Apache-2.0
"""CPU tests for MSA graph dispatch and per-step planning. Device tests cover replay."""

import ast
import runpy
import sys
from dataclasses import dataclass
from enum import IntEnum
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tests.support.source import PACKAGE_ROOT, definition, function

MSA = PACKAGE_ROOT / "vllm_sail/models/minimax_m3_msa"
PATCH_SOURCE = PACKAGE_ROOT / "vllm_sail/patch/enhancement/models/minimax_m3_msa.py"
GRAPH_MODULE = "vllm.v1.worker.gpu.cudagraph_utils"
DP_MODULE = "vllm.v1.worker.gpu.dp_utils"
RUNNER_MODULE = "vllm.v1.worker.gpu.model_runner"


class Mode(IntEnum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


@dataclass(frozen=True)
class Descriptor:
    cg_mode: Mode
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


@pytest.fixture
def runtime(monkeypatch):
    # Exercise the production scope and bucket selector inside the V2 patches.
    torch = NS(
        iinfo=np.iinfo,
        int32=np.int32,
        all=np.all,
        full_like=np.full_like,
        zeros=lambda *s, **kw: np.zeros(s[0] if len(s) == 1 else s, dtype=np.int32),
        zeros_like=np.zeros_like,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    common = runpy.run_path(str(MSA / "common.py"))
    namespace = {
        **common,
        "dataclass": dataclass,
        "BatchExecutionDescriptor": Descriptor,
        "CUDAGraphMode": Mode,
        "PATCH_MARKER": "marker",
        "_GRAPH": GRAPH_MODULE,
        "_DP": DP_MODULE,
        "_RUNNER": RUNNER_MODULE,
        "logger": NS(info=lambda *a: None, info_once=lambda *a: None),
        "current_platform": NS(is_ppu=lambda: True),
        "is_minimax_m3": lambda config: (
            config.model_config.hf_config.model_type.startswith("minimax_m3")
        ),
        "envs": NS(
            VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON=False,
            VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON=False,
        ),
        "decide_from_config": lambda c: NS(enable=c.enabled),
    }
    names = [
        "_select_sail_indexer",
        "_select_sail_attend",
        "MSABatchExecutionDescriptor",
        "_with_capacity",
        "_profile_buffers",
        "_capacity_limit",
        "model_graph_init",
        "capture_graphs",
        "dispatch_graph",
        "execute_model",
        "gather_batch_req_state",
        "sync_cudagraph_and_dp_padding",
    ]
    nodes = [definition(PATCH_SOURCE, n) for n in names]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(PATCH_SOURCE),
            "exec",
        ),
        namespace,
    )

    def bind(name, target, original):
        fn = namespace[name]
        fn.marker = {target: original}
        return fn

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu",
        ModuleType("vllm.v1.worker.gpu"),
    )
    monkeypatch.setitem(
        sys.modules,
        DP_MODULE,
        NS(
            should_skip_dp_coordination=lambda: False,
            get_dp_group=Mock(),
            ft_tp_barrier_required=lambda c: False,
            get_tp_group=None,
            dist=None,
            check_ubatch_thresholds=lambda *a, **kw: True,
            get_num_ubatches=lambda config: 2,
            DPSyncState=lambda **kw: NS(**kw),
        ),
    )
    return NS(
        ns=namespace,
        capacity=common["GRAPH_CAPACITY"],
        scope=common["graph_capacity"],
        bind=bind,
    )


def test_capture_and_dispatch_share_capacity_keys(runtime):
    base = Descriptor(Mode.FULL, 16, 2, 8, num_active_loras=2)
    config = NS(
        enabled=True,
        model_config=NS(max_model_len=327680, hf_config=NS(model_type="minimax_m3_vl")),
        parallel_config=NS(use_ubatching=False),
    )
    owner = NS(vllm_config=config, _capture_descs={Mode.FULL: [base]})
    init = runtime.bind(
        "model_graph_init",
        GRAPH_MODULE + ".ModelCudaGraphManager.__init__",
        lambda *a: None,
    )
    init(owner)
    keys = owner._capture_descs[Mode.FULL]
    assert [k.msa_k_tiles for k in keys] == [2560, 128]
    assert len(set(keys)) == 2
    assert all(k.num_tokens == 16 and k.uniform_token_count == 8 for k in keys)
    observed = []

    def factory(desc):
        observed.append(runtime.capacity.get())
        return lambda mode: observed.append(runtime.capacity.get())

    def original_capture(owner, create):
        for key in keys:
            create(key)(Mode.NONE)
            create(key)(Mode.FULL)

    capture = runtime.bind(
        "capture_graphs", GRAPH_MODULE + ".CudaGraphManager.capture", original_capture
    )
    capture(owner, factory)
    assert observed == [2560] * 4 + [128] * 4
    assert runtime.capacity.get() is None

    owner.graphs = dict.fromkeys(keys)
    dispatch = runtime.bind(
        "dispatch_graph", GRAPH_MODULE + ".CudaGraphManager.dispatch", lambda *a: base
    )
    for tiles in (128, 2560, 128):
        with runtime.scope(tiles):
            result = dispatch(owner)
            assert result in owner.graphs and result.msa_k_tiles == tiles
            assert result.num_active_loras == 2
    owner._sail_msa_capacity_limit = 0
    assert dispatch(owner) is base


def test_non_minimax_manager_keeps_its_original_capture_factory(runtime):
    # A different model need not have M3 shape fields, even if its indexer
    # exposes an index_topk_blocks attribute.
    owner = NS(
        vllm_config=NS(
            model_config=NS(hf_config=NS(model_type="other", index_topk_blocks=16))
        )
    )
    assert runtime.ns["_capacity_limit"](owner) == 0
    factory = object()
    capture = runtime.bind(
        "capture_graphs",
        GRAPH_MODULE + ".CudaGraphManager.capture",
        lambda manager, create: create,
    )
    assert capture(owner, factory) is factory


@pytest.mark.parametrize("limit", [2560, 128, 0])
def test_runner_uses_final_manager_capacity_after_auto_fit(runtime, limit):
    owner = NS(
        _sail_msa_capacity_limit=8192,
        cudagraph_manager=NS(_sail_msa_capacity_limit=limit),
    )
    assert runtime.ns["_capacity_limit"](owner) == limit
    observed = []

    def original(owner, *args, **kwargs):
        observed.append(runtime.capacity.get())
        return "executed"

    execute = runtime.bind(
        "execute_model", RUNNER_MODULE + ".GPUModelRunner.execute_model", original
    )
    with runtime.scope(128):
        assert execute(owner, NS(), context_len=17000) == "executed"
        assert runtime.capacity.get() == 128
    assert observed == [limit or None]
    assert runtime.capacity.get() is None


@pytest.mark.parametrize("prefix,tiles", [(0, 128), (16384, 2560)])
def test_dummy_prefix_plus_padded_query_fits_selected_graph(runtime, prefix, tiles):
    owner = NS(_sail_msa_capacity_limit=2560)
    gather = runtime.bind(
        "gather_batch_req_state",
        RUNNER_MODULE + ".GPUModelRunner.gather_batch_req_state",
        lambda *a: (None, 8),
    )

    def original(owner, scheduler, _, dummy, skip, profile, context, valid, random):
        assert dummy and context == prefix
        assert gather(owner, scheduler, dummy) == (None, 8)
        assert runtime.capacity.get() == tiles
        assert prefix + 8 <= tiles * 128

    execute = runtime.bind(
        "execute_model", RUNNER_MODULE + ".GPUModelRunner.execute_model", original
    )
    execute(owner, NS(), None, True, False, True, prefix)
    assert runtime.capacity.get() is None


def test_scheduled_drafts_are_in_cpu_capacity_bound(runtime):
    state = NS(idx_mapping_np=np.array([1, 0]), num_scheduled_tokens=np.array([8, 1]))
    owner = NS(
        _sail_msa_capacity_limit=2560,
        req_states=NS(num_computed_tokens_np=np.array([10, 16377])),
    )
    gather = runtime.bind(
        "gather_batch_req_state",
        RUNNER_MODULE + ".GPUModelRunner.gather_batch_req_state",
        lambda *a: (state, 8),
    )
    with runtime.scope(128):
        gather(owner, NS(), False)
        assert runtime.capacity.get() == 2560
        owner.req_states.num_computed_tokens_np[1] = 16376
        gather(owner, NS(), False)
        assert runtime.capacity.get() == 128
    assert runtime.capacity.get() is None


@pytest.mark.parametrize(
    "tokens, capacities, modes, dead, expected",
    [
        ([16, 0], [128, 128], [2, 2], [], 128),
        ([16, 16], [128, 2560], [2, 2], [], 2560),
        ([16, 0], [128, 2560], [2, 0], [1], 128),
        ([16, 16], [128, 2560], [2, 0], [], 2560),
        ([0, 0], [128, 128], [2, 2], [], 128),
    ],
)
def test_capacity_uses_same_dp_allreduce(
    runtime, tokens, capacities, modes, dead, expected
):
    calls = []

    def reduce(tensor):
        assert tensor.shape == (8, 2)
        calls.append(int(tensor[7, 0]))
        tensor[:] = np.array(
            [tokens, modes, [8, 8], [8, 8], [0, 0], [2, 0], [1, 1], capacities]
        )

    group = NS(cpu_all_reduce_=reduce, dead_dp_ranks=dead)
    sys.modules[DP_MODULE].get_dp_group.return_value = group
    dispatched = []

    def dispatch(*a, **kw):
        dispatched.append(runtime.capacity.get())
        return Descriptor(Mode.FULL, max(tokens), 2, 8)

    sync = runtime.bind(
        "sync_cudagraph_and_dp_padding",
        DP_MODULE + ".sync_cudagraph_and_dp_padding",
        lambda *a: pytest.fail("unexpected fallback"),
    )
    with runtime.scope(128):
        result, state = sync(
            NS(dispatch=dispatch),
            Descriptor(Mode.FULL, 16, 2, 8),
            tokens[0],
            2,
            8,
            2,
            0,
            max_query_len=8,
            parallel_config=NS(enable_fault_tolerance=bool(dead)),
        )
        assert runtime.capacity.get() == expected
    assert calls == [128]
    if not any(tokens):
        assert result.num_tokens == 0 and state is None
    elif not dead and 0 in modes:
        assert result.cg_mode == Mode.NONE and state.eager
    else:
        assert dispatched == [expected] and not state.eager


@pytest.mark.parametrize(
    "query,light,heavy", [(1, 32, 63), (8, 4, 7), (1, 33, 63), (8, 5, 7)]
)
def test_dbo_never_splits_into_padding(runtime, query, light, heavy):
    config = NS(
        enabled=True,
        model_config=NS(hf_config=NS(model_type="minimax_m3")),
        parallel_config=NS(use_ubatching=True, enable_fault_tolerance=False),
    )
    manager = NS(vllm_config=config)
    assert runtime.ns["_capacity_limit"](manager) == 0
    reqs = [light, heavy]
    tokens = [n * query for n in reqs]

    def reduce(tensor):
        assert tensor.shape == (7, 2)
        tensor[:] = [tokens, [2, 2], [query] * 2, [-1, -1], [1, 1], reqs, [0, 0]]

    def dispatch(n, t, q, *, num_ubatches=1, **kw):
        assert (n, t, q) == (heavy, heavy * query, query)
        return Descriptor(Mode.FULL, 64, 64 // q, q, num_ubatches=num_ubatches)

    manager.dispatch = dispatch
    sys.modules[DP_MODULE].get_dp_group.return_value = NS(cpu_all_reduce_=reduce)
    sync = runtime.bind(
        "sync_cudagraph_and_dp_padding",
        DP_MODULE + ".sync_cudagraph_and_dp_padding",
        None,
    )
    for rank in range(2):
        desc, state = sync(
            manager,
            Descriptor(Mode.FULL, 64, 64 // query, query),
            tokens[rank],
            reqs[rank],
            query,
            2,
            rank,
            parallel_config=config.parallel_config,
            allow_ubatching=True,
            uniform_decode=True,
        )
        assert desc.num_ubatches == (1 if tokens[0] == 32 else 2)
        assert not state.eager and state.num_tokens_across_dp.tolist() == [64, 64]


def test_mixed_dp_without_shared_graph_keeps_local_sizes(runtime):
    def reduce(tensor):
        tensor[:] = [
            [4, 64],
            [1, 2],
            [0, 8],
            [-1, -1],
            [0, 0],
            [1, 8],
            [0, 0],
            [128, 2560],
        ]

    sys.modules[DP_MODULE].get_dp_group.return_value = NS(cpu_all_reduce_=reduce)
    sync = runtime.bind(
        "sync_cudagraph_and_dp_padding",
        DP_MODULE + ".sync_cudagraph_and_dp_padding",
        None,
    )
    manager = NS(dispatch=Mock(return_value=Descriptor(Mode.NONE, 64, 8)))
    with runtime.scope(128):
        for rank, (desired, t, n, q) in enumerate(
            [
                (Descriptor(Mode.PIECEWISE, 8, None), 4, 1, None),
                (Descriptor(Mode.FULL, 64, 8, 8), 64, 8, 8),
            ]
        ):
            desc, state = sync(manager, desired, t, n, q, 2, rank)
            assert manager.dispatch.call_args.args == (8, 64, None)
            assert desc == Descriptor(Mode.NONE, t, n)
            assert state.eager and state.num_tokens_across_dp.tolist() == [4, 64]


def test_sail_selection_keeps_full_graph_mode(runtime):
    config = NS(compilation_config=NS(cudagraph_mode="FULL_AND_PIECEWISE"))
    runtime.ns.update(
        get_current_vllm_config=lambda: config,
        decide_from_current_config=lambda **kw: NS(
            enable=True, score_dtype="bf16", attend_fp8=True
        ),
    )
    assert runtime.ns["_select_sail_indexer"]("fp8", "upstream")
    assert runtime.ns["_select_sail_attend"](16, "fp8", "upstream")
    assert config.compilation_config.cudagraph_mode == "FULL_AND_PIECEWISE"


@pytest.mark.parametrize("drafts", [0, 7])
def test_workspace_covers_largest_plan_even_if_query_is_short(
    runtime, monkeypatch, drafts
):
    # The SDK's workspace requirement need not grow with query length.
    def allocate(rows, heads, *, max_qo_len, **kwargs):
        return NS(numel=lambda: 1024 if max_qo_len == 1 else 512)

    monkeypatch.setitem(
        sys.modules, "msa_for_sail.api", NS(allocate_graph_workspace=allocate)
    )
    config = NS(
        scheduler_config=NS(max_num_batched_tokens=32, max_num_seqs=4),
        compilation_config=NS(max_cudagraph_capture_size=40),
        model_config=NS(max_model_len=16385),
        speculative_config=NS(num_speculative_tokens=drafts) if drafts else None,
    )
    buffers = runtime.ns["DecodeGraphBuffers"](
        config, NS(index=3), 8, 4, 16, None, False
    )
    assert buffers.workspace.numel() == 1024
    assert buffers.max_query_len == drafts + 1
    assert (buffers.max_tokens, buffers.max_reqs, buffers.max_k_tiles) == (40, 40, 256)


def test_static_kv_profile_includes_decode_buffers_per_microbatch(runtime, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.ubatch_utils", sys.modules[DP_MODULE]
    )
    monkeypatch.setitem(
        sys.modules,
        "msa_for_sail.api",
        NS(allocate_graph_workspace=lambda *a, **kw: NS(numel=lambda: 1)),
    )
    torch = runtime.ns["torch"]
    torch.empty = lambda size, **kw: np.empty(size, dtype=kw["dtype"])
    torch.empty_like = np.empty_like
    runtime.ns["decide_from_config"] = lambda c: NS(
        enable=True, score_dtype=np.float32, indexer_fp8=False, attend_fp8=False
    )
    config = NS(
        scheduler_config=NS(max_num_seqs=128, max_num_batched_tokens=32768),
        compilation_config=NS(max_cudagraph_capture_size=512),
        model_config=NS(
            max_model_len=327680,
            enforce_eager=True,
            hf_config=NS(model_type="minimax_m3"),
            hf_text_config=NS(
                index_n_heads=8,
                num_attention_heads=32,
                num_key_value_heads=8,
                index_topk_blocks=16,
            ),
        ),
        parallel_config=NS(tensor_parallel_size=2),
        cache_config=NS(kv_cache_memory_bytes=None, enable_extensible_kv_cache=False),
        speculative_config=None,
    )
    runner = NS(vllm_config=config, device=NS(index=0))
    profile = runtime.ns["_profile_buffers"]
    buffers = profile(runner)
    assert len(buffers) == 4
    for b in buffers[::2]:
        assert b.max_tokens == 128
        assert b.score.nbytes + b.topk_workspace.nbytes == 10 * 1024**2
    config.model_config.enforce_eager = False
    config.speculative_config = NS(num_speculative_tokens=7)
    assert profile(runner)[0].max_tokens == 1024
    config.cache_config.kv_cache_memory_bytes = 1024
    assert not profile(runner)


def test_native_topk_uses_active_bucket_and_preallocated_workspace(
    runtime, monkeypatch
):
    api, native, kernels = Mock(), Mock(), Mock()
    api.get_sparse_topk_module.return_value = native
    monkeypatch.setitem(sys.modules, "msa_for_sail", NS(api=api))
    monkeypatch.setitem(sys.modules, "vllm_sail.models.minimax_m3_msa.kernels", kernels)
    runtime.ns["torch"].cuda = NS(current_stream=lambda: NS(cuda_stream=42))
    buffers = NS(max_k_tiles=2560, topk_workspace=object())
    state = NS(buffers=buffers, max_k_tiles=128, score=object(), pages=object())
    output = object()
    runtime.ns["DecodeGraphState"].select_topk(state, output, 16, 1, 4)
    kernels.force_init_local_scores.assert_called_once_with(
        state.score, state.pages, 1, 4
    )
    native.sparse_topk_select.assert_called_once_with(
        state.score, output, buffers.topk_workspace, 16, 128, 0, 0, 42
    )
    kernels.clamp_sorted_topk_to_causal.assert_called_once_with(output, state.pages)


@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("kind", ["indexer", "attention"])
def test_first_executed_layer_refreshes_plan_once_per_batch(
    runtime, monkeypatch, kind, query_len
):
    # Only exercise builder/forward wiring here. Real graph replay verifies the
    # cache layout, score padding, page selection and numerical attention output.
    indexer = kind == "indexer"
    prefix = "MiniMaxM3Indexer" if indexer else "MiniMaxM3Sparse"
    path = MSA / f"{kind}.py"
    context = NS()
    namespace = {
        prefix + "SailMSAMetadata": NS,
        "get_forward_context": lambda: context,
        "PAGE_SIZE": 128,
    }
    build = function(path, prefix + "SailMSAMetadataBuilder.build", namespace)
    forward = function(path, prefix + "SailMSAImpl.forward", namespace)
    state = NS(
        tokens=2 * query_len,
        rows=2,
        plan=object(),
        indices=object(),
        score=Mock(),
        pages=object(),
        max_k_tiles=128,
        select_topk=Mock(),
    )

    def prepare():
        state.plan = (None, None, state.rows, {"_fwd_plan": NS()}, None)
        state.prepared = True

    state.prepare = Mock(side_effect=prepare)
    # Reuse an already captured bucket. Each new build must invalidate its plan.
    kernels = NS(stage_decode_inputs=Mock())
    monkeypatch.setitem(sys.modules, "vllm_sail.models.minimax_m3_msa.kernels", kernels)
    buffers = runtime.ns["DecodeGraphBuffers"]
    graphs = buffers.__new__(buffers)
    graphs.max_query_len, graphs.max_k_tiles = 8, 128
    graphs.max_reqs, graphs.max_tokens = 2, 16
    graphs.states = {(2, state.tokens, query_len, 128): state}
    builder = NS(_graphs=graphs)
    inputs = NS(
        num_reqs=2,
        num_actual_tokens=state.tokens,
        max_query_len=query_len,
        seq_lens=object(),
        max_seq_len=260,
        slot_mapping=object(),
    )
    query, cache, topk = MagicMock(), MagicMock(), MagicMock()
    cache.split.return_value = (Mock(), Mock())
    impl = NS(
        _ops=Mock(),
        scale=0.125,
        num_heads=8,
        head_size=128,
        use_fp8_kv=False,
        num_index_heads=4,
        index_head_dim=128,
        topk_blocks=16,
        init_blocks=1,
        local_blocks=4,
        topk_indices_buffer=topk,
        index_cache=NS(kv_cache=cache, dtype=cache.dtype),
    )
    state.prepared = True
    for batch in (1, 2):
        md = build(builder, 0, inputs)
        assert kernels.stage_decode_inputs.call_count == batch
        context.attn_metadata = dict.fromkeys(["first", "last"], md)
        for name in ("last", "first"):
            if indexer:
                impl.index_cache.prefix = name
                forward(impl, query)
                state.select_topk.assert_called_with(topk[: state.tokens], 16, 1, 4)
            else:
                forward(
                    impl,
                    NS(layer_name=name, topk_indices_buffer=topk),
                    query,
                    cache,
                    MagicMock(),
                )
            assert state.prepare.call_count == batch
            args, kwargs = impl._ops.fmha_sail.call_args
            assert args[3] is state.plan and state.plan is not md.sail_plan
            assert kwargs["kv_indices"] is state.indices
            if not indexer:
                assert state.plan[3]["_fwd_plan"].sm_scale == impl.scale
                assert kwargs["kv_block_indexes"] is topk[: state.tokens]


def test_onlyscore_workspace_cache_separates_split_policies(runtime, monkeypatch):
    allocate = Mock(side_effect=[NS(numel=lambda: 32), NS(numel=lambda: 96)])
    monkeypatch.setitem(
        sys.modules, "msa_for_sail.api", NS(allocate_graph_workspace=allocate)
    )
    torch = runtime.ns["torch"]
    torch.uint8 = np.uint8
    torch.device = Mock()
    torch.empty = lambda size, **kwargs: NS(numel=lambda: size)
    pool = runtime.ns["PlanWorkspacePool"]()
    params = dict(
        num_tokens=256,
        max_qo_len=256,
        num_qo_heads=8,
        num_kv_heads=1,
        kv_block_num=0,
        output_maxscore=True,
        use_fp8_kvcache=True,
        device=0,
    )
    assert pool.get(**params).numel() == 32
    expanded = pool.get(**params, num_kv_splits=-1)
    assert expanded.numel() == 96
    assert pool.get(**params) is expanded
    assert pool.get(**params, num_kv_splits=-1) is expanded
    assert [c.kwargs["num_kv_splits"] for c in allocate.call_args_list] == [1, -1]
