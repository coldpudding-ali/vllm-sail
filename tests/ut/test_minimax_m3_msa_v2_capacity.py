# SPDX-License-Identifier: Apache-2.0
"""Exercise V2 capacity dispatch and its existing DP collective without devices."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.source import definition

PATCH_SOURCE = Path(__file__).resolve().parents[2] / (
    "vllm_sail/patch/enhancement/models/minimax_m3_msa.py"
)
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
    capacity = ContextVar("test_msa_capacity", default=None)

    @contextmanager
    def scope(tiles):
        token = capacity.set(tiles)
        try:
            yield
        finally:
            capacity.reset(token)

    import ast

    namespace = {
        "dataclass": dataclass,
        "BatchExecutionDescriptor": Descriptor,
        "CUDAGraphMode": Mode,
        "GRAPH_CAPACITY": capacity,
        "graph_capacity": scope,
        "PAGE_SIZE": 128,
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
        "select_graph_capacity": lambda n, k: min(128, k) if n <= 16384 else k,
        "torch": NS(
            zeros=lambda *s, **kw: np.zeros(s, dtype=np.int32),
            int32=np.int32,
            all=np.all,
            full_like=np.full_like,
        ),
    }
    names = [
        "MSABatchExecutionDescriptor",
        "_with_capacity",
        "_capacity_limit",
        "model_graph_init",
        "capture_graphs",
        "dispatch_graph",
        "replay_graph",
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
        __import__("sys").modules,
        "vllm.v1.worker.gpu",
        ModuleType("vllm.v1.worker.gpu"),
    )
    return NS(ns=namespace, capacity=capacity, scope=scope, bind=bind)


def test_capture_keys_and_factory_scope(runtime):
    base = Descriptor(Mode.FULL, 16, 2, 8)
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
        observed.append(("prepare", desc, runtime.capacity.get()))
        return lambda mode: observed.append(("forward", mode, runtime.capacity.get()))

    def original_capture(owner, create):
        for key in keys:
            create(key)(Mode.NONE)
            create(key)(Mode.FULL)

    capture = runtime.bind(
        "capture_graphs", GRAPH_MODULE + ".CudaGraphManager.capture", original_capture
    )
    capture(owner, factory)
    assert [row[2] for row in observed] == [2560] * 4 + [128] * 4
    assert runtime.capacity.get() is None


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


def test_dispatch_matches_captured_capacity_and_nonmsa_is_unchanged(runtime):
    desc = Descriptor(Mode.FULL, 32, 4, 8, num_active_loras=2)
    wrap = runtime.ns["_with_capacity"]
    owner = NS(
        _sail_msa_capacity_limit=2560,
        graphs={wrap(desc, 128): object(), wrap(desc, 2560): object()},
    )
    dispatch = runtime.bind(
        "dispatch_graph",
        GRAPH_MODULE + ".CudaGraphManager.dispatch",
        lambda *a, **kw: desc,
    )
    for tiles in (128, 2560, 128):
        with runtime.scope(tiles):
            result = dispatch(owner, 4, 32, 8, num_active_loras=2)
            assert result in owner.graphs and result.msa_k_tiles == tiles
            assert result.num_active_loras == 2
    owner._sail_msa_capacity_limit = 0
    assert dispatch(owner) is desc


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
    state = NS(idx_mapping_np=np.array([1, 0]), num_scheduled_tokens=np.array([8, 8]))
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
    runtime, monkeypatch, tokens, capacities, modes, dead, expected
):
    calls = []

    def reduce(tensor):
        assert tensor.shape == (8, 2)
        calls.append(tensor.copy())
        tensor[:] = np.array(
            [tokens, modes, [8, 8], [8, 8], [0, 0], [2, 0], [1, 1], capacities]
        )

    group = NS(cpu_all_reduce_=reduce, dead_dp_ranks=dead)
    dp = NS(
        should_skip_dp_coordination=lambda: False,
        get_dp_group=lambda: group,
        ft_tp_barrier_required=lambda c: False,
        DPSyncState=lambda **kw: NS(**kw),
    )
    __import__("sys").modules["vllm.v1.worker.gpu"].dp_utils = dp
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
    assert len(calls) == 1
    if not any(tokens):
        assert result.num_tokens == 0 and state is None
    elif not dead and 0 in modes:
        assert result.cg_mode == Mode.NONE and state.eager
    else:
        assert dispatched == [expected] and not state.eager
