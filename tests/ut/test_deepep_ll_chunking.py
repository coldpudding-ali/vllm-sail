# SPDX-License-Identifier: Apache-2.0
import weakref
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail import envs
from vllm_sail.model_executor.layers.fused_moe import deepep_ll_chunking as chunking


class Rows:
    def __init__(self, rows):
        self.rows = list(rows)
        self.shape = (len(self.rows), 1)

    def size(self, dim):
        return self.shape[dim]

    def __getitem__(self, index):
        return RowView(self, index)

    def new_empty(self, shape):
        return Rows([None] * shape[0])


class RowView:
    def __init__(self, base, index):
        self.base, self.index = base, index
        self.rows = base.rows[index]
        self.shape = (len(self.rows), 1)

    def copy_(self, other):
        self.base.rows[self.index] = other.rows


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in dir(envs):
        monkeypatch.delenv(name, raising=False)


def test_capacity_and_rank_aligned_plan(monkeypatch):
    assert chunking.deepep_ll_max_tokens_per_rank(8192) == 8192
    monkeypatch.setenv("VLLM_SAIL_DEEPEP_LL_MAX_TOKENS", "512")
    assert chunking.deepep_ll_max_tokens_per_rank(8192) == 512
    assert chunking.deepep_ll_max_tokens_per_rank(256) == 256
    monkeypatch.setenv("VLLM_SAIL_DEEPEP_LL_MAX_TOKENS", "-1")
    with pytest.raises(ValueError):
        chunking.deepep_ll_max_tokens_per_rank(8192)
    assert chunking.plan_chunks(5, 9, 4) == [(0, 4, True), (4, 5, True), (4, 5, False)]
    assert chunking.plan_chunks(0, 6, 4) == [(0, 0, False), (0, 0, False)]


def test_chunked_apply_stitches_releases_outputs_and_runs_shared_once():
    previous, calls = None, []

    def apply(x, weights, ids, shared, shared_input):
        nonlocal previous
        if previous is not None:
            assert previous() is None
        calls.append((x.rows, weights.rows, ids.rows, shared, shared_input))
        output = Rows([row * 10 for row in x.rows])
        previous = weakref.ref(output)
        return output

    hidden, shared_input = Rows(range(5)), object()
    out = chunking.chunked_apply(
        apply,
        hidden,
        hidden,
        hidden,
        "shared",
        shared_input,
        chunking.plan_chunks(5, 9, 4),
        lambda out: False,
    )
    assert out.rows == [0, 10, 20, 30, 40]
    assert [call[:3] for call in calls] == [([0, 1, 2, 3],) * 3, ([4],) * 3, ([4],) * 3]
    assert [call[3:] for call in calls] == [
        ("shared", shared_input),
        (None, None),
        (None, None),
    ]


def test_chunked_apply_rejects_deferred_finalize():
    with pytest.raises(RuntimeError):
        chunking.chunked_apply(
            lambda *args: Rows([0]),
            Rows(range(2)),
            Rows(range(2)),
            Rows(range(2)),
            None,
            None,
            chunking.plan_chunks(2, 2, 1),
            lambda out: True,
        )


@pytest.fixture
def kernel_apply(modules):
    state = NS(
        capacity=8192,
        max_tokens=128,
        dp_reads=0,
        outputs=[],
        shared_calls=[],
        dbo=False,
    )

    def max_tokens():
        state.dp_reads += 1
        return state.max_tokens

    state.metadata = NS(num_tokens_across_dp_cpu=NS(max=max_tokens), local_sizes=None)
    state.platform = NS(is_ppu=lambda: True)
    modules(
        "vllm.forward_context",
        is_forward_context_available=lambda: True,
        get_forward_context=lambda: NS(dp_metadata=state.metadata),
    )
    modules("vllm.platforms", current_platform=state.platform)
    modules("vllm.v1.worker.ubatching", dbo_enabled=lambda: state.dbo)

    def upstream(self, x, w1, w2, weights, ids, *args):
        output = Rows([row + 1 for row in x.rows])
        state.outputs.append(output)
        state.shared_calls.append(args[-2:])
        return output

    path = "vllm_sail/patch/enhancement/modular_kernel.py"
    namespace = {
        "_upstream_kernel_apply": upstream,
        "UnfinalizedMoEOutput": type("UnfinalizedMoEOutput", (), {}),
    }
    function(path, "_max_tokens_across_dp", namespace)
    apply = function(path, "apply", namespace)
    state.kernel = NS(
        is_monolithic=False,
        moe_config=NS(
            max_num_tokens=8192, moe_parallel_config=NS(use_deepep_ll_kernels=True)
        ),
        prepare_finalize=NS(max_num_tokens_per_rank=lambda: state.capacity),
    )

    def run(num_tokens, shared=None):
        hidden = Rows(range(num_tokens))
        return apply(
            state.kernel,
            hidden,
            "w1",
            "w2",
            hidden,
            hidden,
            "silu",
            352,
            None,
            False,
            shared,
            hidden,
        )

    return run, state


@pytest.mark.parametrize(
    "local_sizes,rounds,reads", [([512, 512, 0, 0], 1, 0), (None, 2, 1)]
)
def test_kernel_chunk_rounds_use_sp_local_or_dp_global_max(
    kernel_apply, local_sizes, rounds, reads
):
    run, state = kernel_apply
    state.capacity, state.max_tokens = 512, 1023
    state.metadata.local_sizes = local_sizes
    assert run(512).rows == list(range(1, 513))
    assert len(state.outputs) == rounds and state.dp_reads == reads


@pytest.mark.parametrize(
    "capacity,max_tokens,is_ppu,is_ll",
    [
        (8192, 128, True, True),
        (512, 512, True, True),
        (512, 8192, False, True),
        (512, 8192, True, False),
    ],
)
def test_kernel_bypasses_chunking_when_unneeded(
    kernel_apply, capacity, max_tokens, is_ppu, is_ll
):
    run, state = kernel_apply
    state.capacity, state.max_tokens = capacity, max_tokens
    state.platform.is_ppu = lambda: is_ppu
    state.kernel.moe_config.moe_parallel_config.use_deepep_ll_kernels = is_ll
    result = run(128)
    assert len(state.outputs) == 1 and result is state.outputs[0]
    assert result.rows == list(range(1, 129))
    assert state.dp_reads == (1 if capacity == 512 and is_ppu and is_ll else 0)


def test_kernel_single_local_chunk_reuses_output_and_joins_all_rounds(
    monkeypatch, kernel_apply
):
    def unexpected_stitch(*args):
        pytest.fail("A single local chunk must not allocate or copy a stitched output")

    monkeypatch.setattr(Rows, "new_empty", unexpected_stitch)
    monkeypatch.setattr(RowView, "copy_", unexpected_stitch)
    run, state = kernel_apply
    state.capacity, state.max_tokens = 512, 8192
    result = run(1, shared="shared")
    assert len(state.outputs) == 16 and result is state.outputs[0]
    assert result.rows == [1]
    assert state.shared_calls[0][0] == "shared"
    assert state.shared_calls[0][1].rows == [0]
    assert state.shared_calls[1:] == [(None, None)] * 15


@pytest.mark.parametrize("num_tokens", [0, 513])
def test_kernel_empty_and_multichunk_ranks_finish_all_rounds(kernel_apply, num_tokens):
    run, state = kernel_apply
    state.capacity, state.max_tokens = 512, 8192
    assert run(num_tokens).rows == list(range(1, num_tokens + 1))
    assert len(state.outputs) == 16


def test_kernel_capped_multichunk_retains_dbo_rejection(kernel_apply):
    run, state = kernel_apply
    state.capacity, state.max_tokens, state.dbo = 512, 8192, True
    with pytest.raises(RuntimeError, match="does not support DBO"):
        run(128)
    assert state.outputs == []


@pytest.mark.parametrize(
    "cap,capacity,workspace_tokens",
    [("0", 8192, 131072), ("512", 512, 8192), ("16384", 8192, 131072)],
)
def test_factory_capacity_bounds_buffer_and_workspace(
    modules, monkeypatch, cap, capacity, workspace_tokens
):
    monkeypatch.setenv("VLLM_SAIL_DEEPEP_LL_MAX_TOKENS", cap)
    handle_args = []

    def get_handle(args):
        handle_args.append(args)
        return "buffer"

    def make_prepare_finalize(buffer, max_tokens_per_rank, num_dispatchers, **kwargs):
        return NS(
            buffer=buffer,
            max_tokens_per_rank=max_tokens_per_rank,
            num_dispatchers_=num_dispatchers,
        )

    modules(
        "vllm_sail.model_executor.layers.fused_moe.prepare_finalize.deepep_ll",
        DeepEPLLPrepareAndFinalize=make_prepare_finalize,
    )
    factory = function(
        "vllm_sail/patch/enhancement/deepep.py",
        "_maybe_make_prepare_finalize_body",
        {
            "current_platform": NS(is_ppu=lambda: True, fp8_dtype=lambda: "fp8"),
            "torch": NS(int8="int8"),
        },
    )
    moe = NS(
        moe_parallel_config=NS(use_passthrough_all2all=False, use_all2all_kernels=True),
        use_deepep_ht_kernels=False,
        use_deepep_ll_kernels=True,
        max_num_tokens=8192,
        hidden_dim=4,
        num_experts=32,
    )
    pf = factory(
        moe,
        NS(quant_dtype=None, block_shape=None),
        all2all_manager=NS(world_size=16, get_handle=get_handle),
    )
    assert handle_args == [
        dict(
            max_num_tokens_per_dp_rank=capacity,
            token_hidden_size=4,
            num_ep_ranks=16,
            num_global_experts=32,
            num_local_experts=2,
        )
    ]
    get_capacity = function(
        "vllm_sail/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py",
        "DeepEPLLPrepareAndFinalize.max_num_tokens_per_rank",
        {},
    )
    shapes = function(
        "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py",
        "PPUBatchedDeepGemmExperts.workspace_shapes",
        {},
    )
    experts = NS(
        max_num_tokens=get_capacity(pf),
        num_dispatchers=pf.num_dispatchers_,
        adjust_N_for_activation=lambda n, activation: n // 2,
    )
    assert get_capacity(pf) == capacity
    assert shapes(experts, 8192, 8, 4, 8, 32, 2, None, None) == (
        (2, workspace_tokens, 8),
        (2, workspace_tokens, 4),
        (2, workspace_tokens, 4),
    )
    assert moe.max_num_tokens == 8192
