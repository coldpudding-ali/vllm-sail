# SPDX-License-Identifier: Apache-2.0
"""Native Qwen4Exp MegaMoE block integration contracts without torch.

The patch replaces the upstream ``Qwen4ExpMegaMoeBlock`` symbol with a
PPU subclass of ``Qwen4ExpSparseMoeBlock``. These tests load the real patch
module against an explicit stub module tree, mirroring
``test_qwen4_exp_mega_moe.py`` for the expert implementation.
"""

from types import SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest

from tests.support.modules import load_patch

_FUSED_MOE = "vllm.model_executor.layers.fused_moe"
_QWEN4_EXP = "vllm.models.qwen4_exp"
_MEGA_MODULE = f"{_QWEN4_EXP}.nvidia.mega_moe"
_MODEL_MODULE = f"{_QWEN4_EXP}.nvidia.model"
_PATCH = "vllm_sail/patch/enhancement/models/qwen4_exp_mega_moe_block.py"


class _SparseMoeBlock:
    """Upstream Qwen4ExpSparseMoeBlock stub: the PPU class must skip its
    __init__ entirely (torch.nn.Module.__init__ runs through the stubbed
    torch)."""

    def __init__(self, **kwargs):
        raise AssertionError("the parent __init__ must never run")


@pytest.fixture
def mega_moe(modules):
    upstream_block = type("Qwen4ExpMegaMoeBlock", (), {})

    torch = modules(
        "torch",
        nn=SimpleNamespace(Module=object),
        float32=sentinel.float32,
        int32=sentinel.int32,
        uint8=sentinel.uint8,
        bfloat16=sentinel.bfloat16,
        float8_e8m0fnu=sentinel.float8_e8m0fnu,
        zeros=lambda *a, **k: sentinel.zeros_input,
    )
    platform = SimpleNamespace(is_ppu=Mock(return_value=True), device_type="cpu")
    ep_group = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 2), rank_in_group=1
    )
    get_ep_group = Mock(return_value=ep_group)
    modules("vllm.platforms", current_platform=platform)
    modules(
        "vllm.distributed",
        get_ep_group=get_ep_group,
        get_tensor_model_parallel_world_size=Mock(return_value=1),
        tensor_model_parallel_all_gather=Mock(),
    )
    gate = Mock()
    router = Mock()
    experts = Mock()
    experts._map_global_expert_id.side_effect = lambda expert_id: (
        [expert_id - 4] if 4 <= expert_id < 8 else []
    )
    router_cls = Mock(return_value=router)
    experts_cls = Mock(return_value=experts)
    modules(
        _FUSED_MOE, GateLinear=Mock(return_value=gate), RoutedExperts=sentinel.routed
    )
    quant = "vllm.model_executor.layers.quantization"
    modules(f"{quant}.mxfp4", Mxfp4Config=SimpleNamespace)
    modules(
        f"{quant}.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: any(
            prefix in name for name in ignored_layers
        ),
        kMxfp4Static=sentinel.static_fp4,
    )
    modules(
        f"{_FUSED_MOE}.deep_gemm_mega_moe",
        MEGA_MOE_MXFP4=sentinel.mxfp4,
        MegaMoEActivation=lambda name: name,
        DeepGemmMegaMoEExperts=experts_cls,
    )
    modules(f"{_FUSED_MOE}.router.fused_topk_router", FusedTopKRouter=router_cls)
    modules("vllm.model_executor.layers.linear", ReplicatedLinear=Mock())
    modules("vllm.model_executor.models.utils", sequence_parallel_chunk=Mock())
    shared_mlp_cls = Mock()
    modules("vllm.model_executor.models.qwen3_moe", Qwen3MoeMLP=shared_mlp_cls)
    modules(
        f"{_QWEN4_EXP}.common.hyperconnection",
        is_hc_sequence_parallel_enabled=lambda config: config.hc_sequence_parallel,
    )
    model_module = modules(
        _MODEL_MODULE,
        Qwen4ExpSparseMoeBlock=_SparseMoeBlock,
        # model.py's `from .mega_moe import Qwen4ExpMegaMoeBlock` binding.
        Qwen4ExpMegaMoeBlock=upstream_block,
    )
    modules(
        _MEGA_MODULE,
        Qwen4ExpMegaMoeBlock=upstream_block,
        mega_moe_expert_formats=Mock(),
    )

    # Default DeepGEMM view: no bf16_mega_gate (build predating
    # DeepGEMM-for-sail #252), so the mega forward keeps the
    # FusedTopKRouter fallback.
    def _unsupported_gate(*args, **kwargs):
        raise RuntimeError("scoring_func must be sqrtsoftplus or sigmoid")

    deep_gemm_view = SimpleNamespace(
        bf16_mega_gate=_unsupported_gate,
        _bf16_mega_gate_impl=None,
        _lazy_init=Mock(),
    )
    modules("vllm.utils", deep_gemm=deep_gemm_view)
    modules("vllm.logger", init_logger=Mock())

    module = load_patch(_PATCH)

    config = SimpleNamespace(
        quant_config=SimpleNamespace(
            get_name=lambda: "mxfp4",
            ignored_layers=None,
            packed_modules_mapping={},
            online_quantization_config=None,
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            expert_placement_strategy="linear",
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        hc_sequence_parallel=False,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=64,
                moe_intermediate_size=32,
                num_experts=8,
                num_experts_per_tok=2,
                shared_expert_intermediate_size=0,
                hidden_act="silu",
            )
        ),
    )
    return SimpleNamespace(
        module=module,
        block_cls=module.PPUQwen4ExpMegaMoeBlock,
        upstream_block=upstream_block,
        model_module=model_module,
        mega_module=modules(_MEGA_MODULE),
        config=config,
        torch=torch,
        platform=platform,
        get_ep_group=get_ep_group,
        ep_group=ep_group,
        gate=gate,
        router=router,
        router_cls=router_cls,
        experts=experts,
        experts_cls=experts_cls,
        shared_mlp_cls=shared_mlp_cls,
        deep_gemm_view=deep_gemm_view,
    )


def _block(moe):
    return moe.block_cls(vllm_config=moe.config, prefix="mlp.0")


# ---------------------------------------------------------------------------
# Symbol replacement.
# ---------------------------------------------------------------------------


def test_install_replaces_mega_moe_symbol_and_model_consumer(
    mega_moe, patch_utils_module
):
    moe = mega_moe
    # install() ran at module import: the defining module and the
    # already-imported model.py consumer are both rebound.
    assert moe.mega_module.Qwen4ExpMegaMoeBlock is moe.block_cls
    assert moe.model_module.Qwen4ExpMegaMoeBlock is moe.block_cls
    moe.module.install()
    assert [r.target for r in patch_utils_module.PATCH_REGISTRY] == [
        f"{_MEGA_MODULE}.Qwen4ExpMegaMoeBlock",
        f"{_MODEL_MODULE}.Qwen4ExpMegaMoeBlock",
    ]


@pytest.mark.upstream_source
def test_block_drift_targets_resolve(
    mega_moe, patch_utils_module, upstream_source_root
):
    from tools.check_patch_drift import _fingerprints

    records = patch_utils_module.PATCH_REGISTRY
    _, current = _fingerprints(records, upstream_source_root, upstream_source_root)
    assert set(current) == {
        f"{_MEGA_MODULE}.Qwen4ExpMegaMoeBlock",
        f"{_MODEL_MODULE}.Qwen4ExpMegaMoeBlock",
    }


def test_ppu_subclass_of_sparse_moe_block(mega_moe):
    """The decoder layer's HC-SP isinstance check must keep passing."""
    moe = mega_moe
    assert issubclass(moe.block_cls, _SparseMoeBlock)
    assert not issubclass(moe.block_cls, type(moe.upstream_block))


def test_install_noop_off_ppu(mega_moe):
    moe = mega_moe
    moe.platform.is_ppu.return_value = False
    # A second install attempt off-PPU must not touch anything (the guard
    # short-circuits before any patch call; the already-installed bindings
    # from the module import stay intact).
    moe.module.install()
    assert moe.mega_module.Qwen4ExpMegaMoeBlock is moe.block_cls


def test_install_skipped_when_mega_module_missing(mega_moe, monkeypatch):
    """On vLLM 0.34 the upstream mega_moe module does not exist."""
    import sys

    moe = mega_moe
    saved = sys.modules.pop(_MEGA_MODULE)
    try:
        # A None entry makes import_module raise ImportError ("import of
        # None halted"), standing in for the missing 0.34 module.
        monkeypatch.setitem(sys.modules, _MEGA_MODULE, None)
        moe.module.install()  # returns early; no error raised
    finally:
        sys.modules[_MEGA_MODULE] = saved


def test_install_propagates_missing_dependency(mega_moe, monkeypatch):
    def import_provider(name):
        assert name == _MEGA_MODULE
        raise ModuleNotFoundError("missing dependency", name="dependency")

    monkeypatch.setattr(mega_moe.module.importlib, "import_module", import_provider)
    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        mega_moe.module.install()


# ---------------------------------------------------------------------------
# __init__ contracts.
# ---------------------------------------------------------------------------


def test_moe_block_init_builds_ppu_experts(mega_moe):
    moe = mega_moe
    block = _block(moe)

    moe.experts_cls.assert_called_once()
    kwargs = moe.experts_cls.call_args.kwargs
    assert kwargs["weight_format"] is sentinel.mxfp4
    assert kwargs["num_experts"] == 8
    assert kwargs["num_local_experts"] == 4  # 8 experts / 2 EP ranks
    assert kwargs["experts_start_idx"] == 4  # rank 1 of 2
    assert kwargs["num_logical_experts"] == 8
    assert kwargs["top_k"] == 2
    assert kwargs["hidden_size"] == 64
    assert kwargs["intermediate_size"] == 32
    assert kwargs["activation"] == "swiglu"
    assert kwargs["shared_experts"] is None
    assert kwargs["prefix"] == "mlp.0.experts"

    # HC-SP epilogue contract: the decoder layer slices with sp_shard.
    assert block.experts.moe_config.skip_final_all_reduce is False
    # The loader delegate is attached.
    assert callable(block.experts.load_weights)
    moe.router_cls.assert_called_once_with(
        top_k=2, global_num_experts=8, scoring_func="softmax", renormalize=True
    )


@pytest.mark.parametrize(
    ("checkpoint", "effective"),
    [
        ("bf16", sentinel.mxfp4),
        ("mxfp8", sentinel.mxfp8),
        ("mxfp4", sentinel.mxfp8),
        ("mxfp4", sentinel.mxfp4),
    ],
)
def test_native_formats_checked_before_allocation(mega_moe, checkpoint, effective):
    moe = mega_moe
    moe.config.quant_config = Mock()
    resolve = moe.mega_module.mega_moe_expert_formats
    resolve.return_value = checkpoint, effective
    if checkpoint == "mxfp4" and effective is sentinel.mxfp4:
        _block(moe)
        moe.experts_cls.assert_called_once()
    else:
        with pytest.raises(NotImplementedError, match="MXFP4"):
            _block(moe)
        moe.experts_cls.assert_not_called()
    resolve.assert_called_once_with(moe.config, "mlp.0.experts")


@pytest.mark.parametrize("suffix", ["", ".w13_weight", ".routed_experts"])
def test_ignored_mtp_experts_are_rejected(mega_moe, suffix):
    moe = mega_moe
    prefix = "mtp.layers.0.mlp"
    moe.config.quant_config.ignored_layers = [f"{prefix}.experts{suffix}"]
    with pytest.raises(NotImplementedError, match="mtp.layers.0.mlp.experts"):
        moe.block_cls(moe.config, prefix=prefix)
    moe.experts_cls.assert_not_called()


def test_mxfp4_rejects_online_format_override(mega_moe):
    moe = mega_moe
    online = Mock()
    online.resolve_quant_method_cls.return_value = (
        None,
        None,
        None,
        SimpleNamespace(weight=sentinel.mxfp8),
        None,
    )
    moe.config.quant_config.online_quantization_config = online
    with pytest.raises(NotImplementedError, match="MXFP4"):
        _block(moe)
    online.resolve_quant_method_cls.assert_called_once_with(
        sentinel.routed, "mlp.0.experts"
    )
    moe.experts_cls.assert_not_called()


def test_mxfp4_rejects_int8_expert_bank(mega_moe):
    mega_moe.config.model_config.hf_text_config.expert_dtype = "int8"
    with pytest.raises(NotImplementedError, match="MXFP4"):
        _block(mega_moe)
    mega_moe.experts_cls.assert_not_called()


@pytest.mark.parametrize("sp", [False, True])
def test_shared_expert_replicated_under_sp(mega_moe, sp, monkeypatch):
    moe = mega_moe
    monkeypatch.setattr(
        moe.module, "get_tensor_model_parallel_world_size", lambda: 2 if sp else 1
    )
    moe.config.parallel_config.use_sequence_parallel_moe = sp
    moe.config.hc_sequence_parallel = sp
    moe.config.model_config.hf_text_config.shared_expert_intermediate_size = 16
    block = _block(moe)

    assert block.replicate_shared_expert is sp
    assert block.shared_expert is moe.shared_mlp_cls.return_value
    # disable_tp follows the replication policy; is_sequence_parallel and
    # reduce_results stay off (the experts' forward adds the shared output).
    kwargs = moe.shared_mlp_cls.call_args.kwargs
    assert kwargs["disable_tp"] is sp
    assert kwargs["is_sequence_parallel"] is False
    assert kwargs["reduce_results"] is False


@pytest.mark.parametrize(
    ("option", "setter", "message"),
    [
        ("enable_expert_parallel", lambda c: False, "requires expert parallel"),
        ("enable_eplb", lambda c: True, "does not support EPLB"),
    ],
)
def test_moe_block_rejects_unsupported_config(mega_moe, option, setter, message):
    moe = mega_moe
    setattr(moe.config.parallel_config, option, setter(moe.config.parallel_config))

    with pytest.raises(NotImplementedError, match=message):
        _block(moe)

    moe.experts_cls.assert_not_called()


def test_moe_block_rejects_nonlinear_placement(mega_moe):
    moe = mega_moe
    moe.config.parallel_config.expert_placement_strategy = "round_robin"
    with pytest.raises(NotImplementedError, match="places experts linearly"):
        _block(moe)


def test_moe_block_rejects_uneven_experts(mega_moe):
    moe = mega_moe
    moe.config.model_config.hf_text_config.num_experts = 9  # 9 % 2 != 0
    with pytest.raises(NotImplementedError, match="divisible"):
        _block(moe)


def test_moe_block_rejects_tp_without_sequence_parallel(mega_moe, monkeypatch):
    monkeypatch.setattr(
        mega_moe.module, "get_tensor_model_parallel_world_size", lambda: 2
    )
    with pytest.raises(NotImplementedError, match="requires sequence parallelism"):
        _block(mega_moe)


def test_moe_block_rejects_non_ppu(mega_moe):
    moe = mega_moe
    moe.platform.is_ppu.return_value = False
    with pytest.raises(RuntimeError, match="PPU-only"):
        _block(moe)
    moe.platform.is_ppu.return_value = True


# ---------------------------------------------------------------------------
# forward contracts.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("renormalize", [True, False])
def test_forward_uses_standard_softmax_topk(mega_moe, renormalize):
    moe = mega_moe
    if not renormalize:
        moe.config.model_config.hf_text_config.norm_topk_prob = False
        gate = _softmax_gate_ok(moe)
        moe.gate.weight = SimpleNamespace(
            dtype=moe.torch.bfloat16, shape=(8, 64), device=sentinel.device
        )
    moe.router_cls.reset_mock()
    block = _block(moe)
    block.shared_expert = sentinel.shared_expert
    hidden_states = Mock(shape=(3, 64), dtype=moe.torch.bfloat16)
    hidden_states.reshape.return_value = hidden_states
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value.view.return_value = sentinel.output

    assert block.forward(hidden_states) is sentinel.output

    moe.router_cls.assert_called_once_with(
        top_k=2, global_num_experts=8, scoring_func="softmax", renormalize=renormalize
    )
    hidden_states.reshape.assert_called_once_with(-1, 64)
    moe.gate.assert_called_once_with(hidden_states)
    logits.to.assert_called_once_with(moe.torch.float32)
    moe.router.select_experts.assert_called_once_with(
        hidden_states=hidden_states,
        router_logits=sentinel.fp32_logits,
        topk_indices_dtype=moe.torch.int32,
    )
    weights.to.assert_called_once_with(moe.torch.float32)
    moe.experts.assert_called_once_with(
        hidden_states,
        sentinel.fp32_weights,
        sentinel.topk_ids,
        sentinel.shared_expert,
    )
    moe.experts.return_value.view.assert_called_once_with((3, 64))
    if not renormalize:
        assert gate.calls == []


def _softmax_gate_ok(moe):
    """Rebind the DeepGEMM view to a softmax-capable bf16_mega_gate."""

    calls = []

    def gate(x, weight, num_topk, **kwargs):
        if kwargs.get("scoring_func") != "softmax":
            raise RuntimeError("scoring_func must be softmax")
        calls.append(num_topk)
        ids = SimpleNamespace(to=Mock(return_value=sentinel.gate_topk_ids))
        return sentinel.gate_topk_weights, ids

    moe.deep_gemm_view.bf16_mega_gate = gate
    moe.deep_gemm_view._bf16_mega_gate_impl = object()
    gate.calls = calls
    return gate


def test_forward_routes_with_softmax_mega_gate(mega_moe):
    moe = mega_moe
    gate = _softmax_gate_ok(moe)
    moe.gate.weight = SimpleNamespace(
        dtype=moe.torch.bfloat16, shape=(8, 64), device=sentinel.device
    )
    block = _block(moe)
    block.shared_expert = sentinel.shared_expert
    hidden_states = Mock(shape=(3, 64), dtype=moe.torch.bfloat16)
    hidden_states.reshape.return_value = hidden_states
    hidden_states.contiguous.return_value = sentinel.contiguous
    moe.experts.return_value.view.return_value = sentinel.output
    moe.experts.top_k = 2

    launch = Mock(wraps=gate)
    moe.deep_gemm_view.bf16_mega_gate = launch
    assert block.forward(hidden_states) is sentinel.output

    # The fused gate ran twice: once in the probe, once for routing.
    assert gate.calls == [2, 2]
    assert launch.call_args.args[:2] == (sentinel.contiguous, moe.gate.weight)
    moe.router.select_experts.assert_not_called()
    moe.gate.assert_not_called()
    moe.experts.assert_called_once_with(
        hidden_states,
        sentinel.gate_topk_weights,
        sentinel.gate_topk_ids,
        sentinel.shared_expert,
    )

    replacement = SimpleNamespace(
        dtype=moe.torch.bfloat16, shape=(8, 64), device=sentinel.device
    )
    moe.gate.weight = replacement
    block.forward(hidden_states)
    assert launch.call_args.args[1] is replacement
    assert gate.calls == [2, 2, 2]

    moe.gate.weight = SimpleNamespace(dtype=moe.torch.float32)
    moe.router.select_experts.return_value = (Mock(), sentinel.topk_ids)
    block.forward(hidden_states)
    moe.router.select_experts.assert_called_once()
    assert gate.calls == [2, 2, 2]


def test_empty_local_rank_skips_gate_but_participates_in_collectives(mega_moe):
    moe = mega_moe
    moe.config.parallel_config.use_sequence_parallel_moe = True
    block = _block(moe)
    local = Mock(shape=(0, 64), dtype=moe.torch.bfloat16)
    local.new_empty.side_effect = [sentinel.weights, sentinel.ids]
    moe.module.sequence_parallel_chunk.return_value = local
    gather = moe.module.tensor_model_parallel_all_gather
    gather.return_value.__getitem__ = Mock(return_value=Mock())

    block.forward(Mock(shape=(0, 64)))

    moe.deep_gemm_view._lazy_init.assert_not_called()
    moe.gate.assert_not_called()
    moe.router.select_experts.assert_not_called()
    assert local.new_empty.call_args_list == [
        call((0, 2), dtype=moe.torch.float32),
        call((0, 2), dtype=moe.torch.int32),
    ]
    moe.experts.assert_called_once_with(local, sentinel.weights, sentinel.ids, None)
    gather.assert_called_once_with(moe.experts.return_value, 0)


def test_forward_mega_gate_probe_failure_falls_back(mega_moe):
    moe = mega_moe
    moe.deep_gemm_view._bf16_mega_gate_impl = object()
    probe = Mock(wraps=moe.deep_gemm_view.bf16_mega_gate)
    moe.deep_gemm_view.bf16_mega_gate = probe
    moe.gate.weight = SimpleNamespace(
        dtype=moe.torch.bfloat16, shape=(8, 64), device=sentinel.device
    )
    block = _block(moe)
    block.shared_expert = sentinel.shared_expert
    hidden_states = Mock(shape=(3, 64), dtype=moe.torch.bfloat16)
    hidden_states.reshape.return_value = hidden_states
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value.view.return_value = sentinel.output

    assert block.forward(hidden_states) is sentinel.output
    moe.router.select_experts.assert_called_once()

    # The negative probe result is cached: a second forward does not retry.
    assert block.forward(hidden_states) is sentinel.output
    assert moe.router.select_experts.call_count == 2
    probe.assert_called_once()


def test_forward_mega_gate_rejects_fp32_router_weights(mega_moe):
    moe = mega_moe
    _softmax_gate_ok(moe)
    moe.gate.weight = SimpleNamespace(dtype=moe.torch.float32, shape=(8, 64))
    block = _block(moe)
    block.shared_expert = None
    hidden_states = Mock(shape=(3, 64), dtype=moe.torch.bfloat16)
    hidden_states.reshape.return_value = hidden_states
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value.view.return_value = sentinel.output

    assert block.forward(hidden_states) is sentinel.output
    moe.router.select_experts.assert_called_once()


def test_forward_mega_gate_rejects_large_expert_count(mega_moe):
    moe = mega_moe
    gate = _softmax_gate_ok(moe)
    moe.config.model_config.hf_text_config.num_experts = 514
    moe.config.model_config.hf_text_config.num_experts_per_tok = 2
    moe.gate.weight = SimpleNamespace(
        dtype=moe.torch.bfloat16, shape=(514, 64), device=sentinel.device
    )
    moe.get_ep_group.return_value = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 1), rank_in_group=0
    )
    block = _block(moe)
    block.shared_expert = None
    hidden_states = Mock(shape=(3, 64), dtype=moe.torch.bfloat16)
    hidden_states.reshape.return_value = hidden_states
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value.view.return_value = sentinel.output

    assert block.forward(hidden_states) is sentinel.output
    moe.router.select_experts.assert_called_once()
    assert gate.calls == []  # E > 512: not even the probe ran.


# ---------------------------------------------------------------------------
# MoE-SP (non-HC) forward entry.
# ---------------------------------------------------------------------------


def test_forward_moe_sp_chunks_and_gathers(mega_moe):
    moe = mega_moe
    moe.config.parallel_config.use_sequence_parallel_moe = True
    moe.config.hc_sequence_parallel = False
    block = _block(moe)
    block.shared_expert = None
    hidden_states = Mock(shape=(6, 64), dtype=sentinel.non_bf16)
    hidden_states.reshape.return_value = sentinel.flattened
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value = Mock()
    moe.experts.return_value.view.return_value = sentinel.output

    chunked = Mock(shape=(3, 64), dtype=sentinel.non_bf16)
    moe.module.sequence_parallel_chunk = Mock(return_value=chunked)
    gathered = Mock()
    gathered.__getitem__ = Mock(return_value=Mock())
    gathered.__getitem__.return_value.view.return_value = sentinel.output
    moe.module.tensor_model_parallel_all_gather = Mock(return_value=gathered)

    assert block.forward(hidden_states) is sentinel.output

    moe.module.sequence_parallel_chunk.assert_called_once_with(sentinel.flattened)
    moe.experts.assert_called_once_with(
        chunked,
        sentinel.fp32_weights,
        sentinel.topk_ids,
        None,
    )
    moe.module.tensor_model_parallel_all_gather.assert_called_once()


def test_forward_already_sequence_parallel_skips_chunk(mega_moe):
    moe = mega_moe
    moe.config.parallel_config.use_sequence_parallel_moe = True
    moe.config.hc_sequence_parallel = False
    block = _block(moe)
    block.shared_expert = None
    hidden_states = Mock(shape=(3, 64), dtype=sentinel.non_bf16)
    hidden_states.reshape.return_value = hidden_states
    logits = Mock()
    moe.gate.return_value = (logits, None)
    logits.to.return_value = sentinel.fp32_logits
    weights = Mock()
    weights.to.return_value = sentinel.fp32_weights
    moe.router.select_experts.return_value = (weights, sentinel.topk_ids)
    moe.experts.return_value.view.return_value = sentinel.output

    # HC path hands tokens in already sharded: no chunk, no gather.
    assert block.forward(hidden_states, already_sequence_parallel=True) is (
        sentinel.output
    )


# ---------------------------------------------------------------------------
# Expert checkpoint loader delegate.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("projection", "bank", "shard"),
    [("gate_proj", "w13", "w1"), ("up_proj", "w13", "w3"), ("down_proj", "w2", "w2")],
)
@pytest.mark.parametrize("leaf", ["weight", "weight_scale"])
def test_expert_checkpoint_shards(mega_moe, projection, bank, shard, leaf):
    moe = mega_moe
    block = _block(moe)
    checkpoint_name = f"5.{projection}.{leaf}"
    param_name = f"{bank}_{leaf}"
    param = getattr(block.experts, param_name)
    if leaf == "weight_scale":
        # Exponent bytes must reach the loader unchanged via a dtype view.
        loaded = Mock(
            spec_set=["dtype", "raw", "view"],
            dtype=moe.torch.float8_e8m0fnu,
            raw=bytes([0, 127, 254, 255]),
        )
        expected = SimpleNamespace(dtype=moe.torch.uint8, raw=loaded.raw)
        loaded.view.return_value = expected
    else:
        loaded = expected = sentinel.packed_weight
    # Layerwise reload can wrap the parameter loader and return None.
    param.weight_loader.return_value = None

    assert list(block.experts.load_weights([(checkpoint_name, loaded)])) == [param_name]

    if leaf == "weight_scale":
        loaded.view.assert_called_once_with(moe.torch.uint8)
    param.weight_loader.assert_called_once_with(
        param, expected, param_name, shard_id=shard, expert_id=5
    )
    block.experts.weight_loader.assert_not_called()


def test_expert_checkpoint_skips_remote_experts(mega_moe):
    experts = _block(mega_moe).experts
    assert list(experts.load_weights([("0.gate_proj.weight", sentinel.weight)])) == []
    experts.w13_weight.weight_loader.assert_not_called()


def test_expert_checkpoint_rejects_unexpected_format(mega_moe):
    experts = _block(mega_moe).experts
    with pytest.raises(ValueError, match="Unexpected MXFP4 expert tensor"):
        list(experts.load_weights([("0.gate_proj.weight_scale_inv", sentinel.scale)]))
