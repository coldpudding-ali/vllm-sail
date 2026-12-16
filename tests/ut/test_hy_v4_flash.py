# SPDX-License-Identifier: Apache-2.0
"""HY4 Flash patch installation and source contracts without device dependencies."""

from __future__ import annotations

import ast
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition, function

PATCH = "vllm_sail/patch/enhancement/models/hy_v4_flash.py"
ATTENTION = "vllm.models.hy_v4_flash.nvidia.attention"
INDEXER = "vllm.models.hy_v4_flash.nvidia.compressed_indexer"


@pytest.fixture
def installed_patch(modules):
    class Attention:
        __init__ = Mock()

    class Indexer:
        forward = Mock()

    original_init, original_forward = Attention.__init__, Indexer.forward
    attention = modules(ATTENTION, HYV4FlashAttention=Attention)
    indexer = modules(INDEXER, FlashCompressedIndexer=Indexer)
    platform = NS(is_ppu=lambda: False)
    modules("vllm.platforms", current_platform=platform)
    plugin = load_patch(PATCH)
    return plugin, attention, indexer, original_init, original_forward, platform


def test_installation_preserves_provider_globals_and_originals(installed_patch):
    plugin, attention, indexer, init, forward, _ = installed_patch
    assert plugin._ppu_attention_init.__globals__ is attention.__dict__
    assert plugin._ppu_indexer_forward.__globals__ is indexer.__dict__
    assert attention.HYV4FlashAttention.__init__ is plugin.attention_init
    assert indexer.FlashCompressedIndexer.forward is plugin.indexer_forward
    assert (
        plugin.attention_init.__vllm_sail_patch__[
            ATTENTION + ".HYV4FlashAttention.__init__"
        ]
        is init
    )
    assert (
        plugin.indexer_forward.__vllm_sail_patch__[
            INDEXER + ".FlashCompressedIndexer.forward"
        ]
        is forward
    )
    with pytest.raises(RuntimeError, match="already patched"):
        load_patch(PATCH)


def test_non_ppu_delegates_without_mutating_inputs(installed_patch):
    plugin, _, _, init, forward, _ = installed_patch
    init_args = tuple(object() for _ in range(6))
    forward_args = tuple(object() for _ in range(5))
    assert plugin.attention_init(*init_args) is init.return_value
    assert plugin.indexer_forward(*forward_args) is forward.return_value
    init.assert_called_once_with(*init_args)
    forward.assert_called_once_with(*forward_args)


def test_ppu_routes_through_bound_bodies(installed_patch):
    plugin, _, _, init, forward, platform = installed_patch
    platform.is_ppu = lambda: True
    plugin._ppu_attention_init = Mock()
    plugin._ppu_indexer_forward = Mock()
    init_args = tuple(object() for _ in range(6))
    forward_args = tuple(object() for _ in range(5))
    assert plugin.attention_init(*init_args) is plugin._ppu_attention_init.return_value
    assert (
        plugin.indexer_forward(*forward_args)
        is plugin._ppu_indexer_forward.return_value
    )
    plugin._ppu_attention_init.assert_called_once_with(*init_args)
    plugin._ppu_indexer_forward.assert_called_once_with(*forward_args)
    init.assert_not_called()
    forward.assert_not_called()


def _construction(capability, *, window=False):
    config = NS(
        layer_types=["window" if window else "sparse"],
        rope_for_layer=lambda _: {"rope_theta": 10000 if window else 10000000},
        hidden_size=3072,
        q_lora_rank=1024,
        kv_lora_rank=512,
        num_attention_heads=32,
        swa_num_attention_heads=64,
        qk_nope_head_dim=192,
        swa_qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        swa_qk_rope_head_dim=64,
        v_head_dim=256,
        swa_v_head_dim=256,
        gated_mla=True,
        learnable_sink=True,
        gating_type="elementwise",
        rms_norm_eps=1e-5,
        sandwich_norm=True,
        dsa_skip_attn_post_norm=False,
        sliding_window=512,
    )
    tensor = object()
    quant, cache = object(), object()
    vllm_config = NS(
        model_config=NS(max_model_len=32768), quant_config=quant, cache_config=cache
    )
    layer = NS(_force_sparse_mqa=Mock())
    mla = Mock(side_effect=lambda **kwargs: NS(**kwargs))
    namespace = {
        "nn": NS(Module=NS(__init__=lambda _: None)),
        "torch": NS(float32=object()),
        "deepcopy": deepcopy,
        "current_platform": NS(get_device_capability=lambda: capability),
        "SLIDING_ATTENTION": "window",
        "get_tensor_model_parallel_world_size": lambda: 8,
        "MergedColumnParallelLinear": Mock(),
        "ColumnParallelLinear": Mock(),
        "RowParallelLinear": Mock(),
        "RMSNorm": Mock(),
        "get_rope": Mock(),
        "hpc_gated_mla_supported": lambda *args: False,
        "FlashWindowIndexer": Mock(return_value=NS(topk_indices_buffer=tensor)),
        "FlashCompressedIndexer": Mock(return_value=NS(topk_indices_buffer=tensor)),
        "make_attention_sink": Mock(return_value=object()),
        "HYV4FlashMLAAttention": mla,
        "FlashSparseBackend": object(),
        "FlashSWABackend": object(),
    }
    return namespace, (
        layer,
        vllm_config,
        config,
        0,
        tensor,
        "model.layers.0.self_attn",
    )


@pytest.mark.parametrize("window", [False, True])
def test_m890_construction_keeps_sink_quantization_and_layer_backends(window):
    namespace, args = _construction(NS(major=8, minor=9), window=window)
    function(PATCH, "__init__", namespace)(*args)
    layer, vllm_config, *_ = args
    assert layer.num_local_heads == (8 if window else 4)
    assert layer.mla_attn.quant_config is vllm_config.quant_config
    assert layer.mla_attn.cache_config is vllm_config.cache_config
    assert layer.mla_attn.sinks is layer.learnable_sink_param
    assert layer.mla_attn.use_sparse is True
    assert (
        layer.mla_attn.attn_backend
        is namespace["FlashSWABackend" if window else "FlashSparseBackend"]
    )
    assert layer.mla_attn.sliding_window == (512 if window else None)
    layer._force_sparse_mqa.assert_called_once_with()


@pytest.mark.parametrize(
    "capability", [None, NS(major=8, minor=0), NS(major=9, minor=0)]
)
def test_other_ppu_devices_fail_before_backend_construction(capability):
    namespace, args = _construction(capability)
    with pytest.raises(NotImplementedError, match="M890"):
        function(PATCH, "__init__", namespace)(*args)
    namespace["HYV4FlashMLAAttention"].assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [("kv_lora_rank", 256), ("learnable_sink", False), ("gating_type", "scalar")],
)
def test_m890_admission_does_not_relax_architecture_constraints(field, value):
    namespace, args = _construction(NS(major=8, minor=9))
    setattr(args[2], field, value)
    with pytest.raises(ValueError):
        function(PATCH, "__init__", namespace)(*args)
    namespace["HYV4FlashMLAAttention"].assert_not_called()


@pytest.mark.upstream_source
def test_upstream_m890_gate_fails_before_the_patch(upstream_source_root):
    namespace, args = _construction(NS(major=8, minor=9))
    original = function(
        upstream_source_root / "vllm/models/hy_v4_flash/nvidia/attention.py",
        "HYV4FlashAttention.__init__",
        namespace,
    )
    with pytest.raises(NotImplementedError, match="Hopper or Blackwell"):
        original(*args)
    namespace["HYV4FlashMLAAttention"].assert_not_called()
    function(PATCH, "__init__", namespace)(*args)
    assert args[0].mla_attn.sinks is args[0].learnable_sink_param


@pytest.mark.upstream_source
def test_borrowed_constructor_changes_only_m890_admission(upstream_source_root):
    original = definition(
        upstream_source_root / "vllm/models/hy_v4_flash/nvidia/attention.py",
        "HYV4FlashAttention.__init__",
    )
    replacement = definition(ROOT / PATCH, "__init__")

    def gate(node):
        return isinstance(node, ast.If) and "capability is None" in ast.unparse(
            node.test
        )

    old_gate = next(i for i, node in enumerate(original.body) if gate(node))
    new_gate = next(i for i, node in enumerate(replacement.body) if gate(node))
    assert new_gate == old_gate
    replacement.body[new_gate] = deepcopy(original.body[old_gate])
    assert ast.dump(replacement, include_attributes=False) == ast.dump(
        original, include_attributes=False
    )


@pytest.mark.upstream_source
def test_indexpool_borrowed_body_preserves_pool_tail_and_selection(
    upstream_source_root,
):
    original = definition(
        upstream_source_root / "vllm/models/hy_v4_flash/nvidia/compressed_indexer.py",
        "FlashCompressedIndexer.forward",
    )
    replacement = definition(ROOT / PATCH, "forward")
    assert isinstance(replacement.body.pop(0), ast.ImportFrom)
    for i, node in enumerate(original.body):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "mqa_logits_mx_inputs"
        ):
            replacement.body[i] = deepcopy(node)
    original_loop = next(node for node in original.body if isinstance(node, ast.For))
    replacement_loop = next(
        node for node in replacement.body if isinstance(node, ast.For)
    )
    allowed = {"indices", "schedule", "logits"}

    def unchanged(loop):
        return [
            node
            for node in loop.body
            if not (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id in allowed for t in node.targets
                )
            )
        ]

    assert ast.dump(
        ast.Module(body=unchanged(replacement_loop), type_ignores=[])
    ) == ast.dump(ast.Module(body=unchanged(original_loop), type_ignores=[]))
    replacement.body[replacement.body.index(replacement_loop)] = deepcopy(original_loop)
    assert ast.dump(replacement, include_attributes=False) == ast.dump(
        original, include_attributes=False
    )


def test_indexpool_scoring_uses_fp8_geometry_without_casting_weights():
    body = definition(ROOT / PATCH, "forward")
    calls = [node for node in ast.walk(body) if isinstance(node, ast.Call)]
    metadata = next(
        node
        for node in calls
        if ast.unparse(node.func) == "sail_deep_gemm.get_paged_mqa_logits_metadata"
    )
    hint = next(kw.value for kw in metadata.keywords if kw.arg == "metadata_extra")
    assert ast.unparse(hint) == "(1, quant_q.shape[2], 128, quant_q.dtype)"
    score = next(
        node
        for node in calls
        if ast.unparse(node.func) == "sail_deep_gemm.fp8_paged_mqa_logits"
    )
    assert ast.unparse(score.args[0]) == "quant_q[begin:end]"
    assert ast.unparse(score.args[2]) == "weights[begin:end]"
    assert {kw.arg: ast.unparse(kw.value) for kw in score.keywords} == {
        "max_model_len": "width",
        "clean_logits": "False",
    }
    assert not any(
        ast.unparse(call.func) == "fp8_fp4_paged_mqa_logits" for call in calls
    )
