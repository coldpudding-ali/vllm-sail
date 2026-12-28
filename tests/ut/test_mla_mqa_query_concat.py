# SPDX-License-Identifier: Apache-2.0
"""In-place MLA MQA query concat patch: routing, numerics and registration.

The patch module imports its vLLM target at import time, so the CPU tests load
it against a fake ``vllm.model_executor.layers.attention.mla_attention``
module. The fake module's ``__dict__`` is also what ``bind_body`` hands the
copied body as globals, so ``torch`` and ``get_tp_group`` are injected there
per test.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

MODULE = (
    Path(__file__).parents[2] / "vllm_sail/patch/performance/mla_mqa_query_concat.py"
)
UPSTREAM = "vllm/model_executor/layers/attention/mla_attention.py"
UPSTREAM_MODULE = "vllm.model_executor.layers.attention.mla_attention"
TARGET = "MLAAttention._prepare_mqa_query"
FULL_TARGET = f"{UPSTREAM_MODULE}.{TARGET}"

# Kimi-K3.1-Pro TP8 shapes, shrunk: kv_lora_rank 512 -> 8, heads 12 -> 3.
B, N, P, L, R = 5, 3, 4, 8, 2


def _fake_tree_factory(monkeypatch):
    """Return a registrar that fakes ``name`` and every parent package.

    All entries are fresh modules created by this factory, so a real ``vllm``
    already imported by another test is never mutated, and trees that share a
    root share the fake root.
    """
    created: dict[str, types.ModuleType] = {}

    def register(name: str) -> types.ModuleType:
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            dotted = ".".join(parts[:depth])
            if dotted not in created:
                created[dotted] = types.ModuleType(dotted)
                monkeypatch.setitem(sys.modules, dotted, created[dotted])
                if depth > 1:
                    parent = created[".".join(parts[: depth - 1])]
                    setattr(parent, parts[depth - 1], created[dotted])
        return created[name]

    return register


@pytest.fixture
def concat_patch(monkeypatch, patch_utils_module):
    """Load the patch module against a fake upstream MLA module."""
    register = _fake_tree_factory(monkeypatch)
    logger = register("vllm.logger")
    logger.init_logger = logging.getLogger
    platforms = register("vllm.platforms")
    platforms.current_platform = NS(is_ppu=lambda: True)
    kv_cache_interface = register("vllm.v1.kv_cache_interface")
    kv_cache_interface.is_quantized_kv_cache = lambda dtype: dtype != "auto"
    upstream = register(UPSTREAM_MODULE)

    calls = []

    def original(self, mqa_q, qrep_decode, fused_q_heads=None):
        calls.append((self, mqa_q, qrep_decode, fused_q_heads))
        return ("upstream", mqa_q)

    upstream.MLAAttention = type(
        "MLAAttention", (), {TARGET.rsplit(".", 1)[-1]: original}
    )
    upstream.is_quantized_kv_cache = kv_cache_interface.is_quantized_kv_cache
    monkeypatch.setitem(sys.modules, "vllm_sail.patch.utils", patch_utils_module)

    spec = importlib.util.spec_from_file_location("_test_mla_mqa_query_concat", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return NS(
        module=module,
        upstream=upstream,
        platforms=platforms,
        original=original,
        calls=calls,
        utils=patch_utils_module,
    )


def _layer(**overrides):
    layer = NS(
        qk_nope_head_dim=P,
        qk_rope_head_dim=R,
        kv_lora_rank=L,
        kv_cache_dtype="auto",
        q_pad_num_heads=None,
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_amx_bmm_enabled=False,
        kv_b_proj=NS(),
        W_UK_T=None,
        W_UK_T_dcp_qrep=None,
        impl=NS(supports_quant_query_input=False, dcp_world_size=1),
        dcp_manager=None,
        use_pcp=False,
        lora=[],
    )
    layer._apply_lora_projection = lambda *args, **kw: layer.lora.append((args, kw))
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def test_install_replaces_target_and_records_the_original(concat_patch):
    module, upstream, utils = (
        concat_patch.module,
        concat_patch.upstream,
        concat_patch.utils,
    )
    installed = upstream.MLAAttention._prepare_mqa_query
    assert installed is module._prepare_mqa_query
    marker = getattr(installed, "__vllm_sail_patch__", None)
    assert marker is not None and marker[FULL_TARGET] is concat_patch.original
    assert module._upstream_prepare_mqa_query is concat_patch.original

    (record,) = [r for r in utils.PATCH_REGISTRY if r.target == FULL_TARGET]
    assert record.kind == "class" and not record.was_missing
    assert "torch.cat" in record.reason and "returns a Tensor" in record.remove_when


def test_reapplication_is_rejected(concat_patch):
    with pytest.raises(RuntimeError, match="already patched"):
        concat_patch.utils.patch(
            UPSTREAM_MODULE, TARGET, reason="test", remove_when="test"
        )(lambda self, mqa_q, qrep_decode: None)


def test_delegates_to_upstream_off_ppu(concat_patch):
    concat_patch.platforms.current_platform.is_ppu = lambda: False
    layer, q = _layer(), object()
    result = concat_patch.upstream.MLAAttention._prepare_mqa_query(layer, q, True, 64)
    assert result == ("upstream", q)
    assert concat_patch.calls == [(layer, q, True, 64)]


@pytest.mark.parametrize(
    "override",
    [
        {"fused_q_heads": 64},
        {"is_aiter_triton_fp4_bmm_enabled": True},
        {"is_aiter_triton_fp8_bmm_enabled": True},
        {"is_amx_bmm_enabled": True},
        {"q_pad_num_heads": 64},
        {"kv_cache_dtype": "fp8_ds_mla"},
        {"kv_b_proj": NS(apply_mla_absorbed_kv_b_lora=lambda *a, **k: None)},
    ],
)
def test_delegates_to_upstream_on_every_other_path(concat_patch, override):
    override = dict(override)
    fused_q_heads = override.pop("fused_q_heads", None)
    layer, q = _layer(**override), object()
    if override.get("kv_cache_dtype"):
        layer.impl.supports_quant_query_input = True
    result = concat_patch.upstream.MLAAttention._prepare_mqa_query(
        layer, q, False, fused_q_heads
    )
    assert result == ("upstream", q)
    assert len(concat_patch.calls) == 1


def test_eligibility_rule_follows_upstream_branches():
    applies = function(
        MODULE,
        "_in_place_concat_applies",
        {"is_quantized_kv_cache": lambda dtype: dtype != "auto"},
    )
    assert applies(_layer(), None)
    # fp8 KV with a bf16-query impl (PPU FlashMLA sparse) is still eligible.
    assert applies(_layer(kv_cache_dtype="fp8_ds_mla"), None)
    assert not applies(
        _layer(
            kv_cache_dtype="fp8_ds_mla",
            impl=NS(supports_quant_query_input=True, dcp_world_size=1),
        ),
        None,
    )


def _torch_case(upstream_module, **overrides):
    """Layer with random weights; ``upstream_module`` receives the body globals."""
    torch = pytest.importorskip("torch")
    if upstream_module is not None:
        upstream_module.torch = torch
    layer = _layer(**overrides)
    layer.W_UK_T = torch.randn(N, P, L)
    layer.W_UK_T_dcp_qrep = torch.randn(N, P, L)
    q = torch.randn(B, N, P + R)
    return torch, layer, q


def _expected(torch, layer, q, qrep_decode):
    weight = layer.W_UK_T_dcp_qrep if qrep_decode else layer.W_UK_T
    nope = torch.bmm(q[..., :P].transpose(0, 1), weight).transpose(0, 1)
    return torch.cat((nope, q[..., P:]), dim=-1)


def _check_in_place(torch, layer, q, qrep_decode, result):
    assert isinstance(result, torch.Tensor)
    assert result.shape == (B, N, L + R) and result.is_contiguous()
    torch.testing.assert_close(result, _expected(torch, layer, q, qrep_decode))
    ((args, kwargs),) = layer.lora
    assert kwargs == {"is_query": True}
    assert args[0].shape == (N, B, P)
    assert args[1].shape == (B, N, L) and args[1].stride(1) == L + R


@pytest.mark.requires_runtime
@pytest.mark.parametrize("qrep_decode", [False, True])
def test_in_place_path_returns_one_contiguous_tensor(concat_patch, qrep_decode):
    torch, layer, q = _torch_case(concat_patch.upstream)
    result = concat_patch.upstream.MLAAttention._prepare_mqa_query(
        layer, q, qrep_decode, None
    )
    _check_in_place(torch, layer, q, qrep_decode, result)
    assert not concat_patch.calls


@pytest.mark.requires_runtime
@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("use_pcp", [False, True])
def test_dcp_communication_is_deferred_to_the_caller(concat_patch, pcp_size, use_pcp):
    torch, layer, q = _torch_case(
        concat_patch.upstream,
        impl=NS(
            supports_quant_query_input=False, dcp_world_size=2, pcp_world_size=pcp_size
        ),
        dcp_manager=NS(query_gather=lambda _: pytest.fail("premature DCP gather")),
    )
    layer.use_pcp = use_pcp
    concat_patch.upstream.get_tp_group = lambda: pytest.fail("premature TP gather")
    result = concat_patch.upstream.MLAAttention._prepare_mqa_query(layer, q, False)
    _check_in_place(torch, layer, q, False, result)


@pytest.mark.upstream_source
@pytest.mark.parametrize("qrep_decode", [False, True])
def test_matches_upstream_absorb(upstream_source_root, qrep_decode):
    """Same numerics as upstream on the rewritten path; upstream hands back a tuple."""
    torch, layer, q = _torch_case(None)
    namespace = {
        "torch": torch,
        "is_quantized_kv_cache": lambda dtype: dtype != "auto",
    }
    upstream = function(upstream_source_root / UPSTREAM, TARGET, namespace)
    nope, pe = upstream(layer, q, qrep_decode)
    in_place = function(MODULE, "_prepare_mqa_query_in_place", namespace)
    result = in_place(layer, q, qrep_decode)
    assert isinstance(nope, torch.Tensor) and isinstance(pe, torch.Tensor)
    torch.testing.assert_close(result[..., :L], nope)
    torch.testing.assert_close(result[..., L:], pe)
    # Upstream hands back the two parts that every caller concatenates.
    assert nope.shape == (B, N, L) and pe.shape == (B, N, R)


@pytest.mark.upstream_source
def test_upstream_still_hands_back_the_unconcatenated_tuple(upstream_source_root):
    """The patch is dead code once upstream returns the finished query itself."""
    source = (upstream_source_root / UPSTREAM).read_text()
    assert "mqa_q = (mqa_ql_nope, mqa_q_pe)" in source
    assert "torch.cat(mqa_q, dim=-1)" in source


def test_platform_is_only_touched_inside_the_bodies():
    """Patch modules must not resolve the platform at import time."""
    tree = ast.parse(MODULE.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        for call in ast.walk(node):
            if isinstance(call, ast.Attribute) and call.attr == "is_ppu":
                raise AssertionError(
                    f"module-scope platform access at line {call.lineno}"
                )
