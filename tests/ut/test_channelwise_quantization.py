# SPDX-License-Identifier: Apache-2.0
"""Channelwise quantization matching against upstream fused-layer semantics."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from tests.support.source import ROOT, definition, function


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "relative,name",
    [
        (
            "vllm_sail/models/deepseek_v4/quant_config.py",
            "DeepseekV4FP8Config.get_quant_method",
        ),
        (
            "vllm_sail/patch/enhancement/mxfp4.py",
            "install._get_quant_method",
        ),
        (
            "vllm_sail/patch/enhancement/compressed_tensors_ppu.py",
            "install._is_fp8_channelwise_layer",
        ),
    ],
)
def test_channelwise_matching_with_upstream_fused_layers(
    upstream_source_root, relative, name
):
    matcher = function(
        upstream_source_root
        / "vllm/model_executor/layers/quantization/utils/quant_utils.py",
        "is_layer_skipped",
        {"MappingProxyType": dict},
    )
    node = definition(ROOT / relative, name)
    call = next(
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "is_layer_skipped"
        and any(
            isinstance(kw.value, ast.Attribute)
            and kw.value.attr == "fp8_channelwise_layers"
            for kw in n.keywords
        )
    )
    expression = compile(ast.Expression(call), relative, "eval")
    config = SimpleNamespace(
        fp8_channelwise_layers=["attn.wq_a", "attn.wkv"],
        packed_modules_mapping={"fused_wqa_wkv": ["wq_a", "wkv"]},
    )
    namespace = {"self": config, "is_layer_skipped": matcher}
    for prefix in (
        "model.layers.0.attn.fused_wqa_wkv",
        "model.mtp.1.attn.fused_wqa_wkv",
    ):
        namespace.update(prefix=prefix, layer_name=prefix)
        assert eval(expression, namespace)
    config.fp8_channelwise_layers = ["attn.unrelated"]
    assert not eval(expression, namespace)
    config.fp8_channelwise_layers = ["attn.wq_a"]
    with pytest.raises(ValueError, match="some but not all shards"):
        eval(expression, namespace)


@pytest.mark.parametrize(
    "tokens,groups,dim,rank", [(0, 1, 128, 64), (7, 8, 4096, 1024)]
)
def test_mega_int8_wo_a_consumes_integer_activation(tokens, groups, dim, rank, modules):
    """Device-free tests check layouts and call contracts; PPU experiments verify numerics separately."""
    calls = []

    class Tensor:
        def __init__(self, shape, dtype):
            self.shape, self.dtype, self.device = shape, dtype, "fake"
            self.ndim = len(shape)

        def numel(self):
            import math

            return math.prod(self.shape)

        def reshape(self, *shape):
            return Tensor(shape, self.dtype)

        def contiguous(self):
            return self

    def quant(*args, **kwargs):
        raise AssertionError("INT8 wo_a must not requantize activations")

    def einsum(a, sa, b, sb, out, equation, recipe):
        calls.append("einsum")
        assert a.shape == (tokens, groups, dim)
        assert sa.shape == (tokens, groups, 1)
        assert b.shape == (groups, rank, dim)
        assert sb.shape == (groups, rank, 1)
        assert out.shape == (tokens, groups, rank)
        assert equation == "bhr,hdr->bhd" and recipe == [1, 1, dim]

    torch = SimpleNamespace(
        int8="int8",
        float32="fp32",
        bfloat16="bf16",
        empty=lambda shape, *, dtype, device: Tensor(shape, dtype),
        ops=SimpleNamespace(vllm=SimpleNamespace(deepseek_v4_int8_einsum=einsum)),
    )
    modules("vllm._custom_ops", scaled_int8_quant=quant)
    modules("vllm_sail.models.deepseek_v4.ops.o_proj", deepseek_v4_int8_einsum=einsum)
    project = function(
        "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py",
        "_int8_grouped_wo_a",
        {"torch": torch},
    )
    o = Tensor((tokens, groups, dim), "int8")
    o_scale = Tensor((tokens, groups, 1), "fp32")
    w = Tensor((groups * rank, dim), "int8")
    s = Tensor((groups * rank, 1), "fp32")
    assert project(o, o_scale, w, s).shape == (tokens, groups, rank)
    assert calls == ([] if tokens == 0 else ["einsum"])
    with pytest.raises(AssertionError, match="INT8 wo_a"):
        project(Tensor(o.shape, "bf16"), o_scale, w, s)
    with pytest.raises(AssertionError, match="INT8 wo_a"):
        project(o, o_scale, Tensor(w.shape, "bf16"), s)
    with pytest.raises(AssertionError, match="INT8 wo_a"):
        project(o, o_scale, w, Tensor((groups * rank, 2), "fp32"))
