# SPDX-License-Identifier: Apache-2.0
"""Check TP collective ordering and projection capability without torch."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch


@pytest.fixture
def transport(modules):
    key = object()
    modules(
        "torch", bfloat16="bf16", uint8="u8", compiler=NS(is_compiling=lambda: False)
    )
    modules("vllm.logger", init_logger=lambda name: Mock())
    modules(
        "vllm.model_executor.layers.fusion.quant_activation",
        QuantizedActivation=NS,
        get_input_quant_key=lambda layer: layer.key,
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        kFp8DynamicTokenSym=key,
    )
    calls = []

    class Tensor:
        ndim = 2

        def __init__(self, dtype, rows, width):
            self.dtype = dtype
            self.shape = (rows, width)

        def view(self, *args):
            if args == (-1, 1):
                return self
            return Tensor(args[0], *self.shape)

        def __getitem__(self, index):
            return Tensor(self.dtype, index.stop, self.shape[1])

    def gather(x):
        calls.append((x.dtype, x.shape))
        return Tensor(x.dtype, 2 * x.shape[0], x.shape[1])

    modules("vllm.models.common.ops.sequence_parallel", sp_all_gather=gather)
    kernel = NS(
        input_quant_key=lambda: key,
        quant_fp8=Mock(return_value=(Tensor("fp8", 4, 16), Tensor("fp32", 4, 1))),
    )
    linear = NS(key=key, scheme=NS(fp8_linear=kernel))
    mod = load_patch("vllm_sail/model_executor/layers/sequence_parallel.py")
    return mod, Tensor("bf16", 4, 16), linear, kernel, calls


def test_local_quant_then_gather_trims_both_padded_outputs(transport):
    mod, x, linear, kernel, calls = transport
    qa = mod.gather_for_linear(x, 7, linear, 4)
    kernel.quant_fp8.assert_called_once_with(x)
    assert calls == [("u8", (4, 16)), ("fp32", (4, 1))]
    assert qa.data.shape == qa.orig_shape == (7, 16)
    assert qa.scale.shape == (7, 1)
    assert (qa.data.dtype, qa.orig_dtype, qa.quant_key) == ("fp8", "bf16", linear.key)


@pytest.mark.parametrize(
    "minimum,overrides",
    [
        (0, {}),
        (5, {}),
        (1, {"key": None}),
        (1, {"scheme": None}),
        (1, {"input_scale": 1}),
        (1, {"input_scale_ub": 2}),
    ],
)
def test_ineligible_gathers_bf16_once(transport, minimum, overrides):
    mod, x, linear, kernel, calls = transport
    vars(linear).update(overrides)
    out = mod.gather_for_linear(x, 7, linear, minimum)
    assert out.shape == (7, 16)
    assert calls == [("bf16", (4, 16))]
    kernel.quant_fp8.assert_not_called()


def test_transport_obeys_projection_capability_after_wrapping(transport):
    mod, x, linear, kernel, calls = transport
    kernel.input_quant_key = lambda: None
    mod.gather_for_linear(x, 7, linear, 1)
    assert calls == [("bf16", (4, 16))]
    kernel.quant_fp8.assert_not_called()


@pytest.mark.parametrize(
    "ppu,sp,minimum",
    [(False, True, 4), (True, False, 4), (True, True, 0), (True, True, 4)],
)
def test_minimax_decoder_only_changes_sp_attention_input(modules, ppu, sp, minimum):
    sentinel = object()

    def original(*args):
        return sentinel

    modules(
        "vllm.models.minimax_m3.nvidia.model",
        MiniMaxM3DecoderLayer=type(
            "Decoder", (), {"forward_after_input_norm": original}
        ),
        MiniMaxM3Model=type("Model", (), {"_init_fused_moe_finalize": original}),
        MiniMaxM3MoE=type("MoE", (), {"_init_mega_moe_experts": original}),
        MiniMaxM3MLP=type("MLP", (), {}),
        MiniMAXGemmaRMSNorm=type("Norm", (), {"forward": original}),
        GateLinear=original,
        _use_mega_moe=original,
        _supports_qkv_fused_epilogue=original,
        _maybe_init_gemm_rs=original,
        _bind_gemm_rs=original,
    )
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: ppu))
    modules("vllm_sail.envs", VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS=minimum)
    gather = Mock()
    modules(
        "vllm_sail.model_executor.layers.sequence_parallel", gather_for_linear=gather
    )
    patch = load_patch("vllm_sail/patch/enhancement/models/minimax_m3.py")
    pos, x, residual, updated = NS(shape=(7,)), object(), object(), object()
    decoder = NS(
        use_sequence_parallel=sp,
        self_attn=Mock(),
        post_attention_layernorm=Mock(return_value=(x, updated)),
        is_moe_layer=False,
        mlp=Mock(),
    )
    result = patch.forward_after_input_norm(decoder, pos, x, residual)
    if ppu and sp and minimum:
        gather.assert_called_once_with(x, 7, decoder.self_attn.qkv_proj, minimum)
        decoder.self_attn.assert_called_once_with(
            positions=pos, hidden_states=gather.return_value
        )
        decoder.post_attention_layernorm.assert_called_once_with(
            decoder.self_attn.return_value, residual
        )
        assert result == (decoder.mlp.return_value, updated)
    else:
        assert result is sentinel
        gather.assert_not_called()
