# SPDX-License-Identifier: Apache-2.0
"""Check the registered platform guard before NVIDIA-only initialization."""

from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch


@pytest.mark.parametrize("ppu", [False, True])
def test_registered_finalize_retains_ordinary_ppu_path(modules, ppu):
    calls = []
    result = object()

    class Model:
        def _init_fused_moe_finalize(self, config):
            if ppu:
                raise ModuleNotFoundError("NVIDIA-only dependency", name="quack")
            calls.append((self, config))
            return result

    def unavailable(*args, **kwargs):
        raise AssertionError("This finalize case must not enter MLP, GEMM-RS, or norm")

    modules(
        "vllm.models.minimax_m3.nvidia.model",
        GateLinear=unavailable,
        _use_mega_moe=unavailable,
        MiniMaxM3MoE=type("MoE", (), {"_init_mega_moe_experts": unavailable}),
        MiniMaxM3Model=Model,
        MiniMaxM3DecoderLayer=type(
            "Decoder", (), {"forward_after_input_norm": unavailable}
        ),
        MiniMaxM3MLP=type("MLP", (), {}),
        MiniMAXGemmaRMSNorm=type("Norm", (), {"forward": unavailable}),
        _supports_qkv_fused_epilogue=lambda attn: False,
        _maybe_init_gemm_rs=unavailable,
        _bind_gemm_rs=unavailable,
    )
    modules(
        "vllm.model_executor.layers.linear",
        MinimaxM3QKVParallelLinearWithIndexer=type(
            "IndexedQKV", (), {"__init__": unavailable}
        ),
    )
    modules(
        "vllm.platforms", current_platform=NS(is_ppu=lambda: ppu, is_cuda=lambda: True)
    )
    load_patch("vllm_sail/patch/enhancement/models/minimax_m3.py")
    instance, config = Model(), object()
    instance.fuse_final_norm_allreduce = True
    actual = instance._init_fused_moe_finalize(config)
    assert actual is (None if ppu else result)
    assert calls == ([] if ppu else [(instance, config)])
    assert instance.fuse_final_norm_allreduce is True
