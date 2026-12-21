# SPDX-License-Identifier: Apache-2.0
"""Tier A activation loading and numerical checks on a real PPU."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.ppu


@pytest.fixture(scope="module")
def ppu_runtime():
    import torch

    import vllm_sail
    from vllm_sail.native.extensions import import_kernels

    # Run before vLLM imports: preserve the actual extension error if the wheel
    # is missing, shadowed by a checkout, or incompatible with SAIL torch/SDK.
    print(f"vllm-sail source: {vllm_sail.__file__}")
    import_kernels(strict=True)

    from vllm.platforms import current_platform

    assert current_platform.device_name == "ppu", current_platform
    current_platform.import_kernels()
    return torch


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("shape", [(1, 64), (7, 130), (32, 4096)])
def test_silu_and_mul(ppu_runtime, dtype_name, shape):
    torch = ppu_runtime

    tokens, hidden = shape
    dtype = getattr(torch, dtype_name)
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(
        (tokens, hidden * 2), device="cuda", dtype=dtype, generator=generator
    )
    out = torch.empty((tokens, hidden), device=x.device, dtype=dtype)
    reference = (
        torch.nn.functional.silu(x[:, :hidden].float()) * x[:, hidden:].float()
    ).to(dtype)

    # vLLM's SiluAndMul binds this op directly; current vLLM has no
    # vllm._custom_ops.silu_and_mul Python wrapper.
    torch.ops._C.silu_and_mul(out, x)
    torch.cuda.synchronize()
    tolerance = {"float16": 2e-3, "bfloat16": 2e-2, "float32": 1e-5}[dtype_name]
    torch.testing.assert_close(out, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "quant,act",
    [
        ("BF16", "SILU"),
        ("BF16", "SITU"),
        ("BF16", "SWIGLUOAI_UNINTERLEAVE"),
        ("FP8_CHANNEL", "SWIGLUOAI_UNINTERLEAVE"),
        ("INT8_CHANNEL", "SILU"),
    ],
)
def test_masked_activation_replay(ppu_runtime, monkeypatch, quant, act):
    """Replay with new counts, empty experts, skew and NaN padding."""
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )

    from vllm_sail.model_executor.layers.fused_moe.experts import (
        batched_deep_gemm_moe as moe,
    )

    torch = ppu_runtime
    monkeypatch.setenv("VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT", "1")
    activation = getattr(MoEActivation, act)
    if (
        not moe._masked_act_quant_available(quant)
        or moe._masked_activation_mode(activation) is None
    ):
        pytest.skip(f"installed DeepGEMM/device lacks masked {act} with {quant}")
    config = ApplyMoEActivationConfig(
        activation_situ_beta=2.0, activation_situ_linear_beta=-1.0
    )
    if act == "SWIGLUOAI_UNINTERLEAVE":
        config = ApplyMoEActivationConfig(alpha=1.702, beta=1.0, clamp_limit=2.0)
    x = torch.empty((3, 5, 512), device="cuda", dtype=torch.bfloat16)
    x.zero_()
    generator = torch.Generator(device="cuda").manual_seed(8)
    counts = torch.tensor([1, 0, 2], dtype=torch.int32, device="cuda")

    def run():
        return moe._try_masked_activation(x, counts, 1, activation, config, quant)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run() is not None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for sizes in ([0, 2, 5], [5, 0, 1]):
        counts.copy_(torch.tensor(sizes, dtype=counts.dtype, device=x.device))
        valid = torch.arange(5, device=x.device)[None, :] < counts[:, None]
        x.normal_(generator=generator)
        x[:, 0].zero_()
        if quant == "INT8_CHANNEL":
            # A scale of 32 makes the half-integer ties exactly representable.
            x[:, 1, :256].fill_(32)
            x[:, 1, 256:].zero_()
            x[:, 1, 256:262] = torch.tensor(
                [127, 1.5, -1.5, 2.5, 3.5, -3.5], device=x.device
            )
            x[:, 2].fill_(1e-8)
        x[~valid] = float("nan")
        graph.replay()
        if quant == "BF16":
            ref = moe.silu_mul_deep_gemm(
                x,
                counts,
                swiglu_limit=config.clamp_limit,
                alpha=config.alpha,
                beta=config.beta,
                is_situ=act == "SITU",
                situ_beta=2.0,
            )
            torch.testing.assert_close(result[valid], ref[valid], rtol=0.01, atol=1e-5)
            continue
        values, scales = result
        gate, up = x.float().chunk(2, -1)
        if config.clamp_limit is not None:
            gate, up = gate.clamp(max=2.0), up.clamp(-2.0, 2.0)
        y = (gate * torch.sigmoid(config.alpha * gate) * (up + config.beta))[valid]
        qmax = 127 if quant == "INT8_CHANNEL" else 448
        ref_scale = y.abs().amax(-1, keepdim=True).clamp_min(1e-10) / qmax
        torch.testing.assert_close(scales[valid], ref_scale, rtol=2e-5, atol=1e-12)
        if quant == "INT8_CHANNEL":
            torch.testing.assert_close(
                values.float()[valid], y / ref_scale, rtol=0, atol=0.501
            )
            idx = sizes.index(5)
            assert values[idx, 1, :6].tolist() == [127, 2, -2, 2, 4, -4]
            legacy, _ = moe.int8_persistent_masked_m_silu_mul_quant(
                x, counts, group_size=256
            )
            legacy_codes = legacy[idx, 1, :6].tolist()
            print("Triton INT8 tie codes", legacy_codes)
            assert legacy_codes in ([127, 1, -1, 2, 3, -3], [127, 2, -2, 2, 4, -4])
        else:
            torch.testing.assert_close(
                values.float()[valid], y / ref_scale, rtol=0.063, atol=0.001
            )


def test_m890_masked_fp8_gemm_uses_full_row_scales(ppu_runtime):
    """Identity weights isolate the row and column scales applied by GEMM2."""
    from vllm_sail.utils.deep_gemm import (
        fp8_m_grouped_gemm_nt_masked,
        has_deep_gemm_api,
        is_ppu_15,
    )

    if not is_ppu_15() or not has_deep_gemm_api("fp8_m_grouped_gemm_nt_masked"):
        pytest.skip("requires masked FP8 GEMM on Zhenwu M890")
    torch = ppu_runtime
    counts = torch.tensor([3, 11], device="cuda", dtype=torch.int32)
    a = torch.ones((2, 128, 256), device="cuda").to(torch.float8_e4m3fn)
    w = torch.eye(256, device="cuda").repeat(2, 1, 1).to(torch.float8_e4m3fn)
    # Exactly representable, non-power-of-two factors on both sides.
    rows = torch.full((2, 128, 1), 0.375, device="cuda", dtype=torch.float32)
    rows[:, 1::2] = 0.625
    cols = torch.full((2, 256, 1), 0.75, device="cuda", dtype=torch.float32)
    out = torch.empty_like(a, dtype=torch.bfloat16)
    fp8_m_grouped_gemm_nt_masked((a, rows), (w, cols), out, counts, 16)
    valid = torch.arange(128, device="cuda")[None, :] < counts[:, None]
    expected = rows * cols.transpose(1, 2)
    torch.testing.assert_close(out.float()[valid], expected[valid], rtol=0, atol=0)


def test_masked_mxfp4_gate_rounding_boundary(ppu_runtime):
    from vllm_sail.model_executor.layers.fused_moe.experts import (
        batched_deep_gemm_moe as moe,
    )

    if not moe.is_ppu_15():
        pytest.skip("requires Zhenwu M890 MXFP4")
    torch = ppu_runtime
    x = torch.zeros((1, 1, 128), device="cuda", dtype=torch.bfloat16)
    x[0, 0, :2] = 2.0
    x[0, 0, 64:66] = torch.tensor([3.40625, 0.375], device=x.device)
    counts = torch.ones(1, device=x.device, dtype=torch.int32)
    codes, scales = moe.silu_mul_mxfp4_quant_masked(x, counts)
    # BF16 gate rounding keeps the maximum below six. A scale of two would
    # instead dequantize the second value to 1.0.
    assert scales.item() & 0xFF == 127
    assert codes[0, 0, 0].item() == 0x17  # low nibble 6.0, high nibble 0.5
