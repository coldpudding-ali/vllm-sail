# SPDX-License-Identifier: Apache-2.0
import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize(
    "rows,width",
    [(0, 128), (1, 128), (512, 1280), (2049, 2304), (4096, 5120), (2048, 4096)],
)
@pytest.mark.parametrize("fused", [False, True])
def test_bounded_row_quant_matches_vllm(rows, width, fused):
    import torch
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import (
        can_row_quant,
        row_quant_fp8,
    )

    current_platform.import_kernels()
    torch.manual_seed(42)
    x = torch.randn(
        rows, width * (2 if fused else 1), dtype=torch.bfloat16, device="cuda"
    )
    limit = 10.0 if fused else None
    assert can_row_quant(x, fused=fused)
    upper = torch.tensor(1.357, dtype=torch.float32, device="cuda")
    if rows == 0:
        for bound in (None, upper):
            quant, scale = row_quant_fp8(x, bound, swiglu_limit=limit)
            assert quant.shape == (0, width) and quant.dtype == torch.float8_e4m3fn
            assert scale.shape == (0, 1) and scale.dtype == torch.float32
        return
    x.mul_(5)
    x[0, 0::8] = -0.0
    if rows > 1:
        x[1].zero_()
    if rows > 2:
        x[2].fill_(1e-8)
    ref = x
    if fused:
        ref = x.new_empty((rows, width))
        torch.ops._C.silu_and_mul_with_clamp(ref, x, limit, 1.0, 0.0)
    expected, expected_scale = ops.scaled_fp8_quant(
        ref, scale_ub=upper, use_per_token_if_dynamic=True
    )
    quant, scale = row_quant_fp8(x, upper, swiglu_limit=limit)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "width,limit,warmup",
    [(8192, None, False), (4096, None, True), (2304, None, True), (2304, 6.13, True)],
    ids=["cold-aiu", "aiu", "pipeline", "fused"],
)
def test_row_quant_graph_replay(width, limit, warmup):
    import torch
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import (
        can_row_quant,
        row_quant_fp8,
    )

    current_platform.import_kernels()
    # Cross the persistent threshold even when the device SM count changes.
    rows = 16 * torch.cuda.get_device_properties(0).multi_processor_count + 1
    fused = limit is not None
    x = torch.zeros(
        rows, width * (2 if fused else 1), device="cuda", dtype=torch.bfloat16
    )
    assert can_row_quant(x, fused=fused)
    if not fused and width % 1024 == 0:
        assert x.data_ptr() % 128 == 0
    if warmup:
        row_quant_fp8(x, swiglu_limit=limit)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = row_quant_fp8(x, swiglu_limit=limit)
    x.normal_()
    graph.replay()
    expected, scales = row_quant_fp8(x, swiglu_limit=limit)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(s, scales)
    if not fused:
        # Cross-check the final partial CTA against the independent small batch.
        small, small_scale = row_quant_fp8(x[-3:])
        assert torch.equal(q[-3:].view(torch.uint8), small.view(torch.uint8))
        assert torch.equal(s[-3:], small_scale)


def test_row_quant_fullgraph_dispatch():
    import torch

    from vllm_sail._custom_ops import can_row_quant, row_quant_fp8

    def quantize(x):
        assert can_row_quant(x)
        return row_quant_fp8(x)

    x = torch.randn((128, 5120), dtype=torch.bfloat16, device="cuda")
    assert not can_row_quant(x[:, ::2])
    assert not can_row_quant(x[:, :127].contiguous())
    q, s = torch.compile(quantize, backend="eager", fullgraph=True)(x)
    expected, scales = quantize(x)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(s, scales)


@pytest.mark.parametrize(
    "rows,width", [(32, 5120), (512, 1280), (625, 5120), (1025, 8192)]
)
def test_dense_sglang_rounding(rows, width):
    import torch
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import row_quant_fp8

    current_platform.import_kernels()
    torch.manual_seed(1209)
    x = torch.randn((rows, width), device="cuda").bfloat16()
    x[0].zero_()
    x[0, ::2] = -0.0
    x[1].fill_(1e-8)
    # Round the two divisions separately to FP32, including SGLang's zero row.
    maximum = x.float().abs().amax(dim=1, keepdim=True)
    scale = (maximum.double() / 448).float()
    inv = torch.where(scale == 0, 0, scale.double().reciprocal().float())
    expected = (x.float() * inv).to(torch.float8_e4m3fn)
    q, s = row_quant_fp8(x)
    assert torch.equal(s.view(torch.int32), scale.view(torch.int32))
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))


def test_fused_sglang_scale_floor():
    import torch
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import row_quant_fp8

    current_platform.import_kernels()
    x = torch.zeros((2, 4608), device="cuda", dtype=torch.bfloat16)
    x[1, :2304] = 1
    x[1, 2304:] = 20
    q, s = row_quant_fp8(x, swiglu_limit=10)
    a = torch.tensor(1.0, device="cuda").sigmoid().bfloat16()
    product = (a * 10).bfloat16()
    maxima = torch.stack([product.new_zeros(()), product]).float().clamp_min(1e-10)
    scale = maxima * (1.0 / 448.0)
    assert torch.equal(s[:, 0].view(torch.int32), scale.view(torch.int32))
    assert torch.all(q[0].float() == 0)
    assert torch.all(q[1].float() == 448)


def test_fp8_and_punica_registered_together():
    import torch
    from vllm.platforms import current_platform

    from vllm_sail import _custom_ops as ops

    current_platform.import_kernels()
    assert ops.ensure_lora_ops_initialized()
    assert ops._row_quant_available()
    for name in (
        "top_k_per_row_prefill_bf16",
        "step5_dsa_selector_v2",
        "step5_uniform_random",
        "step5_dsa_native_prefill",
        "step5_dsa_native_decode",
        "step5_dsa_fp8_prefill",
    ):
        assert hasattr(torch.ops._ppu_C, name), name


def test_unbounded_shared_expert_down_projection(monkeypatch, record_property):
    """Compare the same channelwise DeepGEMM projection with fusion off and on."""
    from types import SimpleNamespace

    import torch

    import vllm_sail

    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "1")
    monkeypatch.setenv("VLLM_SAIL_DENSE_BACKEND", "deepgemm")
    monkeypatch.setenv("VLLM_SAIL_OPT_PER_TOKEN_FP8", "0")
    monkeypatch.setenv("VLLM_SAIL_FUSE_SHARED_SILU_FP8", "1")
    vllm_sail.register_out_of_tree()
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4MLP
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_sail.model_executor.kernels.linear.scaled_mm.ppu import (
        PPUDeepGemmFP8ScaledMMLinearKernel,
    )
    from vllm_sail.models.deepseek_v4.quant_config import DeepseekV4FP8Config

    current_platform.import_kernels()
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    config = VllmConfig()
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    config.compilation_config.custom_ops = ["all"]
    width, hidden = 2304, 512
    generator = torch.Generator().manual_seed(641)
    gate_up = torch.randn(32, 2 * width, generator=generator).mul_(4).bfloat16()
    gate_up[0].zero_()
    gate_up[1, :width] = 1
    gate_up[1, width:] *= 1e-10
    # Adjacent BF16 values on either side of both clamp boundaries.
    edge = torch.tensor([6.125, 6.15625, -6.125, -6.15625], dtype=torch.bfloat16)
    gate_up[2, :width] = edge.repeat_interleave(width // 4)
    gate_up[2, width:] = edge.repeat(width // 4)
    gate_up = gate_up.cuda()
    weights = torch.randint(-4, 5, (hidden, width), generator=generator).float()
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
        torch.inference_mode(),
    ):
        mlp = DeepseekV4MLP(
            hidden,
            width,
            "silu",
            swiglu_limit=6.13,
            quant_config=DeepseekV4FP8Config(fp8_channelwise_layers=["shared_experts"]),
            is_sequence_parallel=True,
            prefix="model.layers.0.ffn.shared_experts",
        )
        # Inject exact clamp inputs while keeping the real activation and down_proj.
        monkeypatch.setattr(mlp.gate_up_proj, "forward", lambda x: (x, None))
        down = mlp.down_proj
        down.weight.copy_(weights.cuda().to(down.weight.dtype))
        down.weight_scale.copy_(
            torch.linspace(0.005, 0.01, hidden, dtype=torch.float32)[:, None]
        )
        down.quant_method.process_weights_after_loading(down)
        assert isinstance(down.scheme.fp8_linear, PPUDeepGemmFP8ScaledMMLinearKernel)
        assert getattr(down, "input_scale_ub", None) is None
        fused_inputs = []
        down.register_forward_pre_hook(
            lambda _, args: fused_inputs.append(
                isinstance(args[0], QuantizedActivation)
            )
        )
        monkeypatch.setenv("VLLM_SAIL_FUSE_SHARED_SILU_FP8", "0")
        reference = mlp(gate_up).float()
        monkeypatch.setenv("VLLM_SAIL_FUSE_SHARED_SILU_FP8", "1")
        actual = mlp(gate_up).float()

    assert fused_inputs == [False, True]
    assert actual.shape == reference.shape == (32, hidden)
    error = actual - reference
    # The unfused scale floor can round an entire tiny row to zero.
    relative = error[2:].norm(dim=1) / reference[2:].norm(dim=1)
    record_property("max_row_relative_l2", relative.max().item())
    record_property("max_absolute_error", error.abs().max().item())
    record_property("near_zero_max_absolute_error", error[1].abs().max().item())
    assert torch.count_nonzero(reference[0]) == torch.count_nonzero(actual[0]) == 0
    assert torch.count_nonzero(actual[1]) > 0
    assert error[1].abs().max().item() <= 1e-8
    assert relative.max().item() <= 0.05
