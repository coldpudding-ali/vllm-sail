# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic MXFP4/FP8 on real M890/TP groups, without checkpoint validation."""

from dataclasses import replace

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.fixture
def moe_module(inkling2_runtime):
    from vllm_sail.models.inkling2 import moe

    return moe


@pytest.fixture(params=["w4a4", "w4a16"])
def moe_mode(request, inkling2_runtime, monkeypatch):
    if request.param == "w4a16":
        monkeypatch.setattr(
            inkling2_runtime,
            "kernel_config",
            replace(inkling2_runtime.kernel_config, moe_backend="ppu_deep_gemm_w4a16"),
        )
    else:
        assert inkling2_runtime.kernel_config.moe_backend == "auto"
    return request.param


def _config(**overrides):
    from vllm.models.inkling2.configs import Inkling2ModelConfig

    return Inkling2ModelConfig(
        **{
            "n_routed_experts": 16,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "hidden_size": 256,
            "intermediate_size": 128,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            **overrides,
        }
    )


def _make_moe(
    module, *, device=None, prefix="model.layers.0.mlp", quant_config=None, **config
):
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    with torch.device(device or f"cuda:{torch.cuda.current_device()}"):
        layer = module.PPUInkling2MoE(
            _config(**config), prefix, (2, 4), quant_config=quant_config
        )
    assert layer.experts.ep_rank == get_tensor_model_parallel_rank()
    assert layer.experts.ep_size == get_tensor_model_parallel_world_size()
    return layer


@pytest.fixture
def fp8_quant_config(inkling2_runtime):
    from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig

    return PPUInkling2MixedConfig.from_config(
        {
            "quant_method": "mxfp4",
            "fp8_channelwise_layers": ["model.llm.layers.20.mlp.experts"],
        }
    )


@pytest.fixture
def fp8_layer(moe_module, moe_mode, fp8_quant_config):
    layer = _make_moe(
        moe_module,
        prefix="model.layers.20.mlp",
        quant_config=fp8_quant_config,
        hidden_size=2304,
        intermediate_size=1152,
    )
    assert layer.experts.weight_format == "fp8"
    assert layer.experts.backend == moe_mode
    return layer


def _unpack_mxfp4(packed, scales):
    import torch

    values = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = packed.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    sign = torch.where(values & 8 != 0, -1.0, 1.0)
    scale = torch.pow(2.0, scales.float() - 127).repeat_interleave(32, dim=-1)
    return levels[(values & 7).long()] * sign * scale


def _situ_reference(gate_up, gamma):
    import torch

    gate, up = gate_up.float()[..., 0::2], gate_up.float()[..., 1::2]
    sigmoid = torch.sigmoid(gate)
    gate = 4.0 * torch.tanh(gate / 4.0)
    up = 25.0 * torch.tanh(up / 25.0)
    return (((gate * sigmoid) * up) * gamma[:, None]).to(torch.bfloat16)


def _activation_reference(x, mode):
    if mode == "w4a16":
        return x
    groups = x.float().unflatten(-1, (-1, 32))
    scale = (groups.abs().amax(dim=-1, keepdim=True) / 6).log2().ceil().exp2()
    scale = scale.clamp_min(2.0**-127)
    # argmin resolves ties in favor of even E2M1 codes.
    levels = groups.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
    distance = ((groups.abs() / scale).unsqueeze(-1) - levels).abs()
    return (levels[distance.argmin(dim=-1)] * groups.sign() * scale).flatten(-2)


def _sparse_a2_reference(x, gamma, mode):
    a1 = _activation_reference(x, mode).repeat_interleave(8, dim=0)
    gate_up = x.new_zeros((a1.shape[0], 256))
    gate_up[:, :2] = a1[:, :2]
    return _activation_reference(_situ_reference(gate_up, gamma), mode)[:, :1]


def _load_sparse_experts(layer):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    experts = layer.experts
    for name, (n, k) in zip(("w13", "w2"), experts.shapes, strict=True):
        weight = torch.zeros(
            (experts.num_experts * experts.ep_size, n, k // 2),
            dtype=torch.uint8,
            device="cpu",
        )
        if name == "w13":
            weight[:, 0, 0] = 0x02
            weight[:, 1, 0] = 0x20
        else:
            weight[:, :, 0] = 0x02
        scale = torch.full(
            (*weight.shape[:-1], k // 32), 127, dtype=torch.uint8, device="cpu"
        )
        for suffix, source in (("weight", weight), ("weight_scale", scale)):
            param = getattr(experts, f"{name}_{suffix}")
            param.weight_loader(param, source)
    finalize_model_weights(layer)


def _fp8_activation_reference(x):
    import torch

    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) * (1 / 448)
    return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


def _load_sparse_fp8_experts(layer):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    experts = layer.experts
    total = experts.num_experts * experts.ep_size
    sources = {}
    for name, (n, k) in zip(("w13", "w2"), experts.shapes, strict=True):
        weight = torch.zeros((total, n, k), dtype=torch.float8_e4m3fn, device="cpu")
        e = torch.arange(total, device="cpu")[:, None]
        rows = torch.arange(n, device="cpu")[None, :]
        scale = (2.0 ** ((e + rows) % 3 - 1)).float().unsqueeze(-1)
        if name == "w13":
            weight[:, 0, 0], weight[:, 1, 1] = 1, 1
            weight[:, 2, 0], weight[:, 3, 1] = -2, -1
        else:
            values = ((e + rows) % 7 + 1).float()
            values *= torch.where(rows % 4 < 2, 1, -1)
            weight[:, :, 0] = torch.where(rows % 2 == 0, values, 0).to(weight.dtype)
            weight[:, :, 1] = torch.where(rows % 2 == 1, values, 0).to(weight.dtype)
        for suffix, source in (("weight", weight), ("weight_scale", scale)):
            param = getattr(experts, f"{name}_{suffix}")
            param.weight_loader(param, source)
        sources[name] = (weight[:, :, :2].float(), scale)
    finalize_model_weights(layer)
    return sources


def _fp8_sparse_reference(x, ids, gamma, sources, start, local_e):
    import torch

    indices = ids.reshape(-1).clamp_min(0).long() + start
    a1 = _fp8_activation_reference(x).repeat_interleave(8, dim=0)
    w13, s13 = sources["w13"]
    gate_up = x.new_zeros((a1.shape[0], 2304))
    gate_up[:, :4] = (
        torch.bmm(w13[indices, :4], a1[:, :2, None]).squeeze(-1) * s13[indices, :4, 0]
    ).to(torch.bfloat16)
    a2 = _fp8_activation_reference(_situ_reference(gate_up, gamma))[:, :2]
    w2, s2 = sources["w2"]
    expected = ((a2[:, None, :] * w2[indices]).sum(-1) * s2[indices, :, 0]).to(
        torch.bfloat16
    )
    valid = (ids.reshape(-1) >= 0) & (ids.reshape(-1) < local_e)
    expected[~valid] = 0
    return expected


def test_situ_gamma_is_inside_the_only_bf16_round(moe_module):
    import torch

    gate_up = torch.full((1, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    gamma = torch.tensor([0.3], dtype=torch.float32, device="cuda")
    rows = torch.zeros(1, dtype=torch.int32, device="cuda")
    actual = moe_module.swiglu(gate_up, gamma, rows, 4.0, 25.0)
    rounded_first = (
        moe_module.swiglu(gate_up, torch.ones_like(gamma), rows, 4.0, 25.0).float()
        * gamma[:, None]
    ).to(torch.bfloat16)
    expected = torch.full((1, 128), 0.04638671875, dtype=torch.bfloat16, device="cpu")
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.cpu(), _situ_reference(gate_up.cpu(), gamma.cpu()), rtol=0, atol=0
    )
    torch.testing.assert_close(
        rounded_first.cpu(), torch.full_like(expected, 0.046630859375), rtol=0, atol=0
    )


def test_source_layout_scale_preprocess_and_actual_tp_sharding(moe_module, moe_mode):
    import torch
    from deep_gemm import preprocess_mxfp4_scales
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module, device="cpu" if moe_mode == "w4a16" else "cuda")
    experts = layer.experts
    rank, local_e = get_tensor_model_parallel_rank(), experts.num_experts
    identities = {name: id(param) for name, param in experts.named_parameters()}
    pointers = {name: param.data_ptr() for name, param in experts.named_parameters()}
    sources = {}
    for name, param in experts.named_parameters():
        shape = (local_e * experts.ep_size, *param.shape[1:])
        source = torch.arange(param.numel() * experts.ep_size, device="cpu")
        source = (source % 20 + 117).reshape(shape).to(torch.uint8)
        param.weight_loader(param, source)
        sources[name] = source[rank * local_e : (rank + 1) * local_e]
        torch.testing.assert_close(param.cpu(), sources[name], rtol=0, atol=0)
    finalize_model_weights(layer)
    finalize_model_weights(layer)
    assert identities == {name: id(param) for name, param in experts.named_parameters()}
    assert pointers == {
        name: param.data_ptr() for name, param in experts.named_parameters()
    }
    assert set(experts.state_dict()) == set(sources)
    for name in ("w13", "w2"):
        raw = sources[f"{name}_weight_scale"]
        runtime_scale = getattr(experts, f"{name}_runtime_scale")
        if moe_mode == "w4a4":
            expected = preprocess_mxfp4_scales(raw.to(runtime_scale.device))
        else:
            e, n, groups = raw.shape
            expected = (
                raw.reshape(e, n // 64, 8, 8, groups // 2, 2)
                .permute(0, 1, 4, 3, 2, 5)
                .reshape(e, n // 64, groups * 64)
            )
        torch.testing.assert_close(runtime_scale, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(experts, f"{name}_weight_scale").cpu(), raw, rtol=0, atol=0
        )
    torch.testing.assert_close(
        experts.expert_bounds.cpu(),
        torch.tensor(
            [rank * local_e, (rank + 1) * local_e], dtype=torch.int32, device="cpu"
        ),
        rtol=0,
        atol=0,
    )
    assert experts.sm100 is False and experts.sm120 is False
    assert experts.backend == moe_mode
    assert experts.weight_format == "mxfp4"
    assert not any("amax" in name or "outer" in name for name in experts.state_dict())


@pytest.mark.parametrize(
    "name", ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
)
def test_reject_wrong_source_dtype_shape_and_incomplete_load(moe_module, name):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module, device="cpu")
    param = getattr(layer.experts, name)
    shape = (16, *param.shape[1:])
    for dtype in (torch.float8_e4m3fn, torch.float32):
        with pytest.raises(ValueError, match="MXFP4/E8M0 uint8"):
            param.weight_loader(param, torch.empty(shape, dtype=dtype, device="cpu"))
    with pytest.raises(ValueError, match="MXFP4/E8M0 uint8"):
        param.weight_loader(
            param, torch.empty((15, *shape[1:]), dtype=torch.uint8, device="cpu")
        )
    with pytest.raises(RuntimeError, match="incomplete"):
        finalize_model_weights(layer)
    with pytest.raises(ValueError, match="does not match"):
        layer.gate.weight.weight_loader(layer.gate.weight, layer.gate.weight.float())
    with pytest.raises(ValueError, match="does not match"):
        layer.gate.bias.weight_loader(layer.gate.bias, layer.gate.bias[:-1])


@pytest.mark.parametrize("tokens,biased", [(3, False), (129, True)])
def test_router_unbiased_gamma_ties_local_bounds_and_padding(
    moe_module, tokens, biased
):
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    rank = get_tensor_model_parallel_rank()
    local_e = 16 // get_tensor_model_parallel_world_size()
    x = torch.zeros((tokens, 256), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1
    weight = torch.zeros((16, 256), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(16, dtype=torch.float32, device="cuda")
    if biased:
        weight[:, 0] = torch.arange(16, device="cuda") % 4 - 2
        bias[0] = 4
    bounds = torch.tensor(
        [rank * local_e, (rank + 1) * local_e], dtype=torch.int32, device="cuda"
    )
    padding = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    padding[-1] = True
    ids, gamma, src2dst = select_experts(x, weight, bias, 8, 8.0, bounds, padding)
    probability = torch.sigmoid(x.cpu().float() @ weight.cpu().float().T)
    global_ids = torch.argsort(
        probability + bias.cpu(), dim=-1, descending=True, stable=True
    )[:, :8]
    selected = probability.gather(1, global_ids)
    expected_gamma = selected / selected.sum(dim=-1, keepdim=True) * 8.0
    valid = (global_ids >= rank * local_e) & (global_ids < (rank + 1) * local_e)
    valid &= ~padding.cpu()[:, None]
    expected_ids = torch.where(valid, global_ids - rank * local_e, -1).to(torch.int32)
    rows = torch.arange(tokens * 8, dtype=torch.int32, device="cpu").view(tokens, 8)
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    # Sigmoid and normalized probabilities are FP32 transcendental arithmetic,
    # unlike the exactly representable sparse GEMMs below (upstream uses 1e-6).
    torch.testing.assert_close(
        gamma.cpu().view(tokens, 8), expected_gamma, rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        src2dst.cpu().view(tokens, 8), torch.where(valid, rows, -1), rtol=0, atol=0
    )
    if not biased:
        torch.testing.assert_close(
            global_ids, torch.arange(8, device="cpu").expand(tokens, 8), rtol=0, atol=0
        )


def test_grouped_gamma_permutation_and_real_tp_reduce(moe_module, moe_mode):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    x[1, 1] = 0.7
    ids = torch.tensor(
        [[7, 0, -1, 6, 1, 5, 2, 3], [2, -1, 4, 1, 0, 7, 5, 6]],
        dtype=torch.int32,
        device="cuda",
    )
    gamma = torch.tensor(
        [0.3, 0.7, 1.3, 0.3, 0.7, 1.3, 0.3, 0.7] * 2, dtype=torch.float32, device="cuda"
    )
    original_rows = torch.arange(16, dtype=torch.int32, device="cuda")
    src2dst = torch.where(ids.reshape(-1) >= 0, original_rows, -1)
    routing = (ids, gamma, src2dst)
    down, mapping = layer.experts(x, routing, None, None, False)
    actual_slots = down.cpu()[mapping.cpu().clamp_min(0).long()]
    actual_slots[mapping.cpu() < 0] = 0
    expected_values = _sparse_a2_reference(x.cpu(), gamma.cpu(), moe_mode).to(x.dtype)
    expected_slots = expected_values.expand(16, 256).clone()
    expected_slots[ids.cpu().reshape(-1) < 0] = 0
    torch.testing.assert_close(actual_slots, expected_slots, rtol=0, atol=0)
    assert mapping.dtype == torch.int32 and mapping.shape == (16,)
    torch.testing.assert_close(
        mapping.cpu()[src2dst.cpu() < 0],
        torch.full((2,), -1, dtype=torch.int32, device="cpu"),
        rtol=0,
        atol=0,
    )
    expected_partial = expected_slots.float().view(2, 8, 256).sum(1).to(torch.bfloat16)
    # Every real rank deliberately has identical local expert weights/routing.
    # No mocked collective: TP=1 checks identity, torchrun TP=2 checks real sum.
    reduced = layer.experts(x, routing, None, None, True)
    torch.testing.assert_close(
        reduced.cpu(),
        expected_partial * get_tensor_model_parallel_world_size(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("all_invalid", [False, True])
def test_grouped_gemms_skip_nonlocal_and_padding_slots(
    moe_module, moe_mode, monkeypatch, all_invalid
):
    import torch

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    experts = layer.experts
    gemm = experts._grouped_gemm
    observed = []

    def record_counts(activation, scale, weight, out, expert_ids, counts):
        observed.append((expert_ids.cpu(), counts.cpu()))
        gemm(activation, scale, weight, out, expert_ids, counts)

    monkeypatch.setattr(experts, "_grouped_gemm", record_counts)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    ids = torch.full((2, 8), -1, dtype=torch.int32, device="cuda")
    rows = torch.full((16,), -1, dtype=torch.int32, device="cuda")
    if not all_invalid:
        ids[0, :3] = torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda")
        rows[:2] = torch.arange(2, dtype=torch.int32, device="cuda")
    gamma = torch.ones(16, dtype=torch.float32, device="cuda")
    routing = (ids, gamma, rows)
    _, mapping = experts(x, routing, None, None, reduce=False)
    assert torch.equal(mapping < 0, rows < 0)
    expected = torch.zeros(experts.num_experts, dtype=torch.int32, device="cpu")
    if not all_invalid:
        expected[:2] = 1
    assert len(observed) == 2
    for expert_ids, counts in observed:
        assert torch.equal(counts, expected)
        assert (expert_ids >= 0).sum() == expected.sum()
    reduced = experts(x, routing, None, None, reduce=True)
    assert torch.count_nonzero(reduced if all_invalid else reduced[1]) == 0


def test_mxfp4_graph_replay_sees_reloaded_scales(moe_module, moe_mode):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    experts = layer.experts
    scales = (experts.w13_runtime_scale, experts.w2_runtime_scale)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    rows = torch.arange(16, dtype=torch.int32, device="cuda")
    ids = (rows % experts.num_experts).view(2, 8)
    gamma = torch.ones(16, dtype=torch.float32, device="cuda")

    def run():
        down, mapping = experts(x, (ids, gamma, rows), None, None, reduce=False)
        return down.index_select(0, mapping.long())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        before = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()

    for name in ("w13", "w2"):
        param = getattr(experts, f"{name}_weight_scale")
        shape = (experts.num_experts * experts.ep_size, *param.shape[1:])
        param.weight_loader(
            param, torch.full(shape, 128, dtype=param.dtype, device="cpu")
        )
    with pytest.raises(RuntimeError, match="process_weights_after_loading"):
        run()
    finalize_model_weights(layer)
    assert experts.w13_runtime_scale.data_ptr() == scales[0].data_ptr()
    assert experts.w2_runtime_scale.data_ptr() == scales[1].data_ptr()
    expected = run()
    assert not torch.equal(before, expected)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def test_grouped_gemm_reads_loaded_local_mxfp4_weights(moe_module, moe_mode):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    experts = layer.experts
    generator = torch.Generator(device="cpu").manual_seed(21)
    codes = torch.randint(
        1, 8, (16, 256), generator=generator, dtype=torch.uint8, device="cpu"
    )
    codes |= (
        torch.randint(
            0, 2, codes.shape, generator=generator, dtype=torch.uint8, device="cpu"
        )
        << 3
    )
    weight = torch.zeros((16, 256, 64), dtype=torch.uint8, device="cpu")
    weight[:, :, 0] = codes
    scale = torch.randint(
        125, 128, (16, 256, 4), generator=generator, dtype=torch.uint8, device="cpu"
    )
    experts.w2_weight.weight_loader(experts.w2_weight, weight)
    experts.w2_weight_scale.weight_loader(experts.w2_weight_scale, scale)
    assert not experts._runtime_scales_ready
    finalize_model_weights(layer)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    ids_cpu = torch.tensor(
        [[7, 0, -1, 6, 1, 5, 2, 3], [2, 3, 4, 1, 0, 7, 5, 6]],
        dtype=torch.int32,
        device="cpu",
    )
    ids = ids_cpu.to("cuda")
    gamma_cpu = torch.tensor(
        [0.3, 0.7, 1.3, 0.3, 0.7, 1.3, 0.3, 0.7] * 2,
        dtype=torch.float32,
        device="cpu",
    )
    gamma = gamma_cpu.to("cuda")
    original_rows = torch.arange(16, dtype=torch.int32, device="cuda")
    src2dst = torch.where(ids.reshape(-1) >= 0, original_rows, -1)
    down, mapping = experts(x, (ids, gamma, src2dst), None, None, False)
    actual = down.cpu()[mapping.cpu().clamp_min(0).long()]
    actual[mapping.cpu() < 0] = 0
    activation = _sparse_a2_reference(x.cpu(), gamma_cpu, moe_mode)
    start = get_tensor_model_parallel_rank() * experts.num_experts
    local_w2 = _unpack_mxfp4(
        weight[start : start + experts.num_experts],
        scale[start : start + experts.num_experts],
    )
    expected = (
        activation.float() * local_w2[ids_cpu.reshape(-1).clamp_min(0).long(), :, 0]
    ).to(torch.bfloat16)
    expected[ids_cpu.reshape(-1) < 0] = 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_forward_real_context_padding_capture_and_tp(
    moe_module, inkling2_runtime, moe_mode, monkeypatch
):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.models.inkling2.nvidia.ops.moe import combine

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    layer.gate.weight.data.zero_()
    layer.gate.bias.data.zero_()
    x = torch.full((3, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    padding = torch.tensor([False, True, False], dtype=torch.bool, device="cuda")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    captures = []
    layer.routing_captures[1].capture_fn = lambda ids: captures.append(ids.cpu())
    with set_forward_context(None, inkling2_runtime, is_padding=padding):
        assert get_forward_context().is_padding is padding
        down, mapping = layer(x, reduce=False, pass_idx=1)
        partial = combine(down, mapping, 8, torch.bfloat16)
        actual = layer(x, reduce=True, pass_idx=1)
    expected_value = _sparse_a2_reference(
        x[:1].cpu(), torch.ones(8, dtype=torch.float32, device="cpu"), moe_mode
    )[0, 0]
    expected = torch.full(
        (3, 256), expected_value * 8, dtype=torch.bfloat16, device="cpu"
    )
    expected[1] = 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    local_expected = (
        expected
        if get_tensor_model_parallel_rank() == 0
        else torch.zeros_like(expected)
    )
    torch.testing.assert_close(partial.cpu(), local_expected, rtol=0, atol=0)
    assert layer.routing_captures[1].layer_id == 4
    assert len(captures) == 2
    for captured in captures:
        torch.testing.assert_close(
            captured,
            torch.arange(8, dtype=torch.int32, device="cpu").expand(3, 8),
            rtol=0,
            atol=0,
        )
    if get_tensor_model_parallel_rank() != 0:
        torch.testing.assert_close(
            mapping.cpu(),
            torch.full((24,), -1, dtype=torch.int32, device="cpu"),
            rtol=0,
            atol=0,
        )


def test_zero_tokens_and_bf16_only_forward_without_patches(moe_module):
    import torch

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    x = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    captures = []
    layer.routing_captures[0].capture_fn = captures.append
    down, mapping = layer(x, reduce=False)
    assert down.shape == (0, 256) and down.dtype == torch.bfloat16
    assert mapping.shape == (0,) and mapping.dtype == torch.int32
    assert layer(x, reduce=True) is x
    assert len(captures) == 2 and all(ids.shape == (0, 8) for ids in captures)
    with pytest.raises(ValueError, match="BF16"):
        layer(x.float())


def test_fp8_expert_metadata_matches_only_the_normalized_exact_layer(
    moe_module, fp8_quant_config
):
    quant = fp8_quant_config
    assert quant.fp8_channelwise_layers == []
    assert quant.fp8_expert_layers == ["model.layers.20.mlp.experts"]
    assert not quant.is_fp8_projection("model.layers.20.attn.qkvr")
    combined = type(quant).from_config(
        {
            "quant_method": "mxfp4",
            "fp8_channelwise_layers": [
                "attn.wo_ud",
                *quant.fp8_expert_layers,
                "attn.qkvr",
            ],
        }
    )
    assert combined.fp8_channelwise_layers == ["attn.qkvr", "attn.wo_ud"]
    assert combined.fp8_expert_layers == quant.fp8_expert_layers
    for prefix in (
        "model.layers.2.mlp.experts",
        "model.layers.21.mlp.experts",
        "nested.model.layers.20.mlp.experts",
        "model.llm.layers.20.mlp.experts",
        "layers.20.mlp.experts",
        "model.layers.20.mlp.experts.w13_weight",
        "model.layers.20.mlp.gate",
        "model.layers.20.controllers.experts",
    ):
        assert not quant.is_fp8_expert(prefix), prefix
    assert quant.is_fp8_expert("model.layers.20.mlp.experts")
    assert not quant.is_fp8_projection("model.layers.20.mlp.experts")
    for prefix, expected in (
        ("model.layers.20.mlp", "fp8"),
        ("model.layers.2.mlp", "mxfp4"),
    ):
        layer = _make_moe(moe_module, device="cpu", prefix=prefix, quant_config=quant)
        assert layer.experts.weight_format == expected


def test_fp8_source_layout_scales_and_actual_tp_sharding(fp8_layer):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    experts = fp8_layer.experts
    local_e, rank = experts.num_experts, get_tensor_model_parallel_rank()
    identities = {name: id(param) for name, param in experts.named_parameters()}
    pointers = {name: param.data_ptr() for name, param in experts.named_parameters()}
    expected_names = {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"}
    assert set(experts.state_dict()) == expected_names
    for name, (n, k) in zip(("w13", "w2"), ((2304, 2304), (2304, 1152)), strict=True):
        e = torch.arange(local_e * experts.ep_size, device="cpu")[:, None, None]
        rows = torch.arange(n, device="cpu")[None, :, None]
        for suffix, width, dtype in (
            ("weight", k, torch.float8_e4m3fn),
            ("weight_scale", 1, torch.float32),
        ):
            param = getattr(experts, f"{name}_{suffix}")
            assert param.shape == (local_e, n, width) and param.dtype == dtype
            values = (e + rows) % 7
            values = values - 3 if suffix == "weight" else (values + 1) / 32
            source = values.to(dtype).expand(-1, -1, width).contiguous()
            param.weight_loader(param, source)
            expected = source[rank * local_e : (rank + 1) * local_e]
            actual = param.cpu()
            if suffix == "weight":
                actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finalize_model_weights(fp8_layer)
    finalize_model_weights(fp8_layer)
    assert identities == {name: id(param) for name, param in experts.named_parameters()}
    assert pointers == {
        name: param.data_ptr() for name, param in experts.named_parameters()
    }
    assert set(experts.state_dict()) == expected_names
    for name in ("w13", "w2"):
        torch.testing.assert_close(
            getattr(experts, f"{name}_runtime_scale"),
            getattr(experts, f"{name}_weight_scale"),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        experts.expert_bounds.cpu(),
        torch.tensor(
            [rank * local_e, (rank + 1) * local_e], dtype=torch.int32, device="cpu"
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "name", ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
)
def test_fp8_rejects_dtype_shape_and_incomplete_load(fp8_layer, name):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    experts = fp8_layer.experts
    param = getattr(experts, name)
    shape = (experts.num_experts * experts.ep_size, *param.shape[1:])
    wrong_dtypes = (torch.uint8, torch.bfloat16, torch.float32, torch.float8_e4m3fn)
    for dtype in wrong_dtypes:
        if dtype != param.dtype:
            with pytest.raises(ValueError):
                param.weight_loader(
                    param, torch.empty(shape, dtype=dtype, device="cpu")
                )
    with pytest.raises(ValueError):
        param.weight_loader(
            param,
            torch.empty((shape[0] - 1, *shape[1:]), dtype=param.dtype, device="cpu"),
        )
    with pytest.raises(RuntimeError, match="incomplete"):
        finalize_model_weights(fp8_layer)
    for other_name, other in experts.named_parameters():
        if other_name != name:
            source = torch.empty(
                (shape[0], *other.shape[1:]), dtype=other.dtype, device="cpu"
            )
            other.weight_loader(other, source)
    with pytest.raises(RuntimeError, match=name):
        finalize_model_weights(fp8_layer)


def test_fp8_grouped_gemms_per_token_a1_a2_gamma_and_real_tp_reduce(fp8_layer):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank

    sources = _load_sparse_fp8_experts(fp8_layer)
    experts = fp8_layer.experts
    x = torch.zeros((2, 2304), dtype=torch.bfloat16, device="cpu")
    x[:, :2] = torch.tensor([[0.5, 0.7], [-0.625, 0.3]], device="cpu")
    x[:, -1] = torch.tensor([112, 56], device="cpu")
    ids = torch.tensor(
        [[experts.num_experts - 1, 0, -1, 6, 1, 5, 2, 3], [2, 3, 4, 1, 0, 7, 5, 6]],
        dtype=torch.int32,
        device="cpu",
    )
    gamma = torch.tensor(
        [0.3, 0.7, 1.3, 0.3, 0.7, 1.3, 0.3, 0.7] * 2, dtype=torch.float32, device="cpu"
    )
    rows = torch.arange(16, dtype=torch.int32, device="cuda")
    routing = (
        ids.to("cuda"),
        gamma.to("cuda"),
        torch.where(ids.flatten().to("cuda") >= 0, rows, -1),
    )
    down, mapping = experts(x.to("cuda"), routing, None, None, False)
    assert down.dtype == torch.bfloat16 and down.shape[1] == 2304
    assert mapping.dtype == torch.int32 and mapping.shape == (16,)
    assert mapping.cpu()[2].item() == -1
    actual = down.cpu()[mapping.cpu().clamp_min(0).long()]
    actual[ids.flatten() < 0] = 0
    partials = []
    for rank in range(experts.ep_size):
        slots = _fp8_sparse_reference(
            x, ids, gamma, sources, rank * experts.num_experts, experts.num_experts
        )
        partials.append(slots.float().view(2, 8, 2304).sum(1).to(torch.bfloat16))
        if rank == get_tensor_model_parallel_rank():
            torch.testing.assert_close(actual, slots, rtol=1 / 128, atol=0)
    reduced = experts(x.to("cuda"), routing, None, None, True)
    expected = torch.stack(partials).float().sum(0).to(torch.bfloat16)
    torch.testing.assert_close(reduced.cpu(), expected, rtol=1 / 128, atol=0)


def test_fp8_zero_tokens_and_bf16_only_forward(fp8_layer):
    import torch

    _load_sparse_fp8_experts(fp8_layer)
    x = torch.empty((0, 2304), dtype=torch.bfloat16, device="cuda")
    down, mapping = fp8_layer(x, reduce=False)
    assert down.shape == (0, 2304) and down.dtype == torch.bfloat16
    assert mapping.shape == (0,) and mapping.dtype == torch.int32
    assert fp8_layer(x, reduce=True) is x
    with pytest.raises(ValueError, match="BF16"):
        fp8_layer(x.float())


@pytest.mark.parametrize(
    "config",
    [
        {"n_shared_experts": 1},
        {"n_routed_experts": 7},
        {"intermediate_size": 64},
        {"mlp_gate_softcap": 3.0},
        {"num_experts_per_tok": 4},
    ],
)
def test_unsupported_config_fails_closed(moe_module, config):
    with pytest.raises(ValueError):
        _make_moe(moe_module, device="cpu", **config)
