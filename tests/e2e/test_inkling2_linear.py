# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic projections on real M890/TP groups; no checkpoint or engine."""

from uuid import uuid4

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _quant_config(match="both"):
    from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig

    if match == "none":
        return None  # Explicit BF16 constructor path, not another weight scheme.
    targets = {
        "both": ["attn.qkvr", "attn.wo_ud"],
        "qkvr": ["attn.qkvr"],
        "wo_ud": ["attn.wo_ud"],
    }[match]
    return PPUInkling2MixedConfig.from_config(
        {"quant_method": "mxfp4", "fp8_channelwise_layers": targets}
    )


def _assert_initial_padding(attention):
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if len(attention.split_sizes) == 7:
        pad = attention.split_sizes[-1]
        layer = attention.qkvr
        torch.testing.assert_close(
            layer.weight[-pad:].float(),
            torch.zeros_like(layer.weight[-pad:].float()),
            rtol=0,
            atol=0,
        )
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            torch.testing.assert_close(
                layer.weight_scale[-pad:],
                torch.ones_like(layer.weight_scale[-pad:]),
                rtol=0,
                atol=0,
            )


def _attention(runtime, *, heads=3, is_local=True, match="both", passes=1):
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.models.inkling2.configs import Inkling2ModelConfig

    from vllm_sail.models.inkling2.attention import PPUInkling2Attention

    world = get_tensor_model_parallel_world_size()
    config = Inkling2ModelConfig(
        hidden_size=256,
        num_attention_heads=heads * world,
        num_key_value_heads=world,
        head_dim=128,
        d_rel=16,
        sliding_window_size=32,
        rel_extent=32,
        sconv_kernel_size=4,
        num_hidden_layers=4,
        loop_config=(
            {
                "core_start": 1,
                "core_end": 3,
                "num_passes": passes,
                "gate_rank": 16,
                "is_varloop": False,
            }
            if passes > 1
            else None
        ),
        loop_share_cache=False,
    )
    prefix = f"synthetic_{uuid4().hex}.model.layers.0.attn"
    states = tuple(
        InklingConvState(
            num_kv_heads=world,
            head_dim=128,
            hidden_size=256,
            kernel_size=4,
            replicate_hidden=True,
            prefix=f"{prefix}.conv{p}",
        )
        for p in range(passes)
    )
    attention = PPUInkling2Attention(
        config, is_local, states[0], prefix, states[1:], _quant_config(match)
    )
    registered = runtime.compilation_config.static_forward_context
    assert registered[prefix] is attention
    assert len(attention.conv_states) == passes
    assert len(attention.pass_caches) == passes - 1
    for cache in attention.pass_caches:
        assert registered[cache.prefix] is cache
    assert not attention.qkvr.gather_output
    assert not attention.wo_ud.reduce_results
    _assert_initial_padding(attention)
    return attention


def _weight(rows, cols):
    import torch

    r = torch.arange(rows, dtype=torch.float32)[:, None]
    c = torch.arange(cols, dtype=torch.float32)[None, :]
    return (r + 3 * c).remainder(7) - 3


def _scales(rows):
    import torch

    return (torch.arange(rows, dtype=torch.float32).remainder(13) + 1)[:, None] / 32


def _load(layer, *, merged):
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    quantized = not isinstance(layer.quant_method, UnquantizedLinearMethod)
    width, hidden = layer.output_size_per_partition, layer.input_size_per_partition
    if merged:
        offset = 0
        for shard in layer.shard_ids:
            global_size = layer.output_sizes[shard]
            size = global_size // layer.tp_size
            weight = _weight(global_size, hidden) + shard
            weight = weight.to(torch.float8_e4m3fn if quantized else torch.bfloat16)
            layer.weight.weight_loader(layer.weight, weight, shard)
            if quantized:
                scales = _scales(global_size) * (shard + 1)
                layer.weight_scale.weight_loader(layer.weight_scale, scales, shard)
            offset += size
        assert offset == width - layer.padding_size
        assert layer.pop_missing_shards() == []
    else:
        weight = _weight(width, layer.input_size)
        layer.weight.weight_loader(
            layer.weight,
            weight.to(torch.float8_e4m3fn if quantized else torch.bfloat16),
        )
        if quantized:
            layer.weight_scale.weight_loader(layer.weight_scale, _scales(width))
    weight = layer.weight.detach().float().clone()
    scales = layer.weight_scale.detach().clone() if quantized else None
    layer.quant_method.process_weights_after_loading(layer)
    if quantized:
        assert layer.processed_weight_dims == (0, 1)
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight_scale.dtype == torch.float32
        assert layer.weight_scale.shape == (width, 1)
        assert layer.input_scale is None
        from vllm_sail.model_executor.kernels.linear.scaled_mm.ppu import (
            PPUDeepGemmFP8ScaledMMLinearKernel,
        )

        if isinstance(layer.scheme.fp8_linear, PPUDeepGemmFP8ScaledMMLinearKernel):
            assert layer.weight.shape == (width, hidden)
            torch.testing.assert_close(layer.weight.float(), weight, rtol=0, atol=0)
        else:
            assert layer.weight.shape == (hidden, width)
            torch.testing.assert_close(layer.weight.t().float(), weight, rtol=0, atol=0)
    return weight, scales


def _inputs(tokens=7, hidden=256, phase=0):
    import torch

    x = (torch.arange(hidden, dtype=torch.float32) + phase).remainder(9) - 4
    x[0] = 112
    factors = torch.tensor([1, 2, 4, 8], dtype=torch.float32)
    factor = factors[torch.arange(tokens) % 4, None] / 8
    return (factor * x).to(torch.bfloat16).contiguous()


def _reference(x, weight, scales):
    import torch

    x = x.float()
    if scales is None:
        return (x @ weight.t()).to(torch.bfloat16)
    scale_x = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
    qx = (x / scale_x).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return ((qx @ weight.t()) * scale_x * scales.t()).to(torch.bfloat16)


@pytest.mark.parametrize(
    "is_local,same_input,heads,match",
    [
        pytest.param(True, True, 3, "both", id="local-shared-fp8-fusedpad"),
        pytest.param(False, False, 2, "both", id="global-distinct-fp8-fusedpad"),
        pytest.param(True, False, 8, "qkvr", id="local-distinct-qkvr-fp8-no-pad"),
        pytest.param(False, True, 8, "wo_ud", id="global-shared-wo-fp8-no-pad"),
        pytest.param(True, True, 2, "none", id="local-shared-bf16"),
        pytest.param(False, False, 3, "none", id="global-distinct-bf16"),
    ],
)
def test_attention_fused_projections(
    inkling2_runtime, is_local, same_input, heads, match
):
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_sail.models.inkling2.linear import linear

    attention = _attention(
        inkling2_runtime, heads=heads, is_local=is_local, match=match
    )
    assert isinstance(attention.qkvr.quant_method, UnquantizedLinearMethod) == (
        match in ("wo_ud", "none")
    )
    assert isinstance(attention.wo_ud.quant_method, UnquantizedLinearMethod) == (
        match in ("qkvr", "none")
    )
    w, scales = _load(attention.qkvr, merged=True)
    wo, so = _load(attention.wo_ud, merged=False)
    xq = _inputs()
    xk, xv = (xq, xq) if same_input else (_inputs(phase=2), -_inputs(phase=5))
    before = tuple(attention.qkvr.parameters())
    actual = attention._project(xq, xk, xv)
    q_ref, k_ref, v_ref = (_reference(x, w, scales) for x in (xq, xk, xv))
    q_parts = q_ref.split(attention.split_sizes, dim=-1)
    k_parts = k_ref.split(attention.split_sizes, dim=-1)
    v_parts = v_ref.split(attention.split_sizes, dim=-1)
    expected = [*q_parts[:4], k_parts[4], v_parts[5]]
    assert len(actual) == 6
    # Inputs have power-of-two per-token scales and an exact E4M3 max of 448
    # after quantization. Integer weights and row scales integer/32 make all
    # products/sums exact in FP32 (well below 2**24); both paths round to BF16
    # only at the output. No heuristic tolerances are needed for these vectors.
    for y, ref, width in zip(actual, expected, attention.split_sizes[:6], strict=True):
        assert y.shape == (xq.shape[0], width) and y.dtype == torch.bfloat16
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
    assert all(p is q for p, q in zip(before, attention.qkvr.parameters(), strict=True))
    assert len(attention.split_sizes) == (6 if heads == 8 else 7)
    assert sum(attention.split_sizes) % 8 == 0
    assert (attention.q_side_splits[-1] == 0) == (heads == 8)
    value = _inputs(hidden=attention.wo_ud.input_size_per_partition, phase=3)
    out = torch.empty((value.shape[0], attention.wo_ud.output_size))
    result = linear(attention.wo_ud, value, out)
    assert result is out
    torch.testing.assert_close(result, _reference(value, wo, so), rtol=0, atol=0)
    offset = 0
    for size in attention.split_sizes:
        sliced = linear(attention.qkvr, xq, start=offset, size=size)
        torch.testing.assert_close(
            sliced, q_ref[:, offset : offset + size], rtol=0, atol=0
        )
        offset += size


def test_only_six_checkpoint_shards_preserve_alignment_rows(inkling2_runtime):
    import torch

    from vllm_sail.models.inkling2.linear import linear

    attention = _attention(inkling2_runtime)
    w, scales = _load(attention.qkvr, merged=True)
    pad = attention.split_sizes[-1]
    torch.testing.assert_close(w[-pad:], torch.zeros_like(w[-pad:]), rtol=0, atol=0)
    torch.testing.assert_close(
        scales[-pad:], torch.ones_like(scales[-pad:]), rtol=0, atol=0
    )
    x = _inputs()
    actual = linear(attention.qkvr, x)
    torch.testing.assert_close(actual, _reference(x, w, scales), rtol=0, atol=0)
    torch.testing.assert_close(
        actual[:, -pad:], torch.zeros_like(actual[:, -pad:]), rtol=0, atol=0
    )


def test_post_load_weight_layout_of_selected_kernel(inkling2_runtime):
    import torch

    from vllm_sail.models.inkling2.linear import linear

    attention = _attention(inkling2_runtime)
    layer = attention.qkvr
    kernel = layer.scheme.fp8_linear
    supported, reason = type(kernel).is_supported()
    assert supported, reason
    implementable, reason = type(kernel).can_implement(kernel.config)
    assert implementable, reason
    # Check the genuinely selected kernel; do not replace it or skip a backend
    # that was never selected and then report that as a successful device case.
    w, scales = _load(layer, merged=True)
    x = _inputs()
    start = sum(attention.split_sizes[:4])
    actual = linear(layer, x, start=start, size=128)
    torch.testing.assert_close(
        actual, _reference(x, w, scales)[:, start : start + 128], rtol=0, atol=0
    )


@pytest.mark.parametrize("same_input", [True, False])
def test_compile_and_graph_scale_updates(inkling2_runtime, same_input):
    import torch

    from vllm_sail.models.inkling2.linear import linear

    attention = _attention(inkling2_runtime)
    w, scales = _load(attention.qkvr, merged=True)
    wo, so = _load(attention.wo_ud, merged=False)
    xq = _inputs()
    xk, xv = (xq, xq) if same_input else (_inputs(phase=2), -_inputs(phase=5))
    # Keep the output-projection input in the same exact, bounded test family,
    # rather than implicitly asserting exact FP8 quantization of an arbitrary
    # preceding BF16 GEMM's output. This tests projections, not an engine.
    value = _inputs(hidden=attention.wo_ud.input_size_per_partition, phase=3)

    def step(q, k, v, o):
        return (*attention._project(q, k, v), linear(attention.wo_ud, o))

    compiled = torch.compile(step, backend="eager", fullgraph=True)
    eager = step(xq, xk, xv, value)
    traced = compiled(xq, xk, xv, value)
    for actual, expected in zip(traced, eager, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(xq, xk, xv, value)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(xq, xk, xv, value)
    before = tuple(attention.qkvr.parameters())
    for factor in (1, 2):
        attention.qkvr.weight_scale.data.copy_(scales * factor)
        attention.wo_ud.weight_scale.data.copy_(so * factor)
        xq.copy_(_inputs() * factor)
        value.copy_(_inputs(hidden=value.shape[1], phase=3) * factor)
        graph.replay()
        refs = [_reference(x, w, scales * factor) for x in (xq, xk, xv)]
        parts = [ref.split(attention.split_sizes, dim=-1) for ref in refs]
        expected = [*parts[0][:4], parts[1][4], parts[2][5]]
        expected.append(_reference(value, wo, so * factor))
        for actual, ref in zip(captured, expected, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    assert all(p is q for p, q in zip(before, attention.qkvr.parameters(), strict=True))


@pytest.mark.parametrize("is_local", [True, False])
def test_no_metadata_profile_forward_and_public_pass_caches(inkling2_runtime, is_local):
    import torch
    from vllm.forward_context import set_forward_context

    attention = _attention(inkling2_runtime, is_local=is_local, passes=3)
    _load(attention.qkvr, merged=True)
    _load(attention.wo_ud, merged=False)
    for parameter in (attention.q_scale, attention.r_scale):
        parameter.data.fill_(1)
    attention.rel_logits_proj.data.zero_()
    attention.process_weights_after_loading()
    if not is_local:
        attention.k_sconv.weight_proj.data.zero_()
        attention.v_sconv.weight_proj.data.zero_()
    x = _inputs()
    positions = torch.arange(x.shape[0], dtype=torch.int64)
    tau = torch.ones((x.shape[0],), dtype=torch.float32)
    out = torch.empty((x.shape[0], 256))
    caches = [attention, *attention.pass_caches]
    assert len({id(cache.kv_cache) for cache in caches}) == 3
    assert len({id(owner) for owner in attention.conv_states}) == 3
    for cache in caches:
        assert (
            inkling2_runtime.compilation_config.static_forward_context[cache.prefix]
            is cache
        )
        assert cache.get_kv_cache_config(inkling2_runtime) is not None
    with set_forward_context(None, inkling2_runtime):
        for p in range(3):
            result = attention(
                positions,
                x,
                None if is_local else _inputs(phase=2),
                None if is_local else _inputs(phase=5),
                None if is_local else tau,
                out,
                p,
            )
            assert result is out
            # The documented no-attention-metadata profile path writes zero;
            # this is deliberately not a prefill/decode/cache correctness claim.
            torch.testing.assert_close(result, torch.zeros_like(out), rtol=0, atol=0)


def test_fused_shards_use_actual_tensor_parallel_group(inkling2_runtime):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_sail.models.inkling2.linear import linear

    attention = _attention(inkling2_runtime)
    assert attention.qkvr.tp_size == get_tensor_model_parallel_world_size()
    w, scales = _load(attention.qkvr, merged=True)
    offset = 0
    for shard in attention.qkvr.shard_ids:
        global_size = attention.qkvr.output_sizes[shard]
        size = global_size // attention.qkvr.tp_size
        start = attention.qkvr.tp_rank * size
        expected_w = (_weight(global_size, 256) + shard)[start : start + size]
        expected_s = (_scales(global_size) * (shard + 1))[start : start + size]
        torch.testing.assert_close(
            w[offset : offset + size], expected_w, rtol=0, atol=0
        )
        torch.testing.assert_close(
            scales[offset : offset + size], expected_s, rtol=0, atol=0
        )
        offset += size
    assert offset == w.shape[0] - attention.qkvr.padding_size
    wo, so = _load(attention.wo_ud, merged=False)
    size = attention.wo_ud.input_size_per_partition
    start = attention.wo_ud.tp_rank * size
    torch.testing.assert_close(
        wo,
        _weight(256, attention.wo_ud.input_size)[:, start : start + size],
        rtol=0,
        atol=0,
    )
    value = _inputs(hidden=size)
    actual = linear(attention.wo_ud, value)
    torch.testing.assert_close(actual, _reference(value, wo, so), rtol=0, atol=0)
    assert not attention.wo_ud.reduce_results
