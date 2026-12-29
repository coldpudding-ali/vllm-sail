# SPDX-License-Identifier: Apache-2.0
"""M890 FP4 write/read, direct decode, and graph replay contracts."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tests.e2e.kernels.test_fused_decode_metadata import (  # noqa: E402
    api,
    assert_outputs_equal,
    make_inputs,
)
from vllm_sail.models.deepseek_v41.fused_decode_metadata import (  # noqa: E402
    decode_fp4_direct,
    decode_with_cached_metadata,
    fp4_direct_requested,
)

pytestmark = pytest.mark.ppu


def padded_cache(cache, block_size):
    """Use the allocator's mixed 528/288B SWA page alignment (3168B)."""
    tokens, width = cache.shape[0] * cache.shape[1], cache.shape[-1]
    blocks = tokens // block_size
    stride = ((block_size * width + 3167) // 3168) * 3168
    backing = torch.zeros(blocks * stride, device="cuda", dtype=torch.uint8)
    result = backing.as_strided(
        (blocks, block_size, 1, width), (stride, width, width, 1)
    )
    result.copy_(cache.view(torch.uint8).reshape(blocks, block_size, 1, width))
    return result.view(cache.dtype)


@pytest.mark.parametrize("rows", [39, 128, 512])
def test_fp4_direct_padded_pages_and_dynamic_graph_lengths(rows):
    kw = make_inputs(rows=rows, extra_bytes=288)
    kw["k_cache"] = padded_cache(kw["k_cache"], 32)
    kw["extra_k_cache"] = padded_cache(kw["extra_k_cache"], 16)
    assert fp4_direct_requested(kw)
    expected = api.decode(**kw)
    assert_outputs_equal(decode_fp4_direct(api, **kw), expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            decode_fp4_direct(api, **kw)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = decode_fp4_direct(api, **kw)
    for main_length, extra_length in [(0, 0), (17, 83), (128, 512), (200, 600)]:
        kw["topk_length"].fill_(main_length)
        kw["extra_topk_length"].fill_(extra_length)
        kw["q"].mul_(0.875)
        expected = api.decode(**kw)
        graph.replay()
        torch.cuda.synchronize()
        assert_outputs_equal(captured, expected)


@pytest.mark.parametrize("rows,heads", [(8, 64), (128, 8)])
def test_fp4_small_geometry_keeps_schedule_fallback(rows, heads):
    kw = make_inputs(rows=rows, heads=heads, extra_bytes=288)
    assert not fp4_direct_requested(kw)
    ctx = SimpleNamespace(additional_kwargs={})
    actual = decode_with_cached_metadata(api, ctx, 2, (2, 2), **kw)
    assert_outputs_equal(actual, api.decode(**kw))


def test_fp4_h64_direct_matches_eight_h8_splitkv_groups():
    torch.manual_seed(24)
    kw = make_inputs(rows=40, extra_bytes=288)
    kw["k_cache"] = padded_cache(kw["k_cache"], 32)
    kw["extra_k_cache"] = padded_cache(kw["extra_k_cache"], 16)
    # Keep both softmax inputs populated for the numerical cross-kernel check.
    kw["topk_length"].clamp_(min=1, max=128)
    kw["extra_topk_length"].clamp_(min=1, max=512)
    direct = decode_fp4_direct(api, **kw)
    # The API receives GEMM output after the wq_b row permutation: chunks of
    # 16 channels interleaved across heads. Slice logical heads, then repack.
    logical_q = kw["q"].reshape(40, 32, 64, 16).transpose(1, 2)
    groups = []
    for begin in range(0, 64, 8):
        split = dict(
            kw,
            q=logical_q[:, begin : begin + 8]
            .transpose(1, 2)
            .contiguous()
            .reshape(40, 8, 512),
            attn_sink=kw["attn_sink"][begin : begin + 8].contiguous(),
            n_wv_group=1,
        )
        result, schedule = api.decode(**split, return_metadata=True)
        assert schedule is not None
        groups.append(result[0].float() * result[1])
    actual = direct[0].float() * direct[1]
    expected = torch.cat(groups, dim=1)
    # Different reduction orders may cross an FP8 rounding boundary.
    error = (actual - expected).float().norm() / expected.float().norm()
    assert error.item() < 0.015
    torch.testing.assert_close(actual, expected, rtol=0.15, atol=0.015)


def pack_reference(latent, positions, rope, ratio):
    """Independent CPU round-to-nearest-even NVFP4 encoder."""
    values = latent.float().clone()
    cs = rope[positions // ratio * ratio]
    pairs = values[:, 448:].reshape(-1, 32, 2).clone()
    values[:, 448::2] = pairs[..., 0] * cs[:, :32] - pairs[..., 1] * cs[:, 32:]
    values[:, 449::2] = pairs[..., 1] * cs[:, :32] + pairs[..., 0] * cs[:, 32:]
    groups = values.reshape(-1, 32, 16)
    scales = (groups.abs().amax(-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    scaled = (groups / scales.float().unsqueeze(-1)).reshape(-1, 512)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    distances = (scaled.abs().unsqueeze(-1) - levels).abs()
    codes = distances.argmin(-1)
    upper = (codes + 1).clamp(max=7)
    tie = distances.gather(-1, codes.unsqueeze(-1)) == distances.gather(
        -1, upper.unsqueeze(-1)
    )
    codes = torch.where(tie.squeeze(-1) & (codes % 2 == 1), upper, codes)
    codes = codes.to(torch.uint8) | (torch.signbit(scaled).to(torch.uint8) << 3)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return torch.cat((packed, scales.view(torch.uint8)), dim=-1)


def unpack_reference(records):
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    data = records[..., :256]
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    values = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1, 1)
    scale = records[..., 256:].contiguous().view(torch.float8_e4m3fn).float()
    return (values * scale.repeat_interleave(16, dim=-1)).to(torch.bfloat16)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("graph_replay", [False, True])
def test_nvfp4_write_and_gather_against_cpu_reference(ratio, graph_replay):
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        dequantize_and_gather_k_cache,
    )
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    torch.manual_seed(23)
    latent_cpu = torch.randn(70, 512).to(torch.bfloat16)
    latent = latent_cpu.cuda()
    positions_cpu = torch.arange(70)
    positions = positions_cpu.cuda()
    angles = torch.randn(70, 32)
    rope_cpu = torch.cat((angles.cos(), angles.sin()), dim=-1)
    rope = rope_cpu.cuda()
    slots_cpu = positions_cpu * 5 % 128
    slots_cpu[::11] = -1
    slots = slots_cpu.cuda()
    stride = 32 * 288 + 512
    storage = torch.full((4 * stride,), 7, device="cuda", dtype=torch.uint8)
    cache = storage.as_strided((4, 32, 288), (stride, 288, 1))
    output_storage = torch.full((1, 256, 512), -77, device="cuda", dtype=torch.bfloat16)
    output = output_storage[:, ::2]
    table = torch.tensor([[2, 0, 3, 1]], device="cuda", dtype=torch.int32)
    seq = torch.tensor([128], device="cuda", dtype=torch.int32)

    def run():
        rope_quant_insert(latent, positions, rope, cache, slots, ratio)
        dequantize_and_gather_k_cache(output, cache, seq, None, table, 32, 0)

    run()
    graph = None
    if graph_replay:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    for multiplier in [1.0, 0.375]:
        live = (latent_cpu.float() * multiplier).to(torch.bfloat16)
        latent.copy_(live)
        graph.replay() if graph is not None else run()
        expected_storage = torch.full((4 * stride,), 7, dtype=torch.uint8)
        expected = expected_storage.as_strided((4, 32, 288), (stride, 288, 1))
        encoded = pack_reference(live, positions_cpu, rope_cpu, ratio)
        for row, slot in enumerate(slots_cpu.tolist()):
            if slot >= 0 and (row + 1) % ratio == 0:
                expected[slot // 32, slot % 32] = encoded[row]
        torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0)
        gathered = unpack_reference(expected)[[2, 0, 3, 1]].reshape(1, 128, 512)
        torch.testing.assert_close(output.cpu(), gathered, rtol=0, atol=0)
        assert (output_storage[:, 1::2] == -77).all()
