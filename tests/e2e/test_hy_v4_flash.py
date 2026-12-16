# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-free HY4 Flash operator tests on Zhenwu M890."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]

HEAD_DIM, LATENT, PAGE, TOPK = 576, 512, 64, 128
SCALE = HEAD_DIM**-0.5


@pytest.fixture(scope="module")
def runtime():
    # conftest's ppu/cap89 gates run before these strict runtime imports.
    import torch

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.platforms import current_platform

    assert current_platform.is_ppu(), "cap89 device present but PPU plugin not active"
    from vllm.v1.attention.ops import flashmla as mla_ops

    from tests.e2e.kernels import _reference as ref
    from vllm_sail.native import install
    from vllm_sail.native.extensions import import_kernels

    import_kernels(strict=True)
    install()
    assert mla_ops._is_flashmla_available() == (True, None), (
        "M890 requires the SAIL SDK flash_mla wheel and installed provider patch"
    )
    assert mla_ops.is_flashmla_sparse_supported() == (True, None)
    return torch, mla_ops, ref


def _sink_golden(torch, q, kv, indices, lengths, sinks):
    from tests.e2e.kernels.test_flash_mla_numeric import _sparse_golden

    heads = q.shape[-2]
    output, _, lse = _sparse_golden(
        q.float().cpu().reshape(-1, heads, HEAD_DIM),
        kv.float().cpu().reshape(-1, HEAD_DIM),
        indices.cpu().reshape(-1, TOPK),
        lengths.cpu().tolist(),
        SCALE,
    )
    # FlashMLA LSE excludes the zero-valued sink.
    return output * torch.sigmoid(lse - sinks.cpu())[..., None], lse


def _check_attention(torch, ref, output, expected, lse, expected_lse, *, fp8=False):
    from tests.e2e.kernels.test_flash_mla_numeric import _assert_relative_rms

    ref.assert_close(output, expected, "mla")
    _assert_relative_rms(output, expected, 5e-2, "HY4 Flash sink output")
    tolerance = 2e-2 if fp8 else 1e-2
    ref.assert_close(lse, expected_lse, "fp32", atol=tolerance, rtol=tolerance)
    assert output.dtype == torch.bfloat16 and lse.dtype == torch.float32


@pytest.mark.parametrize("heads", [64, 128])
def test_hy4_bf16_sparse_flashmla_sink_topk_length_out(runtime, heads):
    """Nonzero per-head sinks and ragged lengths survive the actual bridge."""
    torch, mla_ops, ref = runtime
    generator = torch.Generator().manual_seed(4101)
    rows, keys = 4, 256
    q = torch.randn(rows, heads, HEAD_DIM, generator=generator).bfloat16().cuda()
    kv = torch.randn(keys, HEAD_DIM, generator=generator).bfloat16().cuda()
    indices = (
        torch.stack(
            [torch.randperm(keys, generator=generator)[:TOPK] for _ in range(rows)]
        )
        .int()
        .cuda()
    )
    indices[:, -8:] = -1
    # Valid-but-unselected tail indices make dropping topk_length observable.
    lengths = torch.tensor([17, 33, 65, 97], dtype=torch.int32, device="cuda")
    sinks = torch.linspace(3.5, 6.5, heads, device="cuda")
    storage = torch.full(
        (rows + 1, heads, LATENT), 123.0, dtype=torch.bfloat16, device="cuda"
    )
    out = storage[:rows]
    output, peak, lse = mla_ops.flash_mla_sparse_fwd(
        q,
        kv[:, None],
        indices[:, None],
        SCALE,
        attn_sink=sinks,
        topk_length=lengths,
        out=out,
    )
    assert output.shape == out.shape and output.data_ptr() == out.data_ptr()
    assert peak.shape == lse.shape == (rows, heads)
    assert bool((storage[rows] == 123.0).all()), "out overran its row extent"
    expected, expected_lse = _sink_golden(torch, q, kv, indices, lengths, sinks)
    _check_attention(torch, ref, output, expected, lse, expected_lse)
    no_sink, _, _ = mla_ops.flash_mla_sparse_fwd(
        q, kv[:, None], indices[:, None], SCALE, topk_length=lengths
    )
    assert (output.float() - no_sink.float()).norm() > 0.25 * no_sink.float().norm()


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("query_len", [1, 6])
def test_hy4_fp8_ds_mla_decode_sink_topk_length(runtime, heads, query_len):
    """Decode the DS-V3.2 656-byte records, including speculative query rows."""
    torch, mla_ops, ref = runtime
    generator = torch.Generator().manual_seed(4201)
    blocks, batch = 4, 2
    tokens = torch.randn(blocks, PAGE, HEAD_DIM, generator=generator).bfloat16()
    # DS-MLA records interleave E4M3 values, FP32 scales and BF16 RoPE.
    scales = torch.exp2(
        torch.randint(-5, -2, (blocks, PAGE, 4), generator=generator).float()
    )
    nope = (
        (tokens[..., :LATENT].float().reshape(blocks, PAGE, 4, 128) / scales[..., None])
        .to(torch.float8_e4m3fn)
        .reshape(blocks, PAGE, LATENT)
    )
    rope = tokens[..., LATENT:].contiguous()
    packed = torch.cat(
        [nope.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)], -1
    )
    storage = torch.zeros(blocks, PAGE + 1, 656, dtype=torch.uint8, device="cuda")
    storage[:, :PAGE].copy_(packed)
    cache = storage[:, :PAGE]
    dequantized = torch.cat(
        [
            (nope.float().reshape(blocks, PAGE, 4, 128) * scales[..., None]).flatten(2),
            rope.float(),
        ],
        -1,
    )
    q = torch.randn(batch, query_len, heads, HEAD_DIM, generator=generator)
    q = q.bfloat16().cuda()
    indices = (
        torch.stack(
            [
                torch.randperm(blocks * PAGE, generator=generator)[:TOPK]
                for _ in range(batch * query_len)
            ]
        )
        .reshape(batch, query_len, TOPK)
        .int()
        .cuda()
    )
    indices[..., -16:] = -1
    lengths = torch.tensor([37, 83], dtype=torch.int32, device="cuda")
    sinks = torch.linspace(3.5, 6.5, heads, device="cuda")
    block_table = torch.zeros(batch, 1, dtype=torch.int32, device="cuda")
    cache_lens = torch.full((batch,), blocks * PAGE, dtype=torch.int32, device="cuda")

    def decode(sink):
        # Variable top-k lengths require a fresh schedule.
        schedule, _ = mla_ops.get_mla_metadata()
        return mla_ops.flash_mla_with_kvcache(
            q=q,
            k_cache=cache.unsqueeze(-2),
            block_table=block_table,
            cache_seqlens=cache_lens,
            head_dim_v=LATENT,
            tile_scheduler_metadata=schedule,
            is_fp8_kvcache=True,
            indices=indices,
            softmax_scale=SCALE,
            attn_sink=sink,
            topk_length=lengths,
        )

    output, lse = decode(sinks)
    assert output.shape == (batch, query_len, heads, LATENT)
    assert lse.shape == (batch, heads, query_len)
    expected, expected_lse = _sink_golden(
        torch, q, dequantized, indices, lengths.repeat_interleave(query_len), sinks
    )
    _check_attention(
        torch,
        ref,
        output,
        expected.reshape_as(output),
        lse,
        expected_lse.reshape(batch, query_len, heads).transpose(1, 2),
        fp8=True,
    )
    no_sink, no_sink_lse = decode(None)
    assert (output.float() - no_sink.float()).norm() > 0.25 * no_sink.float().norm()
    ref.assert_close(lse, no_sink_lse, "fp32", atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", [32, 64])
def test_hy4_indexpool_fp8_paged_logits_group_select(runtime, heads):
    """Real FP8 scoring/selection only; full FlashCompressedIndexer.forward is not covered."""
    torch, _, _ = runtime
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import select_expand_groups

    from vllm_sail.utils import deep_gemm

    generator = torch.Generator().manual_seed(4301)
    rows, blocks, dim, width, ratio, budget = 4, 4, 128, 128, 4, 2
    q_cpu = (torch.randn(rows, 1, heads, dim, generator=generator) / 8).to(
        torch.float8_e4m3fn
    )
    k_cpu = (torch.randn(blocks, PAGE, dim, generator=generator) / 8).to(
        torch.float8_e4m3fn
    )
    k_scales = torch.rand(blocks, PAGE, generator=generator) / 2 + 0.25
    k_scales[2:4, 7], k_scales[2:4, 63] = 4.0, 8.0
    k_scales[0:2, 24] = 16.0  # Strong group 88, invisible to the shorter request.
    q_scales = torch.rand(rows, heads, generator=generator) + 0.25
    head_weights = torch.rand(rows, heads, generator=generator) / heads
    weights = (q_scales * head_weights).cuda()  # Producer folds Q scale once.
    packed = torch.cat(
        [k_cpu.view(torch.uint8).flatten(1), k_scales.view(torch.uint8).flatten(1)], 1
    )
    # SAIL paged MQA reads a value plane then a scale plane, with page padding.
    storage = torch.full(
        (blocks, PAGE + 1, dim + 4), 165, dtype=torch.uint8, device="cuda"
    )
    storage[:, :PAGE].copy_(packed.reshape(blocks, PAGE, dim + 4))
    cache = storage[:, :PAGE].unsqueeze(2)
    table_cpu = torch.tensor([[2, 0], [2, 0], [3, 1], [3, 1]], dtype=torch.int32)
    logical = torch.tensor([0, 260, 363, -1], dtype=torch.int32)
    upper = (logical // ratio).clamp_min(0)
    contexts = upper.clamp_min(1)[:, None].contiguous().cuda()
    q = q_cpu.cuda()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(
        contexts,
        PAGE,
        deep_gemm.get_num_sms(),
        metadata_extra=(1, q.shape[2], dim, q.dtype),
    )
    logits = deep_gemm.fp8_paged_mqa_logits(
        q,
        cache,
        weights,
        contexts,
        table_cpu.cuda(),
        schedule,
        max_model_len=width,
        clean_logits=False,
    )
    assert logits.shape == (rows, width) and logits.dtype == torch.float32
    expected_scores = torch.full((rows, width), float("-inf"))
    for row, end in enumerate(contexts.cpu().flatten().tolist()):
        positions = torch.arange(end)
        pages = table_cpu[row, positions // PAGE].long()
        keys = (
            k_cpu.float()[pages, positions % PAGE]
            * k_scales[pages, positions % PAGE, None]
        )
        queries = q_cpu[row, 0].float() * q_scales[row, :, None]
        expected_scores[row, :end] = (
            (queries @ keys.T).relu() * head_weights[row, :, None]
        ).sum(0)
        torch.testing.assert_close(
            logits[row, :end].cpu(), expected_scores[row, :end], rtol=0.01, atol=0.002
        )
    assert bool((storage[:, PAGE] == 165).all()), "scorer mutated page padding"

    columns = torch.arange(width)
    masked = expected_scores.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    values, groups = masked.topk(budget, dim=-1)
    groups = torch.where(values.isfinite(), groups, torch.iinfo(torch.int32).max)
    groups = groups.sort(-1).values
    active = torch.tensor([True, True, True, False])
    valid = (groups < upper[:, None]) & active[:, None]
    history = groups[..., None] * ratio + torch.arange(ratio)
    history = torch.where(valid[..., None], history, -1)
    tail = upper[:, None] * ratio + torch.arange(ratio)
    tail = torch.where(active[:, None] & (tail <= logical[:, None]), tail, -1)
    candidates = torch.cat([history.flatten(1), tail], -1).int()
    expected = candidates.gather(1, (candidates < 0).int().argsort(dim=-1, stable=True))
    # Poison unspecified tails to expose selection outside the valid prefix.
    logits.masked_fill_((columns[None] >= upper[:, None]).cuda(), 1e6)
    out = torch.empty(rows, (budget + 1) * ratio, dtype=torch.int32, device="cuda")
    select_expand_groups(
        logits,
        upper.cuda(),
        budget,
        logical.cuda(),
        active.cuda(),
        ratio,
        out,
        SparseIndexerTopk("per_row"),
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
