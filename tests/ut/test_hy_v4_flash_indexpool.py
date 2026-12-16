# SPDX-License-Identifier: Apache-2.0
"""IndexPool CPU tensor control flow with explicit external kernel boundaries."""

from collections import namedtuple
from dataclasses import dataclass, replace

import pytest

from tests.support.source import function

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.requires_runtime

PATCH = "vllm_sail/patch/enhancement/models/hy_v4_flash.py"


@dataclass
class FakeMetadata:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    num_actual_tokens: int = 7
    max_seq_len: int = 10


FakeCache = namedtuple("FakeCache", "prefix kv_cache")


class FakeIndexer:
    ratio, group_budget, num_heads, num_sms = 2, 1, 16, 3
    max_model_len, logits_budget, eps = 257, 128, 1e-5
    rope_parameters, topk = {}, object()


@pytest.fixture
def indexpool(modules):
    layer, calls = FakeIndexer(), {}
    layer.topk_indices_buffer = torch.full((10, 4), 99, dtype=torch.int32)
    layer.k_cache = FakeCache("pool", torch.zeros((4, 64, 132), dtype=torch.uint8))
    layer.tail_cache = FakeCache("tail", torch.full((2, 8, 131), -7.0))
    layer.intra_group_ape = torch.zeros((2, 128))
    layer.key_norm = torch.nn.RMSNorm(128, dtype=torch.float32)
    layer.token_key_projection = layer.query_projection = lambda x: (x, None)
    layer.token_key_norm = lambda x: x
    layer.head_weight_projection = lambda x: (x[:, : layer.num_heads], None)
    layer.key_projection = lambda x: torch.cat((x, x), dim=-1)
    starts = torch.tensor([0, 3, 7], dtype=torch.int32)
    lens = torch.tensor([5, 10], dtype=torch.int32)
    km = FakeMetadata(starts, lens, torch.tensor([[0, 2], [1, 3]], dtype=torch.int32))
    tm = replace(km, block_table=torch.tensor([[0], [1]], dtype=torch.int32))
    context = modules("_fake_indexpool_context", attn_metadata={"pool": km, "tail": tm})
    context.cudagraph_runtime_mode = "NONE"
    graph = modules("_fake_indexpool_graph", FULL="FULL")

    def prepare(keys, pos, tail, tail_table, table, starts, lens, tokens, ratio):
        assert keys.dtype == torch.bfloat16 and tail_table is tm.block_table
        owner = torch.bucketize(torch.arange(tokens), starts[1:], right=True)
        prior = lens[owner] - (starts[owner + 1] - starts[owner])
        logical = prior.clamp_min(0).long() + torch.arange(tokens) - starts[owner]
        live = prior >= 0
        upper = torch.where(live, logical // ratio, 0).int()
        lengths, tables = upper.clamp_min(1)[:, None], table[owner]
        calls["prepared"] = lengths, tables
        calls["events"].append("prepare")
        owners = torch.arange(lens.numel(), dtype=torch.int32)
        raw = keys[starts[:-1], None].repeat(1, ratio, 1).float()
        groups = raw, pos[starts[:-1]], owners, torch.zeros_like(owners)
        query = owner, logical, upper, lengths, tables, live
        return (*groups, live[starts[:-1]], *query)

    def pool(projection, *args):
        cache, table, owners, groups, active = args[5:10]
        assert len(args) == 11 and projection.shape == (2, 2, 256)
        cache[table[owners[active], 0], groups[active], 0] = 17  # Fake marker only.
        calls["events"].append("pool")

    def tails(keys, positions, tail, table, starts, lens):
        active = lens >= starts[1:] - starts[:-1]
        tokens = starts[1:][active] - 1
        tail[table[active, 0], 0, :128] = keys[tokens].float()
        tail[table[active, 0], 0, 128:] = positions[tokens, None].float()
        calls["tail"] = tail.clone()
        calls["events"].append("tail")

    def quantize(query, weights, positions, parameters, padded):
        assert query.shape == (7, layer.num_heads, 128)
        assert positions.tolist() == list(range(7))
        assert padded == (32 if layer.num_heads <= 32 else 64)
        bits = torch.zeros((7, padded, 128), dtype=torch.uint8)
        bits[:, : layer.num_heads] = 56  # E4M3 1.0; no CPU FP8 arithmetic.
        w = torch.zeros((7, padded), dtype=torch.float32)
        w[:, : layer.num_heads] = weights.float()
        calls.update(q=bits.view(torch.float8_e4m3fn), weights=w, bits=bits.clone())
        return calls["q"], w

    def schedule(lengths, page, sms, *, metadata_extra):
        assert lengths.shape == (len(lengths), 1) and lengths.dtype == torch.int32
        assert (page, sms) == (64, layer.num_sms)
        assert metadata_extra == (1, calls["q"].shape[1], 128, torch.float8_e4m3fn)
        calls["events"].append("schedule")
        return lengths

    def score(q, cache, w, lengths, table, metadata, *, max_model_len, clean_logits):
        begin, rows = sum(calls["chunks"]), len(lengths)
        end = begin + rows
        assert calls["events"][:3] == ["prepare", "pool", "tail"]
        assert torch.equal(layer.tail_cache.kv_cache, calls["tail"])
        assert cache.shape == (4, 64, 1, 132)
        assert cache.data_ptr() == layer.k_cache.kv_cache.data_ptr()
        assert q.shape == (rows, 1, calls["q"].shape[1], 128)
        assert q.dtype == torch.float8_e4m3fn and w.dtype == torch.float32
        assert q.data_ptr() == calls["q"][begin:].data_ptr()  # No BF16 copy/cast.
        assert torch.equal(q.view(torch.uint8)[:, 0], calls["bits"][begin:end])
        assert torch.equal(w, calls["weights"][begin:end])
        assert torch.equal(lengths, calls["prepared"][0][begin:end])
        assert table.dtype == torch.int32
        assert torch.equal(table, calls["prepared"][1][begin:end])
        assert metadata is lengths and clean_logits is False
        calls["chunks"].append(rows)
        calls["widths"].append(max_model_len)
        calls["events"].append("score")
        # Bounded logits deliberately increase outside the valid bound.
        return torch.arange(max_model_len).float().div(max_model_len).repeat(rows, 1)

    def select(logits, upper, budget, logical, live, ratio, out, topk):
        assert (budget, ratio, topk) == (1, 2, layer.topk)
        mask = (torch.arange(logits.shape[1])[None] < upper[:, None]) & live[:, None]
        masked = logits.masked_fill(~mask, float("-inf"))
        out.fill_(-1)
        for row, position in enumerate(logical.tolist()):
            if not live[row] or position < 0:
                continue
            groups = masked[row].topk(budget).indices
            groups = groups[groups < upper[row]].sort().values
            recalled = (groups[:, None] * ratio + torch.arange(ratio)).flatten()
            tail = torch.arange(position // ratio * ratio, position + 1)
            indices = torch.cat((recalled, tail)).int()
            out[row, : len(indices)].copy_(indices)
        calls["events"].append("select")

    modules(
        "vllm_sail.utils.deep_gemm",
        get_paged_mqa_logits_metadata=schedule,
        fp8_paged_mqa_logits=score,
    )
    namespace = dict(
        torch=torch,
        get_forward_context=lambda: context,
        IndexPoolMetadata=FakeMetadata,
        CUDAGraphMode=graph,
        POOL_PAGE_SIZE=64,
        cdiv=lambda x, y: (x + y - 1) // y,
        prepare_groups=prepare,
        pool_quantize_write=pool,
        write_tails=tails,
        quantize_query=quantize,
        select_expand_groups=select,
        mqa_logits_mx_inputs=lambda q, scales, w, dtype: (scales, w.to(dtype)),
        mqa_logits_use_mx_scales=lambda: False,
    )
    forward = function(PATCH, "forward", namespace)

    def run():
        calls.clear()
        calls.update(events=[], chunks=[], widths=[])
        hidden = torch.arange(9).bfloat16()[:, None].expand(9, 128).contiguous()
        query = hidden[:, :1].expand(9, layer.num_heads * 128).contiguous()
        return forward(layer, hidden, query, torch.arange(9))

    return run, layer, context, calls


@pytest.mark.parametrize("case", "none zero container missing pool tail".split())
def test_metadata_guards_do_not_touch_kernels(indexpool, case):
    run, layer, context, calls = indexpool
    if case == "zero":
        context.attn_metadata["pool"].num_actual_tokens = 0
    elif case in ("pool", "tail"):
        context.attn_metadata[case] = object()
    else:
        context.attn_metadata = {"none": None, "container": [], "missing": {}}[case]
    if case in ("none", "zero"):
        out = run()
        assert out.shape == (9, 4) and (out == -1).all()
        assert out.data_ptr() == layer.topk_indices_buffer.data_ptr()
        assert (layer.topk_indices_buffer[9:] == 99).all()
    else:
        with pytest.raises(KeyError if case == "missing" else TypeError):
            run()
        assert (layer.topk_indices_buffer == 99).all()
    assert not calls["events"]


@pytest.mark.parametrize("heads", [16, 48, 64])
@pytest.mark.parametrize("chunk, full", [(2, False), (3, True)])
def test_chunks_mask_scores_and_preserve_buffer(indexpool, heads, chunk, full):
    run, layer, context, calls = indexpool
    layer.num_heads = heads
    context.cudagraph_runtime_mode = "FULL" if full else "NONE"
    width = 192 if full else 64  # FULL: ceil(257 / (2 * 64)) * 64, not km's 10.
    layer.logits_budget = width * chunk
    out = run()
    expected = [[0, 1, 2, -1], [0, 1, 2, 3], [2, 3, 4, -1]]
    expected += [[4, 5, 6, -1], [4, 5, 6, 7], [6, 7, 8, -1], [6, 7, 8, 9]]
    assert out[:7].tolist() == expected and (out[7:] == -1).all()
    assert out.data_ptr() == layer.topk_indices_buffer.data_ptr()
    assert calls["chunks"] == ([2, 2, 2, 1] if chunk == 2 else [3, 3, 1])
    assert calls["widths"] == [width] * len(calls["chunks"])
    assert calls["events"][3:] == ["schedule", "score", "select"] * len(calls["chunks"])
    assert layer.k_cache.kv_cache[:2, 0, 0].tolist() == [17, 17]
    assert layer.tail_cache.kv_cache[:, 0, 0].tolist() == [2, 6]
    snapshot = out.clone()
    for metadata in context.attn_metadata.values():
        metadata.seq_lens = torch.tensor([3, 3], dtype=torch.int32)
    again = run()  # First sequence starts at zero; second is inactive.
    assert again.data_ptr() == out.data_ptr() and snapshot[:7].tolist() == expected
    assert again[:3].tolist() == [[0, -1, -1, -1], [0, 1, -1, -1], [0, 1, 2, -1]]
    assert (again[3:] == -1).all() and (layer.topk_indices_buffer[9:] == 99).all()
    layer.logits_budget = width - 1
    with pytest.raises(ValueError, match="single scoring row"):
        run()
    assert calls["events"] == ["prepare", "pool", "tail"] and not calls["chunks"]
