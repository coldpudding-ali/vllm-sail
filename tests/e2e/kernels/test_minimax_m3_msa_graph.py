# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the real M3 indexer-to-sparse-attention chain with shared graph bases."""

from __future__ import annotations

from itertools import accumulate
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a real PPU/CUDA device", allow_module_level=True)
pytest.importorskip("vllm")

import vllm_sail  # noqa: E402

vllm_sail.register_out_of_tree()

from vllm.platforms import current_platform  # noqa: E402

if not current_platform.is_ppu():
    pytest.skip("requires a PPU platform (is_ppu() is False)", allow_module_level=True)

from tests.e2e.kernels import _reference as ref  # noqa: E402
from vllm_sail.models.minimax_m3_msa.adapter import require_sail_msa_ops  # noqa: E402
from vllm_sail.models.minimax_m3_msa.attention import (  # noqa: E402
    MiniMaxM3SparseSailMSAMetadataBuilder,
)
from vllm_sail.models.minimax_m3_msa.common import (  # noqa: E402
    PAGE_SIZE,
    DecodeGraphBuffers,
    DecodeGraphState,
    graph_capacity,
    select_graph_capacity,
)
from vllm_sail.models.minimax_m3_msa.indexer import (  # noqa: E402
    MiniMaxM3IndexerSailMSAMetadataBuilder,
)

pytestmark = [pytest.mark.ppu, pytest.mark.requires_runtime]

NUM_REQS = 4
MAX_TOKENS = 32
CONTEXT = 384
NUM_KV_HEADS = 4
NUM_Q_HEADS = 8
HEAD_DIM = 128
TOPK = 16
NUM_PAGES = NUM_REQS * (CONTEXT // PAGE_SIZE)
_STORAGE = (
    "workspace",
    "qo_lens",
    "kv_lens",
    "qo_offsets",
    "table",
    "indices",
    "pages",
    "score",
    "topk_workspace",
)


def _metadata(query_len, qo, kv, epoch, device, max_pages=3):
    table = [
        [((row * 3 + col) * 5 + epoch) % NUM_PAGES for col in range(max_pages)]
        for row in range(NUM_REQS)
    ]
    return SimpleNamespace(
        num_reqs=NUM_REQS,
        num_actual_tokens=NUM_REQS * query_len,
        max_query_len=query_len,
        query_start_loc=torch.tensor(
            [0, *accumulate(qo)], dtype=torch.int32, device=device
        ),
        seq_lens=torch.tensor(kv, dtype=torch.int32, device=device),
        max_seq_len=max(kv),
        block_table_tensor=torch.tensor(table, dtype=torch.int32, device=device),
    )


def _anchors(owner):
    return {
        name: (tensor, tensor.data_ptr(), tensor.untyped_storage().data_ptr())
        for name in _STORAGE
        if (tensor := getattr(owner, name)) is not None
    }


def _assert_storage(owner, anchors, states):
    for name, (tensor, pointer, base) in anchors.items():
        assert getattr(owner, name) is tensor
        assert tensor.data_ptr() == pointer
        assert tensor.untyped_storage().data_ptr() == base
        for state in states:
            view = getattr(state, name, None)
            if view is not None:
                assert view.data_ptr() == pointer
                assert view.untyped_storage().data_ptr() == base
    for state in states:
        assert state.plan[3]["graph_safe"]
        assert not state.plan[3]["MM-SA-Nv"]
        if state.score is not None:
            assert (
                state.plan[3]["max_k_tiles"]
                == state.max_k_tiles
                == state.score.shape[1]
            )
        for tensor in state.plan[3].values():
            if isinstance(tensor, torch.Tensor):
                assert tensor.untyped_storage().data_ptr() == anchors["workspace"][2]


def _dense_causal_sdpa(q, kv_cache, table, qo, kv, topk=None):
    q = q.float().cpu()
    k_cache, v_cache = kv_cache.split(HEAD_DIM, dim=-1)
    outputs, begin = [], 0
    for row, (q_len, kv_len) in enumerate(zip(qo, kv, strict=True)):
        if q_len == 0:
            continue
        pages = table[row, : (kv_len + PAGE_SIZE - 1) // PAGE_SIZE].long()
        k = k_cache[pages].permute(0, 2, 1, 3).reshape(-1, NUM_KV_HEADS, HEAD_DIM)
        v = v_cache[pages].permute(0, 2, 1, 3).reshape(-1, NUM_KV_HEADS, HEAD_DIM)
        k = k[:kv_len].repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, dim=1)
        v = v[:kv_len].repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, dim=1)
        mask = torch.arange(kv_len)[None, :] <= (
            torch.arange(q_len)[:, None] + kv_len - q_len
        )
        if topk is not None:
            selected = topk[begin : begin + q_len].transpose(0, 1)
            selected = selected.repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, dim=0)
            visible = (
                torch.arange(kv_len)[None, None, :, None] // PAGE_SIZE
                == selected[:, :, None, :]
            ).any(dim=-1)
            mask = mask & visible
        out = torch.nn.functional.scaled_dot_product_attention(
            q[begin : begin + q_len].transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=HEAD_DIM**-0.5,
        )
        outputs.append(out[0].transpose(0, 1))
        begin += q_len
    return torch.cat(outputs)


def _assert_replay(index_state, attention_state, topk, md, qo, kv, score_before_topk):
    pages = [
        position // PAGE_SIZE + 1
        for q_len, kv_len in zip(qo, kv, strict=True)
        for position in range(kv_len - q_len, kv_len)
    ]
    pages += [0] * (index_state.tokens - len(pages))
    expected_pages = torch.tensor(pages, dtype=torch.int32)
    raw_score = (
        score_before_topk[: index_state.score.numel()]
        .view_as(index_state.score)
        .cpu()
        .clone()
    )
    _assert_native_topk(raw_score, expected_pages, topk.cpu(), 1, 1)
    assert bool((topk[sum(qo) :] == -1).all())

    page_counts = [(length + PAGE_SIZE - 1) // PAGE_SIZE for length in kv]
    table = md.block_table_tensor.cpu()
    page_offsets = [0, *accumulate(page_counts)]
    torch.testing.assert_close(index_state.pages.cpu(), expected_pages, atol=0, rtol=0)
    assert attention_state.pages is None
    for state in (index_state, attention_state):
        torch.testing.assert_close(
            state.qo_offsets.cpu(),
            md.query_start_loc.cpu(),
            atol=0,
            rtol=0,
        )
        if state is attention_state:
            indptr = [
                page_offsets[row] for row, q_len in enumerate(qo) for _ in range(q_len)
            ]
            indptr += [page_offsets[-1]] * (state.tokens + 1 - len(indptr))
        else:
            indptr = page_offsets
        torch.testing.assert_close(
            state.plan[3]["kv_page_indptr"].cpu(),
            torch.tensor(indptr, dtype=torch.int32),
            atol=0,
            rtol=0,
        )
        for row, q_len in enumerate(qo):
            if q_len:
                begin, end = page_offsets[row : row + 2]
                torch.testing.assert_close(
                    state.indices[begin:end].cpu(),
                    table[row, : page_counts[row]],
                    atol=0,
                    rtol=0,
                )

    score = index_state.score.float().cpu()
    assert bool(torch.isneginf(score[:, max(page_counts) :, :]).all())
    assert bool(torch.isneginf(score[:, :, sum(qo) :]).all())
    expected_score = raw_score.clone()
    for token, count in enumerate(pages):
        assert bool(torch.isfinite(raw_score[:, :count, token]).all())
        assert bool(torch.isneginf(raw_score[:, count:, token]).all())
        if count:
            expected_score[:, 0, token] = 1.0e30
            expected_score[:, count - 1, token] = 1.0e29
    torch.testing.assert_close(index_state.score.cpu(), expected_score, atol=0, rtol=0)
    # Tile 1 is not forced when three pages are visible: OnlyScore must write it.
    middle = score[:, 1, expected_pages == 3]
    assert bool(torch.isfinite(middle).all())
    assert bool((middle.abs() < 1e20).all())


@pytest.mark.parametrize(
    "fp8",
    [
        pytest.param(False, id="bf16"),
        pytest.param(True, marks=pytest.mark.cap89, id="fp8"),
    ],
)
@pytest.mark.parametrize("model_max", [CONTEXT, 129 * PAGE_SIZE + 1])
@torch.inference_mode()
def test_decode_and_spec_verify_replay_shared_storage(fp8, model_max, monkeypatch):
    """q1/q8 graphs survive remaps, ragged rows and K128/full capacity switches."""
    monkeypatch.setenv("PPU_LIB_PERF_INSTRUMENT", "0")
    monkeypatch.setenv("PPU_LIB_SHOW_PARAMS", "0")
    pytest.importorskip("msa_for_sail")
    ops = require_sail_msa_ops()
    if fp8:
        assert torch.cuda.get_device_capability() == (8, 9)

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=MAX_TOKENS, max_num_seqs=NUM_REQS
        ),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        model_config=SimpleNamespace(max_model_len=model_max),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
    )
    for builder in (
        MiniMaxM3IndexerSailMSAMetadataBuilder,
        MiniMaxM3SparseSailMSAMetadataBuilder,
    ):
        assert builder.supports_varlen_decode() is False
        assert builder._use_varlen_decode(config) is False
    index_owner = DecodeGraphBuffers(
        config,
        device,
        NUM_KV_HEADS,
        1,
        0,
        torch.bfloat16 if fp8 else torch.float32,
        fp8,
    )
    attention_owner = DecodeGraphBuffers(
        config,
        device,
        NUM_Q_HEADS,
        NUM_KV_HEADS,
        TOPK,
        None,
        fp8,
    )
    owners = (index_owner, attention_owner)
    anchors = tuple(_anchors(owner) for owner in owners)
    max_pages = (model_max + PAGE_SIZE - 1) // PAGE_SIZE
    full_tiles = (max_pages + 127) // 128 * 128
    for owner in owners:
        assert (owner.max_reqs, owner.max_tokens, owner.max_kv_len) == (
            4,
            32,
            model_max,
        )
        assert (owner.max_pages, owner.max_k_tiles, owner.max_query_len) == (
            max_pages,
            full_tiles,
            8,
        )
    for name in anchors[0].keys() & anchors[1].keys():
        assert anchors[0][name][2] != anchors[1][name][2]
    assert index_owner.pages is not None and index_owner.score is not None
    assert attention_owner.pages is None and attention_owner.score is None
    assert all(not hasattr(owner, "page_offsets") for owner in owners)

    generator = torch.Generator(device=device).manual_seed(20261209)
    index_q = torch.randn(
        MAX_TOKENS,
        NUM_KV_HEADS,
        HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    ).to(dtype)
    index_k = torch.randn(
        NUM_PAGES,
        1,
        PAGE_SIZE,
        HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    ).to(dtype)
    query = torch.randn(
        MAX_TOKENS,
        NUM_Q_HEADS,
        HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    ).to(dtype)
    cache = torch.randn(
        NUM_PAGES,
        NUM_KV_HEADS,
        PAGE_SIZE,
        2 * HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    cache[..., HEAD_DIM:].add_(
        torch.arange(NUM_PAGES, device=device).view(-1, 1, 1, 1) * 0.25
    )
    cache = cache.to(dtype)
    cache_storage = cache.view(torch.uint8) if fp8 else cache
    cache = cache_storage.view(dtype)
    k_cache, v_cache = cache.split(HEAD_DIM, dim=-1)
    assert k_cache.stride(2) == 2 * HEAD_DIM
    k_cache, v_cache = k_cache.permute(0, 2, 1, 3), v_cache.permute(0, 2, 1, 3)
    assert k_cache.shape == (NUM_PAGES, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM)
    assert k_cache.stride(1) == 2 * HEAD_DIM
    oracle_cache = cache.float().cpu()
    topk = torch.full(
        (MAX_TOKENS, NUM_KV_HEADS, TOPK), -1, dtype=torch.int32, device=device
    )
    score_before_topk = torch.empty_like(index_owner.score)
    output = torch.empty(
        (MAX_TOKENS, NUM_Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    io_anchors = [
        (tensor, tensor.data_ptr(), tensor.untyped_storage().data_ptr())
        for tensor in (
            index_q,
            index_k,
            query,
            cache_storage,
            k_cache,
            v_cache,
            topk,
            score_before_topk,
            output,
        )
    ]

    def get_states(md):
        tiles = select_graph_capacity(md.max_seq_len, full_tiles)
        with graph_capacity(tiles):
            states = tuple(owner.get(md) for owner in owners)
        for state in states:
            assert state.max_k_tiles == tiles
            assert state.max_kv_len == min(model_max, tiles * PAGE_SIZE)
        score = states[0].score
        assert score.shape == (NUM_KV_HEADS, tiles, md.num_actual_tokens)
        assert score.is_contiguous()
        assert score.stride() == (tiles * md.num_actual_tokens, md.num_actual_tokens, 1)
        return states

    warmups = (
        (1, (1, 1, 1, 1), (128, 256, 384, 17), 0),
        (8, (8, 8, 8, 8), (132, 260, 384, 8), 1),
    )
    if model_max > 128 * PAGE_SIZE:
        warmups += (
            (1, (1, 1, 1, 1), (model_max, 256, 384, 17), 2),
            (8, (8, 8, 8, 8), (model_max, 260, 384, 8), 3),
        )
    buckets = {}
    for query_len, qo, kv, epoch in warmups:
        md = _metadata(query_len, qo, kv, epoch, device, max_pages)
        states = get_states(md)
        buckets[(query_len, states[0].max_k_tiles)] = states
    if full_tiles > 128:
        for query_len in (1, 8):
            for i in range(len(owners)):
                assert (
                    buckets[(query_len, 128)][i]
                    is not buckets[(query_len, full_tiles)][i]
                )

    def run_chain(states):
        index_state, attention_state = states
        tokens = index_state.tokens
        index_state.prepare()
        assert index_state.plan[3]["max_k_tiles"] == index_state.score.shape[1]
        ops.fmha_sail(
            index_q[:tokens],
            index_k,
            index_k,
            index_state.plan,
            kv_indices=index_state.indices,
            max_score=index_state.score,
            output_o=False,
            output_maxscore=True,
            max_score_dtype=index_state.score.dtype,
            sm_scale=HEAD_DIM**-0.5,
        )
        score_before_topk[: index_state.score.numel()].view_as(index_state.score).copy_(
            index_state.score
        )
        index_state.select_topk(topk[:tokens], TOPK, 1, 1)
        attention_state.prepare()
        returned, score = ops.fmha_sail(
            query[:tokens],
            k_cache,
            v_cache,
            attention_state.plan,
            kv_indices=attention_state.indices,
            kv_block_indexes=topk[:tokens],
            out=output[:tokens],
            sm_scale=HEAD_DIM**-0.5,
            output_o=True,
            output_maxscore=False,
        )
        assert returned.data_ptr() == output.data_ptr()
        assert score is None

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    # Warm every native/Triton variant, including both score strides, before capture.
    with torch.cuda.stream(stream):
        for query_len, qo, kv, epoch in warmups:
            md = _metadata(query_len, qo, kv, epoch, device, max_pages)
            states = get_states(md)
            for _ in range(3):
                run_chain(states)
    stream.synchronize()

    graphs = {}
    for query_len, qo, kv, epoch in warmups:
        md = _metadata(query_len, qo, kv, epoch, device, max_pages)
        states = get_states(md)
        assert all(
            state is saved
            for state, saved in zip(
                states, buckets[(query_len, states[0].max_k_tiles)], strict=True
            )
        )
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run_chain(states)
        graphs[(query_len, states[0].max_k_tiles)] = graph
    torch.cuda.synchronize()

    cases = (
        (1, (1, 1, 1, 0), (128, 256, 384, 0), 0),
        (8, (8, 8, 8, 0), (132, 260, 384, 0), 1),
        (1, (1, 1, 0, 0), (129, 257, 0, 0), 2),
        (8, (8, 0, 8, 0), (129, 257, 257, 0), 3),
        (1, (1, 1, 0, 0), (17, 1, 0, 0), 4),
        (8, (3, 0, 5, 0), (19, 128, 131, 0), 5),
        (1, (1, 1, 0, 0), (128, 129, 0, 0), 6),
        (8, (0, 8, 1, 0), (0, 8, 1, 0), 7),
        *warmups,
    )
    if model_max > 128 * PAGE_SIZE:
        cases += (
            (1, (1, 1, 1, 0), (16384, 257, 128, 0), 10),
            (1, (1, 1, 1, 0), (16385, 257, 128, 0), 11),
            (8, (8, 0, 8, 0), (16384, 0, 257, 0), 12),
            (8, (8, 0, 8, 0), (16385, 0, 257, 0), 13),
            (1, (1, 1, 0, 0), (128, 129, 0, 0), 14),
            (8, (8, 0, 8, 0), (model_max, 0, 257, 0), 15),
        )
    for query_len, qo, kv, epoch in cases:
        md = _metadata(query_len, qo, kv, epoch, device, max_pages)
        states = get_states(md)
        assert all(
            state is saved
            for state, saved in zip(
                states, buckets[(query_len, states[0].max_k_tiles)], strict=True
            )
        )
        index_owner.score.fill_(23)
        topk.fill_(-7)
        output.fill_(float("nan"))
        graphs[(query_len, states[0].max_k_tiles)].replay()
        torch.cuda.synchronize()
        tokens = NUM_REQS * query_len
        _assert_replay(*states, topk[:tokens], md, qo, kv, score_before_topk)
        assert bool((index_owner.score[states[0].score.numel() :] == 23).all())
        expected = _dense_causal_sdpa(
            query,
            oracle_cache,
            md.block_table_tensor.cpu(),
            qo,
            kv,
            topk=topk[:tokens].cpu() if max(kv) > TOPK * PAGE_SIZE else None,
        )
        ref.assert_close(
            output[: sum(qo)],
            expected,
            "attention_fp8" if fp8 else "attention",
            msg=f"q{query_len}, qo={qo}, kv={kv}, remap={epoch}",
        )
        for i, owner in enumerate(owners):
            _assert_storage(owner, anchors[i], [pair[i] for pair in buckets.values()])
            assert len(owner.states) == len(buckets)
            assert set(owner.states) == {
                (NUM_REQS, NUM_REQS * q, q, tiles) for q, tiles in buckets
            }
        for tensor, pointer, base in io_anchors:
            assert tensor.data_ptr() == pointer
            assert tensor.untyped_storage().data_ptr() == base


def _assert_native_topk(score, pages, output, init_blocks, local_blocks):
    heads, _, tokens = score.shape
    assert output.shape == (tokens, heads, TOPK)
    for token, count in enumerate(pages.tolist()):
        valid = min(count, TOPK)
        for head in range(heads):
            chosen = output[token, head, :valid].long()
            assert bool((output[token, head, valid:] == -1).all())
            assert bool(((chosen >= 0) & (chosen < count)).all())
            assert bool((chosen[1:] > chosen[:-1]).all())  # sorted and unique
            if count <= TOPK:
                torch.testing.assert_close(chosen, torch.arange(count), atol=0, rtol=0)
                continue
            effective = score[head, :count, token].clone()
            effective[: min(init_blocks, count)] = 1.0e30
            if local_blocks:
                # Match the old helper's local overwrite of any init overlap.
                effective[max(count - local_blocks, 0) :] = 1.0e29
            effective = effective.float()
            threshold = effective.topk(TOPK).values[-1]
            assert bool((effective[chosen] >= threshold).all())
            higher = torch.nonzero(effective > threshold).flatten().tolist()
            assert set(higher) <= set(chosen.tolist())


def _native_score_input(dtype, heads, tiles, pages, pattern, generator, reverse):
    tokens = pages.numel()
    if pattern == "random":
        score = torch.randn(heads, tiles, tokens, generator=generator)
        if reverse:
            score = score.flip(1)
    elif pattern == "ties":
        score = torch.randint(
            -2, 3, (heads, tiles, tokens), generator=generator
        ).float()
    elif pattern == "signed-zero":
        score = torch.zeros((heads, tiles, tokens))
        score[:, ::2, :] = -0.0
    else:
        assert pattern == "-inf"
        score = torch.full((heads, tiles, tokens), -1.0)
        score[:, :, pages == tiles] = -float("inf")
    # Native selection receives the -inf padding left by OnlyScore.
    for token, count in enumerate(pages.tolist()):
        score[:, count:, token] = -float("inf")
    return score.to(dtype)


@torch.inference_mode()
def test_native_decode_topk_preserves_bf16_forced_score_rounding():
    score = torch.full((1, 128, 1), -float("inf"), dtype=torch.bfloat16, device="cuda")
    score[0, 1:16, 0] = float("inf")
    score[0, 16, 0] = 1.0e30
    pages = torch.tensor([17], dtype=torch.int32, device="cuda")
    output = torch.empty((1, 1, TOPK), dtype=torch.int32, device="cuda")
    original = score.cpu()
    state = SimpleNamespace(
        score=score,
        pages=pages,
        max_k_tiles=score.shape[1],
        buffers=SimpleNamespace(
            max_k_tiles=128,
            topk_workspace=torch.empty(score.numel(), device="cuda", dtype=score.dtype),
        ),
    )
    DecodeGraphState.select_topk(state, output, TOPK, 1, 0)
    torch.cuda.synchronize()
    _assert_native_topk(original, pages.cpu(), output.cpu(), 1, 0)
    torch.testing.assert_close(score[0, 0, 0].cpu(), original[0, 16, 0], atol=0, rtol=0)


@pytest.mark.parametrize("tiles", [128, 256, 1920, 2048, 2560, 8192])
@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 1), (1, 4)])
@torch.inference_mode()
def test_native_decode_topk_replays_dynamic_pages_and_scores(
    tiles, init_blocks, local_blocks
):
    """Native selection replay with causal pages, numeric ties and fixed storage."""
    dtype = torch.bfloat16
    device = torch.device("cuda", torch.cuda.current_device())
    boundaries = (0, 1, 15, 16, 17, 32, 127, 128, 129, 512, 513, 1817, tiles - 1, tiles)
    counts = torch.tensor(
        sorted({n for n in boundaries if n <= tiles}), dtype=torch.int32
    )
    heads, tokens = 3, counts.numel()
    generator = torch.Generator().manual_seed(20261209)
    sentinel = -77
    score_storage = torch.full(
        (16 + heads * tiles * tokens + 16,), 123, dtype=dtype, device=device
    )
    score = score_storage[16:-16].view(heads, tiles, tokens)
    pages_storage = torch.full(
        (tokens + 4,), sentinel, dtype=torch.int32, device=device
    )
    pages = pages_storage[2:-2]
    output_storage = torch.full(
        (16 + tokens * heads * TOPK + 16,), sentinel, dtype=torch.int32, device=device
    )
    output = output_storage[16:-16].view(tokens, heads, TOPK)
    workspace_storage = torch.full_like(score_storage, 123)
    workspace = workspace_storage[16:-16]
    state = SimpleNamespace(
        score=score,
        pages=pages,
        max_k_tiles=score.shape[1],
        buffers=SimpleNamespace(max_k_tiles=tiles, topk_workspace=workspace),
    )
    assert score.is_contiguous() and output.is_contiguous()
    assert score.stride() == (tiles * tokens, tokens, 1)
    io_anchors = [
        (tensor, tensor.data_ptr(), tensor.untyped_storage().data_ptr())
        for tensor in (score, pages, output, workspace)
    ]
    assert all(pointer != base for _, pointer, base in io_anchors)

    initial = _native_score_input(
        dtype, heads, tiles, counts, "random", generator, reverse=False
    )
    score.copy_(initial)
    pages.copy_(counts)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            DecodeGraphState.select_topk(state, output, TOPK, init_blocks, local_blocks)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        DecodeGraphState.select_topk(state, output, TOPK, init_blocks, local_blocks)
    torch.cuda.synchronize()

    replays = (
        (counts, "random"),
        (counts.flip(0), "ties"),
        (counts.roll(3), "-inf"),
        (counts.flip(0), "signed-zero"),
        (counts, "random"),
    )
    for step, (current_pages, pattern) in enumerate(replays):
        expected_score = _native_score_input(
            dtype,
            heads,
            tiles,
            current_pages,
            pattern,
            generator,
            reverse=bool(step % 2),
        )
        score.copy_(expected_score)
        pages.copy_(current_pages)
        output_storage.fill_(sentinel)
        graph.replay()
        torch.cuda.synchronize()
        _assert_native_topk(
            expected_score, current_pages, output.cpu(), init_blocks, local_blocks
        )
        forced_score = expected_score.clone()
        for token, count in enumerate(current_pages.tolist()):
            forced_score[:, : min(init_blocks, count), token] = 1.0e30
            if local_blocks:
                forced_score[:, max(count - local_blocks, 0) : count, token] = 1.0e29
        torch.testing.assert_close(score.cpu(), forced_score, atol=0, rtol=0)
        for storage in (score_storage, workspace_storage):
            assert bool((storage[:16] == 123).all())
            assert bool((storage[-16:] == 123).all())
        torch.testing.assert_close(pages.cpu(), current_pages, atol=0, rtol=0)
        assert bool((pages_storage[:2] == sentinel).all())
        assert bool((pages_storage[-2:] == sentinel).all())
        assert bool((output_storage[:16] == sentinel).all())
        assert bool((output_storage[-16:] == sentinel).all())
        for tensor, pointer, base in io_anchors:
            assert tensor.data_ptr() == pointer
            assert tensor.untyped_storage().data_ptr() == base
