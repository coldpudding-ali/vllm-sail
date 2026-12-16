# SPDX-License-Identifier: Apache-2.0
"""Check mixed-history radix selection and M890 FP8 verification scores."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize("threads", [256, 1024])
@pytest.mark.parametrize("width", [16384, 32768, 131072])
def test_radix_mixed_history(threads, width):
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import allocate, raw_select

    torch.manual_seed(29)
    k = 512
    current = [0, 31, 511, 512, 513, 8192, 16384, 16385, 25000]
    current = [min(width - 1, n) for n in current]
    scores = torch.rand(len(current), width, device="cuda")
    # Make the scores unique to check exact membership across a chunk boundary.
    scores = scores.argsort(dim=-1).float()
    positions = torch.tensor(current, dtype=torch.int64, device="cuda")
    workspace, output, starts, table = allocate(scores, k)
    workspace.fill_(222)
    raw_select(
        scores.unsqueeze(1),
        positions,
        table,
        workspace,
        output,
        starts,
        topk=k,
        threads=threads,
    )
    for row, n in enumerate(current):
        count = min(k, n)
        ids = scores[row, :n].topk(count).indices.tolist()
        actual = output[row, 0, :k].tolist()
        assert sorted(actual) == sorted(ids + [-1] * (k - count))
        assert output[row, 0, k].item() == n


@pytest.mark.parametrize("storage", ["fp16", "byte"])
@pytest.mark.parametrize(
    "case", ["tile129", "mtp_groups", "causal_edges", "decode8_1k"]
)
def test_sm80_direct_v1_preserves_oracle_metadata_graph_and_tail(
    monkeypatch, storage, case
):
    """Decode preserves four FMA chains; quantize SM80 E4M3 inputs on CPU only."""
    from functools import partial
    from types import SimpleNamespace

    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.models.step5.common.ops import sparse_indexer_scores as upstream

    from tests.support.step5_score_testing import (
        direct_cases,
        direct_check,
        direct_host_pages,
        direct_host_rows,
    )
    from vllm_sail.models.step5.ops import soft_fp8
    from vllm_sail.models.step5.ops.direct_scores_sm80 import _direct_scores_sm80

    spec = next(x for x in direct_cases() if x["name"] == case) | dict(storage=storage)
    host, seqs = direct_host_rows(spec)
    pages = direct_host_pages(spec)
    tokens, groups, heads = spec["requests"] * spec["query_len"], spec["groups"], 8
    torch.manual_seed(spec["seed"])
    q = (torch.randn(tokens, groups, heads, 256) * 0.125).to(torch.float8_e4m3fn)
    k = (torch.randn(pages.pages, spec["rpb"], 256) * 0.125).to(torch.float8_e4m3fn)
    w = torch.randn(tokens, groups, heads) * 0.2
    if spec["pattern"] == "near_ties":
        q.fill_(0.125)
        k.fill_(0.125)
        k.view(torch.uint8)[:, 1::2, 0] += 1
    if storage == "fp16":
        q, k = q.half().cuda(), k.half().cuda()
    else:
        q, k = (
            q.view(torch.uint8).cuda().view(torch.float8_e4m3fn),
            k.view(torch.uint8).cuda(),
        )
    query = torch.empty(
        (tokens + 1, groups + 1, heads, 256), device="cuda", dtype=q.dtype
    )[1:, 1:]
    if storage == "byte":
        query.view(torch.uint8).copy_(q.view(torch.uint8))
    else:
        query.copy_(q)
    weights = torch.empty((tokens + 1, groups + 1, heads), device="cuda")[1:, 1:]
    weights.copy_(w)
    mean = torch.empty(
        (pages.pages, spec["rpb"] + 1, 256), device="cuda", dtype=k.dtype
    )[:, : spec["rpb"]]
    mean.copy_(k)
    columns = (spec["capacity"] + spec["rpb"] - 1) // spec["rpb"]
    table = torch.empty(
        (spec["requests"], columns + 3), device="cuda", dtype=torch.int32
    )[:, :columns]
    table.copy_(torch.tensor(pages.table, device="cuda", dtype=torch.int32))
    slots = torch.empty(2 * tokens + 1, device="cuda", dtype=torch.int64)[1::2]
    slots.copy_(
        torch.tensor(
            [0 if host[t * groups][0] else -1 for t in range(tokens)], device="cuda"
        )
    )
    seq = torch.empty(2 * spec["requests"] + 1, device="cuda", dtype=torch.int64)[1::2]
    seq.copy_(torch.tensor(seqs, device="cuda"))
    data = SimpleNamespace(
        torch=torch,
        spec=spec,
        host=host,
        host_table=pages.table,
        query=query,
        weights=weights,
        mean=mean,
        table=table,
        slots=slots,
        seq=seq,
    )
    original, calls = upstream._direct_scores, []

    class Recorder:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                args[6].fill_(float("nan"))
                compiled = original[grid](*args, **kwargs)
                values = list(args)
                if values[0].dtype == torch.float8_e4m3fn:
                    values[0] = values[0].view(torch.uint8)
                launch_grid = grid
                if compiled.name.startswith("_direct_scores_sm80"):
                    values[27], launch_grid = 16, (16 * grid[1],)
                    stages = 1 if storage == "fp16" else 2
                    kwargs = dict(kwargs, num_warps=4, num_stages=stages)
                    kernel = _direct_scores_sm80
                else:
                    kernel = soft_fp8._direct_scores
                calls.append(
                    SimpleNamespace(
                        args=values,
                        name=compiled.name,
                        replay=partial(kernel[launch_grid], *values, **kwargs),
                    )
                )
                return compiled

            return run

    monkeypatch.setattr(upstream, "_direct_scores", Recorder())
    for mode in ("v0", "v1"):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", mode)
        scores, metadata = upstream.decode_summary_scores(
            query,
            weights,
            mean,
            table,
            slots,
            seq,
            spec["capacity"],
            num_sms=64,
            row_groups=groups,
            query_len=spec["query_len"],
        )
        calls[-1].scores, calls[-1].metadata = scores, metadata
    assert len(calls) == 2 and calls[1].args[27] == 16
    assert calls[1].name == "_direct_scores_sm80"
    checked = direct_check(data, *calls, oracle_samples=4)
    assert all(x["status"] == "passed" for x in checked["fp32_oracle"].values())


def _sm80_grouped_case(storage, heads, next_n, *, rows=258, regions=641, groups=3):
    """Packed request-local pages, strided Q/weights/lengths and partial spans."""
    from types import SimpleNamespace

    import torch

    from vllm_sail.models.step5.ops import score_pipeline, soft_fp8
    from vllm_sail.models.step5.ops.sparse_attention_opt import grouped_paged_logits

    torch.manual_seed(3015)
    split = (rows // 3 // next_n) * next_n
    starts = (0, split, rows)
    pages = ((regions + 127) // 128) * 4
    q = (torch.randn(rows, groups, heads, 256) * 0.125).to(torch.float8_e4m3fn)
    k = (torch.randn(2 * pages, 32, 256) * 0.125).to(torch.float8_e4m3fn)
    w = torch.randn(rows, groups, heads) * 0.2
    dtype = torch.float16 if storage == "fp16" else torch.float8_e4m3fn
    query = torch.empty((rows + 1, groups + 1, heads, 256), dtype=dtype, device="cuda")[
        1:, 1:
    ]
    if storage == "fp16":
        query.copy_(q.half())
    else:
        query.view(torch.uint8).copy_(q.view(torch.uint8))
    weights = torch.empty((rows + 1, groups + 1, heads), device="cuda")[1:, 1:]
    weights.copy_(w)
    width = 258 if storage == "fp16" else 260
    packed = torch.empty(
        (2 * pages, 32 * width),
        dtype=(torch.float16 if storage == "fp16" else torch.uint8),
        device="cuda",
    )
    packed[:, : 32 * 256].copy_(
        (k.half() if storage == "fp16" else k.view(torch.uint8)).reshape(2 * pages, -1)
    )
    scales = torch.rand(2 * pages, 32) * 0.5 + 0.5
    packed[:, 32 * 256 :].view(torch.float32).copy_(scales)
    packed = packed.view(2 * pages, 32, 1, width)
    host_lengths = [
        max(0, min(regions, regions - 33 + r // 2)) for r in range(rows // next_n)
    ]
    host_lengths[0] = 0
    lengths = torch.empty(2 * len(host_lengths) + 1, dtype=torch.int32, device="cuda")[
        1::2
    ]
    lengths.copy_(torch.tensor(host_lengths, dtype=torch.int32))
    owners = [0 if r < split else 1 for r in range(rows)]
    table = torch.tensor(
        [
            [owners[r * next_n] * pages + p for p in range(pages)]
            for r in range(rows // next_n)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    host = score_pipeline.packed_spans(starts, (rows,), 4)[0][2]
    spans = torch.tensor(host, dtype=torch.int32, device="cuda")

    def reference(*, tile=32, warps=4):
        outputs = torch.empty((groups, rows, regions), device=query.device)
        for g in range(groups):
            qview = query[:, g, :heads].unflatten(0, (-1, next_n))
            qview = qview.view(torch.uint8) if storage == "byte" else qview
            wview = weights[:, g, :heads]
            output = outputs[g]
            soft_fp8._paged_scores_sm90[(rows, (regions + tile - 1) // tile)](
                qview,
                packed,
                wview,
                lengths,
                table,
                output,
                *qview.stride()[:3],
                *wview.stride(),
                packed.stride(0),
                *table.stride(),
                lengths.stride(0),
                regions,
                next_n,
                heads,
                32,
                tile,
                num_warps=warps,
            )
        return outputs

    def candidate(**config):
        result = grouped_paged_logits(
            query,
            weights,
            packed,
            lengths,
            spans,
            regions,
            pages,
            heads,
            next_n,
            groups=groups,
            **config,
        )
        return result.unsqueeze(0) if groups == 1 else result

    return SimpleNamespace(
        query=query,
        weights=weights,
        packed=packed,
        lengths=lengths,
        spans=spans,
        reference=reference,
        candidate=candidate,
        rows=rows,
        regions=regions,
        groups=groups,
        heads=heads,
        next_n=next_n,
        storage=storage,
    )


@pytest.mark.parametrize("storage", ["fp16", "byte"])
@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("next_n", [1, 2])
def test_sm80_grouped_prefill_preserves_scores_selection_and_graph(
    storage, heads, next_n
):
    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    data = _sm80_grouped_case(storage, heads, next_n)
    expected, actual = data.reference(), data.candidate()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(actual.topk(32).indices, expected.topk(32).indices)
    torch.testing.assert_close(data.candidate(), actual, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = data.candidate()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, expected, atol=0, rtol=0)


@pytest.mark.parametrize("storage", ["byte", "fp16"])
@pytest.mark.parametrize("heads", [4, 8, 16])
def test_sm80_grouped_prefill_real_outer_groups_chunks_and_budget(
    monkeypatch, storage, heads
):
    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    from tests.support.step5_attention_cases import prefill_lifecycle_case, resolve_case
    from tests.support.step5_attention_testing import prepare_case
    from tests.support.step5_score_testing import (
        capture_layer_scores,
        check_layer_scores,
    )
    from vllm_sail.models.step5.ops import score_pipeline, sparse_attention_opt

    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", str(int(storage == "fp16")))
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v0")
    case = prefill_lifecycle_case(8, 64, rows=4098 if heads == 4 else 4097)
    case.update(entry="forward", paired=heads == 4)
    rows, groups, padded = case["geometry"]["tokens"], 3, max(8, heads)
    case["tensors"]["query"]["shape"] = [rows, groups * 8, 192]
    case["tensors"]["output"]["shape"] = [rows, groups * 8, 192]
    case["tensors"]["kv_cache"]["shape"][1] = groups
    case["tensors"]["dsa_proxy_query"].update(
        shape=[rows, groups, padded, 256],
        dtype="torch.float16" if storage == "fp16" else "torch.float8_e4m3fn",
    )
    case["tensors"]["dsa_proxy_weights"]["shape"] = [rows, groups, padded]
    case = resolve_case(
        case,
        {k: case["synthetic"][k] for k in ("query_lens", "seq_lens", "topk", "seed")},
    )
    data = prepare_case(case, "flashinfer")
    baseline = capture_layer_scores(data)

    class ForbiddenSM89:
        def __getitem__(self, grid):
            raise AssertionError("SM80 must not launch the SM89 FP8 scorer")

    monkeypatch.setattr(sparse_attention_opt, "_grouped_scores_sm89", ForbiddenSM89())
    for mode, budget, counter in (
        ("v1", 1 << 30, "layer_resident_launches"),
        ("v2", 1 << 30, "layer_compact_launches"),
        ("v3", 0, "compact_chunks"),
        ("v2", 0, "compact_chunks"),
    ):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", mode)
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES", str(budget))
        before = score_pipeline._STATS[counter]
        prior_stats = dict(score_pipeline._STATS)
        actual = capture_layer_scores(data)
        check_layer_scores(data, actual, baseline, oracle_count=3)
        for a, b in zip(actual.scores, baseline.scores, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert actual.selected == baseline.selected
        assert score_pipeline._STATS[counter] > before, {
            "mode": mode,
            "counter": counter,
            "stats_delta": {
                key: value - prior_stats.get(key, 0)
                for key, value in score_pipeline._STATS.items()
                if value != prior_stats.get(key, 0)
            },
        }
        repeated = capture_layer_scores(data)
        torch.testing.assert_close(repeated.output, actual.output, atol=0, rtol=0)
        if mode == "v3" or not budget:
            assert score_pipeline._LAYER_CONTEXT.get() is None
    assert len(actual.scores) == groups * 2


def _sm80_prefill_pair_case(heads, pattern, *, rows=17, width=513, block=64):
    from types import SimpleNamespace

    import torch

    from vllm_sail.models.step5.ops.dsa_native import compiled_op, request_tiles

    torch.manual_seed(3016)
    q = torch.randn((rows + 1, heads, 192), device="cuda", dtype=torch.bfloat16)[1:]
    cache = torch.randn((270, 1, block, 384), device="cuda", dtype=torch.bfloat16) * 0.2
    pages = 8192 // block
    table = torch.stack(
        [
            torch.randperm(270, device="cuda", dtype=torch.int32)[:pages]
            for _ in range(2)
        ]
    )
    owners = torch.tensor(
        [int(r >= rows // 3) for r in range(rows)], device="cuda", dtype=torch.int64
    )
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) % 17 + 8175
    selected = (
        torch.arange(width, device="cuda", dtype=torch.int64).expand(rows, -1).clone()
    )
    if pattern in ("different", "duplicate"):
        selected = torch.stack(
            [torch.randperm(1023, device="cuda")[:width] for _ in range(rows)]
        )
    if pattern == "partial":
        selected[1::2, ::7] += 128
    if pattern == "duplicate":
        selected[:, 1::2] = selected[:, ::2][:, : width // 2]
    if pattern == "edges":
        positions[:5] = torch.tensor(
            [-1, torch.iinfo(torch.int64).max, 0, 8, 15], device="cuda"
        )
        selected[5::3, ::13] = torch.iinfo(torch.int64).max
        selected[6::3, ::17] = -1
    selected[:, -1] = torch.clamp(positions, min=0) // 8
    # The launcher takes at most 16 rows of one request per tile, as the planner
    # uploads them; the owners above split the rows at rows // 3.
    tiles = torch.tensor(
        request_tiles([0, rows // 3, rows], 0, rows), dtype=torch.int32, device="cuda"
    )
    op = compiled_op("prefill_sm80")
    assert op is not None

    def call(query_tile=1, *, output=None, launcher=None):
        if output is None:
            output = torch.full_like(q, 7)
        (op if launcher is None else launcher)(
            q,
            cache,
            selected,
            table,
            owners,
            positions,
            tiles,
            output,
            1024,
            192**-0.5,
            query_tile,
        )
        return output

    return SimpleNamespace(
        call=call,
        q=q,
        cache=cache,
        selected=selected,
        table=table,
        owners=owners,
        positions=positions,
        rows=rows,
        heads=heads,
        width=width,
        pattern=pattern,
    )


def _check_sm80_prefill_pair_oracle(data, actual):
    import torch

    width = data.width
    for row in (0, 2, 5, data.rows - 1):
        pos, owner = int(data.positions[row]), int(data.owners[row])
        if pos < 0 or pos > torch.iinfo(torch.int32).max:
            assert torch.count_nonzero(actual[row]) == 0
            continue
        live = min(width, pos // 8 + 1)
        ids = data.selected[row, width - live :].cpu().tolist()
        # The launcher compacts a prefill selection into a set: a repeated region is read once.
        tokens = [
            int(region) * 8 + t
            for region in sorted(set(ids))
            if 0 <= region <= pos // 8
            for t in range(min(8, pos - int(region) * 8 + 1))
        ]
        if not tokens:
            assert torch.count_nonzero(actual[row]) == 0
            continue
        tokens = torch.tensor(tokens, device="cuda")
        physical = data.table[owner, tokens // data.cache.shape[2]].long()
        kv = data.cache[physical, 0, tokens % data.cache.shape[2]].float()
        logits = data.q[row].float() @ kv[:, :192].T * 192**-0.5
        oracle = logits.softmax(-1) @ kv[:, 192:]
        torch.testing.assert_close(actual[row].float(), oracle, atol=0.001, rtol=0.01)


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize(
    "pattern", ["identical", "partial", "different", "duplicate", "edges"]
)
@pytest.mark.parametrize("width", [5, 513])
def test_sm80_prefill_query_tiles_preserve_selection_order_causality_and_graph(
    heads, pattern, width
):
    """One- and two-query tiles keep selection order, causal edges and exact replay.

    The ppu.tc01 launcher reduces each tile shape in its own order, so the two
    tiles agree to BF16 rounding rather than bitwise; each matches the oracle.
    """
    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    data = _sm80_prefill_pair_case(heads, pattern, width=width)
    expected, actual = data.call(1), data.call(2)
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)
    _check_sm80_prefill_pair_oracle(data, expected)
    _check_sm80_prefill_pair_oracle(data, actual)
    torch.testing.assert_close(data.call(2), actual, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = data.call(2)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, actual, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [32, 64, 96, 128])
@pytest.mark.parametrize("capacity", [8192, 16384, 131072])
@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_direct_fp8_decode_schedule(monkeypatch, rows, capacity, mode):
    import torch
    from vllm.models.step5.nvidia import flashinfer_sparse
    from vllm.platforms import current_platform

    import vllm_sail

    if not current_platform.is_ppu() or not current_platform.is_device_capability(89):
        pytest.skip("Requires an M890 PPU")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.common.ops import sparse_indexer_scores

    launch = flashinfer_sparse.decode_summary_scores
    assert launch is sparse_indexer_scores.decode_summary_scores
    assert hasattr(launch, "__wrapped__")
    torch.manual_seed(29)
    page_size = 8
    pages = capacity // page_size
    q = torch.randn(rows, 1, 8, 256, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.rand(rows, 1, 8, device="cuda")
    mean = torch.randn(pages, page_size, 256, device="cuda").to(torch.float8_e4m3fn)
    table = torch.arange(pages, dtype=torch.int32, device="cuda")
    table = table.expand(rows // 4, -1).contiguous()
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    slots[0] = -1
    lengths = torch.linspace(
        437, capacity * 8, rows // 4, dtype=torch.int32, device="cuda"
    )
    args = (q, weights, mean.view(torch.uint8), table, slots, lengths, capacity)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v0")
    expected, expected_meta = launch(*args, num_sms=39, query_len=4)
    kernel = sparse_indexer_scores._direct_scores
    launches = []

    class RecordLaunch:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                compiled = kernel[grid](*args, **kwargs)
                launches.append((grid, kwargs["num_warps"], compiled.name))
                return compiled

            return run

    monkeypatch.setattr(sparse_indexer_scores, "_direct_scores", RecordLaunch())
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", mode)
    actual, actual_meta = launch(*args, num_sms=39, query_len=4)
    assert len(launches) == 1
    assert launches[0][2] == "_direct_scores_resident"
    for name in ("active", "positions", "current", "lengths", "topk_lengths"):
        torch.testing.assert_close(
            getattr(actual_meta, name), getattr(expected_meta, name)
        )
    live = (
        torch.arange(capacity, device="cuda")[None, :] < expected_meta.lengths[:, None]
    )
    torch.testing.assert_close(actual[live], expected[live], atol=0, rtol=0)


@pytest.mark.parametrize("rows", [16, 32, 64])
@pytest.mark.parametrize("gate_enabled", [False, True])
def test_native_paired_decode(gate_enabled, rows):
    import torch
    from vllm.platforms import current_platform

    import vllm_sail

    if not current_platform.is_ppu() or not current_platform.is_device_capability(89):
        pytest.skip("Requires an M890 PPU")
    vllm_sail.register_out_of_tree()
    from vllm_sail.models.step5.ops.dsa_native import compiled_op

    decode = compiled_op("decode")
    assert decode is not None
    torch.manual_seed(421)
    device, dtype = "cuda", torch.bfloat16
    q = torch.randn((rows, 16, 192), device=device, dtype=dtype)
    cache = torch.randn((128, 1, 64, 384), device=device, dtype=dtype)
    cache.mul_(0.25)
    table = torch.stack(
        [
            torch.randperm(128, device=device, dtype=torch.int32)
            for _ in range(rows // 4)
        ]
    )
    positions = torch.arange(rows, device=device) % 4 + 8188
    active = torch.ones(rows, device=device, dtype=torch.bool)
    active[2::8] = False
    regions = torch.stack(
        [torch.randperm(1023, device=device)[:513] for _ in range(rows)]
    )
    regions[:, -1] = 1023
    regions[1, :4] = -1
    regions[3, :4] = torch.iinfo(torch.int64).max
    gate = torch.randn((rows, 16), device=device, dtype=dtype) if gate_enabled else None
    expected, actual = (torch.full_like(q, 2) for _ in range(2))
    args = (q, cache, regions, table, positions, active)
    decode(*args, expected, 192**-0.5, 4, False, gate, False)
    decode(*args, actual, 192**-0.5, 4, False, gate, True)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0.03)
    assert torch.all(actual[~active] == (0 if gate_enabled else 2))


@pytest.mark.parametrize(("rows", "width"), [(3072, 4096), (4096, 8192)])
def test_prefill_selector_preserves_cutoff_ties(monkeypatch, rows, width):
    import torch
    from vllm.models.step5.common.ops.sparse_indexer import _stable_topk_regions

    from vllm_sail.models.step5.ops.selector_v2 import (
        allocate,
        raw_select,
        select_regions,
    )

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "0")
    torch.manual_seed(164)
    scores = torch.randn(rows, width, device="cuda")
    scores[::2].mul_(64).round_()
    scores[1::8].fill_(0.5)
    scores[3::8, :4] = -torch.inf
    current = (torch.arange(rows, device="cuda") * 3).remainder(width)
    workspace, candidates, starts, table = allocate(scores, 512)
    raw_select(scores.unsqueeze(1), current, table, workspace, candidates, starts)
    scratch = torch.empty((rows, 513), device="cuda", dtype=torch.int32)
    expected = torch.empty_like(scratch, dtype=torch.int64)
    _stable_topk_regions[(rows,)](
        scores,
        current,
        candidates,
        scratch,
        expected,
        width,
        513,
        512,
        512,
        1024,
        1024,
        OUTPUT_ROW=expected.stride(0),
        OUTPUT_WIDTH=expected.shape[1],
        SORT=True,
    )
    torch.testing.assert_close(select_regions(scores, current, 512), expected)


@pytest.mark.parametrize("rows", [16, 64, 128])
@pytest.mark.parametrize("width", [4096, 16384, 32768])
def test_selector_topk_lengths_mirrors_current(rows, width):
    """Reusing int64 current for the int32 topk_lengths mirror must be exact.

    The decode scores and prefill-indexer metadata kernels store
    topk_lengths = current (position >> 3), so selector_v2 feeds current
    straight to the radix kernel instead of casting topk_lengths back to int64.
    """
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    torch.manual_seed(165)
    scores = torch.randn(rows, width, device="cuda")
    scores[::2].mul_(64).round_()
    current = (torch.arange(rows, device="cuda") * 3).remainder(width)
    topk_lengths = current.to(torch.int32)
    baseline = select_regions(scores, current, 512)
    mirrored = select_regions(scores, current, 512, topk_lengths=topk_lengths)
    torch.testing.assert_close(mirrored, baseline, atol=0, rtol=0)
    decode = select_regions(scores, current, 512, topk_lengths=topk_lengths, sort=False)
    torch.testing.assert_close(decode, baseline, atol=0, rtol=0)


@pytest.mark.parametrize("threads", [0, 256, 1024])
@pytest.mark.parametrize("k", [511, 512, 513, 1023, 1024])
@pytest.mark.parametrize("kind", ["finite", "ties", "nan", "inf", "zeros", "short"])
def test_native_stable_sort_matches_triton(threads, k, kind):
    """The fused selector epilogue must equal _stable_topk_regions SORT=True.

    Covers the ignore-NaN cutoff, smallest-ID tie fill, ascending order, -1 left
    padding and current-last, including non-finite and full-context rows.
    """
    import torch
    from vllm.models.step5.common.ops.sparse_indexer import _stable_topk_regions
    from vllm.triton_utils import triton

    from vllm_sail.models.step5.ops.selector_v2 import allocate, raw_select

    torch.manual_seed(77)
    rows, regions = 48, 8192
    scores = torch.randn(rows, regions, device="cuda")
    if kind == "ties":
        scores.mul_(8).round_()
    elif kind == "nan":
        scores[:, ::37] = float("nan")
        scores[::3] = float("nan")
    elif kind == "inf":
        scores[:, ::53] = float("inf")
        scores[:, ::71] = float("-inf")
    elif kind == "zeros":
        scores.mul_(4).round_().mul_(0.25)
        scores[:, ::2] = torch.where(
            scores[:, ::2] >= 0,
            torch.tensor(0.0, device="cuda"),
            torch.tensor(-0.0, device="cuda"),
        )
    if kind == "short":
        current = torch.randint(0, k + 1, (rows,), device="cuda", dtype=torch.int64)
    else:
        current = torch.randint(
            0, regions + 1, (rows,), device="cuda", dtype=torch.int64
        )
        current[::5] = regions  # full-context boundary (native clamps to regions-1)

    workspace, candidates, starts, table = allocate(scores, k)
    raw_select(
        scores.view(rows, 1, regions),
        current,
        table,
        workspace,
        candidates,
        starts,
        topk=k,
        threads=threads,
    )
    cand = candidates.view(rows, k + 1).clone()
    native = torch.empty((rows, k + 1), device="cuda", dtype=torch.int64)
    raw_select(
        scores.view(rows, 1, regions),
        current,
        table,
        workspace,
        candidates,
        starts,
        topk=k,
        threads=threads,
        sorted=native,
    )

    scratch = torch.empty((rows, k + 1), device="cuda", dtype=torch.int32)
    ref = torch.empty((rows, k + 1), device="cuda", dtype=torch.int64)
    _stable_topk_regions[(rows,)](
        scores,
        current,
        cand,
        scratch,
        ref,
        scores.stride(0),
        k + 1,
        k,
        triton.next_power_of_2(k),
        1024,
        triton.next_power_of_2(k + 1),
        OUTPUT_ROW=ref.stride(0),
        OUTPUT_WIDTH=ref.shape[1],
        SORT=True,
    )
    torch.testing.assert_close(native, ref, atol=0, rtol=0)


@pytest.mark.parametrize("invalid", ["packed", "current_overlap"])
def test_native_stable_sort_rejects_invalid_output_contract(invalid):
    """Sort only logical IDs without overwriting the current region input."""
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import allocate, raw_select

    rows, width, k = 2, 512, 8
    scores = torch.randn(rows, width, device="cuda")
    workspace, candidates, starts, table = allocate(scores, k)
    output = torch.empty((rows, k + 1), device="cuda", dtype=torch.int64)
    current = torch.full((rows,), width - 1, device="cuda", dtype=torch.int64)
    if invalid == "current_overlap":
        current = output.view(-1)[:rows]
        current.fill_(width - 1)
    before = current.clone()
    message = "logical region IDs" if invalid == "packed" else "memory location"
    with pytest.raises(RuntimeError, match=message):
        raw_select(
            scores.unsqueeze(1),
            current,
            table,
            workspace,
            candidates,
            starts,
            topk=k,
            packed=invalid == "packed",
            sorted=output,
        )
    torch.testing.assert_close(current, before, atol=0, rtol=0)


@pytest.mark.parametrize("path", ["generic", "decode", "prefill"])
@pytest.mark.parametrize("kind", ["finite", "ties"])
def test_stabilization_writes_every_short_and_mixed_history_row(
    monkeypatch, path, kind
):
    """Fill all short-history and cutoff-tie rows without changing sentinels."""
    import torch
    from vllm.triton_utils import triton

    from vllm_sail.models.step5.ops import selector_v2
    from vllm_sail.models.step5.ops.selector_prefill import _stable_prefill_regions

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT", "0")
    k, rows = 512, 8
    width = 32768 if path == "decode" else 2048
    counts = [0, 1, 31, 511, 512, 513, 777, 1000]
    torch.manual_seed(3017)
    host = torch.randn(rows, width).mul_(4).round_()
    if kind == "ties":
        host.fill_(0.5)
    expected = torch.full((rows, k + 1), -1, dtype=torch.int64)
    for row, count in enumerate(counts):
        ids = host[row, :count].argsort(descending=True, stable=True)[:k].sort().values
        expected[row, k - ids.numel() : k] = ids
        expected[row, k] = count
    scores = torch.empty(rows * width + 1, device="cuda")[1:].view(rows, width)
    scores.copy_(host)
    current = torch.tensor(counts, dtype=torch.int64, device="cuda")
    sentinel = -999999
    guard = torch.full(
        (rows * (k + 1) + 2,), sentinel, dtype=torch.int64, device="cuda"
    )
    output = guard[1:-1].view(rows, k + 1)
    if path == "prefill":
        workspace, candidates, starts, table = selector_v2.allocate(scores, k)
        selector_v2.raw_select(
            scores.unsqueeze(1), current, table, workspace, candidates, starts
        )
        scratch = torch.empty((rows, k + 1), device="cuda", dtype=torch.int32)

        def launch():
            _stable_prefill_regions[(rows,)](
                scores,
                current,
                candidates,
                scratch,
                output,
                scores.stride(0),
                width,
                k,
                512,
                1024,
                triton.next_power_of_2(width),
            )
            return output

    else:
        # Replace only wrapper output allocation to expose missing and
        # out-of-bounds writes.
        original_empty = torch.empty

        def guarded_empty(size, *args, **kwargs):
            if size == (rows, k + 1) and kwargs.get("dtype") == torch.int64:
                return output
            return original_empty(size, *args, **kwargs)

        monkeypatch.setattr(torch, "empty", guarded_empty)
        use_decode = path == "decode"
        assert (
            selector_v2._use_decode_stabilization(rows, width, k, not use_decode, None)
            is use_decode
        )

        def launch():
            return selector_v2.select_regions(scores, current, k, sort=not use_decode)

    for _ in range(2):
        output.fill_(sentinel)
        torch.testing.assert_close(launch().cpu(), expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = launch()
    output.fill_(sentinel)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed.cpu(), expected, atol=0, rtol=0)
    assert guard[0].item() == guard[-1].item() == sentinel


@pytest.mark.parametrize("threads", [256, 1024])
@pytest.mark.parametrize("width", [4096, 32768])
def test_radix_keeps_entire_cutoff_bin(threads, width):
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import allocate, raw_select

    topk = 512
    current = width - 1
    scores = torch.full((1, width), -2.0, device="cuda")
    # Exactly enough winners to take the entire cutoff bin. Give each later
    # streaming chunk its own lower-scoring cutoff bin to exercise merging too.
    scores[0, 4 : 4 + 2 * topk : 2] = 2.0
    if width > 16384:
        scores[0, 16384 : 16384 + topk] = 1.0
    scores[0, current] = 4.0
    positions = torch.tensor([current], device="cuda", dtype=torch.int64)
    workspace, output, starts, table = allocate(scores, topk)
    raw_select(
        scores.unsqueeze(1),
        positions,
        table,
        workspace,
        output,
        starts,
        topk=topk,
        threads=threads,
    )
    assert sorted(output[0, 0, :topk].tolist()) == list(range(4, 4 + 2 * topk, 2))
    assert output[0, 0, topk].item() == current


@pytest.mark.cap80
@pytest.mark.parametrize("threads", [0, 256, 1024])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    ("width", "k"),
    [(512, 8), (4096, 512), (8192, 512), (8192, 1024), (16384, 512), (32768, 512)],
)
def test_sm80_selector_wrapper_matches_cpu_and_replays(
    monkeypatch, fused, sort, threads, width, k
):
    """Full entry preserves exact ties, padding and current-last in views/graphs."""
    import torch
    from vllm.platforms import current_platform

    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E PPU")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT", str(int(fused)))
    torch.manual_seed(197)
    rows = 192
    host = torch.randn(rows, width).mul_(4).round_()
    counts = [min(width - 1, n) for n in [0, 31, k - 1, k, k + 1, width - 1]]
    counts = [counts[i % len(counts)] for i in range(rows)]
    expected = torch.full((rows, k + 1), -1, dtype=torch.int64)
    for row, count in enumerate(counts):
        ids = host[row, :count].argsort(descending=True, stable=True)[:k].sort().values
        expected[row, k - ids.numel() : k] = ids
        expected[row, k] = count
    storage = torch.empty(rows * width + 1, device="cuda")
    scores = storage[1:].view(rows, width)
    scores.copy_(host)
    current = torch.tensor(counts, dtype=torch.int64, device="cuda")
    lengths = current.to(torch.int32)
    for _ in range(3):
        actual = select_regions(
            scores, current, k, topk_lengths=lengths, sort=sort, threads=threads
        )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = select_regions(
            scores, current, k, topk_lengths=lengths, sort=sort, threads=threads
        )
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.cap80
@pytest.mark.parametrize("threads", [0, 256, 1024])
def test_sm80_selector_packed_keeps_page_mapping(threads):
    """Packed retains its launcher; heads/missing pages preserve region/start contracts."""
    import torch
    from vllm.platforms import current_platform

    from vllm_sail.models.step5.ops.selector_v2 import raw_select

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E PPU")
    rows, heads, width, k = 8, 2, 8192, 512
    torch.manual_seed(198)
    host = torch.rand(rows, heads, width).argsort(dim=-1).float()
    scores = host.cuda()
    counts = [0, 31, 511, 512, 513, 4096, 8191, 8192]
    current = torch.tensor(counts, dtype=torch.int64, device="cuda")
    pages = width // 8
    host_table = torch.arange(pages - 1, -1, -1, dtype=torch.int32)
    host_table[::13] = -1
    table = host_table.expand(rows, -1).contiguous().cuda()
    workspace = torch.empty((rows, heads, 0), dtype=torch.int32, device="cuda")
    regions = torch.empty((rows, heads, k + 1), dtype=torch.int32, device="cuda")
    starts = torch.empty_like(regions)
    raw_select(
        scores,
        current,
        table,
        workspace,
        regions,
        starts,
        topk=k,
        packed=True,
        threads=threads,
    )
    regions, starts = regions.cpu(), starts.cpu()
    for row, count in enumerate(counts):
        n = min(count, width - 1)
        for head in range(heads):
            ids = host[row, head, :n].topk(min(n, k)).indices.tolist()
            pairs = []
            for region in ids:
                physical = int(host_table[region // 8])
                pairs.append(
                    (physical * 8 + region % 8, region * 8)
                    if physical >= 0
                    else (-1, -1)
                )
            pairs += [(-1, -1)] * (k - len(ids))
            actual = list(
                zip(
                    regions[row, head, :k].tolist(),
                    starts[row, head, :k].tolist(),
                    strict=True,
                )
            )
            assert sorted(actual) == sorted(pairs)
            physical = int(host_table[n // 8])
            assert regions[row, head, k].item() == (
                physical * 8 + n % 8 if physical >= 0 else -1
            )
            assert starts[row, head, k].item() == (n * 8 if physical >= 0 else -1)


@pytest.mark.parametrize("threads", [256, 1024])
@pytest.mark.parametrize("kind", ["finite", "ties", "nan", "inf", "short"])
@pytest.mark.parametrize("regions", [4096, 8192])
@pytest.mark.parametrize("rows", [3072, 4096])
def test_native_sort_matches_prefill_stabilization(rows, regions, kind, threads):
    """The native epilogue must equal _stable_prefill_regions at prefill shapes.

    _stable_prefill_regions is the single-cutoff specialization of
    _stable_topk_regions SORT=True. This guards bitwise parity, but selector_v2
    keeps the Triton kernel for prefill_special: its specialization is faster
    than the native epilogue at those shapes.
    """
    import torch
    from vllm.triton_utils import triton

    from vllm_sail.models.step5.ops.selector_prefill import _stable_prefill_regions
    from vllm_sail.models.step5.ops.selector_v2 import allocate, raw_select

    torch.manual_seed(166)
    k = 512
    scores = torch.randn(rows, regions, device="cuda")
    if kind == "ties":
        scores.mul_(8).round_()
    elif kind == "nan":
        scores[:, ::37] = float("nan")
        scores[::3] = float("nan")
    elif kind == "inf":
        scores[:, ::53] = float("inf")
        scores[:, ::71] = float("-inf")
    if kind == "short":
        current = torch.randint(0, k + 1, (rows,), device="cuda", dtype=torch.int64)
    else:
        current = torch.randint(
            0, regions + 1, (rows,), device="cuda", dtype=torch.int64
        )
        current[::5] = regions

    workspace, candidates, starts, table = allocate(scores, k)
    raw_select(
        scores.view(rows, 1, regions),
        current,
        table,
        workspace,
        candidates,
        starts,
        topk=k,
        threads=threads,
    )
    cand = candidates.view(rows, k + 1).clone()
    native = torch.empty((rows, k + 1), device="cuda", dtype=torch.int64)
    raw_select(
        scores.view(rows, 1, regions),
        current,
        table,
        workspace,
        candidates,
        starts,
        topk=k,
        threads=threads,
        sorted=native,
    )

    scratch = torch.empty((rows, k + 1), device="cuda", dtype=torch.int32)
    ref = torch.empty((rows, k + 1), device="cuda", dtype=torch.int64)
    _stable_prefill_regions[(rows,)](
        scores,
        current,
        cand,
        scratch,
        ref,
        scores.stride(0),
        regions,
        k,
        512,
        1024,
        triton.next_power_of_2(regions),
    )
    torch.testing.assert_close(native, ref, atol=0, rtol=0)


@pytest.mark.parametrize("heads,block", [(8, 16), (16, 32), (8, 64), (16, 128)])
@pytest.mark.parametrize("scored", [False, True])
def test_sm80_prefill_real_multichunk_matches_flashinfer(
    monkeypatch, heads, block, scored
):
    """Run the production planner and forward with two requests and a one-row chunk tail."""
    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    from tests.support.step5_attention_cases import prefill_lifecycle_case
    from tests.support.step5_attention_testing import (
        capture_selection,
        correctness,
        prepare_case,
    )
    from vllm_sail.models.step5.ops import dsa_native

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "0")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v3")
    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", "0")
    assert dsa_native.compiled_op("prefill_sm80") is not None, "Rebuild SAIL kernels"
    case = prefill_lifecycle_case(heads, block, scored=scored)
    reference = prepare_case(case, "flashinfer")
    correctness(reference, sample_rows=9)
    selected, _ = capture_selection(reference)
    expected = reference.tensors["output"].clone()
    for batch, query_tile in ((False, 1), (True, 1), (False, 2), (True, 2)):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE", str(query_tile))
        monkeypatch.setenv(
            "VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION", str(int(batch))
        )
        native = prepare_case(case, "native")
        plan = native.metadata.step5_runtime[5]
        assert isinstance(plan, dsa_native.NativePrefill)
        assert plan.chunk_rows == (4096, 1)
        assert plan.batch_attention is batch
        result = correctness(native, sample_rows=9)
        actual, _ = capture_selection(native)
        assert actual == selected
        torch.testing.assert_close(
            native.tensors["output"], expected, atol=0.001, rtol=0.01
        )
        assert result["repeated_output_exact"]
        assert plan._bound is None and plan._batch is None
        assert native.metadata.step5_sail_prefill_route["effective"] == "native"
        assert native.metadata.step5_sail_prefill_route["branch"] == "native_sm80"


@pytest.mark.parametrize(
    "fallback", ["plan_missing_op", "bind_missing_op", "sm80_fp8_prefill"]
)
def test_sm80_prefill_real_multichunk_fallback_matches_reference(monkeypatch, fallback):
    import torch
    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    from tests.support.step5_attention_cases import prefill_lifecycle_case
    from tests.support.step5_attention_testing import (
        capture_selection,
        correctness,
        prepare_case,
    )
    from vllm_sail.models.step5.ops import dsa_native

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "0")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v3")
    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", "0")
    assert dsa_native.compiled_op("prefill_sm80") is not None, "Rebuild SAIL kernels"
    case = prefill_lifecycle_case()
    reference = prepare_case(case, "flashinfer")
    selected, _ = capture_selection(reference)
    expected = reference.tensors["output"].clone()
    original = dsa_native.compiled_op

    def missing(kind):
        return None if kind == "prefill_sm80" else original(kind)

    if fallback == "plan_missing_op":
        monkeypatch.setattr(dsa_native, "compiled_op", missing)
    elif fallback == "sm80_fp8_prefill":
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "1")
    native = prepare_case(case, "native")
    plan = native.metadata.step5_runtime[5]
    assert isinstance(plan, dsa_native.NativePrefill) is (fallback == "bind_missing_op")
    if fallback == "bind_missing_op":
        monkeypatch.setattr(dsa_native, "compiled_op", missing)
    correctness(native, sample_rows=9)
    actual, _ = capture_selection(native)
    assert actual == selected
    torch.testing.assert_close(native.tensors["output"], expected, atol=0, rtol=0)
    route = native.metadata.step5_sail_prefill_route
    assert route["effective"] == "flashinfer"
    assert route["reason"] == (
        "sm80_fp8_prefill" if fallback == "sm80_fp8_prefill" else "missing_op"
    )
    if isinstance(plan, dsa_native.NativePrefill):
        assert plan._bound is None and plan._batch is None
