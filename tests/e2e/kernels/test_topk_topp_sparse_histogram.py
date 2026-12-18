# SPDX-License-Identifier: Apache-2.0
"""Compare the installed M890 sampler patch with independent stock vLLM.

Run this file in a dedicated pytest process before any sampler warmup.
"""

import pytest

from tests.support.topk_topp import capture_sampler, load_sampler_pair

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]

ROWS = 4
VOCAB = 32771  # Also exercise the partial not-vector-aligned final block.


@pytest.fixture(scope="module")
def samplers():
    import torch
    from vllm.platforms import current_platform

    is_ppu = getattr(current_platform, "is_ppu", None)
    if not callable(is_ppu) or not is_ppu():
        pytest.skip("requires the SAIL PPU platform, not NVIDIA SM89")
    with torch.cuda.device(0):
        stock, installed = load_sampler_pair()
        yield torch, stock, installed


def _inputs(torch, case):
    device = "cuda:0"
    vocab_idx = torch.arange(VOCAB, device=device, dtype=torch.int32)
    if case == "narrow":
        # Almost the entire vocabulary lies in one non-last first-round bin.
        # Sub-bin jitter forces refinement rather than only a flat tie.
        row = -0.5 - (vocab_idx % 4096).float() * (2.0**-22)
        row[0] = 0.0
    else:
        row = torch.full((VOCAB,), -24.0, device=device, dtype=torch.float32)
        if case == "ties":
            row[:2048] = 0.0
        else:
            row[:1024] = torch.linspace(
                0.0, -2.0, 1024, device=device, dtype=torch.float32
            )
        last_bin_start = -8191.0 / 512.0
        row[-4] = last_bin_start + 2.0**-12
        row[-3] = last_bin_start
        row[-2] = last_bin_start - 2.0**-12
        row[-1] = -float("inf")
    # Different layouts in the same batch, with distinct thresholds.
    logits = torch.stack([row.roll(17 * i) for i in range(ROWS)])
    p = torch.tensor([0.6173, 0.7421, 0.8677, 0.9513], device=device, dtype=torch.float32)
    return logits, p


def _assert_bits(torch, actual, expected):
    torch.testing.assert_close(
        actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "case,top_k", [("tail", None), ("tail", 768), ("ties", None), ("narrow", None)]
)
def test_installed_sampler_matches_stock_eager(samplers, case, top_k):
    torch, stock, installed = samplers
    logits, p = _inputs(torch, case)
    k = None if top_k is None else torch.full_like(p, top_k, dtype=torch.int32)
    expected = stock.apply_top_k_top_p_triton(logits.clone(), k, p)
    actual = installed.apply_top_k_top_p_triton(logits.clone(), k, p)
    _assert_bits(torch, actual, expected)

    # SELF_C is the terminal state of the histogram/gather or radix path.
    # Do not accept a comparison that only exercised the small tier shortcut.
    for module in (stock, installed):
        buffers = module.buffers(logits.device, ROWS, VOCAB)
        assert bool((buffers["state"][:ROWS] == module.SELF_C.value).all())
        if case == "narrow":
            floor = buffers["span"].view(-1, 4)[:ROWS, 1]
            assert bool((floor > module.LOWEST.value).all()), "span never narrowed"


def test_installed_sampler_matches_stock_topk_cut_in_open_last_bin(samplers):
    torch, stock, installed = samplers
    device = "cuda:0"
    top_k = 768  # Bypass the small-selection tiers.
    head_size, tail_size = 128, 2048
    row = torch.full((VOCAB,), -float("inf"), device=device, dtype=torch.float32)
    row[:head_size] = -torch.arange(head_size, device=device, dtype=row.dtype) / 64
    row[head_size : head_size + tail_size] = (
        -24 - torch.arange(tail_size, device=device, dtype=row.dtype) / 1024
    )
    logits = torch.stack([row.roll(17 * i) for i in range(ROWS)])
    k = torch.full((ROWS,), top_k, device=device, dtype=torch.int32)

    # Fewer than k logits precede the open last bin, but at least k are finite.
    # The finite tail fits in WINDOW, so the first round can gather the cut bin.
    last_bin_start = logits.amax(dim=1, keepdim=True) - (stock.BINS - 1) / stock.BIN_SCALE
    above_last_bin = (logits > last_bin_start).sum(dim=1)
    finite = torch.isfinite(logits).sum(dim=1)
    assert bool(((above_last_bin < k) & (k <= finite)).all())
    assert bool(((finite - above_last_bin) <= stock.WINDOW).all())

    expected = stock.apply_top_k_top_p_triton(logits.clone(), k, None)
    actual = installed.apply_top_k_top_p_triton(logits.clone(), k, None)
    _assert_bits(torch, actual, expected)
    for module, output in ((stock, expected), (installed, actual)):
        buffers = module.buffers(logits.device, ROWS, VOCAB)
        assert bool((buffers["state"][:ROWS] == module.SELF_C.value).all())
        # The gather planner stores the selected top-k bin in window slot 2.
        cut_bin = buffers["window"].view(-1, 4)[:ROWS, 2]
        assert bool((cut_bin == module.BINS - 1).all())
        assert bool((torch.isfinite(output).sum(dim=1) == k).all())


@pytest.mark.parametrize("first", [True, False], ids=["open-last-bin", "narrowed-span"])
def test_installed_histogram_matches_stock_bin_counts(samplers, first):
    from vllm.triton_utils import tl, triton

    torch, stock, installed = samplers

    @triton.jit
    def probe(
        logits,
        hist,
        span,
        above,
        tail,
        vocab,
        HISTOGRAM: tl.constexpr,
        FIRST: tl.constexpr,
        CHUNK: tl.constexpr,
        BINS: tl.constexpr,
        BIN_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        HISTOGRAM(
            logits,
            hist,
            span,
            above,
            tail,
            0.0,
            True,
            FIRST,
            tl.program_id(0) * CHUNK,
            vocab,
            CHUNK,
            BINS,
            BIN_SCALE,
            BLOCK,
        )

    if first:
        values = [
            0.0,
            -1 / 1024,
            -1 / 512,
            -1 / 512,
            -1.0,
            -8190 / 512,
            -8191 / 512,
            -16.0,
            -24.0,
            -float("inf"),
        ]
        nonzero = {0: 2, 1: 2, 512: 1, 8190: 1, 8191: 3}
    else:
        # Includes both span endpoints, as well as logits above and below.
        # The inclusive floor (-3) saturates to the final bin.
        values = [
            0.0,
            -0.5,
            -1.0,
            -1 - 1 / 8192,
            -1 - 1 / 4096,
            -1 - 1 / 4096,
            -3 + 2 / 4096,
            -3 + 1 / 4096,
            -3.0,
            -3 - 1 / 4096,
            -4.0,
            -float("inf"),
        ]
        nonzero = {0: 2, 1: 2, 8190: 1, 8191: 2}

    device = "cuda:0"
    block = stock.BLOCK
    sample = torch.tensor(values, device=device, dtype=torch.float32)
    # Two blocks in the first chunk, then a second chunk with a partial block.
    # This checks accumulation across both blocks and programs.
    logits = sample.new_full((2 * block + len(values),), -float("inf"))
    for offset in (0, block, 2 * block):
        logits[offset : offset + len(values)] = sample
    span = sample.new_tensor([-1.0, -3.0, 4096.0, 0.0])
    expected = torch.zeros(stock.BINS, dtype=torch.int32, device=device)
    for index, count in nonzero.items():
        expected[index] = 3 * count

    counts = []
    for module in (stock, installed):
        hist = torch.zeros_like(expected)
        above = torch.zeros(4, dtype=torch.float64, device=device)
        tail = sample.new_tensor([-float("inf"), float("inf")])
        probe[(2,)](
            logits,
            hist,
            span,
            above,
            tail,
            logits.numel(),
            HISTOGRAM=module._histogram,
            FIRST=first,
            CHUNK=2 * block,
            BINS=module.BINS,
            BIN_SCALE=module.BIN_SCALE,
            BLOCK=block,
            num_warps=module.WARPS,
        )
        counts.append(hist)

    for hist in counts:
        torch.testing.assert_close(hist, expected, rtol=0, atol=0)
    torch.testing.assert_close(counts[0], counts[1], rtol=0, atol=0)


def test_installed_sampler_matches_stock_graph_replay(samplers):
    torch, stock, installed = samplers
    first = _inputs(torch, "tail")
    second = _inputs(torch, "narrow")
    graphs = [capture_sampler(torch, module, *first) for module in (stock, installed)]

    # Same graph and addresses, new data and sampling thresholds every replay.
    for logits, p in (first, (second[0], second[1].flip(0)), first):
        expected = stock.apply_top_k_top_p_triton(logits.clone(), None, p)
        for graph, static_logits, static_p in graphs:
            static_logits.copy_(logits)
            static_p.copy_(p)
            graph.replay()
            _assert_bits(torch, static_logits, expected)
        _assert_bits(torch, graphs[0][1], graphs[1][1])
