# SPDX-License-Identifier: Apache-2.0
"""PPU 1.0 request-local grouped scoring with software E4M3 or FP16 storage."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from .soft_fp8 import e4m3_dot


@triton.jit(do_not_specialize=["REGIONS", "PAGES"])
def _grouped_scores_sm80(
    Q,
    KV,
    W,
    Lengths,
    Spans,
    Output,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_GROUP: tl.constexpr,
    W_ROW: tl.constexpr,
    W_HEAD: tl.constexpr,
    W_GROUP: tl.constexpr,
    KV_PAGE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    REGIONS,
    PAGES,
    HEADS: tl.constexpr,
    NEXT_N: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    TILE: tl.constexpr,
    WORKERS: tl.constexpr,
    SPAN_COUNT: tl.constexpr,
    OUTPUT_GROUP: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    group, span = program // SPAN_COUNT, program % SPAN_COUNT
    worker = tl.program_id(1)
    first = tl.load(Spans + span * 3).to(tl.int64)
    count = tl.load(Spans + span * 3 + 1)
    owner = tl.load(Spans + span * 3 + 2).to(tl.int64)
    row = first + tl.arange(0, GROUP_ROWS)
    row_valid = tl.arange(0, GROUP_ROWS) < count
    lengths = tl.load(Lengths + row // NEXT_N * LENGTH_STRIDE, row_valid, other=0)
    lengths = tl.minimum(tl.maximum(lengths, 0), REGIONS)
    max_live = tl.max(lengths, 0)
    d = tl.arange(0, 256)
    column = tl.arange(0, GROUP_ROWS * 16)
    query_row, head = first + column // 16, column % 16
    query = tl.load(
        Q
        + group * Q_GROUP
        + query_row[None, :] * Q_ROW
        + head[None, :] * Q_HEAD
        + d[:, None],
        ((column // 16) < count)[None, :] & (head < HEADS)[None, :],
        other=0,
    )
    weights = tl.load(
        W + group * W_GROUP + query_row * W_ROW + head * W_HEAD,
        (column // 16 < count) & (head < HEADS),
        other=0,
    ).to(tl.float32)
    lane = tl.arange(0, GROUP_ROWS * 4)
    for tile in tl.range(worker, tl.cdiv(REGIONS, TILE), WORKERS):
        region = tile.to(tl.int64) * TILE + tl.arange(0, TILE)
        if tile * TILE < max_live:
            valid = (region < REGIONS) & (region < max_live)
            physical = owner * PAGES + region // 32
            key = tl.load(
                KV
                + physical[:, None] * KV_PAGE
                + (region % 32)[:, None] * 256
                + d[None, :],
                valid[:, None],
                other=0,
            )
            dot = tl.maximum(e4m3_dot(key, query), 0.0)
            # Each query retains the baseline's four FP32 FMA chains and sum order.
            sums = tl.full((TILE, GROUP_ROWS * 4), 0, tl.float32)
            for hgroup in tl.static_range(HEADS // 4):
                index = (lane // 4) * 16 + hgroup * 4 + lane % 4
                values = tl.gather(dot, tl.broadcast_to(index[None, :], sums.shape), 1)
                weight = tl.gather(weights, index, 0)
                sums = tl.fma(values, weight[None, :], sums)
            even, odd = tl.split(sums.reshape((TILE * GROUP_ROWS, 2, 2)))
            a, c = tl.split(even)
            b, e = tl.split(odd)
            total = (((a + b) + c) + e).reshape((TILE, GROUP_ROWS))
            scale_step: tl.constexpr = 2 if KV.dtype.element_ty == tl.float16 else 4
            scales = tl.load(
                (KV + physical * KV_PAGE + 32 * 256 + region % 32 * scale_step).to(
                    tl.pointer_type(tl.float32)
                ),
                valid,
                other=0,
            )
            result = tl.where(
                region[:, None] < lengths[None, :],
                total * scales[:, None],
                float("-inf"),
            )
        else:
            result = tl.full((TILE, GROUP_ROWS), float("-inf"), tl.float32)
        tl.store(
            Output + group * OUTPUT_GROUP + row[None, :] * REGIONS + region[:, None],
            result,
            row_valid[None, :] & (region < REGIONS)[:, None],
        )


def grouped_paged_logits_sm80(
    query,
    weights,
    packed,
    lengths,
    spans,
    regions,
    pages,
    heads,
    next_n,
    *,
    group_rows=4,
    tile=32,
    grid_cap=8,
    warps=4,
    groups=1,
):
    """Launch only after request spans and packed-page geometry are validated."""
    if not query.is_cuda or tuple(torch.cuda.get_device_capability(query.device)) != (
        8,
        0,
    ):
        raise ValueError("SM80 grouped scores require PPU 1.0")
    if (query.dtype, packed.dtype) not in (
        (torch.float8_e4m3fn, torch.uint8),
        (torch.float16, torch.float16),
    ):
        raise ValueError("unsupported SM80 grouped score storage")
    if (
        query.ndim != 4
        or weights.ndim != 3
        or packed.ndim != 4
        or any(
            type(n) is not int
            for n in (
                groups,
                regions,
                pages,
                heads,
                next_n,
                group_rows,
                tile,
                grid_cap,
                warps,
            )
        )
        or groups < 1
        or heads not in (4, 8, 16)
        or next_n not in (1, 2)
        or group_rows not in (4, 8, 16)
        or tile not in (32, 64, 128)
        or grid_cap not in (8, 16, 32)
        or warps not in (2, 4, 8)
        or query.shape[1] != groups
        or weights.shape != query.shape[:3]
        or weights.dtype != torch.float32
        or query.shape[-1] != 256
        or query.stride(-1) != 1
        or not packed.is_contiguous()
        or packed.shape[1:] != (32, 1, 256 + 4 // packed.element_size())
        or spans.ndim != 2
        or spans.shape[1] != 3
        or spans.dtype != torch.int32
        or not spans.is_contiguous()
        or lengths.ndim != 1
        or lengths.dtype not in (torch.int32, torch.int64)
        or lengths.numel() != query.shape[0] // next_n
        or query.shape[0] % next_n
        or query.shape[2] < heads
        or regions < 0
        or pages <= 0
        or pages * 32 < regions
        or packed.shape[0] % pages
        or (query.shape[0] > 0 and spans.shape[0] == 0)
        or any(s <= 0 for s in (*query.stride(), *weights.stride(), *lengths.stride()))
        or any(t.device != query.device for t in (weights, packed, lengths, spans))
    ):
        raise ValueError("unsupported SM80 grouped score geometry/configuration")
    output = torch.empty(
        (groups, query.shape[0], regions) if groups > 1 else (query.shape[0], regions),
        dtype=torch.float32,
        device=query.device,
    )
    if query.shape[0] and regions:
        q = query.view(torch.uint8) if query.dtype == torch.float8_e4m3fn else query
        workers = min(triton.cdiv(regions, tile), grid_cap)
        from .sparse_attention_opt import _submit_scores

        _submit_scores(
            _grouped_scores_sm80,
            (groups * spans.shape[0], workers),
            (
                q,
                packed,
                weights,
                lengths,
                spans,
                output,
                query.stride(0),
                query.stride(2),
                query.stride(1),
                weights.stride(0),
                weights.stride(2),
                weights.stride(1),
                packed.stride(0),
                lengths.stride(0),
                regions,
                pages,
                heads,
                next_n,
                group_rows,
                tile,
                workers,
                spans.shape[0],
                query.shape[0] * regions,
            ),
            dict(num_warps=warps),
            dict(
                query=query,
                packed=packed,
                weights=weights,
                lengths=lengths,
                spans=spans,
                output=output,
                regions=regions,
                pages=pages,
                heads=heads,
                next_n=next_n,
                groups=groups,
                group_rows=group_rows,
                tile=tile,
                workers=workers,
                num_warps=warps,
            ),
            "compact_grouped_sm80",
            "prefill",
        )
    return output
