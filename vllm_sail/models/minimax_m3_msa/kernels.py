# SPDX-License-Identifier: Apache-2.0
"""Decode metadata and per-token init/local block forcing.

``sparse_topk_select`` can force blocks from the start/end of the sequence, but
its ``num_valid_pages`` is a batch-wide scalar while vLLM's rows have different
causal page counts. Applying forcing per token keeps the init/local block
selection correct for every row, independent of the batch-wide padding width.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_INIT_SCORE = 1.0e30
_LOCAL_SCORE = 1.0e29


@triton.jit
def _force_init_local_scores_kernel(
    score_ptr,  # [heads, tiles, tokens] contiguous
    pages_ptr,  # int32 [tokens] causal page count
    stride_h,
    stride_k,
    stride_t,
    init_blocks,
    local_blocks,
    INIT_SCORE: tl.constexpr,
    LOCAL_SCORE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pages = tl.load(pages_ptr + pid_t)
    base = score_ptr + pid_h * stride_h + pid_t * stride_t
    k = tl.arange(0, BLOCK)
    n_init = tl.minimum(init_blocks, pages)
    tl.store(base + k * stride_k, INIT_SCORE, mask=k < n_init)
    lo = tl.maximum(pages - local_blocks, 0)
    local = lo + k
    tl.store(base + local * stride_k, LOCAL_SCORE, mask=local < pages)


@triton.jit
def _clamp_sorted_topk_to_causal_kernel(
    output_ptr,
    pages_ptr,
    NUM_HEADS: tl.constexpr,
):
    row = tl.program_id(0)
    pages = tl.load(pages_ptr + row // NUM_HEADS)
    offsets = tl.cast(row, tl.int64) * 16 + tl.arange(0, 16)
    indices = tl.load(output_ptr + offsets)
    tl.store(
        output_ptr + offsets, tl.where((indices >= 0) & (indices < pages), indices, -1)
    )


def clamp_sorted_topk_to_causal(output, pages):
    # Native indices are ascending, so causal-invalid IDs already form the tail.
    tokens, heads, topk = output.shape
    assert topk == 16 and output.is_contiguous()
    _clamp_sorted_topk_to_causal_kernel[(tokens * heads,)](
        output, pages, NUM_HEADS=heads, num_warps=1
    )


@triton.jit
def _stage_decode_inputs_kernel(
    offsets,
    lengths,
    src,
    qo_offsets,
    qo_lens,
    kv_lens,
    dst,
    OFFSET_STRIDE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    SRC_ROW: tl.constexpr,
    SRC_COL: tl.constexpr,
    DST_ROW: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.cast(tl.program_id(0), tl.int64)
    tile = tl.program_id(1)
    begin = tl.load(offsets + row * OFFSET_STRIDE)
    end = tl.load(offsets + (row + 1) * OFFSET_STRIDE)
    kv = tl.load(lengths + row * LENGTH_STRIDE)
    if tile == 0:
        if row == 0:
            tl.store(qo_offsets, begin)
        tl.store(qo_offsets + row + 1, end)
        tl.store(qo_lens + row, end - begin)
        tl.store(kv_lens + row, kv)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    mask = (end > begin) & (col < WIDTH) & (col < (kv + 127) // 128)
    ids = tl.load(src + row * SRC_ROW + col * SRC_COL, mask, other=0)
    tl.store(dst + row * DST_ROW + col, ids, mask)


def stage_decode_inputs(metadata, state):
    """Refresh captured input addresses from the current batch in one launch."""
    offsets = metadata.query_start_loc
    lengths = metadata.seq_lens
    src = metadata.block_table_tensor
    width = min(src.shape[1], state.table.shape[1])
    block = 256
    grid = (state.rows, max(1, triton.cdiv(width, block)))
    _stage_decode_inputs_kernel[grid](
        offsets,
        lengths,
        src,
        state.qo_offsets,
        state.qo_lens,
        state.kv_lens,
        state.table,
        offsets.stride(0),
        lengths.stride(0),
        src.stride(0),
        src.stride(1),
        state.table.stride(0),
        WIDTH=width,
        BLOCK=block,
    )


@triton.jit
def _prepare_decode_metadata_kernel(
    qo_offsets_ptr,
    kv_lens_ptr,
    table_ptr,
    kv_page_indptr,
    indices_ptr,
    pages_ptr,
    TABLE_STRIDE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    NUM_REQS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    TASKS_PER_REQ: tl.constexpr,
    SPARSE: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    normal_tasks = NUM_REQS * TASKS_PER_REQ
    if pid < normal_tasks:
        row = tl.cast(pid // TASKS_PER_REQ, tl.int64)
        cols = (pid % TASKS_PER_REQ) * BLOCK + tl.arange(0, BLOCK)
        begin = tl.cast(tl.load(qo_offsets_ptr + row), tl.int64)
        end = tl.cast(tl.load(qo_offsets_ptr + row + 1), tl.int64)
        kv = tl.load(kv_lens_ptr + row)
        active = end > begin
        mask = (cols < (kv + 127) // 128) & (cols < MAX_PAGES) & active
        # Native offsets retain page space for empty requests; do not repack it.
        if SPARSE:
            start = tl.load(kv_page_indptr + begin, active, other=0)
        else:
            start = tl.load(kv_page_indptr + row, active, other=0)
        start = tl.cast(start, tl.int64)
        ids = tl.load(table_ptr + row * TABLE_STRIDE + cols, mask, other=0)
        tl.store(indices_ptr + start + cols, ids, mask)
        if WRITE_PAGES:
            position = kv - (end - begin) + cols
            tl.store(
                pages_ptr + begin + cols,
                position // 128 + 1,
                cols < end - begin,
            )
    elif WRITE_PAGES:
        tokens = (pid - normal_tasks) * BLOCK + tl.arange(0, BLOCK)
        total = tl.load(qo_offsets_ptr + NUM_REQS)
        # Tail CTAs must not touch active outputs written by request CTAs.
        tl.store(pages_ptr + tokens, 0, (tokens >= total) & (tokens < NUM_TOKENS))


def prepare_decode_metadata(
    qo_offsets,
    kv_lens,
    table,
    kv_page_indptr,
    indices,
    pages,
    *,
    sparse,
    max_query_len,
):
    rows = kv_lens.numel()
    tasks_per_req = triton.cdiv(max(table.shape[1], max_query_len), 256)
    num_tokens = pages.numel() if pages is not None else 0
    grid = (rows * tasks_per_req + triton.cdiv(num_tokens, 256),)
    _prepare_decode_metadata_kernel[grid](
        qo_offsets,
        kv_lens,
        table,
        kv_page_indptr,
        indices,
        pages,
        TABLE_STRIDE=table.stride(0),
        MAX_PAGES=table.shape[1],
        NUM_REQS=rows,
        NUM_TOKENS=num_tokens,
        TASKS_PER_REQ=tasks_per_req,
        SPARSE=sparse,
        WRITE_PAGES=pages is not None,
        BLOCK=256,
    )


def force_init_local_scores(
    max_score: torch.Tensor,
    num_valid_pages: torch.Tensor,
    init_blocks: int,
    local_blocks: int,
) -> None:
    if init_blocks <= 0 and local_blocks <= 0:
        return
    assert max_score.is_contiguous(), "max_score must be contiguous"
    assert num_valid_pages.numel() >= max_score.shape[2], (
        f"num_valid_pages ({num_valid_pages.numel()}) < tokens ({max_score.shape[2]})"
    )
    assert num_valid_pages.device == max_score.device, (
        f"pages on {num_valid_pages.device}, scores on {max_score.device}"
    )
    stride_h, stride_k, stride_t = max_score.stride()
    heads, _, tokens = max_score.shape
    block = triton.next_power_of_2(max(init_blocks, local_blocks, 1))
    _force_init_local_scores_kernel[(tokens, heads)](
        max_score,
        num_valid_pages,
        stride_h,
        stride_k,
        stride_t,
        init_blocks,
        local_blocks,
        INIT_SCORE=_INIT_SCORE,
        LOCAL_SCORE=_LOCAL_SCORE,
        BLOCK=block,
    )
