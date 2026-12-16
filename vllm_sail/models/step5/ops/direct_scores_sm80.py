# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM80 direct scorer preserving E4M3 values and 128-region writes."""

import torch
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from vllm_sail import envs
from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch, e4m3_dot
from vllm_sail.models.step5.ops.sparse_attention_opt import _direct_split_epilogue


@triton.jit
def _direct_scores_sm80(
    Q,
    W,
    Mean,
    Table,
    Slots,
    SeqLens,
    Scores,
    Active,
    Positions,
    Current,
    Lengths,
    TopKLengths,
    Q_TOKEN: tl.constexpr,
    Q_GROUP: tl.constexpr,
    W_TOKEN: tl.constexpr,
    W_GROUP: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    REGIONS_PER_BLOCK: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    WORKERS: tl.constexpr,
    ROW_GROUPS: tl.constexpr,
    QUERY_LEN: tl.constexpr,
):
    tl.static_assert(HEADS == 8 and TILE == 128)
    BLOCK: tl.constexpr = 64
    pid = tl.program_id(0).to(tl.int64)
    row, worker = pid // WORKERS, pid % WORKERS
    token, group = row // ROW_GROUPS, row % ROW_GROUPS
    request = token // QUERY_LEN
    active = tl.load(Slots + token * SLOT_STRIDE) >= 0
    seq = tl.load(SeqLens + request * SEQ_STRIDE).to(tl.int64) - (
        QUERY_LEN - 1 - token % QUERY_LEN
    )
    position = tl.where(active, seq - 1, 0)
    current = position >> 3
    length = current + 1
    if worker == 0:
        tl.store(Active + row, active)
        tl.store(Positions + row, position)
        tl.store(Current + row, current)
        tl.store(Lengths + row, length)
        tl.store(TopKLengths + row, current)
    live = tl.cdiv(tl.minimum(tl.maximum(length, 0), CAPACITY), TILE) * 2
    d, h = tl.arange(0, 256), tl.arange(0, 16)
    query_ptr = (
        Q if Q.dtype.element_ty == tl.float16 else Q.to(tl.pointer_type(tl.uint8))
    )
    query_ptr += token * Q_TOKEN + group * Q_GROUP
    query = tl.load(
        query_ptr + h[None, :] * 256 + d[:, None], h[None, :] < HEADS, other=0
    )
    weights = tl.load(W + token * W_TOKEN + group * W_GROUP + h, h < HEADS, other=0)
    for tile in tl.range(worker, live, WORKERS):
        region = tile * BLOCK + tl.arange(0, BLOCK)
        col = region // REGIONS_PER_BLOCK
        physical = tl.load(
            Table + request * TABLE_ROW + col, col < TABLE_COLS, other=-1
        ).to(tl.int64)
        valid = (region < CAPACITY) & (physical >= 0) & (physical < CACHE_PAGES)
        raw = tl.load(
            Mean
            + physical[:, None] * MEAN_BLOCK
            + (region % REGIONS_PER_BLOCK)[:, None] * 256
            + d[None, :],
            valid[:, None],
            other=0,
        )
        dot = tl.maximum(e4m3_dot(raw, query), 0.0)
        result = _direct_split_epilogue(dot, weights, BLOCK, HEADS)
        tl.store(Scores + row * SCORE_ROW + region, result, region < CAPACITY)


class SM80DirectScoresLaunch(DirectScoresLaunch):
    """Install on SM80 only; retain the original for v0/v2 and unverified contracts."""

    @staticmethod
    def _sm80_eligible(grid, args):
        if (
            envs.VLLM_SAIL_STEP5_DSA_SCORE_DECODE != "v1"
            or not current_platform.is_ppu()
        ):
            return False
        if len(args) != 30 or not isinstance(grid, tuple) or len(grid) != 2:
            return False
        if any(type(x) is not int or x <= 0 for x in grid):
            return False
        if not all(isinstance(x, torch.Tensor) for x in args[:12]):
            return False
        q, w, mean, table, slots, seq, scores = args[:7]
        if not q.is_cuda or any(
            not x.is_cuda or x.device != q.device for x in args[1:12]
        ):
            return False
        if tuple(torch.cuda.get_device_capability(q.device)) != (8, 0):
            return False
        if any(type(x) is not int for x in args[12:]):
            return False
        if (q.dtype, mean.dtype) not in (
            (torch.float16, torch.float16),
            (torch.float8_e4m3fn, torch.uint8),
            (torch.uint8, torch.uint8),
        ) or w.dtype != torch.float32:
            return False
        if q.ndim != 4 or q.shape[2:] != (8, 256) or w.shape != q.shape[:3]:
            return False
        tokens, groups = q.shape[:2]
        if not (1 <= tokens <= 128 and 1 <= groups <= 3 and 1 <= args[29] <= 4):
            return False
        if tokens % args[29] or args[25:29] != (8, 128, grid[0], groups):
            return False
        rows, requests = tokens * groups, tokens // args[29]
        if grid[1] != rows or not 1 <= args[23] <= 131072:
            return False
        if mean.ndim != 3 or mean.shape[1] not in (2, 4, 8) or mean.shape[2] != 256:
            return False
        if (q.stride(2), q.stride(3), w.stride(2), mean.stride(1), mean.stride(2)) != (
            256,
            1,
            1,
            256,
            1,
        ):
            return False
        if args[12:16] != (q.stride(0), q.stride(1), w.stride(0), w.stride(1)):
            return False
        if args[20:23] != (mean.shape[0], mean.shape[1], mean.stride(0)):
            return False
        if table.dtype != torch.int32 or table.ndim != 2 or table.shape[0] != requests:
            return False
        if table.stride(1) != 1 or args[16:18] != (table.shape[1], table.stride(0)):
            return False
        if table.shape[1] < (args[23] + mean.shape[1] - 1) // mean.shape[1]:
            return False
        for tensor, count, stride in (
            (slots, tokens, args[18]),
            (seq, requests, args[19]),
        ):
            if (
                tensor.dtype not in (torch.int32, torch.int64)
                or tensor.shape != (count,)
                or tensor.stride(0) != stride
            ):
                return False
        if scores.dtype != torch.float32 or scores.ndim != 2 or scores.shape[0] != rows:
            return False
        if (
            scores.shape[1] < args[23]
            or scores.stride(1) != 1
            or scores.stride(0) != args[24]
        ):
            return False
        for tensor, dtype in zip(
            args[7:12],
            (torch.bool, torch.int64, torch.int64, torch.int32, torch.int32),
            strict=False,
        ):
            if (
                tensor.dtype != dtype
                or tensor.shape != (rows,)
                or tensor.stride(0) != 1
            ):
                return False
        return all(x > 0 for x in args[12:25])

    @staticmethod
    def _sm80_kernel():
        return _direct_scores_sm80

    def __getitem__(self, grid):
        baseline = super().__getitem__(grid)

        def run(*args, **kwargs):
            if not self._sm80_eligible(grid, args):
                return baseline(*args, **kwargs)
            converted = list(args)
            if converted[0].dtype == torch.float8_e4m3fn:
                converted[0] = converted[0].view(torch.uint8)
            converted[27] = 16
            stages = 1 if converted[0].dtype == torch.float16 else 2
            options = dict(kwargs, num_warps=4, num_stages=stages)
            call = self._sm80_kernel()[(16 * grid[1],)]
            if not getattr(envs, "VLLM_SAIL_NVTX_PROFILE", False):
                return call(*converted, **options)
            from vllm_sail.profiling.step5_sparse import trace_call

            names = (
                "query",
                "weights",
                "mean",
                "block_table",
                "slots",
                "lengths",
                "scores",
                "active",
                "positions",
                "current",
                "context_lengths",
                "topk_lengths",
            )
            values = dict(zip(names, args[:12], strict=True))
            values.update(
                max_seq_len=args[23],
                heads=8,
                tile=128,
                workers=16,
                row_groups=args[28],
                query_len=args[29],
                num_warps=4,
            )
            return trace_call(
                "score",
                "_direct_scores_sm80",
                "direct_sm80",
                values,
                lambda: call(*converted, **options),
                scope="kernel",
                pd_type="decode",
            )

        return run
