# SPDX-License-Identifier: Apache-2.0
"""Stable Top-K epilogue for Step-5 decode with a wide score buffer."""

from vllm.models.step5.common.ops.sparse_indexer import _stable_topk_regions
from vllm.triton_utils import tl, triton

SCAN = tl.constexpr(8192)
TAIL = tl.constexpr(1024)
EARLY = tl.constexpr(4096)
TOP_K = tl.constexpr(512)


@triton.jit
def _first_cutoff(Scores, region, end, cutoff):
    scores = tl.load(Scores + region)
    return tl.min(tl.where((region < end) & (scores == cutoff), region, end), 0)


@triton.jit
def _store_regions(Output, regions, packed, preceding, needed):
    ranks = tl.cumsum(packed, 0) + preceding
    equal = ranks & 65535
    rank = (ranks >> 16) + tl.minimum(equal, needed)
    take = (packed >= 65536) | ((packed == 1) & (equal <= needed))
    tl.store(Output + rank - 1, regions, take)


@triton.jit
def _try_stable_decode_regions(Scores, Candidates, Output, length):
    offsets = tl.arange(0, TOP_K)
    ids = tl.load(Candidates + offsets)
    valid = (ids >= 0) & (ids < length)
    values = tl.load(Scores + ids, valid, other=float("inf"))
    cutoff = tl.min(values, 0)
    # One reduction counts valid comparable scores and strict winners.
    counts = tl.sum(
        tl.where(
            valid & (values >= cutoff), 1 + ((values > cutoff).to(tl.int32) << 16), 0
        ),
        0,
    )
    above = counts >> 16
    complete = (counts & 65535) == TOP_K
    done = False
    if complete & (tl.abs(cutoff) < float("inf")):
        if above == TOP_K - 1:
            last = tl.min(tl.where(valid & (values == cutoff), ids, 2147483647), 0)
            if last < EARLY:
                first = _first_cutoff(Scores, tl.arange(0, EARLY), last, cutoff)
            else:
                first = _first_cutoff(Scores, tl.arange(0, SCAN), last, cutoff)
                if (first == last) & (last >= SCAN):
                    first = _first_cutoff(
                        Scores, SCAN + tl.arange(0, TAIL), last, cutoff
                    )
            chosen = tl.where(values > cutoff, ids, first)
            tl.store(Output + offsets, tl.sort(chosen, descending=False))
            done = True
        else:
            head = tl.arange(0, SCAN)
            tail = SCAN + tl.arange(0, TAIL)
            head_scores = tl.load(Scores + head)
            tail_scores = tl.load(Scores + tail)
            # Count strict winners in the high bits and cutoff ties in the low
            # bits. The largest scan is well below the low field's capacity.
            head_packed = tl.where(
                head < length,
                ((head_scores > cutoff).to(tl.int32) << 16)
                + (head_scores == cutoff).to(tl.int32),
                0,
            )
            tail_packed = tl.where(
                tail < length,
                ((tail_scores > cutoff).to(tl.int32) << 16)
                + (tail_scores == cutoff).to(tl.int32),
                0,
            )
            preceding = tl.sum(head_packed, 0)
            total = preceding + tl.sum(tail_packed, 0)
            needed = TOP_K - above
            if ((total >> 16) == above) & ((total & 65535) >= needed):
                _store_regions(Output, head, head_packed, 0, needed)
                _store_regions(Output, tail, tail_packed, preceding, needed)
                done = True
        if done:
            tl.store(Output + TOP_K, length)
    return done


@triton.jit
def _stable_decode_regions(Scores, Current, Candidates, Scratch, Output, stride):
    row = tl.program_id(0)
    length = tl.load(Current + row)
    done = False
    if (length >= EARLY) & (length <= SCAN + TAIL):
        done = _try_stable_decode_regions(
            Scores + row * stride,
            Candidates + row * (TOP_K + 1),
            Output + row * (TOP_K + 1),
            length.to(tl.int32),
        )
    if not done:
        _stable_topk_regions(
            Scores,
            Current,
            Candidates,
            Scratch,
            Output,
            stride,
            TOP_K + 1,
            TOP_K,
            TOP_K,
            2048,
            1024,
            OUTPUT_ROW=TOP_K + 1,
            OUTPUT_WIDTH=TOP_K + 1,
            SORT=True,
        )
