# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: F821 (borrowed body resolves globals in its upstream provider)
"""Accelerate the Triton sampler's 8192-bin histogram on Zhenwu M890 (PPU 1.5).

Borrowed from vLLM's ``v1/worker/gpu/sample/topk_topp_triton.py`` (the source
with SHA-256 d9d71e34e6539e75ad59027cc0eb5421a5258b0674b40ed8fb68b289821fe8ea).
Only integer histogram accumulation changes. Keep the bin layout, split
assignment, probability mass accumulation, and cutoff behavior upstream.

Upstream ``_bin`` saturates to the open last bin (``BINS - 1``).
``_span_bin`` includes the span floor and returns ``-1`` above the span
or ``BINS + 1`` below it. Re-review changes to either helper on upgrades;
the source contracts cover them independently of ``_histogram`` drift.
"""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample import topk_topp_triton as _upstream

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.worker.gpu.sample.topk_topp_triton"


def _with_target_globals(fn):
    return bind_body(fn, _upstream)


@triton.jit(noinline=True)
@_with_target_globals
def _histogram(
    row_ptr,
    hist_row,
    span_row,
    above_row,
    tail_row,
    row_max,
    use_k,
    first,
    lo,
    vocab,
    chunk,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Add the chunk's finite logits in the row's span to its histogram. A narrowed span
    also adds the exact count and mass of the logits above it, and the mass below it.
    The first span of a top-k row also tracks its last bin's range."""
    top, floor, scale, _ = _span(span_row, row_max, first, BIN_SCALE)
    offs = tl.arange(0, BLOCK)
    hi = tl.minimum(lo + chunk, vocab)
    # PPU MODIFICATION: begin
    # Avoid a dense 8192-bin local histogram for each streaming block.
    last_count = 0
    # PPU MODIFICATION: end
    x_next = tl.load(row_ptr + lo + offs, mask=lo + offs < hi, other=-float("inf"))
    if first:  # the first span: every finite logit is in it
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            x = x_next
            x_next = tl.load(
                row_ptr + idx + BLOCK, mask=idx + BLOCK < hi, other=-float("inf")
            )
            # Finite as the gather bins them (NaN below the floor, as -inf).
            # PPU MODIFICATION: begin
            b = _bin(x, top, scale, BINS)
            valid = (x >= LOWEST) & (b >= 0) & (b < BINS)
            last = b == BINS - 1
            tl.atomic_add(
                hist_row + tl.where(valid, b, 0),
                1,
                mask=valid & ~last,
                sem="relaxed",
                scope="gpu",
            )
            last_count += tl.sum((valid & last).to(tl.int32))
            # PPU MODIFICATION: end
        if use_k:
            _track_tail(row_ptr, tail_row, top, scale, lo, hi, BINS, BLOCK)
    else:
        n_above = tl.zeros([BLOCK], tl.int32)
        m_above = tl.zeros([BLOCK], tl.float32)
        m_below = tl.zeros([BLOCK], tl.float32)
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            x = x_next
            x_next = tl.load(
                row_ptr + idx + BLOCK, mask=idx + BLOCK < hi, other=-float("inf")
            )
            b = _span_bin(x, top, floor, scale, BINS)
            # PPU MODIFICATION: begin
            valid = (idx < hi) & (b >= 0) & (b < BINS)
            last = b == BINS - 1
            tl.atomic_add(
                hist_row + tl.where(valid, b, 0),
                1,
                mask=valid & ~last,
                sem="relaxed",
                scope="gpu",
            )
            last_count += tl.sum((valid & last).to(tl.int32))
            # PPU MODIFICATION: end
            up = (idx < hi) & (b < 0)
            n_above += up.to(tl.int32)
            m_above += tl.where(up, tl.exp(x - row_max), 0.0)
            m_below += tl.where((idx < hi) & (b > BINS), tl.exp(x - row_max), 0.0)
        n = tl.sum(n_above).to(tl.float64)
        tl.atomic_add(above_row, n, sem="relaxed", scope="gpu")
        m = tl.sum(m_above).to(tl.float64)
        tl.atomic_add(above_row + 1, m, sem="relaxed", scope="gpu")
        m = tl.sum(m_below).to(tl.float64)
        tl.atomic_add(above_row + 2, m, sem="relaxed", scope="gpu")
    # PPU MODIFICATION: begin
    # The open last bin can be hot. Reduce it instead of issuing one atomic
    # per logit; each chunk emits at most one update for this bin.
    tl.atomic_add(
        hist_row + BINS - 1, last_count, mask=last_count > 0, sem="relaxed", scope="gpu"
    )
    # PPU MODIFICATION: end


def install() -> None:
    """Install before vLLM warms up the cooperative filter kernel."""
    # Deferred into install(): importing this module then needs only the
    # sampler's own dependencies, matching qsa_select_config.install().
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    logger = init_logger(__name__)
    if not current_platform.is_ppu():
        return
    config = (_upstream.BINS, _upstream.ROUNDS, _upstream.WARPS)
    if config != (8192, 4, 16):
        logger.info_once(
            "Using upstream top-k/top-p histogram: (BINS, ROUNDS, WARPS)=%s; "
            "the sparse histogram requires (8192, 4, 16).",
            config,
            scope="process",
        )
        return
    capability = current_platform.get_device_capability()
    if capability != (8, 9):
        logger.info_once(
            "Using upstream top-k/top-p histogram: PPU capability=%s; "
            "the sparse histogram requires Zhenwu M890 (8, 9).",
            capability,
            scope="process",
        )
        return
    patch(
        _MODULE,
        "_histogram",
        reason=(
            "Dense 8192-bin local histogram updates are slow on PPU. Update "
            "occupied bins directly and reduce the open last bin once per chunk."
        ),
        remove_when=(
            "Upstream uses sparse or equivalent aggregated histogram counting "
            "on Zhenwu M890, avoiding per-block dense 8192-bin histograms "
            "while preserving the open last bin and exact sampling cutoff."
        ),
    )(_histogram)
