# SPDX-License-Identifier: Apache-2.0
"""Layout helpers shared by the SAIL MSA indexer and sparse attend.

The SAIL kernels consume a *compacted* page table (``sum_pages`` entries, one
row per request laid out back to back), while vLLM's block table is a dense
``[requests, max_blocks]`` matrix. They also require per-row ``-1`` padding in
the selected block ids; ``sparse_topk_select`` only takes a scalar
``num_valid_pages``, so the per-token causal clamp is applied here.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

PAGE_SIZE = 128
GRAPH_CAPACITY = ContextVar("sail_msa_graph_capacity", default=None)


@contextmanager
def graph_capacity(tiles):
    token = GRAPH_CAPACITY.set(tiles)
    try:
        yield
    finally:
        GRAPH_CAPACITY.reset(token)


def select_graph_capacity(max_seq_len, max_tiles):
    # Intermediate FP32 histogram buckets can be slower with mixed short rows.
    return min(128, max_tiles) if max_seq_len <= 128 * PAGE_SIZE else max_tiles


_INT32_MAX = torch.iinfo(torch.int32).max


def plan_device(t: torch.Tensor) -> int:
    """Device index to pass to ``fmha_sail_plan``.

    The planner moves host lens to ``torch.device("cuda", device)`` only when
    ``device`` is an int; handed a ``torch.device`` it falls back to ``cuda:0``
    and the kernel then dereferences another GPU's pointers (illegal access as
    soon as the worker is not on GPU 0).
    """
    index = t.device.index
    return index if index is not None else torch.cuda.current_device()


class PlanWorkspacePool:
    """Private ``fmha_sail_plan`` workspace for one metadata builder.

    The legacy planner slices all of a plan's metadata (per-request lens and
    offsets, page indptr, tile worklists) out of a single process-wide buffer
    per device and only ever grows it. This plugin keeps two plans alive at
    once -- the indexer's OnlyScore plan and the sparse attend plan -- and vLLM
    builds every layer's metadata before the model runs, so the second plan
    overwrites the first one's lengths in place; the indexer then walks its K
    pages with the attend plan's segment lens and leaves its score buffer
    (intermittent illegal memory access). Each builder hands the planner its
    own buffer to keep the plans independent. Eager CSR prefill allocates
    its own metadata and skips this pool.

    Sizes come from ``allocate_graph_workspace``, the library's own bound for
    ``batch`` rows of ``max_qo_len`` tokens. Fed the step's real batch it
    assumes every row is ``max_qo_len`` long, so one long prefill chunk in a
    decode batch inflates it by up to ``num_reqs`` times, and this memory is
    outside vLLM's profiling. The bound is taken for the fewest
    ``max_qo_len`` rows covering ``num_tokens`` instead: the same tile config
    as the plan, at most twice the tokens it needs. ``_bounds`` memoises it
    so the (throwaway) sizing allocation happens once per key.
    """

    def __init__(self) -> None:
        self._workspace: torch.Tensor | None = None
        self._bounds: dict[tuple[int, int, int], int] = {}

    def get(
        self,
        *,
        num_tokens: int,
        max_qo_len: int,
        num_qo_heads: int,
        num_kv_heads: int,
        kv_block_num: int,
        output_maxscore: bool,
        use_fp8_kvcache: bool,
        device: int,
        num_kv_splits: int = 1,
    ) -> torch.Tensor:
        rows = -(-max(num_tokens, 1) // max_qo_len)
        key = (rows, max_qo_len, num_kv_splits)
        need = self._bounds.get(key)
        if need is None:
            from msa_for_sail.api import allocate_graph_workspace

            need = allocate_graph_workspace(
                rows,
                num_qo_heads,
                num_kv_heads=num_kv_heads,
                max_qo_len=max_qo_len,
                page_size=PAGE_SIZE,
                kv_block_num=kv_block_num,
                num_kv_splits=num_kv_splits,
                device=device,
                output_maxscore=output_maxscore,
                use_fp8_kvcache=use_fp8_kvcache,
            ).numel()
            self._bounds[key] = need
        if self._workspace is None or self._workspace.numel() < need:
            self._workspace = torch.empty(
                need, dtype=torch.uint8, device=torch.device("cuda", device)
            )
        return self._workspace


class DecodeGraphBuffers:
    def __init__(
        self,
        config,
        device,
        num_heads,
        num_kv_heads,
        kv_block_num,
        score_dtype,
        use_fp8,
    ):
        from msa_for_sail.api import allocate_graph_workspace

        scheduler = config.scheduler_config
        capture_size = config.compilation_config.max_cudagraph_capture_size or 0
        if getattr(config.model_config, "enforce_eager", False):
            capture_size = 0
        spec = config.speculative_config
        self.max_query_len = 1 if spec is None else spec.num_speculative_tokens + 1
        # Longer prefills have their own score allocation. A FULL graph may
        # still pad a decode past the largest real verification batch.
        decode_tokens = min(
            scheduler.max_num_batched_tokens,
            scheduler.max_num_seqs * self.max_query_len,
        )
        self.max_tokens = max(decode_tokens, capture_size)
        self.max_reqs = max(scheduler.max_num_seqs, capture_size)
        self.max_kv_len = config.model_config.max_model_len
        self.max_pages = (self.max_kv_len + PAGE_SIZE - 1) // PAGE_SIZE
        self.max_k_tiles = (self.max_pages + 127) // 128 * 128
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_block_num = kv_block_num
        self.use_fp8 = use_fp8
        self.workspace = max(
            (
                allocate_graph_workspace(
                    max(self.max_reqs, self.max_tokens),
                    num_heads,
                    num_kv_heads=num_kv_heads,
                    max_qo_len=query_len,
                    page_size=PAGE_SIZE,
                    kv_block_num=kv_block_num,
                    num_kv_splits=1,
                    output_maxscore=score_dtype is not None,
                    use_fp8_kvcache=use_fp8,
                    device=device.index,
                )
                for query_len in range(1, self.max_query_len + 1)
            ),
            key=lambda workspace: workspace.numel(),
        )
        self.qo_lens = torch.zeros(self.max_reqs, dtype=torch.int32, device=device)
        self.kv_lens = torch.zeros_like(self.qo_lens)
        self.qo_offsets = torch.zeros(
            self.max_reqs + 1, dtype=torch.int32, device=device
        )
        self.table = torch.zeros(
            (self.max_reqs, self.max_pages), dtype=torch.int32, device=device
        )
        self.indices = torch.zeros(
            self.max_reqs * self.max_pages, dtype=torch.int32, device=device
        )
        self.pages = self.score = self.topk_workspace = None
        if score_dtype is not None:
            self.pages = torch.zeros(self.max_tokens, dtype=torch.int32, device=device)
            size = num_heads * self.max_k_tiles * self.max_tokens
            self.score = torch.empty(size, dtype=score_dtype, device=device)
            self.topk_workspace = torch.empty_like(self.score)
        self.states = {}

    def get(self, metadata):
        from vllm_sail.models.minimax_m3_msa.kernels import stage_decode_inputs

        tiles = GRAPH_CAPACITY.get() or self.max_k_tiles
        assert 0 < tiles <= self.max_k_tiles
        key = (
            metadata.num_reqs,
            metadata.num_actual_tokens,
            metadata.max_query_len,
            tiles,
        )
        rows, tokens, query_len, tiles = key
        assert 0 < rows <= self.max_reqs and 0 < tokens <= self.max_tokens
        assert 0 < query_len <= self.max_query_len
        state = self.states.get(key)
        if state is None:
            state = DecodeGraphState(self, rows, tokens, query_len, tiles)
            self.states[key] = state
        stage_decode_inputs(metadata, state)
        if state.plan is None:
            state.prepare()
        # The first executed layer, not the builder's unordered layer list, plans.
        state.prepared = False
        return state


class DecodeGraphState:
    def __init__(self, buffers, rows, tokens, query_len, tiles=None):
        self.buffers = buffers
        self.rows = rows
        self.tokens = tokens
        self.query_len = query_len
        self.max_k_tiles = buffers.max_k_tiles if tiles is None else tiles
        self.max_kv_len = min(buffers.max_kv_len, self.max_k_tiles * PAGE_SIZE)
        self.qo_lens = buffers.qo_lens[:rows]
        self.kv_lens = buffers.kv_lens[:rows]
        self.qo_offsets = buffers.qo_offsets[: rows + 1]
        # The table view bounds both the per-step copy and the metadata grid.
        # Keep the backing row stride fixed across short and long replays.
        self.table = buffers.table[:rows, : self.max_k_tiles]
        self.indices = buffers.indices[: rows * buffers.max_pages]
        self.pages = None if buffers.pages is None else buffers.pages[:tokens]
        self.score = None
        if buffers.score is not None:
            self.score = buffers.score[
                : buffers.num_heads * self.max_k_tiles * tokens
            ].view(
                buffers.num_heads,
                self.max_k_tiles,
                tokens,
            )
        self.plan = None
        self.prepared = False
        import logging

        logging.getLogger(__name__).info(
            "SAIL MSA graph state: K=%d planner_kv=%d score=%s rows=%d query=%d",
            self.max_k_tiles,
            self.max_kv_len,
            None if self.score is None else tuple(self.score.shape),
            rows,
            query_len,
        )

    def prepare(self):
        from vllm_sail.models.minimax_m3_msa.adapter import require_sail_msa_ops
        from vllm_sail.models.minimax_m3_msa.kernels import prepare_decode_metadata

        buffers = self.buffers
        # Graph variants share storage, but regenerate their own layout before use.
        self.plan = require_sail_msa_ops().fmha_sail_plan(
            self.qo_lens,
            self.kv_lens,
            buffers.num_heads,
            num_kv_heads=buffers.num_kv_heads,
            page_size=PAGE_SIZE,
            kv_block_num=buffers.kv_block_num,
            output_maxscore=self.score is not None,
            causal=True,
            use_fp8_kvcache=buffers.use_fp8,
            num_kv_splits=1,
            sparse_kernel_mode="decode",
            given_workspace=buffers.workspace,
            graph_safe=True,
            max_total_q=self.tokens,
            max_qo_len_override=self.query_len,
            qo_len_uniform_override=False,
            max_kv_len_override=self.max_kv_len,
            device=self.qo_lens.device.index,
        )
        prepare_decode_metadata(
            self.qo_offsets,
            self.kv_lens,
            self.table,
            self.plan[3]["kv_page_indptr"],
            self.indices,
            self.pages,
            sparse=buffers.kv_block_num > 0,
            max_query_len=self.query_len,
        )
        if self.score is not None:
            self.score.fill_(float("-inf"))
        self.prepared = True

    def select_topk(self, output, topk, init_blocks, local_blocks):
        from msa_for_sail import api

        from vllm_sail.models.minimax_m3_msa.kernels import (
            clamp_sorted_topk_to_causal,
            force_init_local_scores,
        )

        assert topk == 16
        force_init_local_scores(self.score, self.pages, init_blocks, local_blocks)
        api.get_sparse_topk_module().sparse_topk_select(
            self.score,
            output,
            self.buffers.topk_workspace,
            topk,
            self.max_k_tiles,
            0,
            0,
            torch.cuda.current_stream().cuda_stream,
        )
        clamp_sorted_topk_to_causal(output, self.pages)


def query_lens(query_start_loc: torch.Tensor, num_reqs: int) -> torch.Tensor:
    """Per-request query lengths ``[num_reqs]`` int32 from the cumulative map."""
    qsl = query_start_loc[: num_reqs + 1].to(torch.int32)
    return qsl[1:] - qsl[:-1]


def flat_page_table(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_reqs: int,
) -> torch.Tensor:
    """Compact ``[requests, max_blocks]`` into the ``sum_pages`` SAIL form.

    ``block_table`` rows are cut to each request's causal page count and
    concatenated in request order, which is exactly the layout the planner
    derives from ``kv_segment_lens``.
    """
    table = block_table[:num_reqs]
    pages = (seq_lens[:num_reqs].to(torch.int64) + PAGE_SIZE - 1) // PAGE_SIZE
    cols = torch.arange(table.shape[1], device=table.device)
    valid = cols.unsqueeze(0) < pages.unsqueeze(1)
    return table[valid].to(torch.int32)


def token_causal_pages(positions: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """``ceil((position + 1) / PAGE_SIZE)`` per query token, int32."""
    return (positions[:num_tokens] // PAGE_SIZE + 1).to(torch.int32)


def clamp_topk_to_causal(topk: torch.Tensor, num_valid_pages: torch.Tensor) -> None:
    """Rewrite out-of-range block ids to ``-1`` and move them to the tail.

    ``topk`` is ``[tokens, kv_heads, topk_blocks]`` int32, written in place.
    Entries at or beyond the token's causal page count were selected from
    all-``-inf`` score padding; SAIL's sparse attend contract wants them
    dropped (``-1``) and the remaining ids strictly ascending. The ``-1``s must
    land at the *tail*: the attend kernel stops at the first ``-1``, so a
    leading one makes the token attend nothing at all.
    """
    keep = (topk >= 0) & (topk < num_valid_pages.unsqueeze(-1).unsqueeze(-1))
    key = topk.masked_fill(~keep, _INT32_MAX).sort(dim=-1).values
    topk.copy_(key.masked_fill_(key == _INT32_MAX, -1))
