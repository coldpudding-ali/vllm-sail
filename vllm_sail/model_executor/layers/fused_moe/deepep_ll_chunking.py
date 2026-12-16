# SPDX-License-Identifier: Apache-2.0
"""Bound DeepEP low-latency buffers below ``max_num_batched_tokens``.

DeepEP LL sizes its RDMA buffer and the batched expert workspaces by the
per-rank token capacity. Capping the capacity requires MoE batches above it to
run as several dispatch/combine rounds, and because LL is collective every EP
rank must run the same number of rounds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vllm_sail import envs as ppu_envs


def deepep_ll_max_tokens_per_rank(max_num_batched_tokens: int) -> int:
    cap = ppu_envs.VLLM_SAIL_DEEPEP_LL_MAX_TOKENS
    if cap < 0:
        raise ValueError(f"VLLM_SAIL_DEEPEP_LL_MAX_TOKENS must be >= 0, got {cap}")
    return min(cap, max_num_batched_tokens) if cap else max_num_batched_tokens


def plan_chunks(
    num_tokens: int, max_tokens_across_ranks: int, capacity: int
) -> list[tuple[int, int, bool]]:
    """Return ``(start, end, real)`` rows per round, equal in count on all ranks."""
    total = max(num_tokens, max_tokens_across_ranks)
    plan = []
    for start in range(0, total, capacity):
        if start < num_tokens:
            plan.append((start, min(start + capacity, num_tokens), True))
        else:
            # Ranks out of tokens still join the collective with one discarded row.
            plan.append((max(num_tokens - 1, 0), num_tokens, False))
    return plan


def chunked_apply(
    apply_chunk: Callable[..., Any],
    hidden_states: Any,
    topk_weights: Any,
    topk_ids: Any,
    shared_experts: Any,
    shared_experts_input: Any,
    plan: list[tuple[int, int, bool]],
    is_unfinalized: Callable[[Any], bool],
) -> Any:
    output = last = None
    for index, (start, end, real) in enumerate(plan):
        # SharedExperts holds one pending output, so it runs once on all rows.
        first = index == 0
        last = apply_chunk(
            hidden_states[start:end],
            topk_weights[start:end],
            topk_ids[start:end],
            shared_experts if first else None,
            shared_experts_input if first else None,
        )
        if is_unfinalized(last):
            raise RuntimeError("DeepEP LL token chunking cannot defer MoE finalize")
        if not real:
            continue
        if output is None and end == hidden_states.size(0):
            # Finalize returns an owned output, not a reusable communication buffer.
            output = last
            continue
        if output is None:
            output = last.new_empty((hidden_states.size(0), *last.shape[1:]))
        output[start:end].copy_(last)
        last = None
    return output if output is not None else last
