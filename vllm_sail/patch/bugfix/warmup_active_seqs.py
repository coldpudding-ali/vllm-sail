# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Honor the scheduler's active request limit in synthetic V2 warmup batches.

The two functions below are copied from vllm/v1/worker/gpu/warmup.py and
bound to its live globals. The DSpark query pass needs a separate batch of
draft rows even when it reserves zero extra slots in the target pass.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.warmup import (
        AbstractContextManager,
        Any,
        CachedRequestData,
        Callable,
        GPUModelRunner,
        GrammarOutput,
        NewRequestData,
        SamplingParams,
        SchedulerOutput,
        _fixed_draft_counts,
        _num_draft_slots,
        _pack_prefill_lens,
        _run_step,
        _WarmupBlockIds,
        _warmup_block_counter,
        _warmup_token_ids,
        cdiv,
        logger,
        nullcontext,
    )

_MODULE = "vllm.v1.worker.gpu.warmup"
_REASON = "Synthetic warmup can schedule more active requests than the draft buffers fit."
_REMOVE = "V2 warmup batch construction honors scheduler_config.max_num_active_seqs."
_installed = False


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    return min(
        num_reqs,
        # PPU MODIFICATION: begin
        getattr(model_runner.scheduler_config, "max_num_active_seqs", None) or num_reqs,
        # PPU MODIFICATION: end
        model_runner.max_num_tokens
        // (num_tokens_per_req + _num_draft_slots(model_runner)),
    )


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
    prompt_logprobs: int | None = None,
    prefill_only_fallback: bool = False,
    spread_prefills: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    spread_prefills, as many prefill requests as the scheduler would admit
    hold a token each and the rest of the tokens fill the first ones; the step
    is skipped unless that is more requests than num_tokens splits into. If
    prefill_only_fallback, the prefills run alone when request slots rather
    than tokens limit them, including on a runner limited to one request.
    """
    # PPU MODIFICATION: begin
    # The scheduler caps active requests separately from its allocated slots.
    max_num_reqs = min(
        model_runner.max_num_reqs,
        getattr(model_runner.scheduler_config, "max_num_active_seqs", None)
        or model_runner.max_num_reqs,
    )
    with_decode = max_num_reqs >= 2
    # PPU MODIFICATION: end
    if model_runner.is_pooling_model or not (with_decode or prefill_only_fallback):
        return False

    max_prefill_len = model_runner.max_model_len - 1
    # The decode request verifies a full set of drafts, as in serving: some
    # backends allocate their largest decode workspace only to verify.
    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len if num_spec_steps else 1
    num_draft_slots = _num_draft_slots(model_runner)
    if spread_prefills:
        # PPU MODIFICATION: begin
        num_requested = _cap_num_warmup_reqs(model_runner, max_num_reqs, 1)
        # PPU MODIFICATION: end
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        # PPU MODIFICATION: begin
        with_decode = num_requested < max_num_reqs
        # PPU MODIFICATION: end
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    # PPU MODIFICATION: begin
    max_prefill_reqs = max_num_reqs - num_decode_reqs
    # PPU MODIFICATION: end
    if spread_prefills:
        # As the scheduler admits them: a token and its draft slots each.
        num_prefill_reqs = min(
            (
                model_runner.max_num_tokens
                - num_decode_reqs * (decode_query_len + num_draft_slots)
            )
            // (1 + num_draft_slots),
            max_prefill_reqs,
        )
    else:
        num_prefill_reqs = min(
            cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
            max_prefill_reqs,
        )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    if model_runner.speculative_config is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            model_runner.max_num_tokens - num_warmup_reqs * num_draft_slots,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    if not spread_prefills:
        # The draft slots may have trimmed the tokens to fewer prompts.
        num_prefill_reqs = cdiv(total_prefill_len, max_prefill_len)
    # Full-length prompts first, then the remainder.
    prefill_lens = _pack_prefill_lens(
        total_prefill_len, num_prefill_reqs, max_prefill_len
    )
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) * num_decode_reqs for s in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s) * num_decode_reqs
        for s in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        [block_count(prefill_len, s) for s in kv_cache_groups]
        for prefill_len in prefill_lens
    ]
    blocks = _WarmupBlockIds(model_runner)

    def _required_block_counts() -> list[int]:
        return [
            sum(counts) for counts in zip(decode_block_counts, *prefill_block_counts)
        ]

    # Drop extra prefill requests the KV cache cannot hold.
    while (
        blocks.num_reqs_fitting(_required_block_counts()) < 1 and len(prefill_lens) > 1
    ):
        prefill_lens.pop()
        prefill_block_counts.pop()
    num_tokens = decode_scheduled_tokens + sum(prefill_lens)
    prefill_req_ids = [
        f"{req_id_prefix}_prefill_{i}_" for i in range(len(prefill_lens))
    ]
    required_block_counts = _required_block_counts()
    if blocks.num_reqs_fitting(required_block_counts) < 1:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because the KV cache "
            "cannot hold its %d required warmup blocks.",
            sum(required_block_counts),
        )
        return False
    blocks.ensure(1, required_block_counts)

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            packed_block_ids=blocks.alloc(decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len

    decode_new_blocks = blocks.alloc(decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        tuple(map(list, decode_new_blocks)) if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    if with_decode:
        mixed_output.scheduled_cached_reqs = cached_decode_req
    prefill_sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
        prompt_logprobs=prompt_logprobs,
    )
    mixed_output.scheduled_new_reqs = []
    mixed_output.num_scheduled_tokens = dict.fromkeys(
        decode_req_ids, decode_scheduled_tokens
    )
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps for req_id in decode_req_ids
        }
    for req_id, prefill_len, block_counts in zip(
        prefill_req_ids, prefill_lens, prefill_block_counts
    ):
        prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
        mixed_output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prefill_token_ids,
                mm_features=[],
                sampling_params=prefill_sampling_params,
                pooling_params=None,
                packed_block_ids=blocks.alloc(block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prefill_token_ids,
            )
        )
        mixed_output.num_scheduled_tokens[req_id] = prefill_len
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, *prefill_req_ids}

    context = mixed_step_context or nullcontext()
    fixed_drafts = (
        _fixed_draft_counts(model_runner) if num_spec_steps else nullcontext()
    )
    model_runner.kv_connector.set_disabled(True)
    try:
        with fixed_drafts:
            if with_decode:
                _run_step(
                    worker_execute_model, worker_sample_tokens, decode_prefill_output
                )
            with context:
                _run_step(worker_execute_model, worker_sample_tokens, mixed_output)
            _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.v1.worker.gpu import warmup

    patch(_MODULE, "_cap_num_warmup_reqs", reason=_REASON, remove_when=_REMOVE)(
        bind_body(_cap_num_warmup_reqs, warmup)
    )
    replacement = bind_body(run_mixed_prefill_decode_warmup, warmup)
    # Bind by-value consumers before replacing the provider. This works for
    # either import order and records the same original for every target.
    for name in (
        "vllm.model_executor.warmup.attention_warmup",
        "vllm.model_executor.warmup.flashinfer_sparse_mla_warmup",
        "vllm.model_executor.warmup.step5_dsa_warmup",
        _MODULE,
    ):
        patch(
            name, "run_mixed_prefill_decode_warmup", reason=_REASON, remove_when=_REMOVE
        )(replacement)
    _installed = True
