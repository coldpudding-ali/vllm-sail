# SPDX-License-Identifier: Apache-2.0
"""Exercise the V2 KV sizing batch that precedes MiniMax DSpark serving."""

from types import SimpleNamespace as NS

import pytest

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.bugfix import warmup_active_seqs as fix


@pytest.mark.requires_runtime
@pytest.mark.parametrize("active_limit", [1, 146, None])
def test_sizing_matches_scheduler_and_still_fills_token_budget(
    monkeypatch, active_limit
):
    pytest.importorskip("vllm")
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu import warmup

    runner = NS(
        block_tables=NS(redirect_writes_to_null_block=False),
        req_states=NS(req_id_to_index={}),
        kv_block_zeroer=None,
        max_num_reqs=1024,
        max_num_tokens=1024,
        max_model_len=16384,
        scheduler_config=NS(
            max_num_active_seqs=active_limit, max_num_batched_tokens=1024
        ),
        vllm_config=NS(
            num_lookahead_tokens=7,
            num_scheduled_spec_tokens=7,
            parallel_config=NS(decode_context_parallel_size=1),
        ),
        speculative_config=NS(max_num_new_slots_for_drafting=0),
        decode_query_len=8,
        model_config=NS(get_vocab_size=lambda: 32, max_logprobs=0, use_mla=False),
        model_state=NS(),
        is_pooling_model=False,
        is_encoder_decoder=False,
        kv_cache_config=KVCacheConfig(
            num_blocks=2048, kv_cache_tensors=[], kv_cache_groups=[]
        ),
        kv_connector=NS(set_disabled=lambda disabled: None),
        extensible_kv_cache=None,
        adaptive_verification=None,
        rejection_sampler=None,
    )
    for body in (fix.run_mixed_prefill_decode_warmup, fix._cap_num_warmup_reqs):
        monkeypatch.setattr(warmup, body.__name__, bind_body(body, warmup))
    monkeypatch.setattr(warmup.torch.accelerator, "synchronize", lambda: None)

    outputs = []
    with warmup.preserve_serving_state(runner):
        assert runner.block_tables.redirect_writes_to_null_block
        warmup.run_kv_cache_sizing_warmup(runner, outputs.append, lambda grammar: None)
    assert not runner.block_tables.redirect_writes_to_null_block

    full_steps = [o for o in outputs if o.total_num_scheduled_tokens == 1024]
    counts = [len(o.num_scheduled_tokens) for o in full_steps]
    assert counts == ([1] if active_limit == 1 else [2, active_limit or 1024])
    if active_limit == 146:
        assert max(counts) * 7 <= runner.max_num_tokens < (max(counts) + 1) * 7
        # The concentrated pass still verifies all seven drafts in the decode row.
        assert list(full_steps[0].scheduled_spec_decode_tokens.values()) == [[0] * 7]
    assert warmup._cap_num_warmup_reqs(runner, 1024, 1) == (active_limit or 1024)
    assert runner.max_num_reqs == 1024
