# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 swa decode."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("window", [256, 512])
def test_swa_decode_mtp_matches_upstream(monkeypatch, window):
    import inspect

    import torch
    from vllm.models.step5.nvidia.ops import swa_decode

    import vllm_sail
    from vllm_sail.models.step5.ops import swa_decode as optimized

    vllm_sail.register_out_of_tree()
    launch = swa_decode.swa_decode_gated
    reference = inspect.unwrap(launch)
    assert launch is not reference
    torch.manual_seed(32)
    q = torch.randn((64, 16, 192), device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn((16, 64, 1, 192), device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    table = torch.randperm(16, device="cuda", dtype=torch.int32).repeat(16, 1)
    lengths = torch.tensor(
        [0, 1, 3, 4, 63, 64, 65, 511, 512, 513, 575, 576, 577, 640, 1000, 1024],
        device="cuda",
        dtype=torch.int32,
    )
    gate = torch.randn((64, 16), device="cuda", dtype=torch.bfloat16)
    expected, actual = torch.empty_like(q), torch.empty_like(q)
    args = (q, k, v, table, lengths, gate)
    cfg = dict(scale=192**-0.5, window=window, query_len=4, splits=1)
    reference(*args, expected, **cfg)
    launches = []
    run = optimized.run_mtp_swa

    def record(*args, **kwargs):
        launches.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(optimized, "run_mtp_swa", record)
    launch(*args, actual, **cfg)
    assert launches == ([True] if window == 512 else [])
    torch.testing.assert_close(
        actual, expected, atol=0.00390625 if window == 512 else 0, rtol=0
    )


@pytest.mark.parametrize("unit_gate", [False, True], ids=["bf16-gate", "unit-gate"])
def test_swa_decode_mtp_matches_unfused_fa3(monkeypatch, unit_gate):
    import inspect
    from itertools import combinations

    import torch
    from vllm.models.step5.nvidia.ops import attention_gate, swa_decode

    import vllm_sail
    from vllm_sail.attention.flash_attn import flash_attn_varlen_func
    from vllm_sail.models.step5.ops import swa_decode as optimized

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_SWA_DECODE", "1")
    vllm_sail.register_out_of_tree()
    launch = swa_decode.swa_decode_gated
    original = inspect.unwrap(launch)
    unfused_gate = inspect.unwrap(attention_gate.headwise_sigmoid_gate)
    assert original is not launch
    torch.manual_seed(5)
    requests, query_len, history, page_size, tail_pages = 16, 4, 65536, 64, 12
    rows = requests * query_len
    table = torch.zeros(
        requests, history // page_size + 1, device="cuda", dtype=torch.int32
    )
    table[:, -tail_pages:] = torch.randperm(
        requests * tail_pages, device="cuda", dtype=torch.int32
    ).view(requests, tail_pages)
    lengths = history - torch.randint(
        0, page_size, (requests,), device="cuda", dtype=torch.int32
    )
    query = torch.randn(rows, 16, 192, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(rows, 16, device="cuda", dtype=torch.bfloat16)
    if unit_gate:
        gate.fill_(20)
        assert torch.all(gate.sigmoid() == 1)
    key, value = torch.randn(
        requests * tail_pages,
        2,
        page_size,
        1,
        192,
        device="cuda",
        dtype=torch.bfloat16,
    ).unbind(1)
    unfused, baseline, actual = (torch.empty_like(query) for _ in range(3))
    scale = 192**-0.5
    starts = torch.arange(0, rows + 1, query_len, device="cuda", dtype=torch.int32)
    flash_attn_varlen_func(
        query,
        key,
        value,
        query_len,
        starts,
        history,
        seqused_k=lengths,
        causal=True,
        window_size=[511, 0],
        block_table=table,
        fa_version=3,
        num_splits=1,
        softmax_scale=scale,
        out=unfused,
    )
    gated = unfused_gate(unfused.flatten(1), gate).view_as(query)
    if unit_gate:
        torch.testing.assert_close(gated, unfused, atol=0, rtol=0)

    arguments = (query, key, value, table, lengths, gate)
    config = dict(scale=scale, window=512, query_len=query_len, splits=1, pack=1)
    original(*arguments, baseline, **config)
    calls = []
    run = optimized.run_mtp_swa

    def record(*args, **kwargs):
        calls.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(optimized, "run_mtp_swa", record)
    launch(*arguments, actual, **config)
    assert calls == [True]

    paths = {
        "unfused FA3": gated,
        "original Triton": baseline,
        "optimized Triton": actual,
    }
    for (left_name, left), (right_name, right) in combinations(paths.items(), 2):
        comparison = f"{left_name} vs {right_name}"
        torch.testing.assert_close(left, right, atol=0.00390625, rtol=0, msg=comparison)
        assert (left.float() - right.float()).abs().mean().item() <= 2e-4, comparison
