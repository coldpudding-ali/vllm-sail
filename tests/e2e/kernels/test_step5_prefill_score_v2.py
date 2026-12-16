# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 prefill score v2."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize(
    ("rows", "regions", "next_n"), [(8192, 4096, 2), (8192, 4095, 1), (8160, 4096, 2)]
)
def test_prefill_score_v2_mixed_history(monkeypatch, rows, regions, next_n):
    from types import SimpleNamespace

    import torch
    import triton

    from vllm_sail.models.step5.ops import score_pipeline, sparse_attention_opt

    torch.manual_seed(31)
    query = (torch.randn(rows, 1, 4, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 4, device="cuda")
    weights[0, 0, 0] = float("nan")
    pages = triton.cdiv(regions, 32)
    packed = torch.empty((2 * pages, 32 * 260), device="cuda", dtype=torch.uint8)
    packed[:, :8192].copy_(
        (torch.randn(2 * pages, 8192, device="cuda") / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    packed[1, :8192] = 0
    # Give one full-history row a Top-512 boundary separated by a few FP32 ULPs.
    tie_row = 9 * next_n
    q_bytes = query[tie_row, 0].view(torch.uint8)
    q_bytes.zero_()
    q_bytes[0, 254] = 0x38
    q_bytes[1, 255] = 0x38
    weights[tie_row, 0] = torch.tensor([1.0, 2**-20, 0.0, 0.0], device="cuda")
    key_bytes = packed[:pages, :8192].view(pages, 32, 256)
    key_bytes[:, :, 254] = 0x38
    key_bytes[:, :, 255] = 0
    key_bytes[:15, :, 254] = 0x40
    key_bytes[15, :31, 254] = 0x40
    key_bytes[15, 31, 255] = 0x38
    packed[:, 8192:].view(torch.float32).fill_(1)
    packed = packed.view(2 * pages, 32, 1, 260)
    lengths = (
        torch.tensor(
            [0, 1, 31, 32, 33, 511, 512, 513, regions - 1, regions],
            device="cuda",
            dtype=torch.int32,
        )
        .repeat(triton.cdiv(rows // next_n, 10))[: rows // next_n]
        .contiguous()
    )
    runtime = [None] * 9
    runtime[2] = regions
    runtime[4] = [SimpleNamespace(lengths=lengths)]
    runtime[8] = [(lengths, None)] if next_n == 2 else None
    monkeypatch.setattr(score_pipeline, "_layer_compact", lambda *_: True)
    monkeypatch.setattr(score_pipeline, "_layer_runtime_key", lambda *_: ())
    plan = score_pipeline.LayerScorePlan(
        runtime, (0, rows // 2, rows), [(0, rows, ())], query, 1, "v2"
    )
    expected_group = 32 if rows >= 8192 and regions >= 4096 else 16
    assert plan.group_rows == expected_group

    def spans(size):
        return torch.tensor(
            [
                (i, min(size, rows - i), int(i >= rows // 2))
                for i in range(0, rows, size)
            ],
            device="cuda",
            dtype=torch.int32,
        )

    args = (query, weights, packed, lengths)
    expected = sparse_attention_opt.grouped_paged_logits(
        *args, spans(16), regions, pages, 4, next_n, group_rows=16
    )
    launches = []
    submit = sparse_attention_opt._submit_scores

    def record(kernel, grid, launch_args, config, *args, **kwargs):
        launches.append((grid[1], config["BULK_TAIL"]))
        return submit(kernel, grid, launch_args, config, *args, **kwargs)

    monkeypatch.setattr(sparse_attention_opt, "_submit_scores", record)
    actual = sparse_attention_opt.grouped_paged_logits(
        *args,
        plan.spans,
        regions,
        pages,
        4,
        next_n,
        group_rows=plan.group_rows,
        grid_cap=plan.grid_cap,
        warps=4 if expected_group == 32 else 2,
        unit_scales_h4=plan.unit_scales_h4,
    )
    assert launches[0][1] == (expected_group == 32)
    if expected_group == 32:
        assert launches[0][0] == 4
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    top = expected[tie_row].topk(513)
    assert 0 < (top.values[511] - top.values[512]).item() <= 1e-5
    assert top.indices[511].item() == 511
    torch.testing.assert_close(
        actual[tie_row].topk(512).indices.sort().values,
        top.indices[:512].sort().values,
        atol=0,
        rtol=0,
    )
