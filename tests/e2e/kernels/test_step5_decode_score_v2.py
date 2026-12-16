# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 decode score v2."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize(
    ("rows", "workers", "tile", "expected_workers", "warps"),
    [(64, 2, 64, 4, 2), (96, 1, 64, 2, 2), (128, 1, 128, 1, 4)],
)
def test_decode_score_v2_interleaved(
    monkeypatch, rows, workers, tile, expected_workers, warps
):
    import torch

    from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch, _direct_scores

    torch.manual_seed(29)
    capacity, stride, pages = 8192, 1179648, 128
    query = (torch.randn(rows, 1, 8, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 8, device="cuda")
    mean = torch.empty_strided(
        (pages, 8, 256), (stride, 256, 1), dtype=torch.uint8, device="cuda"
    )
    mean.copy_(query.view(torch.uint8).reshape(rows, 8, 256).repeat(2, 1, 1)[:pages])
    table = torch.arange(capacity // 8, device="cuda", dtype=torch.int32)
    table = table.remainder(pages).repeat(rows // 4, 1)
    table[::3, ::11] = -1
    slots = torch.arange(rows, device="cuda")
    slots[::7] = -1
    # One inactive slot at each offset, including the last query of a request.
    slots[torch.arange(4, device="cuda") * 5] = -1
    seq = torch.full((rows // 4,), 65536, device="cuda", dtype=torch.int32)
    seq[1::3] = 1031
    seq[-3:] = torch.tensor([1, 3, 4], dtype=seq.dtype, device=seq.device)

    def outputs():
        return (
            torch.full((rows, capacity), 12345.0, device="cuda"),
            torch.empty(rows, device="cuda", dtype=torch.bool),
            *(torch.empty(rows, device="cuda", dtype=torch.int64) for _ in range(2)),
            *(torch.empty(rows, device="cuda", dtype=torch.int32) for _ in range(2)),
        )

    def args(out):
        return (
            query,
            weights,
            mean,
            table,
            slots,
            seq,
            *out,
            *query.stride()[:2],
            *weights.stride()[:2],
            table.shape[1],
            table.stride(0),
            slots.stride(0),
            seq.stride(0),
            pages,
            8,
            stride,
            capacity,
            capacity,
            8,
            128,
            workers,
            1,
            4,
        )

    expected, actual = outputs(), outputs()
    grid = (workers, rows)
    launch = DirectScoresLaunch(_direct_scores, _direct_scores, (0,))
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v0")
    launch[grid](*args(expected), num_warps=4, enable_fp_fusion=False)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    seen = []
    submit = DirectScoresLaunch._submit

    def record(call, actual_args, kwargs, backend, source_args=None):
        seen.append(
            (backend, actual_args[26:28], kwargs["num_warps"], kwargs["HEAD_MAJOR"])
        )
        return submit(call, actual_args, kwargs, backend, source_args)

    monkeypatch.setattr(DirectScoresLaunch, "_submit", staticmethod(record))
    launch[grid](*args(actual), num_warps=4, enable_fp_fusion=False)
    assert seen == [("direct_mtp", (tile, expected_workers), warps, True)]
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
