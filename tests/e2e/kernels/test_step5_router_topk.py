# SPDX-License-Identifier: Apache-2.0
"""Check independent Step5 Top8 across the Triton dispatch boundary."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.cap89
@pytest.mark.parametrize(
    "rows", [1, 32, 39, 40, 64, 128, 156, 157, 256, 512, 513, 2816]
)
@pytest.mark.parametrize("id_dtype", ["int32", "int64"])
@pytest.mark.parametrize("renormalize", [False, True])
def test_independent_sigmoid_topk(monkeypatch, rows, id_dtype, renormalize):
    """Standalone Top8 masks padding IDs but preserves native weights/source rows."""
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router

    logits = torch.zeros((rows, 352), device="cuda")
    logits[1:] = torch.arange(352, device="cuda") / 96 - 2
    logits[::2, 9] = float("nan")
    bias = torch.zeros(352, device="cuda")
    bias[351] = 0.01
    padding = torch.zeros(rows, device="cuda", dtype=torch.bool)
    if rows > 1:
        padding[-1] = True
    monkeypatch.setattr(
        fused_topk_bias_router, "get_moe_padding_mask", lambda _: padding
    )

    def allocate():
        return (
            torch.empty((rows, 8), device="cuda"),
            torch.empty((rows, 8), device="cuda", dtype=getattr(torch, id_dtype)),
            torch.empty((rows, 8), device="cuda", dtype=torch.int32),
        )

    expected = allocate()
    actual = allocate()
    native = ops.topk_sigmoid
    native(*expected, logits, renormalize, bias, 2.0, is_padding=padding)
    native_calls = []

    def record_native(*args, **kwargs):
        native_calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(ops, "topk_sigmoid", record_native)
    fused_topk_bias_router.vllm_topk_sigmoid(*actual, logits, renormalize, bias, 2.0)
    assert bool(native_calls) == (rows > 512)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)
    if rows > 1:
        assert torch.all(actual[1][-1] == -1)
        assert torch.all(actual[0][-1] > 0)

    if rows in (32, 157):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_topk_bias_router.vllm_topk_sigmoid(
                *actual, logits, renormalize, bias, 2.0
            )
        padding.logical_not_()
        for output in actual:
            output.zero_()
        graph.replay()
        native(*expected, logits, renormalize, bias, 2.0, is_padding=padding)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want)


@pytest.mark.cap80
@pytest.mark.parametrize(
    "rows", [1, 4, 32, 33, 64, 65, 128, 256, 257, 320, 384, 385, 448, 512, 513]
)
@pytest.mark.parametrize("id_dtype", ["int32", "int64"])
@pytest.mark.parametrize("renormalize,scaling", [(False, 1.0), (True, 2.0)])
def test_sm80_independent_topk_contract(
    monkeypatch, rows, id_dtype, renormalize, scaling
):
    """Check ties, NaNs, padding, offset views and graphs through the router entry."""
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router

    import vllm_sail

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_ROUTER", "1")
    vllm_sail.register_out_of_tree()
    # Record native fallback calls to reject comparisons of the same native path.
    native_calls = []
    native = ops.topk_sigmoid

    def record_native(*args, **kwargs):
        native_calls.append(True)
        return native(*args, **kwargs)

    torch.manual_seed(17)
    logits = torch.randn(rows * 352 + 1, device="cuda")[1:].view(rows, 352)
    logits[0] = 0
    logits[::2, 9] = float("nan")
    if rows > 1:
        logits[1, :2] = torch.tensor([float("inf"), -float("inf")], device="cuda")
    bias = torch.zeros(353, device="cuda")[1:]
    bias[351] = 0.01
    padding = torch.zeros(rows, device="cuda", dtype=torch.bool)
    if rows > 1:
        padding[-1] = True
    monkeypatch.setattr(
        fused_topk_bias_router, "get_moe_padding_mask", lambda _: padding
    )

    def allocate():
        return tuple(
            torch.empty(rows * 8 + 1, device="cuda", dtype=dtype)[1:].view(rows, 8)
            for dtype in (torch.float32, getattr(torch, id_dtype), torch.int32)
        )

    expected, actual = allocate(), allocate()
    native(*expected, logits, renormalize, bias, scaling, is_padding=padding)
    monkeypatch.setattr(ops, "topk_sigmoid", record_native)
    fused_topk_bias_router.vllm_topk_sigmoid(
        *actual, logits, renormalize, bias, scaling
    )
    assert bool(native_calls) == (rows > 512)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)

    if rows in (32, 385):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_topk_bias_router.vllm_topk_sigmoid(
                *actual, logits, renormalize, bias, scaling
            )
        for step in (1, 2):
            logits.nan_to_num_().add_(step * 0.125)
            padding.logical_not_()
            graph.replay()
            native(*expected, logits, renormalize, bias, scaling, is_padding=padding)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want)

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_ROUTER", "0")
    native_calls.clear()
    fused_topk_bias_router.vllm_topk_sigmoid(
        *actual, logits, renormalize, bias, scaling
    )
    assert native_calls
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.cap80
@pytest.mark.parametrize(
    "kind", ["all_nan", "all_negative_inf", "negative_bias", "nan_bias"]
)
@pytest.mark.parametrize("renormalize", [False, True])
def test_sm80_topk_degenerate_probabilities(monkeypatch, kind, renormalize):
    """Degenerate probabilities/bias must preserve the native three-output contract."""
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router

    logits = torch.zeros((4, 352), device="cuda")
    bias = torch.zeros(352, device="cuda")
    if kind == "all_nan":
        logits.fill_(float("nan"))
    elif kind == "all_negative_inf":
        logits.fill_(-float("inf"))
    elif kind == "negative_bias":
        bias.fill_(-2.0)
    else:
        bias[9] = float("nan")
    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_ROUTER", "1")
    monkeypatch.setattr(fused_topk_bias_router, "get_moe_padding_mask", lambda _: None)

    def allocate():
        return (
            torch.empty((4, 8), device="cuda"),
            torch.empty((4, 8), device="cuda", dtype=torch.int32),
            torch.empty((4, 8), device="cuda", dtype=torch.int32),
        )

    expected, actual = allocate(), allocate()
    ops.topk_sigmoid(*expected, logits, renormalize, bias, 2.0)
    fused_topk_bias_router.vllm_topk_sigmoid(*actual, logits, renormalize, bias, 2.0)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)
