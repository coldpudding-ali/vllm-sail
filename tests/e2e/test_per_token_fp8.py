# SPDX-License-Identifier: Apache-2.0
"""Compare M890 runtime-width HGGC kernels with the native vLLM quantizer."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.fixture
def quantize():
    from vllm_sail._custom_ops import per_token_fp8_quant
    from vllm_sail.native.extensions import import_kernels

    import_kernels(strict=True)
    return per_token_fp8_quant


def _assert_matches_vllm(x, q, scales):
    import torch

    assert q.dtype == torch.float8_e4m3fn and q.shape == x.shape
    assert scales.dtype == torch.float32 and scales.shape == (x.shape[0], 1)
    ref = torch.empty_like(q)
    ref_scales = torch.empty_like(scales)
    torch.ops._C.dynamic_per_token_scaled_fp8_quant(ref, x, ref_scales, None)
    assert torch.equal(scales.view(torch.int32), ref_scales.view(torch.int32))
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize(
    "width", [1, 17, 384, 1024, 1026, 1028, 1032, 1040, 1536, 3072, 4096, 6144, 8192]
)
def test_per_token_fp8_replay(width, quantize):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.empty((1025, width), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x.zero_()
        assert quantize(x) is not None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, scales = quantize(x)
    for _ in range(2):
        x.normal_(generator=generator)
        x[0].zero_()
        x[0, 0] = -0.0
        x[1].mul_(1e-7)
        x[2, 0] = float("nan")
        x[3, -1] = float("-inf")
        x[4, -1] = torch.finfo(x.dtype).max
        x[5].fill_(float("nan"))
        x[6].fill_(2**-10)
        x[7].fill_(2**-9)
        x[8].fill_(float("inf"))
        # Unit scale. Neighbouring E4M3 ties round in opposite directions.
        if width >= 5:
            x[9, 0] = 448
            x[9, 1:5] = x.new_tensor([1.0625, 1.1875, -1.0625, -1.1875])
        graph.replay()
        _assert_matches_vllm(x, q, scales)


@pytest.mark.parametrize("width", [65, 132, 384, 1024, 1040, 1536, 3072, 6144])
def test_per_token_fp8_all_finite_row_maxima(width, quantize):
    """Sweep every finite, nonnegative BF16 maximum in bounded batches."""
    import torch

    maxima = torch.arange(0x7F80, dtype=torch.int16).view(torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(42)
    for batch in maxima.split(2040):
        # Random signed values in [-amax, amax], with the exact maximum in
        # the last column. 2040 divides 32640.
        values = torch.rand((batch.numel(), width), generator=generator, device="cuda")
        amax = batch.cuda()
        x = values.mul_(2).sub_(1).mul_(amax[:, None]).bfloat16()
        x[:, -1] = amax
        _assert_matches_vllm(x, *quantize(x))


@pytest.mark.parametrize("rows", [0, 1, 3, 7, 9, 511, 512, 1023, 1024])
@pytest.mark.parametrize("width", [3, 384, 1536, 6144])
def test_per_token_fp8_tail_rows(rows, width, quantize):
    import torch

    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    q, scales = quantize(x)
    if rows == 0:
        assert q.shape == x.shape and scales.shape == (0, 1)
    else:
        _assert_matches_vllm(x, q, scales)


@pytest.mark.parametrize(
    "width",
    [
        1,
        2,
        4,
        8,
        16,
        31,
        32,
        63,
        64,
        80,
        112,
        127,
        128,
        129,
        256,
        513,
        1008,
        2048,
        3328,
        5120,
        7168,
        16384,
    ],
)
@pytest.mark.parametrize("rows", [256, 257, 2047, 2048])
def test_per_token_fp8_runtime_width(width, rows, quantize):
    import torch

    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    # Exercise the very last element of every row, including partial warps.
    x[:, -1] = -16.0
    _assert_matches_vllm(x, *quantize(x))


@pytest.mark.parametrize(
    "rows,width,input_offset,output_offset",
    [
        (rows, width, src, dst)
        for src, dst in [(1, 0), (2, 0), (4, 0), (0, 1), (8, 0), (0, 8)]
        for rows in (1, 1025, 4000)
        for width in (1024, 1536, 2048, 3072, 6144)
    ]
    + [
        # Odd row strides rotate through all eight possible input prefixes.
        (17, 33, src, dst)
        for src in range(8)
        for dst in range(8)
    ]
    + [
        (17, 7, 1, 0),  # short rows
        (17, 8, 1, 0),  # no complete pack after peeling
        (17, 15, 3, 3),
        (2048, 1033, 5, 1),  # eight packs per thread
        (17, 32767, 2, 0),
        (17, 32768, 7, 0),
        (17, 32769, 1, 0),  # streaming kernel
        (17, 65536, 5, 7),
    ],
)
def test_per_token_fp8_offset_views(rows, width, input_offset, output_offset):
    import torch

    from vllm_sail._custom_ops import per_token_fp8_quant_op
    from vllm_sail.native.extensions import import_kernels

    import_kernels(strict=True)
    count = rows * width
    x = torch.randn(count + input_offset, device="cuda", dtype=torch.bfloat16)
    x = x[input_offset:].view(rows, width)
    x[::2, 0] = -132
    x[1::2, -1] = 132
    x[:, 1:3] = x.new_tensor([132 / 65536, -132 / 65536])
    storage = torch.full((count + 32,), 0x55, device="cuda", dtype=torch.uint8)
    q = (
        storage[output_offset : output_offset + count]
        .view(torch.float8_e4m3fn)
        .view_as(x)
    )
    scales = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
    per_token_fp8_quant_op()(x, q, scales)
    _assert_matches_vllm(x, q, scales)
    assert (storage[:output_offset] == 0x55).all()
    assert (storage[output_offset + count :] == 0x55).all()


@pytest.mark.parametrize(
    "width", [*range(8, 16), 8193, 16385, 32767, 32768, 32769, 65536]
)
def test_per_token_fp8_pack_boundaries(width, quantize):
    import torch

    x = torch.randn((33, width), device="cuda", dtype=torch.bfloat16)
    # Exercise maxima in both partial packs and on the stream/tile boundary.
    x[::2, 0] = -132
    x[1::2, -1] = 132
    # 132 / 65536 divided by the row scale rounds to an E4M3 subnormal
    # midpoint. A rounded reciprocal alone picks the wrong neighbour.
    x[:, 1:3] = x.new_tensor([132 / 65536, -132 / 65536])
    _assert_matches_vllm(x, *quantize(x))


def test_per_token_fp8_invalid_inputs(quantize):
    import torch

    x = torch.empty((2, 1024), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="BF16"):
        quantize(x.float())
    with pytest.raises(RuntimeError, match="contiguous"):
        quantize(x[:, ::2])
    with pytest.raises(RuntimeError, match="width"):
        quantize(x.new_empty((2, 0)))
