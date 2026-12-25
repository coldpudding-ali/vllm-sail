# SPDX-License-Identifier: Apache-2.0
"""Device numeric parity, torch.compile(fullgraph=True), and latency benchmark
for native PPU HY V4 iHC boundary (`_ppu_C::hy_v4_ihc_boundary`)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a real PPU/CUDA device", allow_module_level=True)

from vllm_sail import _custom_ops as sail_ops  # noqa: E402

pytestmark = [pytest.mark.ppu]

HC = 4
MAGNITUDE = 2.0
HC_EPS = 1e-6
RMS_EPS = 1e-5
VARIANCE_EPS = 1e-5


@pytest.fixture(scope="module")
def ppu_ihc_ops():
    if not sail_ops.ensure_hy_v4_ihc_ops_initialized():
        pytest.skip(
            "vllm_sail._C hy_v4_ihc_boundary op is not built in this environment"
        )
    return sail_ops


def _ref_unfused(
    residual: torch.Tensor,
    x: torch.Tensor | None,
    post: torch.Tensor | None,
    weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    round_before_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact high-precision Python reference matching upstream hc.py & test_hy_v4_ihc_boundary.py."""
    act_dtype = residual.dtype
    if x is not None:
        assert post is not None
        residual = (
            post.double()[:, :, None] * x.double()[:, None, :] + residual.double()
        ).to(act_dtype)

    r_f64 = residual.double()
    flat = r_f64.flatten(1)
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = (flat @ weight.double().t()) * rstd
    pre = (
        torch.sigmoid(mixes[:, :HC] * hc_scale[0].double() + hc_base[:HC].double())
        + HC_EPS
    )
    post_out = (
        MAGNITUDE
        * torch.sigmoid(mixes[:, HC:] * hc_scale[1].double() + hc_base[HC:].double())
        + HC_EPS
    ).to(torch.float32)

    hidden = (pre[:, :, None] * r_f64).sum(1)
    if round_before_norm:
        hidden = hidden.to(act_dtype).double()
    if norm_weight is not None:
        hidden = hidden * torch.rsqrt(
            hidden.square().mean(-1, keepdim=True) + VARIANCE_EPS
        )
        hidden = hidden * norm_weight.double()
    return residual, hidden.to(act_dtype), post_out


def _ref_per_token_group_quant_fp8_packed(
    x: torch.Tensor, group_size: int = 128, eps: float = 1e-10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact UE8M0 group-128 FP8 E4M3FN quantization matching DeepGEMM packed layout."""
    m, h = x.shape
    assert h % (group_size * 4) == 0
    num_groups = h // group_size
    num_packed = num_groups // 4
    scale_m = ((m + 3) // 4) * 4

    xf = x.float().view(m, num_groups, group_size)
    amax = xf.abs().amax(dim=-1).clamp(min=eps)
    raw_scale = (amax / 448.0).clamp(min=eps)
    bits = raw_scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int64)
    inv_bits = ((254 - exp) << 23).to(torch.int32)
    inv = inv_bits.view(torch.float32)

    scaled = (xf * inv.unsqueeze(-1)).clamp(-448.0, 448.0)
    q = scaled.to(torch.float8_e4m3fn).view(m, h)

    # Pack 4 consecutive UE8M0 exponent bytes into column-major int32 [num_packed, scale_m].
    exp_u8 = exp.to(torch.uint8).view(m, num_packed, 4)  # [m, num_packed, 4]
    packed_i32 = (
        exp_u8[..., 0].to(torch.int32)
        | (exp_u8[..., 1].to(torch.int32) << 8)
        | (exp_u8[..., 2].to(torch.int32) << 16)
        | (exp_u8[..., 3].to(torch.int32) << 24)
    )  # [m, num_packed]
    buf = torch.zeros((num_packed, scale_m), dtype=torch.int32, device=x.device)
    if m > 0:
        buf[:, :m] = packed_i32.transpose(0, 1)
    s = buf.transpose(0, 1).narrow(0, 0, m)
    return q, s


def _make_inputs(
    num_tokens: int,
    hidden_size: int,
    *,
    dtype: torch.dtype,
    offset_views: bool = False,
    seed: int = 0,
):
    torch.manual_seed(seed + num_tokens * 31 + hidden_size)
    device = torch.device("cuda")
    pad = 1 if offset_views else 0
    residual = (torch.randn(num_tokens + pad, HC, hidden_size, device=device) * 2).to(
        dtype
    )[pad:]
    x = torch.randn(num_tokens + pad, hidden_size, device=device).to(dtype)[pad:]
    post = torch.rand(num_tokens, HC, device=device, dtype=torch.float32) * 2.0
    weight = (
        torch.randn(2 * HC, HC * hidden_size, device=device, dtype=torch.float32) * 6e-3
    )
    hc_scale = torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
    hc_base = torch.randn(2 * HC, device=device, dtype=torch.float32) * 0.5
    norm_weight = (1.0 + 0.1 * torch.randn(hidden_size, device=device)).to(dtype)
    return residual, x, post, weight, hc_scale, hc_base, norm_weight


def test_post_eps_only_offsets_post_gates(ppu_ihc_ops):
    args = (
        *_make_inputs(8, 512, dtype=torch.bfloat16),
        MAGNITUDE,
        0.125,
        RMS_EPS,
        VARIANCE_EPS,
    )
    default = ppu_ihc_ops.hy_v4_ihc_boundary(*args)
    explicit = ppu_ihc_ops.hy_v4_ihc_boundary(*args, post_eps=0.0)
    torch.testing.assert_close(explicit[0], default[0])
    torch.testing.assert_close(explicit[1], default[1])
    torch.testing.assert_close(explicit[2], default[2] - 0.125)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 8, 37, 256, 1024])
@pytest.mark.parametrize("hidden_size", [512, 2816, 3072, 6144])
@pytest.mark.parametrize("with_post", [True, False])
@pytest.mark.parametrize("with_norm", [True, False])
@pytest.mark.parametrize("round_before_norm", [False, True])
def test_hy_v4_ihc_boundary_numeric_parity(
    ppu_ihc_ops,
    dtype,
    num_tokens,
    hidden_size,
    with_post,
    with_norm,
    round_before_norm,
):
    residual, x, post, weight, hc_scale, hc_base, norm_weight = _make_inputs(
        num_tokens, hidden_size, dtype=dtype, offset_views=(num_tokens == 8)
    )
    if not with_post:
        x = post = None
    if not with_norm:
        norm_weight = None

    new_res, hidden, post_out, fp8_tuple = ppu_ihc_ops.hy_v4_ihc_boundary(
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        MAGNITUDE,
        HC_EPS,
        RMS_EPS,
        VARIANCE_EPS,
        round_before_norm=round_before_norm,
        fp8_out=False,
    )

    assert fp8_tuple is None
    assert hidden.shape == (num_tokens, hidden_size) and hidden.dtype == dtype
    assert post_out.shape == (num_tokens, HC) and post_out.dtype == torch.float32
    assert new_res.shape == (num_tokens, HC, hidden_size) and new_res.dtype == dtype
    if not with_post:
        assert new_res.data_ptr() == residual.data_ptr()
    if num_tokens == 0:
        return

    step_ulp = 2.0**-7 if dtype == torch.bfloat16 else 2.0**-10
    subnormal_ulp = 2.0**-133 if dtype == torch.bfloat16 else 2.0**-24
    if with_post:
        exact = post.double()[:, :, None] * x.double()[:, None, :] + residual.double()
        one_step = (exact.to(dtype).double().abs() * step_ulp).clamp(min=subnormal_ulp)
        assert ((new_res.double() - exact).abs() <= one_step).all()

    _, ref_hidden, ref_post = _ref_unfused(
        new_res,
        None,
        None,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        round_before_norm=round_before_norm,
    )
    torch.testing.assert_close(post_out, ref_post, rtol=1e-4, atol=1e-4)

    diff = (hidden.float() - ref_hidden.float()).abs()
    rel_l2 = diff.norm() / ref_hidden.float().norm().clamp(min=1e-12)
    one_flip = (diff > 0).sum() <= 2 and (
        diff <= ref_hidden.float().abs() * step_ulp + 1e-6
    ).all()
    assert rel_l2 < 2e-4 or one_flip, f"rel_l2={rel_l2}"


@pytest.mark.parametrize("num_tokens", [1, 3, 8, 256, 1024])
def test_hy_v4_ihc_boundary_deterministic_across_split_k(
    ppu_ihc_ops, monkeypatch, num_tokens
):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    residual, x, post, weight, hc_scale, hc_base, norm_weight = _make_inputs(
        num_tokens, 6144, dtype=torch.bfloat16
    )
    args = (
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        MAGNITUDE,
        HC_EPS,
        RMS_EPS,
        VARIANCE_EPS,
    )
    first = ppu_ihc_ops.hy_v4_ihc_boundary(*args)
    for _ in range(3):
        again = ppu_ihc_ops.hy_v4_ihc_boundary(*args)
        for a, b in zip(first[:3], again[:3], strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("fp8_out", [False, True])
@pytest.mark.parametrize("with_post", [True, False])
def test_hy_v4_ihc_boundary_batch_invariant_across_split_k_regimes(
    ppu_ihc_ops, monkeypatch, fp8_out, with_post
):
    """Under VLLM_BATCH_INVARIANT=1, outputs must be bit-identical across all
    batch sizes that would otherwise pick distinct split-K / warp configs
    (e.g. M=1, M=3, M=8, M=256 vs M=1024) as well as unaligned slices."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    res_full, x_full, post_full, w, sc, bs, nw = _make_inputs(
        1024, 6144, dtype=torch.bfloat16
    )
    if not with_post:
        x_full = post_full = None

    def _run(res, xv, pv):
        return ppu_ihc_ops.hy_v4_ihc_boundary(
            res,
            xv,
            pv,
            w,
            sc,
            bs,
            nw,
            MAGNITUDE,
            HC_EPS,
            RMS_EPS,
            VARIANCE_EPS,
            fp8_out=fp8_out,
        )

    ref = _run(res_full, x_full, post_full)
    # Prefix batches spanning every adaptive split-K regime (M=1, 3, 4, 8, 256)
    # plus an unaligned single-token slice [5:6] inside a 4-token tile.
    for start, end in [(0, 1), (0, 3), (0, 4), (0, 8), (0, 256), (5, 6)]:
        sub = _run(
            res_full[start:end].contiguous(),
            x_full[start:end].contiguous() if x_full is not None else None,
            post_full[start:end].contiguous() if post_full is not None else None,
        )
        assert torch.equal(ref[0][start:end], sub[0]), (
            f"residual mismatch [{start}:{end}]"
        )
        assert torch.equal(ref[1][start:end], sub[1]), (
            f"hidden mismatch [{start}:{end}]"
        )
        assert torch.equal(ref[2][start:end], sub[2]), f"post mismatch [{start}:{end}]"
        if fp8_out:
            assert ref[3] is not None and sub[3] is not None
            assert torch.equal(ref[3][0][start:end], sub[3][0]), (
                f"fp8 hidden mismatch [{start}:{end}]"
            )
            assert torch.equal(ref[3][1][start:end], sub[3][1]), (
                f"fp8 scale mismatch [{start}:{end}]"
            )

    # Also confirm default adaptive mode across M=1 vs M=1024 stays within
    # tight FP32 reduction tolerance across distinct split-K regimes.
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    ref_adapt = _run(res_full, x_full, post_full)
    sub_adapt = _run(
        res_full[:1].contiguous(),
        x_full[:1].contiguous() if x_full is not None else None,
        post_full[:1].contiguous() if post_full is not None else None,
    )
    assert torch.equal(ref_adapt[0][:1], sub_adapt[0])
    torch.testing.assert_close(ref_adapt[1][:1], sub_adapt[1], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ref_adapt[2][:1], sub_adapt[2], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 3, 5, 37, 1024])
@pytest.mark.parametrize("hidden_size", [512, 3072, 6144])
@pytest.mark.parametrize("with_post", [True, False])
def test_hy_v4_ihc_boundary_fp8_out_bitwise_parity(
    ppu_ihc_ops, dtype, num_tokens, hidden_size, with_post
):
    residual, x, post, weight, hc_scale, hc_base, norm_weight = _make_inputs(
        num_tokens, hidden_size, dtype=dtype
    )
    # Vary per-128-channel scales across binades so every group exercises a distinct exponent.
    binades = torch.exp2(torch.randint(-6, 6, (hidden_size // 128, 1), device="cuda"))
    norm_weight = (norm_weight.float().view(-1, 128) * binades).flatten().to(dtype)
    if not with_post:
        x = post = None

    args = (
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        MAGNITUDE,
        HC_EPS,
        RMS_EPS,
        VARIANCE_EPS,
    )
    plain = ppu_ihc_ops.hy_v4_ihc_boundary(*args, fp8_out=False)
    fused = ppu_ihc_ops.hy_v4_ihc_boundary(*args, fp8_out=True)

    assert plain[3] is None
    for a, b in zip(plain[:3], fused[:3], strict=True):
        assert torch.equal(a, b)

    assert fused[3] is not None
    q, s = fused[3]
    ref_q, ref_s = _ref_per_token_group_quant_fp8_packed(fused[1], group_size=128)
    assert q.shape == ref_q.shape and q.dtype == torch.float8_e4m3fn
    assert s.shape == ref_s.shape and s.stride() == ref_s.stride()
    assert s.dtype == torch.int32
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s, ref_s)

    # Also cross-check against upstream DeepGEMM quantizer when installed.
    try:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8_packed_for_deepgemm,
        )
    except ImportError:
        per_token_group_quant_fp8_packed_for_deepgemm = None
    if per_token_group_quant_fp8_packed_for_deepgemm is not None:
        up_q, up_s = per_token_group_quant_fp8_packed_for_deepgemm(
            fused[1], group_size=128, use_ue8m0=True
        )
        assert s.shape == up_s.shape and s.stride() == up_s.stride()
        assert torch.equal(q.view(torch.uint8), up_q.view(torch.uint8))
        assert torch.equal(s, up_s)


@pytest.mark.parametrize("with_post", [True, False])
@pytest.mark.parametrize("with_norm", [True, False])
@pytest.mark.parametrize("fp8_out", [False, True])
def test_hy_v4_ihc_boundary_torch_compile_fullgraph(
    ppu_ihc_ops, with_post, with_norm, fp8_out
):
    residual, x, post, weight, hc_scale, hc_base, norm_weight = _make_inputs(
        16, 3072, dtype=torch.bfloat16
    )
    if not with_post:
        x = post = None
    if not with_norm:
        norm_weight = None

    def fn(res, x_in, post_in, w, sc, bs, nw):
        r_out, h_out, p_out, fp8 = ppu_ihc_ops.hy_v4_ihc_boundary(
            res,
            x_in,
            post_in,
            w,
            sc,
            bs,
            nw,
            MAGNITUDE,
            HC_EPS,
            RMS_EPS,
            VARIANCE_EPS,
            round_before_norm=False,
            fp8_out=fp8_out,
        )
        if fp8 is not None:
            return r_out, h_out, p_out, fp8[0], fp8[1]
        return r_out, h_out, p_out

    compiled = torch.compile(fn, fullgraph=True)
    eager_out = fn(residual, x, post, weight, hc_scale, hc_base, norm_weight)
    comp_out = compiled(residual, x, post, weight, hc_scale, hc_base, norm_weight)

    assert len(eager_out) == len(comp_out)
    for a, b in zip(eager_out, comp_out, strict=True):
        if a.dtype == torch.float8_e4m3fn:
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        else:
            assert torch.equal(a, b)


@pytest.mark.parametrize(
    "m,h", [(0, 512), (0, 3072), (1, 8192), (5, 1024), (6, 512), (7, 512)]
)
@pytest.mark.parametrize("fp8_out", [False, True])
def test_ihc_real_and_fake_output_layout(ppu_ihc_ops, m, h, fp8_out):
    from torch._subclasses.fake_tensor import FakeTensorMode

    inputs = _make_inputs(m, h, dtype=torch.bfloat16)
    scalars = (MAGNITUDE, HC_EPS, RMS_EPS, VARIANCE_EPS, True, fp8_out)
    op = torch.ops._ppu_C.hy_v4_ihc_boundary
    actual = op(*inputs, *scalars)
    with FakeTensorMode() as mode:
        fake = op(*(mode.from_tensor(t) for t in inputs), *scalars)
        for a, b in zip(actual, fake, strict=True):
            assert (a.shape, a.stride(), a.dtype, a.device) == (
                b.shape,
                b.stride(),
                b.dtype,
                b.device,
            )
    scale = actual[-1]
    if fp8_out:
        padded = (m + 3) // 4 * 4
        assert scale.shape == (m, h // 512)
        assert scale.stride() == (1, max(1, padded))
        if padded > m:
            storage = scale.as_strided((padded, h // 512), scale.stride())
            assert not storage[m:].count_nonzero()
    else:
        assert scale.shape == (0, 0) and scale.stride() == (1, 1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ihc_fp8_special_values(ppu_ihc_ops, dtype):
    residual, _, _, w, sc, bs, nw = _make_inputs(1, 512, dtype=dtype)
    # Unit RMS-normalized activation lets norm_weight inject special values
    # into individual groups without poisoning the earlier reductions.
    residual.fill_(1)
    w.zero_()
    bs.zero_()
    nw.zero_()
    nw[128:256] = torch.finfo(dtype).tiny / 2
    nw[256] = float("nan")
    nw[257] = 1
    nw[384:388] = torch.tensor([float("inf"), -float("inf"), 1, -1], dtype=dtype)
    _, hidden, _, (q, s) = ppu_ihc_ops.hy_v4_ihc_boundary(
        residual, None, None, w, sc, bs, nw, 1.0, 0.0, 0.0, 0.0, fp8_out=True
    )
    torch.testing.assert_close(hidden[0], nw, rtol=0, atol=0, equal_nan=True)
    # fmaxf ignores NaNs in amax. The minimum scale is 2^-33, and
    # upstream uses -Inf as the multiplier for an infinite group maximum.
    # The FP16 subnormal 2^-15 needs scale 2^-23. The BF16 one hits the floor.
    sub_exp = 104 if dtype == torch.float16 else 94
    assert (s.item() & 0xFFFFFFFF).to_bytes(4, "little") == bytes(
        [94, sub_exp, 119, 255]
    )
    inv = torch.tensor([2.0**33, 2.0 ** (127 - sub_exp), 256.0, -float("inf")])
    scaled = hidden.cpu().float().view(4, 128) * inv[:, None]
    expected = torch.nan_to_num(scaled, nan=-448.0).clamp(-448, 448)
    expected = expected.to(torch.float8_e4m3fn).view(torch.uint8).reshape_as(q)
    assert torch.equal(q.view(torch.uint8).cpu(), expected)


@pytest.mark.parametrize("index", range(7))
@pytest.mark.parametrize("fault", ["shape", "dtype", "alignment", "device", "stride"])
def test_ihc_rejects_bad_inputs(ppu_ihc_ops, index, fault):
    args = list(_make_inputs(3, 512, dtype=torch.bfloat16))
    t = args[index]
    if fault == "shape":
        args[index] = t.reshape(-1, 1) if t.ndim == 1 else t.flatten()
    elif fault == "dtype":
        args[index] = t.to(torch.float16)
    elif fault == "alignment":
        args[index] = t.new_empty(t.numel() + 1)[1:].view_as(t)
    elif fault == "device":
        args[index] = t.cpu()
    else:
        args[index] = t.new_empty((*t.shape, 2))[..., 0]
    with pytest.raises(RuntimeError, match="hy_v4_ihc_boundary"):
        ppu_ihc_ops.hy_v4_ihc_boundary(*args, MAGNITUDE, HC_EPS, RMS_EPS, VARIANCE_EPS)


@pytest.mark.parametrize("h,fp8", [(63, False), (2816, True), (8256, False)])
def test_ihc_empty_batch_still_checks_shape(ppu_ihc_ops, h, fp8):
    args = _make_inputs(0, h, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="hidden"):
        ppu_ihc_ops.hy_v4_ihc_boundary(
            *args, MAGNITUDE, HC_EPS, RMS_EPS, VARIANCE_EPS, fp8_out=fp8
        )


@pytest.mark.parametrize("missing", [1, 2])
def test_ihc_rejects_unpaired_post(ppu_ihc_ops, missing):
    args = list(_make_inputs(0, 64, dtype=torch.float16))
    args[missing] = None
    with pytest.raises(RuntimeError, match="x and post"):
        ppu_ihc_ops.hy_v4_ihc_boundary(*args, MAGNITUDE, HC_EPS, RMS_EPS, VARIANCE_EPS)


@pytest.mark.parametrize("round_before_norm", [False, True])
def test_ihc_distinct_epsilons(ppu_ihc_ops, round_before_norm):
    residual, _, _, w, sc, bs, nw = _make_inputs(5, 64, dtype=torch.float16)
    # Make both normalization epsilons significant relative to their inputs.
    residual.mul_(0.125)
    magnitude, gate_eps, rms_eps, variance_eps = 1.25, 0.01, 0.02, 0.08
    _, hidden, post, _ = ppu_ihc_ops.hy_v4_ihc_boundary(
        residual,
        None,
        None,
        w,
        sc,
        bs,
        nw,
        magnitude,
        gate_eps,
        rms_eps,
        variance_eps,
        round_before_norm=round_before_norm,
    )
    flat = residual.double().flatten(1)
    mixes = (flat @ w.double().T) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms_eps
    )
    gates = torch.sigmoid(mixes * sc.repeat_interleave(HC) + bs)
    expected = ((gates[:, :HC] + gate_eps).unsqueeze(-1) * residual.double()).sum(1)
    if round_before_norm:
        expected = expected.half().double()
    expected *= torch.rsqrt(expected.square().mean(-1, keepdim=True) + variance_eps)
    torch.testing.assert_close(
        post, (magnitude * gates[:, HC:] + gate_eps).float(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(hidden, (expected * nw).half(), rtol=1e-3, atol=1e-6)


def test_ihc_current_stream_and_device(ppu_ihc_ops):
    previous = torch.cuda.current_device()
    target = (previous + 1) % torch.cuda.device_count()
    stream = torch.cuda.Stream(device=target)
    with torch.cuda.stream(stream):
        inputs = _make_inputs(5, 64, dtype=torch.float16)
        with torch.cuda.device(previous):
            result = ppu_ihc_ops.hy_v4_ihc_boundary(
                *inputs, MAGNITUDE, HC_EPS, RMS_EPS, VARIANCE_EPS
            )
            assert torch.cuda.current_device() == previous
        assert all(t.device.index == target for t in result[:3])
        assert torch.isfinite(result[1]).all()
    stream.synchronize()


def test_hy_v4_ihc_boundary_benchmark_vs_unfused(ppu_ihc_ops):
    """Measure fused PPU kernel latency & bandwidth vs unfused PyTorch eager."""
    configs = [
        (1, 3072),
        (16, 3072),
        (256, 3072),
        (1024, 3072),
        (1, 6144),
        (16, 6144),
        (256, 6144),
        (1024, 6144),
    ]

    def _unfused_eager(res, x, post, w, sc, bs, nw):
        res_new = (post.unsqueeze(-1) * x.unsqueeze(-2).float() + res.float()).to(
            res.dtype
        )
        flat = res_new.flatten(1).float()
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_EPS)
        mixes = (flat @ w.t()) * rstd
        pre = torch.sigmoid(mixes[:, :HC] * sc[0] + bs[:HC]) + HC_EPS
        post_out = MAGNITUDE * torch.sigmoid(mixes[:, HC:] * sc[1] + bs[HC:]) + HC_EPS
        hidden = (pre.unsqueeze(-1) * res_new.float()).sum(1)
        hidden = hidden * torch.rsqrt(
            hidden.square().mean(-1, keepdim=True) + VARIANCE_EPS
        )
        hidden = (hidden * nw.float()).to(res.dtype)
        return res_new, hidden, post_out

    for m, h in configs:
        residual, x, post, weight, hc_scale, hc_base, norm_weight = _make_inputs(
            m, h, dtype=torch.bfloat16
        )
        for _ in range(10):
            ppu_ihc_ops.hy_v4_ihc_boundary(
                residual,
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                MAGNITUDE,
                HC_EPS,
                RMS_EPS,
                VARIANCE_EPS,
            )
            ppu_ihc_ops.hy_v4_ihc_boundary(
                residual,
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                MAGNITUDE,
                HC_EPS,
                RMS_EPS,
                VARIANCE_EPS,
                fp8_out=True,
            )
            _unfused_eager(residual, x, post, weight, hc_scale, hc_base, norm_weight)
        torch.cuda.synchronize()

        iters = 50
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(iters):
            ppu_ihc_ops.hy_v4_ihc_boundary(
                residual,
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                MAGNITUDE,
                HC_EPS,
                RMS_EPS,
                VARIANCE_EPS,
            )
        end.record()
        torch.cuda.synchronize()
        fused_us = start.elapsed_time(end) * 1000.0 / iters

        start.record()
        for _ in range(iters):
            ppu_ihc_ops.hy_v4_ihc_boundary(
                residual,
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                MAGNITUDE,
                HC_EPS,
                RMS_EPS,
                VARIANCE_EPS,
                fp8_out=True,
            )
        end.record()
        torch.cuda.synchronize()
        fused_fp8_us = start.elapsed_time(end) * 1000.0 / iters

        start.record()
        for _ in range(iters):
            _unfused_eager(residual, x, post, weight, hc_scale, hc_base, norm_weight)
        end.record()
        torch.cuda.synchronize()
        ref_us = start.elapsed_time(end) * 1000.0 / iters

        # Minimum algorithmic HBM traffic: read residual + x + weight + norm_weight,
        # write residual_out + hidden_out + post_out.
        bytes_moved = (
            m * HC * h * 2 * 2  # residual read + write
            + m * h * 2 * 2  # x read + hidden_out write
            + 2 * HC * HC * h * 4  # FP32 weight read
            + h * 2  # norm_weight read
            + m * HC * 4 * 2  # post read + post_out write
        )
        bw_gbps = (bytes_moved / 1e9) / (fused_us / 1e6)
        speedup = ref_us / fused_us
        print(
            f"[hy_v4_ihc_boundary] M={m:4d} H={h:4d}: "
            f"fused={fused_us:7.1f} us, fused_fp8={fused_fp8_us:7.1f} us, "
            f"eager={ref_us:7.1f} us, speedup={speedup:5.2f}x, "
            f"eff_bw={bw_gbps:6.1f} GB/s"
        )
        assert fused_us > 0.0 and fused_fp8_us > 0.0
