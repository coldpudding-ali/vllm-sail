# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent SM80 indexer with static fragments preserving upstream rounding."""

from vllm.triton_utils import tl, triton

from vllm_sail.models.step5.ops.soft_fp8 import _indexer_store_value


@triton.jit
def _rms_variance(x, ROWS: tl.constexpr):
    fragments = (
        x.reshape((ROWS, 2, 32, 4)).permute((0, 2, 1, 3)).reshape((ROWS, 32, 4, 2))
    )
    even, odd = tl.split(fragments)
    a, b = tl.split(even.reshape((ROWS, 32, 2, 2)))
    v0, v4 = tl.split(a)
    v2, v6 = tl.split(b)
    a, b = tl.split(odd.reshape((ROWS, 32, 2, 2)))
    v1, v5 = tl.split(a)
    v3, v7 = tl.split(b)
    values = (v0, v1, v2, v3, v4, v5, v6, v7)
    partial = tl.full((ROWS, 32), 0, tl.float32)
    for i in tl.static_range(8):
        partial = partial + values[i] * values[i]
    lane = tl.arange(0, 32)
    for i in tl.static_range(5):
        index = tl.broadcast_to((lane ^ (16 >> i))[None, :], (ROWS, 32))
        partial = partial + tl.gather(partial, index, 1)
    return tl.sum(tl.where(lane[None, :] == 0, partial, 0), 1) / 256


@triton.jit
def _combine(mb, vb, cb, ma, va, ca):
    delta = mb - ma
    count = ca + cb
    inv = tl.div_rn(1.0, count)
    mean = tl.fma(ca * inv, ma, cb * inv * mb)
    variance = tl.fma(delta * delta * ca, cb * inv, va + vb)
    return mean, variance, count


@triton.jit
def _layer_stats(x, ROWS: tl.constexpr):
    a, b = tl.split(x.reshape((ROWS, 64, 2, 2)))
    v0, v2 = tl.split(a)
    v1, v3 = tl.split(b)
    values = (v0, v1, v2, v3)
    lane = tl.arange(0, 64)
    mean = tl.full((ROWS, 64), 0, tl.float32)
    var = tl.full((ROWS, 64), 0, tl.float32)
    for i in tl.static_range(4):
        value = values[i]
        delta = value - mean
        mean = tl.fma(delta, 1.0 / (i + 1), mean)
        var = tl.fma(delta, value - mean, var)
    count = tl.full((ROWS, 64), 4, tl.float32)
    for offset in tl.static_range(5):
        distance = 16 >> offset
        other = tl.where(lane % 32 + distance < 32, lane + distance, lane)
        index = tl.broadcast_to(other[None, :], (ROWS, 64))
        mean, var, count = _combine(
            mean,
            var,
            count,
            tl.gather(mean, index, 1),
            tl.gather(var, index, 1),
            tl.gather(count, index, 1),
        )
    index = tl.broadcast_to((lane ^ 32)[None, :], (ROWS, 64))
    mean, var, count = _combine(
        mean,
        var,
        count,
        tl.gather(mean, index, 1),
        tl.gather(var, index, 1),
        tl.gather(count, index, 1),
    )
    return (
        tl.sum(tl.where(lane[None, :] == 0, mean, 0), 1),
        tl.sum(tl.where(lane[None, :] == 0, var, 0), 1) / 256,
    )


@triton.jit
def _rope(
    x,
    position,
    Rope,
    ROPE_STRIDE: tl.constexpr,
    ROTARY: tl.constexpr,
    ROWS: tl.constexpr,
    NATIVE: tl.constexpr,
    DTYPE: tl.constexpr,
):
    half: tl.constexpr = ROTARY // 2
    groups: tl.constexpr = 256 // ROTARY
    dim = tl.arange(0, 256)
    partner = tl.flip(x.reshape((ROWS, groups, 2, half)), 2).reshape((ROWS, 256))
    phase = tl.arange(0, half)
    cos = tl.load(Rope + position[:, None] * ROPE_STRIDE + phase[None, :]).to(
        tl.float32
    )
    sin = tl.load(Rope + position[:, None] * ROPE_STRIDE + half + phase[None, :]).to(
        tl.float32
    )
    cos = tl.broadcast_to(cos[:, None, None, :], (ROWS, groups, 2, half)).reshape(
        (ROWS, 256)
    )
    sin = tl.broadcast_to(sin[:, None, None, :], (ROWS, groups, 2, half)).reshape(
        (ROWS, 256)
    )
    first = x * cos
    second = tl.where(dim[None, :] < half, -partner, partner) * sin
    if NATIVE:
        first = first.to(DTYPE).to(tl.float32)
        second = second.to(DTYPE).to(tl.float32)
    return tl.where(dim[None, :] < ROTARY, first + second, x)


@triton.jit(do_not_specialize=["TOKENS"])
def _indexer_per_token_sm80(
    Q,
    K,
    W,
    QWeight,
    KWeight,
    KBias,
    Rope,
    Positions,
    QOut,
    KOut,
    WOut,
    TOKENS,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    W_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    ROTARY: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    NATIVE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows: tl.constexpr = BLOCK_T * HEADS
    dim = tl.arange(0, 256)
    r = tl.arange(0, rows)
    token = tl.program_id(0).to(tl.int64) * BLOCK_T + r // HEADS
    head = r % HEADS
    x = tl.load(
        Q + token[:, None] * Q_STRIDE + head[:, None] * 256 + dim[None, :],
        token[:, None] < TOKENS,
        other=0,
    ).to(tl.float32)
    inv = tl.rsqrt(_rms_variance(x, rows) + EPS)
    weight = tl.load(QWeight + dim).to(tl.float32) + 1.0
    x = (x * inv[:, None] * weight[None, :]).to(Q.dtype.element_ty).to(tl.float32)
    position = tl.load(Positions + token, token < TOKENS, other=0).to(tl.int64)
    x = _rope(x, position, Rope, ROPE_STRIDE, ROTARY, rows, NATIVE, Q.dtype.element_ty)
    stored = _indexer_store_value(
        x.to(Q.dtype.element_ty), QOut.dtype.element_ty == tl.float16
    )
    tl.store(
        QOut + (token[:, None] * 8 + head[:, None]) * 256 + dim[None, :],
        stored,
        token[:, None] < TOKENS,
    )
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, 8)
    if HEADS == 4:
        tl.store(
            QOut + (t[:, None, None] * 8 + h[None, :, None]) * 256 + dim[None, None, :],
            0,
            (t[:, None, None] < TOKENS) & (h[None, :, None] >= HEADS),
        )
    w = tl.load(
        W + t[:, None] * W_STRIDE + h[None, :],
        (t[:, None] < TOKENS) & (h[None, :] < HEADS),
        other=0,
    ).to(tl.float32)
    tl.store(WOut + t[:, None] * 8 + h[None, :], w * HEADS**-0.5, t[:, None] < TOKENS)
    x = tl.load(
        K + t[:, None] * K_STRIDE + dim[None, :],
        t[:, None] < TOKENS,
        other=0,
    ).to(tl.float32)
    mean, var = _layer_stats(x, BLOCK_T)
    weight = tl.load(KWeight + dim).to(tl.float32)
    bias = tl.load(KBias + dim).to(tl.float32)
    x = (
        tl.fma(
            weight[None, :],
            (x - mean[:, None]) * tl.rsqrt(var + EPS)[:, None],
            bias[None, :],
        )
        .to(K.dtype.element_ty)
        .to(tl.float32)
    )
    position = tl.load(Positions + t, t < TOKENS, other=0).to(tl.int64)
    x = _rope(
        x, position, Rope, ROPE_STRIDE, ROTARY, BLOCK_T, NATIVE, K.dtype.element_ty
    )
    tl.store(KOut + t[:, None] * 256 + dim[None, :], x, t[:, None] < TOKENS)
