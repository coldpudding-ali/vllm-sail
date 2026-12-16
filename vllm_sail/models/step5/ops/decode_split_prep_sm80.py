# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent 810E split preserving joint D192 reductions, BF16 rounding and CSA."""

import torch
from vllm.models.step5.common.ops.summary_update import summary_layout
from vllm.triton_utils import tl, triton

from vllm_sail.models.step5.ops import soft_fp8


@triton.jit
def _four(x, ROWS: tl.constexpr):
    even, odd = tl.split(x.reshape((ROWS, 16, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _main_variance(x, ROWS: tl.constexpr):
    fragments = x.reshape((ROWS, 4, 16, 4)).permute((0, 2, 1, 3))
    even, odd = tl.split(fragments.reshape((ROWS, 16, 8, 2)))
    e0, e1 = tl.split(even.reshape((ROWS, 16, 4, 2)))
    o0, o1 = tl.split(odd.reshape((ROWS, 16, 4, 2)))
    a0, a4, a8, _ = _four(e0, ROWS)
    a2, a6, a10, _ = _four(e1, ROWS)
    a1, a5, a9, _ = _four(o0, ROWS)
    a3, a7, a11, _ = _four(o1, ROWS)
    values = (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11)
    partial = tl.full((ROWS, 16), 0, tl.float32)
    for i in tl.static_range(12):
        partial = tl.fma(values[i], values[i], partial)
    lane = tl.arange(0, 16)
    for i in tl.static_range(4):
        index = tl.broadcast_to((lane ^ (1 << i))[None, :], (ROWS, 16))
        partial = partial + tl.gather(partial, index, 1)
    return tl.div_rn(tl.sum(tl.where(lane[None, :] == 0, partial, 0), 1), 192.0)


@triton.jit(do_not_specialize=["SLOT_ROWS"])
def _main_sm80(
    QKV,
    QWeight,
    KWeight,
    Rope,
    Positions,
    Slots,
    QOut,
    KOut,
    VOut,
    KCache,
    VCache,
    QH: tl.constexpr,
    KH: tl.constexpr,
    STRIDE: tl.constexpr,
    ROTARY: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    SLOT_ROWS,
    BLOCK_SIZE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_TOKEN: tl.constexpr,
    CACHE_HEAD: tl.constexpr,
    EPS: tl.constexpr,
    BIAS: tl.constexpr,
    ROWS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    dim = tl.arange(0, 256)
    valid = (h[:, None] < QH + 2 * KH) & (dim[None, :] < 192)
    raw = tl.load(
        QKV + token * STRIDE + h[:, None] * 192 + dim[None, :], valid, other=0
    )
    x = raw.to(tl.float32)
    inverse = tl.rsqrt(_main_variance(x, ROWS) + EPS)
    weight_ptr = tl.where(
        h[:, None] < QH, QWeight + dim[None, :], KWeight + dim[None, :]
    )
    weight = (
        tl.load(weight_ptr, (h[:, None] < QH + KH) & (dim[None, :] < 192), other=0).to(
            tl.float32
        )
        + BIAS
    )
    normalized = ((x * inverse[:, None]) * weight).to(QKV.dtype.element_ty)
    normalized = normalized.to(tl.float32)
    half: tl.constexpr = ROTARY // 2
    groups: tl.constexpr = 256 // ROTARY
    partner = tl.flip(normalized.reshape((ROWS, groups, 2, half)), 2)
    partner = partner.reshape((ROWS, 256))
    position = tl.load(Positions + token).to(tl.int64)
    cos = tl.load(Rope + position * ROPE_STRIDE + dim % half).to(tl.float32)
    sin = tl.load(Rope + position * ROPE_STRIDE + half + dim % half).to(tl.float32)
    low = normalized * cos[None, :] - partner * sin[None, :]
    high = tl.fma(partner, sin[None, :], normalized * cos[None, :])
    normalized = tl.where(
        dim[None, :] < ROTARY,
        tl.where(dim[None, :] < half, low, high),
        normalized,
    )
    result = tl.where(h[:, None] < QH + KH, normalized.to(QKV.dtype.element_ty), raw)
    target = tl.where(
        h[:, None] < QH,
        QOut + token * QH * 192 + h[:, None] * 192 + dim[None, :],
        tl.where(
            h[:, None] < QH + KH,
            KOut + token * KH * 192 + (h[:, None] - QH) * 192 + dim[None, :],
            VOut + token * KH * 192 + (h[:, None] - QH - KH) * 192 + dim[None, :],
        ),
    )
    tl.store(target, result, valid)
    slot = tl.load(Slots + token, token < SLOT_ROWS, other=-1).to(tl.int64)
    cache_head = tl.where(h < QH + KH, h - QH, h - QH - KH)
    offset = (
        (slot // BLOCK_SIZE) * CACHE_BLOCK
        + (slot % BLOCK_SIZE) * CACHE_TOKEN
        + cache_head[:, None] * CACHE_HEAD
        + dim[None, :]
    )
    cache_ptr = tl.where(h[:, None] < QH + KH, KCache + offset, VCache + offset)
    tl.store(cache_ptr, result, valid & (h[:, None] >= QH) & (slot >= 0))


def prepare(
    query,
    key,
    weights,
    q_weight,
    k_weight,
    k_bias,
    cos_sin_cache,
    positions,
    eps,
    zero_centered,
    native_rope,
    main_inputs,
    decode_cache,
    decode_ring,
    decode_z,
    decode_slots,
):
    """Admitted TP4 contract; main and slot-first indexer share one stream."""
    qkv, qw, kw, rope, slots, kc, vc, qh, kh, rotary, main_eps, bias, _, _ = main_inputs
    tokens = query.shape[0]
    q = torch.empty(
        (1, tokens, 8, 256),
        device=query.device,
        dtype=torch.float16 if soft_fp8.indexer_fp16() else torch.float8_e4m3fn,
    )
    k = key.new_empty((tokens, 1, 256))
    w = weights.new_empty((1, tokens, 8), dtype=torch.float32)
    main_q = qkv.new_empty((tokens, qh * 192))
    main_k = qkv.new_empty((tokens, kh * 192))
    main_v = qkv.new_empty((tokens, kh * 192))
    _main_sm80[(tokens, qh + 2 * kh)](
        qkv,
        qw,
        kw,
        rope,
        positions,
        slots,
        main_q,
        main_k,
        main_v,
        kc,
        vc,
        qh,
        kh,
        qkv.stride(0),
        rotary,
        rope.stride(0),
        slots.numel(),
        kc.shape[1],
        *kc.stride()[:3],
        main_eps,
        bias,
        1,
        num_warps=1,
        enable_fp_fusion=False,
    )
    soft_fp8._indexer_norm_rope[(9, tokens)](
        query,
        key,
        weights,
        q_weight,
        k_weight,
        k_bias,
        cos_sin_cache,
        positions,
        q if q.dtype == torch.float16 else q.view(torch.uint8),
        k,
        w,
        decode_z,
        decode_slots,
        decode_cache.mean if decode_cache is not None else None,
        decode_ring.rows if decode_ring is not None else None,
        decode_ring.metadata().base if decode_ring is not None else None,
        decode_cache is not None,
        decode_slots.numel() if decode_slots is not None else 0,
        decode_z.stride(0) if decode_z is not None else 0,
        decode_slots.stride(0) if decode_slots is not None else 0,
        decode_ring.capacity if decode_ring is not None else 8,
        *(summary_layout(decode_cache.mean) if decode_cache is not None else (0, 8)),
        query.stride(0),
        key.stride(0),
        weights.stride(0),
        4,
        8,
        1,
        tokens,
        cos_sin_cache.shape[1],
        cos_sin_cache.stride(0),
        eps,
        float(zero_centered),
        native_rope,
        SLOT_FIRST=True,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q.transpose(0, 1), k, w.transpose(0, 1), main_q, main_k, main_v
