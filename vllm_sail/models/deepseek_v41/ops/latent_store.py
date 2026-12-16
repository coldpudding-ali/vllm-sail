# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish the 810E V4.1 main latent into a mixed-format FP8 cache.

Based on vLLM db9527a46873454610df6dbedf79a36d6bf1a7f6:
models/deepseek_v41/common/ops/fused_compress_quant_cache.py.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_sail.models.deepseek_v4.ops.cache import _decode_e4m3fn, _encode_e4m3fn


@triton.jit
def _rope_quant_insert_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)
    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
    values = page + (slot % CACHE_BLOCK) * 576
    scales = page + CACHE_BLOCK * 576 + (slot % CACHE_BLOCK) * 8

    quant = tl.reshape(normed, (8, 64))
    amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
    exponent = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
    scaled = quant * tl.reshape(tl.exp2(-exponent), (8, 1))
    packed = tl.reshape(_encode_e4m3fn(tl.clamp(scaled, -448.0, 448.0)), (512,))
    tl.store(values + d, packed, d < 448)
    s = tl.arange(0, 8)
    max_encoded: tl.constexpr = 254.0 if SANITIZE_CACHE_NANS else 255.0
    encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), max_encoded)
    tl.store(scales + s, encoded.to(tl.uint8), s < 7)
    tl.store(scales + 7, tl.full((), 0, tl.uint8))

    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rotated = tl.interleave(even * c - odd * s, odd * c + even * s)
    if SANITIZE_CACHE_NANS:
        rotated = tl.where(rotated == rotated, rotated, 0.0)
    rope_dst = (values + 448).to(tl.pointer_type(tl.bfloat16))
    tl.store(rope_dst + d - 448, rotated.to(tl.bfloat16), d >= 448)


@triton.jit
def _rope_quant_insert_mxfp8_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """528B V4.1 record: RoPE first, then MXFP8-quantize all 512 dims.

    Unlike the V4 record, the RoPE dims live inside the quantized 512 dims, so
    the rotation has to happen before the per-32 scales are picked. Upstream's
    ``_rope_quant_insert_mxfp8_kernel`` is identical in math but casts with
    ``tl.float8e4nv``, which PPU Triton rejects ("type fp8e4nv not supported in
    this architecture"); the software ``_encode_e4m3fn`` encoder replaces it.
    """
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)

    # NoPE pairs load (cos, sin) = (1, 0), so the rotation is the identity there.
    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rotated = tl.interleave(even * c - odd * s, odd * c + even * s)

    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
    values = page + (slot % CACHE_BLOCK) * 528
    scales = values + 512

    quant = tl.reshape(rotated, (16, 32))
    amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
    exponent = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
    scaled = quant * tl.reshape(tl.exp2(-exponent), (16, 1))
    packed = tl.reshape(_encode_e4m3fn(tl.clamp(scaled, -448.0, 448.0)), (512,))
    tl.store(values + d, packed)
    encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0)
    tl.store(scales + tl.arange(0, 16), encoded.to(tl.uint8))


def rope_quant_insert(
    latent,
    positions,
    cos_sin_cache,
    kv_cache,
    slot_mapping,
    compress_ratio,
    fp8_scale=None,
):
    """Publish BF16 latent after the main compressor RMSNorm.

    The record width of ``kv_cache`` selects the writer: 584B (V4, planar
    scales) keeps the PPU port of upstream's ``_rope_quant_insert_kernel``,
    while 528B (V4.1 MXFP8, interleaved per-32 scales) is written by the
    RoPE-first, software-encoded kernel above -- upstream's own 528B kernel
    cannot compile on SM80 because it references ``tl.float8e4nv``.
    """
    if kv_cache.dtype == torch.int8:
        return rope_quant_insert_int(
            latent,
            positions,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            compress_ratio,
            int4=kv_cache.shape[-1] == 288,
        )
    if compress_ratio not in (1, 2):
        raise ValueError("V4.1 compress_ratio must be 1 or 2")
    if latent.ndim != 2 or latent.shape[1] != 512:
        raise ValueError("latent must have shape [tokens, 512]")
    if latent.dtype != torch.bfloat16 or not latent.is_contiguous():
        raise ValueError("latent must be contiguous BF16")
    record_bytes = kv_cache.shape[-1] if kv_cache.ndim == 3 else None
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 3
        or record_bytes not in (528, 584)
    ):
        raise ValueError(
            "The Zhenwu-810E main cache requires a 528- or 584-byte uint8 layout"
        )
    if kv_cache.stride(1) != record_bytes or kv_cache.stride(2) != 1:
        raise ValueError("Cache pages must be internally contiguous")
    if kv_cache.stride(0) < kv_cache.shape[1] * record_bytes or kv_cache.stride(0) % 2:
        raise ValueError("Invalid cache page stride or alignment")
    if positions.dtype != torch.int64 or slot_mapping.dtype != torch.int64:
        raise ValueError("positions and slot_mapping must be INT64")
    if not positions.is_contiguous() or not slot_mapping.is_contiguous():
        raise ValueError("positions and slot_mapping must be contiguous")
    n = slot_mapping.numel()
    if n > min(latent.shape[0], positions.numel()):
        raise ValueError("slot_mapping exceeds the valid input length")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            "cos_sin_cache must have shape [positions, 64] with a contiguous last dimension"
        )
    tensors = (latent, positions, cos_sin_cache, kv_cache, slot_mapping)
    if any(not t.is_cuda or t.device != latent.device for t in tensors):
        raise ValueError("All inputs must be on the same device")
    if n:
        if record_bytes == 528:
            _rope_quant_insert_mxfp8_kernel[(n,)](
                latent,
                positions,
                cos_sin_cache,
                kv_cache,
                slot_mapping,
                COS_STRIDE=cos_sin_cache.stride(0),
                CACHE_STRIDE=kv_cache.stride(0),
                CACHE_BLOCK=kv_cache.shape[1],
                COMPRESS_RATIO=compress_ratio,
                num_warps=4,
            )
            return
        _rope_quant_insert_kernel[(n,)](
            latent,
            positions,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            COS_STRIDE=cos_sin_cache.stride(0),
            CACHE_STRIDE=kv_cache.stride(0),
            CACHE_BLOCK=kv_cache.shape[1],
            COMPRESS_RATIO=compress_ratio,
            SANITIZE_CACHE_NANS=False,
            num_warps=4,
        )


def rope_quant_insert_mxfp8(
    latent,
    positions,
    cos_sin_cache,
    kv_cache,
    slot_mapping,
    compress_ratio,
):
    """Publish a latent into the 528B V4.1 MXFP8 record only.

    The fused norm-rope attention path reads that record exclusively, and its
    SWA-half publisher (``patch/enhancement/attention/dsv41_swa_mxfp8_insert``)
    must not fall back to the 584B V4 layout, hence the explicit width gate.
    """
    if kv_cache.ndim != 3 or kv_cache.shape[-1] != 528:
        raise ValueError(
            "rope_quant_insert_mxfp8 requires the 528-byte V4.1 record, got "
            f"{tuple(kv_cache.shape)}"
        )
    return rope_quant_insert(
        latent,
        positions,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        compress_ratio,
    )


def write_swa_kv(kv, kv_cache, slot_mapping, positions, cos_sin_cache) -> int:
    """Prepare and write 528B SWA records; return the bounded rows for logging.

    INT8 bindings use the integer writer; other bindings retain MXFP8
    validation and encoding. PCP callers gather KV and order metadata.
    Only slots are sliced here, preserving negative padding. Positions,
    cache bindings and Q are unchanged; row counts never read device data.
    """
    latent = kv if kv.dtype == torch.bfloat16 else kv.to(torch.bfloat16)
    if not latent.is_contiguous():
        latent = latent.contiguous()
    slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
    rows = min(slots.numel(), latent.shape[0], positions.numel())
    writer = (
        rope_quant_insert_int
        if kv_cache.dtype == torch.int8
        else rope_quant_insert_mxfp8
    )
    writer(latent, positions, cos_sin_cache, kv_cache, slots[:rows], 1)
    return rows


def int_kv_cache_view(cache, record_bytes):
    """Declare integer encoding without copying; allow inter-page padding and reject unsafe address ranges."""
    if cache.ndim == 4 and cache.shape[1] == 1:
        cache = cache.squeeze(1)
    if (
        cache.ndim != 3
        or record_bytes not in (528, 288)
        or cache.dtype not in (torch.uint8, torch.int8)
        or cache.shape[-1] != record_bytes
        or min(cache.shape[:2]) <= 0
        or cache.stride(2) != 1
        or cache.stride(1) != record_bytes
        or cache.stride(0) < cache.shape[1] * record_bytes
        or cache.stride(0) % 16
        or cache.data_ptr() % 16
        or cache.shape[0] * cache.shape[1] > 2**31 - 1
        or cache.stride(0) > 2**31 - 1
    ):
        raise ValueError(
            "direct INT KV binding requires aligned, page-contiguous 528/288B records"
        )
    end = (
        (cache.shape[0] - 1) * cache.stride(0)
        + cache.shape[1] * record_bytes
        + cache.storage_offset()
    )
    if end > cache.untyped_storage().nbytes():
        raise ValueError("direct INT KV view exceeds the underlying storage")
    return cache.view(torch.int8) if cache.dtype == torch.uint8 else cache


@triton.jit
def _round_int_rne(x):
    """Round finite, saturated integer quantization values to nearest-even."""
    lower = tl.floor(x)
    fraction = x - lower
    increment = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    return lower + increment.to(tl.float32)


@triton.jit
def _rope_quant_insert_int_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    slots,
    COS_STRIDE: tl.constexpr,
    COS_ROWS: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    INT4: tl.constexpr,
):
    """Integer writer: quantize only new KV and apply RoPE once at insertion."""
    t = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + t)
    position = tl.load(positions + t)
    if slot < 0 or slot >= CACHE_PAGES * CACHE_BLOCK:
        return
    rope_position = position // COMPRESS_RATIO * COMPRESS_RATIO
    if position < 0 or rope_position >= COS_ROWS:
        return
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    x = tl.load(latent + t * 512 + d).to(tl.float32)
    even, odd = tl.split(tl.reshape(x, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + rope_position * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    values = tl.interleave(even * c - odd * s, odd * c + even * s)
    record_bytes: tl.constexpr = 288 if INT4 else 528
    output = cache.to(tl.pointer_type(tl.uint8))
    output += (slot // CACHE_BLOCK) * CACHE_STRIDE + (slot % CACHE_BLOCK) * record_bytes
    if INT4:
        tiles = tl.reshape(values, (32, 16))
        amax = tl.maximum(tl.max(tl.abs(tiles), 1), 1e-4)
        wanted = tl.clamp(tl.div_rn(amax, 7.0), 1.0 / 512.0, 448.0)
        encoded = _encode_e4m3fn(wanted)
        decoded = _decode_e4m3fn(encoded)
        encoded = (encoded.to(tl.int32) + (decoded < wanted).to(tl.int32)).to(tl.uint8)
        scale = _decode_e4m3fn(encoded)
        quant = _round_int_rne(tl.clamp(tl.div_rn(tiles, scale[:, None]), -7.0, 7.0))
        even, odd = tl.split(tl.reshape(quant.to(tl.int32), (256, 2)))
        packed = ((even & 15) | ((odd & 15) << 4)).to(tl.uint8)
        tl.store(output + tl.arange(0, 256), packed)
        tl.store(output + 256 + tl.arange(0, 32), encoded)
    else:
        tiles = tl.reshape(values, (16, 32))
        amax = tl.maximum(tl.max(tl.abs(tiles), 1), 1e-4)
        exponent = tl.clamp(tl.ceil(tl.log2(amax / 127.0)), -126.0, 127.0)
        quant = _round_int_rne(
            tl.clamp(tiles * tl.exp2(-exponent[:, None]), -127.0, 127.0)
        )
        tl.store(
            output + d, tl.reshape(quant, (512,)).to(tl.int8).to(tl.uint8, bitcast=True)
        )
        tl.store(output + 512 + tl.arange(0, 16), (exponent + 127.0).to(tl.uint8))


def rope_quant_insert_int(
    latent,
    positions,
    cos_sin_cache,
    kv_cache,
    slot_mapping,
    compress_ratio,
    *,
    int4=False,
):
    """Write BF16 latent directly into paged INT8/528B or INT4/288B caches.

    Explicit INT8 bindings select this writer; legacy uint8/FP paths are unchanged. Inputs must be finite,
    and valid slots must be unique per call. Negative/OOB slots, invalid positions and non-compression boundaries are skipped.
    INT4 is lossy; never pass this cache to MXFP8/NVFP4 readers. The dtype must explicitly be INT8;
    scale and nibble bytes retain their raw bit patterns rather than undergoing numeric casts.
    """
    if type(int4) is not bool or compress_ratio not in (1, 2):
        raise ValueError("integer writer requires bool int4 and compress_ratio 1/2")
    record_bytes = 288 if int4 else 528
    if (
        latent.ndim != 2
        or latent.shape[1] != 512
        or latent.dtype != torch.bfloat16
        or not latent.is_contiguous()
    ):
        raise ValueError("integer writer latent must be contiguous BF16 [tokens,512]")
    if (
        kv_cache.ndim != 3
        or kv_cache.dtype != torch.int8
        or kv_cache.shape[-1] != record_bytes
        or min(kv_cache.shape[:2]) <= 0
        or kv_cache.stride(1) != record_bytes
        or kv_cache.stride(2) != 1
        or kv_cache.stride(0) < kv_cache.shape[1] * record_bytes
        or kv_cache.stride(0) % 16
        or kv_cache.data_ptr() % 16
    ):
        raise ValueError(
            "integer writer requires an explicit INT8 aligned paged record layout"
        )
    for tensor in (positions, slot_mapping):
        if (
            tensor.ndim != 1
            or tensor.dtype != torch.int64
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "integer writer positions/slots must be contiguous INT64 vectors"
            )
    if slot_mapping.numel() > min(latent.shape[0], positions.numel()):
        raise ValueError("integer writer slots exceed input length")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.shape[0] <= 0
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError("integer writer cos_sin must be FP32 [positions,64]")
    tensors = (latent, positions, cos_sin_cache, kv_cache, slot_mapping)
    if any(not t.is_cuda or t.device != latent.device for t in tensors):
        raise ValueError("integer writer inputs must be on the same device")
    if slot_mapping.numel():
        _rope_quant_insert_int_kernel[(slot_mapping.numel(),)](
            latent,
            positions,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            COS_STRIDE=cos_sin_cache.stride(0),
            COS_ROWS=cos_sin_cache.shape[0],
            CACHE_STRIDE=kv_cache.stride(0),
            CACHE_BLOCK=kv_cache.shape[1],
            CACHE_PAGES=kv_cache.shape[0],
            COMPRESS_RATIO=compress_ratio,
            INT4=int4,
            num_warps=4,
            enable_fp_fusion=False,
        )


@triton.jit
def _mask_int_kv_packed_indices_kernel(
    main,
    main_lengths,
    extra,
    extra_lengths,
    out_main,
    out_extra,
    MAIN_STRIDE: tl.constexpr,
    EXTRA_STRIDE: tl.constexpr,
    MAIN_TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    MAIN_ROWS: tl.constexpr,
    EXTRA_ROWS: tl.constexpr,
):
    """Fold valid lengths and out-of-range indices without gathering, copying or transcoding KV."""
    q = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 0:
        main_k = tl.arange(0, 128)
        main_length = MAIN_TOPK
        if main_lengths is not None:
            main_length = tl.load(main_lengths + q)
        main_index = tl.load(
            main + q * MAIN_STRIDE + main_k, main_k < MAIN_TOPK, other=-1
        )
        main_valid = (
            (main_k < main_length) & (main_index >= 0) & (main_index < MAIN_ROWS)
        )
        tl.store(out_main + q * 128 + main_k, tl.where(main_valid, main_index, -1))
    else:
        extra_k = tl.arange(0, 512)
        extra_length = EXTRA_TOPK
        if extra_lengths is not None:
            extra_length = tl.load(extra_lengths + q)
        extra_index = tl.load(
            extra + q * EXTRA_STRIDE + extra_k, extra_k < EXTRA_TOPK, other=-1
        )
        extra_valid = (
            (extra_k < extra_length) & (extra_index >= 0) & (extra_index < EXTRA_ROWS)
        )
        tl.store(out_extra + q * 512 + extra_k, tl.where(extra_valid, extra_index, -1))


def mask_int_kv_packed_indices(
    main, main_lengths, extra, extra_lengths, *, main_rows, extra_rows, out
):
    """Adapt metadata for direct paged INT KV without reordering physical indices or truncating topk."""
    if main.ndim != 2:
        raise ValueError("integer indices must be two-dimensional")
    queries = main.shape[0]
    if not 1 <= queries <= 65535:
        raise ValueError("integer packed query count must be within [1, 65535]")
    if len(out) != 2:
        raise ValueError("integer index out must contain two buffers")
    for ids, lengths, dest, capacity, rows in (
        (main, main_lengths, out[0], 128, main_rows),
        (extra, extra_lengths, out[1], 512, extra_rows),
    ):
        if type(rows) is not int or not 0 < rows <= 2**31 - 1:
            raise ValueError("integer cache row count exceeds the INT32 index range")
        if (
            ids.ndim != 2
            or ids.shape[0] != queries
            or not 0 < ids.shape[1] <= capacity
            or ids.dtype != torch.int32
            or ids.stride(1) != 1
        ):
            raise ValueError(
                "integer indices must be INT32; topk truncation is forbidden"
            )
        if (
            tuple(dest.shape) != (queries, capacity)
            or dest.dtype != torch.int32
            or not dest.is_contiguous()
        ):
            raise ValueError("integer index destination layout mismatch")
        tensors = (ids, dest)
        if lengths is not None:
            if (
                tuple(lengths.shape) != (queries,)
                or lengths.dtype != torch.int32
                or not lengths.is_contiguous()
            ):
                raise ValueError(
                    "integer index lengths must be contiguous INT32 [query]"
                )
            tensors += (lengths,)
        if any(not t.is_cuda or t.device != main.device for t in tensors):
            raise ValueError(
                "integer index inputs and outputs must be on the same device"
            )
    _mask_int_kv_packed_indices_kernel[(queries, 2)](
        main,
        main_lengths,
        extra,
        extra_lengths,
        out[0],
        out[1],
        MAIN_STRIDE=main.stride(0),
        EXTRA_STRIDE=extra.stride(0),
        MAIN_TOPK=main.shape[1],
        EXTRA_TOPK=extra.shape[1],
        MAIN_ROWS=main_rows,
        EXTRA_ROWS=extra_rows,
        num_warps=4,
    )


@triton.jit
def _mask_int_kv_indices_kernel(
    ids,
    lengths,
    out,
    STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = TOPK
    if lengths is not None:
        length = tl.load(lengths + q)
    index = tl.load(ids + q * STRIDE + k, k < TOPK, other=-1)
    valid = (k < length) & (index >= 0) & (index < ROWS)
    tl.store(out + q * TOPK + k, tl.where(valid, index, -1), k < TOPK)


def mask_int_kv_indices(ids, lengths, rows):
    """Sanitize generic/SWA-only indices without changing width, truncating or accessing KV."""
    if (
        ids.ndim != 2
        or ids.dtype != torch.int32
        or ids.stride(1) != 1
        or ids.shape[1] <= 0
        or not 0 < rows <= 2**31 - 1
    ):
        raise ValueError(
            "direct INT KV requires 2D INT32 indices and a valid address range"
        )
    if lengths is not None and (
        lengths.shape != (ids.shape[0],)
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or lengths.device != ids.device
    ):
        raise ValueError(
            "direct INT KV lengths must be contiguous INT32 vectors on the same device"
        )
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    if ids.shape[0]:
        _mask_int_kv_indices_kernel[(ids.shape[0], triton.cdiv(ids.shape[1], 256))](
            ids,
            lengths,
            out,
            STRIDE=ids.stride(0),
            TOPK=ids.shape[1],
            ROWS=rows,
            BLOCK=256,
            num_warps=4,
        )
    return out


@triton.jit
def _packed_int8_to_row_scale_kernel(
    data,
    sf,
    out_data,
    out_sf,
    DATA_T: tl.constexpr,
    DATA_G: tl.constexpr,
    DATA_D: tl.constexpr,
    SF_T: tl.constexpr,
    SF_G: tl.constexpr,
    SF_W: tl.constexpr,
    OUT_T: tl.constexpr,
    OUT_G: tl.constexpr,
    OUT_D: tl.constexpr,
    OUT_SF_T: tl.constexpr,
    OUT_SF_G: tl.constexpr,
):
    """Write the step buffer directly: INT8/per32 UE8M0 -> INT8/FP32 row scales."""
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 4096)
    word = tl.load(sf + token * SF_T + group * SF_G + (d // 128) * SF_W).to(tl.uint32)
    byte = (word >> (((d // 32) % 4) * 8)) & 255
    q = tl.load(data + token * DATA_T + group * DATA_G + d * DATA_D).to(tl.float32)
    x = q * tl.exp2(byte.to(tl.float32) - 127.0)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1e-4) / 127.0
    result = _round_int_rne(tl.clamp(x / scale, -127.0, 127.0)).to(tl.int8)
    tl.store(out_data + token * OUT_T + group * OUT_G + d * OUT_D, result)
    tl.store(out_sf + token * OUT_SF_T + group * OUT_SF_G, scale)


def store_packed_int8_output(data, scale, out_data, out_scale):
    """Decode UE8M0 using actual strides and requantize integers without BF16 intermediates."""
    if data.ndim != 3 or data.shape[-1] != 4096 or data.dtype != torch.int8:
        raise ValueError("packed INT8 output must be INT8 [T,G,4096]")
    tokens, groups, _ = data.shape
    if tuple(scale.shape) != (tokens, groups, 32) or scale.dtype != torch.int32:
        raise ValueError("packed output scale must be INT32 [T,G,32]")
    if (
        out_data.shape != data.shape
        or out_data.dtype != torch.int8
        or tuple(out_scale.shape) != (tokens, groups, 1)
        or out_scale.dtype != torch.float32
    ):
        raise ValueError("INT8 wo_a step buffers require INT8 data and FP32 row scales")
    if any(
        t.device != data.device or not t.is_cuda
        for t in (data, scale, out_data, out_scale)
    ):
        raise ValueError(
            "packed output and destination buffers must be on the same device"
        )
    if tokens and groups:
        _packed_int8_to_row_scale_kernel[(tokens, groups)](
            data,
            scale,
            out_data,
            out_scale,
            DATA_T=data.stride(0),
            DATA_G=data.stride(1),
            DATA_D=data.stride(2),
            SF_T=scale.stride(0),
            SF_G=scale.stride(1),
            SF_W=scale.stride(2),
            OUT_T=out_data.stride(0),
            OUT_G=out_data.stride(1),
            OUT_D=out_data.stride(2),
            OUT_SF_T=out_scale.stride(0),
            OUT_SF_G=out_scale.stride(1),
            num_warps=4,
        )
