# SPDX-License-Identifier: Apache-2.0
"""Integrate PPU W8A8 operators into upstream V4.1 without replacing other quantization paths."""

import sys

import torch
from vllm.models.deepseek_v41.common import ops
from vllm.models.deepseek_v41.common.ops import (
    cache_utils,
    fused_compress_quant_cache,
    indexer_k_store,
)
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v41.config import int8_w8a8_enabled
from vllm_sail.patch.utils import patch

_PREFIX = "vllm.models.deepseek_v41"
REASON = "PPU V4.1 W8A8 uses INT8 DSA and software FP8 main-cache operators."
REMOVE_WHEN = "V4.1 provides quantization-aware PPU operator registration for W8A8."
_q = ops.fused_indexer_q_rope_quant
_k = indexer_k_store.indexer_k_norm_rope_store
_store = fused_compress_quant_cache.rope_quant_insert
_gather = cache_utils.dequantize_and_gather_k_cache


def _uses_int8():
    # These operators have no module receiver; like V4's capability dispatch,
    # read a decision fixed at model construction rather than the runtime config.
    return current_platform.is_ppu() and int8_w8a8_enabled()


@patch(
    _PREFIX + ".common.ops",
    "fused_indexer_q_rope_quant",
    reason=REASON,
    remove_when=REMOVE_WHEN,
)
def fused_indexer_q_rope_quant(
    positions,
    index_q,
    index_q_cos_sin_cache,
    index_weights,
    index_weights_softmax_scale,
    index_weights_head_scale,
    use_fp4=False,
    weights_out_dtype=torch.float32,
    *,
    output_buffers=None,
):
    if not _uses_int8() or use_fp4:
        if output_buffers is not None:
            raise ValueError(
                "output_buffers is supported only on the PPU V4.1 INT8 path"
            )
        return _q(
            positions,
            index_q,
            index_q_cos_sin_cache,
            index_weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            use_fp4=use_fp4,
            weights_out_dtype=weights_out_dtype,
        )
    from vllm_sail.models.deepseek_v41.ops.indexer_tilelang import (
        fused_indexer_q_rope_quant_int8,
    )

    return fused_indexer_q_rope_quant_int8(
        positions,
        index_q,
        index_q_cos_sin_cache,
        index_weights,
        index_weights_softmax_scale,
        index_weights_head_scale,
        use_fp4=use_fp4,
        weights_out_dtype=weights_out_dtype,
        output_buffers=output_buffers,
    )


@patch(
    _PREFIX + ".common.ops.indexer_k_store",
    "indexer_k_norm_rope_store",
    reason=REASON,
    remove_when=REMOVE_WHEN,
)
def indexer_k_norm_rope_store(
    k_pre,
    positions,
    cos_sin_cache,
    rms_norm_weight,
    rms_norm_eps,
    k_cache,
    kv_slot_mapping,
    compress_ratio,
    use_fp4_cache,
):
    implementation = _k
    if _uses_int8() and not use_fp4_cache:
        from vllm_sail.models.deepseek_v41.ops.indexer_tilelang import (
            indexer_k_norm_rope_store_int8,
        )

        implementation = indexer_k_norm_rope_store_int8
    return implementation(
        k_pre,
        positions,
        cos_sin_cache,
        rms_norm_weight,
        rms_norm_eps,
        k_cache,
        kv_slot_mapping,
        compress_ratio,
        use_fp4_cache,
    )


@patch(
    _PREFIX + ".common.ops.fused_compress_quant_cache",
    "rope_quant_insert",
    reason=REASON,
    remove_when=REMOVE_WHEN,
)
def rope_quant_insert(
    latent,
    positions,
    cos_sin_cache,
    kv_cache,
    slot_mapping,
    compress_ratio,
    fp8_scale=None,
):
    implementation = _store
    # PPU MODIFICATION: begin
    # Integer cache encoding is independent of the checkpoint W8A8 switch and must precede the FP writer.
    if current_platform.is_ppu() and getattr(kv_cache, "dtype", None) == torch.int8:
        from vllm_sail.models.deepseek_v41.ops.latent_store import rope_quant_insert_int

        return rope_quant_insert_int(
            latent,
            positions,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            compress_ratio,
            int4=kv_cache.shape[-1] == 288,
        )
    # PPU MODIFICATION: end
    if _uses_int8():
        from vllm_sail.models.deepseek_v41.ops.latent_store import (
            rope_quant_insert as ppu_store,
        )

        implementation = ppu_store
    return implementation(
        latent,
        positions,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        compress_ratio,
        fp8_scale,
    )


@patch(
    _PREFIX + ".common.ops.cache_utils",
    "dequantize_and_gather_k_cache",
    reason=REASON,
    remove_when=REMOVE_WHEN,
)
def dequantize_and_gather_k_cache(
    out,
    k_cache,
    seq_lens,
    gather_lens,
    block_table,
    block_size,
    offset,
    use_fnuz=False,
    max_gather_len=None,
):
    # PPU MODIFICATION: begin
    if current_platform.is_ppu() and k_cache.dtype == torch.int8:
        if use_fnuz:
            raise ValueError("direct INT KV does not support FNUZ decoding")
        from vllm_sail.models.deepseek_v41.ops.cache_gather import register_ops

        register_ops()
        return torch.ops.vllm.ppu_deepseek_v41_int_dequant_gather(
            out,
            k_cache,
            seq_lens,
            gather_lens,
            block_table,
            block_size,
            offset,
        )
    # PPU MODIFICATION: end
    if _uses_int8():
        # The INT8 build only ever *writes* the 584B V4 record on its own; the
        # 528B/288B V4.1 records appear when the fused norm-rope path opts into
        # them (VLLM_SAIL_PPU_KV_MXFP8), and their gather kernels live in the
        # shared software gather, so route by record width instead of refusing.
        record_bytes = k_cache.shape[-1] if k_cache.dim() == 3 else None
        if not use_fnuz and k_cache.dtype == torch.uint8 and record_bytes in (528, 288):
            from vllm_sail.models.deepseek_v41.ops.cache_gather import register_ops

            register_ops()
            operation = (
                torch.ops.vllm.ppu_deepseek_v41_mxfp8_dequant_gather
                if record_bytes == 528
                else torch.ops.vllm.ppu_deepseek_v41_nvfp4_dequant_gather
            )
            return operation(
                out,
                k_cache,
                seq_lens,
                gather_lens,
                block_table,
                block_size,
                offset,
            )
        if use_fnuz or k_cache.dtype != torch.uint8 or record_bytes != 584:
            raise ValueError(
                "PPU V4.1 INT8 gather supports the 584-byte OCP main cache and "
                f"the 528/288-byte V4.1 records, got dtype={k_cache.dtype} "
                f"width={record_bytes} use_fnuz={use_fnuz}"
            )
        return torch.ops.vllm.ppu_deepseek_v4_dequant_gather(
            out,
            k_cache,
            seq_lens,
            gather_lens,
            block_table,
            block_size,
            offset,
        )
    # PPU MODIFICATION: begin
    # Software-decode the packed records only where Triton cannot compile the
    # upstream hardware fp8 bitcast: Zhenwu 810E (capability 8.0). ZW-M890P
    # (8.9) and non-PPU platforms keep the upstream dispatcher, which already
    # selects one kernel per record width.
    # Each width needs its own kernel: the 584B V4 record is planar (whole value
    # plane, then whole scale plane) while the 528B/288B V4.1 records are
    # interleaved (each token's scales follow its own values). Sharing the
    # planar kernel with an interleaved record silently misreads every token.
    # ``max_gather_len`` only sizes the upstream grid, so the fixed-width
    # software grid below does not need it.
    if (
        current_platform.is_ppu()
        and current_platform.is_device_capability((8, 0))
        and not use_fnuz
        and k_cache.dtype == torch.uint8
    ):
        record_bytes = k_cache.shape[-1]
        if record_bytes == 584:
            return torch.ops.vllm.ppu_deepseek_v4_dequant_gather(
                out,
                k_cache,
                seq_lens,
                gather_lens,
                block_table,
                block_size,
                offset,
            )
        if record_bytes in (528, 288):
            from vllm_sail.models.deepseek_v41.ops.cache_gather import register_ops

            register_ops()
            operation = (
                torch.ops.vllm.ppu_deepseek_v41_mxfp8_dequant_gather
                if record_bytes == 528
                else torch.ops.vllm.ppu_deepseek_v41_nvfp4_dequant_gather
            )
            return operation(
                out,
                k_cache,
                seq_lens,
                gather_lens,
                block_table,
                block_size,
                offset,
            )
    # PPU MODIFICATION: end
    return _gather(
        out,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
        use_fnuz=use_fnuz,
        max_gather_len=max_gather_len,
    )


# Rebind only loaded V4.1 consumers; leave shared V4 providers untouched.
_ALIASES = (
    ("fused_indexer_q_rope_quant", _q, fused_indexer_q_rope_quant),
    ("indexer_k_norm_rope_store", _k, indexer_k_norm_rope_store),
    ("rope_quant_insert", _store, rope_quant_insert),
    ("dequantize_and_gather_k_cache", _gather, dequantize_and_gather_k_cache),
)


def _rebind_aliases():
    for module_name, module in tuple(sys.modules.items()):
        # PPU MODIFICATION: begin
        # Rebind aliases captured by SAIL MegaAttention before plugin installation.
        is_v41_consumer = (
            module_name == _PREFIX
            or module_name.startswith(_PREFIX + ".")
            or module_name == "vllm_sail.models.deepseek_v41.flash_mla_mega_attn"
        )
        # PPU MODIFICATION: end
        if is_v41_consumer:
            for name, original, replacement in _ALIASES:
                if getattr(module, name, None) is original:
                    patch(module_name, name, reason=REASON, remove_when=REMOVE_WHEN)(
                        replacement
                    )


_rebind_aliases()
