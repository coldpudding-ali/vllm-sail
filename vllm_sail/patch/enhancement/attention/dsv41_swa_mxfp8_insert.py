# SPDX-License-Identifier: Apache-2.0
"""Publish the SWA KV half of the fused norm-rope insert as a 528B record.

``DeepseekV4Attention._fused_qnorm_rope_kv_insert`` hands both halves of the
V4.1 step to one op, ``fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert``. On
PPU that op writes the 584B V4 record even with ``kv_mxfp8=True`` (measured
``worst_err=1.8e37`` against the reference record), while the FlashMLA PR#54
fused norm-rope kernels read only the 528B V4.1 MXFP8 record that
``VLLM_SAIL_PPU_KV_MXFP8`` allocates. The Q half (GPT-J RoPE plus the
chunk-interleaved zero pad to ``padded_heads`` -- and nothing at all once the
shard is already that wide) owns a layout Python cannot reproduce, so it stays
in the op; the KV half is published by the Triton MXFP8 writer in
``vllm_sail/models/deepseek_v41/ops/latent_store.py``, which emits the same
GPT-J RoPE followed by per-32 quantisation with interleaved UE8M0 scales.

The patch is a no-op unless a 528B SWA cache is live, so 584B/bf16 deployments
are untouched.
"""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from vllm_sail.models.deepseek_v41.ops.latent_store import write_swa_kv
from vllm_sail.patch.utils import PATCH_MARKER, patch

_MODULE = "vllm.models.deepseek_v41.attention"
_TARGET = f"{_MODULE}.DeepseekV4Attention._fused_qnorm_rope_kv_insert"

# vLLM's dictConfig only configures the "vllm" subtree; a "vllm_sail.*" logger
# has no handler and drops INFO records, so promote this module the same way
# the fused norm-rope model file does, keeping the ledger line visible.
logger = init_logger(f"vllm.ppu.{__name__}")

#: A V4 page is exactly ``block_size`` 584B records, so a single page absorbs
#: every write of the redirect below for any block size.
_SCRATCH_BLOCKS = 1
_scratch: dict[tuple[torch.device, int], torch.Tensor] = {}
_logged = False


def _scratch_page(device: torch.device, block_size: int) -> torch.Tensor:
    """The throwaway 584B page the fused op's KV half is redirected into."""
    key = (device, block_size)
    page = _scratch.get(key)
    if page is None:
        page = torch.zeros(
            (_SCRATCH_BLOCKS, block_size, 584), dtype=torch.uint8, device=device
        )
        _scratch[key] = page
    return page


@patch(
    _MODULE,
    "DeepseekV4Attention._fused_qnorm_rope_kv_insert",
    reason=(
        "The PPU build of fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert "
        "writes the 584B V4 record even with kv_mxfp8=True, corrupting the "
        "528B V4.1 MXFP8 SWA cache the fused norm-rope backend reads; the KV "
        "half is published by the Triton MXFP8 writer instead."
    ),
    remove_when=(
        "the PPU build of the fused insert honours kv_mxfp8=True and writes "
        "the 528B record (verify against vllm_sail's Triton writer)."
    ),
)
def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
    """Q half from the fused op, KV half from the Triton MXFP8 writer.

    When the Q pad is needed the op still runs, with its KV half aimed at a
    throwaway 584B page whose slots are all remapped inside that page; the
    real record then comes from :func:`write_swa_kv`. When the
    shard is already ``padded_heads`` wide and the attention kernel owns Q,
    the op is skipped entirely. Both launches are CUDA-graph safe (no
    host/device syncs, no allocation once the throwaway page exists).
    """
    original = getattr(_fused_qnorm_rope_kv_insert, PATCH_MARKER)[_TARGET]
    cache_layer = getattr(self, "swa_cache_layer", None)
    kv_cache = None if cache_layer is None else cache_layer.kv_cache
    if (
        not getattr(self, "kv_mxfp8", False)
        or not isinstance(attn_metadata, dict)
        or kv_cache is None
        or kv_cache.dtype not in (torch.uint8, torch.int8)
        or kv_cache.dim() != 3
        or kv_cache.shape[-1] != 528
    ):
        return original(self, q, kv, positions, attn_metadata)

    # PPU MODIFICATION: begin
    # Floating-point PCP retains the upstream flow; integer records require gathered KV and write-side metadata.
    swa_metadata = attn_metadata[cache_layer.prefix]
    if swa_metadata.pcp_partitioned and kv_cache.dtype != torch.int8:
        return original(self, q, kv, positions, attn_metadata)

    block_size = swa_metadata.block_size
    slot_mapping = swa_metadata.slot_mapping
    cos_sin_cache = self.rotary_emb.cos_sin_cache
    cache_kv, cache_positions, cache_slots = kv, positions, slot_mapping
    if swa_metadata.pcp_partitioned:
        from vllm.distributed import get_pcp_group

        assert swa_metadata.cache_slot_mapping is not None
        assert swa_metadata.cache_positions is not None
        cache_kv = get_pcp_group().all_gather(kv.contiguous(), dim=0)
        cache_positions = swa_metadata.cache_positions
        cache_slots = swa_metadata.cache_slot_mapping
        # Match upstream PCP: the legacy fused op processes only local Q and no longer publishes local KV.
        slot_mapping = slot_mapping[:0]
    # PPU MODIFICATION: end

    # -- Q half ------------------------------------------------------------
    # Same pad decision as upstream: the op's only remaining Q work once the
    # shard is already padded_heads wide (and the attention kernel norms and
    # rotates Q itself) is nothing at all.
    pad_to = (
        0
        if self.accepts_unnormed_unroped_query
        and self.n_local_heads == self.padded_heads
        else self.padded_heads
    )
    q_out = q
    if pad_to:
        scratch = _scratch_page(kv_cache.device, block_size)
        # Every slot stays inside the throwaway page, so the 584B write the op
        # performs is harmless while the Q half is produced as usual.
        dead_slots = torch.remainder(slot_mapping, block_size)
        q_out = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            scratch.view(_SCRATCH_BLOCKS, -1),
            dead_slots,
            positions,
            cos_sin_cache,
            pad_to,
            self.eps,
            block_size,
            False,  # apply_q_norm: qr is normed before wq_b
            False,  # kv_mxfp8=False: a V4 record, contained in the scratch page
            not self.accepts_unnormed_unroped_query,  # apply_q_rope
            self.accepts_unnormed_unroped_query,  # is_q_interleaved
        )

    # -- KV half -----------------------------------------------------------
    # PPU MODIFICATION: begin
    rows = write_swa_kv(cache_kv, kv_cache, cache_slots, cache_positions, cos_sin_cache)
    # PPU MODIFICATION: end

    global _logged
    if not _logged:
        logger.info(
            "[vllm_sail] 528B SWA record written by Triton "
            "(kv_mxfp8=%s pad_to=%d rows=%d block=%d dtype=%s)",
            self.kv_mxfp8,
            pad_to,
            rows,
            block_size,
            kv_cache.dtype,
        )
        _logged = True

    return q_out
