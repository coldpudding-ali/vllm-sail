# SPDX-License-Identifier: Apache-2.0
"""Publish the draft / KV-producer writes as 528B V4.1 MXFP8 records.

``fused_deepseek_v4_kv_rope_insert`` is the KV-only sibling of the fused
norm-rope insert. On PPU it writes the 584B V4 record even when ``kv_mxfp8`` is
true, so against a 528B MXFP8 cache each write overruns its record by 56 bytes
and shreds the next one. Two callers reach it:

* ``DeepseekV4Attention.forward_kv`` -- the KV-producer (DSA) role;
* ``vllm.models.deepseek_v41.nvidia.dspark._insert_context_kv`` -- the DSpark
  draft model, which stores the context KV of every draft layer up front.

The second one is live as soon as DSpark speculative decoding runs, and the
draft cache is the 528B one: the drafter then attends over shredded records and
the acceptance rate collapses (measured ``Acceptance length: 1.03`` with 3.1%
position-0 acceptance for 5 draft tokens). Both callers are redirected to the
Triton MXFP8 writer in ``vllm_sail.models.deepseek_v41.ops.latent_store``.

The patch is a no-op unless a 528B uint8 SWA cache is live, so 584B/bf16 and
non-speculative deployments are untouched.
"""

from __future__ import annotations

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

from vllm_sail.models.deepseek_v41.ops.latent_store import write_swa_kv
from vllm_sail.patch.utils import PATCH_MARKER, patch

_ATTENTION_MODULE = "vllm.models.deepseek_v41.attention"
_DSPARK_MODULE = "vllm.models.deepseek_v41.nvidia.dspark"

# vLLM's dictConfig only configures the "vllm" subtree; promote this module so
# the ledger line is not dropped.
logger = init_logger(f"vllm.ppu.{__name__}")

_logged = False


def _mxfp8_swa_cache(attn) -> torch.Tensor | None:
    """The 528B uint8 SWA cache of ``attn``, or None when this is not that case."""
    if not getattr(attn, "kv_mxfp8", False):
        return None
    cache_layer = getattr(attn, "swa_cache_layer", None)
    cache = None if cache_layer is None else cache_layer.kv_cache
    if (
        cache is None
        or cache.dtype not in (torch.uint8, torch.int8)
        or cache.dim() != 3
        or cache.shape[-1] != 528
    ):
        return None
    return cache


def _write_swa_kv(
    kv: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    where: str,
) -> None:
    """Delegate 528B SWA writes to the ops helper while preserving caller-side logging."""
    rows = write_swa_kv(kv, cache, slot_mapping, positions, cos_sin_cache)

    global _logged
    if not _logged:
        logger.info(
            "[vllm_sail] 528B record written by Triton for %s (rows=%d block=%d dtype=%s)",
            where,
            rows,
            cache.shape[1],
            cache.dtype,
        )
        _logged = True


_DSPARK_TARGET = f"{_DSPARK_MODULE}._insert_context_kv"


@patch(
    _DSPARK_MODULE,
    "_insert_context_kv",
    reason=(
        "The PPU build of fused_deepseek_v4_kv_rope_insert writes the 584B V4 "
        "record even with kv_mxfp8=True, so the DSpark drafter's 528B context "
        "KV is shredded and its acceptance rate collapses to ~3% per position."
    ),
    remove_when=(
        "the PPU build of fused_deepseek_v4_kv_rope_insert honours kv_mxfp8=True "
        "and writes the 528B record (verify against vllm_sail's Triton writer)."
    ),
)
def _insert_context_kv(attn, kv, positions, slot_mapping):
    original = getattr(_insert_context_kv, PATCH_MARKER)[_DSPARK_TARGET]
    cache = _mxfp8_swa_cache(attn)
    if cache is None:
        return original(attn, kv, positions, slot_mapping)
    _write_swa_kv(
        kv,
        cache,
        slot_mapping,
        positions,
        attn.rotary_emb.cos_sin_cache,
        "dspark context",
    )


_FORWARD_KV_TARGET = f"{_ATTENTION_MODULE}.DeepseekV4Attention.forward_kv"


@patch(
    _ATTENTION_MODULE,
    "DeepseekV4Attention.forward_kv",
    reason=(
        "Same 584B write as the DSpark draft's context insert, reached through "
        "the KV-producer role instead."
    ),
    remove_when=(
        "the PPU build of fused_deepseek_v4_kv_rope_insert honours kv_mxfp8=True "
        "and writes the 528B record."
    ),
)
def _forward_kv(self, positions, hidden_states):
    """Upstream body with the SWA write redirected to the 528B writer."""
    original = getattr(_forward_kv, PATCH_MARKER)[_FORWARD_KV_TARGET]
    cache = _mxfp8_swa_cache(self)
    # PPU MODIFICATION: begin
    # Floating-point PCP retains the upstream flow; gather integer SWA and compressed KV in upstream order.
    if cache is None:
        return original(self, positions, hidden_states)
    # PPU MODIFICATION: end

    attn_metadata = get_forward_context().attn_metadata
    cache_layer = self.swa_cache_layer
    # PPU MODIFICATION: begin
    pcp_partitioned = (
        isinstance(attn_metadata, dict)
        and attn_metadata[cache_layer.prefix].pcp_partitioned
    )
    if pcp_partitioned and cache.dtype != torch.int8:
        return original(self, positions, hidden_states)
    # PPU MODIFICATION: end
    qr_kv, kv_score, _ = self._run_parallel_input_projections(hidden_states)
    _, _, kv = self._split_qkv_and_norm(qr_kv)
    cache_positions = positions
    if isinstance(attn_metadata, dict):
        swa_metadata = attn_metadata[cache_layer.prefix]
        cache_kv, slot_mapping = kv, swa_metadata.slot_mapping
        # PPU MODIFICATION: begin
        if pcp_partitioned:
            from vllm.distributed import get_pcp_group

            assert swa_metadata.cache_slot_mapping is not None
            assert swa_metadata.cache_positions is not None
            cache_kv = get_pcp_group().all_gather(kv.contiguous(), dim=0)
            slot_mapping = swa_metadata.cache_slot_mapping
            cache_positions = swa_metadata.cache_positions
        _write_swa_kv(
            cache_kv,
            cache,
            slot_mapping,
            cache_positions,
            self.rotary_emb.cos_sin_cache,
            "forward_kv",
        )
        # PPU MODIFICATION: end
    if self.compressor is not None:
        latent = self.compressor(kv_score, positions)
        # PPU MODIFICATION: begin
        if pcp_partitioned and latent is not None:
            from vllm.distributed import get_pcp_group

            latent = get_pcp_group().all_gather(latent, dim=0)
        # PPU MODIFICATION: end
        self.compressor.insert_cache(latent, cache_positions, self.rotary_emb)
        if self.indexer is not None and self.indexer.owns_k:
            self.indexer._produce_k(latent, cache_positions, self.indexer_rotary_emb)
    return None
