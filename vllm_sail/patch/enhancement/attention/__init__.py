# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001  (FlashMLA provider patches must precede their consumers)
"""PPU patches for upstream's attention code (Phase 4, Group 1).

Import order notes:

* ``flashmla_ops`` must come before ``flashmla_backend`` /
  ``flashmla_sparse_backend``: their builders call the availability probes and
  symbol getters at import/construction time.
* ``mla_indexer`` rebinds ``has_deep_gemm`` / ``get_paged_mqa_logits_metadata``
  on the indexer module, so it must come after ``enhancement.deep_gemm_redirect``
  (already imported by the parent package) but is otherwise independent.
* ``sparse_mqa_indexer`` follows ``mla_indexer`` and ``indexer_topk`` so its
  constructors see PPU query rows and the SAIL DeepSelect capability checks.
* The ``forward_ppu`` additions (``mhc``, ``sparse_attn_indexer``) rely on the
  parent package's ``custom_op_dispatch`` having installed the dispatch reroute
  first; the parent ``__init__`` guarantees that.
* ``dsv41_swa_mxfp8_insert`` / ``dsv41_kv_insert_mxfp8`` replace the 584B
  writes of the fused V4.1 insert ops with the 528B MXFP8 Triton writer; they
  only fire when ``kv_mxfp8`` is set and the SWA cache is a 528B record, so
  they must load after ``dsv41_kv_record`` (which decides ``kv_mxfp8``).
* ``dsv41_kv_record`` patches a module-level helper of
  ``vllm.models.deepseek_v41.attention`` consumed at layer ``__init__`` time
  only, so it is order-independent with respect to the other patches here.
* ``glm5next_kda`` likewise patches a module-level resolver of
  ``vllm.models.glm5next.common.kda`` that only runs at layer ``__init__`` time,
  so it is order-independent too.
"""

from vllm_sail.patch.enhancement.attention import (
    fa_utils,  # noqa: F401
    gdn,  # noqa: F401
    gdn_decode,  # noqa: F401
    kda,  # noqa: F401
    glm5next_kda,  # noqa: F401
    flash_attn,  # noqa: F401
    flashmla_ops,  # noqa: F401
    flashmla_backend,  # noqa: F401
    flashmla_sparse_backend,  # noqa: F401
    kv_cache_interface,  # noqa: F401
    mhc,  # noqa: F401
    mhc_tilelang,  # noqa: F401
    mhc_delayed,  # noqa: F401
    mla_attention,  # noqa: F401
    mla_indexer,  # noqa: F401
    indexer_logits_config,  # noqa: F401 (uses the selected PPU cache format)
    indexer_topk,  # noqa: F401
    minimax_dspark,  # noqa: F401
    musespark_routing,  # noqa: F401
    mla_prefill_flash_attn,  # noqa: F401
    packed_token_cache_split,  # noqa: F401
    sparse_attn_indexer,  # noqa: F401
    sparse_mqa_indexer,  # noqa: F401 (requires mla_indexer and indexer_topk)
    sparse_attn_indexer_kpool,  # noqa: F401
    triton_decode_attention,  # noqa: F401
    dsv41_kv_record,  # noqa: F401
    dsv41_swa_mxfp8_insert,  # noqa: F401 (needs the kv_mxfp8 decision above)
    dsv41_kv_insert_mxfp8,  # noqa: F401 (same 528B write side)
)
