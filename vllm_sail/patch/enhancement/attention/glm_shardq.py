# SPDX-License-Identifier: Apache-2.0
"""Enable GLM BF16 ShardQ for full-TP attention groups on PPU."""

from __future__ import annotations

from functools import wraps

import torch
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.model_executor.layers.attention import mla_attention as mla
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

from vllm_sail.patch.utils import patch

_init = mla.MLAAttention.__init__


def _mtp_needs_full_topk(spec) -> bool:
    """A draft can share the backbone indexer even if it did not opt in."""
    if spec is None or spec.method != "mtp":
        return False
    if spec.kv_cache_dtype not in (None, "auto", "bfloat16"):
        return True
    if (spec.num_speculative_tokens or 0) <= 1:
        return False
    # The next draft step gathers the last tokens by full-batch row number.
    share = spec.index_share_for_mtp_iteration
    if share is None:
        draft = spec.draft_model_config.hf_config
        share = getattr(draft, "index_share_for_mtp_iteration", False)
    return share


def _glm_shardq_enabled(config) -> bool:
    """Limit the opt-in to the two GLM text architectures and BF16."""
    text = getattr(config.model_config, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) in ("glm_moe_dsa", "glm5_next_text")
        and config.attention_config.sparse_mla_shard_q is not False
        and config.model_config.dtype == torch.bfloat16
        # A skipped layer reports "auto" even when its indexer group serves FP8.
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and not _mtp_needs_full_topk(config.speculative_config)
    )


def _eligible(layer, config, shardq_eligible: bool) -> bool:
    """Keep vLLM's TP-only constraints and exclude draft layers."""
    if not _glm_shardq_enabled(config):
        return False
    parallel = config.parallel_config
    attention = parallel.for_group(mla.ParallelGroup.ATTENTION)
    indexer = parallel.for_group(mla.ParallelGroup.INDEXER)
    if (
        parallel.tensor_parallel_size <= 1
        or attention.prefill_context_parallel_size != parallel.tensor_parallel_size
        or attention.decode_context_parallel_size != 1
        or indexer.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_ubatching
        or config.compilation_config.cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL
        or layer.kv_cache_dtype not in ("auto", "bfloat16")
        or layer.hisparse_cache is not None
        or not isinstance(layer.impl, FlashMLASparseImpl)
        or not layer.impl.supports_shardq
        or layer.num_heads * parallel.tensor_parallel_size != 64
        or layer.kv_lora_rank != 512
    ):
        return False
    text = config.model_config.hf_text_config
    if text.model_type == "glm5_next_text":
        return shardq_eligible and layer.qk_rope_head_dim == 0
    if layer.qk_rope_head_dim != 64:
        return False

    # The legacy GLM DSA wrapper does not pass shardq_eligible. Its draft
    # layer starts after the backbone, including when top-k is reused.
    from vllm.model_executor.models.utils import extract_layer_index

    return 0 <= extract_layer_index(layer.layer_name) < text.num_hidden_layers


@patch(
    "vllm.model_executor.layers.attention.mla_attention",
    "MLAAttention.__init__",
    reason=(
        "On PPU BF16 sparse MLA pads local query heads to 64. TP ShardQ can "
        "use those heads for different tokens, but upstream FlashMLA requires "
        "quantized KV and the legacy GLM DSA wrapper never opts in."
    ),
    remove_when="upstream supports GLM DSA and GLM5Next BF16 ShardQ on PPU.",
)
@wraps(_init)
def init_mla(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    if (
        not current_platform.is_ppu()
        or self.use_shardq
        or not self.use_sparse
        or not (
            current_platform.is_device_capability(80)
            or current_platform.is_device_capability(89)
        )
    ):
        return
    config = get_current_vllm_config()
    if not _eligible(self, config, kwargs.get("shardq_eligible", False)):
        return

    # Share vLLM's exchange workspace and indexer metadata. Skip-topk
    # layers share an earlier layer's indices and have no indexer of their own.
    dtype = config.model_config.dtype
    mla.allocate_shardq_buffers(
        config,
        self.num_heads,
        self.kv_lora_rank + self.qk_rope_head_dim,
        self.kv_lora_rank,
        dtype,
        dtype,
    )
    self.use_shardq = self.impl.use_shardq = True
    indexer_op = getattr(self.indexer, "indexer_op", None)
    if indexer_op is not None:
        cache = indexer_op.k_cache
        cache.use_shardq = True
        cache.shardq_layer_name = self.layer_name
        self.shardq_index_entry_bytes = cache.head_dim
