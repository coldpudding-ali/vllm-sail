# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: F821
"""Bind HY4 Flash attention and IndexPool to the M890 runtime."""

from __future__ import annotations

from vllm.models.hy_v4_flash.nvidia import attention as _attention
from vllm.models.hy_v4_flash.nvidia import compressed_indexer as _indexer
from vllm.platforms import current_platform

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_ATTENTION_MODULE = "vllm.models.hy_v4_flash.nvidia.attention"
_INDEXER_MODULE = "vllm.models.hy_v4_flash.nvidia.compressed_indexer"

_upstream_attention_init = _attention.HYV4FlashAttention.__init__
_upstream_indexer_forward = _indexer.FlashCompressedIndexer.forward


# Borrowed from vLLM 7f302bd2a97bb2d2ad904207a5729c855963070f.
def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
    nn.Module.__init__(self)
    self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
    self.config = deepcopy(config)
    self.config.rope_parameters = config.rope_for_layer(layer_idx)
    self.hidden_size = config.hidden_size
    self.layer_idx = self.layer_id = layer_idx
    self.prefix = prefix
    self.q_lora_rank = config.q_lora_rank
    self.kv_lora_rank = config.kv_lora_rank
    self.max_position_embeddings = vllm_config.model_config.max_model_len
    self.num_heads = (
        config.swa_num_attention_heads
        if self.is_window_layer
        else config.num_attention_heads
    )
    self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
    self.qk_nope_head_dim = (
        config.swa_qk_nope_head_dim if self.is_window_layer else config.qk_nope_head_dim
    )
    self.qk_rope_head_dim = (
        config.swa_qk_rope_head_dim if self.is_window_layer else config.qk_rope_head_dim
    )
    self.v_head_dim = (
        config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
    )
    self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
    self.scaling = self.qk_head_dim**-0.5
    self.is_sparse = self.create_indexer = True
    self.skip_topk = self.external_topk = False
    self.topk_snapshot = None
    self.gated_mla = config.gated_mla
    self.learnable_sink = config.learnable_sink
    capability = current_platform.get_device_capability()
    # PPU MODIFICATION: begin
    if capability is None or (capability.major, capability.minor) != (8, 9):
        raise NotImplementedError("HYV4 Flash on PPU requires Zhenwu M890 (8.9)")
    # PPU MODIFICATION: end
    sparse_backend: type[AttentionBackend]
    swa_backend: type[AttentionBackend]
    if capability.major == 12:
        # RTX 50 / RTX PRO Blackwell and DGX Spark: FlashInfer's SM120 kernels
        from .sm120 import FlashSM120SparseBackend, FlashSM120SWABackend

        sparse_backend, swa_backend = FlashSM120SparseBackend, FlashSM120SWABackend
    else:
        sparse_backend, swa_backend = FlashSparseBackend, FlashSWABackend
    if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
        raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
    if (
        not config.learnable_sink
        or not config.gated_mla
        or config.gating_type != "elementwise"
    ):
        raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
    if any(
        getattr(config, name, None) is not None
        for name in ("gate_lora_rank", "o_lora_rank")
    ):
        raise ValueError("Flash requires direct gate/output projections")
    if (
        getattr(config, "gate_groups", 1) != 1
        or getattr(config, "o_groups", 1) != 1
        or getattr(config, "full_nope", False)
        or not getattr(config, "qk_norm", True)
    ):
        raise ValueError("Flash requires normalized ungrouped RoPE MLA")
    quant = vllm_config.quant_config
    self.fused_qkv_a_proj = MergedColumnParallelLinear(
        config.hidden_size,
        [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
        bias=False,
        quant_config=quant,
        prefix=f"{prefix}.fused_qkv_a_proj",
        disable_tp=True,
    )
    self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
    self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
    self.q_b_proj = ColumnParallelLinear(
        self.q_lora_rank,
        self.num_heads * self.qk_head_dim,
        bias=False,
        quant_config=quant,
        prefix=f"{prefix}.q_b_proj",
    )
    self.kv_b_proj = ColumnParallelLinear(
        self.kv_lora_rank,
        self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        bias=False,
        quant_config=quant,
        prefix=f"{prefix}.kv_b_proj",
    )
    self.linear_gate = ColumnParallelLinear(
        config.hidden_size,
        self.num_heads * self.v_head_dim,
        bias=False,
        quant_config=quant,
        prefix=f"{prefix}.linear_gate",
    )
    self.use_hpc_gated_mla = hpc_gated_mla_supported(
        config.gating_type, self.linear_gate
    )
    has_post_proj_norm = config.sandwich_norm and (
        self.is_window_layer or not config.dsa_skip_attn_post_norm
    )
    # With a post-projection norm, the all-reduce is fused into it.
    self.o_proj = RowParallelLinear(
        self.num_heads * self.v_head_dim,
        config.hidden_size,
        bias=False,
        quant_config=quant,
        reduce_results=not has_post_proj_norm,
        prefix=f"{prefix}.o_proj",
    )
    self.rotary_emb = get_rope(
        self.qk_rope_head_dim,
        max_position=self.max_position_embeddings,
        rope_parameters=self.config.rope_parameters,
        is_neox_style=False,
    )
    self.indexer_rope_emb = self.rotary_emb
    self.indexer = (
        FlashWindowIndexer(config.sliding_window, topk_indices_buffer, f"{prefix}.attn")
        if self.is_window_layer
        else FlashCompressedIndexer(
            vllm_config, self.config, topk_indices_buffer, f"{prefix}.indexer"
        )
    )
    self.learnable_sink_param = make_attention_sink(self.num_local_heads, torch.float32)
    self._force_sparse_mqa()
    self.mla_attn = HYV4FlashMLAAttention(
        num_heads=self.num_local_heads,
        scale=self.scaling,
        qk_nope_head_dim=self.qk_nope_head_dim,
        qk_rope_head_dim=self.qk_rope_head_dim,
        v_head_dim=self.v_head_dim,
        q_lora_rank=self.q_lora_rank,
        kv_lora_rank=self.kv_lora_rank,
        cache_config=vllm_config.cache_config,
        quant_config=quant,
        prefix=f"{prefix}.attn",
        kv_b_proj=self.kv_b_proj,
        use_sparse=True,
        indexer=self.indexer,
        topk_indices_buffer=self.indexer.topk_indices_buffer,
        attn_backend=swa_backend if self.is_window_layer else sparse_backend,
        sliding_window=config.sliding_window if self.is_window_layer else None,
        sinks=self.learnable_sink_param,
    )
    self.post_proj_norm = (
        RMSNorm(config.hidden_size, config.rms_norm_eps) if has_post_proj_norm else None
    )


# Borrowed from vLLM 7f302bd2a97bb2d2ad904207a5729c855963070f.
def forward(self, hidden_states, q_c, positions, rope=None):
    # PPU MODIFICATION: begin
    from vllm_sail.utils import deep_gemm as sail_deep_gemm
    # PPU MODIFICATION: end

    output = self.topk_indices_buffer[: hidden_states.shape[0]]
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        return output.fill_(-1)
    if not isinstance(metadata, dict):
        raise TypeError("IndexPool requires per-layer metadata")
    km = metadata[self.k_cache.prefix]
    tm = metadata[self.tail_cache.prefix]
    if not isinstance(km, IndexPoolMetadata) or not isinstance(tm, IndexPoolMetadata):
        raise TypeError("IndexPool cache metadata has an incompatible type")
    tokens = km.num_actual_tokens
    if tokens == 0 or km.seq_lens.numel() == 0:
        return output.fill_(-1)
    # Scoring rows below `tokens` are fully written, padding included.
    if tokens < output.shape[0]:
        output[tokens:].fill_(-1)
    keys = self.token_key_norm(self.token_key_projection(hidden_states)[0]).bfloat16()
    cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
    (
        raw,
        group_positions,
        group_owner,
        groups,
        group_live,
        owner,
        logical,
        upper,
        score_lengths,
        token_table,
        live,
    ) = prepare_groups(
        keys,
        positions,
        tail,
        tm.block_table,
        km.block_table,
        km.query_start_loc,
        km.seq_lens,
        tokens,
        self.ratio,
    )
    if raw.shape[0]:
        pool_quantize_write(
            self.key_projection(raw),
            self.intra_group_ape,
            self.key_norm.weight,
            self.eps,
            group_positions,
            self.rope_parameters,
            cache,
            km.block_table,
            group_owner,
            groups,
            group_live,
            mqa_logits_use_mx_scales(),
        )
    write_tails(keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens)
    quant_q, weights = quantize_query(
        self.query_projection(q_c)[0][:tokens].view(tokens, self.num_heads, 128),
        self.head_weight_projection(hidden_states)[0][:tokens],
        positions[..., :tokens],
        self.rope_parameters,
        32 if self.num_heads <= 32 else 64,
    )
    quant_q = quant_q[:, None]
    # PPU MODIFICATION: begin
    _, weights = mqa_logits_mx_inputs(quant_q, None, weights, torch.float32)
    # PPU MODIFICATION: end
    max_seq_len = (
        self.max_model_len
        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        else km.max_seq_len
    )
    width = max(
        POOL_PAGE_SIZE,
        cdiv(max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
    )
    if self.logits_budget < width:
        raise ValueError("IndexPool logits budget cannot hold a single scoring row")
    chunk = max(1, self.logits_budget // width)
    for begin in range(0, tokens, chunk):
        end = min(tokens, begin + chunk)
        bounds = upper[begin:end]
        lengths = score_lengths[begin:end]
        # PPU MODIFICATION: begin
        schedule = sail_deep_gemm.get_paged_mqa_logits_metadata(
            lengths,
            POOL_PAGE_SIZE,
            self.num_sms,
            metadata_extra=(1, quant_q.shape[2], 128, quant_q.dtype),
        )
        # PPU MODIFICATION: end
        table = token_table[begin:end]
        # PPU MODIFICATION: begin
        logits = sail_deep_gemm.fp8_paged_mqa_logits(
            quant_q[begin:end],
            cache.unsqueeze(2),
            weights[begin:end],
            lengths,
            table,
            schedule,
            max_model_len=width,
            clean_logits=False,
        )
        # PPU MODIFICATION: end
        select_expand_groups(
            logits,
            bounds,
            self.group_budget,
            logical[begin:end],
            live[begin:end],
            self.ratio,
            output[begin:end],
            self.topk,
        )
    return output


_ppu_attention_init = bind_body(__init__, _attention)
_ppu_indexer_forward = bind_body(forward, _indexer)


@patch(
    _ATTENTION_MODULE,
    "HYV4FlashAttention.__init__",
    reason="HY4 Flash excludes M890 capability 8.9 despite SAIL providing its sparse MLA backend.",
    remove_when="HY4 Flash selects model attention through platform capabilities rather than its NVIDIA-only constructor gate.",
)
def attention_init(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
    if not current_platform.is_ppu():
        return _upstream_attention_init(
            self, vllm_config, config, layer_idx, topk_indices_buffer, prefix
        )
    return _ppu_attention_init(
        self, vllm_config, config, layer_idx, topk_indices_buffer, prefix
    )


@patch(
    _INDEXER_MODULE,
    "FlashCompressedIndexer.forward",
    reason="HY4 Flash IndexPool uses NVIDIA paged-MQA scheduling without SAIL's query geometry and FP8 entry point.",
    remove_when="Flash IndexPool resolves paged MQA metadata and scoring through a platform provider.",
)
def indexer_forward(self, hidden_states, q_c, positions, rope=None):
    if not current_platform.is_ppu():
        return _upstream_indexer_forward(self, hidden_states, q_c, positions, rope)
    return _ppu_indexer_forward(self, hidden_states, q_c, positions, rope)
