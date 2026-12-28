# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""PPU MLA profile allocation and INT8 input-dtype handling.

The shared profile hook covers both MLA and direct calls from subclasses.
The copied forward body resolves FP8 bounds on older providers.
vLLM 0.30 centralizes projection input casting in a helper; patching that helper
keeps floating activations for ACEXT across all prefill paths.
"""

from __future__ import annotations

from vllm.model_executor.layers.attention import mla_attention as _mla_attention

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.model_executor.layers.attention.mla_attention"


def _with_target_globals(fn):
    return bind_body(fn, _mla_attention)


_upstream_reserve_profile_memory = _mla_attention.MLAAttention.reserve_profile_memory


@patch(
    _MODULE,
    "MLAAttention.reserve_profile_memory",
    reason=(
        "Skip the kv_nope and k scratch allocations that can cause PPU DP + EP "
        "profiling OOMs, including direct calls from DeepseekV32Attention."
    ),
    remove_when=(
        "Upstream allows PPU to skip chunked-prefill scratch allocations while "
        "reserving backend and DCP ShardQ workspaces."
    ),
)
def reserve_profile_memory(self, like: torch.Tensor) -> None:
    from vllm.platforms import current_platform

    if not current_platform.is_ppu():
        return _upstream_reserve_profile_memory(self, like)

    self.impl.reserve_workspace()
    if self.use_shardq and self.impl.dcp_world_size > 1:
        from vllm.v1.attention.ops.dcp_shardq.context import reserve_dcp_shardq

        reserve_dcp_shardq(self, like.device)


def _forward_impl_body(
    self,
    q: torch.Tensor,
    k_c_normed: torch.Tensor,  # key in unified attn
    k_pe: torch.Tensor,  # value in unified attn
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    output: torch.Tensor,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
    quant_group_size: int | None = None,
    quant_scale_ue8m0: bool | None = None,
    quant_col_major: bool | None = None,
    quant_tma_aligned: bool | None = None,
    mqa_q_prepared: torch.Tensor | None = None,
) -> torch.Tensor:
    assert output is not None, "Output tensor must be provided."

    quant_key = _detect_output_quant_key(
        output, output_scale, output_block_scale, self.num_heads * self.v_head_dim
    )
    if quant_key is not None:
        # The fusion pass has allocated output with quantized dtype
        # (FP8 or uint8 for FP4). We can't write into it directly,
        # so we swap in a temp buffer for computation, then quantize
        # into the real output at the end.
        # NOTE(carlyou): this is temporary until kernels support fp8 output
        quant_output = output
        output = torch.empty(
            output.shape[0],
            self.num_heads * self.v_head_dim,
            dtype=q.dtype,
            device=output.device,
        )

    if attn_metadata is None:
        self.reserve_profile_memory(k_c_normed)
        # The zero fill is required when used with DP + EP
        # to ensure all ranks within a DP group compute the
        # same expert outputs.
        if quant_key is not None:
            return quant_output.fill_(0)
        return output.fill_(0)

    fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)
    deferred_rope_kv_cache = self._take_deferred_rope_kv_cache()

    num_actual_toks = attn_metadata.num_actual_tokens
    if self.use_pcp and self.impl.dcp_world_size > 1 and quant_key is not None:
        raise NotImplementedError(
            "MRV2 MLA PCP+DCP does not support fused output quantization yet."
        )

    # Inputs and outputs may be padded for CUDA graphs
    output_padded = output
    output = output[:num_actual_toks, ...]
    q = q[:num_actual_toks, ...]
    k_c_normed = k_c_normed[:num_actual_toks, ...]
    k_pe = k_pe[:num_actual_toks, ...]

    if fp8_attention and self.kv_cache_dtype not in (
        # Opaque per-token byte formats stay as raw uint8
        "fp8_ds_mla",
        "nvfp4_ds_mla",
        "nvfp4",
    ):
        kv_cache = kv_cache.view(current_platform.fp8_dtype())

    assert (
        attn_metadata.num_decodes is not None
        and attn_metadata.num_prefills is not None
        and attn_metadata.num_decode_tokens is not None
    )
    num_mqa_tokens = attn_metadata.num_decode_tokens
    num_mha_tokens = q.size(0) - num_mqa_tokens
    if (
        self.impl.is_sparse
        and num_mha_tokens > 0
        and not self._use_sparse_mha(attn_metadata)
    ):
        num_mqa_tokens = q.size(0)
        num_mha_tokens = 0

    # Decode can consume all projected heads directly. MHA and the
    # prefill token exchange only take this TP rank's heads.
    q_dcp_replicated = None
    if self.dcp_q_replicate:
        if getattr(attn_metadata, "shardq", None) is None:
            q_dcp_replicated = q
        if num_mha_tokens or q_dcp_replicated is None:
            q = self._local_query_heads(q)

    assert deferred_rope_kv_cache is None or (
        num_mha_tokens == 0 and mqa_q_prepared is None and q_dcp_replicated is None
    ), "a deferred RoPE + KV-cache write needs a pure decode step"

    mha_use_quant_output = (
        quant_key is not None
        and self.prefill_backend is not None
        and self.prefill_backend.supports_quant_output(quant_key)
        and attn_metadata is not None
        and attn_metadata.prefill is not None
        and (
            not self.impl.is_sparse
            or attn_metadata.prefill.route  # type: ignore[attr-defined]
            is SparseMLAPrefillRoute.DENSE_MHA
        )
        and attn_metadata.prefill.chunked_context is None
        and self.impl.dcp_world_size <= 1
    )

    if num_mha_tokens > 0:
        if mha_use_quant_output:
            mha_output = quant_output
            mha_output_scale = output_scale
        else:
            mha_output = output
            mha_output_scale = None

        self.impl.forward_mha(  # type: ignore[attr-defined]
            q[num_mqa_tokens:],
            k_c_normed[num_mqa_tokens:],
            k_pe[num_mqa_tokens:],
            kv_cache,
            attn_metadata,
            self._k_scale,
            output=mha_output[num_mqa_tokens:num_actual_toks],
            output_scale=mha_output_scale,
        )

    if num_mqa_tokens > 0:
        if not self.impl.is_sparse:
            assert attn_metadata.decode is not None
        if deferred_rope_kv_cache is not None:
            mqa_q = self._prepare_mqa_query_with_rope_kv_cache(
                q[:num_mqa_tokens],
                k_c_normed[:num_mqa_tokens],
                k_pe[:num_mqa_tokens],
                kv_cache,
                deferred_rope_kv_cache,
            )
        elif mqa_q_prepared is not None:
            mqa_q = mqa_q_prepared[:num_mqa_tokens]
        elif q_dcp_replicated is not None:
            mqa_q = self._prepare_mqa_query(
                q_dcp_replicated[:num_mqa_tokens], qrep_decode=True
            )
        else:
            mqa_q = self._prepare_mqa_query(
                q[:num_mqa_tokens],
                qrep_decode=False,
                fused_q_heads=self._fused_decode_query_heads(attn_metadata),
            )

        self._forward_mqa(
            mqa_q,
            kv_cache,
            attn_metadata,
            output[:num_mqa_tokens],
            kv_c=k_c_normed,
            k_pe=k_pe,
        )

    if quant_key is not None:
        quant_idx = num_mqa_tokens if mha_use_quant_output else num_actual_toks
        if quant_idx == 0:
            return quant_output
        actual = output[:quant_idx]
        if quant_key == kNvfp4Dynamic:
            # NVFP4: two FP4 values packed into one uint8
            assert output_block_scale is not None
            fp4_data, fp4_scales = ops.scaled_fp4_quant(actual, output_scale)
            quant_output[:quant_idx].copy_(fp4_data)
            output_block_scale[: fp4_scales.shape[0]].copy_(fp4_scales)
        elif quant_key in (kFp8Dynamic128Sym, kFp8Dynamic64Sym):
            # Per-group FP8
            assert output_block_scale is not None
            assert quant_group_size is not None, (
                "Group FP8 output quant requested but "
                "quant_group_size not passed through custom op"
            )
            # PPU MODIFICATION: begin
            # Older providers do not bind this helper in their module globals.
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                get_fp8_min_max,
            )
            # PPU MODIFICATION: end
            fp8_min, fp8_max = get_fp8_min_max()
            torch.ops._C.per_token_group_fp8_quant(
                actual,
                quant_output[:quant_idx],
                output_block_scale[:quant_idx],
                quant_group_size,
                1e-10,  # eps
                fp8_min,
                fp8_max,
                quant_scale_ue8m0,
                quant_col_major,
                quant_tma_aligned,
            )
        elif quant_key == kFp8StaticTensorSym:
            # Static FP8 quantization
            if self._aiter_output_quant:
                torch.ops.vllm.rocm_aiter_per_tensor_quant(
                    quant_output[:quant_idx], actual, output_scale, False
                )
            else:
                fp8_data, _ = self._quant_fp8_op(actual, output_scale)
                quant_output[:quant_idx].copy_(fp8_data)
        else:
            raise ValueError(f"Unsupported quant_key: {quant_key}")
        return quant_output

    if attn_metadata.pcp_partitioned and output_padded.shape[0] > num_actual_toks:
        output_padded[num_actual_toks:].zero_()
    return output_padded


patch(
    _MODULE,
    "MLAAttention.forward_impl",
    reason=(
        "Resolve get_fp8_min_max locally for grouped FP8 output quantization "
        "on providers that do not bind it in mla_attention."
    ),
    remove_when=(
        "All supported vLLM providers expose get_fp8_min_max in mla_attention "
        "or handle grouped FP8 bounds without it."
    ),
)(_with_target_globals(_forward_impl_body))


_upstream_kv_b_proj_input_dtype = _mla_attention._get_kv_b_proj_input_dtype


@patch(
    _MODULE,
    "_get_kv_b_proj_input_dtype",
    reason="SAIL ACEXT quantizes floating activations internally for INT8 kv_b_proj weights.",
    remove_when="The upstream input-dtype helper recognizes SAIL INT8 linear kernels.",
)
def _get_kv_b_proj_input_dtype(kv_b_proj, use_fp8_prefill):
    import torch
    from vllm.platforms import current_platform

    weight = getattr(kv_b_proj, "weight", None)
    if current_platform.is_ppu() and weight is not None and weight.dtype == torch.int8:
        return None
    return _upstream_kv_b_proj_input_dtype(kv_b_proj, use_fp8_prefill)
