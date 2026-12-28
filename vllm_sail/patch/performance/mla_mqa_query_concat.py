# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""PPU patch: concatenate the absorbed MLA MQA query in place.

``MLAAttention._prepare_mqa_query`` absorbs the query with ``torch.bmm`` into a
contiguous ``(B, N, L)`` NoPE buffer, returns ``(nope, pe)`` and leaves the
concatenation to the caller: ``shard_q`` on the ShardQ path, ``_forward_mqa``
on the gather path, ``prepare_mqa_query`` for ``mqa_q_prepared``. On every one of
them ``torch.cat`` reads 113 MB of NoPE back just to write it beside the RoPE
part (Kimi-K3.1-Pro, TP8, 8192-token prefill: 226 MB moved in 705 us,
0.32 TB/s, about 5x off the ZW-M890P copy roofline), and the non-contiguous
``pe`` slice sends ATen down ``CatArrayBatchedCopy`` instead of the fast path.

Upstream already has the fix for its fp8 ``supports_quant_query_input`` branch:
write the bmm result straight into the NoPE columns of a token-major
``(B, N, L + R)`` buffer and copy ``pe`` beside it. This patch reuses that
layout for the plain bf16 bmm path and returns the tensor, so no caller
concatenates. Only the 25 MB RoPE copy is left (about 40 us at the same
bandwidth; the bmm write was already there).

Every other path -- fused aiter decode query, aiter fp4/fp8 bmm, AMX, head
padding, impls that quantize the query themselves, MLA LoRA adapters -- and
every non-PPU platform delegates to the upstream method untouched.
"""

from __future__ import annotations

from vllm.model_executor.layers.attention import mla_attention as _mla_attention
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.model_executor.layers.attention.mla_attention"

# Captured before patching so the replacement can delegate every path it does
# not rewrite.
_upstream_prepare_mqa_query = _mla_attention.MLAAttention._prepare_mqa_query


def _with_target_globals(fn):
    return bind_body(fn, _mla_attention)


def _in_place_concat_applies(layer, fused_q_heads: int | None) -> bool:
    """Whether ``layer`` takes the plain bf16 ``torch.bmm`` absorb path.

    Mirrors the branch conditions of upstream ``_prepare_mqa_query``: anything
    that produces ``mqa_ql_nope`` another way, pads the heads, quantizes the
    query inside the method, or relies on the separate NoPE buffer must keep
    upstream behaviour.
    """
    if fused_q_heads is not None:
        return False
    if (
        layer.is_aiter_triton_fp4_bmm_enabled
        or layer.is_aiter_triton_fp8_bmm_enabled
        or layer.is_amx_bmm_enabled
    ):
        return False
    if layer.q_pad_num_heads is not None:
        return False
    if is_quantized_kv_cache(layer.kv_cache_dtype) and (
        layer.impl.supports_quant_query_input
    ):
        return False
    if getattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora", None) is not None:
        return False
    return True


def _prepare_mqa_query_in_place(
    self,
    mqa_q: torch.Tensor,
    qrep_decode: bool,
) -> torch.Tensor:
    """Upstream ``_prepare_mqa_query`` reduced to the plain bmm absorb path.

    Lines are verbatim from the upstream method except for the two marked
    blocks; globals resolve in the upstream module through ``bind_body``.
    """
    mqa_q_nope, mqa_q_pe = mqa_q.split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )

    # Convert from (B, N, P) to (N, B, P)
    mqa_q_nope = mqa_q_nope.transpose(0, 1)

    N, B, P = mqa_q_nope.shape
    W_UK_T = self.W_UK_T_dcp_qrep if qrep_decode else self.W_UK_T
    assert W_UK_T is not None
    _, _, L = W_UK_T.shape

    # PPU MODIFICATION: begin
    # Concatenate in place, same layout as upstream's fp8 branch: the bmm
    # writes the NoPE columns of the token-major (B, N, L + R) query and the
    # RoPE part is copied beside it, so nothing reads the NoPE result back.
    R = mqa_q_pe.shape[-1]
    mqa_q_cat = mqa_q_nope.new_empty((B, N, L + R))
    torch.bmm(mqa_q_nope, W_UK_T, out=mqa_q_cat[..., :L].transpose(0, 1))
    mqa_q_cat[..., L:].copy_(mqa_q_pe)
    mqa_ql_nope = mqa_q_cat[..., :L]
    # PPU MODIFICATION: end

    self._apply_lora_projection(
        mqa_q_nope, mqa_ql_nope[..., : self.kv_lora_rank], is_query=True
    )
    # PPU MODIFICATION: begin
    # One contiguous (B, N, L + R) bf16 tensor instead of the (nope, pe)
    # tuple: no caller concatenates.
    mqa_q = mqa_q_cat
    # PPU MODIFICATION: end
    return mqa_q


_in_place_concat_applies = _with_target_globals(_in_place_concat_applies)
_prepare_mqa_query_in_place = _with_target_globals(_prepare_mqa_query_in_place)


@patch(
    _MODULE,
    "MLAAttention._prepare_mqa_query",
    reason=(
        "On the plain bf16 bmm absorb path upstream returns (nope, pe) and "
        "every caller concatenates them with torch.cat, which re-reads the "
        "NoPE result through the non-contiguous CatArrayBatchedCopy kernel "
        "(226 MB, 705 us at 0.32 TB/s per Kimi-K3.1-Pro TP8 8192-token prefill "
        "step on ZW-M890P). Write the bmm result into the NoPE columns of one "
        "(B, N, L + R) buffer, as upstream's fp8 supports_quant_query_input "
        "branch already does, copy the RoPE part beside it and return the "
        "tensor so no caller concatenates. Every other path and non-PPU "
        "platform delegates to upstream."
    ),
    remove_when=(
        "upstream MLAAttention._prepare_mqa_query writes the plain bmm result "
        "into a token-major (B, N, L + R) query buffer and returns a Tensor "
        "on the bf16 path, so neither it nor shard_q/forward_impl concatenate "
        "the NoPE and RoPE parts."
    ),
)
def _prepare_mqa_query(
    self,
    mqa_q: torch.Tensor,
    qrep_decode: bool,
    fused_q_heads: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Absorb the MQA query. The caller handles any DCP communication."""
    if not current_platform.is_ppu() or not _in_place_concat_applies(
        self, fused_q_heads
    ):
        return _upstream_prepare_mqa_query(
            self, mqa_q, qrep_decode, fused_q_heads
        )
    return _prepare_mqa_query_in_place(self, mqa_q, qrep_decode)
