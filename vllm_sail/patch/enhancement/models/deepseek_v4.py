# SPDX-License-Identifier: Apache-2.0
"""Select PPU FlashMLA and the PPU 1.0 INT8 sparse-indexer kernels."""

from __future__ import annotations

import contextlib
import sys

import torch
from vllm.models.deepseek_v4.nvidia.flashmla import (
    DeepseekV4FlashMLAAttention as NvidiaDeepseekV4FlashMLAAttention,
)
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.models.deepseek_v4.flashmla import (
    DeepseekV4FlashMLAAttention as PPUDeepseekV4FlashMLAAttention,
)
from vllm_sail.patch.utils import PATCH_MARKER, patch

_SELECTOR_TARGET = "vllm.models.deepseek_v4.nvidia.model._select_dsv4_attn_cls"


@patch(
    "vllm.models.deepseek_v4.nvidia.model",
    "_select_dsv4_attn_cls",
    reason=(
        "The upstream DeepSeek V4 selector returns the NVIDIA FlashMLA class. "
        "On PPU, substitute the plugin implementation for its DeepGEMM output "
        "projection and unpadded head-count contract while preserving every "
        "non-PPU and non-FlashMLA selection."
    ),
    remove_when=(
        "vLLM exposes a DeepSeek V4 attention-class registration hook, or its "
        "selector natively resolves the PPU plugin FlashMLA implementation."
    ),
)
def _select_dsv4_attn_cls(vllm_config):
    original = getattr(_select_dsv4_attn_cls, PATCH_MARKER)[_SELECTOR_TARGET]
    selected = original(vllm_config)
    if current_platform.is_ppu() and selected is NvidiaDeepseekV4FlashMLAAttention:
        return PPUDeepseekV4FlashMLAAttention
    return selected


_INDEXER_MODULE = "vllm.models.deepseek_v4.attention"
_INDEXER_Q_TARGET = f"{_INDEXER_MODULE}.DeepseekV4Indexer._q_rope_quant"


@patch(
    _INDEXER_MODULE,
    "DeepseekV4Indexer._q_rope_quant",
    reason=(
        "SAIL MXFP4 logits require BF16 weights; emit them in the fused query "
        "producer instead of allocating a conversion in every logits call."
    ),
    remove_when="The V4 indexer selects its scoring weights dtype through a platform hook.",
)
def indexer_q_rope_quant(self, positions, q, rotary_emb, indexer_weights):
    if current_platform.is_ppu() and self.use_fp4_kv:
        from vllm.models.deepseek_v4.attention import fused_indexer_q_rope_quant

        return fused_indexer_q_rope_quant(
            positions,
            q,
            rotary_emb.cos_sin_cache,
            indexer_weights,
            self.softmax_scale,
            self.n_head**-0.5,
            use_fp4=True,
            weights_out_dtype=self.indexer_op.weights_dtype,
        )
    original = getattr(indexer_q_rope_quant, PATCH_MARKER)[_INDEXER_Q_TARGET]
    return original(self, positions, q, rotary_emb, indexer_weights)


_Q_MODULE = "vllm.models.deepseek_v4.common.ops.fused_indexer_q"
_K_MODULE = "vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache"
_INDEXER_ALIAS_CONSUMERS = {
    "fused_indexer_q_rope_quant": (
        "vllm.models.deepseek_v4.common.ops",
        "vllm.models.deepseek_v4.attention",
        "vllm.models.deepseek_v41.common.ops",
        "vllm.models.deepseek_v41.attention",
        "vllm.models.deepseek_v41.nvidia.specialized_decode.attention.indexer",
    ),
    "compress_norm_rope_store_triton": ("vllm.models.deepseek_v4.compressor",),
}
_INDEXER_REMOVE_WHEN = (
    "vLLM exposes a DeepSeek V4 indexer quantization registration hook or "
    "natively supports paired INT8 query and compressed-key quantization on PPU 1.0."
)


@patch(
    _Q_MODULE,
    "_indexer_weights_out_dtypes",
    reason="PPU SM89 dense MXFP4 query producers need BF16 explicit warmup keys.",
    remove_when="The query warmup enumerates the PPU dense MXFP4 weights dtype.",
)
def _indexer_weights_out_dtypes(vllm_config):
    original = getattr(_indexer_weights_out_dtypes, PATCH_MARKER)[
        f"{_Q_MODULE}._indexer_weights_out_dtypes"
    ]
    dtypes = original(vllm_config)
    if (
        current_platform.is_ppu()
        and current_platform.is_device_capability((8, 9))
        and torch.bfloat16 not in dtypes
    ):
        return (*dtypes, torch.bfloat16)
    return dtypes


@patch(
    _Q_MODULE,
    "fused_indexer_q_rope_quant",
    reason=(
        "PPU 1.0 Triton cannot compile upstream's fp8e4nv indexer query cast. "
        "Its DeepGEMM indexer consumes INT8 Q and K; route Q through the PPU "
        "INT8 quantizer with its scale folded into the logits weights. "
        "The directly called upstream function has no registration hook."
    ),
    remove_when=_INDEXER_REMOVE_WHEN,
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
    original = getattr(fused_indexer_q_rope_quant, PATCH_MARKER)[
        f"{_Q_MODULE}.fused_indexer_q_rope_quant"
    ]
    if (
        current_platform.is_ppu()
        and current_platform.is_device_capability((8, 0))
        and not use_fp4
    ):
        assert weights_out_dtype == torch.float32, weights_out_dtype
        from vllm_sail.models.deepseek_v4.ops.indexer import (
            fused_indexer_q_rope_quant_int8,
        )

        return fused_indexer_q_rope_quant_int8(
            positions,
            index_q,
            index_q_cos_sin_cache,
            index_weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            output_buffers=output_buffers,
        )
    if output_buffers is not None:
        raise ValueError("output_buffers is supported only by the PPU 1.0 INT8 path")
    return original(
        positions,
        index_q,
        index_q_cos_sin_cache,
        index_weights,
        index_weights_softmax_scale,
        index_weights_head_scale,
        use_fp4=use_fp4,
        weights_out_dtype=weights_out_dtype,
    )


@patch(
    _K_MODULE,
    "compress_norm_rope_store_triton",
    reason=(
        "PPU 1.0 INT8 indexer queries must read INT8 compressed keys. "
        "Upstream writes FP8 bytes using an unsupported fp8e4nv cast; "
        "emit signed INT8 bytes and a float32 scale in the same paged layout. "
        "The compressor launcher has no backend registration hook."
    ),
    remove_when=_INDEXER_REMOVE_WHEN,
)
def compress_norm_rope_store_triton(
    state_cache,
    num_actual,
    token_to_req_indices,
    positions,
    slot_mapping,
    block_table,
    block_size,
    state_width,
    cos_sin_cache,
    kv_cache,
    k_cache_metadata,
    pdl_kwargs,
    head_dim,
    rope_head_dim,
    compress_ratio,
    overlap,
    use_fp4_cache,
    rms_norm_weight,
    rms_norm_eps,
    quant_block,
    token_stride,
    scale_dim,
    fp8_scale=None,
):
    implementation = getattr(compress_norm_rope_store_triton, PATCH_MARKER)[
        f"{_K_MODULE}.compress_norm_rope_store_triton"
    ]
    if (
        current_platform.is_ppu()
        and current_platform.is_device_capability((8, 0))
        and head_dim == 128
        and not use_fp4_cache
    ):
        from vllm_sail.models.deepseek_v4.ops.indexer import (
            compress_indexer_rope_store_int8,
        )

        implementation = compress_indexer_rope_store_int8
    elif (
        current_platform.is_ppu()
        and current_platform.is_device_capability((8, 0))
        and head_dim == 512
    ):
        from vllm_sail.models.deepseek_v4.ops.cache import compress_mla_rope_store_fp8

        if fp8_scale is not None:
            raise NotImplementedError(
                "810E packed MLA does not support a plain FP8 KV scale"
            )
        implementation = compress_mla_rope_store_fp8
    return implementation(
        state_cache,
        num_actual,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        state_width,
        cos_sin_cache,
        kv_cache,
        k_cache_metadata,
        pdl_kwargs,
        head_dim,
        rope_head_dim,
        compress_ratio,
        overlap,
        use_fp4_cache,
        rms_norm_weight,
        rms_norm_eps,
        quant_block,
        token_stride,
        scale_dim,
        **(
            {"fp8_scale": fp8_scale}
            if fp8_scale is not None and head_dim != 128
            else {}
        ),
    )


def _rebind_indexer_aliases():
    # Attention (also used by MTP) and compressor may load before this patch.
    # Later imports naturally receive the patched provider/re-export.
    for provider, replacement in (
        (_Q_MODULE, fused_indexer_q_rope_quant),
        (_K_MODULE, compress_norm_rope_store_triton),
    ):
        name = replacement.__name__
        original = getattr(replacement, PATCH_MARKER)[f"{provider}.{name}"]
        for consumer in _INDEXER_ALIAS_CONSUMERS[name]:
            module = sys.modules.get(consumer)
            if module is None or getattr(module, name, None) is not original:
                continue
            patch(
                consumer,
                name,
                reason=(
                    "This DeepSeek V4 consumer captured its indexer operation "
                    "before PPU installation and would bypass PPU 1.0 INT8 dispatch."
                ),
                remove_when=(
                    "vLLM resolves DeepSeek V4 indexer operations through module "
                    "lookups or a registry instead of importing them by value."
                ),
            )(replacement)


_rebind_indexer_aliases()


# ---------------------------------------------------------------------------
# INT8 MegaMoE admission: the upstream MoE constructor only accepts fp4 experts
# ---------------------------------------------------------------------------

_MOE_INIT_TARGET = "vllm.models.deepseek_v4.nvidia.model.DeepseekV4MoE.__init__"
_MISSING = object()


@contextlib.contextmanager
def _expert_dtype_override(vllm_config, expert_dtype: str):
    """Temporarily spell ``expert_dtype`` the way the upstream gate reads it.

    The constructor reads ``expert_dtype`` inline, so it has to see ``fp4``
    to proceed. Every config is restored afterwards: weight loading and the
    quantization config still resolve the real precision from it.
    ``hf_text_config`` and ``hf_config`` are usually the same object, so
    dedupe by identity -- vLLM configs define ``__eq__`` without ``__hash__``
    and cannot go into a set.
    """
    model_config = getattr(vllm_config, "model_config", None)
    unique: dict[int, object] = {}
    for candidate in (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
    ):
        if candidate is not None:
            unique.setdefault(id(candidate), candidate)
    saved = [
        (config, getattr(config, "expert_dtype", _MISSING))
        for config in unique.values()
    ]
    for config, _ in saved:
        config.expert_dtype = expert_dtype
    try:
        yield
    finally:
        for config, previous in saved:
            if previous is _MISSING:
                delattr(config, "expert_dtype")
            else:
                config.expert_dtype = previous


@patch(
    "vllm.models.deepseek_v4.nvidia.model",
    "DeepseekV4MoE.__init__",
    reason=(
        "The upstream constructor rejects MegaMoE unless ``expert_dtype`` is "
        "'fp4'. The Zhenwu-810E INT8 kernel runs the same dispatch, GEMM and "
        "combine on INT8 experts, so the gate must accept them; the check is "
        "inline and has no hook to override."
    ),
    remove_when=(
        "vLLM accepts INT8 routed experts for MegaMoE, or lets the selected "
        "expert backend validate ``expert_dtype`` itself."
    ),
)
def _deepseek_v4_moe_init(self, vllm_config, *args, **kwargs):
    original = getattr(_deepseek_v4_moe_init, PATCH_MARKER)[_MOE_INIT_TARGET]
    if (
        not current_platform.is_ppu()
        or vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe"
    ):
        return original(self, vllm_config, *args, **kwargs)

    from vllm_sail.utils.deep_gemm_mega import (
        int8_mega_moe_config,
        mma_type_for_expert_dtype,
        resolve_expert_dtype,
    )

    if mma_type_for_expert_dtype(resolve_expert_dtype(vllm_config)) != "int8xint8":
        return original(self, vllm_config, *args, **kwargs)
    token = int8_mega_moe_config.set(vllm_config)
    try:
        with _expert_dtype_override(vllm_config, "fp4"):
            return original(self, vllm_config, *args, **kwargs)
    finally:
        int8_mega_moe_config.reset(token)


@patch(
    "vllm.models.deepseek_v4.nvidia.model",
    "DeepseekV4MLP.forward",
    reason="Fuse clamped shared-expert SwiGLU and per-token FP8 down-projection input.",
    remove_when="DeepSeek shared experts query a platform activation-quantization hook.",
)
def shared_expert_forward(self, x):
    from vllm_sail import envs

    original = getattr(shared_expert_forward, PATCH_MARKER)[
        "vllm.models.deepseek_v4.nvidia.model.DeepseekV4MLP.forward"
    ]
    if not current_platform.is_ppu() or not envs.VLLM_SAIL_FUSE_SHARED_SILU_FP8:
        return original(self, x)

    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    from vllm_sail._custom_ops import (
        can_row_quant,
        row_quant_fp8,
    )

    if not (
        self.down_proj.prefix.endswith("shared_experts.down_proj")
        and self.down_proj.input_is_parallel
        and isinstance(self.act_fn, SiluAndMulWithClamp)
        and self.act_fn._forward_method == self.act_fn.forward_cuda
        and self.act_fn.alpha == 1.0
        and self.act_fn.beta == 0.0
        and get_input_quant_key(self.down_proj) == kFp8DynamicTokenSym
    ):
        return original(self, x)

    gate_up, _ = self.gate_up_proj(x)
    if can_row_quant(gate_up, fused=True):
        quant, scale = row_quant_fp8(
            gate_up,
            getattr(self.down_proj, "input_scale_ub", None),
            swiglu_limit=self.act_fn.swiglu_limit,
        )
        activation = QuantizedActivation(
            quant, scale, gate_up.dtype, quant.shape, kFp8DynamicTokenSym
        )
    else:
        activation = self.act_fn(gate_up)
    out, _ = self.down_proj(activation)
    return out


# Only import this optional extension for a dedicated eager prefill service.
if sail_envs.VLLM_SAIL_EPLB_PREFILL_BOOTSTRAP:
    from . import prefill_eplb as _prefill_eplb  # noqa: F401
