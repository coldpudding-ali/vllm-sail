# SPDX-License-Identifier: Apache-2.0
"""PPU patch: run the sparse-MQA prefill through FlashMLA's quantized kernel.

Model-independent: the gate is the kernel contract (an ``fp8_ds_mla`` cache with
the 512 | 64 MLA head layout), not a model name. Kimi K3.1-Pro is the motivating
case and is used for the examples below; any sparse-MQA (DSA) model that resolves
to ``FLASHMLA_SPARSE`` with the same head layout takes the same route.

On PPU the sparse-MQA attention backend is ``FLASHMLA_SPARSE``
(``FlashMLASparseImpl``) with an ``fp8_ds_mla`` cache; ``FLASH_ATTN_MLA_SPARSE``
is never selected because it requires capability major 9 and a bf16 cache. With
fewer than ``MIN_HEADS_FOR_BF16_PREFILL`` query heads per rank (Kimi K3.1-Pro
TP8: 12) upstream sets ``fp8_use_mixed_batch`` and runs every prefill token
through the FP8 sparse **decode** kernel (``flash_mla_with_kvcache``), whose
``flash::flash_sparse_decode_fwd`` is the largest single attention cost of an
in-100k prefill iteration.

The FlashMLA wheel shipped in the PPU image exports
``flash_mla_sparse_quantized_fwd``: a sparse prefill kernel with native Q8/KV8
E4M3 tensor operations and FP32 accumulation. It takes a **bf16** q and **bf16**
flat KV rows and quantizes both inside the kernel (saturating
round-to-nearest). sglang-for-sail runs its sparse prefill through that kernel
on the same hardware (commit 94db9e9), and its trace shows ~3.9% attention for
the equivalent workload.

The ``fp8_ds_mla`` cache cannot be handed to that kernel (its rows carry per-token
scales in a 656-byte layout), so the only bf16 KV source is the FP8->BF16
upconverted prefill workspace of the separate prefill/decode path. The patch
therefore has two parts:

1. ``use_fp8_mixed_batch`` returns False, so prefill rows take
   ``_forward_fp8_kv_separate_prefill_decode``: each chunk's KV is upconverted
   into the bf16 workspace, and decode rows keep the FP8 decode kernel.
2. ``FlashMLASparseImpl._bf16_flash_mla_kernel`` calls the quantized kernel on
   that workspace chunk instead of the bf16 ``flash_mla_sparse_fwd``.

Known hazard, kept on purpose: the quantized kernel allocates its own output,
so upstream's ``attn_out[chunk.tokens_slice].copy_(chunk_out)`` in the separate
prefill/decode path is a real ``n x h_q x 512`` bf16 move per chunk, where
upstream's bf16 route only self-copies ``out=padded_out[chunk.tokens_slice]``.
Dropping that copy needs a call-site change, not just an ``out`` hand-over:
``Tensor.copy_`` early-returns only on ``self.is_same(src)``, so two views of
the same memory still launch a kernel. Any future attempt must respect two
constraints found while reviewing it. Upstream branches on
``fp8_metadata.is_shardq_local`` -- the ShardQ sub-batch returns
``padded_out[:, :h_q]``, a strided view over the workspace padded to a multiple
of ``prefill_padding`` (64), while the plain path returns
``compact_out[:num_mqa_tokens]`` -- so a contiguous carve of ``padded_out`` is
valid on the ShardQ branch only, and applying it unconditionally would change
which workspace buffer the plain path hands back. And the call-site gate must
stay equivalent to the kernel gate: otherwise upstream's bf16 kernel would
receive an unpadded ``out`` while it pads q to
``round_up(h_q, prefill_padding)``.

The trade is one memory-bound FP8->BF16 gather per chunk plus the in-kernel
requantization, against the decode kernel's work on long prefill steps; keep
the switch opt-in until the PPU trace comparison confirms the win.

Contract mapping (Kimi K3.1-Pro, TP8):
- q        [s_q, H, 576] bf16: H = 12 on the plain path and 96 on the ShardQ
           sub-batch (query heads gathered across TP). Passed unpadded; partial
           head tiles are masked internally. Upstream pads H to a multiple of
           ``prefill_padding`` (64) for ``flash_mla_sparse_fwd``.
- kv       [s_kv, 1, 576] bf16: the upconverted chunk workspace, contiguous
           rows.
- indices  [s_q, 1, topk=2048] int32 workspace row offsets; topk is a multiple
           of 64 and <= 2176 as required. Invalid entries (-1 or >= s_kv) are
           masked exactly.
- topk_length [s_q] int32 valid counts bounding each token's prefix.
- output   [s_q, H, 512] bf16, allocated by the kernel. No caller consumes the
           LSE on this route, so ``compute_aux=False``. ``out`` is not handed
           over: upstream passes ``padded_out[chunk.tokens_slice]``, which is
           head-padded, while the C++ ``check_optional``/``check_alignment``
           contract wants an exact [s_q, H, 512] contiguous bf16 buffer with a
           16-byte-aligned base address.

Gate: ``VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1`` switches the prefill route and
validates the deployment in ``use_fp8_mixed_batch``, which upstream calls while
building the metadata and the impl -- the only context where
``get_current_vllm_config()`` is set, since it is unset again before forward.
``_bf16_flash_mla_kernel`` then asserts the per-call tensors. Both raise with the
flag-off hint and neither falls back: a route this patch switched must also feed
the quantized kernel, so an unsupported deployment sets
``VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=0``. With the flag off nothing in this module
runs.
- PPU platform with device capability >= (8, 9)
- ``flash_mla.flash_mla_sparse_quantized_fwd`` importable
- ``kv_cache_dtype == "fp8_ds_mla"``. Only its separate prefill/decode route
  upconverts KV into the bf16 workspace this was validated on; a bf16 KV cache
  reaches ``_bf16_flash_mla_kernel`` from ``_forward_bf16_kv`` for prefill *and
  decode* rows read straight from the cache.
- ``model_config.dtype == bfloat16``, (kv_lora_rank, qk_rope_head_dim) ==
  (512, 64) and topk a multiple of 64 and <= 2176
- no DCP and no PCP+DCP gather (the cross-rank merge needs the per-token LSE)

DCP > 1 with a quantized cache is rejected by this check, before upstream's
metadata builder raises ``NotImplementedError`` for the same combination.
"""

from __future__ import annotations

import torch

import vllm.v1.attention.backends.mla.flashmla_sparse as _flashmla_sparse
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

logger = init_logger(__name__)

# Captured before patching so every non-rewritten path can delegate.
_upstream_use_fp8_mixed_batch = _flashmla_sparse.use_fp8_mixed_batch
_upstream_bf16_flash_mla_kernel = (
    _flashmla_sparse.FlashMLASparseImpl._bf16_flash_mla_kernel
)

try:
    from flash_mla import flash_mla_sparse_quantized_fwd  # noqa: F401

    _FLASHMLA_QUANTIZED_AVAILABLE = True
except ImportError:
    _FLASHMLA_QUANTIZED_AVAILABLE = False

# MLA head geometry absorbed into the 576-wide MQA query
# (kv_lora_rank 512 | qk_rope_head_dim 64); flash_mla only supports d_v 512.
_V_HEAD_DIM = 512
_Q_HEAD_DIM = 576
# Kernel contract: topk is a positive multiple of 64 and at most 2176.
_MAX_TOPK = 2176
_TOPK_MULTIPLE = 64
# The absorbed query is kv_lora_rank | qk_rope_head_dim. NoPE models zero-pad
# the RoPE slot, so they do not match this layout.
_ROPE_HEAD_DIM = 64


def _unsupported(reason: str) -> RuntimeError:
    """The one error this patch raises: flag on, deployment unsupported."""
    return RuntimeError(
        f"VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1 cannot be used here: {reason}. "
        "Set VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=0 to keep upstream's prefill route."
    )


def _require_quantized_prefill(pcp_dcp_kv_gather: bool) -> None:
    """Raise unless this deployment fits the quantized prefill kernel.

    Called from ``use_fp8_mixed_batch``, which upstream runs while building the
    metadata and the impl: ``get_current_vllm_config()`` is only set in that
    context, not during forward. There is no fallback: the route the flag switched
    is the one that produces the bf16 KV the quantized kernel needs, so a
    deployment that does not fit turns the flag off instead of running upstream's
    bf16 kernel on a route it never chose.
    """
    if not _FLASHMLA_QUANTIZED_AVAILABLE:
        raise _unsupported("flash_mla.flash_mla_sparse_quantized_fwd is not importable")
    if not current_platform.is_ppu():
        raise _unsupported("the current platform is not PPU")
    try:
        capability = current_platform.get_device_capability()
    except Exception as exc:
        raise _unsupported(f"the device capability is unknown ({exc})") from exc
    if capability is None or capability < (8, 9):
        raise _unsupported(f"device capability {capability} is below (8, 9)")

    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.attention.mla_attention import get_mla_dims

    try:
        vllm_config = get_current_vllm_config()
        dims = get_mla_dims(vllm_config.model_config)
    except Exception as exc:
        raise _unsupported(f"the running vLLM config is unavailable ({exc})") from exc

    cache_dtype = vllm_config.cache_config.cache_dtype
    model_dtype = vllm_config.model_config.dtype
    index_topk = vllm_config.model_config.hf_text_config.index_topk
    if pcp_dcp_kv_gather:
        # The cross-rank gather path builds its own chunk workspace and LSE.
        raise _unsupported("PCP+DCP gathers the prefill KV across ranks itself")
    if vllm_config.attention_config.hisparse_config is not None:
        # HiSparse converts the top-k indices per call, so the kernel width is
        # not the config's index_topk.
        raise _unsupported("HiSparse converts the top-k indices per call")
    if vllm_config.parallel_config.decode_context_parallel_size > 1:
        # The DCP merge consumes an LSE the quantized call does not compute.
        raise _unsupported("DCP merges an LSE the quantized kernel does not return")
    if cache_dtype != "fp8_ds_mla":
        # Only the fp8_ds_mla separate route upconverts KV into the bf16
        # workspace; a bf16 cache reads prefill and decode rows from the cache.
        raise _unsupported(f"kv cache dtype {cache_dtype} is not fp8_ds_mla")
    if model_dtype != torch.bfloat16:
        # The query enters the kernel in the model dtype.
        raise _unsupported(f"model dtype {model_dtype} is not bfloat16")
    if (dims.kv_lora_rank, dims.qk_rope_head_dim) != (_V_HEAD_DIM, _ROPE_HEAD_DIM):
        # NoPE MLA zero-pads the RoPE slot of the 576-wide query; the quantized
        # kernel contract is the real 512 | 64 absorbed query.
        raise _unsupported(
            f"MLA head layout {dims.kv_lora_rank} | {dims.qk_rope_head_dim} is "
            f"not {_V_HEAD_DIM} | {_ROPE_HEAD_DIM}"
        )
    if not 0 < index_topk <= _MAX_TOPK or index_topk % _TOPK_MULTIPLE:
        raise _unsupported(
            f"index_topk {index_topk} is not a positive multiple of "
            f"{_TOPK_MULTIPLE} up to {_MAX_TOPK}"
        )


def _assert_quantized_prefill_inputs(
    q: torch.Tensor, kv: torch.Tensor, topk: int
) -> None:
    """Raise unless this call's tensors are the ones the route was validated on."""
    # On the separate path the KV is the bf16 workspace of width ``q_head_size``,
    # the query is padded to the same width and the top-k width is the indexer's
    # ``index_topk``, so a mismatch here means upstream changed under the patch.
    for name, tensor in (("query", q), ("KV rows", kv)):
        if tensor.dtype != torch.bfloat16 or tensor.shape[-1] != _Q_HEAD_DIM:
            raise _unsupported(
                f"the {name} is {tensor.dtype} x {tensor.shape[-1]}, not "
                f"{torch.bfloat16} x {_Q_HEAD_DIM}"
            )
    if not 0 < topk <= _MAX_TOPK or topk % _TOPK_MULTIPLE:
        raise _unsupported(
            f"this call's top-k is {topk}, not a positive multiple of "
            f"{_TOPK_MULTIPLE} up to {_MAX_TOPK}"
        )


@patch(
    _MODULE,
    "use_fp8_mixed_batch",
    reason=(
        "With fewer than MIN_HEADS_FOR_BF16_PREFILL query heads per rank "
        "(Kimi K3.1-Pro TP8: 12) upstream runs every sparse-MQA prefill token "
        "through the FP8 sparse decode kernel (flash_mla_with_kvcache). The "
        "flash_mla wheel shipped in the PPU image exports "
        "flash_mla_sparse_quantized_fwd (native Q8/KV8 E4M3, in-kernel "
        "quantization of a bf16 gather), which needs the upconverted bf16 KV "
        "rows that only the separate prefill/decode path produces."
    ),
    remove_when=(
        "upstream's sparse-MQA prefill route on PPU runs a quantized sparse "
        "prefill kernel without the FP8 mixed-batch decode call."
    ),
)
def use_fp8_mixed_batch(
    num_heads: int, use_hisparse: bool, pcp_dcp_kv_gather: bool
) -> bool:
    if sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL:
        _require_quantized_prefill(pcp_dcp_kv_gather)
        logger.info_once(
            "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1: sparse-MQA prefill takes the "
            "separate prefill/decode path on PPU (fp8_use_mixed_batch=False)."
        )
        return False
    return _upstream_use_fp8_mixed_batch(num_heads, use_hisparse, pcp_dcp_kv_gather)


@patch(
    _MODULE,
    "FlashMLASparseImpl._bf16_flash_mla_kernel",
    reason=(
        "The upstream bf16 sparse prefill kernel pads the query heads to a "
        "multiple of 64 and runs BF16 tensor operations. flash_mla's "
        "flash_mla_sparse_quantized_fwd computes the same sparse attention with "
        "native Q8/KV8 E4M3 tensor operations on the unpadded bf16 query, "
        "masking partial head tiles internally; sglang-for-sail already runs "
        "it on the same hardware."
    ),
    remove_when=(
        "upstream selects flash_mla_sparse_quantized_fwd (or another quantized "
        "sparse prefill kernel) for the FlashMLASparseImpl prefill on PPU."
    ),
)
def _bf16_flash_mla_kernel(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor | None = None,
    actual_num_heads: int | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if actual_num_heads is None:
        actual_num_heads = q.shape[1]

    if not sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL or self.fp8_use_mixed_batch:
        return _upstream_bf16_flash_mla_kernel(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length=topk_length,
            actual_num_heads=actual_num_heads,
            out=out,
        )

    _assert_quantized_prefill_inputs(q, kv_c_and_k_pe_cache, topk_indices.shape[-1])

    if kv_c_and_k_pe_cache.dim() == 3:
        kv_c_and_k_pe_cache, _ = _flashmla_sparse.flat_kv_row_view(
            kv_c_and_k_pe_cache, kv_c_and_k_pe_cache.shape[1]
        )
    kv_rows = kv_c_and_k_pe_cache.view(-1, 1, kv_c_and_k_pe_cache.shape[-1])
    num_tokens = q.shape[0]

    logger.info_once(
        "Running the sparse-MQA prefill kernel through "
        "flash_mla.flash_mla_sparse_quantized_fwd on PPU "
        "(VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1)."
    )
    output, _, lse = flash_mla_sparse_quantized_fwd(
        q=q[:, :actual_num_heads],
        kv=kv_rows,
        indices=topk_indices.view(num_tokens, 1, -1).to(torch.int32),
        sm_scale=self.softmax_scale,
        quantization=None,
        d_v=_V_HEAD_DIM,
        attn_sink=None,
        topk_length=None if topk_length is None else topk_length.to(torch.int32),
        compute_aux=False,
    )
    return output, lse
