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
therefore has three parts:

1. ``use_fp8_mixed_batch`` returns False, so prefill rows take
   ``_forward_fp8_kv_separate_prefill_decode``: each chunk's KV is upconverted
   into the bf16 workspace, and decode rows keep the FP8 decode kernel.
2. ``FlashMLASparseImpl._bf16_flash_mla_kernel`` calls the quantized kernel on
   that workspace chunk instead of the bf16 ``flash_mla_sparse_fwd``, and hands
   it the preallocated ``out`` when that buffer satisfies the kernel contract.
3. ``FlashMLASparseImpl._forward_fp8_kv_separate_prefill_decode`` stops padding
   the ShardQ output workspace's head axis, which is what makes ``out`` usable,
   and skips the per-chunk ``copy_`` once the kernel wrote into it.

The quantized kernel honours ``out``, so on the ShardQ route the prefill chunks
write straight into the output workspace and upstream's
``attn_out[chunk.tokens_slice].copy_(chunk_out)`` -- a real ``n x h_q x 512``
bf16 move per chunk, ~96 MiB read plus ~96 MiB write per layer on Kimi K3.1-Pro
TP8 -- disappears. Two constraints made that a call-site change rather than a
bare ``out`` hand-over, and both are still enforced:

* Upstream branches on ``fp8_metadata.is_shardq_local``: the ShardQ sub-batch
  returns ``padded_out[:, :h_q]`` while the plain path returns
  ``compact_out[:num_mqa_tokens]``. Only the ShardQ branch hands back
  ``padded_out``, so only there can the kernel own the buffer; dropping the head
  padding unconditionally would change which workspace the plain path returns.
* ``Tensor.copy_`` early-returns only on ``self.is_same(src)``, which compares
  TensorImpl pointers. ``attn_out[chunk.tokens_slice]`` and the kernel's ``out``
  are two views of one allocation, so the copy is skipped on a layout
  comparison instead -- and only when the head padding was dropped. With the
  flag off upstream's bf16 kernel writes ``out`` too, so its self-copy keeps
  running and nothing about the path changes.

The call-site gate stays equivalent to the kernel gate: upstream's bf16 kernel
must never receive an unpadded ``out`` while it pads q to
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
- output   [s_q, H, 512] bf16, written into ``out`` when that buffer meets the
           C++ ``check_optional``/``check_alignment`` contract (exact
           [s_q, H, 512] contiguous bf16, 16-byte-aligned base address) and
           allocated by the kernel otherwise. No caller consumes the LSE on
           this route, so ``compute_aux=False``.

Gate: ``VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1`` switches the prefill route and
validates each layer in ``FlashMLASparseImpl.__init__``. Upstream can skip
``use_fp8_mixed_batch`` for PCP+DCP gather and non-quantized caches. Only a
validated instance can use the quantized kernel and its unpadded workspace.
``_bf16_flash_mla_kernel`` also checks the per-call tensors. Unsupported
deployments must set ``VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=0`` for upstream routing.
- PPU platform with device capability >= (8, 9)
- ``flash_mla.flash_mla_sparse_quantized_fwd`` importable
- ``kv_cache_dtype == "fp8_ds_mla"``. Only its separate prefill/decode route
  upconverts KV into the bf16 workspace this was validated on; a bf16 KV cache
  reaches ``_bf16_flash_mla_kernel`` from ``_forward_bf16_kv`` for prefill *and
  decode* rows read straight from the cache.
- ``model_config.dtype == bfloat16``, (kv_lora_rank, qk_rope_head_dim) ==
  (512, 64) and topk a multiple of 64 and <= 2176
- no DCP and no PCP+DCP gather (the cross-rank merge needs the per-token LSE)
"""

from __future__ import annotations

from functools import wraps

import torch

import vllm.v1.attention.backends.mla.flashmla_sparse as _flashmla_sparse
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

logger = init_logger(__name__)

# Captured before patching so every non-rewritten path can delegate.
_upstream_init = _flashmla_sparse.FlashMLASparseImpl.__init__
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
# flash_mla's `out` contract: 16-byte-aligned base address.
_OUT_ALIGNMENT = 16


def _quantized_prefill_in_place(self) -> bool:
    """True when this impl's prefill chunks run the quantized kernel.

    Mirrors ``_bf16_flash_mla_kernel``'s own gate, so the call site and the
    kernel can never disagree about whether ``out`` will be honoured.
    """
    return getattr(self, "_sail_quantized_prefill", False)


def _quantized_kernel_out(
    out: torch.Tensor | None, num_tokens: int, actual_num_heads: int
) -> torch.Tensor | None:
    """The preallocated buffer the quantized kernel may write into, or ``None``.

    ``None`` keeps the kernel's own allocation, which is upstream's behaviour and
    what the plain (non-ShardQ) path needs: there ``attn_out`` is
    ``compact_out``, so the kernel output still has to be copied.
    """
    if out is None:
        return None
    if (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (num_tokens, actual_num_heads, _V_HEAD_DIM)
        or not out.is_contiguous()
        or out.data_ptr() % _OUT_ALIGNMENT != 0
    ):
        return None
    return out


def _skip_prefill_copy(
    in_place_prefill: bool, dst: torch.Tensor, src: torch.Tensor
) -> bool:
    """True when ``src`` already *is* ``dst``'s memory, so copying is a no-op.

    ``Tensor.copy_`` early-returns only on ``self.is_same(src)``, which compares
    TensorImpl pointers: two views of one allocation still launch a kernel. So
    the layout is compared instead, and the whole thing stays behind
    ``in_place_prefill`` -- with the flag off upstream's bf16 kernel also writes
    ``out``, and this method must then behave exactly as it did before.
    """
    return (
        in_place_prefill
        and dst.data_ptr() == src.data_ptr()
        and dst.shape == src.shape
        and dst.stride() == src.stride()
    )


def _unsupported(reason: str) -> RuntimeError:
    """The one error this patch raises: flag on, deployment unsupported."""
    return RuntimeError(
        f"VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1 cannot be used here: {reason}. "
        "Set VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=0 to keep upstream's prefill route."
    )


def _require_quantized_prefill(use_dcp: bool) -> None:
    """Raise unless this deployment fits the quantized prefill kernel.

    Run at layer construction while get_current_vllm_config() is available.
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
    if vllm_config.attention_config.hisparse_config is not None:
        # HiSparse converts the top-k indices per call, so the kernel width is
        # not the config's index_topk.
        raise _unsupported("HiSparse converts the top-k indices per call")
    if use_dcp or vllm_config.parallel_config.decode_context_parallel_size > 1:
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
    num_heads: int, use_hisparse: bool, use_dcp: bool
) -> bool:
    if sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL:
        return False
    return _upstream_use_fp8_mixed_batch(num_heads, use_hisparse, use_dcp)


@patch(
    _MODULE,
    "FlashMLASparseImpl.__init__",
    reason=(
        "PCP+DCP gather and non-quantized caches skip use_fp8_mixed_batch. "
        "Validate the actual layer before enabling quantized prefill."
    ),
    remove_when="upstream validates every sparse MLA layer for quantized prefill.",
)
@wraps(_upstream_init)
def init_sparse_mla(self, *args, **kwargs):
    _upstream_init(self, *args, **kwargs)
    self._sail_quantized_prefill = False
    if not sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL or self.fp8_use_mixed_batch:
        return

    if self.pcp_dcp_kv_gather:
        raise _unsupported("PCP+DCP KV gather is unsupported")
    if self.kv_cache_dtype != "fp8_ds_mla":
        raise _unsupported(
            f"layer kv cache dtype {self.kv_cache_dtype} is not fp8_ds_mla"
        )
    _require_quantized_prefill(self.dcp_world_size > 1)
    self._sail_quantized_prefill = True
    logger.info_once(
        "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1: sparse-MQA prefill takes the "
        "separate prefill/decode path on PPU (fp8_use_mixed_batch=False)."
    )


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

    if not _quantized_prefill_in_place(self):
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
    kernel_out = _quantized_kernel_out(out, num_tokens, actual_num_heads)
    if kernel_out is not None:
        logger.info_once(
            "The quantized sparse-MQA prefill kernel writes straight into the "
            "output workspace, so the per-chunk copy is skipped."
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
        out=kernel_out,
        compute_aux=False,
    )
    return output, lse


@patch(
    _MODULE,
    "FlashMLASparseImpl._forward_fp8_kv_separate_prefill_decode",
    reason=(
        "flash_mla_sparse_quantized_fwd masks partial head tiles internally, so "
        "the ShardQ branch does not need the output workspace padded to a "
        "multiple of prefill_padding (64). Dropping the padding makes padded_out "
        "an exact contiguous [n, h_q, 512] buffer -- the only shape the quantized "
        "kernel accepts as `out` -- so the prefill chunks write straight into "
        "attn_out and the per-chunk copy_, a ~96 MiB read plus a ~96 MiB write "
        "per layer on Kimi K3.1-Pro TP8, disappears. Only the ShardQ branch is "
        "changed: the plain path returns compact_out, a different workspace, and "
        "still needs the copy."
    ),
    remove_when=(
        "upstream hands the sparse-MQA prefill kernel an unpadded `out` on the "
        "ShardQ branch, or stops copying the kernel output into attn_out."
    ),
)
def _forward_fp8_kv_separate_prefill_decode(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_metadata: "FlashMLASparseMetadata",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The lse covers the decode rows and is only returned under PCP+DCP."""
    separate_prefill_decode = (
        _flashmla_sparse.FlashMLASparseMetadata.FP8SeparatePrefillDecode
    )
    fp8_metadata = attn_metadata.fp8_extra_metadata
    assert isinstance(fp8_metadata, separate_prefill_decode)
    num_decodes = fp8_metadata.num_decodes
    num_mqa_tokens = q.shape[0]
    if fp8_metadata.num_decode_tokens == 0 and fp8_metadata.num_prefill_tokens == 0:
        # Padding-only batch: this PCP rank owns no token this step, and
        # the padded row outputs are discarded by the caller. Key this on
        # the token counts (not the row counts) so inconsistent metadata
        # fails the asserts below instead of silently zeroing real rows.
        assert num_decodes == 0
        # PCP decode sharding is disabled under DCP, so a padding-only
        # rank only exists in PCP-only configs and never reaches the DCP
        # merge collective. Mirror the empty-LSE shape of the regular
        # no-decode fallback (q.shape[1], not self.num_heads).
        assert not self.pcp_dcp_kv_gather
        lse = None
        if self.need_to_return_lse_for_decode:
            lse = q.new_empty((0, q.shape[1]), dtype=torch.float32)
        attn_out = q.new_zeros(
            (num_mqa_tokens, self.num_heads, self.kv_lora_rank),
            dtype=torch.bfloat16,
        )
        return attn_out, lse
    num_decode_tokens = fp8_metadata.num_decode_tokens
    # Derived from the metadata decode-token count on purpose: a
    # padding-only batch reports zero decode tokens even though q still
    # carries padded rows, so it must report zero prefill tokens too.
    num_prefill_tokens = num_mqa_tokens - num_decode_tokens
    assert num_prefill_tokens in (0, fp8_metadata.num_prefill_tokens), (
        "FP8 sparse MLA expects either the decode subset or the full batch"
    )

    decode_topk: torch.Tensor | None = None
    index_group = self.index_group
    uses_host_cache = isinstance(index_group, _flashmla_sparse.HiSparseMLAIndexGroup)
    if uses_host_cache and num_decode_tokens > 0:
        decode_topk = topk_indices[:num_decode_tokens]

    prefill_ready = None
    if num_prefill_tokens > 0 and uses_host_cache:
        assert fp8_metadata.prefill is not None
        first_chunk = fp8_metadata.prefill.chunks[0]
        assert isinstance(index_group, _flashmla_sparse.HiSparseMLAIndexGroup)
        _, prefill_bf16_workspace, *_ = (
            _flashmla_sparse.current_workspace_manager().get_simultaneous(
                *self.workspace_specs
            )
        )
        prefill_ready = index_group.gather_fp8_prefill(
            self.index_group_index,
            kv_c_and_k_pe_cache,
            prefill_bf16_workspace[: first_chunk.chunk_tot_seqlen],
            first_chunk.block_table,
            first_chunk.workspace_starts,
            len(first_chunk.block_table),
            attn_metadata,
            first_chunk.req_start_idx,
        )

    prefill_request_ids = None
    prefill_workspace_starts = None
    has_prefill_workspace = False
    if num_prefill_tokens > 0:
        assert fp8_metadata.prefill is not None
        prefill_request_ids = fp8_metadata.prefill.request_ids
        prefill_workspace_starts = fp8_metadata.prefill.workspace_starts
        has_prefill_workspace = True

    # Convert per-request indices to global slots (decode) or workspace
    # offsets (prefill).
    # For FP8 cache: prefill uses workspace mapping (upconverted to BF16)
    # For BF16 cache: always use global cache slots (no workspace)
    # prefill_workspace_starts has been adjusted in-place per chunk so
    # prefill indices automatically come out chunk-local
    # Under PCP+DCP the decode rows are converted by the mixed-batch call
    # and the prefill rows per chunk, against the gathered workspace.
    lse: torch.Tensor | None = None
    topk_length: torch.Tensor | None = None
    kv_pages, block_stride_rows = _flashmla_sparse._fp8_kv_pages(
        kv_c_and_k_pe_cache, attn_metadata.block_size
    )
    if self.pcp_dcp_kv_gather:
        pass
    elif num_prefill_tokens == 0 and not uses_host_cache:
        topk_indices, topk_length = self._convert_logical_to_physical_topk(
            topk_indices,
            attn_metadata,
            block_stride_rows=block_stride_rows,
            return_valid_counts=True,
        )
    elif num_prefill_tokens > 0:
        topk_indices, topk_length = (
            _flashmla_sparse.triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[: topk_indices.shape[0]],
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                HAS_PREFILL_WORKSPACE=has_prefill_workspace,
                prefill_workspace_request_ids=prefill_request_ids,
                prefill_workspace_starts=prefill_workspace_starts,
                return_valid_counts=True,
            )
        )

    fp8_metadata = attn_metadata.fp8_extra_metadata
    assert isinstance(fp8_metadata, separate_prefill_decode)

    def _fp8_decode(
        q: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        assert fp8_metadata.decode is not None
        if self.pcp_dcp_kv_gather:
            # Attend this rank's KV shard; the LSE feeds the DCP merge.
            nonlocal lse
            out, lse = self._forward_fp8_kv_mixed_batch(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                attn_metadata,
                kernel_metadata=fp8_metadata.decode.kernel_metadata,
            )
            return out
        if uses_host_cache:
            return self._host_backed_fp8_decode(
                q,
                topk_indices,
                attn_metadata,
                fp8_metadata.decode.kernel_metadata,
                num_decodes,
            )
        # Reshape q: (num_decode_tokens, num_heads, head_dim)
        #         -> (num_decodes, seq_len, num_heads, head_dim)
        q = _flashmla_sparse.reshape_query_for_spec_decode(q, num_decodes)
        seq_len = q.shape[1]
        # Reshape topk_indices: (num_decode_tokens, topk)
        #                    -> (num_decodes, seq_len, topk)
        topk_indices = topk_indices.view(num_decodes, seq_len, -1)
        attn_out, _ = self._fp8_flash_mla_kernel(
            q=q,
            kv_c_and_k_pe_cache=kv_pages,
            topk_indices=topk_indices,
            kernel_metadata=fp8_metadata.decode.kernel_metadata,
        )
        # Reshape output: (num_decodes, seq_len, num_heads, head_dim_v)
        #              -> (num_decode_tokens, num_heads, head_dim_v)
        return _flashmla_sparse.reshape_attn_output_for_spec_decode(attn_out)

    # Pure decode: direct call without allocation
    if num_decode_tokens > 0 and num_prefill_tokens == 0:
        assert fp8_metadata.decode is not None
        attn_out = _fp8_decode(
            q, decode_topk if decode_topk is not None else topk_indices
        )
    else:
        _, prefill_bf16_workspace, *_, padded_out, compact_out = (
            _flashmla_sparse.current_workspace_manager().get_simultaneous(
                *self.workspace_specs
            )
        )
        # PPU MODIFICATION: begin
        # The quantized prefill kernel masks partial head tiles itself, so the
        # ShardQ branch does not need the workspace padded to a multiple of
        # prefill_padding. Unpadded, padded_out is exactly [n, h_q, 512] and
        # contiguous, which is the only shape the kernel accepts as `out`; the
        # plain branch keeps the padding because attn_out is compact_out there
        # and the kernel output still has to be copied into it.
        in_place_prefill = (
            fp8_metadata.is_shardq_local and _quantized_prefill_in_place(self)
        )
        padded_heads = (
            q.shape[1]
            if in_place_prefill
            else _flashmla_sparse.round_up(q.shape[1], self.prefill_padding)
        )
        # PPU MODIFICATION: end
        padded_out = padded_out[
            : num_mqa_tokens * padded_heads * self.kv_lora_rank
        ].view(num_mqa_tokens, padded_heads, self.kv_lora_rank)
        if fp8_metadata.is_shardq_local:
            attn_out = padded_out[:, : q.shape[1]]
        else:
            attn_out = compact_out[:num_mqa_tokens]

        if num_decode_tokens > 0:
            attn_out[:num_decode_tokens] = _fp8_decode(
                q[:num_decode_tokens],
                decode_topk
                if decode_topk is not None
                else topk_indices[:num_decode_tokens],
            )

        assert fp8_metadata.prefill is not None
        for chunk_index, chunk in enumerate(fp8_metadata.prefill.chunks):
            chunk_workspace = prefill_bf16_workspace[: chunk.chunk_tot_seqlen]
            if uses_host_cache and chunk_index > 0:
                assert isinstance(index_group, _flashmla_sparse.HiSparseMLAIndexGroup)
                prefill_ready = index_group.gather_fp8_prefill(
                    self.index_group_index,
                    kv_c_and_k_pe_cache,
                    chunk_workspace,
                    chunk.block_table,
                    chunk.workspace_starts,
                    len(chunk.block_table),
                    attn_metadata,
                    chunk.req_start_idx,
                )
            if uses_host_cache:
                assert prefill_ready is not None
                _flashmla_sparse.current_stream().wait_event(prefill_ready)
            elif self.kv_cache_dtype == "fp8_ds_mla":
                _flashmla_sparse.ops.cp_gather_and_upconvert_fp8_kv_cache(
                    kv_c_and_k_pe_cache,
                    chunk_workspace,
                    chunk.block_table,
                    chunk.workspace_starts,
                    len(chunk.block_table),
                )
            else:
                _flashmla_sparse.ops.cp_gather_and_upconvert_nvfp4_kv_cache(
                    kv_c_and_k_pe_cache.view(torch.uint8),
                    chunk_workspace,
                    chunk.block_table,
                    chunk.workspace_starts,
                    len(chunk.block_table),
                )

            chunk_q = q[chunk.tokens_slice]
            if self.pcp_dcp_kv_gather:
                chunk_workspace, chunk_topk_indices_workspace, chunk_topk_length = (
                    self._gather_prefill_chunk(
                        chunk,
                        chunk_workspace,
                        topk_indices[chunk.tokens_slice],
                        attn_metadata,
                        fp8_metadata.prefill,
                    )
                )
            else:
                chunk_topk_indices_workspace = topk_indices[chunk.tokens_slice]
                assert topk_length is not None
                chunk_topk_length = topk_length[chunk.tokens_slice]

            chunk_out, chunk_lse = self._bf16_flash_mla_kernel(
                chunk_q,
                chunk_workspace,
                chunk_topk_indices_workspace,
                chunk_topk_length,
                out=padded_out[chunk.tokens_slice],
            )
            # PPU MODIFICATION: begin
            # Once the kernel wrote into `out`, chunk_out and this slice are two
            # views of one allocation, so the 96 MiB round trip is skipped.
            chunk_dst = attn_out[chunk.tokens_slice]
            if not _skip_prefill_copy(in_place_prefill, chunk_dst, chunk_out):
                chunk_dst.copy_(chunk_out)
            # PPU MODIFICATION: end
            del chunk_out, chunk_lse

    if self.pcp_dcp_kv_gather and lse is None:
        # No decode rows: the DCP merge still expects an LSE, of no rows.
        lse = q.new_empty((0, q.shape[1]), dtype=torch.float32)
    return attn_out, lse
