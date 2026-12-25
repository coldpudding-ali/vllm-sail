# SPDX-License-Identifier: Apache-2.0
"""Python wrappers for the plugin's compiled extensions.

Phase-1 decision D2 (spec 1.8): PPU ops live under the plugin-private
namespaces ``torch.ops._ppu_C`` / ``torch.ops._ppu_moe_C`` — never under
upstream's ``_C`` / ``_moe_C`` — so the plugin installs cleanly beside a
stock vLLM wheel and can never shadow an upstream op. The HY V4 runtime
patch routes the upstream Python wrapper here on supported PPU builds.

The fork's only ``vllm/_custom_ops.py`` addition, ``ep_scatter_2_cuda``,
calls ``torch.ops._moe_C``; here it calls ``torch.ops._ppu_moe_C``.

The extensions only exist when the package was built against a PPU SDK
(``PPU_SDK`` set; see ``setup.py``). Importing this module always works —
on a CPU-only install the wrappers raise an actionable error on first call.
"""

from __future__ import annotations

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

_ext_state: dict[str, bool | None] = {"_C": None, "_moe_C": None}
_LORA_FAKES_REGISTERED = False
_HY_V4_IHC_FAKE_REGISTERED = False
_PPU_LORA_OPS = (
    "ppu_bgmv_shrink",
    "ppu_bgmv_expand_slice",
    "ppu_sgmv_shrink",
    "ppu_sgmv_expand_slice",
)


def _has_ppu_lora_ops() -> bool:
    ns = getattr(torch.ops, "_ppu_C", None)
    if ns is None:
        return False
    return all(hasattr(ns, op_name) for op_name in _PPU_LORA_OPS)


def _has_ppu_hy_v4_ihc_op() -> bool:
    ns = getattr(torch.ops, "_ppu_C", None)
    return (
        ns is not None
        and hasattr(ns, "hy_v4_ihc_boundary")
        and torch._C._dispatch_has_kernel_for_dispatch_key(
            "_ppu_C::hy_v4_ihc_boundary", "CUDA"
        )
    )


def _ihc_shape_supported(hc_mult, hidden_size, fp8_out):
    return (
        hc_mult == 4
        and 0 < hidden_size <= 8192
        and hidden_size % (512 if fp8_out else 64) == 0
    )


def _register_ppu_hy_v4_ihc_fake() -> bool:
    """Register FakeTensor impl for ``_ppu_C::hy_v4_ihc_boundary`` once."""
    global _HY_V4_IHC_FAKE_REGISTERED
    if _HY_V4_IHC_FAKE_REGISTERED:
        return True
    if not _has_ppu_hy_v4_ihc_op():
        return False

    try:

        @torch.library.register_fake("_ppu_C::hy_v4_ihc_boundary")
        def _ppu_hy_v4_ihc_boundary_fake(
            residual,
            x,
            post,
            weight,
            hc_scale,
            hc_base,
            norm_weight,
            magnitude,
            hc_eps,
            rms_eps,
            variance_eps,
            round_before_norm,
            fp8_out=False,
            post_eps=None,
        ):
            num_tokens, hc_mult, hidden = residual.shape
            if not _ihc_shape_supported(hc_mult, hidden, fp8_out):
                raise RuntimeError(
                    "hy_v4_ihc_boundary: unsupported shape for fp8_out=" + str(fp8_out)
                )
            has_post = x is not None
            if (post is not None) != has_post:
                raise RuntimeError("hy_v4_ihc_boundary: x and post go together")
            hidden_out = residual.new_empty((num_tokens, hidden))
            post_out = residual.new_empty((num_tokens, hc_mult), dtype=torch.float32)
            residual_out = residual.new_empty(
                (num_tokens if has_post else 0, hc_mult, hidden)
            )
            scale_m = ((num_tokens + 3) // 4) * 4 if fp8_out else 0
            fp8_hidden = residual.new_empty(
                (num_tokens if fp8_out else 0, hidden), dtype=torch.float8_e4m3fn
            )
            fp8_scale = (
                residual.new_empty(
                    (hidden // 512 if fp8_out else 0, scale_m), dtype=torch.int32
                )
                .transpose(0, 1)
                .narrow(0, 0, num_tokens if fp8_out else 0)
            )
            return hidden_out, post_out, residual_out, fp8_hidden, fp8_scale

    except (AttributeError, RuntimeError):
        return False

    _HY_V4_IHC_FAKE_REGISTERED = True
    return True


def _register_ppu_lora_fakes() -> bool:
    """Register FakeTensor impls under ``_ppu_C::`` once during extension init."""
    global _LORA_FAKES_REGISTERED
    if _LORA_FAKES_REGISTERED:
        return True
    if not _has_ppu_lora_ops():
        return False

    try:

        @torch.library.register_fake("_ppu_C::ppu_bgmv_shrink")
        def _ppu_bgmv_shrink_fake(
            x,
            lora_a_list,
            y_list,
            lora_indices,
            no_lora_flag_cpu,
            scale,
            add_inputs,
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_bgmv_expand_slice")
        def _ppu_bgmv_expand_slice_fake(
            x_list,
            lora_b_list,
            y,
            lora_indices,
            no_lora_flag_cpu,
            slice_offsets,
            slice_sizes,
            scale,
            add_inputs,
            cast_acc_before_add,
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_sgmv_shrink")
        def _ppu_sgmv_shrink_fake(
            x,
            lora_a_list,
            y_list,
            seg_indptr,
            seg_lens,
            lora_indices,
            token_indices_sorted,
            no_lora_flag_cpu,
            scale,
            add_inputs,
        ):
            return None

        @torch.library.register_fake("_ppu_C::ppu_sgmv_expand_slice")
        def _ppu_sgmv_expand_slice_fake(
            x_list,
            lora_b_list,
            y,
            seg_indptr,
            seg_lens,
            lora_indices,
            token_indices_sorted,
            no_lora_flag_cpu,
            slice_offsets,
            slice_sizes,
            scale,
            add_inputs,
            cast_acc_before_add,
        ):
            return None
    except (AttributeError, RuntimeError):
        return False

    _LORA_FAKES_REGISTERED = True
    return True


def _ext_loaded(name: str) -> bool:
    """Whether the named extension imported, cached per process.

    Importing registers the ops into their ``torch.ops._ppu_*`` namespaces
    as a static-initializer side effect of the shared library.
    """
    loaded = _ext_state[name]
    if loaded is None:
        try:
            importlib.import_module(f"vllm_sail.{name}")
            if name == "_C":
                _register_ppu_lora_fakes()
                _register_ppu_hy_v4_ihc_fake()
            loaded = True
        except ImportError as exc:
            logger.info(
                "vllm_sail.%s unavailable (%s); built without PPU_SDK?", name, exc
            )
            loaded = False
        _ext_state[name] = loaded
    return bool(loaded)


def ensure_lora_ops_initialized() -> bool:
    """Ensure ``_ppu_C`` Multi-LoRA schemas and FakeTensor impls are registered.

    Called during platform startup so ``torch.compile(fullgraph=True)`` never
    encounters lazy op or FakeTensor registration on the hot path. Returns
    ``False`` cleanly if ``vllm_sail._C`` is unavailable or predates the LoRA
    ops so ``PPUPlatform.get_punica_wrapper()`` can fall back safely.
    """
    try:
        if not _ext_loaded("_C") and not _has_ppu_lora_ops():
            return False
        return _register_ppu_lora_fakes()
    except (ImportError, AttributeError, RuntimeError):
        return False


def ensure_hy_v4_ihc_ops_initialized() -> bool:
    """Ensure ``_ppu_C::hy_v4_ihc_boundary`` schema and FakeTensor impl are ready.

    Fast-paths on a module bool once initialized so calling it inside a
    ``torch.compile(fullgraph=True)`` region introduces no graph breaks.
    """
    if _HY_V4_IHC_FAKE_REGISTERED:
        return True
    # Platform startup normally registers the op. A cold trace must fall back
    # without importing an extension or mutating the dispatcher.
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    try:
        if not _ext_loaded("_C") and not _has_ppu_hy_v4_ihc_op():
            return False
        return _register_ppu_hy_v4_ihc_fake()
    except (ImportError, AttributeError, RuntimeError):
        return False


def hy_v4_ihc_boundary_supported(
    hc_mult: int, hidden_size: int, *, fp8_out: bool = False
) -> bool:
    """Whether native ``_ppu_C::hy_v4_ihc_boundary`` supports the given shape."""
    return (
        _ihc_shape_supported(hc_mult, hidden_size, fp8_out)
        and ensure_hy_v4_ihc_ops_initialized()
    )


def is_available() -> bool:
    """Whether any compiled PPU extension is loaded or loadable."""
    return _ext_loaded("_C") or _ext_loaded("_moe_C")


def _require(name: str, op: str) -> None:
    if not _ext_loaded(name):
        raise RuntimeError(
            f"torch.ops._ppu{name}.{op} is unavailable: vllm_sail.{name} was "
            "not built. Rebuild vllm-sail with PPU_SDK set (see setup.py); "
            "CPU-only installs cannot run PPU kernels."
        )


def step5_uniform_random(ids, weights, generator, padding=None) -> None:
    _require("_C", "step5_uniform_random")
    torch.ops._ppu_C.step5_uniform_random(ids, weights, generator, padding)


def ep_scatter_2_cuda(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor | None,
    recv_topk_ids: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_index: torch.Tensor,
    output_tensor_scale: torch.Tensor | None,
    with_scale: bool,
) -> None:
    """Scatter EP-received tokens into expert-contiguous layout (fork's
    ``vllm._custom_ops.ep_scatter_2_cuda``, on the plugin namespace)."""
    _require("_moe_C", "ep_scatter_2_cuda")
    torch.ops._ppu_moe_C.ep_scatter_2_cuda(
        recv_x,
        recv_x_scale,
        recv_topk_ids,
        expert_start_loc,
        output_tensor,
        output_index,
        output_tensor_scale,
        with_scale,
    )


def step5_dsa_native_prefill(
    query,
    cache,
    regions,
    table,
    owners,
    positions,
    tiles,
    output,
    logical_regions,
    scale,
    query_tile=0,
) -> None:
    """Explicit API: bad metadata or a missing op raises; no implicit JIT/fallback."""
    from vllm_sail.models.step5.ops import dsa_native

    reason = dsa_native.prefill_reason(
        query,
        cache,
        regions,
        table,
        owners,
        positions,
        tiles,
        output,
        logical_regions,
        scale,
        query_tile,
    )
    if reason is not None:
        raise ValueError("native prefill unsupported: " + reason)
    op = dsa_native.compiled_op(dsa_native.prefill_op_kind(query.device))
    if op is None:
        raise RuntimeError("native prefill precompiled op is unavailable")
    op(
        query,
        cache,
        regions,
        table,
        owners,
        positions,
        tiles,
        output,
        logical_regions,
        scale,
        query_tile,
    )


def step5_dsa_native_decode(
    query,
    cache,
    regions,
    table,
    positions,
    active,
    output,
    scale,
    query_len=1,
    clear_inactive=True,
    gate=None,
) -> None:
    """Explicit decode API; the gate keeps the BF16 double-rounding semantics."""
    from vllm_sail.models.step5.ops import dsa_native

    reason = dsa_native.decode_reason(
        query, cache, regions, table, positions, active, output, scale, query_len, gate
    )
    if reason is not None:
        raise ValueError("native decode unsupported: " + reason)
    op = dsa_native.compiled_op(dsa_native.decode_op_kind(query.device))
    if op is None:
        raise RuntimeError("native decode precompiled op is unavailable")
    op(
        query,
        cache,
        regions,
        table,
        positions,
        active,
        output,
        scale,
        query_len,
        clear_inactive,
        gate,
    )


def per_token_fp8_quant_op():
    """Resolve the M890 dynamic per-token FP8 quantization kernel."""
    if _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "per_token_fp8_quant", None)
        if op is not None:
            return op
    raise RuntimeError(
        "Missing M890 operator _ppu_C.per_token_fp8_quant. "
        "Rebuild vllm_sail._C with the SAIL SDK."
    )


def per_token_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous BF16 matrix with one FP32 scale per row."""
    op = per_token_fp8_quant_op()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((x.shape[0], 1), dtype=torch.float32)
    op(x, q, scales)
    return q, scales


def step5_dsa_native_op(kind: str):
    """Prebuilt step5_dsa_native_<kind> op, or None if not loadable or registered."""
    name = "step5_dsa_native_" + kind
    op = getattr(torch.ops._ppu_C, name, None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, name, None)
    return op


def step5_dsa_fp8_prefill_op():
    """Return the optional compiled FP8 prefill op."""
    if _ext_loaded("_C"):
        return getattr(torch.ops._ppu_C, "step5_dsa_fp8_prefill", None)
    return None


def step5_dsa_selector_v2(
    scores,
    positions,
    table,
    workspace,
    regions,
    starts,
    region_block,
    page_size,
    topk,
    packed,
    threads,
    sorted=None,
) -> None:
    """Step5 selector v2 raw candidate selection (prebuilt op)."""
    _require("_C", "step5_dsa_selector_v2")
    torch.ops._ppu_C.step5_dsa_selector_v2(
        scores,
        positions,
        table,
        workspace,
        regions,
        starts,
        region_block,
        page_size,
        topk,
        packed,
        threads,
        sorted,
    )


def top_k_per_row_prefill_bf16(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    top_k: int,
) -> None:
    """BF16 top-k prefill sampler kernel (fork's ``sampler.cu`` addition,
    on the plugin namespace)."""
    _require("_C", "top_k_per_row_prefill_bf16")
    torch.ops._ppu_C.top_k_per_row_prefill_bf16(
        logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
    )


def ppu_bgmv_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_list: list[torch.Tensor],
    lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    add_inputs: bool = False,
) -> None:
    """Decode multi-LoRA shrink under ``torch.ops._ppu_C`` (fullgraph-safe)."""
    torch.ops._ppu_C.ppu_bgmv_shrink(
        x, lora_a_list, y_list, lora_indices, no_lora_flag_cpu, scale, add_inputs
    )


def ppu_bgmv_expand_slice(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y: torch.Tensor,
    lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    slice_offsets: list[int],
    slice_sizes: list[int],
    scale: float,
    add_inputs: bool = True,
    cast_acc_before_add: bool = True,
) -> None:
    """Decode multi-LoRA expand slice under ``torch.ops._ppu_C`` (fullgraph-safe)."""
    torch.ops._ppu_C.ppu_bgmv_expand_slice(
        x_list,
        lora_b_list,
        y,
        lora_indices,
        no_lora_flag_cpu,
        slice_offsets,
        slice_sizes,
        scale,
        add_inputs,
        cast_acc_before_add,
    )


def ppu_sgmv_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_list: list[torch.Tensor],
    seg_indptr: torch.Tensor,
    seg_lens: torch.Tensor,
    lora_indices: torch.Tensor,
    token_indices_sorted: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    add_inputs: bool = False,
) -> None:
    """Prefill segmented multi-LoRA shrink under ``torch.ops._ppu_C`` (fullgraph-safe)."""
    torch.ops._ppu_C.ppu_sgmv_shrink(
        x,
        lora_a_list,
        y_list,
        seg_indptr,
        seg_lens,
        lora_indices,
        token_indices_sorted,
        no_lora_flag_cpu,
        scale,
        add_inputs,
    )


def ppu_sgmv_expand_slice(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y: torch.Tensor,
    seg_indptr: torch.Tensor,
    seg_lens: torch.Tensor,
    lora_indices: torch.Tensor,
    token_indices_sorted: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    slice_offsets: list[int],
    slice_sizes: list[int],
    scale: float,
    add_inputs: bool = True,
    cast_acc_before_add: bool = True,
) -> None:
    """Prefill segmented multi-LoRA expand slice under ``torch.ops._ppu_C`` (fullgraph-safe)."""
    torch.ops._ppu_C.ppu_sgmv_expand_slice(
        x_list,
        lora_b_list,
        y,
        seg_indptr,
        seg_lens,
        lora_indices,
        token_indices_sorted,
        no_lora_flag_cpu,
        slice_offsets,
        slice_sizes,
        scale,
        add_inputs,
        cast_acc_before_add,
    )


@torch.compiler.assume_constant_result
def _row_quant_available() -> bool:
    from vllm_sail.utils.deep_gemm import is_ppu_15

    return (
        is_ppu_15()
        and _ext_loaded("_C")
        and hasattr(torch.ops._ppu_C, "row_quant_fp8_out")
    )


def can_row_quant(x: torch.Tensor, *, fused: bool = False) -> bool:
    divisor = 2 if fused else 1
    return (
        x.device.type == "cuda"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and x.shape[0] <= 2**31 - 1
        and 0 < x.shape[1] <= 8192 * divisor
        and x.shape[1] % (16 * divisor) == 0
        and _row_quant_available()
    )


def row_quant_fp8(x, scale_ub=None, *, swiglu_limit=None):
    _require("_C", "row_quant_fp8_out")
    width = x.shape[1] if swiglu_limit is None else x.shape[1] // 2
    quant = x.new_empty((x.shape[0], width), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((x.shape[0], 1), dtype=torch.float32)
    torch.ops._ppu_C.row_quant_fp8_out(x, scale_ub, swiglu_limit, quant, scales)
    return quant, scales


def hy_v4_ihc_boundary(
    residual: torch.Tensor,
    x: torch.Tensor | None,
    post: torch.Tensor | None,
    weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    magnitude: float,
    hc_eps: float,
    rms_eps: float,
    variance_eps: float,
    round_before_norm: bool = False,
    fp8_out: bool = False,
    post_eps: float | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor] | None,
]:
    """HY V4 iHC boundary under ``torch.ops._ppu_C`` (fullgraph-safe)."""
    hidden, post_out, residual_out, q, s = torch.ops._ppu_C.hy_v4_ihc_boundary(
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        magnitude,
        hc_eps,
        rms_eps,
        variance_eps,
        round_before_norm,
        fp8_out,
        post_eps,
    )
    return (
        residual_out if x is not None else residual,
        hidden,
        post_out,
        (q, s) if fp8_out else None,
    )
