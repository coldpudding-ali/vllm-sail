# ruff: noqa: E731, W291, W293, UP037
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""PPU PLA GDN decode, MTP and prefill routing with Triton fallback."""

from __future__ import annotations

import sys
from importlib import import_module

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import PATCH_MARKER, original_of, patch

_META = dict(
    reason="PPU GDN uses PLA for supported decode/prefill layouts and Triton for other shapes.",
    remove_when="GDN exposes platform backend registration for PLA prefill and recurrent kernels.",
)

_WARMUP_META = dict(
    reason=(
        "The PLA prefill backend allocates its full-batch staging buffers on the "
        "first forward, after the profile run already sized the KV cache, so the "
        "default T=64 single-sequence warmup never measures that peak."
    ),
    remove_when=(
        "The PLA prefill backend sizes its buffers from the KV budget or upstream "
        "profiles a full decode batch."
    ),
)


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # PPU MODIFICATION: begin
    from vllm_sail.attention.pla_decode import get_sail_cuda_pla_k_last_packed

    # PPU MODIFICATION: end
    B, H, HV, K, V = validate_packed_decode_inputs(
        mixed_qkv, a, b, A_log, dt_bias, initial_state, out, ssm_state_indices
    )
    dev = mixed_qkv.device

    BK = triton.next_power_of_2(K)
    if triton.cdiv(K, BK) != 1:
        raise ValueError(
            f"Packed decode kernel only supports NK=1 (got K={K}, BK={BK})."
        )
    BV = min(triton.next_power_of_2(V), 32)
    if (
        K == V == 128
        # PPU MODIFICATION: begin
        and not current_platform.is_ppu()
        # PPU MODIFICATION: end
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100, device_id=dev.index)
    ):
        # Tuned on GB300; validated on GB200 and with 148 SMs.
        # MRv2 decode warmup/graph capture compiles the reachable BV variants.
        if B * HV <= 64:
            BV = 4
        elif initial_state.dtype == torch.float32:
            BV = 8
    elif (
        K == V == 128
        and initial_state.dtype == torch.float32
        # PPU MODIFICATION: begin
        and not current_platform.is_ppu()
        # PPU MODIFICATION: end
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90, device_id=dev.index)
    ):
        # Tuned on H200: with an FP32 state BV=4 is fastest at every measured shape.
        # No BF16-state tile wins everywhere on SM90, so BF16 keeps 32.
        BV = 4
    num_stages = 3
    num_warps = 1

    stride_mixed_qkv_tok = mixed_qkv.stride(0)
    stride_a_tok = a.stride(0)
    stride_b_tok = b.stride(0)
    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = initial_state.stride(0)
    stride_indices_seq = ssm_state_indices.stride(0)

    NV = triton.cdiv(V, BV)
    # CUDA limits grid Y/Z dimensions to 65535.
    split_batch_head_grid = B * HV > 65535
    grid = (NV, HV, B) if split_batch_head_grid else (NV, B * HV)
    # PPU MODIFICATION: begin

    # PLA checks activation dtype independently of the FP32 or BF16 state
    # pool. Direct FLA callers bypass the layer's backend selection.
    cuda_k_last_packed = get_sail_cuda_pla_k_last_packed()
    if (
        cuda_k_last_packed is not None
        and mixed_qkv.dtype in (torch.float16, torch.bfloat16)
        and initial_state.dtype in (torch.float32, torch.bfloat16)
        and ssm_state_indices.dtype == torch.int32
        and B > 0
        and K == 128
        and V == 128
    ):
        out = cuda_k_last_packed(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            1.0,  # softplus_beta, matching the Triton kernel
            20.0,  # softplus_threshold, matching SOFTPLUS_THRESHOLD
            scale,
            initial_state,
            ssm_state_indices,
            out,
            use_qk_l2norm_in_kernel,
            torch.arange(B + 1, device=a.device, dtype=torch.int32),
            False,  # is_kda
            False,  # is_sglang: vLLM reserves slot 0 (NULL_BLOCK_ID), unlike
            # sglang whose PAD_SLOT_ID is -1 with slot 0 a valid row.
        )
        return out, initial_state

    # PPU MODIFICATION: end
    fused_recurrent_gated_delta_rule_packed_decode_kernel[grid](
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0=initial_state,
        ht=initial_state,
        ssm_state_indices=ssm_state_indices,
        scale=scale,
        stride_mixed_qkv_tok=stride_mixed_qkv_tok,
        stride_a_tok=stride_a_tok,
        stride_b_tok=stride_b_tok,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        SPLIT_BATCH_HEAD_GRID=split_batch_head_grid,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, initial_state


fused_recurrent_gated_delta_rule_packed_decode = patch(
    "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
    "fused_recurrent_gated_delta_rule_packed_decode",
    allow_missing=False,
    **_META,
)(
    bind_body(
        fused_recurrent_gated_delta_rule_packed_decode,
        import_module("vllm.third_party.flash_linear_attention.ops.fused_recurrent"),
    )
)

for _consumer in (
    "vllm.third_party.flash_linear_attention.ops",
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
):
    _module = sys.modules.get(_consumer)
    _original = getattr(fused_recurrent_gated_delta_rule_packed_decode, PATCH_MARKER)[
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode"
    ]
    if (
        _module is not None
        and getattr(_module, "fused_recurrent_gated_delta_rule_packed_decode", None)
        is _original
    ):
        patch(_consumer, "fused_recurrent_gated_delta_rule_packed_decode", **_META)(
            fused_recurrent_gated_delta_rule_packed_decode
        )


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    beta_scale: float = 1.0,
):
    """
    Fused triton implementation of sigmoid gating delta rule update.
    This function uses a single fused kernel that combines both sigmoid gating
    computation and the recurrent delta rule update for better performance.
    """
    # PPU MODIFICATION: begin
    from vllm_sail.attention.pla_decode import get_sail_cuda_pla_k_last

    # PPU MODIFICATION: end
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 3
    num_warps = 4

    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]}"
            f" when using `cu_seqlens`. Please flatten variable-length"
            f" inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    # PPU MODIFICATION: begin

    # A single branch routes both decode modes to PLA:
    # - Non-spec decode (1D indices, num_accepted_tokens is None): uses the
    #   fast decode path (T=1) with direct state write-back
    #   (disable_state_update=False).
    # - Spec decode / MTP (2D indices, num_accepted_tokens is a tensor):
    #   uses the MTP_VERIFY path with per-timestep state writes to the 2D
    #   ssm_state_indices slots and disable_state_update=True to skip the
    #   redundant final write-back (per-timestep writes already cover all
    #   slots, matching the Triton kernel's INPLACE_FINAL_STATE behavior).
    # Unsatisfied calls fall back to Triton.
    cuda_k_last = get_sail_cuda_pla_k_last()
    is_spec = num_accepted_tokens is not None
    if (
        cuda_k_last is not None
        and beta_scale == 1.0
        and inplace_final_state
        and initial_state is not None
        and (
            initial_state.dtype == torch.float32
            or (not is_kda and initial_state.dtype == torch.bfloat16)
        )
        and ssm_state_indices is not None
        and ssm_state_indices.dtype == torch.int32
        and (
            not is_spec
            or (
                ssm_state_indices.ndim == 2 and num_accepted_tokens.dtype == torch.int32
            )
        )
        and (cu_seqlens is None or cu_seqlens.dtype == torch.int32)
        and N > 0
        and K == 128
        and V == 128
    ):
        # Mixed batches pass decode-only offsets but keep the prefill rows
        # in the block table. Give both kernels just the active prefix.
        per_sequence_slots = not is_kda and not is_spec and (
            ssm_state_indices.ndim == 1
            or (ssm_state_indices.ndim == 2 and ssm_state_indices.shape[1] == 1)
        )
        if per_sequence_slots and ssm_state_indices.shape[0] > N:
            ssm_state_indices = ssm_state_indices.contiguous()[:N]

        # Triton writes one slot per token. A short table cannot cover all
        # requests, and speculative decoding needs distinct slots per token.
        unsafe_gdn_slots = not is_kda and (
            ssm_state_indices.shape[0] < N
            or (
                not per_sequence_slots
                and (
                    ssm_state_indices.ndim != 2
                    or ssm_state_indices.shape[1] < 2
                    or ssm_state_indices.stride(1) == 0
                )
            )
        )
        # KDA has a separate kernel contract. For GDN, check the actual
        # activations even when the caller bypasses layer initialization.
        if is_kda or (
            q.dtype in (torch.float16, torch.bfloat16) and q.dtype == k.dtype == v.dtype
        ):
            try:
                o_cuda = cuda_k_last(
                    A_log,
                    a.contiguous(),
                    dt_bias,
                    beta,
                    threshold,
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    b.contiguous(),
                    initial_state,
                    ssm_state_indices,
                    scale,
                    use_qk_l2norm_in_kernel,
                    cu_seqlens,
                    is_kda,
                    is_spec,  # disable_state_update: True for spec decode (per-timestep
                    # writes to 2D slots already cover all state updates; skip
                    # redundant final write-back), False for non-spec decode
                    # (fast decode path writes state directly).
                    None,  # intermediate_states_buffer (vLLM uses main state pool)
                    None,  # intermediate_state_indices
                    num_accepted_tokens,  # cache_steps_or_num_accept: None for non-spec
                    # (no accepted tokens), tensor for spec decode
                    None,  # retrieve_parent_token (vLLM does not use eagle tree)
                    None,  # lower_bound (KDA-only)
                    False,  # is_sglang: vLLM reserves slot 0 (NULL_BLOCK_ID), unlike
                    # sglang whose PAD_SLOT_ID is -1 with slot 0 a valid row.
                )
                return o_cuda, initial_state
            except RuntimeError as exc:
                # PLA detects a missing instantiation before launch, so the
                # in-place state is still safe to reuse. Propagate other failures.
                if "No kernel instantiation" not in str(exc) or unsafe_gdn_slots:
                    raise
                if is_kda and T > 1:
                    # KDA advances `a` by HV rather than HV * K on a sequence's
                    # second token, so a multi-token sequence is wrong regardless
                    # of the index table. Fall back only when every sequence holds
                    # <= 1 token; the per-sequence counts are not known during
                    # capture, so re-raise there instead of a host-side reduction.
                    if cu_seqlens is None or torch.cuda.is_current_stream_capturing():
                        raise
                    cu_seqlens = cu_seqlens.contiguous()
                    if cu_seqlens.diff().amax().item() > 1:
                        raise
        elif unsafe_gdn_slots:
            raise ValueError("GDN state indices cannot safely cover the Triton update")

        # Both a dtype bypass and a PLA miss need the same Triton layout.
        if per_sequence_slots:
            # Repeat the final slot without reading device lengths during capture.
            if ssm_state_indices.ndim == 1:
                ssm_state_indices = ssm_state_indices[:, None]
            ssm_state_indices = ssm_state_indices.expand(N, T).contiguous()
        elif not is_kda:
            # Triton writes at row_start + token, ignoring the token stride.
            ssm_state_indices = ssm_state_indices.contiguous()
    # PPU MODIFICATION: end

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        BETA_SCALE=beta_scale,
        IS_KDA=is_kda,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, final_state


fused_sigmoid_gating_delta_rule_update = patch(
    "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
    "fused_sigmoid_gating_delta_rule_update",
    allow_missing=False,
    **_META,
)(
    bind_body(
        fused_sigmoid_gating_delta_rule_update,
        import_module(
            "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating"
        ),
    )
)

for _consumer in (
    "vllm.third_party.flash_linear_attention.ops",
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
):
    _module = sys.modules.get(_consumer)
    _original = getattr(fused_sigmoid_gating_delta_rule_update, PATCH_MARKER)[
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update"
    ]
    if (
        _module is not None
        and getattr(_module, "fused_sigmoid_gating_delta_rule_update", None)
        is _original
    ):
        patch(_consumer, "fused_sigmoid_gating_delta_rule_update", **_META)(
            fused_sigmoid_gating_delta_rule_update
        )


# PPU MODIFICATION: begin
def _pla_prefill_supported(vllm_config: VllmConfig) -> bool:
    """Check whether the pla FlashQLA prefill kernel can run here.

    The resolver applies the ``VLLM_SAIL_USE_PLA`` and PPU platform gates and
    returns ``None`` when the kernel is unusable. FlashQLA additionally
    requires head dims of 128 and instantiates a fixed set of per-rank
    (num_v_heads, num_k_heads) configs, so validate the TP-sharded head counts
    against its whitelist before selecting the backend.
    """
    # PPU MODIFICATION: begin
    from vllm_sail.attention.pla_prefill import (
        get_sail_cuda_pla_prefill_fwd,
        get_sail_cuda_pla_prefill_head_configs,
    )

    # PPU MODIFICATION: end
    if get_sail_cuda_pla_prefill_fwd() is None:
        return False
    hf_cfg = vllm_config.model_config.hf_text_config
    head_k_dim = getattr(hf_cfg, "linear_key_head_dim", None)
    head_v_dim = getattr(hf_cfg, "linear_value_head_dim", None)
    num_k_heads = getattr(hf_cfg, "linear_num_key_heads", None)
    num_v_heads = getattr(hf_cfg, "linear_num_value_heads", None)
    if head_k_dim != 128 or head_v_dim != 128:
        return False
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    if num_k_heads is None or num_v_heads is None:
        return False

    return (
        num_v_heads // tp_size,
        num_k_heads // tp_size,
    ) in get_sail_cuda_pla_prefill_head_configs()


# PPU MODIFICATION: end

_pla_prefill_supported = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "_pla_prefill_supported",
    allow_missing=True,
    **_META,
)(
    bind_body(
        _pla_prefill_supported,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)


def _resolve_gdn_prefill_backend(
    vllm_config: VllmConfig,
    # PPU MODIFICATION: begin
) -> tuple[
    str, Literal["triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip", "pla"]
]:
    # PPU MODIFICATION: end
    """Resolve GDN prefill backend.

    The SYCL kernel is chosen when `requested in ["sycl", "auto"]`, the
    platform is XPU and `_xpu_C::gdn_attention` is built. Unlike the other
    backends it is a fused whole-layer op, so selecting it also replaces the
    conv1d and decode kernels, not just prefill.

    FlashInfer's GDN prefill kernel is chosen when:
    * `requested in ["flashinfer", "auto"]`;
    * `platform == cuda`;
    * `head_k_dim == head_v_dim == 128`;
    * one of the following:
      - Hopper (SM90);
      - Blackwell (SM10.x) with `head_k_dim == 128`, `cuda_runtime >= 13`;
      - Blackwell (SM12.x) with `head_k_dim == 128`, `cuda_runtime >= 13`;
      - SM8.x.

    In-tree CuteDSL GDN prefill kernel is chosen when:
    * "cutedsl" is requested; (opt-in only)
    * Blackwell (SM10.x or SM11.x) with `head_k_dim == 128`,
      `cuda_runtime >= 13`;

    AITER FlyDSL GDN prefill kernels are chosen when:
    * "aiter_flydsl" is requested, or "auto" is requested on gfx942/gfx950;
    * ROCm AITER exposes the optimized VK prefill API and FlyDSL kernels;
    * the model uses BF16 activations with `head_k_dim == head_v_dim == 128`.

    The HIP GDN prefill kernel is chosen when:
    * "hip" is requested on RDNA3.5 (gfx1150-gfx1153), or "auto" on gfx1151;
    * the build includes `_rocm_C.rdna35_gdn_chunked`;
    * the model uses BF16 or FP16 activations with
      `head_k_dim == head_v_dim == 128`.
    # PPU MODIFICATION: begin

    The PPU pla (FlashQLA) CUDA kernel is chosen when:
    * ``requested in ["pla", "auto"]``;
    * ``platform == ppu``;
    * ``VLLM_SAIL_USE_PLA`` is enabled (the default) and the ``pla`` package is
      importable;
    * head dims are 128 and the TP-sharded head counts are supported.
    # PPU MODIFICATION: end
    """
    additional_config = vllm_config.additional_config
    backend_cfg = (
        additional_config.get("gdn_prefill_backend", "auto")
        if isinstance(additional_config, dict)
        else "auto"
    )
    backend = str(backend_cfg).strip().lower()

    if backend == "sycl" and not current_platform.is_xpu():
        raise ValueError("GDN prefill backend 'sycl' is only supported on XPU.")

    if current_platform.is_xpu():
        if getattr(
            vllm_config.model_config.hf_text_config, "linear_allow_neg_eigval", False
        ):
            if backend == "sycl":
                raise ValueError("The SYCL GDN kernel does not support scaled beta.")
            return backend, "triton"
        if backend in ("auto", "sycl") and xpu_gdn_kernel_available():
            return backend, "sycl"
        if backend == "sycl":
            raise ValueError(
                "GDN prefill backend 'sycl' was requested but "
                "torch.ops._xpu_C.gdn_attention is not available. Rebuild "
                "vllm-xpu-kernels with VLLM_GDN_ENABLED."
            )
        return backend, "triton"

    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )
    head_v_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_value_head_dim", None
    )

    if current_platform.is_rocm():
        if backend == "aiter_flydsl":
            if not rocm_aiter_ops.is_gdn_flydsl_prefill_available():
                raise RuntimeError(
                    "GDN prefill backend 'aiter_flydsl' was requested but the "
                    "AITER FlyDSL prefill kernels are not importable. Check "
                    "that VLLM_ROCM_USE_AITER=1, that this is a CDNA 3 or "
                    "newer GPU, and that the installed AITER exports them."
                )
            reasons = _aiter_flydsl_unsupported_reasons(
                vllm_config, head_k_dim, head_v_dim
            )
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'aiter_flydsl' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "aiter_flydsl"
        if backend == "hip":
            if not is_hip_gdn_available():
                raise RuntimeError(
                    "GDN prefill backend 'hip' was requested but "
                    "_rocm_C.rdna35_gdn_chunked is unavailable. It is built "
                    "and registered only for RDNA3.5 (gfx1150-gfx1153)."
                )
            reasons = _hip_gdn_unsupported_reasons(vllm_config, head_k_dim, head_v_dim)
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'hip' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "hip"
        if backend == "auto":
            from vllm.platforms.rocm import on_gfx1151, on_mi3xx

            if (
                on_mi3xx()
                and not _aiter_flydsl_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and rocm_aiter_ops.is_gdn_flydsl_prefill_available()
            ):
                return backend, "aiter_flydsl"
            if (
                on_gfx1151()
                and not _hip_gdn_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and is_hip_gdn_available()
            ):
                return backend, "hip"
        return backend, "triton"

    if backend in ("aiter_flydsl", "hip"):
        raise RuntimeError(
            f"GDN prefill backend '{backend}' was requested but it is a ROCm "
            f"backend and the current platform is {current_platform.device_name}."
        )

    if not current_platform.is_cuda():
        return backend, "triton"

    if envs.VLLM_BATCH_INVARIANT and backend not in ("auto", "triton", "flashinfer"):
        # FLA and FlashInfer (without context parallelism) chunk each request on
        # its own; CuteDSL is not covered.
        logger.warning_once(
            "VLLM_BATCH_INVARIANT=1 replaces the requested GDN prefill backend "
            "'%s' with 'triton'.",
            backend,
        )
        return backend, "triton"

    # PPU MODIFICATION: begin
    if current_platform.is_ppu():
        if (
            not envs.VLLM_BATCH_INVARIANT
            and backend in ("pla", "auto")
            and _pla_prefill_supported(vllm_config)
        ):
            return backend, "pla"
        return backend, "triton"
    # PPU MODIFICATION: end

    supports_flashinfer = False
    supports_cutedsl = False

    if current_platform.is_device_capability(90):
        supports_flashinfer = head_k_dim == head_v_dim == 128
    elif (
        current_platform.is_device_capability_family(100)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_flashinfer = head_v_dim == 128
        supports_cutedsl = True
    elif (
        current_platform.is_device_capability_family(110)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_cutedsl = True
    elif (
        current_platform.is_device_capability_family(120)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        # The in-tree CuteDSL kernel targets SM100/SM110 only, so it stays off here.
        supports_flashinfer = head_v_dim == 128
    elif current_platform.is_device_capability_family(80) and head_k_dim == 128:
        supports_flashinfer = head_v_dim == 128

    if backend in ["flashinfer", "auto"] and supports_flashinfer:
        return backend, "flashinfer"
    if backend == "cutedsl" and supports_cutedsl:
        return backend, "cutedsl"
    return backend, "triton"


_resolve_gdn_prefill_backend = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "_resolve_gdn_prefill_backend",
    allow_missing=False,
    **_META,
)(
    bind_body(
        _resolve_gdn_prefill_backend,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)


def _log_gdn_backend_decision(
    vllm_config: VllmConfig,
    requested_backend: str,
    active_backend: str,
) -> None:
    """Log the GDN prefill backend choice in the attention-selector style."""
    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )

    if current_platform.is_cpu():
        logger.info_once(
            "Using %s GDN prefill kernel (head_k_dim=%s).",
            "CPU",
            head_k_dim,
        )
        return
    elif current_platform.is_xpu():
        return

    chosen = {
        "flashinfer": "FlashInfer",
        "cutedsl": "CuteDSL",
        "aiter_flydsl": "AITER FlyDSL",
        "hip": "HIP",
        # PPU MODIFICATION: begin
        "pla": "PLA FlashQLA",
        # PPU MODIFICATION: end
        "triton": "Triton/FLA",
        "sycl": "SYCL",
    }[active_backend]
    logger.info_once(
        "Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).",
        chosen,
        requested_backend,
        head_k_dim,
    )
    if active_backend == "flashinfer" and current_platform.is_device_capability(90):
        logger.warning_once(
            "FlashInfer GDN prefill is JIT-compiled; first run may take a "
            "while. Set --gdn-prefill-backend triton to skip JIT.",
        )


_log_gdn_backend_decision = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "_log_gdn_backend_decision",
    allow_missing=False,
    **_META,
)(
    bind_body(
        _log_gdn_backend_decision,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)


# PPU MODIFICATION: begin
@patch(
    "vllm.v1.attention.backends.gdn_attn",
    "GDNAttentionMetadataBuilder._build_chunk_metadata",
    reason="PLA needs host query offsets to avoid a device read during graph capture.",
    remove_when="GDN passes host prefill offsets directly to the chunk kernel.",
)
def _build_chunk_metadata(
    self,
    prefill_query_start_loc: torch.Tensor,
    prefill_query_start_loc_cpu: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices, offsets = _upstream_build_chunk_metadata(
        self, prefill_query_start_loc, prefill_query_start_loc_cpu, device
    )
    if self.gdn_prefill_backend == "pla":
        from vllm_sail.attention.pla_prefill import pla_prefill_supports_raw_cu_seqlens

        if pla_prefill_supports_raw_cu_seqlens():
            # vLLM has already removed any recurrent decodes and rebased the
            # prefill offsets. Snapshot them once on the per-batch chunk tensor
            # passed unchanged to every layer, not on a reusable input buffer.
            offsets._sail_raw_cu_seqlens = tuple(prefill_query_start_loc_cpu.tolist())
    return indices, offsets


_upstream_build_chunk_metadata = original_of(
    _build_chunk_metadata,
    "vllm.v1.attention.backends.gdn_attn.GDNAttentionMetadataBuilder._build_chunk_metadata",
)


def forward_pla(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    core_attn_out: torch.Tensor | None = None,
    aiter_prefill_metadata: object | None = None,
):
    # PPU MODIFICATION: begin
    from vllm_sail.attention.pla_prefill import get_sail_cuda_pla_prefill_fwd

    # PPU MODIFICATION: end
    assert not use_qk_l2norm_in_kernel, (
        "The pla prefill backend expects l2-normalized q/k; run "
        "fused_post_conv_prep with apply_l2norm=True."
    )

    q = q.squeeze(0).contiguous()
    k = k.squeeze(0).contiguous()
    v = v.squeeze(0).contiguous()
    g = g.squeeze(0).to(torch.float32).contiguous()
    beta = beta.squeeze(0).to(torch.float32).contiguous()
    # pla expects [N, H, DK, DV] fp32 while vLLM stores [N, H, DV, DK].
    # A cold start passes None, which pla accepts and zero-initializes
    # internally, so it must not be transposed.
    state = (
        initial_state.transpose(-1, -2)
        .contiguous()
        .to(torch.float32, non_blocking=True)
        if initial_state is not None
        else None
    )

    pla_chunk_gated_delta_rule_fwd = get_sail_cuda_pla_prefill_fwd()
    raw_cu = getattr(chunk_offsets, "_sail_raw_cu_seqlens", None)
    _, _, o, _, final_state = pla_chunk_gated_delta_rule_fwd(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        g.unsqueeze(0),
        beta.unsqueeze(0),
        scale=None,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        **({"raw_cu_seqlens": raw_cu} if raw_cu is not None else {}),
    )
    if final_state is not None:
        # MRv2 scatter_states copies each [H, DV, DK] row as a flat span;
        # the layout transpose back to [N, H, DV, DK] must be materialized.
        final_state_t = final_state.transpose(-1, -2)
        # PPU MODIFICATION: begin
        # Reuse the transposed staging buffer instead of allocating a fresh
        # full-batch tensor on every decode step; only the copy writes.
        # Every guard has to hold on the steady-state replay: the kernel has
        # returned, so ``state`` is ours to write into only when it does not
        # alias the caller's ``initial_state`` or the kernel output; the
        # layouts must match; and graph capture must see a fresh allocation.
        # PLA is selected only for ``head_k_dim == head_v_dim == 128``, so
        # equal numel means equal shape.
        # Stay inline: ``bind_body`` rebinds this body's ``__globals__`` to the
        # upstream module, where patch-module helpers are not visible.
        state_ptr = (
            state.untyped_storage().data_ptr() if state is not None else None
        )
        if (
            state is not None
            and state.dtype == final_state_t.dtype
            and state.is_contiguous()
            and state.numel() == final_state_t.numel()
            and state_ptr != final_state.untyped_storage().data_ptr()
            and (
                initial_state is None
                or state_ptr != initial_state.untyped_storage().data_ptr()
            )
            and not torch.cuda.is_current_stream_capturing()
        ):
            final_state = state.view(final_state_t.shape)
            final_state.copy_(final_state_t)
        else:
            final_state = final_state_t.contiguous()
        # PPU MODIFICATION: end
    if core_attn_out is not None:
        o_flat = o.reshape(-1)
        co_flat = core_attn_out.reshape(-1)
        co_flat[: o_flat.numel()].copy_(o_flat)
    return o, final_state


# PPU MODIFICATION: end

forward_pla = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "ChunkGatedDeltaRule.forward_pla",
    allow_missing=True,
    **_META,
)(
    bind_body(
        forward_pla,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)


def _build_warmup_prefill_kernels(pla_sized_warmup_done: list):
    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        """Warm up GDN prefill kernels during V1 profiling.

        During V1 profile runs, ``_forward_core`` returns early because
        ``attn_metadata`` is ``None``, so the autotuned kernels used by
        ``chunk_gated_delta_rule`` (e.g. ``solve_tril``,
        ``chunk_scaled_dot_kkt``) are never invoked.  After profiling,
        vLLM allocates KV cache using most of the remaining GPU memory.
        When the first real inference triggers the autotuner it OOMs
        because there is not enough memory left for benchmarking.

        This method runs minimal forward passes through
        ``chunk_gated_delta_rule`` with small dummy tensors to force
        autotuning while GPU memory is still plentiful.  The autotuner
        results are cached globally, so only the first layer incurs
        actual benchmarking cost.

        All kernels including ``chunk_fwd_kernel_o`` now use a fixed
        ``BT = chunk_size`` (64).  A single warmup pass with T = 64
        is sufficient to populate the autotuner cache.

        The decode path uses ``gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule``
        which has fixed kernel parameters (no autotuning), so only the
        prefill (chunked) path needs warming up.
        """
        if self._prefill_kernels_warmed_up:
            return
        self._prefill_kernels_warmed_up = True
        if self._exports_checkpoints:
            # Size the workspace while profiling; it is locked afterwards.
            current_workspace_manager().get_simultaneous(self._checkpoint_buffer_spec)

        device = qkv_or_qkvz.device
        dtype = qkv_or_qkvz.dtype
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        _, state_dtype = self.get_state_dtype()

        # PPU MODIFICATION: begin
        # T = FLA_CHUNK_SIZE (64) is sufficient only for the non-PLA backends,
        # whose kernels are keyed by BT = chunk_size. The PLA prefill allocates
        # its full-batch staging buffers on the first forward, so profiling has
        # to run the shape serving will use. One prompt spans decode_query_len
        # + 1 tokens so the batch cannot be classified as uniform decode
        # (model_runner.py:446-454), and the request count fills the scheduler
        # token budget with room for speculative draft slots, mirroring
        # `_cap_num_warmup_reqs` (vllm/v1/worker/gpu/warmup.py) and the
        # uniform-decode cap `num_tokens // decode_query_len`
        # (model_runner.py:911-914).
        decode_query_len = self.vllm_config.uniform_decode_query_len
        prompt_len = decode_query_len + 1
        pla_sized = (
            self.gdn_prefill_backend == "pla" and not pla_sized_warmup_done[0]
        )
        if pla_sized:
            scheduler = self.vllm_config.scheduler_config
            spec_config = self.vllm_config.speculative_config
            num_draft_slots = (
                spec_config.max_num_new_slots_for_drafting
                if spec_config is not None
                else 0
            )
            warmup_seqs = max(
                1,
                min(
                    scheduler.max_num_seqs,
                    scheduler.max_num_batched_tokens
                    // (max(prompt_len, decode_query_len) + num_draft_slots),
                ),
            )
            T = warmup_seqs * prompt_len
        else:
            warmup_seqs = 1
            T = FLA_CHUNK_SIZE
        # PPU MODIFICATION: end

        # All kernels use BT = chunk_size, so a single pass with T = chunk_size
        # is sufficient to populate every autotuner cache. Mirror the real
        # prefill path here: build q/k/v/g/beta via fused_post_conv_prep and
        # then run chunk_gated_delta_rule with in-kernel L2 norm disabled.
        dummy_mixed_qkv = torch.randn(
            T, qkv_or_qkvz.shape[-1] - v_dim, device=device, dtype=dtype
        )
        dummy_a = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        dummy_b = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=dummy_mixed_qkv,
            a=dummy_a,
            b=dummy_b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
        # PPU MODIFICATION: begin
        state = torch.zeros(
            warmup_seqs,
            num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            device=device,
            dtype=state_dtype,
        )
        # PPU MODIFICATION: end
        cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)
        # PPU MODIFICATION: begin
        if pla_sized:
            # One segment per warmup prompt so every request sees prompt_len.
            cu_seqlens = torch.arange(
                0, T + 1, prompt_len, device=device, dtype=torch.int32
            )
        # PPU MODIFICATION: end

        # CuteDSL kernels require metadata
        chunk_indices = None
        chunk_offsets = None
        aiter_prefill_metadata = None
        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, T)
        elif self.gdn_prefill_backend == "aiter_flydsl":
            aiter_prefill_metadata = rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                [T],
                cu_seqlens=cu_seqlens,
            )

        try:
            self.chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=False,
                aiter_prefill_metadata=aiter_prefill_metadata,
            )
            if self.gdn_prefill_backend == "flashinfer":
                self._warmup_flashinfer_prefill_variants(q, k, v, g, beta, state)
            # PPU MODIFICATION: begin
            if pla_sized:
                pla_sized_warmup_done[0] = True
            # PPU MODIFICATION: end
        except Exception:
            # PPU MODIFICATION: begin
            if pla_sized:
                # The sized PLA peak has to enter the profiled budget;
                # swallowing the failure would hand the same OOM to the first
                # inference, after the KV cache is already allocated. The gate
                # stays unset for the next process.
                raise
            # PPU MODIFICATION: end
            logger.warning(
                "GDN prefill kernel warmup (T=%d) failed for "
                "layer %s. First inference may OOM due to "
                "autotuner.",
                T,
                self.prefix,
                exc_info=True,
            )
        else:
            # PPU MODIFICATION: begin
            if pla_sized:
                logger.info(
                    "GDN PLA sized prefill warmup completed for layer %s "
                    "(seqs=%d, prompt_len=%d, T=%d); the profiled peak now "
                    "covers the PLA full-batch prefill buffers.",
                    self.prefix,
                    warmup_seqs,
                    prompt_len,
                    T,
                )
            # PPU MODIFICATION: end
            logger.debug(
                "GDN prefill kernel warmup (T=%d) completed for layer %s",
                T,
                self.prefix,
            )
        finally:
            del (
                dummy_mixed_qkv,
                q,
                k,
                v,
                dummy_a,
                dummy_b,
                g,
                beta,
                state,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                aiter_prefill_metadata,
            )

        torch.accelerator.empty_cache()

    return _warmup_prefill_kernels


_warmup_prefill_kernels = _build_warmup_prefill_kernels([False])

_warmup_prefill_kernels = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._warmup_prefill_kernels",
    allow_missing=True,
    **_WARMUP_META,
)(
    bind_body(
        _warmup_prefill_kernels,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)


def __init__(self) -> None:
    # PPU MODIFICATION: begin
    super(ChunkGatedDeltaRule, self).__init__()
    # PPU MODIFICATION: end
    vllm_config = get_current_vllm_config()
    backend, active_backend = _resolve_gdn_prefill_backend(vllm_config)
    self.gdn_prefill_backend = active_backend

    # PPU MODIFICATION: begin
    if backend in ("flashinfer", "cutedsl", "pla") and (active_backend != backend):
        # PPU MODIFICATION: end
        logger.warning_once(
            "GDN prefill backend '%s' is selected but cannot use this "
            "kernel on the current platform. Falling back to Triton/FLA.",
            backend,
        )
    _log_gdn_backend_decision(vllm_config, backend, active_backend)

    # On XPU "sycl" bypasses this module entirely (fused whole-layer op),
    # so the chunked prefill path stays on Triton/FLA.

    # FlyDSL runs the Triton/FLA prefill on steps that carry a checkpoint.
    if use_cdna3_launchers and (
        active_backend == "triton"
        or (
            active_backend == "aiter_flydsl"
            and vllm_config.cache_config.enable_prefix_caching
        )
    ):
        _register_fla_prefill_warmup(vllm_config)

    if active_backend == "flashinfer":
        self._forward_method = self.forward_cuda
    elif active_backend == "cutedsl":
        self._forward_method = self.forward_cutedsl
    elif active_backend == "aiter_flydsl":
        self._forward_method = self.forward_aiter_flydsl
    elif active_backend == "hip":
        self._forward_method = self.forward_hip
    # PPU MODIFICATION: begin
    elif active_backend == "pla":
        self._forward_method = self.forward_pla
    # PPU MODIFICATION: end
    else:
        self._forward_method = self.forward_native


__init__ = patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "ChunkGatedDeltaRule.__init__",
    allow_missing=False,
    **_META,
)(
    bind_body(
        __init__,
        import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"),
    )
)
