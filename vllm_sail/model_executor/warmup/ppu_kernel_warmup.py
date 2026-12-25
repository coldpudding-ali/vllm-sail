# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The upstream warmup body with its NVIDIA-only MSA import gated on PPU.

Bind this body to the real upstream module globals before calling it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# These globals are supplied by bind_body; keep imports static-only.
if TYPE_CHECKING:
    import sys

    from vllm.model_executor.warmup.kernel_warmup import (
        KVCacheBlockCopy,
        _outside_kv_cache_transient_window,
        _warmup_bf16x3_router_gemm,
        _warmup_flashinfer_attention,
        _warmup_gemm_rs_ar,
        _warmup_ll_bf16_router_gemm,
        _warmup_skinny_gemm,
        b12x_warmup,
        copy_kv_cache_blocks_inplace,
        current_platform,
        cutedsl_warmup,
        deep_gemm_warmup,
        deepseek_v4_sparse_mla_attention_warmup,
        envs,
        flashinfer_autotune,
        flashinfer_sparse_mla_decode_autotune_warmup,
        has_flashinfer,
        is_deep_gemm_supported,
        kimi_k3_triton_warmup,
        logger,
        qwen4_exp_qsa_triton_warmup,
        qwen_triton_warmup,
        qwen_vl_triton_warmup,
        replayssm_lifecycle_warmup,
        rocm_aiter_gemm_warmup,
        rocm_mxfp4_indexer_warmup,
        startup_timing,
        time,
        torch,
        triton_autotune,
        triton_moe_warmup,
        watermark_sample_warmup,
    )
    from vllm.v1.worker.gpu_worker import Worker


def kernel_warmup(worker: Worker, *, process_local_only: bool = False):
    from vllm.model_executor.warmup.step5_dsa_warmup import step5_dsa_warmup

    enable_jit_warmup = worker.vllm_config.kernel_config.enable_jit_warmup
    if enable_jit_warmup:
        logger.info("JIT kernel warmup starting.")
        jit_warmup_start = time.perf_counter()
        try:
            with startup_timing.phase("JIT warmup"):
                worker.model_runner.jit_warmup_registry.warmup()
        except Exception:
            logger.exception(
                "JIT kernel warmup failed after %.2fs.",
                time.perf_counter() - jit_warmup_start,
            )
            raise
        logger.info(
            "JIT kernel warmup finished in %.2fs.",
            time.perf_counter() - jit_warmup_start,
        )

    qwen_triton_warmup(worker.model_runner, worker.vllm_config.model_config)
    qwen_vl_triton_warmup(worker.model_runner)
    replayssm_lifecycle_warmup(worker.model_runner)
    if enable_jit_warmup and worker.vllm_config.cache_config.enable_prefix_caching:
        # Copy-on-write first copies blocks mid-serving.
        blocks = torch.zeros(2, 1, dtype=torch.int64, device=worker.device)
        copy_kv_cache_blocks_inplace([blocks], 2, [KVCacheBlockCopy(0, 1)])

    compilation_config = worker.vllm_config.compilation_config
    cudagraph_capture_sizes = list(compilation_config.cudagraph_capture_sizes or [])

    # Run next so input-prep kernels JIT against pristine runner state.
    if enable_jit_warmup:
        kimi_k3_triton_warmup(worker)
        watermark_sample_warmup(worker)
        qwen4_exp_qsa_triton_warmup(worker)
        triton_moe_warmup(worker)
        if current_platform.is_rocm():
            rocm_mxfp4_indexer_warmup(worker)

    if enable_jit_warmup and current_platform.is_device_capability_family(100):
        _warmup_bf16x3_router_gemm(
            worker.get_model(),
            worker.scheduler_config.max_num_batched_tokens,
        )

    if current_platform.has_device_capability(90):
        _warmup_ll_bf16_router_gemm(worker.get_model())

    _warmup_gemm_rs_ar()

    if worker.vllm_config.kernel_config.enable_cutedsl_warmup:
        # TODO(roberto): Remove after registered CuTeDSL warmups are migrated
        # to the shared JIT warmup infrastructure.
        # https://github.com/vllm-project/vllm/pull/47451
        # PPU MODIFICATION: begin
        # PPU inherits CUDA identity, but must not import NVIDIA's CuTeDSL skinny GEMM implementation.
        if not current_platform.is_ppu():
            _warmup_skinny_gemm(worker.get_model())
        # PPU MODIFICATION: end
        cutedsl_warmup()

    if process_local_only:
        return

    if worker.vllm_config.kernel_config.enable_triton_autotune:
        with _outside_kv_cache_transient_window(worker):
            triton_autotune(worker)
    if current_platform.is_rocm():
        from vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup import (
            rocm_segmented_attn_autotune_warmup,
        )

        rocm_segmented_attn_autotune_warmup(worker)
        rocm_aiter_gemm_warmup(worker.model_runner)
        if worker.vllm_config.model_config.hf_text_config.model_type == (
            "muse_spark_text"
        ):
            from vllm.models.muse_spark.amd import ulysses_sp

            ulysses_sp.warmup(worker)
        if "vllm.models.deepseek_v41.amd.akr_hooks" in sys.modules:
            from vllm.models.deepseek_v41.amd import akr_warmup

            akr_warmup.prefill_warmup(worker)

    flashinfer_sparse_mla_decode_autotune_warmup(worker)
    deepseek_v4_sparse_mla_attention_warmup(worker)
    step5_dsa_warmup(worker)

    # Deep GEMM warmup
    do_deep_gemm_warmup = (
        is_deep_gemm_supported() and envs.VLLM_DEEP_GEMM_WARMUP != "skip"
    )
    if do_deep_gemm_warmup:
        max_tokens = worker.scheduler_config.max_num_batched_tokens
        # The drafter is outside the target's module tree and its o_proj can
        # land on a different einsum kernel than the target's.
        for model in (worker.get_model(), worker.get_draft_model()):
            if model is not None:
                deep_gemm_warmup(model, max_tokens)

    b12x_warmup(worker, cudagraph_capture_sizes)

    # The MSA kernels, and the CuTe DSL their modules import, are CUDA-only.
    # Only MiniMax-M3 has MSA layers, and its package is loaded iff it is served.
    # PPU MODIFICATION: begin
    if (
        current_platform.is_cuda()
        and "vllm.models.minimax_m3" in sys.modules
        and not current_platform.is_ppu()
    ):
        # PPU MODIFICATION: end
        from vllm.model_executor.warmup.minimax_m3_msa_warmup import (
            minimax_m3_msa_warmup,
        )

        minimax_m3_msa_warmup(worker)

    # Allocate the exact decode-sized workspace, autotune cache misses, and
    # resolve every CUDA Graph bucket before capture begins.
    # Lazy import: flashinfer_pcie_ipc_all_reduce imports flashinfer.comm,
    # which initializes CUDA at import time and must not run at module scope.
    if (
        envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
        and worker.vllm_config.parallel_config.tensor_parallel_size > 1
    ):
        from vllm.distributed.device_communicators import (
            flashinfer_pcie_ipc_all_reduce,
        )

        flashinfer_pcie_ipc_all_reduce.warmup_flashinfer_pcie_ipc_allreduce(worker)

    # FlashInfer autotune for Hopper (SM 9.0) and Blackwell (SM 10.0) GPUs
    if not worker.vllm_config.kernel_config.enable_flashinfer_autotune:
        logger.info_once("Skipping FlashInfer autotune because it is disabled.")
    elif has_flashinfer() and current_platform.has_device_capability(90):
        with _outside_kv_cache_transient_window(worker):
            flashinfer_autotune(worker.model_runner)

    _warmup_flashinfer_attention(worker)
