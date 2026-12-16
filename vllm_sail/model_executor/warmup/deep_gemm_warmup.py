# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Warmup deep_gemm kernels.
DeepGEMM JIT's the kernels. The warmup aims to JIT all the kernels that would
be used during model execution beforehand.
"""

import math
import time

import torch
import vllm.envs as envs
from tqdm import tqdm
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_node_count,
    get_world_group,
    is_global_first_rank,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.platforms import current_platform
from vllm.tracing import instrument
from vllm.utils.import_utils import has_deep_gemm
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

import vllm_sail.envs as ppu_envs
from vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils import compute_aligned_M
from vllm_sail.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
    PPUBatchedDeepGemmExperts,
    PPUBatchedDeepGemmExpertsMXFP4,
    PPUBatchedDeepGemmExpertsMXFP4W4A8,
)
from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    PPUDeepGemmExperts,
    PPUDeepGemmExpertsMXFP4,
    PPUDeepGemmExpertsMXFP4W4A8,
)
from vllm_sail.utils.deep_gemm import (
    bf16_gemm_nt,
    fp4_m_grouped_gemm_nt_masked,
    fp8_fp4_m_grouped_gemm_nt_masked,
    fp8_gemm_nt,
    get_compile_mode,
    get_deep_gemm_config,
    get_mk_alignment_for_contiguous_layout,
    int8_gemm_nt,
    m_grouped_bf16_gemm_nt_nopad,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_fp8_fp4_gemm_nt_nopad,
    m_grouped_fp8_gemm_nt_nopad,
    m_grouped_int8_gemm_nt_nopad,
    m_grouped_w4a16_gemm_nt_nopad,
    set_compile_mode,
    w4a16_m_grouped_gemm_nt_masked,
)

logger = init_logger(__name__)


_LOCAL_RANK_INFO: tuple[int, int] | None = None


def _get_local_rank_and_size() -> tuple[int, int]:
    global _LOCAL_RANK_INFO
    if _LOCAL_RANK_INFO is not None:
        return _LOCAL_RANK_INFO
    try:
        world = get_world_group()
        local_rank = world.local_rank
        # NOTE: assume even node layout
        node_count = get_node_count()
        if node_count > 0 and world.world_size % node_count == 0:
            _LOCAL_RANK_INFO = (local_rank, world.world_size // node_count)
    except Exception:
        _LOCAL_RANK_INFO = (0, 1)
    return _LOCAL_RANK_INFO


def _shard_m_values_chunked(m_values: list[int]) -> list[int]:
    rank, world_size = _get_local_rank_and_size()
    if world_size <= 1 or not m_values:
        return m_values
    chunk = int(len(m_values) // world_size)
    start = rank * chunk
    end = min(len(m_values), start + chunk)
    return m_values[start:end]


# PPU NOTE: need align with ppu deep gemm if on PPU
def _generate_optimal_warmup_m_values(
    max_tokens: int, n: int, device: torch.device
) -> list[int]:
    """
    Generate M values that cover all possible DeepGEMM kernel configurations.
    Reference: https://github.com/deepseek-ai/DeepGEMM/blob/79f48ee15a82dd5fad5cd9beaa393c1f755e6b55/csrc/jit_kernels/heuristics/common.hpp

    Args:
        max_tokens: Maximum number of tokens to warmup for
        n: The actual N dimension from the weight tensor
        device: The torch device to get properties from.
    """

    # DeepGEMM's possible block sizes
    block_ms = [64, 128, 256]
    block_ns = list(range(16, min(257, n + 1), 16))
    num_sms = num_compute_units(device.index)

    m_values = set()

    # Always include small cases
    m_values.update([1, 2, 4] + [i for i in range(8, 65, 8)])

    # Collect M values where different wave patterns occur
    for block_m in block_ms:
        for block_n in block_ns:
            if block_n > n:
                continue

            # Add key M boundaries for this block combination
            for wave in range(1, 11):  # Up to 10 waves
                # M where this block config transitions to next wave
                target_blocks = wave * num_sms
                m = target_blocks * block_m // cdiv(n, block_n)
                if 1 <= m <= max_tokens:
                    m_values.add(m)

            # Add block_m boundaries
            for multiple in range(1, max_tokens // block_m + 1):
                m = multiple * block_m
                if m <= max_tokens:
                    m_values.add(m)

    return sorted(m_values)


def _extract_data_from_linear_base_module(
    m: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """
    Extract weights, weight scales and quantization block sizes from the given
    LinearBase module.
    """
    assert isinstance(m, LinearBase)
    if isinstance(m.quant_method, Fp8LinearMethod):
        assert m.quant_method.block_quant
        assert m.quant_method.quant_config is not None

        w = m.weight
        ws = m.weight_scale_inv if hasattr(m, "weight_scale_inv") else m.weight_scale
        quant_block_size = m.quant_method.quant_config.weight_block_size

        assert isinstance(w, torch.Tensor)
        assert isinstance(ws, torch.Tensor)
        assert quant_block_size is not None
        return (w, ws, quant_block_size)
    elif isinstance(m.quant_method, CompressedTensorsLinearMethod):
        w = m.weight
        ws = m.weight_scale_inv if hasattr(m, "weight_scale_inv") else m.weight_scale
        assert isinstance(w, torch.Tensor)
        assert isinstance(ws, torch.Tensor)
        quant_block_size = 1
        return (w, ws, quant_block_size)
    else:
        raise RuntimeError("Unsupported quant_method for current platform")


def _extract_data_from_fused_moe_module(
    m_: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Extract weights, weight scales and num_topk from FusedMoE module.
    """
    assert isinstance(m_, MoERunner)
    m = m_.routed_experts
    w13 = m.w13_weight
    w2 = m.w2_weight
    if w13.dtype in [torch.bfloat16, torch.float16]:
        assert isinstance(w13, torch.Tensor)
        assert isinstance(w2, torch.Tensor)
        w13_s = None
        w2_s = None
    elif w13.dtype in [torch.int8, torch.uint8, torch.float8_e4m3fn, torch.int32]:
        # Online conversion releases source FP8 scales but leaves their
        # attributes present as None; use the converted INT8 scales then.
        w13_s = getattr(m, "w13_weight_scale_inv", None)
        if w13_s is None:
            w13_s = getattr(m, "w13_weight_scale", None)
        w2_s = getattr(m, "w2_weight_scale_inv", None)
        if w2_s is None:
            w2_s = getattr(m, "w2_weight_scale", None)

        assert isinstance(w13, torch.Tensor)
        assert isinstance(w13_s, torch.Tensor)
        assert isinstance(w2, torch.Tensor)
        assert isinstance(w2_s, torch.Tensor)
    else:
        raise RuntimeError

    num_topk = m.top_k
    return w13, w13_s, w2, w2_s, num_topk


def _fp8_linear_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    """
    Return True if the input module/layer could be processed with DeepGEMM.
    """
    if (
        ppu_envs.VLLM_SAIL_DENSE_BACKEND
        and ppu_envs.VLLM_SAIL_DENSE_BACKEND != "deepgemm"
    ):
        return False

    # FIXME: this logic is brittle and incorrect - since we
    # could use DeepGEMM with for than just Fp8LinearMethod
    block_size = get_mk_alignment_for_contiguous_layout()[0]
    if not (
        isinstance(module, LinearBase)
        and isinstance(module.quant_method, Fp8LinearMethod)
        and module.quant_method.block_quant
        and not module.quant_method.use_marlin
    ):
        return False

    w, _, block_sizes = _extract_data_from_linear_base_module(module)

    block_sizes_valid = block_sizes[1] == get_mk_alignment_for_contiguous_layout()[1]

    return (
        block_sizes_valid
        and w.ndim == 2
        and w.shape[0] % block_size == 0
        and w.shape[1] % block_size == 0
    )


def _fused_moe_grouped_gemm_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if (
        moe_quant_config is None
        or moe_quant_config.quant_dtype != torch.float8_e4m3fn
        or (
            moe_quant_config.block_shape
            and moe_quant_config.block_shape[1]
            != get_mk_alignment_for_contiguous_layout()[1]
        )
    ):
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(fused_experts, (PPUDeepGemmExperts))


FP8_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _get_gemm_nt_m_values(w: torch.Tensor, max_tokens: int) -> list[int]:
    """Get the M values to warmup for a given weight tensor."""
    n, _ = w.size()
    device = w.device

    # Use optimal M values only if VLLM_DEEP_GEMM_WARMUP is set to "relax".
    # Otherwise warmup all token sizes to avoid JIT compilation in hotpath
    if envs.VLLM_DEEP_GEMM_WARMUP == "relax":
        return _generate_optimal_warmup_m_values(max_tokens, n, device)
    else:
        assert envs.VLLM_DEEP_GEMM_WARMUP == "full", (
            "Expected "
            'VLLM_DEEP_GEMM_WARMUP env to be set to "full" but got '
            f"{envs.VLLM_DEEP_GEMM_WARMUP}"
        )
        return list(range(1, max_tokens + 1))


def _deepgemm_fp8_gemm_nt_warmup(
    w: torch.Tensor,
    ws: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in FP8_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()
    _, block_k = get_mk_alignment_for_contiguous_layout()

    device = w.device
    a1q = torch.empty((max_tokens, k), device=device, dtype=torch.float8_e4m3fn)
    a1q_scales = torch.empty(
        (max_tokens, k // block_k), device=device, dtype=torch.float32
    )
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        fp8_gemm_nt(
            (a1q[:num_tokens], a1q_scales[:num_tokens]), (w, ws), out[:num_tokens]
        )
        if pbar is not None:
            pbar.update(1)

    FP8_GEMM_NT_WARMUP_CACHE.add(w.size())


GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _get_grouped_gemm_params(
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_topk: int,
    max_tokens: int,
) -> tuple[int, int, torch.Tensor]:
    assert w1.size(0) == w2.size(0), "w1 and w2 must have the same number of experts"

    block_m, block_k = get_mk_alignment_for_contiguous_layout()
    num_experts = w1.size(0)
    device = w1.device

    # Assumes all ranks have the same max_num_batched_tokens
    max_tokens = get_dp_group().world_size * max_tokens

    # This is the maximum GroupedGemm M size that we expect to run
    # the grouped_gemm with.
    MAX_M = compute_aligned_M(
        max_tokens, num_topk, num_experts, block_m, expert_tokens_meta=None
    )
    # Distribute expert-ids evenly.
    MAX_BLOCKS = MAX_M // block_m
    expert_ids_block = torch.randint(
        low=0, high=num_experts, size=(MAX_BLOCKS,), device=device, dtype=torch.int32
    )
    expert_ids = torch.repeat_interleave(expert_ids_block, block_m, dim=0)

    return MAX_M, block_m, expert_ids, block_k


def _deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, block_k = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        _, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.float8_e4m3fn)
        if block_k == 1:
            # channel-wise
            a1q_scales = torch.empty((MAX_M, 1), device=device, dtype=torch.float32)
        else:
            # block-wise
            a1q_scales = torch.empty(
                (MAX_M, k // block_k), device=device, dtype=torch.float32
            )
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            m_grouped_fp8_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
            )

            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_fp8_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [m for m in model.modules() if _fp8_linear_may_use_deep_gemm(m)]

    for dgm in dg_modules:
        w, ws, _ = _extract_data_from_linear_base_module(dgm)
        _deepgemm_fp8_gemm_nt_warmup(w=w, ws=ws, max_tokens=max_tokens, pbar=pbar)


def deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm(m)
    ]

    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _int8_linear_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    """
    Return True if the input module/layer could be processed with DeepGEMM.
    """
    if (
        ppu_envs.VLLM_SAIL_DENSE_BACKEND
        and ppu_envs.VLLM_SAIL_DENSE_BACKEND != "deepgemm"
    ):
        return False

    if not (
        isinstance(module, LinearBase)
        and isinstance(module.quant_method, CompressedTensorsLinearMethod)
        and getattr(module.quant_method.quantization_config, "quant_format", None)
        == "int-quantized"
    ):
        return False

    w, _, _ = _extract_data_from_linear_base_module(module)

    return has_deep_gemm() and w.ndim == 2


def _bf16_linear_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    """
    Return True if the input module/layer could be processed with DeepGEMM.
    """
    from vllm_sail.utils.deep_gemm import (
        bf16_dense_deepgemm_available,
        bf16_dense_deepgemm_weight_ok,
        is_ppu_17,
    )

    if not is_ppu_17():
        # Non-V900 keeps the base-branch warmup predicate verbatim (explicit
        # switch, no bias, base-branch N rules, contiguous BF16 weights).
        if not ppu_envs.VLLM_SAIL_DENSE_BF16_DEEPGEMM:
            return False

        if not (
            isinstance(module, LinearBase)
            and isinstance(module.quant_method, UnquantizedLinearMethod)
        ):
            return False

        w = getattr(module, "weight", None)
        if not isinstance(w, torch.Tensor):
            return False

        if getattr(module, "bias", None) is not None:
            return False

        # DeepGEMM dense GEMM only supports K-major operands. N support follows
        # DeepGEMM-for-sail `bf16_gemm_nt`: 890P+ runs any N; otherwise (and on
        # 810E) N must be even, or take the N=1 GEMV path with K % 8 == 0 and
        # 16-byte-aligned operands.
        # Keep this in sync with `should_use_deepgemm_for_bf16_linear`, which is
        # what actually decides the runtime path; skipping an unsupported N here
        # avoids warming up (and crashing on) a shape the hot path never sends
        # to DeepGEMM.
        if w.ndim != 2:
            return False

        n, k = w.shape
        odd_n_ok = current_platform.has_device_capability((8, 9))
        if n % 2 != 0 and not odd_n_ok:
            if n != 1 or k % 8 != 0:
                return False
            if w.data_ptr() % 16 != 0:
                return False

        return has_deep_gemm() and w.dtype == torch.bfloat16 and w.is_contiguous()

    if not bf16_dense_deepgemm_available():
        return False

    if not (
        isinstance(module, LinearBase)
        and isinstance(module.quant_method, UnquantizedLinearMethod)
    ):
        return False

    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False

    # Same predicate as `should_use_deepgemm_for_bf16_linear`, which decides
    # the runtime path: bias is added outside the kernel, so biased linears
    # (the vision tower's wo/wqkv/projections) are eligible too.
    return bf16_dense_deepgemm_weight_ok(w)


def _fused_moe_grouped_gemm_may_use_deep_gemm_int8(module: torch.nn.Module) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    experts = module.routed_experts
    # Warm up only tensors that can actually enter the INT8 kernel; the method
    # configuration alone does not guarantee that conversion has finished.
    if (
        experts.w13_weight.dtype != torch.int8
        or experts.w2_weight.dtype != torch.int8
        or not any(
            isinstance(getattr(experts, name, None), torch.Tensor)
            for name in ("w13_weight_scale_inv", "w13_weight_scale")
        )
        or not any(
            isinstance(getattr(experts, name, None), torch.Tensor)
            for name in ("w2_weight_scale_inv", "w2_weight_scale")
        )
    ):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or moe_quant_config.quant_dtype != torch.int8:
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(fused_experts, (PPUDeepGemmExperts))


INT8_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_int8_gemm_nt_warmup(
    w: torch.Tensor,
    ws: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in INT8_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()
    block_m = get_mk_alignment_for_contiguous_layout()[0]

    device = w.device
    a1q = torch.empty((max_tokens, k), device=device, dtype=torch.int8)
    a1q_scales = torch.empty(
        (max_tokens, k // block_m), device=device, dtype=torch.float32
    )
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        int8_gemm_nt(
            (a1q[:num_tokens], a1q_scales[:num_tokens]), (w, ws), out[:num_tokens]
        )
        if pbar is not None:
            pbar.update(1)

    INT8_GEMM_NT_WARMUP_CACHE.add(w.size())


GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        e, n, k = w.size()
        # int8 w8a8 deepgemm use int8 input with per-token quant sacle
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.int8)
        a1q_scales = torch.empty((MAX_M, 1), device=device, dtype=torch.float32)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            best_config = get_deep_gemm_config(num_tokens, n, k, num_groups=e)
            m_grouped_int8_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
                None,
                configs=best_config,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


BF16_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_bf16_gemm_nt_warmup(
    w: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in BF16_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()

    device = w.device
    a1 = torch.empty((max_tokens, k), device=device, dtype=torch.bfloat16)
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        bf16_gemm_nt(a1[:num_tokens], w, out[:num_tokens])
        if pbar is not None:
            pbar.update(1)

    BF16_GEMM_NT_WARMUP_CACHE.add(w.size())


def deepgemm_bf16_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [m for m in model.modules() if _bf16_linear_may_use_deep_gemm(m)]

    for dgm in dg_modules:
        w = dgm.weight
        _deepgemm_bf16_gemm_nt_warmup(w=w, max_tokens=max_tokens, pbar=pbar)


def deepgemm_int8_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [m for m in model.modules() if _int8_linear_may_use_deep_gemm(m)]

    for dgm in dg_modules:
        w, ws, _ = _extract_data_from_linear_base_module(dgm)
        _deepgemm_int8_gemm_nt_warmup(w=w, ws=ws, max_tokens=max_tokens, pbar=pbar)


def deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_int8(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(module: torch.nn.Module) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or moe_quant_config.quant_dtype not in [
        torch.bfloat16,
        torch.float16,
        None,
    ]:
        return False

    # Note: ref vllm/model_executor/layers/fused_moe/config.py
    # moe_quant_config.quant_dtype means unquantized or is already quantized.
    # quant dtype return _a1.dtype. So we need more check here for wna16.
    if (
        moe_quant_config is None
        or moe_quant_config.use_int8_w8a16
        or moe_quant_config.use_int4_w4a16
        or moe_quant_config.use_fp8_w8a16
        or moe_quant_config.use_nvfp4_w4a16
        or moe_quant_config.use_mxfp4_w4a16
    ):
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(fused_experts, (PPUDeepGemmExperts))


GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        _, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.bfloat16)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        # Generate M values in block_m increments (already optimized for MoE)
        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            m_grouped_bf16_gemm_nt_nopad(
                a1q[:num_tokens], w, out[:num_tokens], expert_ids[:num_tokens]
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(module: torch.nn.Module) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or moe_quant_config.quant_dtype != "mxfp4":
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(fused_experts, PPUDeepGemmExpertsMXFP4)


def _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(
    module: torch.nn.Module,
) -> bool:
    """Return True when the module will use the masked fp4 GEMM (EP path)."""
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or moe_quant_config.quant_dtype != "mxfp4":
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(fused_experts, PPUBatchedDeepGemmExpertsMXFP4)


def _deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        num_groups, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.uint8)
        a1q_scales = torch.empty((MAX_M, k // 16), device=device, dtype=torch.uint8)
        # The unified PPU 1.7 contiguous entry has no bias epilogue.
        from vllm_sail.utils.deep_gemm import (
            dg_has_renamed_entries,
            is_ppu_17,
        )

        bias = (
            None
            if is_ppu_17() and dg_has_renamed_entries()
            else torch.zeros((num_groups, n), device=device, dtype=torch.float32)
        )
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            m_grouped_fp4_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                bias[:num_tokens] if bias is not None else None,
                out[:num_tokens],
                expert_ids[:num_tokens],
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(m)
    ]

    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_fp4_gemm_nt_masked_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    """Warm up the masked fp4 grouped GEMM kernel (EP / BatchedExperts path).

    Unlike the nopad (contiguous) variant, the masked kernel takes a 3-D
    weight tensor ``(E, N, K//2)`` and a per-expert token-count array, so we
    construct a ``(E, T, K//2)`` activation tensor and iterate over a range
    of ``expected_m`` values.
    """
    if (
        w1.size() in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE
        and w2.size() in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE
    ):
        return

    num_experts, n1, k_packed = w1.size()  # k_packed = K // 2 (mxfp4)
    device = w1.device

    # Maximum per-expert token count used during real execution
    dp_world = get_dp_group().world_size
    max_tokens_total = dp_world * max_tokens
    max_tokens_per_expert = max(
        1,
        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
    )

    block_m = get_mk_alignment_for_contiguous_layout()[0]
    # Round up to block_m granularity
    max_tokens_per_expert = math.ceil(max_tokens_per_expert / block_m) * block_m
    max_tokens_per_expert = max(max_tokens_per_expert, block_m)

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        num_groups, n, k_p = w.size()
        # a: (E, T, K//2) uint8;  a_scale: (E, T, K//32) uint8
        MXFP4_BLOCK = 32
        # The unified PPU 1.7 masked entry has no bias epilogue.
        from vllm_sail.utils.deep_gemm import (
            dg_has_renamed_entries,
            is_ppu_17,
        )

        a = torch.empty(
            (num_groups, max_tokens_per_expert, k_p),
            device=device,
            dtype=torch.uint8,
        )
        a_scale = torch.empty(
            (num_groups, max_tokens_per_expert, k_p * 2 // MXFP4_BLOCK),
            device=device,
            dtype=torch.uint8,
        )

        bias = (
            None
            if is_ppu_17() and dg_has_renamed_entries()
            else torch.zeros((num_groups, n), device=device, dtype=torch.float32)
        )
        out = torch.empty(
            (num_groups, max_tokens_per_expert, n),
            device=device,
            dtype=torch.bfloat16,
        )
        # expert_num_tokens: (E,) – uniform load for warmup
        m_values = list(range(block_m, max_tokens_per_expert + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for expected_m in m_values:
            expert_num_tokens = torch.full(
                (num_groups,),
                expected_m,
                device=device,
                dtype=torch.int32,
            )
            fp4_m_grouped_gemm_nt_masked(
                (a, a_scale),
                (w, w_scale),
                bias,
                out,
                expert_num_tokens,
                expected_m,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_fp4_gemm_nt_masked_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m
        for m in model.modules()
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp4_gemm_nt_masked_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _fused_moe_grouped_gemm_may_use_deep_gemm_w4a16(
    module: torch.nn.Module, masked: bool = False
) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or not (
        moe_quant_config.use_mxfp4_w4a16 or moe_quant_config.use_int4_w4a16
    ):
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(
        fused_experts, PPUBatchedDeepGemmExperts if masked else PPUDeepGemmExperts
    )


GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_w4a16_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        if w.dtype == torch.uint8:
            # w4fa16_mma
            n, k = w.size(1), w.size(2) * 2
        else:
            # w4a16 / w4fa16
            n, k = w.size(2) // 2, w.size(1) * 16

        a = torch.empty((MAX_M, k), device=device, dtype=torch.bfloat16)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        # w4fa16
        if w_scale.dtype == torch.float8_e8m0fnu:
            w_scale = w_scale.view(torch.uint8)

        for num_tokens in m_values:
            m_grouped_w4a16_gemm_nt_nopad(
                a[:num_tokens],
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
                None,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_w4a16_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a16(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_w4a16_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_w4a16_gemm_nt_masked_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE
        and w2.size() in GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE
    ):
        return

    num_experts = w1.size(0)
    device = w1.device

    # Maximum per-expert token count used during real execution
    dp_world = get_dp_group().world_size
    max_tokens_total = dp_world * max_tokens
    max_tokens_per_expert = max(
        1,
        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
    )

    block_m = get_mk_alignment_for_contiguous_layout()[0]
    # Round up to block_m granularity
    max_tokens_per_expert = math.ceil(max_tokens_per_expert / block_m) * block_m
    max_tokens_per_expert = max(max_tokens_per_expert, block_m)

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        if w.dtype == torch.uint8:
            # w4fa16_mma
            n, k = w.size(1), w.size(2) * 2
        else:
            # w4a16 / w4fa16
            n, k = w.size(2) // 2, w.size(1) * 16

        num_groups = w.size(0)
        a = torch.empty(
            (num_groups, max_tokens_per_expert, k),
            device=device,
            dtype=torch.bfloat16,
        )
        out = torch.empty(
            (num_groups, max_tokens_per_expert, n),
            device=device,
            dtype=torch.bfloat16,
        )
        # expert_num_tokens: (E,) – uniform load for warmup
        m_values = list(range(block_m, max_tokens_per_expert + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        # w4fa16
        if w_scale.dtype == torch.float8_e8m0fnu:
            w_scale = w_scale.view(torch.uint8)

        for expected_m in m_values:
            expert_num_tokens = torch.full(
                (num_groups,),
                expected_m,
                device=device,
                dtype=torch.int32,
            )
            w4a16_m_grouped_gemm_nt_masked(
                a,
                (w, w_scale),
                out,
                expert_num_tokens,
                expected_m,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_w4a16_gemm_nt_masked_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m
        for m in model.modules()
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a16(m, masked=True)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_w4a16_gemm_nt_masked_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _fused_moe_grouped_gemm_may_use_deep_gemm_w4a8(
    module: torch.nn.Module, masked: bool = False
) -> bool:
    if ppu_envs.VLLM_SAIL_MOE_BACKEND and ppu_envs.VLLM_SAIL_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, MoERunner):
        return False

    quant_method = module._quant_method
    moe_quant_config = quant_method.get_fused_moe_quant_config(module.routed_experts)

    if moe_quant_config is None or not moe_quant_config.use_mxfp4_w4a8:
        return False

    moe_kernel = getattr(quant_method, "moe_kernel", None)
    if moe_kernel is None:
        return False

    fused_experts = moe_kernel.impl.fused_experts
    return isinstance(
        fused_experts,
        PPUBatchedDeepGemmExpertsMXFP4W4A8 if masked else PPUDeepGemmExpertsMXFP4W4A8,
    )


def _w4a8_warmup_a_and_scales(
    shape: tuple[int, ...], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Per-token FP8 activations with unity row scales (warmup only needs
    # shape/dtype coverage, not numerics).
    a = torch.empty(shape, device=device, dtype=torch.float8_e4m3fn)
    a_scales = torch.ones(shape[:-1] + (1,), device=device, dtype=torch.float32)
    return a, a_scales


GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[tuple[torch.Size, bool]] = set()


def _w4a8_gemm_warmup_key(w: torch.Tensor, inv_scale: float) -> tuple[torch.Size, bool]:
    """Warmup cache key of one W4A8 GEMM weight.

    The generated kernel source only branches on whether `inv_scale == 1.0`
    (see DeepGEMM's `m_grouped_w4a8_gemm.hpp`), so a single non-unity value
    covers every layer that applies a real inverse weight scale.
    """
    return w.size(), inv_scale != 1.0


def _w4a8_inv_scales(module: torch.nn.Module) -> tuple[float, float]:
    """The `(w13_inv_scale, w2_inv_scale)` one W4A8 MoE runner GEMMs with."""
    fused_experts = getattr(
        getattr(getattr(module, "_quant_method", None), "moe_kernel", None),
        "impl",
        None,
    )
    fused_experts = getattr(fused_experts, "fused_experts", None)
    return (
        float(getattr(fused_experts, "w13_inv_scale", 1.0)),
        float(getattr(fused_experts, "w2_inv_scale", 1.0)),
    )


def _deepgemm_grouped_w4a8_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    w13_inv_scale: float = 1.0,
    w2_inv_scale: float = 1.0,
    pbar: tqdm | None = None,
):
    if (
        _w4a8_gemm_warmup_key(w1, w13_inv_scale)
        in GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and _w4a8_gemm_warmup_key(w2, w2_inv_scale)
        in GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device
    num_experts = w1.size(0)

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor, inv_scale: float):
        n, k = w.size(1), w.size(2) * 2
        a, a_scales = _w4a8_warmup_a_and_scales((MAX_M, k), device)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            # Per-expert token counts for the evenly distributed expert ids.
            base = num_tokens // num_experts
            rows = torch.full((num_experts,), base, device=device, dtype=torch.int32)
            rows[0] += num_tokens - base * num_experts
            m_grouped_fp8_fp4_gemm_nt_nopad(
                (a[:num_tokens], a_scales[:num_tokens]),
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
                rows,
                inv_scale=inv_scale,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws, inv in [(w1, w1_scale, w13_inv_scale), (w2, w2_scale, w2_inv_scale)]:
        key = _w4a8_gemm_warmup_key(w, inv)
        if key not in GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws, inv)
            GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(key)


def deepgemm_grouped_w4a8_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a8(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        w13_inv_scale, w2_inv_scale = _w4a8_inv_scales(dgm)
        _deepgemm_grouped_w4a8_gemm_nt_contiguous_warmup(
            w13,
            w2,
            w13_scale,
            w2_scale,
            num_topk,
            max_tokens,
            w13_inv_scale=w13_inv_scale,
            w2_inv_scale=w2_inv_scale,
            pbar=pbar,
        )


GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE: set[tuple[torch.Size, bool]] = set()


def _deepgemm_grouped_w4a8_gemm_nt_masked_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    w13_inv_scale: float = 1.0,
    w2_inv_scale: float = 1.0,
    pbar: tqdm | None = None,
):
    if (
        _w4a8_gemm_warmup_key(w1, w13_inv_scale)
        in GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE
        and _w4a8_gemm_warmup_key(w2, w2_inv_scale)
        in GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE
    ):
        return

    num_experts = w1.size(0)
    device = w1.device

    dp_world = get_dp_group().world_size
    max_tokens_total = dp_world * max_tokens
    max_tokens_per_expert = max(
        1,
        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
    )

    block_m = get_mk_alignment_for_contiguous_layout()[0]
    max_tokens_per_expert = math.ceil(max_tokens_per_expert / block_m) * block_m
    max_tokens_per_expert = max(max_tokens_per_expert, block_m)

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor, inv_scale: float):
        n, k = w.size(1), w.size(2) * 2
        a, a_scales = _w4a8_warmup_a_and_scales(
            (num_experts, max_tokens_per_expert, k), device
        )
        out = torch.empty(
            (num_experts, max_tokens_per_expert, n),
            device=device,
            dtype=torch.bfloat16,
        )
        m_values = list(range(block_m, max_tokens_per_expert + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for expected_m in m_values:
            expert_num_tokens = torch.full(
                (num_experts,),
                expected_m,
                device=device,
                dtype=torch.int32,
            )
            fp8_fp4_m_grouped_gemm_nt_masked(
                (a, a_scales),
                (w, w_scale),
                out,
                expert_num_tokens,
                expected_m,
                inv_scale=inv_scale,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws, inv in [(w1, w1_scale, w13_inv_scale), (w2, w2_scale, w2_inv_scale)]:
        key = _w4a8_gemm_warmup_key(w, inv)
        if key not in GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE:
            _warmup(w, ws, inv)
            GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE.add(key)


def deepgemm_grouped_w4a8_gemm_nt_masked_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m
        for m in model.modules()
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a8(m, masked=True)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        w13_inv_scale, w2_inv_scale = _w4a8_inv_scales(dgm)
        _deepgemm_grouped_w4a8_gemm_nt_masked_warmup(
            w13,
            w2,
            w13_scale,
            w2_scale,
            num_topk,
            max_tokens,
            w13_inv_scale=w13_inv_scale,
            w2_inv_scale=w2_inv_scale,
            pbar=pbar,
        )


def _count_warmup_iterations_w4a8(model: torch.nn.Module, max_tokens: int) -> int:
    seen_grouped_sizes: set[tuple[torch.Size, bool]] = set(
        GROUPED_W4A8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a8(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            w13_inv_scale, w2_inv_scale = _w4a8_inv_scales(m)
            w13_key = _w4a8_gemm_warmup_key(w13, w13_inv_scale)
            w2_key = _w4a8_gemm_warmup_key(w2, w2_inv_scale)
            if w13_key in seen_grouped_sizes and w2_key in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13_key not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13_key)
            if w2_key not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2_key)
    return total


def _count_warmup_iterations_w4a8_masked(
    model: torch.nn.Module, max_tokens: int
) -> int:
    seen_masked_sizes: set[tuple[torch.Size, bool]] = set(
        GROUPED_W4A8_GEMM_NT_MASKED_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a8(m, masked=True):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            w13_inv_scale, w2_inv_scale = _w4a8_inv_scales(m)
            w13_key = _w4a8_gemm_warmup_key(w13, w13_inv_scale)
            w2_key = _w4a8_gemm_warmup_key(w2, w2_inv_scale)
            if w13_key in seen_masked_sizes and w2_key in seen_masked_sizes:
                continue
            _, block_m, _, _ = _get_grouped_gemm_params(w13, w2, num_topk, max_tokens)
            num_experts = w13.size(0)
            dp_world = get_dp_group().world_size
            max_tokens_total = dp_world * max_tokens
            max_tpe = (
                math.ceil(
                    max(
                        1,
                        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
                    )
                    / block_m
                )
                * block_m
            )
            n_values = max_tpe // block_m
            if w13_key not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w13_key)
            if w2_key not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w2_key)
    return total


def _count_warmup_iterations(model: torch.nn.Module, max_tokens: int) -> int:
    seen_fp8_sizes: set[torch.Size] = set(FP8_GEMM_NT_WARMUP_CACHE)
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fp8_linear_may_use_deep_gemm(m):
            w, _, _ = _extract_data_from_linear_base_module(m)
            if w.size() not in seen_fp8_sizes:
                total += len(_get_gemm_nt_m_values(w, max_tokens))
                seen_fp8_sizes.add(w.size())
        elif _fused_moe_grouped_gemm_may_use_deep_gemm(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_int8(model: torch.nn.Module, max_tokens: int) -> int:
    seen_int8_sizes: set[torch.Size] = set(INT8_GEMM_NT_WARMUP_CACHE)
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _int8_linear_may_use_deep_gemm(m):
            w, _, _ = _extract_data_from_linear_base_module(m)
            if w.size() not in seen_int8_sizes:
                total += len(_get_gemm_nt_m_values(w, max_tokens))
                seen_int8_sizes.add(w.size())
        elif _fused_moe_grouped_gemm_may_use_deep_gemm_int8(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_bf16(model: torch.nn.Module, max_tokens: int) -> int:
    seen_dense_sizes: set[torch.Size] = set(BF16_GEMM_NT_WARMUP_CACHE)
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _bf16_linear_may_use_deep_gemm(m):
            w = m.weight
            if w.size() not in seen_dense_sizes:
                total += len(_get_gemm_nt_m_values(w, max_tokens))
                seen_dense_sizes.add(w.size())
        elif _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_fp4(model: torch.nn.Module, max_tokens: int) -> int:
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_fp4_masked(model: torch.nn.Module, max_tokens: int) -> int:
    seen_masked_sizes: set[torch.Size] = set(GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE)

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_masked_sizes and w2.size() in seen_masked_sizes:
                continue
            # Use _get_grouped_gemm_params for a consistent max-M calculation
            _, block_m, _, _ = _get_grouped_gemm_params(w13, w2, num_topk, max_tokens)
            num_experts = w13.size(0)
            dp_world = get_dp_group().world_size
            max_tokens_total = dp_world * max_tokens
            max_tpe = (
                math.ceil(
                    max(
                        1,
                        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
                    )
                    / block_m
                )
                * block_m
            )
            n_values = max_tpe // block_m
            if w13.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w13.size())
            if w2.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w2.size())
    return total


def _count_warmup_iterations_w4a16(model: torch.nn.Module, max_tokens: int) -> int:
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_W4A16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a16(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_w4a16_masked(
    model: torch.nn.Module, max_tokens: int
) -> int:
    seen_masked_sizes: set[torch.Size] = set(GROUPED_W4A16_GEMM_NT_MASKED_WARMUP_CACHE)

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_w4a16(m, masked=True):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_masked_sizes and w2.size() in seen_masked_sizes:
                continue
            # Use _get_grouped_gemm_params for a consistent max-M calculation
            _, block_m, _, _ = _get_grouped_gemm_params(w13, w2, num_topk, max_tokens)
            num_experts = w13.size(0)
            dp_world = get_dp_group().world_size
            max_tokens_total = dp_world * max_tokens
            max_tpe = (
                math.ceil(
                    max(
                        1,
                        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
                    )
                    / block_m
                )
                * block_m
            )
            n_values = max_tpe // block_m
            if w13.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w13.size())
            if w2.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w2.size())
    return total


@instrument(span_name="DeepGemm warmup")
def deep_gemm_warmup(model: torch.nn.Module, max_tokens: int):
    total = _count_warmup_iterations(model, max_tokens)
    total_int8 = _count_warmup_iterations_int8(model, max_tokens)
    total_bf16 = _count_warmup_iterations_bf16(model, max_tokens)
    total_fp4 = _count_warmup_iterations_fp4(
        model, max_tokens
    ) + _count_warmup_iterations_fp4_masked(model, max_tokens)
    total_w4a16 = _count_warmup_iterations_w4a16(
        model, max_tokens
    ) + _count_warmup_iterations_w4a16_masked(model, max_tokens)
    total_w4a8 = _count_warmup_iterations_w4a8(
        model, max_tokens
    ) + _count_warmup_iterations_w4a8_masked(model, max_tokens)
    if (
        total == 0
        and total_int8 == 0
        and total_bf16 == 0
        and total_fp4 == 0
        and total_w4a16 == 0
        and total_w4a8 == 0
    ):
        return

    start = time.time()
    old_compile_mode = get_compile_mode()
    set_compile_mode(1)

    # Only show progress bar on rank 0 to avoid cluttered output
    if is_global_first_rank():
        with tqdm(total=total, desc="DeepGEMM warmup") as pbar:
            if total:
                deepgemm_fp8_gemm_nt_warmup(model, max_tokens, pbar)
                deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_int8:
                deepgemm_int8_gemm_nt_warmup(model, max_tokens, pbar)
                deepgemm_grouped_int8_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_bf16:
                deepgemm_bf16_gemm_nt_warmup(model, max_tokens, pbar)
                deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_fp4:
                deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
                deepgemm_grouped_fp4_gemm_nt_masked_warmup(model, max_tokens, pbar)
            if total_w4a16:
                deepgemm_grouped_w4a16_gemm_nt_contiguous_warmup(
                    model, max_tokens, pbar
                )
                deepgemm_grouped_w4a16_gemm_nt_masked_warmup(model, max_tokens, pbar)
            if total_w4a8:
                deepgemm_grouped_w4a8_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
                deepgemm_grouped_w4a8_gemm_nt_masked_warmup(model, max_tokens, pbar)
    else:
        if total:
            deepgemm_fp8_gemm_nt_warmup(model, max_tokens, None)
            deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_int8:
            deepgemm_int8_gemm_nt_warmup(model, max_tokens, None)
            deepgemm_grouped_int8_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_bf16:
            deepgemm_bf16_gemm_nt_warmup(model, max_tokens, None)
            deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_fp4:
            deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(model, max_tokens, None)
            deepgemm_grouped_fp4_gemm_nt_masked_warmup(model, max_tokens, None)
        if total_w4a16:
            deepgemm_grouped_w4a16_gemm_nt_contiguous_warmup(model, max_tokens, None)
            deepgemm_grouped_w4a16_gemm_nt_masked_warmup(model, max_tokens, None)
        if total_w4a8:
            deepgemm_grouped_w4a8_gemm_nt_contiguous_warmup(model, max_tokens, None)
            deepgemm_grouped_w4a8_gemm_nt_masked_warmup(model, max_tokens, None)
    set_compile_mode(old_compile_mode)
    elapsed = time.time() - start
    logger.info(f"DeepGemm warmup elapsed time: {elapsed:.6f}s")  # noqa
