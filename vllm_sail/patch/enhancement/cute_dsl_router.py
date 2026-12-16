# SPDX-License-Identifier: Apache-2.0
"""Keep the MoE router GEMM off the NVIDIA-only CuTe DSL kernels on PPU 1.7.

``vllm.model_executor.layers.fused_moe.router.gate_linear`` enables the
low-latency CuTe DSL router GEMMs (``ll_bf16_gemm`` / ``ll_fp32w_gemm``) when the
device is SM90+ and the CUTLASS Python DSL package imports. PPU shares CUDA
identity and PPU 1.7 (V900) reports capability (9, 0), while the image ships
``nvidia_cutlass_dsl``, so both probes return True and the router calls into
``cuda_dialect_init_library_once``, which fails on PPU with
``cudaErrorCallRequiresNewerDriver``.

The same capability probe also enables the BF16x3 router GEMM inside
``GateLinear`` (``allow_bf16x3_router_gemm`` on SM90 + FP32 weights), which
registers and dispatches the NVIDIA-only ``bf16x3_router_gemm_sm90`` CuTe
kernel. Both the warmup registration and the forward flag are gated off on
PPU 1.7 here; the router falls through to the tiers it already supports.

PPU 1.0 (8, 0) and 1.5 (8, 9) never satisfy the SM90+ precondition, so the
wrappers delegate to upstream verbatim there and on every non-PPU platform. On
PPU 1.7 the router falls through to the next tier it already supports.
"""

from __future__ import annotations

import importlib

from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_META = dict(
    reason=(
        "The CuTe DSL low-latency router GEMMs are gated on SM90+ plus an "
        "importable CUTLASS DSL, both of which hold on PPU 1.7; the kernels "
        "then call NVIDIA driver APIs PPU does not implement."
    ),
    remove_when=(
        "Upstream probes the router GEMM kernels through a platform-aware "
        "registry instead of CUDA capability plus a package import."
    ),
)

logger = init_logger(__name__)

_TARGETS = (
    ("vllm.model_executor.kernels.linear.cute_dsl.ll_bf16", "ll_bf16_gemm"),
    ("vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w", "ll_fp32w_gemm"),
)


def _make_wrapper(module_name: str, kernel_name: str, upstream):
    def is_available() -> bool:
        if current_platform.is_ppu() and current_platform.is_device_capability((9, 0)):
            logger.info_once(
                "PPU 1.7 disables the CuTe DSL %s router GEMM (NVIDIA-only); "
                "the router uses its next supported tier.",
                kernel_name,
            )
            return False
        return upstream()

    return is_available


for _module_name, _kernel_name in _TARGETS:
    try:
        _mod = importlib.import_module(_module_name)
    except ImportError as exc:
        logger.warning(
            "Skipping the CuTe DSL %s availability patch: %s cannot be imported (%s).",
            _kernel_name,
            _module_name,
            exc,
        )
        continue
    patch(_module_name, "is_available", **_META)(
        _make_wrapper(_module_name, _kernel_name, _mod.is_available)
    )


# ---------------------------------------------------------------------------
# GateLinear BF16x3 router GEMM (bf16x3_router_gemm_sm90 CuTe kernel).
# ---------------------------------------------------------------------------

_GATE_LINEAR_MODULE = "vllm.model_executor.layers.fused_moe.router.gate_linear"

_BF16X3_META = dict(
    reason=(
        "Upstream GateLinear enables allow_bf16x3_router_gemm on any "
        "CUDA-identity device reporting capability (9, 0) with FP32 router "
        "weights; V900 reports that capability, and bf16x3_router_gemm_sm90 "
        "is an NVIDIA CuTe DSL kernel that fails on PPU."
    ),
    remove_when=(
        "Upstream gates the BF16x3 router GEMM through a platform-aware "
        "registry instead of CUDA capability plus SM90 equality."
    ),
)


def _bf16x3_disabled_on_this_platform() -> bool:
    return current_platform.is_ppu() and current_platform.is_device_capability((9, 0))


def _make_warmup_wrapper(upstream_register):
    def _register_sm90_bf16x3_warmup(self, *args, **kwargs):
        if _bf16x3_disabled_on_this_platform():
            # Construction-time hook: skip registering the CuTe SM90 kernel.
            return None
        return upstream_register(self, *args, **kwargs)

    return _register_sm90_bf16x3_warmup


def _make_init_wrapper(upstream_init):
    def __init__(self, *args, **kwargs):
        upstream_init(self, *args, **kwargs)
        if _bf16x3_disabled_on_this_platform() and getattr(
            self, "allow_bf16x3_router_gemm", False
        ):
            # Forward tier dispatch re-reads this flag; clearing it keeps the
            # router on the tiers that are proven to work on PPU 1.7.
            self.allow_bf16x3_router_gemm = False
            logger.info_once(
                "PPU 1.7 disables the GateLinear BF16x3 router GEMM "
                "(NVIDIA-only CuTe kernel); the router uses its next "
                "supported tier."
            )

    return __init__


try:
    _gate_linear_mod = importlib.import_module(_GATE_LINEAR_MODULE)
except ImportError as exc:
    logger.warning(
        "Skipping the GateLinear BF16x3 patches: %s cannot be imported (%s).",
        _GATE_LINEAR_MODULE,
        exc,
    )
else:
    patch(
        _GATE_LINEAR_MODULE, "GateLinear._register_sm90_bf16x3_warmup", **_BF16X3_META
    )(_make_warmup_wrapper(_gate_linear_mod.GateLinear._register_sm90_bf16x3_warmup))
    patch(_GATE_LINEAR_MODULE, "GateLinear.__init__", **_BF16X3_META)(
        _make_init_wrapper(_gate_linear_mod.GateLinear.__init__)
    )
