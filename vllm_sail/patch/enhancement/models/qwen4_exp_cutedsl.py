# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen4Exp's NVIDIA CuTeDSL kernels off PPU."""

import sys

from vllm.platforms import current_platform

from vllm_sail.patch.utils import PATCH_MARKER, patch

_PROVIDER = "vllm.models.qwen4_exp.nvidia.ops.hc"
_CONSUMER = "vllm.models.qwen4_exp.nvidia.hyperconnection"
_NAME = "hc_up_gate_mix_small_m_supported"
_SKINNY_GEMM = "vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm"
_SKINNY_AVAILABLE = "ShapeDynamicSkinnyGemm.is_available"
_REASON = "PPU reuses SM8x capability IDs but cannot run NVIDIA CuTeDSL kernels."
_REMOVE_WHEN = "Upstream checks CuTeDSL availability on the active platform."


@patch(_PROVIDER, _NAME, reason=_REASON, remove_when=_REMOVE_WHEN)
def hc_up_gate_mix_small_m_supported(w_up, hc_count):
    if current_platform.is_ppu():
        return False
    original = getattr(hc_up_gate_mix_small_m_supported, PATCH_MARKER)[
        f"{_PROVIDER}.{_NAME}"
    ]
    return original(w_up, hc_count)


_consumer = sys.modules.get(_CONSUMER)
if _consumer is not None and getattr(_consumer, _NAME, None) is not hc_up_gate_mix_small_m_supported:
    patch(_CONSUMER, _NAME, reason=_REASON, remove_when=_REMOVE_WHEN)(
        hc_up_gate_mix_small_m_supported
    )


@patch(_SKINNY_GEMM, _SKINNY_AVAILABLE, reason=_REASON, remove_when=_REMOVE_WHEN)
def is_available():
    if current_platform.is_ppu():
        return False
    original = getattr(is_available, PATCH_MARKER)[f"{_SKINNY_GEMM}.{_SKINNY_AVAILABLE}"]
    return original()
