# SPDX-License-Identifier: Apache-2.0
"""Keep CUDA-compatible PPU devices on implemented prefill paths."""

import sys

from vllm import _custom_ops as ops
from vllm.model_executor.layers.mamba.ops import gdn_prefill_conv as gdn
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_original_gdn = gdn.gdn_prefill_conv_supported
_original_ihc = ops.hy_v4_ihc_boundary_supported
_gdn_meta = dict(
    reason="PPU has a schema-only GDN prefill conv stub and needs the separate conv and post-conv kernels.",
    remove_when="GDN checks for a device implementation or the fused conv is ported to PPU.",
)


@patch("vllm.model_executor.layers.mamba.ops.gdn_prefill_conv", "gdn_prefill_conv_supported", **_gdn_meta)
def gdn_prefill_conv_supported(x, weight, conv_states, head_k_dim, head_v_dim):
    return not current_platform.is_ppu() and _original_gdn(
        x, weight, conv_states, head_k_dim, head_v_dim
    )


_consumer = sys.modules.get("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
if getattr(_consumer, "gdn_prefill_conv_supported", None) is _original_gdn:
    patch("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", "gdn_prefill_conv_supported", **_gdn_meta)(gdn_prefill_conv_supported)


@patch(
    "vllm._custom_ops",
    "hy_v4_ihc_boundary_supported",
    reason="HY V4 treats the PPU IHC boundary schema as a fused CUDA implementation.",
    remove_when="HY V4 checks for a device implementation or the fused boundary is ported to PPU.",
)
def hy_v4_ihc_boundary_supported(hc_mult, hidden_size):
    return not current_platform.is_ppu() and _original_ihc(hc_mult, hidden_size)
