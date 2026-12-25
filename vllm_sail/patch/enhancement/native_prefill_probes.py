# SPDX-License-Identifier: Apache-2.0
"""Keep CUDA-compatible PPU devices on implemented prefill paths."""

import sys

from vllm import _custom_ops as ops
from vllm.model_executor.layers.mamba.ops import gdn_prefill_conv as gdn
from vllm.platforms import current_platform

from vllm_sail import _custom_ops as sail_ops
from vllm_sail.patch.utils import patch

_original_gdn = gdn.gdn_prefill_conv_supported
_original_ihc = ops.ihc_boundary_supported
_original_ihc_boundary = ops.ihc_boundary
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
    "ihc_boundary_supported",
    reason="Route HY V4 iHC boundary support probe on PPU to native _ppu_C::hy_v4_ihc_boundary when available, preserving fallback otherwise.",
    remove_when="Upstream vLLM supports out-of-tree plugin dispatch for ihc_boundary.",
)
def ihc_boundary_supported(hc_mult, hidden_size, *, fp8_out=False):
    if current_platform.is_ppu():
        return sail_ops.hy_v4_ihc_boundary_supported(hc_mult, hidden_size, fp8_out=fp8_out)
    return (not fp8_out or hidden_size % 512 == 0) and _original_ihc(hc_mult, hidden_size)


@patch(
    "vllm._custom_ops",
    "ihc_boundary",
    reason="Dispatch HY V4 iHC boundary on PPU to native _ppu_C::hy_v4_ihc_boundary when available.",
    remove_when="Upstream vLLM supports out-of-tree plugin dispatch for ihc_boundary.",
)
def ihc_boundary(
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
    round_before_norm=False,
    fp8_out=False,
    post_eps=None,
):
    if current_platform.is_ppu() and sail_ops.ensure_hy_v4_ihc_ops_initialized():
        return sail_ops.hy_v4_ihc_boundary(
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
    return _original_ihc_boundary(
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
