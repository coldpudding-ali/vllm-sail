# SPDX-License-Identifier: Apache-2.0
"""QuantFP8 fused norm context and PPU quantization selection."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.quantization import input_quant_fp8 as _quant
from vllm.platforms import current_platform

from vllm_sail import envs as ppu_envs
from vllm_sail._custom_ops import (
    can_row_quant,
    row_quant_fp8,
)
from vllm_sail.patch.utils import patch

_META = dict(
    reason="PPU QuantFP8 consumes fused RMSNorm context and selects optimized per-token and group quantization.",
    remove_when="Upstream QuantFP8 exposes fused norm and platform quantization hooks.",
)
_original = _quant.QuantFP8.forward_cuda


@patch(_quant.__name__, "QuantFP8.set_fused_rmsnorm", allow_missing=True, **_META)
def set_fused_rmsnorm(self, residual, weight, epsilon):
    self._fused_rmsnorm = (
        (residual, weight, epsilon)
        if residual is not None and weight is not None
        else None
    )


@patch(_quant.__name__, "QuantFP8.forward_cuda", **_META)
def forward_cuda(self, x, scale=None, scale_ub=None, use_triton=False):
    context = getattr(self, "_fused_rmsnorm", None)
    self._fused_rmsnorm = None
    if context is not None:
        from vllm_sail.model_executor.layers.quantization.utils.fused_add_rmsnorm_quant import (
            fused_add_rmsnorm_group_quant,
        )

        residual, weight, epsilon = context
        q, scales, _ = fused_add_rmsnorm_group_quant(
            x,
            residual,
            weight,
            epsilon,
            group_size=self.group_size,
            column_major_scales=self.column_major_scales,
        )
        return q, scales
    # PPU MODIFICATION: begin
    # The opt-in row quantizer also supports an explicit scale upper bound.
    if (
        not self.is_group_quant
        and current_platform.is_ppu()
        and ppu_envs.VLLM_SAIL_OPT_PER_TOKEN_FP8
        and self.use_per_token_if_dynamic
        and not self.static
        and scale is None
        and self.num_token_padding is None
        and _quant._FP8_DTYPE == torch.float8_e4m3fn
        and can_row_quant(x)
    ):
        return row_quant_fp8(x, scale_ub)
    # Use HGGC by default on M890. Keep the upstream op visible to compiler
    # fusion and preserve upstream handling of padding and scale bounds.
    if (
        not self.is_group_quant
        and not self.static
        and self.use_per_token_if_dynamic
        and scale is None
        and scale_ub is None
        and self.num_token_padding is None
        and not torch.compiler.is_compiling()
        and x.ndim == 2
        and x.shape[1] > 0
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and _quant._FP8_DTYPE == torch.float8_e4m3fn
        and current_platform.is_ppu()
        and x.device.index == torch.cuda.current_device()
        and current_platform.is_device_capability((8, 9), device_id=x.device.index)
    ):
        from vllm_sail._custom_ops import per_token_fp8_quant

        return per_token_fp8_quant(x)
    # PPU MODIFICATION: end
    if (
        self.is_group_quant
        and current_platform.is_ppu()
        and ppu_envs.VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT
        and not self.static
        and not self.use_ue8m0
        and x.ndim in (2, 3)
        and x.is_contiguous()
    ):
        assert scale is None, "Dynamic group quantization does not use scale"
        from vllm_sail.model_executor.layers.quantization.utils.group_quant import (
            per_token_group_quant_fp8_ppu_opt,
        )

        return per_token_group_quant_fp8_ppu_opt(
            x,
            group_size=self.group_size,
            column_major_scales=self.column_major_scales,
            tma_aligned_scales=self.tma_aligned_scales,
            dtype=_quant._FP8_DTYPE,
            use_ue8m0=self.use_ue8m0,
        )
    return _original(self, x, scale, scale_ub, use_triton)
