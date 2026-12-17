# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local Inkling2 projections without changing quantized layer storage."""

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.models.inkling2.nvidia.ops.linear import linear as bf16_linear


def linear(
    layer: LinearBase,
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    start: int = 0,
    size: int | None = None,
) -> torch.Tensor:
    """Apply before slicing to keep backend-specific weight layouts opaque."""
    width = layer.output_size_per_partition
    if size is None:
        size = width - start
    if start < 0 or size <= 0 or start + size > width:
        raise ValueError(f"Invalid projection range ({start}, {size}) for {width}")
    if layer.bias is not None:
        raise ValueError("Inkling2 attention projections must be bias-free")
    if isinstance(layer.quant_method, UnquantizedLinearMethod):
        result = bf16_linear(x, layer.weight.narrow(0, start, size))
    else:
        result = layer.quant_method.apply(layer, x.contiguous(), bias=None)
        result = result.narrow(-1, start, size)
    return result if out is None else out.copy_(result)
