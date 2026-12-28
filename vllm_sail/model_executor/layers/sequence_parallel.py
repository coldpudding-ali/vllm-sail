# SPDX-License-Identifier: Apache-2.0
"""Token-sharded activation transport for sequence-parallel projections."""

from __future__ import annotations

from collections.abc import Callable

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather

logger = init_logger(__name__)


def sp_all_gather_fp8(
    shard: torch.Tensor,
    num_tokens: int,
    quantizer: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> QuantizedActivation:
    """Gather equal-sized shards of complete rows, with TP padding at the end.

    The consumer's dynamic per-token quantizer must return E4M3 data and
    one FP32 scale per row. Transport FP8 bits as bytes, without conversion.
    Both collectives must use the same TP group and rank order.
    """
    data, scale = quantizer(shard)
    gathered = sp_all_gather(data.view(torch.uint8))[:num_tokens]
    scales = sp_all_gather(scale.view(-1, 1))[:num_tokens]
    return QuantizedActivation(
        data=gathered.view(data.dtype),
        scale=scales,
        orig_dtype=shard.dtype,
        orig_shape=gathered.shape,
        quant_key=kFp8DynamicTokenSym,
    )


def gather_for_linear(
    shard: torch.Tensor, num_tokens: int, linear: torch.nn.Module, min_tokens: int
) -> torch.Tensor | QuantizedActivation:
    """Choose the same collective sequence on every TP rank."""
    if (
        min_tokens > 0
        and shard.ndim == 2
        and shard.shape[0] >= min_tokens
        and shard.dtype == torch.bfloat16
        and get_input_quant_key(linear) == kFp8DynamicTokenSym
        and getattr(linear, "input_scale", None) is None
        and getattr(linear, "input_scale_ub", None) is None
    ):
        kernel = getattr(getattr(linear, "scheme", None), "fp8_linear", None)
        if kernel is not None and kernel.input_quant_key() == kFp8DynamicTokenSym:
            if not torch.compiler.is_compiling():
                logger.info_once(
                    "Using FP8 sequence-parallel AllGather with FP32 scales"
                )
            return sp_all_gather_fp8(shard, num_tokens, kernel.quant_fp8)
    return sp_all_gather(shard)[:num_tokens]
