# SPDX-License-Identifier: Apache-2.0
"""Double the K extent for packed-MXFP4 expert problems on PPU.

``FusedMoEExpertsModular.moe_problem_size`` derives the GEMM K extent from
``a1.size(-1)``. PPU's MXFP4 experts pack two e2m1 values per uint8, so the
trailing activation dimension is ``hidden_size // 2`` and the true K is twice
what upstream computes. The in-tree fork patches exactly this method; none of
the plugin's expert classes override it, so without this patch their workspace
and shape derivation runs with a halved K.

Delegating: upstream computes everything, and only the PPU packed-MXFP4 case
fixes up K.
"""

from __future__ import annotations

import inspect

import torch
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEExpertsModular,
)

from vllm_sail.patch.utils import patch

_upstream_moe_problem_size = FusedMoEExpertsModular.moe_problem_size

# The in-tree fork already carries this fix; detect it so applying the patch
# on top of fork source (test mode B) does not double K twice.
try:
    _UPSTREAM_ALREADY_DOUBLES_K = "K * 2" in inspect.getsource(
        _upstream_moe_problem_size
    )
except (OSError, TypeError):
    _UPSTREAM_ALREADY_DOUBLES_K = False


@patch(
    "vllm.model_executor.layers.fused_moe.modular_kernel",
    "FusedMoEExpertsModular.moe_problem_size",
    reason=(
        "PPU's MXFP4 experts pack two e2m1 values per uint8, so the trailing "
        "activation dimension is hidden_size // 2; upstream derives K from it "
        "unchanged and the PPU experts' workspace/shape derivation would run "
        "with a halved K."
    ),
    remove_when=(
        "upstream derives K from the weight/quant metadata instead of the "
        "packed activation extent, or the PPU MXFP4 experts override "
        "moe_problem_size themselves."
    ),
)
def moe_problem_size(self, a1, w1, w2, topk_ids):
    E, M, N, K, topk = _upstream_moe_problem_size(self, a1, w1, w2, topk_ids)

    from vllm.platforms import current_platform

    if (
        not _UPSTREAM_ALREADY_DOUBLES_K
        and current_platform.is_ppu()
        and w1.dtype == torch.uint8
        and a1.dtype == torch.uint8
    ):
        K = K * 2
    return E, M, N, K, topk


from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts

_upstream_supported = FusedMoEExperts.is_supported_config


@patch(
    "vllm.model_executor.layers.fused_moe.modular_kernel",
    "FusedMoEExperts._supports_bias",
    allow_missing=True,
    reason="PPU expert classes declare whether their GEMM supports expert bias.",
    remove_when="FusedMoEExperts exposes a bias capability method.",
)
@staticmethod
def _supports_bias():
    return True


@patch(
    "vllm.model_executor.layers.fused_moe.modular_kernel",
    "FusedMoEExperts.is_supported_config",
    reason="Explicit and automatic DeepGEMM selection must reject unsupported bias.",
    remove_when="FusedMoEExperts checks its bias capability during configuration selection.",
)
def is_supported_config(cls, moe_config, weight_key, activation_key, activation_format):
    supported, reason = _upstream_supported(
        cls, moe_config, weight_key, activation_key, activation_format
    )
    if supported and moe_config.has_bias and not cls._supports_bias():
        return False, "kernel does not support bias"
    return supported, reason


from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

_upstream_kernel_apply = FusedMoEKernel.apply


def _max_tokens_across_dp() -> int:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return 0
    dp_metadata = get_forward_context().dp_metadata
    if dp_metadata is None:
        return 0
    if dp_metadata.local_sizes is not None:
        return max(dp_metadata.local_sizes)
    return int(dp_metadata.num_tokens_across_dp_cpu.max())


@patch(
    "vllm.model_executor.layers.fused_moe.modular_kernel",
    "FusedMoEKernel.apply",
    reason=(
        "VLLM_SAIL_DEEPEP_LL_MAX_TOKENS caps the DeepEP low-latency capacity "
        "below max_num_batched_tokens, so larger MoE batches must run as "
        "rank-aligned dispatch/combine chunks."
    ),
    remove_when=(
        "upstream chunks MoE batches above the prepare/finalize per-rank "
        "token capacity."
    ),
)
def apply(
    self,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    apply_router_weight_on_input,
    shared_experts=None,
    shared_experts_input=None,
):
    from vllm.platforms import current_platform

    capacity = None
    if (
        current_platform.is_ppu()
        and not self.is_monolithic
        and self.moe_config.moe_parallel_config.use_deepep_ll_kernels
    ):
        capacity = self.prepare_finalize.max_num_tokens_per_rank()
    num_tokens = hidden_states.size(0)
    max_tokens = (
        max(num_tokens, _max_tokens_across_dp())
        if capacity is not None and capacity < self.moe_config.max_num_tokens
        else 0
    )
    if capacity is None or max_tokens <= capacity:
        return _upstream_kernel_apply(
            self,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            apply_router_weight_on_input,
            shared_experts,
            shared_experts_input,
        )

    from vllm.v1.worker.ubatching import dbo_enabled

    from vllm_sail.model_executor.layers.fused_moe.deepep_ll_chunking import (
        chunked_apply,
        plan_chunks,
    )

    if dbo_enabled():
        raise RuntimeError("DeepEP LL token chunking does not support DBO")

    def apply_chunk(x, weights, ids, shared, shared_input):
        return _upstream_kernel_apply(
            self,
            x,
            w1,
            w2,
            weights,
            ids,
            activation,
            global_num_experts,
            expert_map,
            apply_router_weight_on_input,
            shared,
            shared_input,
        )

    return chunked_apply(
        apply_chunk,
        hidden_states,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
        plan_chunks(num_tokens, max_tokens, capacity),
        lambda out: isinstance(out, UnfinalizedMoEOutput),
    )
