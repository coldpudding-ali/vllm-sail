# SPDX-License-Identifier: Apache-2.0
"""GLM MoE DSA adapter for the legacy DeepseekV2MoE runner interface."""

from __future__ import annotations

from torch import nn
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    fused_grouped_topk,
)

from vllm_sail.models.glm_mega_moe import build_mega_moe_experts, forward_mega_moe

logger = init_logger(__name__)


class GlmDsaMegaMoE(nn.Module):
    """Keep the main and MTP loaders' experts.routed_experts parameter names."""

    def __init__(
        self,
        vllm_config,
        config,
        *,
        gate,
        shared_experts,
        quant_config,
        prefix,
        num_experts,
        top_k,
        routed_scaling_factor,
        renormalize,
        is_sequence_parallel,
        reduce_results,
        fuse_shared_experts,
        **kwargs,
    ):
        super().__init__()
        if fuse_shared_experts or not reduce_results:
            raise ValueError(
                "GLM DSA MegaMoE requires separate shared experts and reduced results."
            )
        if quant_config is None or quant_config.get_name() not in (
            "compressed-tensors",
            "mxfp4",
        ):
            raise ValueError(
                "GLM DSA MegaMoE requires channelwise W8A8 or MXFP4 weights."
            )
        if gate.e_score_correction_bias is None:
            raise ValueError("GLM DSA MegaMoE requires a correction bias.")
        if (
            num_experts != config.n_routed_experts
            or top_k != config.num_experts_per_tok
        ):
            raise ValueError(
                "GLM DSA MegaMoE routing geometry does not match the checkpoint."
            )
        if vllm_config.parallel_config.expert_placement_strategy != "linear":
            raise ValueError("GLM DSA MegaMoE requires linear expert placement.")
        self.gate = gate
        self.shared_experts = shared_experts
        self.tp_size = get_tensor_model_parallel_world_size()
        self.is_sequence_parallel = is_sequence_parallel
        self.routed_scaling_factor = routed_scaling_factor
        self.renormalize = renormalize
        ep = get_ep_group()
        self.routed_experts = build_mega_moe_experts(
            vllm_config,
            config,
            quant_config,
            prefix,
            ep_size=ep.world_size,
            num_experts=num_experts,
            experts_start_idx=ep.rank_in_group * (num_experts // ep.world_size),
            external_shared=True,
        )
        logger.info(
            "GLM DSA MegaMoE %s: EP=%d, local experts=%d, top_k=%d",
            prefix,
            ep.world_size,
            self.routed_experts.num_local_experts,
            top_k,
        )

    @property
    def experts(self):
        return self.routed_experts

    def _routed(self, hidden_states, *, already_sequence_parallel):
        logits, _ = self.gate(hidden_states)
        weights, ids = fused_grouped_topk(
            hidden_states,
            logits,
            self.routed_experts.top_k,
            self.renormalize,
            self.gate.e_score_correction_bias.data,
            num_expert_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return self.routed_experts(hidden_states, weights, ids)

    def forward(self, hidden_states, router_logits):
        # DeepseekV2MoE passes the gate input as router_logits and performs
        # sequence chunking itself when sequence parallelism is enabled.
        output = forward_mega_moe(
            self, hidden_states, self.is_sequence_parallel, GlmDsaMegaMoE._routed
        )
        if self.shared_experts is not None:
            shared = self.shared_experts(hidden_states)
            # The legacy shared MLP uses reduce_results=False. Reduce only
            # the TP-sharded shared output. MegaMoE has already combined EP.
            if self.tp_size > 1 and not self.is_sequence_parallel:
                shared = tensor_model_parallel_all_reduce(shared)
            output += shared
        return output
