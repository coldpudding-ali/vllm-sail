# SPDX-License-Identifier: Apache-2.0
"""GLM routed MegaMoE banks with checkpoint-native shared experts."""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy

import torch
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MegaMoEActivation,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import is_weights_pre_processed

from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
    PPUDeepGemmMegaMoEExperts,
)
from vllm_sail.utils.deep_gemm_mega import (
    MEGA_MOE_FP8_CHANNELWISE,
    MEGA_MOE_INT8_CHANNELWISE,
    check_channelwise_expert_projections,
)


def select_weight_format(quant_config, prefix, num_experts):
    if quant_config is not None and quant_config.get_name() == "compressed-tensors":
        quant_type = check_channelwise_expert_projections(
            quant_config,
            prefix,
            num_experts,
            ("gate_proj", "up_proj", "down_proj"),
            quant_type=None,
        )
        return (
            MEGA_MOE_INT8_CHANNELWISE
            if quant_type == "int"
            else MEGA_MOE_FP8_CHANNELWISE
        )
    if quant_config is not None and quant_config.get_name() == "mxfp4":
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            is_layer_skipped,
        )

        ignored = quant_config.ignored_layers or []
        for expert_id in range(num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                name = f"{prefix}.{expert_id}.{projection}"
                if is_layer_skipped(
                    prefix=name,
                    ignored_layers=ignored,
                    fused_mapping=quant_config.packed_modules_mapping,
                ):
                    raise ValueError(
                        f"{name}: MegaMoE requires quantized MXFP4 experts."
                    )
        return MEGA_MOE_MXFP4
    raise ValueError("GLM PPU MegaMoE requires channelwise W8A8 or MXFP4 weights.")


def initialize_mega_moe(owner, vllm_config, config, quant_config, prefix):
    """GLM-5-Next owns its shared experts inside the bank."""
    owner.experts = build_mega_moe_experts(
        vllm_config,
        config,
        quant_config,
        f"{prefix}.experts",
        ep_size=owner.ep_size,
        num_experts=owner.n_physical_experts,
        experts_start_idx=owner.physical_expert_start,
    )
    owner.mega_renormalize = config.norm_topk_prob


def build_mega_moe_experts(
    vllm_config,
    config,
    quant_config,
    prefix,
    *,
    ep_size,
    num_experts,
    experts_start_idx,
    external_shared=False,
):
    """Build contiguous EP banks for GLM-5-Next and GLM MoE DSA."""
    parallel = vllm_config.parallel_config
    if not parallel.enable_expert_parallel:
        raise NotImplementedError("GLM PPU MegaMoE requires expert parallel.")
    if parallel.enable_eplb or parallel.eplb_config.num_redundant_experts:
        raise ValueError("GLM PPU MegaMoE does not support EPLB or redundant experts.")
    if parallel.enable_dbo or parallel.ubatch_size > 1:
        raise ValueError("GLM PPU MegaMoE requires serial microbatches.")
    if getattr(parallel, "expert_placement_strategy", "linear") != "linear":
        raise ValueError("GLM PPU MegaMoE requires linear expert placement.")
    if (config.n_group or 1) > 1 or (config.topk_group or 1) > 1:
        raise ValueError("GLM PPU MegaMoE requires one expert group.")
    if config.scoring_func != "sigmoid" or config.topk_method != "noaux_tc":
        raise ValueError(
            "GLM PPU MegaMoE requires sigmoid routing with correction bias."
        )
    if not 1 <= ep_size <= 64 or num_experts % ep_size:
        raise ValueError(
            "GLM MegaMoE requires EP <= 64 and evenly partitioned experts."
        )
    max_top_k = min(16, num_experts)
    if not 1 <= config.num_experts_per_tok <= max_top_k:
        raise ValueError(f"GLM MegaMoE requires top-k between 1 and {max_top_k}.")
    weight_format = select_weight_format(quant_config, prefix, num_experts)
    # INT8 and W4A4 share the power-of-two rank lookup in the dispatch layout.
    if weight_format in (MEGA_MOE_INT8_CHANNELWISE, MEGA_MOE_MXFP4):
        if ep_size & (ep_size - 1):
            raise ValueError("INT8 and MXFP4 MegaMoE require a power-of-two EP size.")
    budget = max(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.compilation_config.max_cudagraph_capture_size or 0,
    )
    return PPUGlmMegaMoEExperts(
        vllm_config,
        num_experts=num_experts,
        num_local_experts=num_experts // ep_size,
        experts_start_idx=experts_start_idx,
        num_logical_experts=num_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        activation=MegaMoEActivation(
            "swiglu", clamp=getattr(config, "swiglu_limit", None)
        ),
        weight_format=weight_format,
        mma_type="fp4xfp4" if weight_format == MEGA_MOE_MXFP4 else None,
        max_num_tokens=budget,
        prefix=prefix,
        config=config,
        external_shared=external_shared,
        quant_config=quant_config,
    )


def forward_mega_moe(owner, hidden_states, already_sequence_parallel, upstream):
    tokens = hidden_states.shape[0]
    shard = owner.tp_size > 1 and not already_sequence_parallel
    shared_output = None
    if owner.experts.shared_experts_use_tp and owner.experts.shared_experts is not None:
        shared_input = hidden_states
        if owner.tp_size > 1 and already_sequence_parallel:
            shared_input = tensor_model_parallel_all_gather(shared_input, 0)
        shared_output = owner.experts.shared_experts(shared_input)
        if owner.tp_size > 1:
            shared_output = sequence_parallel_chunk(shared_output)
    context = nullcontext()
    if shard:
        hidden_states = sequence_parallel_chunk(hidden_states)
    if owner.tp_size > 1 and is_forward_context_available():
        original = get_forward_context()
        if original.is_padding is not None:
            sharded = copy(original)
            # Chunk valid rows so newly padded rows stay marked as padding.
            sharded.is_padding = ~sequence_parallel_chunk(
                (~original.is_padding)[:, None]
            ).flatten()
            context = override_forward_context(sharded)
    with context:
        output = upstream(owner, hidden_states, already_sequence_parallel=True)
    if shared_output is not None:
        output += shared_output
    if shard:
        output = tensor_model_parallel_all_gather(output, 0)[:tokens]
    return output


class PPUGlmMegaMoEExperts(PPUDeepGemmMegaMoEExperts):
    def __init__(
        self, vllm_config, *, config, quant_config, external_shared=False, **kwargs
    ):
        super().__init__(vllm_config, **kwargs)
        self.weight_block_size = None
        self.ready = False
        self.pool = None
        self._loaded_shards = set()
        self._loaded_shared = set()
        self._require_complete = vllm_config.load_config.load_format != "dummy"
        self.shared_experts = None
        self.shared_experts_use_tp = (
            not external_shared
            and self.weight_format == MEGA_MOE_INT8_CHANNELWISE
            and not vllm_config.parallel_config.use_sequence_parallel_moe
        )
        if not external_shared and config.n_shared_experts:
            from vllm.models.glm5next.common.model import Glm5NextMLP

            self.shared_experts = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=not self.shared_experts_use_tp,
                reduce_results=self.shared_experts_use_tp,
                prefix=f"{self.prefix.removesuffix('.experts')}.shared_experts",
                swiglu_limit=config.swiglu_limit,
            )
        self._expected_shared = set()
        if self.shared_experts is not None:
            for name, _ in self.shared_experts.named_parameters():
                shards = (0, 1) if name.startswith("gate_up_proj.") else (None,)
                self._expected_shared.update((name, shard) for shard in shards)

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        if self.ready:
            raise RuntimeError(
                "GLM MegaMoE weights cannot be reloaded after preparation."
            )
        success = super().weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=True
        )
        if success:
            is_scale = "scale" in weight_name
            for local_id in self._map_global_expert_id(expert_id):
                self._loaded_shards.add((local_id, shard_id, is_scale))
        return success if return_success else None

    weight_loader.supports_moe_loading = True

    def load_shared_expert_weight(self, name, loaded_weight):
        if self.ready:
            raise RuntimeError(
                "GLM MegaMoE weights cannot be reloaded after preparation."
            )
        parent, separator, relative = name.partition(".shared_experts.")
        if not separator or self.shared_experts is None:
            raise ValueError(f"Unexpected shared-expert weight: {name}")
        projection, separator, suffix = relative.partition(".")
        if not separator or projection not in ("gate_proj", "up_proj", "down_proj"):
            raise ValueError(f"Unexpected shared-expert projection: {name}")
        shard = {"gate_proj": 0, "up_proj": 1, "down_proj": None}[projection]
        target = "down_proj" if shard is None else "gate_up_proj"
        relative = f"{target}.{suffix}"
        param = dict(self.shared_experts.named_parameters())[relative]
        loader = getattr(param, "weight_loader", default_weight_loader)
        if shard is None:
            loader(param, loaded_weight)
        else:
            loader(param, loaded_weight, shard)
        self._loaded_shared.add((relative, shard))
        return f"{parent}.experts.shared_experts.{relative}"

    @torch.no_grad()
    def process_weights_after_loading(self):
        if self.ready or self.w13_weight.is_meta:
            return
        if self._require_complete and not is_weights_pre_processed():
            expected = {
                (expert, shard, is_scale)
                for expert in range(self.num_local_experts)
                for shard in ("w1", "w2", "w3")
                for is_scale in (False, True)
            }
            missing = expected - self._loaded_shards
            if missing:
                raise ValueError(
                    f"{self.prefix}: incomplete MegaMoE expert shards: {sorted(missing)}"
                )
            missing_shared = self._expected_shared - self._loaded_shared
            if missing_shared:
                raise ValueError(
                    f"{self.prefix}: incomplete shared-expert shards: "
                    f"{sorted(missing_shared)}"
                )
        super().process_weights_after_loading()
        self.ready = True

    def get_symm_buffer(self):
        if self.pool is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up GLM MegaMoE before CUDA graph capture.")
            self._synchronize_first_launch()
            self.pool = super().get_symm_buffer()
        return self.pool

    def forward(self, hidden_states, topk_weights, topk_ids):
        if not self.ready:
            raise RuntimeError("GLM MegaMoE weights must be prepared before inference.")
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError("GLM MegaMoE requires BF16 hidden states.")
        self.get_symm_buffer()
        return super().forward(
            hidden_states,
            topk_weights,
            topk_ids,
            shared_experts=None if self.shared_experts_use_tp else self.shared_experts,
        )
