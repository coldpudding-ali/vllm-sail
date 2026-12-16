# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import weakref

import torch
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)

from vllm_sail.models.step5.expert_layout import (
    build_ep64_layout,
    build_replica_table,
    remap_topk_ids,
)


class Step5StaticReplicaRoutedExperts(RoutedExperts):
    def __init__(self, *args, ep_rank, **kwargs):
        super().__init__(*args, **kwargs)
        self.static_expert_ids = build_ep64_layout()[ep_rank * 6 : ep_rank * 6 + 6]
        self._loaded_static_shards = set()
        self.register_buffer(
            "static_replica_table",
            torch.tensor(
                build_replica_table(build_ep64_layout()),
                dtype=torch.int64,
                device=self.moe_config.device,
            ),
            persistent=False,
        )
        self.ep_rank = ep_rank

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError("Invalid static Step5 expert shard")
        success = False
        for local, logical in enumerate(self.static_expert_ids):
            if logical != expert_id:
                continue
            loaded = super().weight_loader(
                param,
                loaded_weight,
                weight_name,
                shard_id,
                self.ep_rank * 6 + local,
                return_success=True,
            )
            if loaded:
                self._loaded_static_shards.add((local, shard_id))
                success = True
        return success if return_success else None

    weight_loader.supports_moe_loading = True

    def validate_loaded_weights(self):
        if len(self._loaded_static_shards) != 18:
            raise ValueError("Static Step5 BF16 expert weights are incomplete")


class Step5StaticReplicaRouter(BaseRouter):
    def __init__(self, logical_router, ep_rank):
        super().__init__(top_k=logical_router.top_k, global_num_experts=352)
        self.logical_router = logical_router
        self.ep_rank = ep_rank
        self.experts_ref = None

    @property
    def routing_method_type(self):
        return self.logical_router.routing_method_type

    @property
    def kernel_routing_method_type(self):
        return self.logical_router.kernel_routing_method_type

    @property
    def supports_monolithic_kernels(self):
        return False

    def _compute_routing(
        self,
        hidden_states,
        router_logits,
        indices_type,
        *,
        input_ids=None,
    ):
        return self.logical_router.select_experts(
            hidden_states,
            router_logits,
            topk_indices_dtype=indices_type,
            input_ids=input_ids,
        )

    def _apply_eplb_mapping(self, topk_ids):
        return remap_topk_ids(
            topk_ids,
            self.experts_ref().static_replica_table,
            self.ep_rank,
        )


def static_moe_config(**kwargs):
    kwargs["num_logical_experts"] = 352
    return FusedMoEConfig(**kwargs)


def static_bf16_kwargs(kwargs):
    group = get_ep_group().device_group
    if group.size() != 64 or kwargs["num_experts"] != 352:
        raise ValueError("Static Step5 experts require EP64 and 352 logical experts")
    logical_router = create_fused_moe_router(
        top_k=kwargs["top_k"],
        global_num_experts=352,
        renormalize=kwargs["renormalize"],
        scoring_func=kwargs["scoring_func"],
        e_score_correction_bias=kwargs["e_score_correction_bias"],
        routed_scaling_factor=kwargs["routed_scaling_factor"],
    )
    return dict(
        num_experts=384,
        router=Step5StaticReplicaRouter(logical_router, group.rank()),
        moe_config_cls=static_moe_config,
        routed_experts_cls=Step5StaticReplicaRoutedExperts,
        routed_experts_args={"ep_rank": group.rank()},
    )


def bind_static_router(runner):
    runner.router.experts_ref = weakref.ref(runner.routed_experts)
    return runner
