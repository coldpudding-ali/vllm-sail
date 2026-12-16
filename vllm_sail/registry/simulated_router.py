# SPDX-License-Identifier: Apache-2.0

from functools import cache

_registered = False
_worker_generators = {}


def uniform_simulation_enabled():
    from vllm import envs
    from vllm.platforms import current_platform

    return current_platform.is_ppu() and envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY in {
        "uniform_random",
        "fused_uniform_random",
    }


@cache
def _get_uniform_generator(device, seed):
    import torch

    return torch.Generator(device=device).manual_seed(seed)


def initialize_worker_routing(vllm_config, device):
    import torch

    model_config = vllm_config.model_config
    seed = model_config.seed
    if model_config.is_moe and vllm_config.parallel_config.enable_expert_parallel:
        from vllm.distributed import get_ep_group

        seed = (seed + get_ep_group().rank_in_group) % (1 << 64)
    # The worker reseeds Torch after capture, but routing must keep the captured stream.
    _worker_generators[device] = torch.Generator(device=device).manual_seed(seed)


def get_uniform_routing_generator(device):
    import torch

    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if (generator := _worker_generators.get(device)) is not None:
        return generator
    return _get_uniform_generator(device, torch.initial_seed())


def register_routing_generator(graph):
    import torch

    graph.register_generator_state(get_uniform_routing_generator(torch.device("cuda")))


def register():
    global _registered
    if _registered or not uniform_simulation_enabled():
        return

    import torch
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        DistributionBasedRouting,
        RoutingSimulator,
    )

    if "fused_uniform_random" in RoutingSimulator.get_available_strategies():
        raise RuntimeError("fused_uniform_random is already registered")

    class UniformRouting(DistributionBasedRouting):
        def _sample_expert_ids(
            self, num_tokens, num_experts, top_k, device, indices_type
        ):
            scores = torch.rand(
                num_tokens,
                num_experts,
                device=device,
                generator=get_uniform_routing_generator(device),
            )
            return torch.topk(scores, top_k, dim=-1, sorted=False).indices.to(
                indices_type
            )

        def generate_monolithic_logits(self, router_logits):
            if not self.supports_monolithic_logits:
                return super().generate_monolithic_logits(router_logits)
            return -torch.rand(
                router_logits.shape,
                dtype=router_logits.dtype,
                device=router_logits.device,
                generator=get_uniform_routing_generator(router_logits.device),
            )

    class FusedUniformRouting(UniformRouting):
        @property
        def supports_monolithic_logits(self):
            return False

        def route_tokens(self, hidden_states, router_logits, top_k, indices_type=None):
            indices_type = torch.int64 if indices_type is None else indices_type
            if (
                hidden_states.device.type != "cuda"
                or router_logits.shape[-1] != 352
                or top_k != 8
                or indices_type not in (torch.int32, torch.int64)
            ):
                return super().route_tokens(
                    hidden_states, router_logits, top_k, indices_type
                )

            from vllm_sail import _custom_ops as ops

            rows = hidden_states.shape[0]
            ids = torch.empty(
                (rows, 8), dtype=indices_type, device=hidden_states.device
            )
            weights = torch.empty(
                (rows, 8), dtype=torch.float32, device=hidden_states.device
            )
            ops.step5_uniform_random(
                ids, weights, get_uniform_routing_generator(hidden_states.device)
            )
            return weights, ids

    uniform = UniformRouting(distribution="uniform", mean=0.0, std=1.0)
    fused = FusedUniformRouting(distribution="uniform")
    RoutingSimulator.register_strategy("uniform_random", uniform)
    RoutingSimulator.register_strategy("fused_uniform_random", fused)
    _registered = True
