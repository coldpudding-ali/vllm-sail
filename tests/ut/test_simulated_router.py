# SPDX-License-Identifier: Apache-2.0
import importlib
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.modules import load_patch
from tests.support.source import function


@dataclass(frozen=True)
class Device:
    type: str
    index: int | None = None


class Tensor:
    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.values = np.zeros(shape, dtype=np.float32 if dtype == "f32" else np.int64)

    def to(self, dtype):
        self.dtype = dtype
        return self

    def __neg__(self):
        self.values *= -1
        return self


class ReferenceRouting:
    def __init__(self, distribution, **kwargs):
        pass

    @property
    def supports_monolithic_logits(self):
        return True

    def route_tokens(self, hidden, logits, top_k, indices_type=None):
        weights = Tensor((hidden.shape[0], top_k), "f32", hidden.device)
        weights.values.fill(1)
        return weights, self._sample_expert_ids(
            hidden.shape[0],
            logits.shape[-1],
            top_k,
            hidden.device,
            indices_type or "i64",
        )


@pytest.fixture
def routing_api(modules, monkeypatch):
    state = NS(seed=123, rank=0, draws=[])
    platform = NS(is_ppu=lambda: True)
    existing = ReferenceRouting("uniform")
    strategies = {"uniform_random": existing}

    class Registry:
        get_available_strategies = staticmethod(lambda: list(strategies))
        register_strategy = staticmethod(
            lambda name, strategy: strategies.update({name: strategy})
        )

    class Generator:
        def __init__(self, device):
            self.device = device

        def manual_seed(self, seed):
            self.seed = seed
            return self

    def native(ids, weights, rng):
        state.draws.append(rng)
        ids.values[:] = np.arange(8)
        weights.values.fill(1)

    def rand(*shape, dtype="f32", device, generator):
        state.draws.append(generator)
        result = Tensor(shape[0] if len(shape) == 1 else shape, dtype, device)
        result.values.fill(0.25)
        return result

    def topk(scores, k, dim, sorted):
        assert dim == -1 and not sorted
        ids = Tensor((scores.shape[0], k), "i64", scores.device)
        ids.values[:] = np.arange(k)[::-1]
        return NS(indices=ids)

    modules("vllm.platforms", current_platform=platform)
    modules("vllm.envs", VLLM_MOE_ROUTING_SIMULATION_STRATEGY="fused_uniform_random")
    modules("vllm.distributed", get_ep_group=lambda: NS(rank_in_group=state.rank))
    modules("vllm_sail._custom_ops", step5_uniform_random=native)
    modules(
        "vllm.model_executor.layers.fused_moe.router.routing_simulator_router",
        DistributionBasedRouting=ReferenceRouting,
        RoutingSimulator=Registry,
    )
    modules(
        "torch",
        int32="i32",
        int64="i64",
        float32="f32",
        device=Device,
        cuda=NS(current_device=lambda: 0),
        Generator=Generator,
        initial_seed=lambda: state.seed,
        empty=lambda shape, *, dtype, device: Tensor(shape, dtype, device),
        rand=rand,
        topk=topk,
        inference_mode=lambda: lambda fn: fn,
    )
    module = importlib.import_module("vllm_sail.registry.simulated_router")
    monkeypatch.setattr(module, "_registered", False)
    monkeypatch.setattr(module, "_worker_generators", {})
    module._get_uniform_generator.cache_clear()
    return NS(
        module=module,
        strategies=strategies,
        existing=existing,
        platform=platform,
        state=state,
    )


def test_registration_is_idempotent_and_preserves_other_providers(routing_api):
    h = routing_api
    other = h.strategies["normal_routing"] = object()
    h.module.register()
    uniform, fused = (
        h.strategies["uniform_random"],
        h.strategies["fused_uniform_random"],
    )
    h.module.register()
    assert uniform is not h.existing and h.strategies["uniform_random"] is uniform
    assert (
        h.strategies["fused_uniform_random"] is fused
        and h.strategies["normal_routing"] is other
    )
    assert uniform.supports_monolithic_logits and not fused.supports_monolithic_logits


@pytest.mark.parametrize(
    "ppu,strategy", [(False, "uniform_random"), (True, ""), (True, "normal_routing")]
)
def test_without_opt_in_keeps_stock_registry(routing_api, modules, ppu, strategy):
    h = routing_api
    h.platform.is_ppu = lambda: ppu
    modules("vllm.envs", VLLM_MOE_ROUTING_SIMULATION_STRATEGY=strategy)
    h.module.register()
    assert h.strategies == {"uniform_random": h.existing}


def test_registration_conflict_preserves_existing_provider(routing_api):
    h = routing_api
    provider = h.strategies["fused_uniform_random"] = object()
    with pytest.raises(RuntimeError, match="already registered"):
        h.module.register()
    assert h.strategies["fused_uniform_random"] is provider


@pytest.mark.parametrize(
    "experts,top_k,device_type,dtype",
    [
        (352, 8, "cuda", None),
        (352, 8, "cuda", "i32"),
        (16, 4, "cuda", "i64"),
        (352, 8, "cpu", "i64"),
    ],
)
def test_native_and_reference_routing_return_ids_weights_and_shared_rng(
    routing_api, experts, top_k, device_type, dtype
):
    h = routing_api
    h.module.register()
    device = Device(device_type, 0)
    hidden, logits = (
        Tensor((2, 128), "bf16", device),
        Tensor((2, experts), "f32", device),
    )
    weights, ids = h.strategies["fused_uniform_random"].route_tokens(
        hidden, logits, top_k, dtype
    )
    fused = device_type == "cuda" and experts == 352 and top_k == 8
    expected = np.arange(top_k) if fused else np.arange(top_k)[::-1]
    np.testing.assert_array_equal(ids.values, np.tile(expected, (2, 1)))
    np.testing.assert_array_equal(weights.values, np.ones((2, top_k)))
    assert ids.dtype == (dtype or "i64") and weights.dtype == "f32"
    uniform = h.strategies["uniform_random"]
    uniform.route_tokens(hidden, logits, top_k)
    np.testing.assert_array_equal(
        uniform.generate_monolithic_logits(logits).values, -0.25
    )
    assert h.state.draws == [h.state.draws[0]] * 3
    assert h.state.draws[0].seed == 123


@pytest.mark.parametrize("ep_enabled", [False, True])
def test_worker_graph_patches_preserve_routing_rng_after_dp_reseed(
    routing_api, modules, ep_enabled
):
    h = routing_api

    class GraphWrapper:
        def __call__(self):
            pass

    class Breakable:
        def _begin_segment(self):
            pass

    class Worker:
        def init_device(self):
            self.device = Device("cuda", 0)
            h.state.rank = 2
            return "upstream"

    modules("vllm.compilation.cuda_graph", CUDAGraphWrapper=GraphWrapper)
    modules("vllm.compilation.breakable_cudagraph", BreakableCUDAGraphCapture=Breakable)
    modules("vllm.v1.worker.gpu_worker", Worker=Worker)
    original = GraphWrapper.__call__
    load_patch("vllm_sail/patch/enhancement/simulated_router_graphs.py").install()
    assert GraphWrapper.__call__ is not original
    worker = Worker()
    worker.vllm_config = NS(
        model_config=NS(seed=(1 << 64) - 1, is_moe=True),
        parallel_config=NS(enable_expert_parallel=ep_enabled),
    )
    assert worker.init_device() == "upstream"
    h.module.register()
    captured = []
    h.module.register_routing_generator(NS(register_generator_state=captured.append))
    assert captured[0].seed == (1 if ep_enabled else (1 << 64) - 1)
    h.state.seed = 3329053876
    hidden, logits = (
        Tensor((2, 128), "bf16", Device("cuda")),
        Tensor((2, 352), "f32", worker.device),
    )
    for strategy in h.strategies.values():
        strategy.route_tokens(hidden, logits, 8)
    assert h.state.draws == [captured[0], captured[0]]


@pytest.mark.parametrize("strategy", ["uniform_random", "fused_uniform_random"])
def test_uniform_simulation_rejects_microbatching_before_capture(
    routing_api, modules, strategy
):
    modules("vllm.envs", VLLM_MOE_ROUTING_SIMULATION_STRATEGY=strategy)
    modules("vllm_sail.ops")
    modules(
        "vllm_sail.models.deepseek_v41.config", normalize_expert_dtype=lambda _: None
    )
    apply = function(
        "vllm_sail/platform.py", "PPUPlatform.apply_config_platform_defaults", {}
    )
    with pytest.raises(ValueError, match="microbatching"):
        apply(None, NS(parallel_config=NS(use_ubatching=True)))


def test_uniform_wrapper_reports_missing_native_extension():
    scope = {"_ext_loaded": lambda name: False}
    function("vllm_sail/_custom_ops.py", "_require", scope)
    call = function("vllm_sail/_custom_ops.py", "step5_uniform_random", scope)
    with pytest.raises(RuntimeError, match="was not built"):
        call(None, None, None)


def test_simulation_bypasses_biased_sigmoid_fused_router():
    class MegaExperts:
        pass

    class SimulatedRouter:
        pass

    device = object()
    layer = NS(
        experts=NS(routed_experts=MegaExperts(), router=SimulatedRouter()),
        _sail_router_bf16_weight=NS(device=device),
        enable_eplb=False,
    )
    forward = function(
        "vllm_sail/patch/performance/step5_fused_router.py",
        "install.forward",
        {
            "torch": NS(bfloat16="bf16"),
            "vllm_envs": NS(VLLM_BATCH_INVARIANT=False),
            "PPUStep5MegaMoEExperts": MegaExperts,
            "RoutingSimulatorRouter": SimulatedRouter,
            "optimize_dispatch": False,
            "original_forward": lambda *args: ("shared", "simulated"),
        },
    )
    assert forward(layer, Tensor((24, 4096), "bf16", device)) == ("shared", "simulated")


class MaskableArray(np.ndarray):
    def masked_fill_(self, mask, value):
        self[np.broadcast_to(mask, self.shape)] = value
        return self


@pytest.mark.parametrize(
    "strategy,local_sp,padding,dtype,static",
    [
        ("uniform_random", False, [False, True, False], np.int32, False),
        ("fused_uniform_random", True, [False, True, False], np.int64, False),
        ("fused_uniform_random", False, None, np.int64, False),
        ("uniform_random", True, [True, True, True], np.int32, False),
        ("uniform_random", False, [False, True, False], np.int32, True),
        ("fused_uniform_random", True, [False, True, False], np.int64, True),
        ("uniform_random", True, [False], np.int32, True),
        ("fused_uniform_random", True, [True], np.int64, True),
    ],
)
def test_bf16_runner_syncs_only_replicated_routes_and_masks_padding(
    strategy, local_sp, padding, dtype, static
):
    rows = len(padding) if padding is not None else 3
    local_ids = np.tile(np.arange(8, dtype=dtype) + 100, (rows, 1))
    shared_ids = np.tile(np.arange(8, dtype=dtype), (rows, 1))
    broadcasts, captured = [], object()

    class Router:
        def __init__(
            self,
            top_k,
            global_num_experts,
            kernel_routing_method_type,
            *,
            eplb_state=None,
        ):
            self.top_k, self.global_num_experts = top_k, global_num_experts
            self.kernel_routing_method_type, self.eplb_state = (
                kernel_routing_method_type,
                eplb_state,
            )
            self.capture_fn = captured

        def set_capture_fn(self, fn):
            self.capture_fn = fn

        def _compute_routing(self, *args, **kwargs):
            return np.ones((rows, 8), dtype=np.float32).view(
                MaskableArray
            ), local_ids.copy().view(MaskableArray)

        def select_experts(self, states, logits, topk_indices_dtype, *, input_ids=None):
            return self._compute_routing(
                states, logits, topk_indices_dtype, input_ids=input_ids
            )

    class StaticBase:
        def __init__(self, top_k, global_num_experts):
            self.top_k, self.global_num_experts = top_k, global_num_experts

    class Runner:
        def __init__(self, *, router, moe_config):
            self.router = router

    def broadcast(ids, src):
        broadcasts.append(src)
        return shared_ids.copy().view(MaskableArray)

    mask = None if padding is None else np.array(padding, dtype=bool)
    path = "vllm_sail/models/step5/mega_moe.py"
    scope = dict(
        MoERunner=Runner,
        RoutingSimulatorRouter=Router,
        vllm_envs=NS(VLLM_MOE_ROUTING_SIMULATION_STRATEGY=strategy),
        get_moe_padding_mask=lambda rows: mask,
        get_tp_group=lambda: NS(broadcast=broadcast),
    )
    function(path, "PPUStep5BF16SimulationRouter", scope)
    cls = function(path, "PPUStep5BF16MoERunner", scope)
    router = Router(8, 352, None)
    experts_ref = object()
    if static:
        replica = function(
            "vllm_sail/models/step5/static_experts.py",
            "Step5StaticReplicaRouter",
            {"BaseRouter": StaticBase},
        )
        router = replica(router, 4)
        router.experts_ref = experts_ref
    runner = cls(
        sequence_parallel=True,
        router=router,
        moe_config=NS(is_sequence_parallel=local_sp),
    )
    weights, ids = runner.router._compute_routing(None, None, dtype)
    expected = local_ids.copy() if local_sp else shared_ids.copy()
    expected_weights = np.ones((rows, 8), dtype=np.float32)
    if mask is not None:
        expected[mask], expected_weights[mask] = -1, 0
    assert broadcasts == ([] if local_sp else [0])
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(weights, expected_weights)
    assert ids.dtype == dtype
    if static:
        assert runner.router is router
        assert router.experts_ref is experts_ref and router.ep_rank == 4
        assert router.logical_router.capture_fn is captured
    else:
        assert runner.router.capture_fn is captured
