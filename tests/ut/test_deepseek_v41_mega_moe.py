# SPDX-License-Identifier: Apache-2.0
"""V4.1 integration contracts; CPU tests never import torch or vLLM."""

import ast
import importlib
import inspect
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition, function
from vllm_sail.utils.deep_gemm_mega import MEGA_MOE_FORMATS, mega_moe_kernel_kwargs

_MEGAMOE_IMPL_MODULE = (
    "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe"
)
_MEGAMOE_IMPL = ROOT / (_MEGAMOE_IMPL_MODULE.replace(".", "/") + ".py")
_MEGAMOE_PATCH = ROOT / "vllm_sail/patch/enhancement/mega_moe.py"
_MEGAMOE_API = ROOT / "vllm_sail/utils/deep_gemm_mega.py"
_MEGAMOE_MODEL = "vllm.models.deepseek_v4.nvidia.model"
_MEGAMOE_PROVIDER = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
_MEGAMOE_EXPERTS = _MEGAMOE_PROVIDER.replace(".", "/") + ".py"
_MEGAMOE_GATE_PROVIDER = "vllm.utils.deep_gemm"
_KIMI_MODEL = "vllm.models.kimi_k3.nvidia.model"
_MINIMAX_MODEL = "vllm.models.minimax_m3.nvidia.model"
_MEGAMOE_CLASS = "PPUDeepGemmMegaMoEExperts"
_MEGAMOE_COMMON_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
)
_INT8_APIS = ("int8_int8_mega_moe", "transform_weights_for_mega_moe")
_MEGAMOE_MODE_APIS = {
    "fp8xfp8": ("fp8_fp8_mega_moe", "transform_weights_for_fp8_mega_moe"),
    "fp4xfp4": ("fp4_fp4_mega_moe",),
    "fp8xfp4": ("fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
    "bf16xfp4": ("bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
    "int8xint8": ("int8_int8_mega_moe", "transform_weights_for_mega_moe"),
}


@pytest.fixture
def megamoe_patch(modules):
    class NativeExperts:
        pass

    class PPUExperts(NativeExperts):
        def __init__(self, *args, **kwargs):
            pass

    class MoE:
        def forward(self):
            return "native forward"

        def _init_mega_moe_experts(self):
            self.experts = model.DeepGemmMegaMoEExperts()

    def native_gate(*args, **kwargs):
        return "native gate"

    platform = SimpleNamespace(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    platform.is_device_capability = lambda capability: capability == 89
    modules("vllm.platforms", current_platform=platform)
    provider = modules(_MEGAMOE_PROVIDER, DeepGemmMegaMoEExperts=NativeExperts)
    gate_provider = modules(_MEGAMOE_GATE_PROVIDER, bf16_mega_gate=native_gate)
    model = modules(
        _MEGAMOE_MODEL,
        DeepseekV4MoE=MoE,
        DeepGemmMegaMoEExperts=NativeExperts,
        bf16_mega_gate=native_gate,
    )
    modules(_MEGAMOE_IMPL_MODULE, PPUDeepGemmMegaMoEExperts=PPUExperts)
    from contextlib import nullcontext

    class Mxfp4Config:
        ignored_layers = []
        packed_modules_mapping = {}

    class Step5MoE:
        def __init__(self, config, **kwargs):
            self.config, self.kwargs = config, kwargs

    def fused_factory(**kwargs):
        return SimpleNamespace(fallback=True, kwargs=kwargs)

    modules("vllm.config", set_current_vllm_config=nullcontext)
    modules("vllm.model_executor.layers.fused_moe", FusedMoEFactory=fused_factory)
    modules("vllm.model_executor.layers.quantization.mxfp4", Mxfp4Config=Mxfp4Config)
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: any(
            name.startswith(prefix + ".") for name in ignored_layers
        ),
    )
    step5 = modules(
        "vllm.models.step5.nvidia.mega_moe",
        Step5MegaMoE=Step5MoE,
        Step5MegaMoEExperts=NativeExperts,
    )

    class Step5Outer:
        def __init__(self, vllm_config, prefix=""):
            self.ep_size = getattr(vllm_config, "ep_size", 32)
            self.experts = getattr(vllm_config, "experts", None)
            self.n_logical_experts = self.n_routed_experts = 352
            self.n_physical_experts = 352
            self.n_local_physical_experts = 352 // self.ep_size
            self.n_redundant_experts = 0
            self.enable_eplb = False

    class Step5Model:
        def load_weights(self, weights):
            return set(weights)

    step5_model = modules(
        "vllm.models.step5.nvidia.model",
        Step5MoE=Step5Outer,
        Step5Model=Step5Model,
    )
    modules("torch", float32="fp32")
    modules(
        "vllm_sail.models.step5.mega_moe",
        PPUStep5MegaMoEExperts=PPUExperts,
        PPUStep5BF16MoERunner=Step5MoE,
    )
    patch_module = load_patch(_MEGAMOE_PATCH)
    return SimpleNamespace(
        platform=platform,
        model=model,
        native=NativeExperts,
        ppu=PPUExperts,
        provider=provider,
        gate_provider=gate_provider,
        native_gate=native_gate,
        original_init=MoE._init_mega_moe_experts,
        original_forward=MoE.forward,
        step5=step5,
        step5_model=step5_model,
        quant_cls=Mxfp4Config,
        patch=patch_module,
    )


def test_megamoe_redirects_provider_and_preloaded_models(megamoe_patch, modules):
    harness = megamoe_patch
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=harness.native)
    minimax = modules(_MINIMAX_MODEL, DeepGemmMegaMoEExperts=harness.native)
    harness.patch.install()
    harness.patch.install()

    for owner in (harness.provider, harness.model, kimi, minimax):
        assert owner.DeepGemmMegaMoEExperts is harness.ppu
    assert harness.model.DeepseekV4MoE._init_mega_moe_experts is harness.original_init
    assert harness.model.DeepseekV4MoE.forward is harness.original_forward
    moe = harness.model.DeepseekV4MoE()
    moe._init_mega_moe_experts()
    assert type(moe.experts) is harness.ppu
    assert moe.forward() == "native forward"


def test_step5_megamoe_installs_once_and_records_patch_target(megamoe_patch):
    """The Step5 redirect is idempotent and records the replaced class."""
    h = megamoe_patch
    h.patch.install()
    target = "vllm.models.step5.nvidia.mega_moe.Step5MegaMoEExperts"
    redirect = h.step5.Step5MegaMoEExperts
    assert isinstance(redirect(None, quant_config=h.quant_cls()), h.ppu)
    assert redirect.__vllm_sail_patch__[target] is h.native
    h.patch.install()
    with pytest.raises(RuntimeError, match="already patched"):
        h.patch._install_step5()


@pytest.mark.parametrize(
    "backend,model_sp,supported_sp,moe_sp",
    [
        ("deepep_low_latency", True, True, True),
        ("deepep_low_latency", False, True, False),
        ("deepep_low_latency", True, False, False),
        ("allgather_reducescatter", True, True, False),
        ("deepep_high_throughput", True, True, False),
    ],
)
def test_step5_megamoe_preserves_bf16_tail_and_parameter_prefix(
    megamoe_patch, backend, model_sp, supported_sp, moe_sp
):
    """Only supported LL tails retain their input shards; other backends stay replicated."""
    h = megamoe_patch
    h.patch.install()
    quant = h.quant_cls()
    quant.ignored_layers = ["model.layers.88.moe.experts.w13_weight"]
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        parallel_config=SimpleNamespace(
            all2all_backend=backend, use_sequence_parallel_moe=supported_sp
        ),
    )
    kwargs = dict(
        num_experts=256,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
        quant_config=quant,
        prefix="model.layers.88.moe.experts",
        sequence_parallel=model_sp,
        activation="swiglustep",
        activation_clamp=7.0,
        renormalize=True,
        scoring_func="sigmoid",
        e_score_correction_bias=object(),
        routed_scaling_factor=2.5,
    )
    result = h.step5.Step5MegaMoE(config, **kwargs)
    assert result.fallback
    assert result.kwargs["prefix"] == kwargs["prefix"]
    assert result.kwargs["quant_config"] is None
    assert result.kwargs["is_sequence_parallel"] is moe_sp
    assert result.kwargs["runner_args"] == {"sequence_parallel": model_sp}
    assert result.kwargs["reduce_results"]
    assert result.kwargs["router_logits_dtype"] == "fp32"
    assert result.kwargs["skip_padding"] is False
    assert result.kwargs["runner_cls"] is not None
    for name, value in kwargs.items():
        if name not in {"quant_config", "activation_clamp", "sequence_parallel"}:
            assert result.kwargs[name] is value
    assert config.kernel_config.moe_backend == "deep_gemm_mega_moe"
    kwargs["prefix"] = "model.layers.3.moe.experts"
    result = h.step5.Step5MegaMoE(config, **kwargs)
    assert result.kwargs == kwargs


@pytest.mark.parametrize(
    "static,capability,overlap,ultra,fuse_router",
    [
        (0, 80, True, False, True),
        (0, 89, False, False, False),
        (0, 89, True, False, False),
        (32, 89, False, True, True),
    ],
)
def test_step5_enhancement_and_performance_install_together(
    megamoe_patch, modules, monkeypatch, static, capability, overlap, ultra, fuse_router
):
    h = megamoe_patch
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", str(static))
    monkeypatch.setenv("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", str(int(overlap)))
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_ULTRA_EP", str(int(ultra)))
    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_ROUTER", str(int(fuse_router)))
    h.platform.is_device_capability = lambda requested: requested == capability
    modules("vllm.envs", VLLM_BATCH_INVARIANT=False, VLLM_MOE_SKIP_PADDING=False)
    modules(
        "vllm.model_executor.layers.fused_moe.router.routing_simulator_router",
        RoutingSimulatorRouter=type("RoutingSimulatorRouter", (), {}),
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: None,
        is_forward_context_available=lambda: False,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        vllm_topk_sigmoid=lambda *args, **kwargs: None,
    )
    modules(
        "vllm_sail.models.step5.ops.fused_router",
        _reduce_router_kernel=object(),
        _independent_topk_sm80_kernel=object(),
        register_ops=lambda: None,
    )
    modules("vllm_sail.models.step5.mega_moe_dispatch", register_ops=lambda: None)

    class Target:
        def load_weights(self, weights):
            return set(weights)

    class Shared:
        pass

    monkeypatch.setattr(h.step5_model, "Step5ForCausalLM", Target, raising=False)
    original_init = h.step5_model.Step5MoE.__init__

    def init(self, config, prefix=""):
        original_init(self, config, prefix)
        self.share_expert = Shared()
        self.use_sequence_parallel = True

    monkeypatch.setattr(h.step5_model.Step5MoE, "__init__", init)
    monkeypatch.setattr(
        h.step5_model.Step5MoE, "forward", lambda *args: "original", raising=False
    )
    h.patch.install()
    constructor = h.step5_model.Step5MoE.__init__
    performance = load_patch("vllm_sail/patch/performance/step5_fused_router.py")
    performance.install()
    assert h.step5_model.Step5MoE.__init__ is constructor
    routed = h.ppu()
    routed.num_experts = 384 if static else 352
    routed.num_logical_experts = 352
    routed.num_local_experts = 6 if static else 11
    outer = h.step5_model.Step5MoE(
        SimpleNamespace(
            ep_size=64 if static else 32,
            experts=SimpleNamespace(routed_experts=routed),
        )
    )
    if capability == 89 and (overlap or ultra):
        assert routed._sail_shared_expert() is outer.share_expert
        assert routed._sail_sequence_parallel is True
    else:
        assert not hasattr(routed, "_sail_shared_expert")
    assert (
        outer.n_physical_experts,
        outer.n_local_physical_experts,
        outer.n_redundant_experts,
    ) == ((384, 6, 32) if static else (352, 11, 0))


def test_static_bf16_factory_receives_physical_allocation_and_logical_router(
    megamoe_patch,
    modules,
    monkeypatch,
):
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32")
    h = megamoe_patch
    h.patch.install()
    router = object()
    bound = []

    def static_kwargs(kwargs):
        assert kwargs["num_experts"] == 352
        return dict(num_experts=384, router=router)

    modules(
        "vllm_sail.models.step5.static_experts",
        static_bf16_kwargs=static_kwargs,
        bind_static_router=lambda runner: bound.append(runner) or runner,
    )
    quant = h.quant_cls()
    quant.ignored_layers = ["model.layers.88.moe.experts.w13_weight"]
    result = h.step5.Step5MegaMoE(
        SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
            parallel_config=SimpleNamespace(
                all2all_backend="deepep_low_latency", use_sequence_parallel_moe=True
            ),
        ),
        num_experts=352,
        quant_config=quant,
        prefix="model.layers.88.moe.experts",
        sequence_parallel=True,
        activation_clamp=7.0,
    )
    assert result.kwargs["num_experts"] == 384
    assert result.kwargs["router"] is router
    assert bound == [result]
    assert result.kwargs["is_sequence_parallel"] is True


class _TailRows:
    dtype = "bf16"

    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values), 1)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index = index[0]
        return _TailRows(self.values[index])

    def to(self, dtype):
        return self

    def flatten(self):
        return self

    def bool(self):
        return self

    def masked_fill(self, mask, value):
        return _TailRows(
            value if padded else row
            for row, padded in zip(self.values, mask.values, strict=True)
        )


@pytest.mark.parametrize(
    "moe_sp,with_padding,raises,counts",
    [
        (True, True, False, (1, 6)),
        (False, True, False, (1, 6)),
        (True, False, True, (96, 96)),
        (False, True, True, (1, 6)),
        (True, True, False, (0, 0)),
        (False, False, False, (0, 0)),
    ],
)
def test_step5_bf16_runner_keeps_ll_shards_and_restores_context(
    moe_sp, with_padding, raises, counts
):
    """SP skips the layout round-trip and routes only its local mask and DP counts."""
    from contextlib import contextmanager, nullcontext
    from copy import copy

    import numpy as np

    rows = (counts[1] + 3) // 4
    hidden = _TailRows(range(rows))
    mask = _TailRows(i == rows - 1 for i in range(rows))
    metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=np.array(counts), local_sizes=None
    )
    original = SimpleNamespace(is_padding=_TailRows([True] * 96), dp_metadata=metadata)
    state = {"context": original}
    calls = []

    @contextmanager
    def override(context):
        old = state["context"]
        state["context"] = context
        try:
            yield
        finally:
            state["context"] = old

    def gather(x):
        calls.append("gather")
        return _TailRows(x.values * 4)

    def shard(x):
        calls.append("shard")
        return _TailRows(x.values[rows : 2 * rows])

    class Runner:
        def __init__(self, *, moe_config, router):
            self.moe_config = moe_config
            self.router = router

        def forward(self, x, logits):
            current = state["context"]
            assert x.shape == logits.shape
            assert x.shape[0] == (rows if moe_sp else rows * 4)
            if moe_sp:
                assert x is hidden and logits is hidden
                assert current.dp_metadata is metadata
                assert current.is_padding is (mask if with_padding else None)
            else:
                aligned = [((c + 3) // 4) * 4 for c in counts]
                assert current.dp_metadata.num_tokens_across_dp_cpu.tolist() == aligned
                assert current.dp_metadata is not metadata
                if with_padding:
                    assert current.is_padding.values == mask.values * 4
                else:
                    assert current.is_padding is None
            if raises:
                raise RuntimeError("tail compute failed")
            return _TailRows(v + 10 for v in x.values)

    namespace = dict(
        MoERunner=Runner,
        RoutingSimulatorRouter=type("RoutingSimulatorRouter", (), {}),
        copy=copy,
        nullcontext=nullcontext,
        get_forward_context=lambda: state["context"],
        is_forward_context_available=lambda: True,
        override_forward_context=override,
        get_tensor_model_parallel_world_size=lambda: 4,
        sp_all_gather=gather,
        sp_shard=shard,
    )
    cls = function(
        "vllm_sail/models/step5/mega_moe.py", "PPUStep5BF16MoERunner", namespace
    )
    runner = cls(
        sequence_parallel=True,
        moe_config=SimpleNamespace(is_sequence_parallel=moe_sp),
        router=object(),
    )
    if raises:
        with pytest.raises(RuntimeError, match="tail compute failed"):
            runner.forward(hidden, hidden, padding=mask if with_padding else None)
    else:
        output = runner.forward(hidden, hidden, padding=mask if with_padding else None)
        expected = [
            0 if with_padding and i == rows - 1 else i + 10 for i in range(rows)
        ]
        assert output.values == expected
    assert state["context"] is original
    assert original.is_padding.values == [True] * 96
    assert metadata.num_tokens_across_dp_cpu.tolist() == list(counts)
    assert metadata.local_sizes is None
    assert calls == (
        []
        if moe_sp
        else ["gather"] * (3 if with_padding else 2) + ([] if raises else ["shard"])
    )


def test_megamoe_redirects_late_imports_and_preserves_other_bindings(
    megamoe_patch, modules
):
    harness = megamoe_patch
    other_experts = object()
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=other_experts)
    harness.patch.install()

    minimax = modules(_MINIMAX_MODEL)
    exec(f"from {_MEGAMOE_PROVIDER} import DeepGemmMegaMoEExperts", vars(minimax))
    assert minimax.DeepGemmMegaMoEExperts is harness.ppu
    assert kimi.DeepGemmMegaMoEExperts is other_experts


def test_megamoe_leaves_native_gate_unmodified(megamoe_patch):
    harness = megamoe_patch
    harness.patch.install()

    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_megamoe_leaves_non_ppu_unmodified(megamoe_patch, monkeypatch):
    harness = megamoe_patch
    harness.platform.ppu = False
    monkeypatch.setitem(sys.modules, _MEGAMOE_IMPL_MODULE, None)
    harness.patch.install()

    assert harness.provider.DeepGemmMegaMoEExperts is harness.native
    assert harness.model.DeepGemmMegaMoEExperts is harness.native
    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_step5_megamoe_preserves_native_formats_and_excluded_bf16_layers(modules):
    from contextlib import nullcontext

    class Mxfp4Config:
        packed_modules_mapping = {}
        ignored_layers = ["layer.7.experts.routed_experts"]

    modules("torch", float32="float32")
    modules("vllm.config", set_current_vllm_config=lambda config: nullcontext())
    modules(
        "vllm.model_executor.layers.fused_moe",
        FusedMoEFactory=lambda **kwargs: kwargs,
    )
    modules(
        "vllm.model_executor.layers.quantization.mxfp4",
        Mxfp4Config=Mxfp4Config,
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: (
            prefix in ignored_layers
        ),
    )
    provider = modules(
        "vllm.models.step5.nvidia.mega_moe",
        Step5MegaMoEExperts=lambda config, **kwargs: "native experts",
        Step5MegaMoE=lambda config, **kwargs: "native layer",
    )
    modules(
        "vllm.models.step5.nvidia.model",
        Step5MoE=type("Step5MoE", (), {"__init__": lambda self, *a, **k: None}),
        Step5Model=type("Step5Model", (), {"load_weights": lambda self, w: w}),
    )
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_device_capability=lambda requested: False),
    )
    runner = object()
    modules(
        "vllm_sail.models.step5.mega_moe",
        PPUStep5BF16MoERunner=runner,
        PPUStep5MegaMoEExperts=lambda config, **kwargs: "mxfp4 experts",
    )
    load_patch(_MEGAMOE_PATCH)._install_step5()
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        parallel_config=SimpleNamespace(
            all2all_backend="deepep_low_latency", use_sequence_parallel_moe=True
        ),
    )
    assert (
        provider.Step5MegaMoEExperts(config, quant_config=object()) == "native experts"
    )
    quant = Mxfp4Config()
    assert provider.Step5MegaMoEExperts(config, quant_config=quant) == "mxfp4 experts"
    fp8 = SimpleNamespace(get_name=lambda: "compressed-tensors")
    assert provider.Step5MegaMoEExperts(config, quant_config=fp8) == "mxfp4 experts"
    assert (
        provider.Step5MegaMoE(config, prefix="layer.6.experts", quant_config=quant)
        == "native layer"
    )
    tail = provider.Step5MegaMoE(
        config,
        prefix="layer.7.experts",
        quant_config=quant,
        activation_clamp=7.0,
        sequence_parallel=True,
    )
    assert tail["prefix"] == "layer.7.experts"
    assert tail["quant_config"] is None
    assert tail["runner_cls"] is runner
    assert tail["runner_args"] == {"sequence_parallel": True}
    assert config.kernel_config.moe_backend == "deep_gemm_mega_moe"


@pytest.mark.parametrize("use_replicas", [False, True])
def test_step5_prepare_uses_035_in_place_weight_contract_once(use_replicas):
    """Step5 reuses the in-place 035 transform and weight properties."""
    api = object()
    banks = (object(), object())
    calls = []
    prepare = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts.prepare_weights",
        {"mega_moe_api": lambda mode: api},
    )
    layer = SimpleNamespace(
        ready=False,
        mma_type="fp4xfp4",
        l1_weights=banks[0],
        l2_weights=banks[1],
        ultra_ep_requested=use_replicas,
        _transform_weights=lambda value: calls.append(("transform", value)),
        _prepare_ultra_ep=lambda value, weights: calls.append(
            ("replicas", value, weights)
        ),
    )
    prepare(layer)
    prepare(layer)
    assert layer.ready
    assert calls == [("transform", api)] + (
        [("replicas", api, banks)] if use_replicas else []
    )


@pytest.mark.parametrize("mode", ["fp4xfp4", "fp8xfp4", "fp8xfp8"])
def test_step5_forward_keeps_035_modes_and_kernel_epilogue(mode):
    """Kernel kwargs follow 035; channelwise FP8 passes group_size=0."""
    calls = []
    output = object()
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )

    class Tensor:
        shape = (3, 16)
        dtype = "bf16"

        def contiguous(self):
            return self

        def to(self, dtype):
            return self

    api = SimpleNamespace(
        mega_moe_pre_dispatch=lambda *args, **kwargs: calls.append(
            ("dispatch", kwargs)
        ),
        kernel=lambda *args, **kwargs: calls.append(("kernel", args, kwargs)),
    )
    torch = SimpleNamespace(
        bfloat16="bf16",
        int32="int32",
        float32="float32",
        empty_like=lambda value: output,
    )
    forward = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts.forward",
        {
            "torch": torch,
            "mega_moe_api": lambda value: api,
            "_FP8_CHANNELWISE": "fp8_channelwise",
            "_INT8_CHANNELWISE": "int8_channelwise",
        },
    )
    epilogue = {"activation": "swiglu_step", "activation_clamp": 7.0, "fast_math": True}
    if mode == "fp4xfp4":
        epilogue["recipe"] = (1, 1, 32)
    layer = SimpleNamespace(
        ready=True,
        max_num_tokens=16,
        mma_type=mode,
        weight_format="fp8_channelwise" if mode == "fp8xfp8" else "mxfp4",
        l1_weights=object(),
        l2_weights=object(),
        _use_replicas=lambda tokens: False,
        get_symm_buffer=lambda replicas: buffer,
        mma_format=SimpleNamespace(kernel="kernel"),
        static_replica_table=None,
        _kernel_kwargs=epilogue,
    )
    assert forward(layer, Tensor(), Tensor(), Tensor()) is output
    dispatch = calls[0][1]
    assert dispatch["mma_type"] == mode
    assert (dispatch.get("group_size") == 0) is (mode == "fp8xfp8")
    assert calls[1][1][1:3] == (layer.l1_weights, layer.l2_weights)
    assert calls[1][2] == epilogue


def test_step5_fp8_registration_preserves_035_channel_metadata():
    """Step5 registers through the 035 base, keeping channel metadata."""
    torch = SimpleNamespace(
        float8_e4m3fn="fp8",
        float32="fp32",
        empty=lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
        nn=SimpleNamespace(Parameter=lambda tensor, requires_grad: tensor),
    )
    register = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}._register_weight",
        {
            "torch": torch,
            "MEGA_MOE_INT8_CHANNELWISE": "int8_channelwise",
            "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
        },
    )

    class Base:
        _register_weight = register

    step5 = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts",
        {"PPUDeepGemmMegaMoEExperts": Base},
    )
    layer = object.__new__(step5)
    layer.mma_type = "fp8xfp8"
    layer.mma_format = MEGA_MOE_FORMATS[layer.mma_type]
    layer.weight_format = "fp8_channelwise"
    layer.register_parameter = lambda name, value: setattr(layer, name, value)
    for bank, shape in (("w13", (2, 32, 64)), ("w2", (2, 64, 16))):
        layer._register_weight(bank, shape, None)
        weight = getattr(layer, f"{bank}_weight")
        scale = getattr(layer, f"{bank}_weight_scale")
        assert (weight.shape, weight.dtype) == (shape, "fp8")
        assert (scale.shape, scale.dtype) == ((*shape[:2], 1), "fp32")
        assert scale.quant_method == "channel"


@pytest.mark.parametrize("mode", ["fp4xfp4", "fp8xfp4", "fp8xfp8"])
def test_step5_buffer_uses_035_activation_and_channelwise_options(mode):
    """Buffer and kernel share the activation; FP8 keeps its options."""
    allocations = []
    group = object()
    pool = object()
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_current_stream_capturing=lambda: False, current_device=lambda: 0
        ),
        int64="int64",
        float32="fp32",
        full=lambda *args, **kwargs: object(),
        zeros=lambda *args, **kwargs: object(),
    )

    def allocate(*args, **kwargs):
        allocations.append(kwargs)
        return pool

    get_buffer = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts.get_symm_buffer",
        {
            "torch": torch,
            "get_ep_group": lambda: SimpleNamespace(device_group=group),
            "mega_moe_api": lambda value: SimpleNamespace(
                get_symm_buffer_for_mega_moe=allocate
            ),
            "_FP8_CHANNELWISE": "fp8_channelwise",
        },
    )
    layer = SimpleNamespace(
        pool=None,
        replica_pool=None,
        _symm_buffers={},
        _synchronize_first_launch=lambda: None,
        num_experts=8,
        max_num_tokens=32,
        top_k=2,
        hidden_size=2048,
        intermediate_size=128,
        mma_type=mode,
        weight_format="fp8_channelwise" if mode == "fp8xfp8" else "mxfp4",
        _kernel_kwargs={"activation": "swiglu_step"},
        w13_weight=SimpleNamespace(device="ppu"),
    )
    assert get_buffer(layer) is pool
    assert get_buffer(layer) is pool
    assert allocations == [
        dict(
            mma_type=mode,
            activation="swiglu_step",
            **({"quantization": "channelwise"} if mode == "fp8xfp8" else {}),
        )
    ]


def test_megamoe_inherits_native_expert_mapping_and_eplb_interfaces():
    local = definition(_MEGAMOE_IMPL, _MEGAMOE_CLASS)
    assert [ast.unparse(base) for base in local.bases] == ["DeepGemmMegaMoEExperts"]
    local_methods = {
        node.name for node in local.body if isinstance(node, ast.FunctionDef)
    }
    assert not local_methods.intersection(
        {
            "_map_global_expert_id",
            "set_eplb_state",
            "get_expert_weights",
            "update_expert_map",
            "has_fused_shared_experts",
            "layer_id",
        }
    )


@pytest.mark.upstream_source
def test_megamoe_targets_and_inherited_interfaces_exist_in_main(upstream_source_root):
    upstream_model = upstream_source_root / "vllm/models/deepseek_v4/nvidia/model.py"
    for name in (
        "_map_global_expert_id",
        "set_eplb_state",
        "get_expert_weights",
        "update_expert_map",
        "has_fused_shared_experts",
        "layer_id",
    ):
        definition(
            upstream_source_root / _MEGAMOE_EXPERTS, f"DeepGemmMegaMoEExperts.{name}"
        )
    definition(upstream_model, "DeepseekV4MoE._init_mega_moe_experts")


@pytest.mark.parametrize("epsilon", [0.0, 1e-6])
def test_megamoe_rejects_fused_post_expert_norm(epsilon):
    init = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.__init__", {})
    assert inspect.signature(init).parameters["post_expert_norm_eps"].default is None
    with pytest.raises(NotImplementedError, match="fused post-expert norm"):
        init(
            SimpleNamespace(),
            SimpleNamespace(),
            num_experts=1,
            num_local_experts=1,
            experts_start_idx=0,
            top_k=1,
            hidden_size=128,
            intermediate_size=128,
            activation="silu",
            weight_format=0,
            post_expert_norm_eps=epsilon,
        )


@pytest.mark.upstream_source
@pytest.mark.parametrize("method", ["__init__", "forward", "weight_loader"])
def test_megamoe_signatures_accept_upstream_keywords(upstream_source_root, method):
    upstream = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        f"DeepGemmMegaMoEExperts.{method}",
        {},
    )
    local = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.{method}", {})
    offered = inspect.signature(upstream)
    accepted = inspect.signature(local)
    keyword_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    for include_defaults in (False, True):
        kwargs = {
            name: object()
            for name, param in offered.parameters.items()
            if param.kind in keyword_kinds
            and (include_defaults or param.default is inspect.Parameter.empty)
        }
        accepted.bind(**kwargs)
    for kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        if any(param.kind == kind for param in offered.parameters.values()):
            assert any(param.kind == kind for param in accepted.parameters.values())


@pytest.fixture
def megamoe_loader():
    loader = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.weight_loader", {})

    def prepare(local_ids):
        mapped, indexed, loaded = [], [], []
        slots = {slot: object() for slot in local_ids}

        class Data:
            def __getitem__(self, slot):
                indexed.append(slot)
                return slots[slot]

        def map_expert(expert_id):
            mapped.append(expert_id)
            return local_ids

        expert = SimpleNamespace(
            _map_global_expert_id=map_expert,
            _load_weight=lambda *args: loaded.append(args),
        )
        return SimpleNamespace(
            loader=loader,
            expert=expert,
            param=SimpleNamespace(data=Data()),
            mapped=mapped,
            indexed=indexed,
            loaded=loaded,
            slots=slots,
        )

    return prepare


@pytest.mark.parametrize("shard_id", ["w1", "w3", "w2"])
@pytest.mark.parametrize("is_scale", [False, True])
@pytest.mark.parametrize("local_ids", [(0, 4), ()], ids=["replicas", "nonlocal"])
@pytest.mark.parametrize("return_success", [False, None, True])
def test_megamoe_weight_loader_routes_replicas_and_skips_nonlocal(
    megamoe_loader, shard_id, is_scale, local_ids, return_success
):
    harness = megamoe_loader(local_ids)
    bank = "w2" if shard_id == "w2" else "w13"
    weight_name = f"model.layers.3.ffn.experts.{bank}_weight"
    if is_scale:
        weight_name += "_scale"
    source = object()
    result = harness.loader(
        harness.expert,
        param=harness.param,
        loaded_weight=source,
        weight_name=weight_name,
        shard_id=shard_id,
        expert_id=2,
        return_success=return_success,
    )
    assert result is (bool(local_ids) if return_success else None)
    assert harness.mapped == [2]
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, shard_id, is_scale) for slot in local_ids
    ]


@pytest.mark.parametrize(
    "shard_id,wrong_bank", [("w1", "w2"), ("w3", "w2"), ("w2", "w13")]
)
@pytest.mark.parametrize("return_success", [False, True])
def test_megamoe_weight_loader_skips_mismatched_parameter_bank(
    megamoe_loader, shard_id, wrong_bank, return_success
):
    harness = megamoe_loader((0, 4))
    result = harness.loader(
        harness.expert,
        harness.param,
        object(),
        f"{wrong_bank}_weight",
        shard_id,
        2,
        return_success=return_success,
    )
    assert result is (False if return_success else None)
    assert harness.indexed == harness.loaded == []


def test_megamoe_weight_loader_defaults_to_none_and_rejects_unknown_shards(
    megamoe_loader,
):
    harness = megamoe_loader((0,))
    result = harness.loader(
        harness.expert, harness.param, object(), "w2_weight", "w2", 2
    )
    assert result is None
    assert harness.indexed == [0]
    harness.indexed.clear()
    harness.loaded.clear()
    with pytest.raises(ValueError, match="Unsupported expert shard id"):
        harness.loader(harness.expert, harness.param, object(), "w13_weight", "w9", 2)
    assert harness.indexed == harness.loaded == []


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "start,end,logical_id,local_ids",
    [(6, 12, 2, (0, 4)), (6, 12, 0, (2,)), (8, 10, 2, ())],
    ids=["redundant-replicas", "offset-slot", "nonlocal"],
)
def test_megamoe_weight_loader_uses_upstream_logical_to_physical_map(
    megamoe_loader, upstream_source_root, start, end, logical_id, local_ids
):
    harness = megamoe_loader(local_ids)
    mapping = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        "DeepGemmMegaMoEExperts._map_global_expert_id",
        {},
    )
    harness.expert.__dict__.update(
        experts_start_idx=start, experts_end_idx=end, num_logical_experts=4
    )
    harness.expert._map_global_expert_id = lambda expert_id: mapping(
        harness.expert, expert_id
    )
    source = object()
    result = harness.loader(
        harness.expert,
        harness.param,
        source,
        "w13_weight",
        "w1",
        logical_id,
        return_success=True,
    )
    assert result is bool(local_ids)
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, "w1", False) for slot in local_ids
    ]


@pytest.fixture
def megamoe_api_module(monkeypatch):
    calls = []
    original_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "deep_gemm.mega":
            calls.append(name)
            raise ImportError("DeepGEMM is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    for name in ("deep_gemm", "torch", "vllm"):
        monkeypatch.setitem(sys.modules, name, None)
    module = load_patch(_MEGAMOE_API)
    assert calls == []
    return module, calls


def test_megamoe_api_import_is_lazy_and_reports_missing_package(megamoe_api_module):
    module, calls = megamoe_api_module
    with pytest.raises(
        RuntimeError, match=r"DeepGEMM-for-sail.*deep_gemm\.mega"
    ) as error:
        module.mega_moe_api("fp8xfp4")
    assert isinstance(error.value.__cause__, ImportError)
    assert calls == ["deep_gemm.mega"]


@pytest.mark.parametrize(
    "mode,missing",
    [
        (mode, api)
        for mode, mode_apis in (_MEGAMOE_MODE_APIS | {"int8xint8": _INT8_APIS}).items()
        for api in (*_MEGAMOE_COMMON_APIS, *mode_apis)
    ],
)
@pytest.mark.parametrize("noncallable", [False, True], ids=["absent", "noncallable"])
def test_megamoe_api_reports_missing_required_functions_and_allows_retry(
    megamoe_api_module, monkeypatch, mode, missing, noncallable
):
    module, calls = megamoe_api_module
    required = (
        *_MEGAMOE_COMMON_APIS,
        *(_INT8_APIS if mode == "int8xint8" else _MEGAMOE_MODE_APIS[mode]),
    )
    api = SimpleNamespace(**{name: lambda: None for name in required})
    if noncallable:
        setattr(api, missing, object())
    else:
        delattr(api, missing)

    def import_module(name):
        calls.append(name)
        return api

    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=import_module)
    )
    with pytest.raises(RuntimeError, match=missing):
        module.mega_moe_api(mode)
    setattr(api, missing, lambda: None)
    view = module.mega_moe_api(mode)
    assert module.mega_moe_api(mode) is view
    if mode == "int8xint8":
        # INT8 wraps the module to pin the pre-dispatch group size.
        assert view.int8_int8_mega_moe is api.int8_int8_mega_moe
    else:
        assert view is api
    assert calls == ["deep_gemm.mega", "deep_gemm.mega"]


@pytest.mark.parametrize("mode", _MEGAMOE_MODE_APIS)
def test_megamoe_api_reports_all_missing_functions(
    megamoe_api_module, monkeypatch, mode
):
    module, _ = megamoe_api_module
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: SimpleNamespace())
    )
    with pytest.raises(RuntimeError) as error:
        module.mega_moe_api(mode)
    for name in (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS[mode]):
        assert name in str(error.value)


@pytest.mark.parametrize(
    "mode,hidden,intermediate,supported",
    [
        ("fp4xfp4", 2048, 64, True),
        ("fp4xfp4", 2560, 128, True),
        ("fp4xfp4", 512, 128, False),
        ("fp4xfp4", 2048, 0, False),
        ("fp4xfp4", 2048, 96, False),
        ("fp4xfp4", 2304, 128, False),
        ("fp8xfp4", 2304, 128, True),
        ("fp8xfp4", 2048, 64, False),
        ("fp8xfp4", 2176, 128, False),
        ("bf16xfp4", 2304, 128, True),
        ("bf16xfp4", 2048, 0, False),
        ("bf16xfp4", 0, 128, False),
        ("int8xint8", 2048, 256, True),
        ("int8xint8", 5120, 2304, True),
        ("int8xint8", 1024, 256, False),
        ("int8xint8", 2048, 128, False),
        ("fp4xfp4", 1, None, True),
        ("fp8xfp4", 1, None, True),
        ("bf16xfp4", 1, None, True),
        ("int8xint8", 1, None, True),
        ("int8xint8", 2560, 512, True),
        ("int8xint8", 1536, 256, False),
        ("int8xint8", 2304, 256, False),
        ("int8xint8", 2048, 0, False),
    ],
)
def test_megamoe_geometry_matches_wheel_contract(
    modules, monkeypatch, mode, hidden, intermediate, supported
):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True,
            has_device_capability=lambda capability, device_id: capability == 89,
            get_device_capability=lambda device_id: SimpleNamespace(major=8, minor=0),
        ),
    )
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: True)
    module = load_patch(_MEGAMOE_API)
    calls = []
    monkeypatch.setattr(module, "mega_moe_api", calls.append)
    device = SimpleNamespace(index=0)
    if supported:
        module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert calls == [mode]
    else:
        with pytest.raises(ValueError):
            module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert not calls


@pytest.mark.parametrize("missing", ["ppu", "m890", "deep_gemm", "api"])
def test_megamoe_unknown_geometry_still_checks_hardware_and_api(modules, missing):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: missing != "ppu",
            has_device_capability=lambda *args, **kwargs: missing != "m890",
            get_device_capability=lambda device_id: SimpleNamespace(major=8, minor=9),
        ),
    )
    modules(
        "vllm_sail.utils.deep_gemm",
        is_deep_gemm_supported=lambda: missing != "deep_gemm",
    )
    modules("deep_gemm.mega")
    module = load_patch(_MEGAMOE_API)
    error = RuntimeError if missing == "api" else NotImplementedError
    match = "API is missing" if missing == "api" else "requires Zhenwu-M890"
    with pytest.raises(error, match=match):
        module.check_mega_moe_supported(SimpleNamespace(index=0), 1, None, "fp8xfp4")


@pytest.fixture
def megamoe_platform_gate(modules):
    calls = []
    modules("vllm_sail.ops")
    modules(
        "vllm_sail.models.deepseek_v41.config",
        normalize_expert_dtype=lambda config: None,
        uses_int8_w8a8=lambda config: False,
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    api = load_patch(_MEGAMOE_API)
    modules(
        "vllm_sail.utils.deep_gemm_mega",
        check_mega_moe_supported=lambda *args: calls.append(args),
        resolve_expert_dtype=api.resolve_expert_dtype,
        mma_type_for_expert_dtype=api.mma_type_for_expert_dtype,
        step5_uses_int8_w8a8=api.step5_uses_int8_w8a8,
    )
    modules(
        "torch",
        device=lambda kind, index: (kind, index),
        cuda=SimpleNamespace(current_device=lambda: 0),
    )
    gate = function(
        "vllm_sail/platform.py",
        "PPUPlatform.apply_config_platform_defaults",
        {
            "logger": SimpleNamespace(info_once=lambda *args: None),
            "_retarget_dense_draft_backend": lambda spec: None,
        },
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(),
        quant_config=None,
        parallel_config=SimpleNamespace(enable_eplb=True, use_ubatching=False),
        compilation_config=SimpleNamespace(custom_ops=[]),
        attention_config=SimpleNamespace(),
        speculative_config=None,
    )
    return gate, config, envs, calls


@pytest.mark.parametrize("model_type", ["deepseek_v41", "kimi_k31", "other_moe"])
@pytest.mark.parametrize("mode", ["fp4xfp4", "fp8xfp4", "bf16xfp4"])
@pytest.mark.parametrize("intermediate", [None, 128])
def test_megamoe_platform_gate_accepts_models_and_eplb(
    megamoe_platform_gate, model_type, mode, intermediate
):
    gate, config, envs, calls = megamoe_platform_gate
    text_config = SimpleNamespace(model_type=model_type, hidden_size=2048)
    if intermediate is not None:
        text_config.moe_intermediate_size = intermediate
    config.model_config.hf_text_config = text_config
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = mode
    gate(None, config)
    assert calls == [(("cuda", 0), 2048, intermediate, mode)]


def test_megamoe_platform_gate_rejects_declared_non_fp4_experts(megamoe_platform_gate):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="other_moe", hidden_size=2048, expert_dtype="fp8"
    )
    with pytest.raises(ValueError, match="requires MXFP4 experts"):
        gate(None, config)
    assert calls == []


def test_platform_gate_selects_int8_only_for_the_deepseek_w8a8_contract(
    megamoe_platform_gate,
):
    gate, config, _, calls = megamoe_platform_gate
    hf = SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=2048,
        moe_intermediate_size=256,
        expert_dtype="int8",
        quantization_config={
            "expert_dtype": "int8",
            "format": "int-quantized",
            "config_groups": {
                "experts": {
                    "targets": ["Linear"],
                    "weights": {
                        "type": "int",
                        "num_bits": 8,
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "type": "int",
                        "num_bits": 8,
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                    },
                },
            },
        },
    )
    config.model_config.hf_config = config.model_config.hf_text_config = hf
    config.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
        gate(None, config)
    config.parallel_config.enable_eplb = False
    gate(None, config)
    assert calls == [(("cuda", 0), 2048, 256, "int8xint8")]


@pytest.mark.parametrize("expert_dtype", [None, "fp8", "fp4"])
def test_platform_gate_defers_compressed_tensors_format_to_experts(
    megamoe_platform_gate, expert_dtype
):
    gate, config, _, calls = megamoe_platform_gate
    hf = SimpleNamespace(hidden_size=2048, moe_intermediate_size=128)
    if expert_dtype is not None:
        hf.expert_dtype = expert_dtype
    config.model_config.hf_text_config = hf
    config.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    gate(None, config)
    if expert_dtype == "fp4":
        assert calls == [(("cuda", 0), 2048, 128, "fp8xfp4")]
    else:
        assert calls == [(("cuda", 0), 2048, 128, None)]


@pytest.mark.parametrize("alpha,beta", [(1.7, 0.0), (1.0, 0.5), (0.0, 1.0)])
def test_fp8_megamoe_rejects_unrepresentable_swiglu(alpha, beta):
    spec = SimpleNamespace(name="swiglu", alpha=alpha, beta=beta, clamp=None)
    with pytest.raises(ValueError, match="SwiGLU parameters"):
        mega_moe_kernel_kwargs("fp8xfp8", spec, fast_math=True)


def test_fp8_megamoe_buffer_matches_kernel_activation():
    allocations = []

    def allocate(*args, **kwargs):
        allocations.append(kwargs)
        return object()

    group = SimpleNamespace(device_group=object())
    get_buffer = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.get_symm_buffer",
        {
            "torch": SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0)),
            "get_ep_group": lambda: group,
            "mega_moe_api": lambda mode: SimpleNamespace(
                get_symm_buffer_for_mega_moe=allocate
            ),
            "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
        },
    )
    buffers = {}

    def buffer_for(alpha, beta):
        spec = SimpleNamespace(name="swiglu", alpha=alpha, beta=beta, clamp=None)
        return get_buffer(
            SimpleNamespace(
                activation=spec,
                _kernel_kwargs=mega_moe_kernel_kwargs("fp8xfp8", spec, True),
                _symm_buffers=buffers,
                mma_type="fp8xfp8",
                weight_format="fp8_channelwise",
                num_experts=8,
                max_num_tokens=32,
                top_k=2,
                hidden_size=512,
                intermediate_size=128,
            )
        )

    plain = buffer_for(1.0, 0.0)
    oai = buffer_for(1.7, 1.0)
    assert plain is not oai
    assert buffer_for(1.0, 0.0) is plain
    assert buffer_for(1.0, 1.0) is oai
    assert allocations == [
        {"mma_type": "fp8xfp8", "activation": name, "quantization": "channelwise"}
        for name in ("swiglu", "swiglu_oai")
    ]


def test_megamoe_platform_gate_pins_int8_mode_for_int8_experts(megamoe_platform_gate):
    gate, config, envs, calls = megamoe_platform_gate
    # The configured MXFP4 mode must not leak into an INT8 checkpoint.
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = "fp8xfp4"
    config.parallel_config.enable_eplb = False
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=5120, expert_dtype="int8"
    )
    gate(None, config)
    assert calls == [(("cuda", 0), 5120, None, "int8xint8")]


def test_megamoe_platform_gate_rejects_int8_with_eplb(megamoe_platform_gate):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=5120, expert_dtype="int8"
    )
    with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
        gate(None, config)
    assert calls == []


def test_megamoe_mma_type_resolution(modules, monkeypatch):
    modules(
        "vllm_sail.models.deepseek_v41.config",
        uses_int8_w8a8=lambda config: getattr(config, "w8a8", False),
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    module = load_patch(_MEGAMOE_API)
    w8a8 = SimpleNamespace(w8a8=True)
    fp4 = SimpleNamespace(
        w8a8=False,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(expert_dtype="fp4")
        ),
    )
    assert module.resolve_expert_dtype(w8a8) == "int8"
    assert module.resolve_expert_dtype(fp4) == "fp4"
    assert module.resolve_expert_dtype(SimpleNamespace()) == "fp4"
    assert module.mma_type_for_expert_dtype("int8") == "int8xint8"
    assert module.mma_type_for_expert_dtype("fp4") == "fp8xfp4"
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = "int8xint8"
    with pytest.raises(ValueError, match="requires INT8 experts"):
        module.mma_type_for_expert_dtype("fp4")


@pytest.mark.parametrize("w8a8", [False, True])
@pytest.mark.parametrize("weight_format", ["mxfp4", "int8_channelwise"])
@pytest.mark.parametrize("enable_eplb", [False, True])
def test_int8_constructor_normalizes_weight_and_kernel_formats(
    modules, w8a8, weight_format, enable_eplb
):
    modules(
        "vllm_sail.models.deepseek_v41.config",
        uses_int8_w8a8=lambda config: config.w8a8,
    )
    modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    api = load_patch(_MEGAMOE_API)
    config = SimpleNamespace(
        w8a8=w8a8,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(expert_dtype="fp4" if w8a8 else "int8")
        ),
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    init = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.__init__",
        {
            "torch": SimpleNamespace(
                nn=SimpleNamespace(Module=SimpleNamespace(__init__=lambda _: None))
            ),
            "MEGA_MOE_MXFP4": "mxfp4",
            "MEGA_MOE_INT8_CHANNELWISE": "int8_channelwise",
            "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
            "MEGA_MOE_FORMATS": api.MEGA_MOE_FORMATS,
            "resolve_expert_dtype": api.resolve_expert_dtype,
            "mma_type_for_expert_dtype": api.mma_type_for_expert_dtype,
            "mega_moe_kernel_kwargs": api.mega_moe_kernel_kwargs,
            "EplbLayerState": SimpleNamespace,
        },
    )
    registered = []
    expert = SimpleNamespace(
        _register_weight=lambda *args: registered.append(args),
        parameters=lambda: (),
        _check_runtime_supported=lambda: None,
    )
    kwargs = dict(
        num_experts=2,
        num_local_experts=1,
        experts_start_idx=0,
        top_k=1,
        hidden_size=2048,
        intermediate_size=256,
        activation=SimpleNamespace(name="swiglu", alpha=1, beta=0, clamp=None),
        weight_format=weight_format,
        prefix="layer.experts",
    )
    if enable_eplb:
        with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
            init(expert, config, **kwargs)
        assert registered == []
        return
    init(expert, config, **kwargs)
    assert expert.weight_format == "int8_channelwise"
    assert expert.mma_type == "int8xint8"
    assert expert.mma_format.is_int8
    assert expert.mma_format.kernel == "int8_int8_mega_moe"
    assert registered == [
        ("w13", (1, 512, 2048), None),
        ("w2", (1, 2048, 256), None),
    ]
    assert config.compilation_config.static_forward_context["layer.experts"] is expert


def test_megamoe_api_int8_pins_pre_dispatch_group_size(modules, monkeypatch):
    module = load_patch(_MEGAMOE_API)
    # Removed description fields do not affect actual scale allocation or INT8 pre-dispatch.
    assert "scale_dtype" not in module.MegaMoEFormat._fields
    assert "dispatch_group_size" not in module.MegaMoEFormat._fields
    seen = []

    def dispatch(*args, **kwargs):
        seen.append(kwargs)

    required = (
        *_MEGAMOE_COMMON_APIS,
        *_MEGAMOE_MODE_APIS["int8xint8"],
    )
    api = SimpleNamespace(**{name: lambda: None for name in required})
    api.mega_moe_pre_dispatch = dispatch
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: api)
    )
    view = module.mega_moe_api("int8xint8")
    assert view.int8_int8_mega_moe is api.int8_int8_mega_moe
    view.mega_moe_pre_dispatch()
    view.mega_moe_pre_dispatch(group_size=7)
    assert seen == [{"group_size": 0}, {"group_size": 7}]
    # MXFP4 modes keep the raw module so the shared forward stays untouched.
    mxfp4 = SimpleNamespace(
        **{
            name: lambda: None
            for name in (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS["fp8xfp4"])
        }
    )
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: mxfp4)
    )
    assert module.mega_moe_api("fp8xfp4") is mxfp4


@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "mode,activation",
    [
        ("fp4xfp4", "swiglu"),
        ("fp8xfp4", "swiglu"),
        ("fp8xfp8", "swiglu"),
        ("fp8xfp8", "swiglu_oai"),
        ("fp8xfp8", "situ"),
        ("fp4xfp4", "situ"),
        ("fp8xfp4", "situ"),
        ("bf16xfp4", "situ"),
        ("int8xint8", "swiglu"),
    ],
)
def test_expert_forward_uses_sail_dispatch_and_main_shared_contract(
    tokens, with_shared, mode, activation
):
    activation_name = activation
    calls = []

    class Tensor:
        shape = (tokens, 5120)

        def to(self, dtype):
            calls.append(("dtype", dtype))
            return self

        def contiguous(self):
            return self

        def __iadd__(self, other):
            assert other == "shared-output"
            calls.append("add-shared")
            return self

    hidden, ids, weights, output = Tensor(), Tensor(), Tensor(), Tensor()
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )
    l1, l2 = object(), object()
    kernel_name = _MEGAMOE_MODE_APIS[mode][0]
    expected_kwargs = {"fast_math": False, "activation": activation}
    spec = SimpleNamespace(name="swiglu", alpha=1.0, beta=0.0, clamp=7.0)
    if activation == "situ":
        spec = SimpleNamespace(name="situ", alpha=4.0, beta=25.0, clamp=None)
        expected_kwargs.update(situ_beta=4.0, situ_linear_beta=25.0)
    else:
        expected_kwargs["activation_clamp"] = 7.0
        if activation == "swiglu_oai":
            spec.alpha, spec.beta = 1.7, 1.0
            expected_kwargs["activation_alpha"] = 1.7
    if mode == "fp4xfp4":
        expected_kwargs["recipe"] = (1, 1, 32)

    def dispatch(
        x,
        routed_ids,
        routed_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        num_tokens,
        *,
        mma_type,
        group_size=32,
    ):
        assert (x, routed_ids, routed_weights) == (hidden, ids, weights)
        assert buf_x is buffer.x
        assert buf_x_sf is buffer.x_sf
        assert buf_topk_idx is buffer.topk_idx
        assert buf_topk_weights is buffer.topk_weights
        assert num_tokens == tokens
        assert group_size == (0 if mode in ("fp8xfp8", "int8xint8") else 32)
        assert mma_type == mode
        calls.append("dispatch")

    def kernel(y, first, second, symm, **kwargs):
        assert (y, first, second, symm) == (output, l1, l2, buffer)
        assert kwargs == expected_kwargs
        calls.append("kernel")

    def shared(x):
        assert x is hidden
        calls.append("shared")
        return "shared-output"

    group = object()

    def allocate(
        actual_group, experts, capacity, top_k, h, i, *, mma_type, activation, **kwargs
    ):
        assert (actual_group, experts, capacity, top_k, h, i) == (
            group,
            2,
            4,
            2,
            5120,
            128,
        )
        assert mma_type == mode and activation == activation_name
        assert kwargs == ({"quantization": "channelwise"} if mode == "fp8xfp8" else {})
        calls.append("allocate")
        return buffer

    api = SimpleNamespace(
        mega_moe_pre_dispatch=dispatch,
        get_symm_buffer_for_mega_moe=allocate,
        **{kernel_name: kernel},
    )

    def get_api(mma_type):
        assert mma_type == mode
        return api

    def kernel_weights(name):
        assert name in ("w13", "w2")
        return l1 if name == "w13" else l2

    class Expert(SimpleNamespace):
        @property
        def l1_weights(self):
            return self._kernel_weights("w13")

        @property
        def l2_weights(self):
            return self._kernel_weights("w2")

    ns = {
        "torch": SimpleNamespace(
            int32="i32",
            float32="fp32",
            bfloat16="bf16",
            empty_like=lambda x, dtype: output,
            cuda=SimpleNamespace(current_device=lambda: 0),
        ),
        "envs": SimpleNamespace(VLLM_MOE_SKIP_PADDING=False),
        "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
        "MEGA_MOE_INT8_CHANNELWISE": "int8_channelwise",
        "mega_moe_api": get_api,
        "get_ep_group": lambda: SimpleNamespace(device_group=group),
    }
    get_symm_buffer = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.get_symm_buffer", ns)
    forward = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.forward", ns)
    expert = Expert(
        max_num_tokens=4,
        _synchronize_first_launch=lambda: calls.append("sync"),
        capture_fn=lambda value: calls.append(("capture", value)),
        eplb_state=SimpleNamespace(logical_to_physical_map=None),
        get_symm_buffer=lambda: get_symm_buffer(expert),
        _symm_buffers={},
        num_experts=2,
        top_k=2,
        hidden_size=5120,
        intermediate_size=128,
        mma_type=mode,
        weight_format={
            "fp8xfp8": "fp8_channelwise",
            "int8xint8": "int8_channelwise",
        }.get(mode, "mxfp4"),
        mma_format=SimpleNamespace(
            kernel=kernel_name,
            transform=None if mode == "fp4xfp4" else "transform",
        ),
        _kernel_kwargs=mega_moe_kernel_kwargs(mode, spec, fast_math=False),
        _kernel_weights=kernel_weights,
    )
    assert (
        forward(expert, hidden, weights, ids, shared if with_shared else None) is output
    )
    assert calls == [
        "sync",
        ("capture", ids),
        "allocate",
        ("dtype", "i32"),
        ("dtype", "fp32"),
        "dispatch",
        "kernel",
    ] + (["shared", "add-shared"] if with_shared else [])
    assert expert.get_symm_buffer() is buffer
    assert calls.count("allocate") == 1
    assert expert.mma_type == mode
    expert.max_num_tokens = -1
    with pytest.raises(ValueError, match="exceeds capacity"):
        forward(expert, hidden, weights, ids)


@pytest.mark.parametrize(
    ("meta", "pre_processed", "expected_calls", "expected_transformed"),
    [
        (False, False, ["transform"], False),
        (False, True, [], True),
        (True, False, [], False),
    ],
)
@pytest.mark.parametrize("mode", ["fp8xfp4", "fp8xfp8", "int8xint8"])
def test_expert_processes_weights_after_loading(
    meta, pre_processed, expected_calls, expected_transformed, mode
):
    local = definition(_MEGAMOE_IMPL, _MEGAMOE_CLASS)
    assert (
        sum(
            isinstance(node, ast.FunctionDef)
            and node.name == "process_weights_after_loading"
            for node in local.body
        )
        == 1
    )
    calls = []
    api = object()

    def get_api(mma_type):
        assert mma_type == mode
        return api

    def transform_weights(actual_api):
        assert actual_api is api
        calls.append("transform")

    process = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.process_weights_after_loading",
        {
            "mega_moe_api": get_api,
            "is_weights_pre_processed": lambda: pre_processed,
        },
    )
    expert = SimpleNamespace(
        w13_weight=SimpleNamespace(is_meta=meta),
        mma_type=mode,
        mma_format=SimpleNamespace(transform="transform"),
        _transform_weights=transform_weights,
        _transformed=False,
    )

    process(expert)

    assert calls == expected_calls
    assert expert._transformed is expected_transformed


def test_expert_rejects_reload_after_in_place_transform():
    load_weight = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}._load_weight", {})
    expert = SimpleNamespace(_transformed=True)
    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        load_weight(expert, None, None, "w2", False)


def _int8_scheme(**weight_changes):
    common = {"type": "int", "num_bits": 8, "symmetric": True}
    return {
        "weights": common | {"strategy": "channel", "dynamic": False} | weight_changes,
        "input_activations": common | {"strategy": "token", "dynamic": True},
    }


@pytest.mark.parametrize("as_objects", [False, True])
@pytest.mark.parametrize(
    "changes,valid",
    [
        ({}, True),
        ({"strategy": "tensor"}, False),
        ({"dynamic": True}, False),
        ({"symmetric": False}, False),
        ({"num_bits": 4}, False),
        ({"type": "float"}, False),
        ({"group_size": 128}, False),
        ({"block_structure": [128, 128]}, False),
    ],
)
def test_step5_int8_scheme_requires_channel_w8a8(as_objects, changes, valid):
    module = load_patch(_MEGAMOE_API)
    scheme = _int8_scheme(**changes)
    if as_objects:
        scheme = {k: SimpleNamespace(**v) for k, v in scheme.items()}
    assert module.is_int8_w8a8_scheme(scheme) is valid
    assert not module.is_int8_w8a8_scheme(None)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), None])
@pytest.mark.parametrize("ppu,deepgemm", [(True, True), (False, True), (True, False)])
def test_step5_int8_hardware_gate_is_exact_sm80(
    modules, monkeypatch, capability, ppu, deepgemm
):
    device_ids, calls = [], []

    def get_capability(device_id):
        device_ids.append(device_id)
        return (
            None
            if capability is None
            else SimpleNamespace(major=capability[0], minor=capability[1])
        )

    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: ppu, get_device_capability=get_capability
        ),
    )
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: deepgemm)
    module = load_patch(_MEGAMOE_API)
    monkeypatch.setattr(module, "mega_moe_api", calls.append)
    if capability == (8, 0) and ppu and deepgemm:
        module.check_mega_moe_supported(
            SimpleNamespace(index=3), 2048, 256, "int8xint8"
        )
        assert calls == ["int8xint8"]
    else:
        with pytest.raises(NotImplementedError, match="810E"):
            module.check_mega_moe_supported(
                SimpleNamespace(index=3), 2048, 256, "int8xint8"
            )
        assert not calls
    assert device_ids == ([3] if ppu and deepgemm else [])


@pytest.mark.parametrize("eplb,redundant", [(False, 0), (True, 0), (False, 1)])
def test_step5_int8_platform_pins_mode_and_rejects_eplb(
    megamoe_platform_gate, eplb, redundant
):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="step5", hidden_size=2048, moe_intermediate_size=256
    )
    config.quant_config = SimpleNamespace(
        get_name=lambda: "compressed-tensors",
        quant_format="int-quantized",
        target_scheme_map={"Linear": _int8_scheme()},
    )
    config.parallel_config.enable_eplb = eplb
    config.parallel_config.eplb_config = SimpleNamespace(
        num_redundant_experts=redundant
    )
    if eplb or redundant:
        with pytest.raises(ValueError, match="does not support EPLB"):
            gate(None, config)
        assert not calls
    else:
        gate(None, config)
        assert calls == [(("cuda", 0), 2048, 256, "int8xint8")]


@pytest.mark.parametrize("mode", ["fp8xfp4", "int8xint8"])
def test_step5_dense_mtp_skips_inherited_megamoe_gate(megamoe_platform_gate, mode):
    gate, target, envs, calls = megamoe_platform_gate
    target.model_config.hf_text_config = SimpleNamespace(
        model_type="step5", hidden_size=2048, moe_intermediate_size=256
    )
    target.quant_config = SimpleNamespace(
        get_name=lambda: "compressed-tensors",
        quant_format="int-quantized",
        target_scheme_map={"Linear": _int8_scheme()},
    )
    target.parallel_config.enable_eplb = False
    target.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = mode
    draft_model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            model_type="step5_mtp", hidden_size=2048, moe_intermediate_size=256
        )
    )
    target.speculative_config = SimpleNamespace(draft_model_config=draft_model_config)
    gate(None, target)

    # Match the upstream replacement of just model_config for the MTP draft.
    draft = SimpleNamespace(**(vars(target) | {"model_config": draft_model_config}))
    draft.attention_config = SimpleNamespace()
    gate(None, draft)

    assert calls == [(("cuda", 0), 2048, 256, "int8xint8")]
    assert draft.kernel_config is target.kernel_config
    assert target.kernel_config.moe_backend == "deep_gemm_mega_moe"
    assert draft.attention_config.flash_attn_max_num_splits_for_cuda_graph == 0


def test_step5_int8_not_selected_for_unrelated_checkpoint(megamoe_platform_gate):
    gate, config, envs, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="other", hidden_size=2048
    )
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = "int8xint8"
    with pytest.raises(ValueError, match="requires INT8 experts"):
        gate(None, config)
    assert not calls
    config.kernel_config.moe_backend = "auto"
    del envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE
    gate(None, config)
    assert not calls


class _MegaTensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.device = SimpleNamespace(index=0)
        self.requires_grad = False

    @property
    def shape(self):
        return self.values.shape

    @property
    def ndim(self):
        return self.values.ndim

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def data(self):
        return self

    @data.setter
    def data(self, other):
        self.values = other.values

    def __getitem__(self, index):
        return _MegaTensor(self.values[index])

    def chunk(self, count, dim):
        return tuple(_MegaTensor(a) for a in np.split(self.values, count, axis=dim))

    def squeeze(self, dim):
        return _MegaTensor(np.squeeze(self.values, axis=dim))

    def unsqueeze(self, dim):
        return _MegaTensor(np.expand_dims(self.values, axis=dim))

    def copy_(self, other):
        self.values[...] = other.values

    def flatten(self):
        return _MegaTensor(self.values.reshape(-1))

    def numel(self):
        return self.values.size

    def reshape(self, *shape):
        return _MegaTensor(self.values.reshape(shape))

    def contiguous(self):
        return self

    def to(self, dtype):
        return _MegaTensor(self.values.astype(dtype))


@pytest.fixture
def step5_int8_experts(modules, monkeypatch):
    from vllm_sail import envs

    for name in (
        "MEGA_MOE_MMA_TYPE",
        "MEGA_MOE_ULTRA_EP",
        "STEP5_STATIC_REDUNDANT_EXPERTS",
    ):
        monkeypatch.delenv("VLLM_SAIL_" + name, raising=False)
        monkeypatch.delenv("VLLM_PPU_" + name, raising=False)

    class Module:
        def __init__(self):
            self.params = {}

        def register_parameter(self, name, value):
            self.params[name] = value
            setattr(self, name, value)

        def register_buffer(self, name, value, persistent):
            setattr(self, name, value)

        def named_parameters(self):
            return self.params.items()

        def parameters(self):
            return self.params.values()

        def _map_global_expert_id(self, expert_id):
            return (
                [expert_id - self.experts_start_idx]
                if self.experts_start_idx <= expert_id < self.experts_end_idx
                else []
            )

    class Quant:
        quant_format = "int-quantized"
        ignore = []
        packed_modules_mapping = {}
        target_scheme_map = {"Linear": _int8_scheme() | {"format": None}}
        schemes = {}

        def get_scheme_dict(self, layer, layer_name):
            return self.schemes.get(layer_name)

    modules(
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
        CompressedTensorsConfig=Quant,
    )
    modules(
        "vllm.model_executor.layers.quantization.compressed_tensors.utils",
        should_ignore_layer=lambda name, ignore, fused_mapping: name in ignore,
    )
    modules(
        "vllm.model_executor.layers.quantization.mxfp4",
        Mxfp4Config=type("Mxfp4", (), {}),
    )
    modules(_MEGAMOE_PROVIDER, MEGA_MOE_MXFP4="MXFP4")
    utility = load_patch(_MEGAMOE_API)
    torch = SimpleNamespace(
        nn=SimpleNamespace(Module=Module, Parameter=lambda x, requires_grad: x),
        int8=np.int8,
        int32=np.int32,
        int64=np.int64,
        float32=np.float32,
        bfloat16=np.float16,
        float8_e4m3fn="fp8",
        empty=lambda shape, dtype: _MegaTensor(np.empty(shape, dtype=dtype)),
        zeros=lambda *shape, dtype: _MegaTensor(np.zeros(shape, dtype=dtype)),
        empty_like=lambda x: _MegaTensor(np.empty_like(x.values)),
        no_grad=lambda: (lambda fn: fn),
        where=lambda mask, yes, no: _MegaTensor(np.where(mask.values, yes, no.values)),
    )
    namespace = dict(
        torch=torch,
        envs=envs,
        sail_envs=envs,
        DeepGemmMegaMoEExperts=Module,
        MEGA_MOE_MXFP4="MXFP4",
        MEGA_MOE_FORMATS=utility.MEGA_MOE_FORMATS,
        EplbLayerState=lambda: SimpleNamespace(logical_to_physical_map=None),
        set_weight_attrs=lambda p, attrs: p.__dict__.update(attrs),
        check_mega_moe_supported=lambda *args: None,
        SimpleNamespace=SimpleNamespace,
        _FP8_CHANNELWISE="fp8_channelwise",
        _INT8_CHANNELWISE="int8_channelwise",
        MEGA_MOE_INT8_CHANNELWISE="int8_channelwise",
        MEGA_MOE_FP8_CHANNELWISE="fp8_channelwise",
        uses_int8_w8a8=lambda config: False,
        mma_type_for_expert_dtype=utility.mma_type_for_expert_dtype,
        mega_moe_kernel_kwargs=utility.mega_moe_kernel_kwargs,
        _MegaMoEMethod=SimpleNamespace,
        get_ep_group=lambda: SimpleNamespace(
            device_group=SimpleNamespace(size=lambda: 2, rank=lambda: 1)
        ),
        is_int8_w8a8_scheme=utility.is_int8_w8a8_scheme,
    )
    parent = function(_MEGAMOE_IMPL, _MEGAMOE_CLASS, namespace)
    namespace["PPUDeepGemmMegaMoEExperts"] = parent
    function(
        "vllm_sail/models/step5/mega_moe.py", "_int8_channelwise_config", namespace
    )
    cls = function(
        "vllm_sail/models/step5/mega_moe.py", "PPUStep5MegaMoEExperts", namespace
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            enable_dbo=False,
            data_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_transfer_config=None,
        speculative_config=None,
    )
    kwargs = dict(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=4,
        quant_config=Quant(),
        activation="swiglustep",
        activation_clamp=7.0,
        prefix="model.layers.3.moe.experts.routed_experts",
    )
    return SimpleNamespace(
        cls=cls, config=config, kwargs=kwargs, namespace=namespace, utility=utility
    )


@pytest.mark.parametrize(
    "bad",
    [
        "asymmetric",
        "mixed",
        "ignored",
        "format",
        "projection_mixed",
        "projection_ignored",
    ],
)
def test_step5_int8_checks_each_bank_before_allocating(step5_int8_experts, bad):
    h = step5_int8_experts
    quant = h.kwargs["quant_config"]
    prefix = h.kwargs["prefix"]
    if bad == "asymmetric":
        quant.target_scheme_map = {"Linear": _int8_scheme(symmetric=False)}
    elif bad == "mixed":
        quant.schemes = {prefix + ".w2_weight": _int8_scheme(strategy="tensor")}
    elif bad == "ignored":
        quant.ignore = [prefix + ".w2_weight"]
    elif bad == "projection_mixed":
        quant.schemes = {
            prefix.removesuffix(".experts.routed_experts") + ".down_proj": _int8_scheme(
                type="float"
            )
        }
    elif bad == "projection_ignored":
        quant.ignore = [prefix.removesuffix(".experts.routed_experts") + ".up_proj"]
    else:
        quant.target_scheme_map = {
            "Linear": _int8_scheme() | {"format": "pack-quantized"}
        }
    with pytest.raises(
        ValueError, match="requires MXFP4, channelwise FP8 or INT8 W8A8"
    ):
        h.cls(h.config, **h.kwargs)
    assert not h.config.compilation_config.static_forward_context


@pytest.mark.parametrize(
    "invalid", ["ep", "eplb", "redundant", "dbo", "ubatch", "topk"]
)
def test_step5_int8_preserves_parallelism_limits(step5_int8_experts, invalid):
    h = step5_int8_experts
    parallel = h.config.parallel_config
    if invalid == "ep":
        parallel.enable_expert_parallel = False
    elif invalid == "eplb":
        parallel.enable_eplb = True
    elif invalid == "redundant":
        parallel.eplb_config.num_redundant_experts = 1
    elif invalid == "dbo":
        parallel.enable_dbo = True
    elif invalid == "ubatch":
        parallel.ubatch_size = 2
    else:
        h.kwargs["top_k"] = 17
    with pytest.raises(ValueError):
        h.cls(h.config, **h.kwargs)


@pytest.mark.parametrize("bank_overrides", [False, True])
@pytest.mark.parametrize("column_scales", [False, True])
def test_step5_int8_loads_global_banks_and_transforms_once(
    step5_int8_experts, column_scales, bank_overrides
):
    h = step5_int8_experts
    if bank_overrides:
        quant = h.kwargs["quant_config"]
        quant.target_scheme_map = {}
        quant.schemes = {
            h.kwargs["prefix"] + "." + bank: _int8_scheme()
            for bank in ("w13_weight", "w2_weight")
        }
    layer = h.cls(h.config, **h.kwargs)
    assert layer.mma_type == "int8xint8" and not layer.ultra_ep_requested
    assert layer.w13_weight.shape == (2, 8, 8)
    assert layer.w2_weight.shape == (2, 8, 4)
    assert layer.w13_weight_scale.shape == (2, 8)
    assert layer.w2_weight_scale.quant_method == "channel"
    for name, param in layer.named_parameters():
        shape = (4, *param.shape[1:])
        raw = np.arange(np.prod(shape), dtype=param.dtype).reshape(shape)
        if column_scales and name.endswith("scale"):
            raw = raw[..., None]
        assert layer.weight_loader(param, _MegaTensor(raw), return_success=True)
        np.testing.assert_array_equal(param.values, raw[2:].reshape(param.shape))
    with pytest.raises(ValueError, match="Invalid w2 INT8 weight"):
        layer._load_weight(
            layer.w2_weight[0],
            _MegaTensor(np.ones((8, 4), dtype=np.uint8)),
            "w2",
            False,
        )
    calls = []

    def transform(l1, l2):
        calls.append("transform")
        return tuple(
            tuple(_MegaTensor(t.values.copy()) for t in pair) for pair in (l1, l2)
        )

    api = SimpleNamespace(transform_weights_for_mega_moe=transform)
    h.namespace["mega_moe_api"] = lambda mode: api
    layer.prepare_weights()
    transformed = (layer.l1_weights, layer.l2_weights)
    layer.prepare_weights()
    assert calls == ["transform"]
    assert layer._transformed
    assert layer.l1_weights[0].values is transformed[0][0].values
    with pytest.raises(RuntimeError, match="Reloading transformed"):
        layer.weight_loader(
            layer.w2_weight, _MegaTensor(np.zeros((2, 8, 4), dtype=np.int8))
        )
    layer.eplb_state.logical_to_physical_map = object()
    with pytest.raises(NotImplementedError, match="does not support EPLB"):
        layer.forward(None, None, None)


@pytest.mark.parametrize("tokens", [0, 3])
def test_step5_int8_forward_uses_token_dispatch_and_masks_padding(
    step5_int8_experts, tokens
):
    h = step5_int8_experts
    layer = h.cls(h.config, **h.kwargs)
    layer.ready = True
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )
    layer.get_symm_buffer = lambda replicas: buffer
    events = []

    def dispatch(x, ids, weights, *, group_size, mma_type, num_tokens, **kwargs):
        assert group_size == 0 and mma_type == "int8xint8"
        assert num_tokens == tokens and ids.dtype == np.int32
        if tokens:
            assert (ids.values[-1] == -1).all() and (weights.values[-1] == 0).all()
            assert (ids.values[:-1] == 2).all()
        events.append("dispatch")

    def kernel(output, l1, l2, symm, *, recipe=(1, 1, 0), **kwargs):
        assert recipe == (1, 1, 0) and symm is buffer
        assert (
            kwargs["activation"] == "swiglu_step" and kwargs["activation_clamp"] == 7.0
        )
        output.values.fill(0)
        events.append("kernel")

    api = SimpleNamespace(mega_moe_pre_dispatch=dispatch, int8_int8_mega_moe=kernel)
    h.namespace["mega_moe_api"] = lambda mode: api
    hidden = _MegaTensor(np.ones((tokens, 8), dtype=np.float16))
    ids = _MegaTensor(np.full((tokens, 2), 2, dtype=np.int32))
    weights = _MegaTensor(np.ones((tokens, 2), dtype=np.float32))
    padding = _MegaTensor(np.arange(tokens) == tokens - 1)
    output = layer.forward(hidden, weights, ids, padding)
    assert output.shape == hidden.shape and events == ["dispatch", "kernel"]


@pytest.mark.upstream_source
def test_step5_int8_checkpoint_names_reach_real_model_loader(
    step5_int8_experts, modules, upstream_source_root
):
    h = step5_int8_experts
    layer = h.cls(h.config, **h.kwargs)
    prefix = "layers.3.moe.experts.routed_experts."
    modules(
        "vllm.model_executor.model_loader.weight_utils",
        default_weight_loader=lambda *args: pytest.fail("unexpected default loader"),
        maybe_remap_kv_scale_name=lambda name, params: name,
    )
    load = function(
        upstream_source_root / "vllm/models/step5/nvidia/model.py",
        "Step5Model.load_weights",
        dict(
            extract_layer_index=lambda prefix: 3,
            is_pp_missing_parameter=lambda name, model: False,
            _STEP5_WEIGHT_SHARDS=[],
            skip_spec_layers=lambda weights, config: weights,
        ),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(num_attention_groups=2, num_hidden_layers=4),
        moe_num_experts=4,
        named_parameters=lambda: [
            (prefix + name, p) for name, p in layer.named_parameters()
        ],
    )
    tensors = []
    for projection, rows, width in (("gate", 4, 8), ("up", 4, 8), ("down", 8, 4)):
        for suffix, shape, dtype in (
            ("weight", (4, rows, width), np.int8),
            ("weight_scale", (4, rows, 1), np.float32),
        ):
            values = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
            tensors.append(
                (f"model.layers.3.moe.{projection}_proj.{suffix}", _MegaTensor(values))
            )
    loaded = load(model, tensors)
    assert loaded == {prefix + name for name, _ in layer.named_parameters()}
    for (_, source), (bank, shard) in zip(
        tensors,
        [
            ("w13", "w1"),
            ("w13", "w1"),
            ("w13", "w3"),
            ("w13", "w3"),
            ("w2", "w2"),
            ("w2", "w2"),
        ],
        strict=True,
    ):
        scale = source.ndim == 3 and source.shape[-1] == 1
        actual = getattr(layer, bank + ("_weight_scale" if scale else "_weight")).values
        if bank == "w13":
            actual = actual[:, :4] if shard == "w1" else actual[:, 4:]
        np.testing.assert_array_equal(actual, source.values[2:].reshape(actual.shape))


@pytest.mark.parametrize("partial", [False, True])
def test_step5_int8_ignored_tail_keeps_bf16_and_rejects_partial_banks(
    megamoe_patch, modules, partial
):
    h = megamoe_patch
    prefix = "model.layers.88.moe.experts"
    ignored = {prefix + ".w13_weight"}
    if not partial:
        ignored.add(prefix + ".w2_weight")
    modules(
        "vllm.model_executor.layers.quantization.compressed_tensors.utils",
        should_ignore_layer=lambda name, ignore, fused_mapping: name in ignore,
    )
    quant = SimpleNamespace(
        get_name=lambda: "compressed-tensors", ignore=ignored, packed_modules_mapping={}
    )
    h.patch.install()
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        parallel_config=SimpleNamespace(
            all2all_backend="allgather_reducescatter", use_sequence_parallel_moe=False
        ),
    )
    kwargs = dict(quant_config=quant, prefix=prefix, activation_clamp=7.0)
    if partial:
        with pytest.raises(ValueError, match="both expert banks to match"):
            h.step5.Step5MegaMoE(config, **kwargs)
    else:
        result = h.step5.Step5MegaMoE(config, **kwargs)
        assert result.kwargs["quant_config"] is None
        assert result.kwargs["prefix"] == prefix
        assert config.kernel_config.moe_backend == "deep_gemm_mega_moe"
