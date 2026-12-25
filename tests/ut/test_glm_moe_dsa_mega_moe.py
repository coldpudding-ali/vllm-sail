# SPDX-License-Identifier: Apache-2.0
"""Exercise the DeepseekV2MoE alias without importing a device runtime."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch
from tests.support.source import function
from vllm_sail.utils.deep_gemm_mega import resolve_expert_dtype, step5_uses_int8_w8a8

PATCH = "vllm_sail/patch/enhancement/models/glm_moe_dsa.py"
RUNNER = "vllm_sail/models/glm_moe_dsa.py"
COMMON = "vllm_sail/models/glm_mega_moe.py"
MEGA = "deep_gemm_mega_moe"


@pytest.mark.parametrize(
    "model,target,backend,ppu,selected",
    [
        ("glm_moe_dsa", None, MEGA, True, True),
        ("deepseek_mtp", "glm_moe_dsa", MEGA, True, True),
        ("deepseek_mtp", None, MEGA, True, False),
        ("deepseek_mtp", "deepseek_v32", MEGA, True, False),
        ("deepseek_v32", None, MEGA, True, False),
        ("glm5_next_text", None, MEGA, True, False),
        ("glm_moe_dsa", None, "auto", True, False),
        ("glm_moe_dsa", None, MEGA, False, False),
        (None, None, MEGA, True, False),
    ],
)
def test_factory_is_local_to_glm_dsa(modules, model, target, backend, ppu, selected):
    def model_config(kind):
        return NS(hf_text_config=NS(model_type=kind))

    runtime = (
        NS(
            model_config=model_config(model),
            speculative_config=NS(target_model_config=model_config(target))
            if target
            else None,
            kernel_config=NS(moe_backend=backend),
        )
        if model
        else None
    )
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: ppu))
    modules("vllm.config", get_current_vllm_config_or_none=lambda: runtime)

    def factory(*args, **kwargs):
        return args, kwargs

    original = modules("vllm.model_executor.layers.fused_moe", FusedMoEFactory=factory)
    alias = modules("vllm.model_executor.models.deepseek_v2", FusedMoEFactory=factory)
    modules("vllm_sail.models.glm_moe_dsa", GlmDsaMegaMoE=factory)
    load_patch(PATCH)
    assert original.FusedMoEFactory is factory
    args, kwargs = alias.FusedMoEFactory(prefix="model.layers.78.mlp.experts")
    assert args == ((runtime, runtime.model_config.hf_text_config) if selected else ())
    assert kwargs == {"prefix": "model.layers.78.mlp.experts"}


@pytest.fixture
def runner(modules):
    calls = []

    class Gate:
        e_score_correction_bias = NS(data="bias")

        def __call__(self, x):
            calls.append(("gate", x))
            return "logits", None

    class Bank:
        top_k = 8
        num_local_experts = 32
        shared_experts = None
        shared_experts_use_tp = False

        def __call__(self, x, weights, ids):
            calls.append(("routed", x, weights, ids))
            return 11

    def build(*args, **kwargs):
        calls.append(("build", args, kwargs))
        return Bank()

    def topk(*args, **kwargs):
        calls.append(("route", args, kwargs))
        return "weights", "ids"

    def reduce(value):
        calls.append(("reduce", value))
        return value * 2

    modules("torch", nn=NS(Module=object), no_grad=lambda: lambda fn: fn)
    modules(
        "vllm.distributed",
        tensor_model_parallel_all_gather=None,
        tensor_model_parallel_all_reduce=reduce,
        get_ep_group=lambda: NS(world_size=8, rank_in_group=5),
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    modules(
        "vllm.forward_context",
        get_forward_context=None,
        is_forward_context_available=lambda: False,
        override_forward_context=None,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe",
        MEGA_MOE_MXFP4="mxfp4",
        MegaMoEActivation=NS,
    )
    modules("vllm.model_executor.model_loader.weight_utils", default_weight_loader=None)
    modules("vllm.model_executor.models.utils", sequence_parallel_chunk=None)
    modules("vllm.model_executor.utils", is_weights_pre_processed=None)
    modules(
        "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe",
        PPUDeepGemmMegaMoEExperts=object,
    )
    modules(
        "vllm_sail.models.glm_mega_moe",
        build_mega_moe_experts=build,
        forward_mega_moe=load_patch(COMMON).forward_mega_moe,
    )
    modules("vllm.logger", init_logger=lambda name: NS(info=lambda *args: None))
    modules(
        "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
        fused_grouped_topk=topk,
    )
    cls = load_patch(RUNNER).GlmDsaMegaMoE
    kwargs = dict(
        vllm_config=NS(parallel_config=NS(expert_placement_strategy="linear")),
        config=NS(n_routed_experts=256, num_experts_per_tok=8),
        gate=Gate(),
        shared_experts=lambda x: 3,
        quant_config=NS(get_name=lambda: "compressed-tensors"),
        prefix="model.layers.78.mlp.experts",
        num_experts=256,
        top_k=8,
        routed_scaling_factor=2.5,
        renormalize=True,
        is_sequence_parallel=False,
        reduce_results=True,
        fuse_shared_experts=False,
    )
    return cls, kwargs, calls


@pytest.mark.parametrize("layer", [3, 78])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("method", ["compressed-tensors", "mxfp4"])
def test_dsa_uses_native_loader_prefix_and_scales_only_routing(
    runner, layer, shared, method
):
    cls, kwargs, calls = runner
    kwargs["quant_config"] = NS(get_name=lambda: method)
    if not shared:
        kwargs["shared_experts"] = None
    kwargs["prefix"] = f"model.layers.{layer}.mlp.experts"
    obj = cls(**kwargs)
    assert obj.experts is obj.routed_experts
    _, args, options = calls.pop()
    assert args[-2] is kwargs["quant_config"]
    assert args[-1] == kwargs["prefix"]
    assert options == dict(
        ep_size=8, num_experts=256, experts_start_idx=160, external_shared=True
    )
    x = NS(shape=(7, 6144))
    assert obj.forward(x, x) == (14 if shared else 11)
    assert calls == [
        ("gate", x),
        (
            "route",
            (x, "logits", 8, True, "bias"),
            dict(
                num_expert_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                routed_scaling_factor=2.5,
            ),
        ),
        ("routed", x, "weights", "ids"),
    ]


@pytest.mark.parametrize("sp", [True, False])
def test_shared_tp_reduction_excludes_routed_output(runner, sp):
    cls, kwargs, calls = runner
    obj = cls(**kwargs)
    obj.tp_size = 2
    obj.is_sequence_parallel = sp
    # Use a scalar stand-in for the gathered routed tensor.
    obj.forward.__globals__["forward_mega_moe"] = lambda *args: 11
    assert obj.forward(None, None) == (14 if sp else 17)
    assert [c for c in calls if c[0] == "reduce"] == ([] if sp else [("reduce", 3)])


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("quant_config", None, "W8A8"),
        ("quant_config", NS(get_name=lambda: "awq"), "W8A8"),
        ("gate", NS(e_score_correction_bias=None), "correction"),
        ("num_experts", 288, "geometry"),
        ("top_k", 4, "geometry"),
        ("reduce_results", False, "reduced"),
        ("fuse_shared_experts", True, "separate"),
    ],
)
def test_dsa_rejects_incompatible_factory_arguments(runner, key, value, match):
    cls, kwargs, calls = runner
    kwargs[key] = value
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)
    assert not calls


def test_dsa_rejects_non_linear_placement_through_common_builder(runner, modules):
    # The runner stubs the builder, so exercise the real common guard here.
    _, kwargs, calls = runner
    modules(
        "vllm_sail.models.glm_mega_moe",
        build_mega_moe_experts=load_patch(COMMON).build_mega_moe_experts,
    )
    cls = load_patch(RUNNER).GlmDsaMegaMoE
    kwargs["vllm_config"] = NS(
        parallel_config=NS(
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=NS(num_redundant_experts=0),
            enable_dbo=False,
            ubatch_size=1,
            expert_placement_strategy="round_robin",
        )
    )
    with pytest.raises(ValueError, match="linear expert placement"):
        cls(**kwargs)
    assert not calls


@pytest.mark.parametrize(
    "model,target,dtype,accepted",
    [
        ("glm_moe_dsa", None, "mxfp4", True),
        ("glm_moe_dsa", None, "fp4", True),
        ("deepseek_mtp", "glm_moe_dsa", "mxfp4", True),
        ("glm_moe_dsa", None, "fp8", False),
        ("deepseek_mtp", "deepseek_v32", "mxfp4", False),
        ("deepseek_mtp", None, "mxfp4", False),
        ("deepseek_v32", None, "mxfp4", False),
    ],
)
def test_dsa_platform_mxfp4_scope(modules, model, target, dtype, accepted):
    text = NS(
        model_type=model,
        expert_dtype=dtype,
        hidden_size=6144,
        moe_intermediate_size=2048,
    )
    config = NS(
        kernel_config=NS(moe_backend=MEGA),
        model_config=NS(hf_text_config=text),
        parallel_config=NS(use_ubatching=False),
        quant_config=NS(get_name=lambda: "mxfp4"),
        compilation_config=NS(custom_ops=[]),
        attention_config=NS(),
        speculative_config=NS(
            target_model_config=NS(hf_text_config=NS(model_type=target))
        )
        if target
        else None,
    )
    check = Mock()
    modules("vllm_sail.ops")
    modules(
        "torch",
        device=lambda kind, index: (kind, index),
        cuda=NS(current_device=lambda: 0),
    )
    modules(
        "vllm_sail.utils.deep_gemm_mega",
        check_mega_moe_supported=check,
        resolve_expert_dtype=resolve_expert_dtype,
        step5_uses_int8_w8a8=step5_uses_int8_w8a8,
        mma_type_for_expert_dtype=Mock(
            side_effect=AssertionError("unexpected fallback")
        ),
    )
    source = "vllm_sail/platform.py"
    namespace = {"logger": Mock(), "_retarget_dense_draft_backend": Mock()}
    function(source, "_is_glm_dsa_or_draft", namespace)
    apply_defaults = function(
        source, "PPUPlatform.apply_config_platform_defaults", namespace
    )
    if accepted:
        apply_defaults(None, config)
        check.assert_called_once_with(("cuda", 0), 6144, 2048, "fp4xfp4")
    else:
        with pytest.raises(ValueError, match="expert_dtype"):
            apply_defaults(None, config)
        check.assert_not_called()
