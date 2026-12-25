# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager, nullcontext
from copy import copy
from functools import partial
from math import prod
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.mega_moe import channelwise_quant_config as quant_config
from tests.support.modules import load_patch
from tests.support.source import function
from vllm_sail.utils.deep_gemm_mega import (
    MEGA_MOE_FORMATS,
    MEGA_MOE_FP8_CHANNELWISE,
    MEGA_MOE_INT8_CHANNELWISE,
    check_channelwise_expert_projections,
    mega_moe_kernel_kwargs,
    mma_type_for_expert_dtype,
    resolve_expert_dtype,
    step5_uses_int8_w8a8,
)

SOURCE = "vllm_sail/models/glm_mega_moe.py"
BASE = "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_mega_moe.py"
PATCH = "vllm_sail/patch/enhancement/models/glm5_next.py"
MXFP4 = "mxfp4"


@pytest.mark.parametrize(
    "kind,expected", [("mxfp4", "fp4xfp4"), ("compressed-tensors", None)]
)
@pytest.mark.parametrize("expert_dtype", [None, "fp8", "int8"])
def test_glm_platform_selects_mma_from_quantization_format(
    modules, kind, expected, expert_dtype
):
    # A GLM export may omit expert_dtype or disagree with the actual weights.
    text = SimpleNamespace(
        model_type="glm5_next_text",
        hidden_size=4096,
        moe_intermediate_size=2048,
        expert_dtype=expert_dtype,
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=SimpleNamespace(use_ubatching=False),
        quant_config=SimpleNamespace(get_name=lambda: kind),
        compilation_config=SimpleNamespace(custom_ops=[]),
        attention_config=SimpleNamespace(),
        speculative_config=None,
    )
    check_supported = Mock()
    modules("vllm_sail.ops")
    modules(
        "torch",
        device=lambda kind, index: (kind, index),
        cuda=SimpleNamespace(current_device=lambda: 0),
    )
    modules(
        "vllm_sail.utils.deep_gemm_mega",
        check_mega_moe_supported=check_supported,
        resolve_expert_dtype=resolve_expert_dtype,
        step5_uses_int8_w8a8=step5_uses_int8_w8a8,
        mma_type_for_expert_dtype=Mock(
            side_effect=AssertionError("unexpected dtype fallback")
        ),
    )
    apply_defaults = function(
        "vllm_sail/platform.py",
        "PPUPlatform.apply_config_platform_defaults",
        {"logger": Mock()},
    )
    apply_defaults(None, config)
    check_supported.assert_called_once_with(("cuda", 0), 4096, 2048, expected)


@pytest.fixture
def select():
    return function(
        SOURCE,
        "select_weight_format",
        dict(
            MEGA_MOE_MXFP4=MXFP4,
            MEGA_MOE_FP8_CHANNELWISE=MEGA_MOE_FP8_CHANNELWISE,
            MEGA_MOE_INT8_CHANNELWISE=MEGA_MOE_INT8_CHANNELWISE,
            check_channelwise_expert_projections=check_channelwise_expert_projections,
        ),
    )


@pytest.mark.parametrize(
    "quant_type,expected",
    [("float", MEGA_MOE_FP8_CHANNELWISE), ("int", MEGA_MOE_INT8_CHANNELWISE)],
)
def test_select_channelwise_format(select, quant_type, expected):
    assert select(quant_config(quant_type), "model.layers.2.mlp.experts", 3) == expected


@pytest.mark.parametrize("ignored", [None, "model.layers.2.mlp.experts.2.down_proj"])
def test_select_mxfp4_checks_every_native_projection(select, modules, ignored):
    calls = []

    def skipped(**kwargs):
        calls.append(kwargs)
        return kwargs["prefix"] in kwargs["ignored_layers"]

    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=skipped,
    )
    config = SimpleNamespace(
        get_name=lambda: "mxfp4",
        ignored_layers=[ignored] if ignored else None,
        packed_modules_mapping={"gate_up_proj": ["gate_proj", "up_proj"]},
    )
    if ignored:
        with pytest.raises(ValueError, match=ignored):
            select(config, "model.layers.2.mlp.experts", 3)
    else:
        assert select(config, "model.layers.2.mlp.experts", 3) == MXFP4
    assert [call["prefix"] for call in calls] == [
        f"model.layers.2.mlp.experts.{expert}.{projection}"
        for expert in range(3)
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]
    assert all(call["fused_mapping"] is config.packed_modules_mapping for call in calls)
    assert all(
        call["ignored_layers"] == (config.ignored_layers or []) for call in calls
    )


@pytest.mark.parametrize("config", [None, SimpleNamespace(get_name=lambda: "fp8")])
def test_select_rejects_unsupported_quantization(select, config):
    with pytest.raises(ValueError, match="channelwise W8A8 or MXFP4"):
        select(config, "model.layers.2.mlp.experts", 2)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), None])
def test_deferred_format_admits_only_810e_and_890(modules, monkeypatch, capability):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True,
            get_device_capability=lambda **kwargs: (
                SimpleNamespace(major=capability[0], minor=capability[1])
                if capability is not None
                else None
            ),
            has_device_capability=lambda value, **kwargs: capability == (8, 9),
        ),
    )
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: True)
    module = load_patch("vllm_sail/utils/deep_gemm_mega.py")
    calls = []
    monkeypatch.setattr(module, "mega_moe_api", calls.append)
    device = SimpleNamespace(index=0)
    if capability in ((8, 0), (8, 9)):
        module.check_mega_moe_supported(device, 4096, 2048, None)
    else:
        with pytest.raises(NotImplementedError, match="810E or Zhenwu M890"):
            module.check_mega_moe_supported(device, 4096, 2048, None)
    assert not calls


@pytest.mark.parametrize("ppu,deep_gemm", [(False, True), (True, False)])
def test_deferred_format_requires_ppu_and_deep_gemm(modules, ppu, deep_gemm):
    modules("vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: ppu))
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: deep_gemm)
    module = load_patch("vllm_sail/utils/deep_gemm_mega.py")
    with pytest.raises(NotImplementedError, match="and DeepGEMM"):
        module.check_mega_moe_supported(SimpleNamespace(index=0), 4096, 2048, None)


@pytest.fixture
def initialization(select):
    calls = []

    def experts(vllm_config, **kwargs):
        calls.append((vllm_config, kwargs))
        return SimpleNamespace(**kwargs)

    build = function(
        SOURCE,
        "build_mega_moe_experts",
        dict(
            select_weight_format=select,
            MEGA_MOE_MXFP4=MXFP4,
            MEGA_MOE_INT8_CHANNELWISE=MEGA_MOE_INT8_CHANNELWISE,
            MegaMoEActivation=lambda name, **kwargs: SimpleNamespace(
                name=name, **kwargs
            ),
            PPUGlmMegaMoEExperts=experts,
        ),
    )
    initialize = function(
        SOURCE, "initialize_mega_moe", {"build_mega_moe_experts": build}
    )
    owner = SimpleNamespace(
        tp_size=1,
        ep_size=2,
        n_physical_experts=8,
        n_logical_experts=8,
        n_local_physical_experts=4,
        physical_expert_start=4,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            enable_dbo=False,
            ubatch_size=1,
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
    )
    config = SimpleNamespace(
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        num_experts_per_tok=2,
        norm_topk_prob=True,
        hidden_size=2048,
        moe_intermediate_size=512,
        swiglu_limit=7.0,
    )
    return initialize, owner, vllm_config, config, calls


@pytest.mark.parametrize(
    "kind,expected,mma",
    [
        ("float", MEGA_MOE_FP8_CHANNELWISE, None),
        ("int", MEGA_MOE_INT8_CHANNELWISE, None),
        ("mxfp4", MXFP4, "fp4xfp4"),
    ],
)
@pytest.mark.parametrize("capture,budget", [(None, 128), (64, 128), (256, 256)])
def test_initialize_selects_format_and_capture_budget(
    initialization, modules, monkeypatch, kind, expected, mma, capture, budget
):
    initialize, owner, vllm_config, config, calls = initialization
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp8xfp4")
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda **kwargs: False,
    )
    quant = (
        SimpleNamespace(
            get_name=lambda: "mxfp4", ignored_layers=[], packed_modules_mapping={}
        )
        if kind == "mxfp4"
        else quant_config(kind)
    )
    vllm_config.compilation_config.max_cudagraph_capture_size = capture
    initialize(owner, vllm_config, config, quant, "model.layers.2.mlp")
    assert len(calls) == 1 and calls[0][0] is vllm_config
    kwargs = calls[0][1]
    assert kwargs["weight_format"] == expected
    assert kwargs["mma_type"] == mma
    assert kwargs["max_num_tokens"] == budget
    assert (kwargs["activation"].name, kwargs["activation"].clamp) == ("swiglu", 7.0)
    assert kwargs["prefix"] == "model.layers.2.mlp.experts"
    assert kwargs["quant_config"] is quant and kwargs["config"] is config
    assert (
        kwargs["num_experts"],
        kwargs["num_local_experts"],
        kwargs["experts_start_idx"],
    ) == (8, 4, 4)
    assert kwargs["num_logical_experts"] == 8
    assert kwargs["top_k"] == 2
    assert (kwargs["hidden_size"], kwargs["intermediate_size"]) == (2048, 512)
    assert owner.mega_renormalize is True
    assert owner.experts.weight_format == expected


@pytest.mark.parametrize("kind", ["float", "int"])
def test_dsa_geometry_has_no_flash_clamp(initialization, kind):
    initialize, _, runtime, config, calls = initialization
    config.hidden_size = 6144
    config.moe_intermediate_size = 2048
    config.num_experts_per_tok = 8
    del config.swiglu_limit
    build = initialize.__globals__["build_mega_moe_experts"]
    build(
        runtime,
        config,
        quant_config(kind),
        "model.layers.78.mlp.experts",
        ep_size=8,
        num_experts=256,
        experts_start_idx=224,
        external_shared=True,
    )
    _, options = calls.pop()
    assert options["activation"].clamp is None
    assert options["external_shared"] is True
    assert options["num_local_experts"] == 32
    assert options["experts_start_idx"] == 224
    assert options["prefix"] == "model.layers.78.mlp.experts"


@pytest.mark.parametrize("tp,ep", [(1, 8), (2, 2), (4, 4), (16, 16)])
def test_initialize_accepts_tp_with_ep(initialization, tp, ep):
    initialize, owner, vllm_config, config, calls = initialization
    owner.tp_size, owner.ep_size = tp, ep
    owner.n_physical_experts = owner.n_logical_experts = 288
    owner.n_local_physical_experts = 288 // ep
    owner.physical_expert_start = 288 - owner.n_local_physical_experts
    initialize(owner, vllm_config, config, quant_config("int"), "model.layers.2.mlp")
    assert len(calls) == 1 and calls[0][0] is vllm_config
    kwargs = calls[0][1]
    assert kwargs["weight_format"] == MEGA_MOE_INT8_CHANNELWISE
    assert kwargs["num_experts"] == kwargs["num_logical_experts"] == 288
    assert kwargs["num_local_experts"] == 288 // ep
    assert kwargs["experts_start_idx"] == 288 - 288 // ep
    assert owner.experts.weight_format == MEGA_MOE_INT8_CHANNELWISE


def test_initialize_tp16_requires_ep(initialization):
    initialize, owner, vllm_config, config, calls = initialization
    owner.tp_size = owner.ep_size = 16
    vllm_config.parallel_config.enable_expert_parallel = False
    with pytest.raises(NotImplementedError, match="expert parallel"):
        initialize(
            owner, vllm_config, config, quant_config("int"), "model.layers.2.mlp"
        )
    assert not calls and not hasattr(owner, "experts")


@pytest.mark.parametrize(
    "target,attribute,value,error,match",
    [
        (
            "parallel",
            "enable_expert_parallel",
            False,
            NotImplementedError,
            "expert parallel",
        ),
        ("parallel", "enable_eplb", True, ValueError, "EPLB"),
        ("eplb", "num_redundant_experts", 1, ValueError, "redundant"),
        ("parallel", "enable_dbo", True, ValueError, "serial microbatches"),
        ("parallel", "ubatch_size", 2, ValueError, "serial microbatches"),
        ("config", "n_group", 2, ValueError, "one expert group"),
        ("config", "topk_group", 2, ValueError, "one expert group"),
        ("config", "scoring_func", "softmax", ValueError, "sigmoid"),
        ("config", "topk_method", "greedy", ValueError, "correction bias"),
        ("owner", "ep_size", 0, ValueError, "EP <= 64"),
        ("owner", "ep_size", 65, ValueError, "EP <= 64"),
        ("owner", "n_physical_experts", 7, ValueError, "evenly partitioned"),
        ("config", "num_experts_per_tok", 0, ValueError, "top-k"),
        ("config", "num_experts_per_tok", 17, ValueError, "top-k"),
    ],
)
def test_initialize_rejects_unsupported_runtime(
    initialization, target, attribute, value, error, match
):
    initialize, owner, vllm_config, config, calls = initialization
    targets = dict(
        owner=owner,
        config=config,
        parallel=vllm_config.parallel_config,
        eplb=vllm_config.parallel_config.eplb_config,
    )
    setattr(targets[target], attribute, value)
    with pytest.raises(error, match=match):
        initialize(owner, vllm_config, config, quant_config(), "model.layers.2.mlp")
    assert not calls and not hasattr(owner, "experts")


def test_initialize_rejects_non_linear_expert_placement(initialization):
    initialize, owner, vllm_config, config, calls = initialization
    vllm_config.parallel_config.expert_placement_strategy = "round_robin"
    with pytest.raises(ValueError, match="linear expert placement"):
        initialize(
            owner, vllm_config, config, quant_config("int"), "model.layers.2.mlp"
        )
    assert not calls and not hasattr(owner, "experts")


def test_initialize_accepts_linear_expert_placement(initialization):
    initialize, owner, vllm_config, config, calls = initialization
    vllm_config.parallel_config.expert_placement_strategy = "linear"
    initialize(owner, vllm_config, config, quant_config("int"), "model.layers.2.mlp")
    assert len(calls) == 1
    assert owner.experts.weight_format == MEGA_MOE_INT8_CHANNELWISE


@pytest.mark.parametrize(
    "count,top_k,allowed",
    [(8, 8, True), (32, 16, True), (8, 9, False), (32, 17, False)],
)
def test_initialize_top_k_limit(initialization, count, top_k, allowed):
    initialize, owner, vllm_config, config, calls = initialization
    owner.n_physical_experts = owner.n_logical_experts = count
    owner.n_local_physical_experts = count // owner.ep_size
    owner.physical_expert_start = 0
    config.num_experts_per_tok = top_k
    if not allowed:
        with pytest.raises(ValueError, match="top-k"):
            initialize(owner, vllm_config, config, quant_config(), "model.layers.2.mlp")
        assert not calls and not hasattr(owner, "experts")
    else:
        initialize(owner, vllm_config, config, quant_config(), "model.layers.2.mlp")
        assert owner.experts.top_k == top_k


@pytest.mark.parametrize(
    "kind,ep,allowed",
    [("int", 3, False), ("mxfp4", 3, False), ("mxfp4", 4, True), ("float", 3, True)],
)
def test_initialize_ep_by_weight_format(initialization, modules, kind, ep, allowed):
    initialize, owner, vllm_config, config, calls = initialization
    owner.ep_size = ep
    owner.n_physical_experts = owner.n_logical_experts = 12
    owner.n_local_physical_experts = 12 // ep
    owner.physical_expert_start = 0
    if kind == "mxfp4":
        modules(
            "vllm.model_executor.layers.quantization.utils.quant_utils",
            is_layer_skipped=lambda **kwargs: False,
        )
        quant = SimpleNamespace(
            get_name=lambda: "mxfp4", ignored_layers=[], packed_modules_mapping={}
        )
    else:
        quant = quant_config(kind)
    if allowed:
        initialize(owner, vllm_config, config, quant, "model.layers.2.mlp")
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="power-of-two EP"):
            initialize(owner, vllm_config, config, quant, "model.layers.2.mlp")
        assert not calls and not hasattr(owner, "experts")


@pytest.fixture
def public_experts(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp8xfp4")
    namespace = dict(
        MEGA_MOE_MXFP4=MXFP4,
        MEGA_MOE_FP8_CHANNELWISE=MEGA_MOE_FP8_CHANNELWISE,
        MEGA_MOE_INT8_CHANNELWISE=MEGA_MOE_INT8_CHANNELWISE,
        MEGA_MOE_FORMATS=MEGA_MOE_FORMATS,
        resolve_expert_dtype=resolve_expert_dtype,
        mma_type_for_expert_dtype=mma_type_for_expert_dtype,
        mega_moe_kernel_kwargs=mega_moe_kernel_kwargs,
        torch=SimpleNamespace(
            nn=SimpleNamespace(Module=SimpleNamespace(__init__=lambda self: None))
        ),
        EplbLayerState=SimpleNamespace,
        sail_envs=SimpleNamespace(
            VLLM_SAIL_INT8_MEGA_MOE_CHUNK_SIZE=0,
            VLLM_SAIL_INT8_MEGA_MOE_WORKSPACE_MIB=0,
        ),
    )
    constructor = function(BASE, "PPUDeepGemmMegaMoEExperts.__init__", namespace)
    registrations = []
    owner = SimpleNamespace(
        _register_weight=lambda *args: registrations.append(args),
        parameters=lambda: [],
        _check_runtime_supported=lambda: None,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            # Native GLM MXFP4 takes precedence over stale export metadata.
            hf_text_config=SimpleNamespace(expert_dtype="int8")
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        parallel_config=SimpleNamespace(enable_eplb=False),
    )
    kwargs = dict(
        num_experts=8,
        num_local_experts=4,
        experts_start_idx=4,
        top_k=2,
        hidden_size=2048,
        intermediate_size=512,
        activation=SimpleNamespace(name="swiglu", alpha=1, beta=0, clamp=7.0),
        prefix="model.layers.2.mlp.experts",
    )
    return constructor, owner, config, kwargs, registrations


@pytest.mark.parametrize(
    "dtype,expected_format,expected_mma",
    [("fp4", MXFP4, "fp8xfp4"), ("int8", MEGA_MOE_INT8_CHANNELWISE, "int8xint8")],
)
def test_mxfp4_without_override_resolves_checkpoint_dtype(
    public_experts, dtype, expected_format, expected_mma
):
    constructor, owner, config, kwargs, _ = public_experts
    config.model_config.hf_text_config.expert_dtype = dtype
    constructor(owner, config, weight_format=MXFP4, **kwargs)
    assert (owner.weight_format, owner.mma_type) == (expected_format, expected_mma)


@pytest.mark.parametrize(
    "dtype,mma,reason",
    [("fp8", None, "expert_dtype=fp4 or int8"), ("fp4", "fp8xfp8", "FP4 weight MMA")],
)
def test_mxfp4_rejects_incompatible_precision_before_registration(
    public_experts, dtype, mma, reason
):
    constructor, owner, config, kwargs, registrations = public_experts
    config.model_config.hf_text_config.expert_dtype = dtype
    with pytest.raises(ValueError, match=reason):
        constructor(owner, config, weight_format=MXFP4, mma_type=mma, **kwargs)
    assert not registrations
    assert not config.compilation_config.static_forward_context


@pytest.mark.parametrize(
    "weight_format,mma,expected",
    [
        (MXFP4, "fp4xfp4", "fp4xfp4"),
        (MEGA_MOE_FP8_CHANNELWISE, None, "fp8xfp8"),
        (MEGA_MOE_INT8_CHANNELWISE, None, "int8xint8"),
    ],
)
@pytest.mark.parametrize(
    "num_experts,num_local_experts", [(8, 4), (288, 144), (2048, 1024), (2050, 1025)]
)
def test_public_experts_honor_glm_mma_override(
    public_experts, weight_format, mma, expected, num_experts, num_local_experts
):
    constructor, owner, config, kwargs, registrations = public_experts
    kwargs.update(
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        experts_start_idx=num_local_experts,
        weight_format=weight_format,
        mma_type=mma,
    )
    if expected == "fp4xfp4" and num_experts > 2048:
        with pytest.raises(ValueError, match="2048 experts"):
            constructor(owner, config, **kwargs)
        return
    if expected != "fp4xfp4" and num_local_experts > (
        127 if expected == "bf16xfp4" else 128
    ):
        with pytest.raises(ValueError, match="local experts per EP rank"):
            constructor(owner, config, **kwargs)
        return
    constructor(owner, config, **kwargs)
    assert owner.mma_type == expected and owner.weight_format == weight_format
    assert owner._kernel_kwargs["activation_clamp"] == 7.0
    assert config.compilation_config.static_forward_context[owner.prefix] is owner
    assert registrations == [
        ("w13", (num_local_experts, 1024, 2048), None),
        ("w2", (num_local_experts, 2048, 512), None),
    ]


class Tokens:
    def __init__(self, values, *, column=True, dtype="bf16"):
        self.values = tuple(values)
        self.column = column
        self.shape = (len(self.values), 1) if column else (len(self.values),)
        self.dtype = dtype

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, axis = index
            assert axis is None
            return Tokens(self.values[rows], dtype=self.dtype)
        return Tokens(self.values[index], column=self.column, dtype=self.dtype)

    def flatten(self):
        return Tokens(self.values, column=False, dtype=self.dtype)

    def __invert__(self):
        return Tokens(
            (not value for value in self.values), column=self.column, dtype=self.dtype
        )


@pytest.mark.parametrize(
    "tp,already_sp,tokens",
    [
        (2, False, 5),
        (2, False, 0),
        (2, True, 3),
        (2, True, 0),
        (1, False, 5),
        (1, False, 0),
    ],
)
@pytest.mark.parametrize("padding_mode", ["absent_context", "no_padding", "padding"])
def test_forward_preserves_router_and_participates_with_empty_tokens(
    tp, already_sp, tokens, padding_mode
):
    hidden = Tokens(range(tokens))
    mask_tokens = tokens * tp - 1 if already_sp and tp > 1 and tokens else tokens
    padding = Tokens([value % 2 == 0 for value in range(mask_tokens)], column=False)
    original = SimpleNamespace(
        is_padding=padding if padding_mode == "padding" else None,
        marker=object(),
    )
    current = [original]
    chunks, gathers, routed = [], [], []
    owner = SimpleNamespace(
        tp_size=tp,
        dp_size=2,
        experts=SimpleNamespace(shared_experts_use_tp=False, shared_experts=None),
    )

    def chunk(value):
        chunks.append(value)
        size = (len(value.values) + tp - 1) // tp
        padded = value.values + (0,) * (size * tp - len(value.values))
        return Tokens(padded[size : 2 * size], column=value.column, dtype=value.dtype)

    @contextmanager
    def override(context):
        current[0] = context
        try:
            yield
        finally:
            current[0] = original

    shard = tp > 1 and not already_sp
    local_tokens = (tokens + tp - 1) // tp if shard else tokens
    local_output = Tokens(range(100, 100 + local_tokens))

    def upstream(actual_owner, states, *, already_sequence_parallel):
        routed.append((actual_owner, states, already_sequence_parallel, current[0]))
        return local_output

    def gather(output, dim):
        gathers.append((output, dim))
        return Tokens(range(100, 100 + ((tokens + tp - 1) // tp) * tp))

    forward = function(
        SOURCE,
        "forward_mega_moe",
        dict(
            nullcontext=nullcontext,
            copy=copy,
            sequence_parallel_chunk=chunk,
            is_forward_context_available=lambda: padding_mode != "absent_context",
            get_forward_context=lambda: current[0],
            override_forward_context=override,
            tensor_model_parallel_all_gather=gather,
        ),
    )
    result = forward(owner, hidden, already_sp, upstream)
    assert len(routed) == 1 and routed[0][0] is owner and routed[0][2] is True
    assert current[0] is original and original.is_padding is (
        padding if padding_mode == "padding" else None
    )
    if shard:
        assert chunks[0] is hidden
        assert routed[0][1].values == ((3, 4, 0) if tokens else ())
        assert gathers == [(local_output, 0)]
        assert result.values == tuple(range(100, 100 + tokens))
    else:
        assert not gathers
        assert routed[0][1] is hidden
        assert result is local_output
    if tp > 1 and padding_mode == "padding":
        assert len(chunks) == int(shard) + 1
        assert chunks[-1].values == tuple(not value for value in padding.values)
        context = routed[0][3]
        assert context is not original and context.marker is original.marker
        assert context.is_padding.values == ((False, True, True) if tokens else ())
    else:
        assert len(chunks) == int(shard) and routed[0][3] is original


@pytest.fixture
def shared_forward_case():
    def create(tp, already_sp, tokens, padding_mode, shared_mode="tp"):
        rank = tp - 1
        shard = tp > 1 and not already_sp
        full_tokens = tokens * tp if tp > 1 and already_sp else tokens
        mask_tokens = (
            full_tokens - 1 if tp > 1 and already_sp and full_tokens else full_tokens
        )
        padding = Tokens([i % 2 == 0 for i in range(mask_tokens)], column=False)
        original = SimpleNamespace(
            is_padding=padding if padding_mode == "padding" else None,
            marker=object(),
        )
        current = [original]
        case = SimpleNamespace(
            events=[],
            original=original,
            current=current,
            padding=padding,
            failure=None,
            rank=rank,
        )

        def record(kind, *args):
            case.events.append((kind, *args))
            if case.failure == kind:
                raise RuntimeError(f"failed {kind}")

        class RoutedTokens(Tokens):
            def __iadd__(self, other):
                assert self.dtype == other.dtype == "bf16"
                assert self.shape == other.shape
                assert current[0] is original
                record("add", self, other, self.values, other.values)
                self.values = tuple(
                    a + b for a, b in zip(self.values, other.values, strict=True)
                )
                return self

        def chunk(value):
            record("chunk", value)
            size = (value.shape[0] + tp - 1) // tp
            padded = value.values + (0,) * (size * tp - value.shape[0])
            return Tokens(
                padded[rank * size : (rank + 1) * size],
                column=value.column,
                dtype=value.dtype,
            )

        def shared(states):
            record("shared", states, current[0])
            case.shared_output = Tokens(2 * value + 7 for value in states.values)
            return case.shared_output

        owner = SimpleNamespace(
            tp_size=tp,
            dp_size=2,
            experts=SimpleNamespace(
                shared_experts_use_tp=shared_mode != "tp_disabled",
                shared_experts=None if shared_mode == "no_shared" else shared,
            ),
        )
        case.owner = owner

        @contextmanager
        def override(context):
            assert current[0] is original
            current[0] = context
            record("enter", context)
            try:
                yield
            finally:
                current[0] = original
                record("exit", original)

        def upstream(actual_owner, states, *, already_sequence_parallel):
            record(
                "routed", actual_owner, states, already_sequence_parallel, current[0]
            )
            case.routed_output = RoutedTokens(
                100 + 3 * value for value in states.values
            )
            return case.routed_output

        def gather(value, dim):
            assert dim == 0
            if value is case.hidden:
                assert tp > 1 and already_sp
                record("gather_input", value, dim)
                case.gathered_input = Tokens(case.logical)
                return case.gathered_input
            assert shard and value is case.routed_output
            assert current[0] is original
            record("gather_output", value, dim, value.values)
            # Model remote ranks independently, but keep the actual local output.
            values = [
                100 + 3 * item + (2 * item + 7 if shared_mode == "tp" else 0)
                for item in case.logical
            ]
            size = (full_tokens + tp - 1) // tp
            values.extend([100] * (size * tp - full_tokens))
            values[rank * size : (rank + 1) * size] = value.values
            return Tokens(values, dtype=value.dtype)

        forward = function(
            SOURCE,
            "forward_mega_moe",
            dict(
                nullcontext=nullcontext,
                copy=copy,
                sequence_parallel_chunk=chunk,
                is_forward_context_available=lambda: padding_mode != "absent_context",
                get_forward_context=lambda: current[0],
                override_forward_context=override,
                tensor_model_parallel_all_gather=gather,
            ),
        )

        def run(offset=0, failure=None):
            case.events = []
            case.failure = failure
            case.logical = tuple(range(offset + 10, offset + 10 + full_tokens))
            values = (
                case.logical[rank * tokens : (rank + 1) * tokens]
                if tp > 1 and already_sp
                else case.logical
            )
            case.hidden = Tokens(values)
            return forward(owner, case.hidden, already_sp, upstream)

        case.run = run
        return case

    return create


@pytest.mark.parametrize("tp", [1, 2, 8])
@pytest.mark.parametrize("already_sp", [False, True])
@pytest.mark.parametrize("tokens", [0, 1, 5])
@pytest.mark.parametrize("padding_mode", ["absent_context", "no_padding", "padding"])
@pytest.mark.parametrize("shared_mode", ["tp", "no_shared", "tp_disabled"])
def test_forward_shared_tp_order_and_stateless_repeated_calls(
    shared_forward_case, tp, already_sp, tokens, padding_mode, shared_mode
):
    case = shared_forward_case(tp, already_sp, tokens, padding_mode, shared_mode)
    active = shared_mode == "tp"
    shard = tp > 1 and not already_sp
    has_mask = tp > 1 and padding_mode == "padding"
    owner_state = vars(case.owner).copy()
    experts_state = vars(case.owner.experts).copy()
    previous_inputs, previous_outputs = [], []
    for offset in (0, 1000):
        result = case.run(offset)
        kinds = [event[0] for event in case.events]
        expected = ["gather_input"] if active and tp > 1 and already_sp else []
        if active:
            expected += ["shared"] + (["chunk"] if tp > 1 else [])
        expected += ["chunk"] * (int(shard) + int(has_mask))
        expected += ["enter", "routed", "exit"] if has_mask else ["routed"]
        expected += (["add"] if active else []) + (["gather_output"] if shard else [])
        assert kinds == expected
        assert case.current[0] is case.original
        assert case.original.is_padding is (
            case.padding if padding_mode == "padding" else None
        )
        assert vars(case.owner) == owner_state
        assert vars(case.owner.experts) == experts_state

        size = (len(case.logical) + tp - 1) // tp
        padded = case.logical + (0,) * (size * tp - len(case.logical))
        local = padded[case.rank * size : (case.rank + 1) * size]
        routed = next(event for event in case.events if event[0] == "routed")
        assert routed[1] is case.owner and routed[3] is True
        assert routed[2].values == local
        if shard:
            assert routed[2] is not case.hidden
        else:
            assert routed[2] is case.hidden
            assert result is case.routed_output
        if has_mask:
            context = routed[4]
            assert (
                context is not case.original and context.marker is case.original.marker
            )
            valid = tuple(not value for value in case.padding.values)
            mask_size = (len(valid) + tp - 1) // tp
            valid += (False,) * (mask_size * tp - len(valid))
            assert context.is_padding.values == tuple(
                not value
                for value in valid[case.rank * mask_size : (case.rank + 1) * mask_size]
            )
        else:
            assert routed[4] is case.original

        expected_local = tuple(100 + 3 * value for value in local)
        if active:
            shared_event = next(event for event in case.events if event[0] == "shared")
            shared_input = shared_event[1]
            assert shared_input.values == case.logical
            assert shared_input is (
                case.gathered_input if tp > 1 and already_sp else case.hidden
            )
            assert shared_event[2] is case.original
            assert all(shared_input is not previous for previous in previous_inputs)
            previous_inputs.append(shared_input)
            full_shared = tuple(2 * value + 7 for value in case.logical)
            assert case.shared_output.values == full_shared
            padded_shared = full_shared + (0,) * (size * tp - len(full_shared))
            local_shared = padded_shared[case.rank * size : (case.rank + 1) * size]
            add = next(event for event in case.events if event[0] == "add")
            assert add[1] is case.routed_output
            assert add[3] == expected_local and add[4] == local_shared
            assert add[2].dtype == "bf16"
            expected_local = tuple(
                a + b for a, b in zip(expected_local, local_shared, strict=True)
            )
        assert case.routed_output.values == expected_local
        assert all(result is not previous for previous in previous_outputs)
        previous_outputs.append(result)
        expected_values = (
            tuple(
                107 + 5 * value if active else 100 + 3 * value for value in case.logical
            )
            if shard
            else expected_local
        )
        assert result.values == expected_values and result.dtype == "bf16"
        assert result.shape[0] == (tokens if shard else size)
        assert case.hidden.values == (case.logical if shard or tp == 1 else local)
        if shard:
            assert case.events[-1][1] is case.routed_output
            assert case.events[-1][3] == expected_local


@pytest.mark.parametrize(
    "tp,already_sp,failure",
    [
        (tp, already_sp, failure)
        for tp in (1, 2, 8)
        for already_sp in (False, True)
        for failure in ("shared", "routed", "add")
    ]
    + [(tp, True, "gather_input") for tp in (2, 8)]
    + [(tp, False, "gather_output") for tp in (2, 8)],
)
@pytest.mark.parametrize("padding_mode", ["absent_context", "no_padding", "padding"])
def test_forward_shared_tp_failures_restore_context_and_allow_retry(
    shared_forward_case, tp, already_sp, failure, padding_mode
):
    case = shared_forward_case(tp, already_sp, 5, padding_mode)
    owner_state = vars(case.owner).copy()
    experts_state = vars(case.owner.experts).copy()
    with pytest.raises(RuntimeError, match=f"failed {failure}"):
        case.run(failure=failure)
    assert case.current[0] is case.original
    assert case.original.is_padding is (
        case.padding if padding_mode == "padding" else None
    )
    kinds = [event[0] for event in case.events]
    if failure in ("shared", "gather_input"):
        assert "routed" not in kinds and "enter" not in kinds
    elif tp > 1 and padding_mode == "padding":
        assert kinds.count("enter") == kinds.count("exit") == 1
        assert kinds.index("enter") < kinds.index("routed") < kinds.index("exit")
        if failure != "routed":
            assert kinds.index("exit") < kinds.index(failure)
    if failure == "routed":
        assert "add" not in kinds and "gather_output" not in kinds
    result = case.run(offset=2000)
    assert case.current[0] is case.original and result.dtype == "bf16"
    assert [event[0] for event in case.events].count("shared") == 1
    assert vars(case.owner) == owner_state and vars(case.owner.experts) == experts_state


@pytest.fixture
def adapter(modules):
    state = SimpleNamespace(capturing=False, preprocessed=False)
    shared_calls = []

    class SharedMLP:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.params = {
                f"{projection}.{suffix}": SimpleNamespace(
                    weight_loader=lambda *args: shared_calls.append(args)
                )
                for projection in ("gate_up_proj", "down_proj")
                for suffix in ("weight", "weight_scale")
            }

        def named_parameters(self):
            return self.params.items()

    modules("vllm.models.glm5next.common.model", Glm5NextMLP=SharedMLP)

    class NativeBase:
        weight_loader = function(BASE, "PPUDeepGemmMegaMoEExperts.weight_loader", {})

        def __init__(self, vllm_config, **kwargs):
            vars(self).update(kwargs)
            self.events = []
            self.w13_weight = SimpleNamespace(is_meta=False)
            self.buffer = object()
            self.output = object()

        def _map_global_expert_id(self, expert_id):
            local_id = expert_id - self.experts_start_idx
            return [local_id] if 0 <= local_id < self.num_local_experts else []

        def _load_weight(self, dst, src, shard, is_scale):
            self.events.append(("load", dst, src, shard, is_scale))

        def process_weights_after_loading(self):
            self.events.append("prepare")

        def _synchronize_first_launch(self):
            self.events.append("synchronize")

        def get_symm_buffer(self):
            self.events.append("allocate")
            return self.buffer

        def forward(self, hidden_states, topk_weights, topk_ids, **kwargs):
            self.events.append(
                ("forward", hidden_states, topk_weights, topk_ids, kwargs)
            )
            return self.output

    namespace = dict(
        PPUDeepGemmMegaMoEExperts=NativeBase,
        MEGA_MOE_INT8_CHANNELWISE=MEGA_MOE_INT8_CHANNELWISE,
        torch=SimpleNamespace(
            no_grad=lambda: lambda body: body,
            bfloat16="bf16",
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: state.capturing),
        ),
        is_weights_pre_processed=lambda: state.preprocessed,
        default_weight_loader=lambda *args: shared_calls.append(args),
    )
    cls = function(SOURCE, "PPUGlmMegaMoEExperts", namespace)

    def create(
        shared=0,
        load_format="safetensors",
        *,
        weight_format=MEGA_MOE_INT8_CHANNELWISE,
        global_sp=False,
        hidden_size=2048,
        intermediate_size=512,
    ):
        quant = (
            SimpleNamespace(get_name=lambda: "mxfp4")
            if weight_format == MXFP4
            else quant_config(
                "int" if weight_format == MEGA_MOE_INT8_CHANNELWISE else "float"
            )
        )
        config = SimpleNamespace(
            n_shared_experts=shared,
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            hidden_act="silu",
            swiglu_limit=7.0,
        )
        return cls(
            SimpleNamespace(
                load_config=SimpleNamespace(load_format=load_format),
                parallel_config=SimpleNamespace(use_sequence_parallel_moe=global_sp),
            ),
            config=config,
            quant_config=quant,
            weight_format=weight_format,
            num_local_experts=2,
            experts_start_idx=2,
            prefix="model.layers.45.mlp.experts",
        ), quant

    return create, state, shared_calls


@pytest.mark.parametrize(
    "weight_format", [MEGA_MOE_INT8_CHANNELWISE, MEGA_MOE_FP8_CHANNELWISE, MXFP4]
)
@pytest.mark.parametrize("global_sp", [False, True])
@pytest.mark.parametrize("shared", [0, 2])
def test_constructor_shared_tp_is_exclusive_to_int8_without_global_sp(
    adapter, weight_format, global_sp, shared
):
    create, _, calls = adapter
    experts, quant = create(
        shared=shared, weight_format=weight_format, global_sp=global_sp
    )
    use_tp = weight_format == MEGA_MOE_INT8_CHANNELWISE and not global_sp
    assert experts.weight_format == weight_format
    assert experts.shared_experts_use_tp is use_tp
    assert experts.num_local_experts == 2 and experts.experts_start_idx == 2
    assert experts.weight_block_size is None and experts.ready is False
    assert (
        experts.pool is None
        and not experts._loaded_shared
        and not experts._loaded_shards
    )
    assert experts._require_complete is True
    assert not calls and not experts.events
    if not shared:
        assert experts.shared_experts is None and not experts._expected_shared
        return
    assert experts.shared_experts.options == dict(
        hidden_size=2048,
        intermediate_size=1024,
        hidden_act="silu",
        quant_config=quant,
        is_sequence_parallel=not use_tp,
        reduce_results=use_tp,
        prefix="model.layers.45.mlp.shared_experts",
        swiglu_limit=7.0,
    )
    assert experts._expected_shared == {
        (f"{projection}.{suffix}", shard)
        for projection, shards in (("gate_up_proj", (0, 1)), ("down_proj", (None,)))
        for suffix in ("weight", "weight_scale")
        for shard in shards
    }


class CheckpointTensor:
    """Small tensor views for executing native loader slicing and shape checks."""

    def __init__(self, shape, values=None, *, storage=None, indices=None):
        self.shape = tuple(shape)
        self.storage = (
            (list(values) if values is not None else [0] * prod(shape))
            if storage is None
            else storage
        )
        self.indices = tuple(range(prod(shape))) if indices is None else tuple(indices)
        assert len(self.indices) == prod(shape)

    @property
    def values(self):
        return tuple(self.storage[index] for index in self.indices)

    def narrow(self, dim, start, size):
        assert 0 <= dim < len(self.shape)
        assert 0 <= start <= start + size <= self.shape[dim]
        stride = prod(self.shape[dim + 1 :])
        indices = (
            index
            for position, index in enumerate(self.indices)
            if start <= position // stride % self.shape[dim] < start + size
        )
        shape = list(self.shape)
        shape[dim] = size
        return CheckpointTensor(shape, storage=self.storage, indices=indices)

    def copy_(self, source):
        assert self.shape == source.shape
        for index, value in zip(self.indices, source.values, strict=True):
            self.storage[index] = value


@pytest.mark.upstream_source
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 0), (2, 1), (8, 0), (8, 7)])
@pytest.mark.parametrize(
    "weight_format", [MEGA_MOE_INT8_CHANNELWISE, MEGA_MOE_FP8_CHANNELWISE, MXFP4]
)
@pytest.mark.parametrize("global_sp", [False, True])
def test_shared_native_mlp_tp_loader_and_single_reduction_contract(
    adapter, modules, upstream_source_root, tp, rank, weight_format, global_sp
):
    """AST-only loader/collective policy checks, not SDK or quantized numerics."""
    linear = upstream_source_root / "vllm/model_executor/layers/linear.py"
    reductions = []

    class Module:
        def __init__(self):
            pass

        def named_parameters(self):
            for projection in ("gate_up_proj", "down_proj"):
                for name, param in getattr(self, projection).named_parameters():
                    yield f"{projection}.{name}", param

    class StackedLinear:
        validate_shard_id = function(
            linear, "StackedColumnParallelLinear.validate_shard_id", {}
        )

        def named_parameters(self):
            return self.params.items()

    native_merged = function(
        linear,
        "MergedColumnParallelLinear",
        dict(
            StackedColumnParallelLinear=StackedLinear,
            BlockQuantScaleParameter=type("BlockQuantScaleParameter", (), {}),
            copy_weight_=lambda dst, src: dst.copy_(src),
        ),
    )

    class MergedLinear(native_merged):
        def __init__(self, input_size, output_sizes, **kwargs):
            self.options = kwargs
            self.tp_size = 1 if kwargs["disable_tp"] else tp
            self.tp_rank = 0 if kwargs["disable_tp"] else rank
            self.output_sizes = output_sizes
            self.shard_ids = (0, 1)
            self.loaded_shard_ids = {}
            self.padding_size = 0
            rows = sum(output_sizes) // self.tp_size
            self.params = {
                "weight": SimpleNamespace(
                    data=CheckpointTensor((rows, input_size)),
                    output_dim=0,
                    weight_loader=self.weight_loader,
                ),
                "weight_scale": SimpleNamespace(
                    data=CheckpointTensor((rows,)),
                    output_dim=0,
                    weight_loader=self.weight_loader,
                ),
            }

        def __call__(self, x):
            return x, None

    class RowLinear:
        weight_loader = function(
            linear,
            "RowParallelLinear.weight_loader",
            dict(copy_weight_=lambda dst, src: dst.copy_(src)),
        )
        __call__ = function(
            linear,
            "RowParallelLinear.forward",
            dict(
                partial=partial,
                apply_flattened=lambda apply, x: apply(x),
                tensor_model_parallel_all_reduce=lambda output: (
                    reductions.append(output) or output
                ),
            ),
        )

        def __init__(self, input_size, output_size, **kwargs):
            self.options = kwargs
            self.tp_size = 1 if kwargs["disable_tp"] else tp
            self.tp_rank = 0 if kwargs["disable_tp"] else rank
            self.input_is_parallel = True
            self.reduce_results = kwargs["reduce_results"]
            self.skip_bias_add = True
            self.bias = None
            self.return_bias = True
            self.quant_method = SimpleNamespace(apply=lambda layer, x, bias: x)
            self.params = {
                "weight": SimpleNamespace(
                    data=CheckpointTensor((output_size, input_size // self.tp_size)),
                    input_dim=1,
                    weight_loader=self.weight_loader,
                ),
                "weight_scale": SimpleNamespace(
                    data=CheckpointTensor((output_size,)),
                    weight_loader=self.weight_loader,
                ),
            }

        def named_parameters(self):
            return self.params.items()

    native_mlp = function(
        upstream_source_root / "vllm/models/glm5next/common/model.py",
        "Glm5NextMLP",
        dict(
            nn=SimpleNamespace(Module=Module),
            MergedColumnParallelLinear=MergedLinear,
            RowParallelLinear=RowLinear,
            SiluAndMulWithClamp=lambda **kwargs: lambda x: x,
        ),
    )
    modules("vllm.models.glm5next.common.model", Glm5NextMLP=native_mlp)
    create, _, fallback_calls = adapter
    experts, quant = create(
        shared=1,
        weight_format=weight_format,
        global_sp=global_sp,
        hidden_size=3,
        intermediate_size=16,
    )
    shared = experts.shared_experts
    use_tp = weight_format == MEGA_MOE_INT8_CHANNELWISE and not global_sp
    effective_tp, effective_rank = (tp, rank) if use_tp else (1, 0)
    width = 16 // effective_tp
    for projection in (shared.gate_up_proj, shared.down_proj):
        assert (projection.tp_size, projection.tp_rank) == (
            effective_tp,
            effective_rank,
        )
        assert projection.options["disable_tp"] is (not use_tp)
        assert projection.options["quant_config"] is quant
    assert shared.down_proj.reduce_results is use_tp
    assert not fallback_calls

    params = dict(shared.named_parameters())
    checkpoints = {}
    for projection_index, projection in enumerate(
        ("gate_proj", "up_proj", "down_proj")
    ):
        for suffix in ("weight", "weight_scale"):
            shape = (
                ((3, 16) if projection == "down_proj" else (16, 3))
                if suffix == "weight"
                else ((3,) if projection == "down_proj" else (16,))
            )
            source = CheckpointTensor(
                shape,
                range(
                    1000 * (projection_index + 1),
                    1000 * (projection_index + 1) + prod(shape),
                ),
            )
            checkpoints[projection, suffix] = source
            before = source.values
            result = experts.load_shared_expert_weight(
                f"model.layers.45.mlp.shared_experts.{projection}.{suffix}", source
            )
            target = "down_proj" if projection == "down_proj" else "gate_up_proj"
            assert (
                result
                == f"model.layers.45.mlp.experts.shared_experts.{target}.{suffix}"
            )
            assert source.values == before
            assert params[f"{target}.{suffix}"].weight_loader.__self__ is getattr(
                shared, target
            )

    for suffix in ("weight", "weight_scale"):
        gate = checkpoints["gate_proj", suffix].narrow(0, effective_rank * width, width)
        up = checkpoints["up_proj", suffix].narrow(0, effective_rank * width, width)
        assert params[f"gate_up_proj.{suffix}"].data.values == gate.values + up.values
        down = checkpoints["down_proj", suffix]
        if suffix == "weight":
            down = down.narrow(1, effective_rank * width, width)
        assert params[f"down_proj.{suffix}"].data.values == down.values
    assert experts._loaded_shared == experts._expected_shared
    assert shared.gate_up_proj.loaded_shard_ids == {
        "weight": {0, 1},
        "weight_scale": {0, 1},
    }
    hidden = Tokens(range(5))
    assert shared.forward(hidden) is hidden
    assert reductions == ([hidden] if use_tp and tp > 1 else [])
    assert not fallback_calls


def load_routed(experts, *, scales=(False, True)):
    for expert in (2, 3):
        for shard in ("w1", "w2", "w3"):
            bank = "w2" if shard == "w2" else "w13"
            for scale in scales:
                name = f"{bank}_weight" + ("_scale" if scale else "")
                experts.weight_loader(
                    SimpleNamespace(data=[object(), object()]),
                    object(),
                    name,
                    shard,
                    expert,
                )


def test_adapter_counts_only_successful_native_local_shards(adapter):
    create, _, _ = adapter
    experts, _ = create()
    param, source = SimpleNamespace(data=[object(), object()]), object()
    assert experts.weight_loader.supports_moe_loading is True
    assert experts.weight_loader(param, source, "w13_weight", "w1", 2, True) is True
    assert (
        experts.weight_loader(param, source, "w13_weight_scale", "w3", 3, True) is True
    )
    assert experts._loaded_shards == {(0, "w1", False), (1, "w3", True)}
    assert experts.events == [
        ("load", param.data[0], source, "w1", False),
        ("load", param.data[1], source, "w3", True),
    ]
    for name, shard, expert in [
        ("w13_weight", "w1", 1),
        ("w13_weight", "w1", 4),
        ("w2_weight", "w1", 2),
    ]:
        assert experts.weight_loader(param, source, name, shard, expert, True) is False
    assert len(experts.events) == 2 and len(experts._loaded_shards) == 2
    assert experts.weight_loader(param, source, "w13_weight", "w1", 2) is None
    assert len(experts._loaded_shards) == 2
    with pytest.raises(ValueError, match="Unsupported expert shard"):
        experts.weight_loader(param, source, "w13_weight", "invalid", 2, True)


def test_adapter_does_not_count_a_failed_native_load(adapter, monkeypatch):
    create, _, _ = adapter
    experts, _ = create()

    def fail(*args):
        raise ValueError("invalid checkpoint tensor")

    monkeypatch.setattr(experts, "_load_weight", fail)
    with pytest.raises(ValueError, match="invalid checkpoint tensor"):
        experts.weight_loader(
            SimpleNamespace(data=[object(), object()]), object(), "w13_weight", "w1", 2
        )
    assert not experts._loaded_shards


@pytest.mark.parametrize("first_scale", [False, True])
def test_adapter_requires_all_weights_and_scales_then_prepares_once(
    adapter, first_scale
):
    create, _, _ = adapter
    experts, _ = create()
    load_routed(experts, scales=(first_scale,))
    with pytest.raises(ValueError, match="incomplete MegaMoE expert shards"):
        experts.process_weights_after_loading()
    assert not experts.ready and "prepare" not in experts.events
    load_routed(experts, scales=(not first_scale,))
    experts.process_weights_after_loading()
    experts.process_weights_after_loading()
    assert experts.ready and experts.events.count("prepare") == 1
    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        experts.weight_loader(SimpleNamespace(data=[]), object(), "w13_weight", "w1", 2)
    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        experts.load_shared_expert_weight("invalid", object())


@pytest.mark.parametrize("mode", ["meta", "dummy", "preprocessed"])
def test_adapter_postprocess_bypasses_only_native_load_exceptions(adapter, mode):
    create, state, _ = adapter
    experts, _ = create(load_format="dummy" if mode == "dummy" else "safetensors")
    experts.w13_weight.is_meta = mode == "meta"
    state.preprocessed = mode == "preprocessed"
    experts.process_weights_after_loading()
    assert experts.ready is (mode != "meta")
    assert experts.events == ([] if mode == "meta" else ["prepare"])


@pytest.mark.parametrize(
    "parent", ["model.layers.45.mlp", "model.layers.45.mtp_block.mlp"]
)
@pytest.mark.parametrize(
    "weight_format", [MEGA_MOE_INT8_CHANNELWISE, MEGA_MOE_FP8_CHANNELWISE, MXFP4]
)
@pytest.mark.parametrize("global_sp", [False, True])
def test_shared_experts_keep_quantization_prefix_and_native_loaders(
    adapter, parent, weight_format, global_sp
):
    create, _, calls = adapter
    experts, quant = create(shared=2, weight_format=weight_format, global_sp=global_sp)
    shared = experts.shared_experts
    use_tp = weight_format == MEGA_MOE_INT8_CHANNELWISE and not global_sp
    assert shared.options == dict(
        hidden_size=2048,
        intermediate_size=1024,
        hidden_act="silu",
        quant_config=quant,
        is_sequence_parallel=not use_tp,
        reduce_results=use_tp,
        prefix="model.layers.45.mlp.shared_experts",
        swiglu_limit=7.0,
    )
    params = {
        f"{parent}.experts.shared_experts.{name}": param
        for name, param in shared.named_parameters()
    }
    load_routed(experts)
    for projection, shard in (("gate_proj", 0), ("up_proj", 1), ("down_proj", None)):
        target = "down_proj" if shard is None else "gate_up_proj"
        for suffix in ("weight", "weight_scale"):
            source = object()
            result = experts.load_shared_expert_weight(
                f"{parent}.shared_experts.{projection}.{suffix}", source
            )
            assert result == f"{parent}.experts.shared_experts.{target}.{suffix}"
            expected_call = (params[result], source) + (
                () if shard is None else (shard,)
            )
            assert calls[-1] == expected_call
    assert experts._loaded_shared == experts._expected_shared
    assert len(calls) == 6
    experts.process_weights_after_loading()
    assert experts.ready and experts.events.count("prepare") == 1


def test_shared_missing_up_scale_blocks_preparation(adapter):
    create, _, _ = adapter
    experts, _ = create(shared=1)
    load_routed(experts)
    for projection in ("gate_proj", "up_proj", "down_proj"):
        for suffix in ("weight", "weight_scale"):
            if (projection, suffix) != ("up_proj", "weight_scale"):
                experts.load_shared_expert_weight(
                    f"model.layers.45.mlp.shared_experts.{projection}.{suffix}",
                    object(),
                )
    with pytest.raises(
        ValueError,
        match=r"incomplete shared-expert shards.*gate_up_proj\.weight_scale.*1",
    ):
        experts.process_weights_after_loading()
    assert not experts.ready and "prepare" not in experts.events
    experts.load_shared_expert_weight(
        "model.layers.45.mlp.shared_experts.up_proj.weight_scale", object()
    )
    experts.process_weights_after_loading()
    assert experts.ready


@pytest.mark.parametrize(
    "name",
    ["model.layers.45.mlp.weight", "model.layers.45.mlp.shared_experts.other.weight"],
)
def test_shared_loader_rejects_unexpected_names(adapter, name):
    create, _, calls = adapter
    experts, _ = create(shared=1)
    with pytest.raises(ValueError, match="Unexpected shared-expert"):
        experts.load_shared_expert_weight(name, object())
    assert not calls and not experts._loaded_shared


def test_adapter_disallows_capture_allocation_but_retains_warmed_pool(adapter):
    create, state, _ = adapter
    experts, _ = create()
    state.capturing = True
    with pytest.raises(RuntimeError, match="Warm up.*before CUDA graph capture"):
        experts.get_symm_buffer()
    assert experts.pool is None and not experts.events
    state.capturing = False
    pool = experts.get_symm_buffer()
    state.capturing = True
    assert experts.get_symm_buffer() is pool is experts.buffer
    assert experts.pool is pool and experts.events == ["synchronize", "allocate"]


@pytest.mark.parametrize(
    "weight_format", [MEGA_MOE_INT8_CHANNELWISE, MEGA_MOE_FP8_CHANNELWISE, MXFP4]
)
@pytest.mark.parametrize("global_sp", [False, True])
@pytest.mark.parametrize("shared", [0, 1])
def test_adapter_forward_checks_ready_dtype_and_delegates_shared_experts(
    adapter, weight_format, global_sp, shared
):
    create, _, _ = adapter
    experts, _ = create(
        shared=shared,
        load_format="dummy",
        weight_format=weight_format,
        global_sp=global_sp,
    )
    hidden, weights, ids = Tokens(range(3)), object(), object()
    with pytest.raises(RuntimeError, match="prepared before inference"):
        experts.forward(hidden, weights, ids)
    assert not experts.events
    experts.process_weights_after_loading()
    with pytest.raises(ValueError, match="BF16 hidden states"):
        experts.forward(Tokens(range(3), dtype="fp32"), weights, ids)
    assert experts.events == ["prepare"]
    assert experts.forward(hidden, weights, ids) is experts.output
    assert experts.events == [
        "prepare",
        "synchronize",
        "allocate",
        (
            "forward",
            hidden,
            weights,
            ids,
            {
                "shared_experts": (
                    None
                    if weight_format == MEGA_MOE_INT8_CHANNELWISE and not global_sp
                    else experts.shared_experts
                )
            },
        ),
    ]


@pytest.mark.parametrize("ppu,use_mega", [(True, True), (True, False), (False, True)])
def test_installed_patch_retains_original_router(modules, ppu, use_mega):
    calls = []
    output = object()

    class MoE:
        def _init_mega_moe_experts(self, *args):
            calls.append(("initialize", self, args))
            return output

        def forward(self, hidden_states, already_sequence_parallel=False):
            calls.append(("router", self, hidden_states, already_sequence_parallel))
            return output

    modules("torch")
    modules("vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: ppu))
    modules("vllm.logger", init_logger=lambda name: SimpleNamespace())
    modules(
        "vllm.models.glm5next.nvidia.ops.kpool_compress", fwht128_quant_fp8=lambda q: q
    )
    modules("vllm.models.glm5next.common.model", Glm5NextMoE=MoE)

    def initialize(*args):
        calls.append(("ppu_initialize", args))
        return output

    modules(
        "vllm_sail.models.glm_mega_moe",
        forward_mega_moe=function(
            SOURCE, "forward_mega_moe", {"nullcontext": nullcontext}
        ),
        initialize_mega_moe=initialize,
    )
    load_patch(PATCH)
    owner = MoE()
    owner.tp_size, owner.use_mega_moe = 1, use_mega
    owner.experts = SimpleNamespace(shared_experts_use_tp=False, shared_experts=None)
    hidden = Tokens(range(3))
    assert owner.forward(hidden) is output
    assert calls == [("router", owner, hidden, ppu and use_mega)]
    calls.clear()
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=True)
    )
    config, quant, prefix = object(), object(), "model.layers.45.mlp"
    args = (vllm_config, config, quant, prefix)
    assert owner._init_mega_moe_experts(*args) is output
    assert calls == (
        [("ppu_initialize", (owner, *args))] if ppu else [("initialize", owner, args)]
    )
    if ppu and use_mega:
        calls.clear()
        vllm_config.parallel_config.enable_expert_parallel = False
        with pytest.raises(NotImplementedError, match="requires expert parallel"):
            owner._init_mega_moe_experts(*args)
        assert not calls


@pytest.mark.parametrize("tp", [2, 4, 16])
@pytest.mark.parametrize("already_sp", [False, True])
def test_tp_without_mega_retains_original_forward(tp, already_sp):
    calls = []
    output = object()

    def upstream(owner, hidden_states, *, already_sequence_parallel):
        calls.append((owner, hidden_states, already_sequence_parallel))
        return output

    forward = function(
        PATCH,
        "moe_forward",
        dict(
            current_platform=SimpleNamespace(is_ppu=lambda: True),
            _upstream_moe_forward=upstream,
        ),
    )
    owner = SimpleNamespace(tp_size=tp, use_mega_moe=False)
    hidden = Tokens(range(3))
    assert forward(owner, hidden, already_sp) is output
    assert calls == [(owner, hidden, already_sp)]
