# SPDX-License-Identifier: Apache-2.0
"""MoE experts preserve resolved activation configuration and precedence."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.source import ROOT, definition, function

BATCHED = "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py"
ACT = NS(SILU="silu", SITU="situ", SWIGLUSTEP="step", SWIGLUOAI_UNINTERLEAVE="oai")
TORCH = NS(bfloat16="bf16", int8="int8", int32="i32")


def _expert(
    batched,
    mxfp4,
    dtype=None,
    block=None,
    weight_only=None,
    *,
    resolved=None,
    bias=None,
):
    basename = "batched_deep_gemm_moe" if batched else "deep_gemm_moe"
    name = "PPUBatchedDeepGemmExperts" if batched else "PPUDeepGemmExperts"
    if mxfp4:
        name += "MXFP4"
    if mxfp4 and dtype == "fp8":
        name += "W4A8"
    path = ROOT / f"vllm_sail/model_executor/layers/fused_moe/experts/{basename}.py"
    init = definition(path, f"{name}.__init__")
    if resolved is None:
        resolved = NS(clamp_limit=6.5, alpha=1.8, beta=0.25)

    class Base:
        def __init__(self, **kwargs):
            self.activation_config = resolved
            self.quant_config = kwargs["quant_config"]
            self.block_shape = self.quant_config.block_shape
            self.w1_bias, self.w2_bias = bias, None

    cls = ast.ClassDef(
        name=name,
        bases=[ast.Name(id="Base", ctx=ast.Load())],
        keywords=[],
        body=[init],
        decorator_list=[],
    )
    tree = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    namespace = {
        "Base": Base,
        "torch": TORCH,
        "get_mk_alignment_for_contiguous_layout": lambda **kw: (128, 128),
    }
    if mxfp4 and dtype == "fp8":
        namespace.update(_dispatch())
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    moe = NS(
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        in_dtype="bf16",
        activation=ACT.SILU,
        has_bias=False,
    )
    quant = NS(
        block_shape=block,
        gemm1_clamp_limit=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        use_mxfp4_w4a16=weight_only == "mxfp4",
        use_int4_w4a16=weight_only == "int4",
        use_fp8_w8a8=dtype == "fp8",
        quant_dtype=dtype,
    )
    kwargs = dict(moe_config=moe, quant_config=quant)
    if batched:
        kwargs.update(max_num_tokens=32, num_dispatchers=2)
    return namespace[name](**kwargs)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mxfp4", [False, True])
def test_ppu_experts_reuse_base_activation_config(batched, mxfp4):
    """Custom quantizers must use the same resolved values as activation()."""
    obj = _expert(batched, mxfp4)
    assert (obj.gemm1_clamp_limit, obj.gemm1_alpha, obj.gemm1_beta) == (6.5, 1.8, 0.25)


@pytest.mark.upstream_source
def test_upstream_activation_config_precedence(upstream_source_root):
    """Execute upstream's resolver to pin quant > model > neutral precedence."""
    path = upstream_source_root / "vllm/model_executor/layers/fused_moe/activation.py"
    cls = definition(path, "ApplyMoEActivationConfig")
    module = ast.Module(body=[cls], type_ignores=[])
    namespace = {"dataclass": dataclass}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    config = namespace["ApplyMoEActivationConfig"]
    moe = NS(
        swiglu_limit=7.0,
        swiglu_alpha=1.7,
        swiglu_beta=0.3,
        activation_situ_beta=1.2,
        activation_situ_linear_beta=-0.8,
    )
    quant = NS(gemm1_clamp_limit=None, gemm1_alpha=None, gemm1_beta=None)
    model = config.from_configs(moe, quant)
    assert (model.clamp_limit, model.alpha, model.beta) == (7.0, 1.7, 0.3)
    quant.gemm1_clamp_limit, quant.gemm1_alpha, quant.gemm1_beta = 4.0, 0.0, 0.0
    override = config.from_configs(moe, quant)
    assert (override.clamp_limit, override.alpha, override.beta) == (4.0, 0.0, 0.0)
    assert (override.activation_situ_beta, override.activation_situ_linear_beta) == (
        1.2,
        -0.8,
    )
    moe.swiglu_limit = moe.swiglu_alpha = moe.swiglu_beta = None
    quant.gemm1_clamp_limit = quant.gemm1_alpha = quant.gemm1_beta = None
    neutral = config.from_configs(moe, quant)
    assert (neutral.clamp_limit, neutral.alpha, neutral.beta) == (None, 1.0, 0.0)


@pytest.mark.parametrize(
    "dtype,block,weight_only,expected",
    [
        (None, None, None, "BF16"),
        ("fp8", None, None, "FP8_CHANNEL"),
        ("int8", None, None, "INT8_CHANNEL"),
        ("fp8", [128, 128], None, None),
        (None, None, "mxfp4", None),
        (None, None, "int4", None),
    ],
)
def test_masked_quant_selection(dtype, block, weight_only, expected):
    assert _expert(True, False, dtype, block, weight_only)._masked_quant == expected


def _dispatch():
    ns = dict(
        math=math,
        torch=TORCH,
        MoEActivation=ACT,
        envs=NS(VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT=True),
        logger=Mock(),
        has_masked_fused_act_quant=lambda: True,
        is_ppu_15=lambda: True,
        get_activation_mode=lambda: NS(
            SILU="silu", SILU_OAI="oai", SITU="situ", SILU_STEP="step"
        ),
        get_quant_mode=lambda: NS(
            BF16="bf16", FP8_CHANNEL="fp8", INT8_CHANNEL="int8", MXFP4="mx"
        ),
        activation_and_mul_masked=Mock(return_value=("q", "scale")),
    )
    for name in (
        "_masked_activation_mode",
        "_deepgemm_masked_activation",
        "_masked_act_quant_available",
        "_try_masked_activation",
    ):
        function(BATCHED, name, ns)
    return ns


def _inputs():
    x = NS(
        ndim=3,
        dtype="bf16",
        is_cuda=True,
        device=0,
        size=(3, 5, 6144).__getitem__,
        is_contiguous=lambda: True,
    )
    counts = NS(dtype="i32", device=0, shape=(3,), is_contiguous=lambda: True)
    return x, counts


@pytest.mark.parametrize("setting", [None, "1", "0"])
def test_m890_fp8_channel_uses_plain_row_scales(setting):
    ns = _dispatch()
    fmt = NS(FLOAT32=0, FLOAT32_CEIL_UE8M0=1)
    init = function(
        "vllm_sail/utils/deep_gemm.py",
        "DeepGemmQuantScaleFMT.init_oracle_cache",
        dict(
            envs=NS(VLLM_USE_DEEP_GEMM_E8M0=setting != "0"),
            is_deep_gemm_supported=lambda: True,
            _fp8_gemm_nt_impl=object(),
            current_platform=NS(is_device_capability_family=lambda cap: False),
        ),
    )
    init(fmt)
    fmt.from_oracle = lambda: fmt._oracle_cache
    fallback = Mock()
    ns.update(DeepGemmQuantScaleFMT=fmt, persistent_masked_m_silu_mul_quant=fallback)
    call = function(BATCHED, "PPUBatchedDeepGemmExperts._masked_w8_activation", ns)
    cfg = NS(alpha=1.702, beta=1.0, clamp_limit=7.0)
    obj = _expert(True, False, "fp8", resolved=cfg)
    x, counts = _inputs()
    act = ACT.SWIGLUOAI_UNINTERLEAVE
    assert call(obj, x, counts, 1, act) == ("q", "scale")
    ns["activation_and_mul_masked"].assert_called_once_with(
        "oai", "fp8", x, counts, expected_m=1, activation_alpha=1.702, swiglu_limit=7.0
    )
    fallback.assert_not_called()

    # The override is local to channelwise A2. Blockwise still uses the oracle.
    block = _expert(True, False, "fp8", block=[128, 128], resolved=cfg)
    call(block, x, counts, 1, act)
    assert fallback.call_args.kwargs["group_size"] == 128
    assert fallback.call_args.kwargs["quant_scale_fmt"] == (0 if setting == "0" else 1)

    # Disabling fusion or loading an old wheel must not change the scale recipe.
    ns["envs"].VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT = False
    call(obj, x, counts, 1, act)
    assert fallback.call_args.kwargs["quant_scale_fmt"] == fmt.FLOAT32
    ns["envs"].VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT = True
    ns["get_activation_mode"] = lambda: NS(SILU="silu")
    call(obj, x, counts, 1, act)
    assert fallback.call_args.kwargs["quant_scale_fmt"] == fmt.FLOAT32
    assert fallback.call_count == 3
    assert ns["activation_and_mul_masked"].call_count == 1


@pytest.mark.parametrize("m890,scale_format", [(False, 1), (True, 2)])
def test_fp8_channel_keeps_other_devices_and_packed_scales(m890, scale_format):
    ns = _dispatch()
    fmt = NS(FLOAT32=0, FLOAT32_CEIL_UE8M0=1, UE8M0=2, from_oracle=lambda: scale_format)
    fallback = Mock()
    ns.update(
        is_ppu_15=lambda: m890,
        DeepGemmQuantScaleFMT=fmt,
        persistent_masked_m_silu_mul_quant=fallback,
    )
    call = function(BATCHED, "PPUBatchedDeepGemmExperts._masked_w8_activation", ns)
    call(_expert(True, False, "fp8"), *_inputs(), 1, ACT.SILU)
    ns["activation_and_mul_masked"].assert_not_called()
    assert fallback.call_args.kwargs["quant_scale_fmt"] == scale_format


@pytest.mark.parametrize("m890", [True, False])
@pytest.mark.parametrize("setting", [None, "1", "0"])
def test_masked_int8_follows_fusion_switch(monkeypatch, m890, setting):
    from vllm_sail import envs

    key = "VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT"
    for name in (key, *envs.aliases_of(key)):
        monkeypatch.delenv(name, raising=False)
    if setting is not None:
        monkeypatch.setenv(key, setting)

    ns = _dispatch()
    ns.update(
        envs=envs,
        is_ppu_15=lambda: m890,
        current_platform=NS(
            is_ppu=lambda: True, is_device_capability=lambda cap: cap == (8, 0)
        ),
    )
    cfg = NS(alpha=1.702, beta=1.0, clamp_limit=7.0)
    result = ns["_try_masked_activation"](
        *_inputs(), 1, ACT.SWIGLUOAI_UNINTERLEAVE, cfg, "INT8_CHANNEL"
    )
    if setting == "0":
        assert result is None
        ns["activation_and_mul_masked"].assert_not_called()
    else:
        assert result == ("q", "scale")
        assert ns["activation_and_mul_masked"].call_args.args[:2] == ("oai", "int8")


def test_optional_masked_fusion_guards():
    ns = _dispatch()
    run = ns["_try_masked_activation"]
    x, counts = _inputs()
    cfg = NS(
        alpha=1.0,
        beta=0.0,
        clamp_limit=None,
        activation_situ_beta=2.0,
        activation_situ_linear_beta=-1.0,
    )
    oai = NS(alpha=1.702, beta=1.0, clamp_limit=7.0)
    for act in (ACT.SILU, ACT.SWIGLUSTEP):
        assert run(x, counts, 1, act, cfg, "MXFP4") is None
    assert run(x, counts, 1, ACT.SWIGLUOAI_UNINTERLEAVE, oai, "MXFP4") is None
    assert run(x, counts, 1, ACT.SITU, cfg, "MXFP4") == ("q", "scale")
    assert run(x, counts, 1, ACT.SILU, cfg, "INT8_CHANNEL") == ("q", "scale")
    ns["get_quant_mode"] = lambda: NS(BF16="bf16")
    ns["get_activation_mode"] = lambda: NS(SILU="silu")
    assert run(x, counts, 1, ACT.SILU, cfg, "INT8_CHANNEL") is None
    assert run(x, counts, 1, ACT.SWIGLUOAI_UNINTERLEAVE, oai, "BF16") is None
    x.is_contiguous = lambda: False
    assert run(x, counts, 1, ACT.SILU, cfg, "BF16") is None
    x.is_contiguous = lambda: True
    ns["envs"].VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT = False
    assert run(x, counts, 1, ACT.SILU, cfg, "BF16") is None
    assert ns["activation_and_mul_masked"].call_count == 2


@pytest.mark.parametrize(
    "act,overrides",
    [
        (ACT.SILU, dict(alpha=1.702)),
        (ACT.SILU, dict(clamp_limit=math.nan)),
        (ACT.SWIGLUOAI_UNINTERLEAVE, dict(beta=0.0, clamp_limit=7.0)),
        (ACT.SWIGLUOAI_UNINTERLEAVE, dict(alpha=0.0, beta=1.0, clamp_limit=7.0)),
        (ACT.SITU, dict(activation_situ_beta=0.0)),
        (ACT.SITU, dict(activation_situ_linear_beta=math.inf)),
    ],
)
def test_reject_invalid_masked_activation(act, overrides):
    cfg = NS(
        alpha=1.0,
        beta=0.0,
        clamp_limit=None,
        activation_situ_beta=2.0,
        activation_situ_linear_beta=-1.0,
    )
    vars(cfg).update(overrides)
    assert _dispatch()["_deepgemm_masked_activation"](act, cfg) is None


def test_w4a8_rejects_invalid_resolved_parameters_and_bias_at_init():
    with pytest.raises(ValueError, match="Unsupported masked W4A8 activation"):
        _expert(True, True, "fp8", resolved=NS(alpha=1.702, beta=0.0, clamp_limit=None))
    valid = NS(alpha=1.0, beta=0.0, clamp_limit=None)
    with pytest.raises(ValueError, match="expert bias"):
        _expert(True, True, "fp8", resolved=valid, bias=object())
    obj = _expert(True, True, "fp8", resolved=valid)
    assert obj._act_mode == "silu" and obj._act_kwargs == {"swiglu_limit": None}
