# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

SOURCE = "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py"
Activation = NS(
    SILU="silu",
    SWIGLUSTEP="swiglustep",
    SWIGLUOAI_UNINTERLEAVE="swigluoai",
    SITU="situ",
)


class Tensor:
    def __init__(self, shape, storage=None):
        self.shape, self.ndim = shape, len(shape)
        self.storage = self if storage is None else storage

    def size(self, dim):
        return self.shape[dim]


@pytest.fixture
def experts():
    events = []

    class Base:
        @staticmethod
        def is_supported_config(cls, config, weight, act_key, layout):
            events.append(("selection", cls))
            return config.parent_result

        def moe_problem_size(self, *args):
            return 2, 3, 8, 4, 8

        def estimate_expected_m(self, **kwargs):
            return 1

        def adjust_N_for_activation(self, n, activation):
            return n // 2

        def activation(self, activation, output, input, *, valid_token_counts):
            events.append(("activation", activation, output, input, valid_token_counts))

    def gemm(input, weight, output, counts, expected_m):
        events.append(("gemm", input, weight, output, counts))

    def legacy(input, counts, **kwargs):
        events.append(("legacy", input, counts, kwargs))
        return Tensor((2, 3, 4))

    namespace = dict(
        mk=NS(FusedMoEExperts=Base),
        torch=NS(bfloat16="bf16", int8="int8"),
        MoEActivation=Activation,
        _resize_cache=lambda buffer, shape: Tensor(shape, buffer),
        bf16_m_grouped_gemm_nt_masked=gemm,
        silu_mul_deep_gemm=legacy,
    )
    cls = type("Experts", (Base,), {})
    for name in ("is_supported_config", "_supports_activation", "apply"):
        method = function(SOURCE, f"PPUBatchedDeepGemmExperts.{name}", namespace)
        setattr(cls, name, method if name == "apply" else staticmethod(method))
    return cls, events


@pytest.mark.parametrize(
    "activation,dtype,weight,act_key,expected",
    [
        (Activation.SWIGLUSTEP, "bf16", None, None, True),
        (Activation.SWIGLUSTEP, "fp16", None, None, False),
        (Activation.SWIGLUSTEP, "bf16", "mxfp4", None, False),
        (Activation.SWIGLUSTEP, "bf16", None, "fp8", False),
        (Activation.SILU, "bf16", "fp8", "fp8", True),
    ],
)
def test_step_requires_unquantized_bf16(
    experts, activation, dtype, weight, act_key, expected
):
    cls, _ = experts
    config = NS(activation=activation, in_dtype=dtype, parent_result=(True, None))
    assert cls._supports_activation(activation)
    assert (
        cls.is_supported_config(cls, config, weight, act_key, "batched")[0] is expected
    )


def test_step_preserves_parent_rejection_and_quantized_subclass_gate(experts):
    cls, events = experts
    child = type(
        "Quantized", (cls,), {"_supports_activation": staticmethod(lambda _: True)}
    )
    config = NS(
        activation=Activation.SWIGLUSTEP,
        in_dtype="bf16",
        parent_result=(False, "layout"),
    )
    assert child.is_supported_config(child, config, None, None, "batched") == (
        False,
        "layout",
    )
    assert events[-1][1] is child
    config.parent_result = (True, None)
    assert not child.is_supported_config(child, config, "mxfp4", None, "batched")[0]


@pytest.mark.parametrize(
    "activation", [Activation.SWIGLUSTEP, Activation.SILU, Activation.SITU]
)
def test_bf16_activation_between_gemms_preserves_workspace_and_counts(
    experts, activation
):
    cls, events = experts
    obj = cls()
    obj._masked_quant = None  # Exercise the legacy BF16 fallback.
    obj.quant_config = NS(
        use_mxfp4_w4a16=False,
        use_int4_w4a16=False,
        use_fp8_w8a8=False,
        quant_dtype=None,
    )
    obj.gemm1_clamp_limit, obj.gemm1_alpha, obj.gemm1_beta = 7.0, 1.0, 0.0
    obj.activation_situ_beta, obj.activation_situ_linear_beta = 2.0, -1.0
    hidden, w1, w2 = Tensor((2, 3, 4)), Tensor((2, 8, 4)), Tensor((2, 4, 4))
    workspace13, workspace2, output = (
        Tensor((2, 3, 8)),
        Tensor((2, 3, 4)),
        Tensor((2, 3, 4)),
    )
    counts = object()
    obj.apply(
        output,
        hidden,
        w1,
        w2,
        None,
        Tensor((3, 8)),
        activation,
        352,
        None,
        None,
        None,
        workspace13,
        workspace2,
        NS(expert_num_tokens=counts),
        False,
    )
    first, middle, last = events
    assert first[0] == last[0] == "gemm"
    assert first[1] is hidden and first[2] is w1
    assert first[3].storage is workspace13
    assert last[2] is w2 and last[3] is output
    assert first[4] is last[4] is counts
    if activation == Activation.SWIGLUSTEP:
        assert middle[0] == "activation" and middle[1] == activation
        assert middle[2].storage is workspace2 and middle[2].shape == (2, 3, 4)
        assert middle[3] is first[3] and middle[4] is counts
        assert last[1] is middle[2]
    else:
        assert middle[:3] == ("legacy", first[3], counts)
        assert middle[3] == dict(
            swiglu_limit=7.0,
            alpha=1.0,
            beta=0.0,
            is_situ=activation == Activation.SITU,
            situ_beta=2.0,
            situ_linear_beta=-1.0,
        )
