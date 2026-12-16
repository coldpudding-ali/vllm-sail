# SPDX-License-Identifier: Apache-2.0
"""Shared channelwise MegaMoE quantization checks."""

import re

import pytest

from tests.support.mega_moe import channelwise_quant_config
from vllm_sail.utils.deep_gemm_mega import check_channelwise_expert_projections

PREFIX = "layers.3.experts"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


@pytest.mark.parametrize(
    "dtype,requested",
    [
        ("float", None),
        ("int", None),
        ("float", "float"),
        ("int", "int"),
    ],
)
def test_channelwise_precision_is_inferred_or_explicit(dtype, requested):
    config = channelwise_quant_config(dtype)
    assert (
        check_channelwise_expert_projections(
            config, PREFIX, 2, PROJECTIONS, quant_type=requested
        )
        == dtype
    )


@pytest.mark.parametrize("dtype", [None, "uint"])
def test_auto_precision_rejects_missing_or_unsupported_weights(dtype):
    config = channelwise_quant_config(dtype)
    if dtype is None:
        del config.target_scheme_map["Linear"]["weights"]
    with pytest.raises(ValueError, match=re.escape(f"{PREFIX}: expected FP8 or INT8")):
        check_channelwise_expert_projections(
            config, PREFIX, 2, PROJECTIONS, quant_type=None
        )


def test_default_precision_still_requires_fp8():
    config = channelwise_quant_config("int")
    with pytest.raises(ValueError, match="expected symmetric FP8 weights"):
        check_channelwise_expert_projections(config, PREFIX, 2, PROJECTIONS)


@pytest.mark.parametrize("dtype", ["int", "float"])
@pytest.mark.parametrize("key", ["weights", "input_activations"])
@pytest.mark.parametrize("override", ["projection", "parent"])
def test_auto_precision_rejects_mixed_later_projection(modules, dtype, key, override):
    modules(
        "vllm.model_executor.layers.fused_moe",
        RoutedExperts=type("RoutedExperts", (), {}),
    )
    config = channelwise_quant_config(dtype)
    base = config.target_scheme_map["Linear"]
    mixed = channelwise_quant_config(dtype).target_scheme_map["Linear"]
    mixed[key].type = "float" if dtype == "int" else "int"
    changed = f"{PREFIX}.1.down_proj"
    target = changed if override == "projection" else PREFIX.rsplit(".", 1)[0]
    config.target_scheme_map[target] = mixed
    config._add_fused_moe_to_target_scheme_map = lambda: None
    config.get_scheme_dict = lambda layer, name: mixed if name == changed else base

    with pytest.raises(ValueError, match=rf"{re.escape(changed)}:.*{key}"):
        check_channelwise_expert_projections(
            config, PREFIX, 2, PROJECTIONS, quant_type=None
        )


@pytest.mark.parametrize(
    "key,change",
    [
        ("weights", {"num_bits": 4}),
        ("weights", {"symmetric": False}),
        ("weights", {"strategy": "group", "group_size": 128}),
        ("weights", {"dynamic": True}),
        ("input_activations", {"strategy": "tensor"}),
        ("input_activations", {"dynamic": False}),
    ],
)
def test_auto_int8_requires_channel_weights_and_dynamic_token_inputs(key, change):
    config = channelwise_quant_config("int")
    vars(config.target_scheme_map["Linear"][key]).update(change)
    with pytest.raises(ValueError, match=f"INT8 {key}"):
        check_channelwise_expert_projections(
            config, PREFIX, 2, PROJECTIONS, quant_type=None
        )
