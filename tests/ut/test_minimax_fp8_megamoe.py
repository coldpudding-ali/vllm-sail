from types import SimpleNamespace

import pytest

from vllm_sail.utils.deep_gemm_mega import check_channelwise_expert_projections


@pytest.fixture
def channel_scheme():
    spec = dict(
        type="float", num_bits=8, symmetric=True, block_structure=None, group_size=None
    )
    return {
        "weights": SimpleNamespace(**spec, strategy="channel", dynamic=False),
        "input_activations": SimpleNamespace(**spec, strategy="token", dynamic=True),
    }


@pytest.mark.parametrize(
    "key,change",
    [
        ("weights", {"strategy": "block", "block_structure": [128, 128]}),
        ("weights", {"block_structure": [128, 128]}),
        ("weights", {"type": "int"}),
        ("input_activations", {"dynamic": False}),
    ],
)
def test_expert_scheme_checks_weight_and_input_layout(channel_scheme, key, change):
    config = SimpleNamespace(target_scheme_map={"Linear": channel_scheme}, ignore=[])
    vars(channel_scheme[key]).update(change)
    with pytest.raises(ValueError, match=key):
        check_channelwise_expert_projections(config, "layers.3.experts", 2, ("w1",))


def test_experts_use_their_own_target_not_other_linear_layers(channel_scheme):
    config = SimpleNamespace(
        ignore=[],
        target_scheme_map={"Other": {}, "Linear": channel_scheme},
    )
    check_channelwise_expert_projections(
        config, "layers.3.experts", 2, ("w1", "w3", "w2")
    )
    config.target_scheme_map["RoutedExperts"] = {}
    with pytest.raises(ValueError, match="expected symmetric FP8"):
        check_channelwise_expert_projections(config, "layers.3.experts", 2, ("w1",))


@pytest.mark.parametrize("matches_experts", [False, True])
def test_regex_must_match_expert_projections(modules, channel_scheme, matches_experts):
    modules(
        "vllm.model_executor.layers.fused_moe",
        RoutedExperts=type("RoutedExperts", (), {}),
    )
    target = "re:.*experts.*" if matches_experts else "re:.*self_attn.*"
    config = SimpleNamespace(
        target_scheme_map={target: channel_scheme},
        ignore=[],
        _add_fused_moe_to_target_scheme_map=lambda: None,
        get_scheme_dict=lambda layer, name: channel_scheme if matches_experts else None,
    )
    if matches_experts:
        check_channelwise_expert_projections(config, "layers.0.experts", 2, ("w1",))
        return
    with pytest.raises(ValueError, match=r"layers\.0\.experts\.0\.w1"):
        check_channelwise_expert_projections(config, "layers.0.experts", 2, ("w1",))


def test_ignored_or_blockwise_projection_on_later_expert_fails(modules, channel_scheme):
    modules(
        "vllm.model_executor.layers.fused_moe",
        RoutedExperts=type("RoutedExperts", (), {}),
    )
    excluded = "layers.3.experts.1.w2"
    config = SimpleNamespace(
        ignore=[excluded],
        target_scheme_map={"Linear": channel_scheme},
        _add_fused_moe_to_target_scheme_map=lambda: None,
        get_scheme_dict=lambda layer, name: (
            None if name == excluded else channel_scheme
        ),
    )
    with pytest.raises(ValueError, match=excluded):
        check_channelwise_expert_projections(
            config, "layers.3.experts", 2, ("w1", "w2", "w3")
        )
