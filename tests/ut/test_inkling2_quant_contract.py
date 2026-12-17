# SPDX-License-Identifier: Apache-2.0

import pytest

from vllm_sail.models.inkling2.contracts import (
    QKVR_PROJECTIONS,
    CheckpointLoad,
    normalize_channelwise_layers,
    parse_mixed_quant_config,
    projection_is_quantized,
    resolve_moe_backend,
)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [("auto", "w4a4"), ("ppu_deep_gemm", "w4a4"), ("ppu_deep_gemm_w4a16", "w4a16")],
)
def test_moe_backend_selection(argument, expected):
    assert resolve_moe_backend(argument) == expected


@pytest.mark.parametrize("argument", ["ppu_deep_gemm_w4a8", "humming", "deep_gemm"])
def test_unsupported_moe_backend_is_not_silently_overridden(argument):
    with pytest.raises(NotImplementedError, match=argument):
        resolve_moe_backend(argument)


@pytest.fixture
def checkpoint():
    # A subset of the upstream tables, without importing torch or vLLM.
    return CheckpointLoad(
        (
            ("model.llm.unembed.", "lm_head."),
            ("model.llm.", "model."),
            (".q_l2_clip.scale", ".q_scale"),
        ),
        {
            **{
                f".attn.{proj}.": (".attn.qkvr.", i)
                for i, proj in enumerate(QKVR_PROJECTIONS)
            },
            **{
                f".{proj}_input_norm.": (".attn_norm.", i)
                for i, proj in enumerate("qkv")
            },
        },
    )


def test_mixed_checkpoint_keeps_target_and_ignores_only_draft_tensors(checkpoint):
    target = [
        "model.llm.embed.weight",
        "model.visual.layers.0.weight",
        "model.layers.0.attn.wq_du.weight",
        "lm_head.weight",
        "unexpected",
    ]
    draft = [
        "layers.0.self_attn.q_proj.weight",
        "norm.weight",
        "markov_head.rnn_proj.bias",
        "fuse_weight",
        "mask_embed",
    ]
    weights = [(name, object()) for name in target + draft]
    assert list(checkpoint.main_weights(weights)) == weights[: len(target)]


@pytest.mark.parametrize(
    "first,second",
    [
        ("lm_head.weight", "lm_head.weight"),
        ("model.llm.unembed.weight", "lm_head.weight"),
        (
            "model.llm.layers.0.mlp.experts.w2_weight",
            "model.layers.0.mlp.experts.w2_weight",
        ),
        ("model.layers.0.attn.q_l2_clip.scale", "model.layers.0.attn.q_scale"),
        ("model.llm.layers.0.attn.wk_dv.weight", "model.layers.0.attn.wk_dv.weight"),
        ("model.layers.0.attn.qkvr.weight", "model.layers.0.attn.wk_dv.weight"),
        (
            "model.layers.0.attn.wq_du.weight_scale",
            "model.layers.0.attn.qkvr.weight_scale",
        ),
        ("model.layers.0.attn_norm.weight", "model.llm.layers.0.q_input_norm.weight"),
        (
            "model.visual.layers.0.self_attn.v_proj.weight",
            "visual.layers.0.self_attn.qkv_proj.weight",
        ),
    ],
)
def test_duplicate_target_tensor_rejected_before_second_write(
    checkpoint, first, second
):
    assert list(checkpoint.main_weights([(first, 1)])) == [(first, 1)]
    with pytest.raises(ValueError, match="Duplicate Inkling2 checkpoint tensor"):
        next(checkpoint.main_weights([(second, 2)]))


def test_distinct_qkvr_shards_and_scales_are_independent(checkpoint):
    weights = [
        (f"model.llm.layers.{layer}.attn.{proj}.{leaf}", object())
        for layer in (0, 1)
        for proj in QKVR_PROJECTIONS
        for leaf in ("weight", "weight_scale")
    ]
    assert list(checkpoint.main_weights(weights)) == weights


@pytest.mark.parametrize("missing", range(3))
def test_norm_rows_across_chunks(checkpoint, missing):
    names = [f"model.llm.layers.2.{proj}_input_norm.weight" for proj in "qkv"]
    target = "model.layers.2.attn_norm.weight"
    list(checkpoint.main_weights((n, i) for i, n in enumerate(names) if i != missing))
    assert checkpoint.missing_norm_rows(target, 3) == [f"{target}.{missing}"]
    list(checkpoint.main_weights([(names[missing], missing)]))
    assert checkpoint.missing_norm_rows(target, 3) == []


def test_unsharded_norm_only_fills_row_zero(checkpoint):
    name = "model.layers.2.attn_norm.weight"
    list(checkpoint.main_weights([(name, 1)]))
    assert checkpoint.missing_norm_rows(name, 1) == []
    assert checkpoint.missing_norm_rows(name, 3) == [f"{name}.1", f"{name}.2"]


def test_mixed_metadata_keeps_dense_selection_explicit():
    config = {
        "quant_method": "mxfp4",
        "fp8_channelwise_layers": ["attn.qkvr", "attn.wo_ud"],
    }
    assert parse_mixed_quant_config(config) == ("attn.qkvr", "attn.wo_ud")
    assert config["fp8_channelwise_layers"] == ["attn.qkvr", "attn.wo_ud"]


@pytest.mark.parametrize("prefix", ["model", "model.llm"])
def test_expert_only_metadata_normalizes_without_adding_dense_targets(prefix):
    targets = [f"{prefix}.layers.20.mlp.experts"]
    config = {"quant_method": "mxfp4", "fp8_channelwise_layers": targets.copy()}
    expected = ("model.layers.20.mlp.experts",)
    assert normalize_channelwise_layers(targets) == expected
    assert parse_mixed_quant_config(config) == expected
    assert config["fp8_channelwise_layers"] == targets
    assert projection_is_quantized("model.layers.20.mlp.experts", expected)
    assert not projection_is_quantized("model.layers.2.mlp.experts", expected)
    assert not projection_is_quantized("model.layers.21.mlp.experts", expected)


def test_dense_and_expert_targets_are_fused_deduplicated_and_sorted():
    targets = [
        "model.llm.layers.20.mlp.experts",
        "attn.wo_ud",
        *(f"attn.{name}" for name in QKVR_PROJECTIONS),
        "model.layers.20.mlp.experts",
    ]
    assert parse_mixed_quant_config(
        {"quant_method": "mxfp4", "fp8_channelwise_layers": targets}
    ) == ("attn.qkvr", "attn.wo_ud", "model.layers.20.mlp.experts")


@pytest.mark.parametrize("prefix", ["attn", "model.llm.layers.0.attn"])
def test_six_checkpoint_shards_select_one_fused_fp8_projection(prefix):
    layers = [f"{prefix}.{name}" for name in QKVR_PROJECTIONS]
    expected = prefix.replace("model.llm.", "model.") + ".qkvr"
    assert normalize_channelwise_layers(layers) == (expected,)


def test_partial_fp8_shards_are_rejected_before_allocation():
    with pytest.raises(ValueError, match="All six"):
        normalize_channelwise_layers(["attn.wq_du", "attn.wk_dv"])


@pytest.mark.parametrize(
    "layers",
    [
        None,
        [],
        "attn.qkvr",
        [7],
        ["model.visual.attn.qkvr"],
        ["mlp.gate"],
        ["controllers.attn.down_weight"],
        ["attn.*"],
        ["attn.qkvr.weight"],
        ["mlp.experts"],
        ["model.layers.*.mlp.experts"],
        ["model.layers.20.mlp.experts.*"],
        ["model.layers.20.mlp.experts.w13_weight"],
        ["model.layers.20.mlp.experts_extra"],
        ["nested.model.layers.20.mlp.experts"],
        ["model.layers.-1.mlp.experts"],
        ["model.visual.layers.20.mlp.experts"],
        ["model.mtp.layers.20.mlp.experts"],
        ["model.layers.20.controllers.experts"],
        ["model.layers.20.mlp.gate"],
    ],
)
def test_invalid_or_sensitive_fp8_targets_are_rejected(layers):
    with pytest.raises(ValueError):
        normalize_channelwise_layers(layers)


@pytest.mark.parametrize(
    "override",
    [
        {"quant_method": "modelopt"},
        {"group_size": 16},
        {"activation_scheme": "static"},
        {"fmt": "e5m2"},
        {"fp8_channelwise_layers": []},
    ],
)
def test_incompatible_quantization_formats_are_rejected(override):
    config = {
        "quant_method": "mxfp4",
        "fp8_channelwise_layers": ["attn.qkvr", "attn.wo_ud"],
        **override,
    }
    with pytest.raises(ValueError):
        parse_mixed_quant_config(config)


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("model.layers.0.attn.qkvr", True),
        ("nested.model.layers.0.attn.qkvr", True),
        ("model.layers.0.attn.wo_ud", True),
        ("model.layers.0.mlp.gate", False),
        ("model.layers.0.attn.q_scale", False),
        ("model.layers.0.controllers.attn", False),
        ("model.layers.0.attn.qkvr_extra", False),
    ],
)
def test_fp8_matches_complete_projection_names(prefix, expected):
    layers = parse_mixed_quant_config(
        {"quant_method": "mxfp4", "fp8_channelwise_layers": ["attn.qkvr", "attn.wo_ud"]}
    )
    assert projection_is_quantized(prefix, layers) is expected


def test_layer_specific_fp8_selection_does_not_expand_to_other_layers():
    layers = normalize_channelwise_layers(["model.llm.layers.1.attn.wo_ud"])
    assert projection_is_quantized("model.layers.1.attn.wo_ud", layers)
    assert not projection_is_quantized("model.layers.0.attn.wo_ud", layers)
