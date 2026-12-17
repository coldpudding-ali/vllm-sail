# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4 mixed-precision checkpoint metadata and weight mapping."""

import re
from types import SimpleNamespace

import pytest

from tests.support.source import function
from vllm_sail.models.deepseek_v41.config import normalize_expert_dtype


def test_v4_mixed_export_normalizes_target_and_mtp_before_weight_mapping():
    quant = {
        "quant_method": "mxfp4",
        "expert_dtype": "mxfp4",
        "fp8_channelwise_layers": ["layers.0.attn.wq_a"],
    }

    def model(kind, architecture):
        attrs = dict(
            model_type=kind,
            architectures=[architecture],
            expert_dtype="mxfp4",
            quantization_config=quant,
        )
        return SimpleNamespace(
            hf_config=SimpleNamespace(**attrs), hf_text_config=SimpleNamespace(**attrs)
        )

    target = model("deepseek_v4", "DeepseekV4ForCausalLM")
    draft = model("deepseek_mtp", "DeepSeekV4MTPModel")
    config = SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(draft_model_config=draft),
    )
    normalize_expert_dtype(config)
    normalize_expert_dtype(config)

    for resolved in (target, draft):
        assert resolved.hf_config.expert_dtype == "fp4"
        assert resolved.hf_text_config.expert_dtype == "fp4"
    assert quant["expert_dtype"] == quant["quant_method"] == "mxfp4"

    make_mapper = function(
        "vllm_sail/models/deepseek_v4/model.py",
        "_make_deepseek_v4_weights_mapper",
        {"re": re, "WeightsMapper": SimpleNamespace},
    )
    mapper = make_mapper(target.hf_config.expert_dtype, quant["fp8_channelwise_layers"])
    for name in ("layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"):
        scale = name + ".scale"
        for pattern, replacement in mapper.orig_to_new_regex.items():
            scale = pattern.sub(replacement, scale)
        assert scale == name + ".weight_scale"


@pytest.mark.parametrize(
    "kind,architectures,method,layers,dtype",
    [
        ("deepseek_mtp", ["DeepSeekMTPModel"], "mxfp4", ["a"], "mxfp4"),
        ("deepseek_mtp", None, "mxfp4", ["a"], "mxfp4"),
        ("deepseek_v4", [], "fp8", ["a"], "mxfp4"),
        ("deepseek_v4", [], "mxfp4", [], "mxfp4"),
        ("deepseek_v4", [], "mxfp4", ["a"], "fp8"),
    ],
)
def test_v4_normalization_preserves_other_exports(
    kind, architectures, method, layers, dtype
):
    hf = SimpleNamespace(
        model_type=kind,
        architectures=architectures,
        expert_dtype=dtype,
        quantization_config={"quant_method": method, "fp8_channelwise_layers": layers},
    )
    normalize_expert_dtype(SimpleNamespace(model_config=SimpleNamespace(hf_config=hf)))
    assert hf.expert_dtype == dtype
