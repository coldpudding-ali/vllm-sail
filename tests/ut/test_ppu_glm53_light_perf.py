# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash Light Perf on M890."""

from pathlib import Path

import pytest

from tests.support.light_perf import check_flash_matrix


def test_glm_flash_matrix(monkeypatch):
    def boundaries(bs):
        return {
            "decode_only": {f"decode_bs{bs}_ctx32k_plus3": "1@32772"},
            "verify": {f"verify_bs{bs}_ctx32k_plus2": "3@32773:2"},
        }

    check_flash_matrix(
        monkeypatch,
        "glm-5.3-flash",
        mode="TP",
        tp=2,
        precision="mxfp4",
        block=256,
        kv="bfloat16",
        method="mtp",
        drafts=2,
        dep_budget=1024,
        tp_prefill=(2048, 4096, 16384, 32768, 65536),
        dep_utilization=0.95,
        excluded_128k={
            ("TP_decode_only", "decode_bs32_ctx128k"),
            ("TP_mixed", "mixed_bs32_ctx128k"),
            ("TP_verify", "verify_bs32_ctx128k"),
        },
        cached=256,
        boundaries=boundaries,
    )


def test_glm_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/ci"))
    import ppu_recipe_light_perf as runner

    resolved = {"model_id": "zai-org/GLM-5.3-Flash", "precision": "mxfp4"}
    config = {
        "model_type": "glm5_next",
        "text_config": {
            "index_topk": 2048,
            "index_kpool": 4,
            "layer_types": ["linear_attention"] * 34
            + ["deepseek_sparse_attention"] * 11,
        },
        "quantization_config": {
            "quant_method": "mxfp4",
            "fp8_channelwise_layers": ["dense"],
        },
    }
    runner.write_json(tmp_path / "config.json", config)
    assert runner.verify_checkpoint_precision(resolved, tmp_path) == 0
    for override in (
        {"model_type": "glm_moe_dsa"},
        {
            "text_config": dict(
                config["text_config"], layer_types=["linear_attention"] * 45
            )
        },
        {"quantization_config": {"quant_method": "fp8"}},
        {"text_config": dict(config["text_config"], index_kpool=1)},
    ):
        runner.write_json(tmp_path / "config.json", config | override)
        with pytest.raises(ValueError, match="GLM-5.3-Flash"):
            runner.verify_checkpoint_precision(resolved, tmp_path)
