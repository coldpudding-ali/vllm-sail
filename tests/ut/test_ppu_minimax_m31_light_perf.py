# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash Light Perf on M890."""

from pathlib import Path

import pytest

from tests.support.light_perf import check_flash_matrix


def test_minimax_flash_matrix(monkeypatch):
    def boundaries(bs):
        extra = {
            "cached": {
                f"cached_bs{bs}_ctx32k_q32": "32@32800",
                f"cached_bs{bs}_ctx32k_q33": "33@32801",
                f"cached_bs{bs}_ctx128k_q32": "32@131104",
            },
            "verify": {f"verify_bs{bs}_ctx32k_plus124": "8@32900:7"},
        }
        if bs == 8:
            extra["prefill_only"] = {
                "prefill_bs8_q1024": "1024",
                "prefill_bs16_q512": "2*512",
                "prefill_bs32_q256": "4*256",
            }
        return extra

    check_flash_matrix(
        monkeypatch,
        "minimax-m3.1-flash",
        mode="TEP",
        tp=8,
        precision="fp8",
        block=128,
        kv="fp8",
        method="dspark",
        drafts=7,
        dep_budget=2048,
        excluded_128k={
            ("TEP_decode_only", "decode_bs32_ctx128k"),
            ("TEP_mixed", "mixed_bs32_ctx128k"),
            ("TEP_verify", "verify_bs32_ctx128k"),
            ("DEP_decode_only", "decode_bs128_ctx128k"),
            ("DEP_mixed", "mixed_bs128_ctx128k"),
            ("DEP_verify", "verify_bs128_ctx128k"),
        },
        cached=256,
        tp_prefill_utilization=0.70,
        tp_prefill=(2048, 4096, 16384, 32768, 65536, 102400),
        boundaries=boundaries,
    )


def test_minimax_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/ci"))
    import ppu_recipe_light_perf as runner

    resolved = {"model_id": "MiniMaxAI/MiniMax-M3.1-Flash", "precision": "fp8"}
    weights = {"type": "float", "num_bits": 8, "strategy": "channel"}
    inputs = {"type": "float", "num_bits": 8, "strategy": "token", "dynamic": True}
    config = {
        "model_type": "minimax_m3_vl",
        "text_config": {
            "num_hidden_layers": 60,
            "sparse_attention_config": {
                "sparse_block_size": 128,
                "sparse_topk_blocks": 16,
            },
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "FP8_DYNAMIC": {"weights": weights, "input_activations": inputs}
            },
        },
    }
    runner.write_json(tmp_path / "config.json", config)
    assert runner.verify_checkpoint_precision(resolved, tmp_path) == 0
    for field, key, value in [
        (config, "model_type", "other"),
        (weights, "type", "int"),
        (weights, "strategy", "block"),
        (inputs, "dynamic", False),
        (config["text_config"], "num_hidden_layers", 1),
    ]:
        previous = field[key]
        field[key] = value
        runner.write_json(tmp_path / "config.json", config)
        with pytest.raises(ValueError, match="MiniMax-M3.1-Flash"):
            runner.verify_checkpoint_precision(resolved, tmp_path)
        field[key] = previous
