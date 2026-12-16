# SPDX-License-Identifier: Apache-2.0
"""Verify offline that INT8 weights always use integer KV and non-INT8 weights retain the NVFP4 switch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_sail.models.deepseek_v41 import config, kv_mode

_SWITCH_NAMES = (
    "VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV",
    "VLLM_PPU_MEGA_ATTN_DIRECT_INT_KV",
    "VLLM_SAIL_PPU_KV_NVFP4",
    "VLLM_PPU_PPU_KV_NVFP4",
    "VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE",
    "VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SWITCH_NAMES:
        monkeypatch.delenv(name, raising=False)


def _config(int8: bool = True):
    """Use the export config required by the actual W8A8 predicate, not guesses from model paths or dtypes."""
    raw = {
        "expert_dtype": "int8",
        "format": "int-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "type": "int",
                    "num_bits": 8,
                    "strategy": "channel",
                    "symmetric": True,
                    "dynamic": False,
                },
                "input_activations": {
                    "type": "int",
                    "num_bits": 8,
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                },
            },
        },
    }
    return SimpleNamespace(
        quant_config=SimpleNamespace(get_name=lambda: "compressed-tensors")
        if int8
        else None,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", quantization_config=raw if int8 else {}
            )
        ),
    )


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("cap", [(8, 0), (8, 9), (9, 0), None])
def test_defaults_follow_weights_without_device_probe(modules, int8, cap):
    def forbidden(*args):
        raise AssertionError("Default KV selection must not probe devices")

    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            get_device_capability=forbidden,
            capability=cap,
        ),
    )
    cfg = _config(int8)
    assert config.uses_int8_w8a8(cfg) is int8
    assert kv_mode.direct_int_kv_enabled(cfg) is int8
    assert kv_mode.nvfp4_kv_enabled(cfg) is False


def test_successive_models_do_not_share_quantization_decisions(monkeypatch):
    monkeypatch.setattr(config, "_int8_w8a8", True)
    assert kv_mode.direct_int_kv_enabled(_config(False)) is False
    monkeypatch.setattr(config, "_int8_w8a8", False)
    assert kv_mode.direct_int_kv_enabled(_config(True)) is True
    assert kv_mode.nvfp4_kv_enabled(_config(False)) is False


@pytest.mark.parametrize(
    "field,value", [("expert_dtype", "fp4"), ("format", "float-quantized")]
)
def test_incomplete_integer_contract_keeps_mxfp8_default(field, value):
    cfg = _config()
    cfg.model_config.hf_config.quantization_config[field] = value
    assert config.uses_int8_w8a8(cfg) is False
    assert kv_mode.direct_int_kv_enabled(cfg) is False
    assert kv_mode.nvfp4_kv_enabled(cfg) is False


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("raw", ["0", "1", "invalid"])
@pytest.mark.parametrize("switch", _SWITCH_NAMES)
def test_environment_cannot_override_integer_weight_routing(
    monkeypatch, int8, raw, switch
):
    monkeypatch.setenv(switch, raw)
    cfg = _config(int8)
    assert kv_mode.direct_int_kv_enabled(cfg) is int8
    nvfp4 = not int8 and raw == "1" and switch.endswith("PPU_KV_NVFP4")
    assert kv_mode.nvfp4_kv_enabled(cfg) is nvfp4


@pytest.mark.parametrize("sail,ppu", [("0", "1"), ("1", "0")])
@pytest.mark.parametrize("int8", [False, True])
def test_nvfp4_canonical_value_precedes_alias_unless_weights_are_int8(
    monkeypatch, sail, ppu, int8
):
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", sail)
    monkeypatch.setenv("VLLM_PPU_PPU_KV_NVFP4", ppu)
    cfg = _config(int8)
    assert kv_mode.direct_int_kv_enabled(cfg) is int8
    assert kv_mode.nvfp4_kv_enabled(cfg) is (not int8 and sail == "1")


def test_int8_weights_never_read_nvfp4_override(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Integer weights must not read floating-point KV switches")

    monkeypatch.setattr(kv_mode.ppu_envs, "is_set", forbidden)
    assert kv_mode.direct_int_kv_enabled(_config()) is True
    assert kv_mode.nvfp4_kv_enabled(_config()) is False


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize("int8", [False, True])
def test_removed_staging_switch_does_not_change_weight_default(
    monkeypatch, prefix, int8
):
    monkeypatch.setenv(prefix + "_MEGA_ATTN_INT_KV_PACKED", "1")
    assert kv_mode.direct_int_kv_enabled(_config(int8)) is int8
    assert kv_mode.nvfp4_kv_enabled(_config(int8)) is False


@pytest.mark.parametrize("int8", [False, True])
def test_conflicting_legacy_environment_cannot_split_cache_modes(monkeypatch, int8):
    for switch in _SWITCH_NAMES:
        monkeypatch.setenv(switch, "1")
    cfg = _config(int8)
    assert kv_mode.direct_int_kv_enabled(cfg) is int8
    assert kv_mode.nvfp4_kv_enabled(cfg) is (not int8)
