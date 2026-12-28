# SPDX-License-Identifier: Apache-2.0
"""Tests for lazy SAIL environment parsing and PPU compatibility."""

from __future__ import annotations

import ast
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_sail import envs


def _deepgemm_hw_default() -> bool:
    """M890-and-later hardware default for the DeepGEMM switches."""
    try:
        from vllm.platforms import current_platform

        return current_platform.is_ppu() and current_platform.has_device_capability(
            (8, 9)
        )
    except Exception:
        return False


BOOL_DEFAULTS = {
    "STRICT_COMPAT": False,
    "STEP5_MEGA_MOE_OVERLAP": True,
    "STEP5_TP_DENSE_FFN": False,
    "MEGA_MOE_ULTRA_EP": False,
    "FUSED_RMSNORM_QUANT": False,
    "USE_OPT_TOKEN_GROUP_QUANT": False,
    "SP_ALL_GATHER_FP8_MIN_TOKENS": 256,
    "OPT_PER_TOKEN_FP8": False,
    "FUSE_SHARED_SILU_FP8": False,
    "USE_PLA": True,
    "DEEPGEMM_MOE_TP_FUSED": True,
    "DEEPGEMM_MOE_FUSED_ACT_QUANT": True,
    "USE_DEEPSELECT": True,
    "FUSED_GDN_DECODE": True,
    "DISABLE_MOE_WNA16_CUDA": False,
    "FORCE_MOE_WNA16_CUDA": False,
    "ENABLE_MOE_MARLIN": False,
    "EPLB_PREFILL_BOOTSTRAP": False,
    "DISABLE_MEGA_GATE": False,
    "MEGA_GATE_VERBOSE": True,
    "DISABLE_MEGA_MHC": False,
    "SPARSE_MLA_FP8_PREFILL": False,
    "USE_TRITON_INT8_QUANT": True,
    "ENABLE_FP8_TO_INT8": False,
    "STEP5_JOINT_PREPARE": True,
    "STEP5_DSA_SELECTOR_PPU": False,
    "STEP5_QKNORM_ROPE_CACHEKV": True,
    "STEP5_FUSED_ROUTER": True,
    "STEP5_FUSED_SWA_DECODE": True,
    "STEP5_INDEXER_PER_TOKEN": True,
    "STEP5_DSA_PREFILL_PPU": False,
    "STEP5_DSA_PREFILL_FP8": False,
    "STEP5_DSA_PREFILL_BATCH_ATTENTION": False,
    "STEP5_DSA_SELECTOR_FUSED_SORT": True,
    "NVTX_PROFILE": False,
    "NVTX_DUMP_DICT": False,
    "NVTX_DUMP_TOPK": False,
    "NVTX_VFA_DUMP_SEQLEN": False,
    "MINIMAX_M3_MSA": True,
    "MINIMAX_M3_MSA_INDEXER_TRITON": False,
    "MINIMAX_M3_MSA_ATTEND_TRITON": False,
    "FUSED_NORM_ROPE_ATTN": False,
    "PPU_KV_MXFP8": False,
    "PPU_KV_NVFP4": False,
    "FUSED_ATTN_PER_TOKEN_SCALE": False,
    "FUSED_ATTN_METADATA_CACHE": True,
    "FUSED_ATTN_FP4_DIRECT": False,
}
INT_DEFAULTS = {
    "INT8_MEGA_MOE_CHUNK_SIZE": 0,
    "INT8_MEGA_MOE_WORKSPACE_MIB": 0,
    "V41_PROJECTION_CHUNK_SIZE": 0,
    "STEP5_DSA_PREFILL_QUERY_TILE": 0,
    "MEGA_MOE_ULTRA_EP_MIN_TOKENS": 256,
    "MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS": 2,
    "KPOOL_MAX_DENSE_POOLS": 1 << 21,
    "STEP5_DSA_SCORE_MAX_BYTES": 1 << 30,
    "DEEPEP_LL_MAX_TOKENS": 0,
}
BACKENDS = ("MOE_BACKEND", "DENSE_BACKEND")
# String env vars with a non-None default and no legacy VLLM_PPU_* alias.
STRING_DEFAULTS = {
    "KPOOL_DECODE_LOGITS": "paged",
    "QSA_KERNEL": "auto",
    "MEGA_MOE_MMA_TYPE": "fp8xfp4",
    "NVTX_DUMP_TOPK_DIR": "",
}


@pytest.fixture(autouse=True)
def clean_plugin_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in dir(envs):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "name,raw,expected",
    [
        ("VLLM_SAIL_STEP5_DSA_SCORES", " V3 ", "v3"),
        ("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", " V2 ", "v2"),
        ("VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES", "0", 0),
        ("VLLM_SAIL_STEP5_JOINT_PREPARE", "0", False),
        ("VLLM_SAIL_STEP5_DSA_SELECTOR_PPU", "1", True),
        ("VLLM_SAIL_STEP5_DSA_PREFILL_PPU", "1", True),
        ("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "NATIVE", "native"),
        ("VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION", "1", True),
        ("VLLM_STEP5_INDEXER_FP8_AS_FP16", "1", True),
    ],
)
def test_step5_settings_resolve_current_environment_on_each_read(
    monkeypatch, name, raw, expected
):
    default = getattr(envs, name)
    assert default != expected
    names = (name, *envs._aliases.get(name, ()))
    for value in (raw, None, raw):
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
        current = default if value is None else expected
        for candidate in names:
            assert getattr(envs, candidate) == current
            assert envs.is_set(candidate) is (value is not None)
        assert envs.snapshot()[name] == current


@pytest.mark.parametrize("raw,expected", [(None, "v2"), ("", "v0"), ("V1", "v1")])
def test_step5_lazy_reads_preserve_alias_precedence_and_explicit_empty(
    monkeypatch, raw, expected
):
    sail = "VLLM_SAIL_STEP5_DSA_SCORES"
    ppu = "VLLM_PPU_STEP5_DSA_SCORES"
    monkeypatch.setenv(ppu, "v2")
    if raw is not None:
        monkeypatch.setenv(sail, raw)
    assert getattr(envs, sail) == getattr(envs, ppu) == expected
    assert envs.is_set(sail) and envs.is_set(ppu)
    assert envs.snapshot()[sail] == expected
    monkeypatch.delenv(sail, raising=False)
    assert getattr(envs, sail) == getattr(envs, ppu) == "v2"
    monkeypatch.delenv(ppu)
    assert getattr(envs, sail) == getattr(envs, ppu) == "v0"
    assert not envs.is_set(sail) and not envs.is_set(ppu)
    assert envs.snapshot()[sail] == "v0"


@pytest.mark.parametrize(
    "name,raw",
    [
        ("VLLM_SAIL_STEP5_DSA_SCORES", "v4"),
        ("VLLM_PPU_STEP5_DSA_SCORE_DECODE", "v3"),
        ("VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES", "-1"),
        ("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "invalid"),
    ],
)
def test_invalid_step5_value_is_checked_only_when_read(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    assert envs.VLLM_SAIL_USE_DEEPSELECT is True
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)
    monkeypatch.delenv(name)
    assert (
        getattr(envs, name)
        == envs.environment_variables[envs._canonical_names.get(name, name)]()
    )
    assert envs.VLLM_SAIL_STEP5_DSA_SCORES == "v0"


def test_defaults_and_canonical_snapshot() -> None:
    expected = {f"VLLM_SAIL_{key}": value for key, value in BOOL_DEFAULTS.items()}
    expected.update({f"VLLM_SAIL_{key}": value for key, value in INT_DEFAULTS.items()})
    expected.update({f"VLLM_SAIL_{key}": None for key in BACKENDS})
    expected.update(
        {f"VLLM_SAIL_{key}": value for key, value in STRING_DEFAULTS.items()}
    )
    expected["VLLM_DEEPEPLL_RECV_HOOK"] = True
    expected["VLLM_STEP5_INDEXER_FP8_AS_FP16"] = False
    expected["PPU_SDK"] = "/usr/local/PPU_SDK"
    expected["VLLM_GDN_DECODE_KERNEL"] = "auto"
    expected["VLLM_SAIL_FP8_LOAD_POLICY"] = None
    expected["VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND"] = "flashinfer"
    expected["VLLM_SAIL_STEP5_DSA_SCORES"] = "v0"
    expected["VLLM_SAIL_STEP5_DSA_SCORE_DECODE"] = "v0"
    expected["VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT"] = None
    # Hardware-dependent default: ON for M890 and later, opt-in on 810E.
    expected["VLLM_SAIL_DENSE_BF16_DEEPGEMM"] = _deepgemm_hw_default()
    expected["VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS"] = 0
    assert envs.snapshot() == expected
    assert set(envs.environment_variables) == set(expected)
    for suffix in (*BOOL_DEFAULTS, *INT_DEFAULTS, *BACKENDS):
        assert getattr(envs, f"VLLM_PPU_{suffix}") == expected[f"VLLM_SAIL_{suffix}"]


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
def test_mega_moe_mma_type_is_lazy_and_checks_choices(monkeypatch, prefix):
    name = prefix + "_MEGA_MOE_MMA_TYPE"
    assert getattr(envs, name) == "fp8xfp4"
    for mode in ("fp8xfp4", "bf16xfp4", "fp4xfp4", "int8xint8"):
        monkeypatch.setenv(name, f" {mode.upper()} ")
        assert getattr(envs, name) == mode
    monkeypatch.setenv(name, "unsupported")
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize(
    "suffix,modes",
    [
        ("SCORES", ("v0", "v1", "v2", "v3")),
        ("SCORE_DECODE", ("v0", "v1", "v2")),
    ],
)
def test_step5_score_modes_are_lazy_and_check_choices(
    monkeypatch, prefix, suffix, modes
):
    sail = "VLLM_SAIL_STEP5_DSA_" + suffix
    ppu = "VLLM_PPU_STEP5_DSA_" + suffix
    name = prefix + "_STEP5_DSA_" + suffix
    assert getattr(envs, sail) == getattr(envs, ppu) == "v0"
    for mode in modes:
        monkeypatch.setenv(name, f" {mode.upper()} ")
        assert getattr(envs, sail) == getattr(envs, ppu) == mode
    for invalid in (("2" if suffix == "SCORES" else "1"), "invalid", "v4"):
        monkeypatch.setenv(name, invalid)
        with pytest.raises(ValueError, match=", ".join(modes)):
            getattr(envs, sail)
    if suffix == "SCORE_DECODE":
        monkeypatch.setenv(name, "v3")
        with pytest.raises(ValueError, match=name):
            getattr(envs, sail)
    monkeypatch.setenv(ppu, "v2")
    monkeypatch.setenv(sail, "")
    assert getattr(envs, sail) == "v0"
    monkeypatch.setenv(sail, "v1")
    assert getattr(envs, ppu) == "v1"


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
def test_prefill_backend_lazy_choices_and_precedence(monkeypatch, prefix):
    sail = "VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND"
    ppu = "VLLM_PPU_STEP5_DSA_PREFILL_BACKEND"
    assert getattr(envs, sail) == getattr(envs, ppu) == "flashinfer"
    for raw, expected in (
        ("NATIVE", "native"),
        ("FlashInfer", "flashinfer"),
        ("", "flashinfer"),
    ):
        monkeypatch.setenv(prefix + "_STEP5_DSA_PREFILL_BACKEND", raw)
        assert getattr(envs, sail) == getattr(envs, ppu) == expected
    monkeypatch.setenv(prefix + "_STEP5_DSA_PREFILL_BACKEND", " V023 ")
    with pytest.raises(ValueError, match="flashinfer, native"):
        _ = getattr(envs, sail)
    monkeypatch.setenv(ppu, "native")
    monkeypatch.setenv(sail, "")
    assert getattr(envs, ppu) == "flashinfer"
    monkeypatch.setenv(sail, "invalid")
    with pytest.raises(ValueError, match=sail):
        _ = getattr(envs, sail)


def test_step5_decode_score_mode_supports_release_choices_and_alias(monkeypatch):
    monkeypatch.setenv("VLLM_PPU_STEP5_DSA_SCORE_DECODE", "v1")
    assert envs.VLLM_SAIL_STEP5_DSA_SCORE_DECODE == "v1"
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    assert envs.VLLM_PPU_STEP5_DSA_SCORE_DECODE == "v2"
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v0")
    assert envs.VLLM_PPU_STEP5_DSA_SCORE_DECODE == "v0"


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize("raw,mode", [("0", "v0"), (" 1 ", "v1")])
def test_step5_prefill_score_modes_keep_legacy_bool_values(
    monkeypatch, prefix, raw, mode
):
    monkeypatch.setenv(prefix + "_STEP5_DSA_SCORES", raw)
    assert envs.VLLM_SAIL_STEP5_DSA_SCORES == mode
    assert envs.VLLM_PPU_STEP5_DSA_SCORES == mode


def test_step5_legacy_score_value_keeps_canonical_precedence(monkeypatch):
    monkeypatch.setenv("VLLM_PPU_STEP5_DSA_SCORES", "v1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "0")
    assert envs.VLLM_PPU_STEP5_DSA_SCORES == "v0"
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "1")
    assert envs.VLLM_SAIL_STEP5_DSA_SCORES == "v1"


@pytest.mark.parametrize("raw", ["0", "1"])
def test_decode_score_mode_does_not_accept_prefill_legacy_values(monkeypatch, raw):
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", raw)
    with pytest.raises(ValueError, match="VLLM_SAIL_STEP5_DSA_SCORE_DECODE"):
        _ = envs.VLLM_SAIL_STEP5_DSA_SCORE_DECODE


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize(
    "suffix",
    [
        "MEGA_ATTN_CACHE_WO_A",
        "MEGA_ATTN_INT8_WO_A",
        "MEGA_ATTN_INT_KV_PACKED",
        "MEGA_ATTN_DIRECT_INT_KV",
        "STEP5_FUSED_NORM",
        "STEP5_DSA_SCORE_COMPACT",
        "STEP5_DSA_SCORE_GROUPED",
        "STEP5_DSA_SCORE_DIRECT",
        "STEP5_DSA_SCORE_DIRECT_MTP",
        "STEP5_DSA_SCORE_MQA",
        "STEP5_DSA_SCORE_MQA_BQ",
        "STEP5_DSA_PREFILL_MULTI_QUERY",
        "STEP5_DSA_PREFILL_MULTI_QUERY_BQ",
        "STEP5_DSA_SCORE_TILE",
        "STEP5_DSA_SCORE_WORKERS",
        "STEP5_DSA_SCORE_WARPS",
        "STEP5_DSA_NATIVE_DEBUG",
        "STEP5_DSA_NATIVE_DEBUG_LIMIT",
        "STEP5_DSA_PREFILL_CUDA",
        "STEP5_DSA_SELECTOR_V2",
    ],
)
def test_removed_configuration_is_not_recognized(monkeypatch, prefix, suffix):
    name = prefix + "_" + suffix
    baseline = envs.snapshot()
    monkeypatch.setenv(name, "invalid")
    assert name not in dir(envs) and not envs.is_set(name)
    with pytest.raises(AttributeError, match=name):
        getattr(envs, name)
    assert envs.snapshot() == baseline


def test_removed_upstream_prefill_alias(monkeypatch):
    monkeypatch.setenv("VLLM_STEP5_DSA_PREFILL_CUDA", "1")
    assert not envs.is_set("VLLM_STEP5_DSA_PREFILL_CUDA")
    assert not envs.is_set("VLLM_SAIL_STEP5_DSA_PREFILL_PPU")
    assert envs.VLLM_SAIL_STEP5_DSA_PREFILL_PPU is False


@pytest.mark.parametrize("suffix", INT_DEFAULTS)
def test_integer_aliases_and_parsing(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    sail, ppu = f"VLLM_SAIL_{suffix}", f"VLLM_PPU_{suffix}"
    monkeypatch.setenv(ppu, "64")
    assert getattr(envs, sail) == 64
    monkeypatch.setenv(sail, " 32 ")
    assert getattr(envs, sail) == 32
    monkeypatch.setenv(sail, "")
    assert getattr(envs, sail) == INT_DEFAULTS[suffix]
    monkeypatch.setenv(sail, "many")
    with pytest.raises(ValueError, match=sail):
        _ = getattr(envs, sail)


@pytest.mark.parametrize("suffix", BOOL_DEFAULTS)
def test_boolean_aliases_are_lazy_and_sail_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    sail, ppu = f"VLLM_SAIL_{suffix}", f"VLLM_PPU_{suffix}"
    for raw, expected in (("1", True), ("0", False)):
        monkeypatch.setenv(ppu, raw)
        assert getattr(envs, sail) is expected
        assert getattr(envs, ppu) is expected
    monkeypatch.setenv(ppu, "1")
    for raw in ("0", "false", ""):
        monkeypatch.setenv(sail, raw)
        assert getattr(envs, sail) is False
        assert getattr(envs, ppu) is False
        assert envs.snapshot()[sail] is False
    monkeypatch.setenv(ppu, "0")
    monkeypatch.setenv(sail, "1")
    assert getattr(envs, sail) is True
    assert getattr(envs, ppu) is True
    monkeypatch.delenv(sail)
    assert getattr(envs, sail) is False


@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " On "])
def test_truthy_parsing(monkeypatch: pytest.MonkeyPatch, prefix: str, raw: str) -> None:
    monkeypatch.setenv(f"{prefix}_NVTX_PROFILE", raw)
    assert envs.VLLM_SAIL_NVTX_PROFILE is True


@pytest.mark.parametrize("suffix", BACKENDS)
def test_backend_aliases_and_precedence(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    sail, ppu = f"VLLM_SAIL_{suffix}", f"VLLM_PPU_{suffix}"
    for name in (ppu, sail):
        for raw, expected in (
            (" DeepGEMM ", "deepgemm"),
            ("ACEXT", "acext"),
            ("triton", "triton"),
        ):
            monkeypatch.setenv(name, raw)
            assert getattr(envs, sail) == expected
            assert getattr(envs, ppu) == expected
    monkeypatch.setenv(ppu, "deepgemm")
    for raw in ("", " "):
        monkeypatch.setenv(sail, raw)
        assert getattr(envs, sail) is None
        assert getattr(envs, ppu) is None
    monkeypatch.setenv(sail, "invalid")
    with pytest.raises(ValueError, match=sail):
        getattr(envs, ppu)
    monkeypatch.delenv(sail)
    monkeypatch.setenv(ppu, "invalid")
    with pytest.raises(ValueError, match=ppu):
        getattr(envs, sail)
    monkeypatch.setenv(sail, "acext")
    assert getattr(envs, sail) == "acext"


def test_oldest_nvtx_alias_has_lowest_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAIL_NVTX_PROFILE", "1")
    assert envs.VLLM_SAIL_NVTX_PROFILE is True
    assert envs.is_set("VLLM_SAIL_NVTX_PROFILE") is True
    monkeypatch.setenv("VLLM_PPU_NVTX_PROFILE", "0")
    assert envs.VLLM_SAIL_NVTX_PROFILE is False
    monkeypatch.setenv("VLLM_SAIL_NVTX_PROFILE", "1")
    assert envs.VLLM_PPU_NVTX_PROFILE is True


@pytest.mark.parametrize("suffix", ["USE_PLA", "MOE_BACKEND"])
@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
def test_is_set_recognizes_either_name_even_when_empty(
    monkeypatch: pytest.MonkeyPatch, suffix: str, prefix: str
) -> None:
    sail, ppu = f"VLLM_SAIL_{suffix}", f"VLLM_PPU_{suffix}"
    assert envs.is_set(sail) is False
    assert envs.is_set(ppu) is False
    monkeypatch.setenv(f"{prefix}_{suffix}", "")
    assert envs.is_set(sail) is True
    assert envs.is_set(ppu) is True


def test_topk_dump_directory_is_lazy_and_preserves_alias_precedence(monkeypatch):
    sail = "VLLM_SAIL_NVTX_DUMP_TOPK_DIR"
    ppu = "VLLM_PPU_NVTX_DUMP_TOPK_DIR"
    assert getattr(envs, sail) == ""
    monkeypatch.setenv(ppu, "/tmp/TopK data")
    assert getattr(envs, sail) == getattr(envs, ppu) == "/tmp/TopK data"
    for raw in ("", "/tmp/NewTopK"):
        monkeypatch.setenv(sail, raw)
        assert getattr(envs, sail) == getattr(envs, ppu) == raw
        assert envs.snapshot()[sail] == raw
    monkeypatch.delenv(sail)
    assert getattr(envs, sail) == "/tmp/TopK data"


def test_sdk_path_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert envs.PPU_SDK == "/usr/local/PPU_SDK"
    monkeypatch.setenv("PPU_SDK", "/opt/sail")
    assert envs.PPU_SDK == "/opt/sail"


def test_shared_upstream_variable_keeps_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DEEPEPLL_RECV_HOOK", "0")
    assert envs.VLLM_DEEPEPLL_RECV_HOOK is False
    assert envs.is_set("VLLM_DEEPEPLL_RECV_HOOK") is True


def test_step5_fork_variable_keeps_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert envs.VLLM_STEP5_INDEXER_FP8_AS_FP16 is False
    for mode in (1, 0, 1, 0):
        monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", str(mode))
        assert envs.VLLM_STEP5_INDEXER_FP8_AS_FP16 is bool(mode)
        assert envs.snapshot()["VLLM_STEP5_INDEXER_FP8_AS_FP16"] is bool(mode)
    assert envs.is_set("VLLM_STEP5_INDEXER_FP8_AS_FP16") is True
    assert "VLLM_PPU_STEP5_INDEXER_FP8_AS_FP16" not in dir(envs)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", False),
        ("false", False),
        ("no", False),
        ("off", False),
        ("0", False),
        ("true", True),
        ("YES", True),
        (" On ", True),
        ("1", True),
    ],
)
def test_step5_indexer_switch_preserves_boolean_spelling(monkeypatch, raw, expected):
    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", raw)
    assert envs.VLLM_STEP5_INDEXER_FP8_AS_FP16 is expected


@pytest.mark.parametrize("raw", ["2", "3", "-1", "1.0", "invalid"])
def test_step5_indexer_switch_non_truthy_values_are_false(monkeypatch, raw):
    """The original bool parser: non-truthy values do not enable FP16 storage."""
    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", raw)
    assert envs.VLLM_STEP5_INDEXER_FP8_AS_FP16 is False


def test_choice_helper_supports_unregistered_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    getter = envs._choice("TEST_SAIL_CHOICE", None, ("alpha", "beta"))
    monkeypatch.setenv("TEST_SAIL_CHOICE", "BeTa")
    assert getter() == "beta"
    monkeypatch.setenv("TEST_SAIL_CHOICE", "gamma")
    with pytest.raises(ValueError, match="TEST_SAIL_CHOICE"):
        getter()


def test_dir_lists_resolvable_names_and_unknown_attributes_raise() -> None:
    assert set(envs.environment_variables).issubset(dir(envs))
    assert "VLLM_PPU_NVTX_PROFILE" in dir(envs)
    for name in dir(envs):
        getattr(envs, name)
    with pytest.raises(AttributeError, match="VLLM_SAIL_UNKNOWN"):
        _ = envs.VLLM_SAIL_UNKNOWN


def _load_gdn_functions(relative_path, names, namespace):
    """Execute only the selected original function bodies, without device imports or bypassing device-test gates."""
    path = Path(__file__).parents[2] / relative_path
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == set(names)
    for node in functions:
        node.decorator_list = []
    future = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=[*future, *functions], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


@pytest.mark.parametrize(
    "raw,expected",
    [(None, True), ("1", True), ("0", False), ("true", True), ("false", False)],
)
def test_gdn_e2e_env_cases_ignore_inherited_ci_environment(monkeypatch, raw, expected):
    name = "test_ppu_pla_env_resolution"
    namespace = {"envs": envs}
    _load_gdn_functions("tests/e2e/gdn/test_gdn_pla_prefill.py", [name], namespace)
    monkeypatch.setenv("VLLM_SAIL_USE_PLA", "1")
    monkeypatch.setenv("VLLM_PPU_USE_PLA", "0")
    namespace[name](monkeypatch, raw, expected)


@pytest.mark.parametrize(
    "name",
    [
        "test_resolver_disabled_by_env",
        "test_resolver_skips_non_ppu",
        "test_resolver_enabled_on_ppu",
        "test_resolver_tolerates_missing_pla",
        "test_resolver_honors_env_after_resolution",
    ],
)
def test_gdn_prefill_e2e_resolver_stubs_match_production(monkeypatch, name):
    """Execute real resolver bodies and E2E stubs without simulating numerical kernels."""
    resolver = types.ModuleType("_gdn_prefill_env_test")
    resolver.__dict__.update(
        envs=envs,
        current_platform=SimpleNamespace(is_ppu=lambda: True),
        _lock=threading.Lock(),
        _resolved=False,
        _chunk_fwd_fn=None,
        _supported_head_configs=frozenset(),
        logger=SimpleNamespace(warning_once=lambda *a: None, info_once=lambda *a: None),
    )
    _load_gdn_functions(
        "vllm_sail/attention/pla_prefill.py",
        [
            "_resolve_sail_cuda_pla_prefill",
            "get_sail_cuda_pla_prefill_fwd",
            "get_sail_cuda_pla_prefill_head_configs",
        ],
        resolver.__dict__,
    )
    namespace = dict(
        sail_cuda_pla_prefill=resolver,
        SimpleNamespace=SimpleNamespace,
        types=types,
        sys=sys,
        HV=8,
        HK=4,
    )
    _load_gdn_functions(
        "tests/e2e/gdn/test_gdn_pla_prefill.py",
        ["_install_fake_pla", "_stub_resolver_env", name],
        namespace,
    )
    if name == "test_resolver_tolerates_missing_pla":
        # Devices may have cached PLA submodules; blocking only the parent cannot simulate a missing package.
        namespace["_install_fake_pla"](monkeypatch)
    namespace[name](monkeypatch)


@pytest.mark.parametrize(
    "name", ["VLLM_SAIL_KPOOL_DECODE_LOGITS", "VLLM_PPU_KPOOL_DECODE_LOGITS"]
)
def test_kpool_accepts_both_decode_logits_backends(monkeypatch, name):
    """``paged`` is the restored default and ``non_paged`` an explicit opt-in."""
    monkeypatch.delenv("VLLM_SAIL_KPOOL_DECODE_LOGITS", raising=False)
    monkeypatch.delenv("VLLM_PPU_KPOOL_DECODE_LOGITS", raising=False)
    for backend in ("non_paged", "paged"):
        monkeypatch.setenv(name, backend)
        assert envs.VLLM_SAIL_KPOOL_DECODE_LOGITS == backend
    monkeypatch.setenv(name, "dense")
    with pytest.raises(ValueError, match="Expected one of non_paged, paged"):
        _ = envs.VLLM_SAIL_KPOOL_DECODE_LOGITS


@pytest.mark.parametrize("name", ["VLLM_SAIL_QSA_KERNEL", "VLLM_PPU_QSA_KERNEL"])
def test_qsa_kernel_rejects_unknown_value(monkeypatch, name):
    """A typo must fail loudly, not silently select the Triton kernel."""
    monkeypatch.delenv("VLLM_SAIL_QSA_KERNEL", raising=False)
    monkeypatch.delenv("VLLM_PPU_QSA_KERNEL", raising=False)
    monkeypatch.setenv(name, "fa3")
    with pytest.raises(ValueError, match="Expected one of auto, cuda, triton"):
        _ = envs.VLLM_SAIL_QSA_KERNEL


@pytest.mark.parametrize(
    "raw,expected", [("CUDA", "cuda"), (" triton ", "triton"), ("Auto", "auto")]
)
def test_qsa_kernel_normalizes_case_and_space(monkeypatch, raw, expected):
    monkeypatch.setenv("VLLM_SAIL_QSA_KERNEL", raw)
    assert envs.VLLM_SAIL_QSA_KERNEL == expected


def test_qsa_kernel_sail_name_wins_over_ppu_alias(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_QSA_KERNEL", "cuda")
    monkeypatch.setenv("VLLM_PPU_QSA_KERNEL", "triton")
    assert envs.VLLM_SAIL_QSA_KERNEL == "cuda"
    assert envs.VLLM_PPU_QSA_KERNEL == "cuda"


def test_candidate_upstream_commit_requires_exact_40_hex_sha(monkeypatch):
    sha_a = "8b10bda57ceab3a741d2fb3718af48cef691023e"
    sha_b = "5df63a7203cdb9328d824a27b682e77c7b9928be"
    assert envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT is None
    assert not envs.is_set("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT")
    monkeypatch.setenv("VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT", f"  {sha_a}  ")
    assert envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT == sha_a
    monkeypatch.setenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", sha_b)
    assert envs.VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT == sha_b
    for invalid in (
        "",
        " ",
        "\t\n",
        "*",
        "true",
        "1",
        "main",
        "8b10bda",
        "A" * 40,
        "g" * 40,
    ):
        monkeypatch.setenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", invalid)
        with pytest.raises(ValueError, match="VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT"):
            _ = envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT
    monkeypatch.delenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT")
    for empty_alias in ("", "   "):
        monkeypatch.setenv("VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT", empty_alias)
        with pytest.raises(ValueError, match="VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT"):
            _ = envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT


def test_env_specs_cover_all_variables_and_match_defaults() -> None:
    names = [spec.name for spec in envs.ENVIRONMENT_SPECS]
    assert len(names) == len(set(names))
    assert set(names) == set(envs.environment_variables)
    assert set(names) == set(envs.environment_specs)
    for spec in envs.ENVIRONMENT_SPECS:
        assert spec.section.strip(), f"{spec.name} is missing a doc section"
        assert spec.description.strip(), f"{spec.name} is missing a doc description"
        assert envs.aliases_of(spec.name) == spec.aliases
        for alias in spec.aliases:
            assert envs.aliases_of(alias) == spec.aliases
        # Hardware-dependent defaults are declared as callables.
        expected = spec.default() if callable(spec.default) else spec.default
        assert spec.getter() == expected


def test_environment_reference_covers_all_declared_variables(monkeypatch) -> None:
    from tools import render_env_docs

    rendered = render_env_docs.render()
    rows = [
        line.split(" | ", 2)[0]
        for line in rendered.splitlines()
        if line.startswith("| `")
    ]
    assert sorted(rows) == sorted(f"| `{name}`" for name in envs.environment_specs)
    for name in envs.environment_specs:
        monkeypatch.setenv(name, "local-value-must-not-be-published")
    assert render_env_docs.render() == rendered
