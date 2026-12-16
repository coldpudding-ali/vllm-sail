# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from vllm_sail import envs
from vllm_sail.models.step5.expert_layout import (
    build_ep64_layout,
    build_replica_table,
    sync_static_metadata,
    validate_static_experts_config,
)


def config(**overrides):
    target = NS(
        hf_config=NS(model_type="step5", architectures=["Step5ForCausalLM"]),
        hf_text_config=NS(moe_num_experts=352),
        quantization="mxfp4",
        enable_sleep_mode=False,
    )
    result = NS(
        model_config=target,
        parallel_config=NS(
            tensor_parallel_size=4,
            data_parallel_size=16,
            data_parallel_size_local=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            enable_dbo=False,
            use_ubatching=False,
            all2all_backend="deepep_low_latency",
            eplb_config=NS(num_redundant_experts=0),
        ),
        kernel_config=NS(moe_backend="deep_gemm_mega_moe"),
        aux_output_config=NS(enable_return_routed_experts=False),
        speculative_config=None,
    )
    for key, value in overrides.items():
        setattr(result.parallel_config, key, value)
    return result


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32")
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp4xfp4")


def test_ep64_layout_covers_all_logical_experts():
    layout = build_ep64_layout()
    assert len(layout) == 384
    assert layout[:12] == (0, 32, 33, 34, 35, 36, 1, 37, 38, 39, 40, 41)
    assert layout[-6:] == (31, 347, 348, 349, 350, 351)
    counts = Counter(layout)
    assert set(counts) == set(range(352))
    assert [counts[i] for i in range(32)] == [2] * 32
    assert [counts[i] for i in range(32, 352)] == [1] * 320


def test_replica_table_preserves_logical_ids_and_separates_ranks():
    layout = build_ep64_layout()
    table = build_replica_table(layout)
    assert table[0] == (0, 192)
    assert table[31] == (186, 378)
    assert table[351] == (383, 383)
    for logical_id, (a, b) in enumerate(table):
        assert layout[a] == layout[b] == logical_id
        assert (b // 6 - a // 6) == (32 if logical_id < 32 else 0)


def test_static_experts_default_and_alias_precedence(monkeypatch):
    name = "STEP5_STATIC_REDUNDANT_EXPERTS"
    monkeypatch.delenv(f"VLLM_SAIL_{name}", raising=False)
    monkeypatch.delenv(f"VLLM_PPU_{name}", raising=False)
    assert getattr(envs, f"VLLM_SAIL_{name}") == 0
    monkeypatch.setenv(f"VLLM_PPU_{name}", "32")
    assert getattr(envs, f"VLLM_SAIL_{name}") == 32
    monkeypatch.setenv(f"VLLM_SAIL_{name}", "0")
    assert getattr(envs, f"VLLM_PPU_{name}") == 0
    monkeypatch.setenv(f"VLLM_SAIL_{name}", "1")
    with pytest.raises(ValueError):
        getattr(envs, f"VLLM_SAIL_{name}")


def test_valid_static_config(enabled):
    assert validate_static_experts_config(config()) is True


@pytest.mark.parametrize(
    "changes",
    [
        {"tensor_parallel_size": 8},
        {"data_parallel_size": 8},
        {"data_parallel_size_local": 1},
        {"pipeline_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        {"decode_context_parallel_size": 2},
        {"enable_expert_parallel": False},
        {"enable_eplb": True},
        {"enable_dbo": True},
        {"all2all_backend": "allgather_reducescatter"},
        {"eplb_config": NS(num_redundant_experts=32)},
    ],
)
def test_reject_unsupported_static_topology(enabled, changes):
    with pytest.raises(ValueError):
        validate_static_experts_config(config(**changes))


@pytest.mark.parametrize(
    "field,value",
    [
        ("quantization", "fp8"),
        ("enable_sleep_mode", True),
    ],
)
def test_reject_unsupported_static_model(enabled, field, value):
    vc = config()
    setattr(vc.model_config, field, value)
    with pytest.raises(ValueError):
        validate_static_experts_config(vc)


def test_gate_does_not_silently_ignore_wrong_backend_or_model(enabled):
    vc = config()
    vc.kernel_config.moe_backend = "auto"
    with pytest.raises(ValueError):
        validate_static_experts_config(vc)
    vc = config()
    vc.model_config.hf_config.model_type = "deepseek_v4"
    vc.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    with pytest.raises(ValueError):
        validate_static_experts_config(vc)
    vc = config()
    vc.aux_output_config.enable_return_routed_experts = True
    with pytest.raises(ValueError):
        validate_static_experts_config(vc)


def test_matching_mtp_draft_uses_target_config(enabled):
    vc = config()
    target = vc.model_config
    draft = NS(
        hf_config=NS(model_type="step5_mtp", architectures=["Step5MTP"]),
        hf_text_config=NS(),
        enable_sleep_mode=False,
    )
    vc.speculative_config = NS(target_model_config=target, draft_model_config=draft)
    vc.model_config = draft
    assert validate_static_experts_config(vc)
    vc.speculative_config = None
    with pytest.raises(ValueError):
        validate_static_experts_config(vc)


@pytest.mark.parametrize("wrapped", [False, True])
def test_static_metadata_matches_actual_expert_allocation(wrapped):
    fields = NS(num_experts=384, num_local_experts=6, num_logical_experts=352)
    routed = NS(moe_config=fields) if wrapped else fields
    outer = NS(ep_size=64, experts=NS(routed_experts=routed), enable_eplb=False)
    sync_static_metadata(outer)
    assert (outer.n_routed_experts, outer.n_logical_experts) == (352, 352)
    assert (
        outer.n_physical_experts,
        outer.n_local_physical_experts,
        outer.n_redundant_experts,
    ) == (384, 6, 32)
    assert outer.enable_eplb is False
    fields.num_experts = 352
    with pytest.raises(ValueError):
        sync_static_metadata(outer)


def test_platform_entry_rejects_static_backend_before_runtime_setup(enabled, modules):
    from tests.support.source import function

    modules("vllm_sail.ops")
    modules(
        "vllm_sail.models.deepseek_v41.config",
        normalize_expert_dtype=lambda vc: None,
        uses_int8_w8a8=lambda vc: False,
    )
    apply = function(
        "vllm_sail/platform.py", "PPUPlatform.apply_config_platform_defaults", {}
    )
    vc = config()
    vc.kernel_config.moe_backend = "auto"
    with pytest.raises(ValueError, match="MegaMoE"):
        apply(NS(), vc)
    vc = config()
    with pytest.raises(ValueError, match=r"PPU compute capability >= 8\.9"):
        apply(NS(has_device_capability=lambda capability: False), vc)


def test_disabled_static_config_leaves_other_models_alone(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "0")
    assert validate_static_experts_config(NS()) is False
