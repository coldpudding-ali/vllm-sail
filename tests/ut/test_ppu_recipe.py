# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI_DIR = ROOT / "scripts" / "ci"
RECIPES_DIR = ROOT / "tests" / "ppu" / "recipes"
POLICY_DIR = ROOT / "tests" / "ppu" / "policy"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ppu_recipe = _load_module("ppu_recipe", CI_DIR / "ppu_recipe.py")
ppu_recipe_runner = _load_module("ppu_recipe_runner", CI_DIR / "ppu_recipe_runner.py")
ppu_e2e_select = _load_module("ppu_e2e_select", CI_DIR / "ppu_e2e_select.py")


@pytest.mark.parametrize(
    "returncode,last_line,error",
    [
        (None, "", None),
        (None, "EngineCore failed to start", "fatal error in vllm serve log"),
        (1, "", "vllm serve exited with code 1"),
    ],
)
def test_recipe_readiness_after_optional_backend_import_warning(
    tmp_path, monkeypatch, returncode, last_line, error
):
    log = tmp_path / "serve.log"
    log.write_text(
        "Module mooncake.ep was found but failed to import\n"
        "Traceback (most recent call last):\n"
        "ImportError: Mooncake EP was not built against this torch version.\n"
        + last_line
    )
    proc = SimpleNamespace(poll=lambda: returncode, returncode=returncode)
    probes = []

    def probe(port, served_name):
        probes.append((port, served_name))
        return len(probes) == 2

    monkeypatch.setattr(ppu_recipe_runner, "_probe_ready", probe)
    monkeypatch.setattr(ppu_recipe_runner.time, "sleep", lambda _: None)
    kwargs = dict(port=9985, expected_served_name="this-run", timeout=3)
    if error:
        with pytest.raises(RuntimeError, match=error):
            ppu_recipe_runner._wait_server_ready(proc, log, **kwargs)
        assert not probes
    else:
        ppu_recipe_runner._wait_server_ready(proc, log, **kwargs)
        assert probes == [(9985, "this-run")] * 2


def _parse_sample_kv_transfer_config(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid json: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("kv-transfer-config must be a JSON object")
    allowed = {
        "kv_connector",
        "engine_id",
        "kv_buffer_device",
        "kv_role",
        "kv_port",
        "kv_connector_extra_config",
        "kv_connector_module_path",
        "enable_permute_local_kv",
        "kv_load_failure_policy",
    }
    extra = sorted(set(parsed) - allowed)
    if extra:
        raise argparse.ArgumentTypeError(
            f"unexpected KVTransferConfig fields: {', '.join(extra)}"
        )
    if "kv_port" in parsed and type(parsed["kv_port"]) is not int:
        raise argparse.ArgumentTypeError(
            f"kv_port must be int, got {type(parsed['kv_port']).__name__}"
        )
    if parsed.get("kv_role") not in {None, "kv_producer", "kv_consumer", "kv_both"}:
        raise argparse.ArgumentTypeError(f"invalid kv_role: {parsed.get('kv_role')!r}")
    if "kv_connector_extra_config" in parsed and not isinstance(
        parsed["kv_connector_extra_config"], dict
    ):
        raise argparse.ArgumentTypeError("kv_connector_extra_config must be dict")
    return parsed


def _sample_vllm_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vllm serve")
    parser.add_argument("model_tag")
    parser.add_argument("--served-model-name")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--pipeline-parallel-size", type=int)
    parser.add_argument("--prefill-context-parallel-size", type=int)
    parser.add_argument("--data-parallel-size", type=int)
    parser.add_argument("--data-parallel-size-local", type=int)
    parser.add_argument("--data-parallel-rank", type=int)
    parser.add_argument("--data-parallel-start-rank", type=int)
    parser.add_argument("--data-parallel-address")
    parser.add_argument("--data-parallel-rpc-port", type=int)
    parser.add_argument("--data-parallel-supervisor-port", type=int, default=9256)
    parser.add_argument("--data-parallel-backend", default="mp")
    parser.add_argument("--distributed-executor-backend")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--api-server-count", type=int)
    parser.add_argument("--grpc", action="store_true")
    parser.add_argument("--grpc-port", type=int)
    parser.add_argument("--uds")
    parser.add_argument("--ssl-keyfile")
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-ca-certs")
    parser.add_argument("--device-ids")
    parser.add_argument("--runner")
    parser.add_argument("--convert")
    parser.add_argument("--task")
    parser.add_argument("--api-key")
    parser.add_argument("--skip-tokenizer-init", action=argparse.BooleanOptionalAction)
    parser.add_argument("--tokens-only", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--data-parallel-external-lb", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--data-parallel-hybrid-lb", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--data-parallel-multi-port-external-lb", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--enable-expert-parallel", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--disable-expert-parallel", action="store_true")
    parser.add_argument("--all2all-backend")
    parser.add_argument("--nnodes", type=int)
    parser.add_argument("--node-rank", type=int)
    parser.add_argument("--master-addr")
    parser.add_argument("--master-port", type=int)
    parser.add_argument("--kv-transfer-config", type=_parse_sample_kv_transfer_config)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--max-model-len")
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--limit-mm-per-prompt")
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--distributed-timeout-seconds", type=int)
    parser.add_argument("--cpu-distributed-timeout-seconds", type=int)
    parser.add_argument("--enable-auto-tool-choice", action="store_true")
    parser.add_argument("--tool-call-parser")
    parser.add_argument("--tokenizer-mode")
    parser.add_argument("--reasoning-parser")
    parser.add_argument("--reasoning-config")
    parser.add_argument("--speculative-config")
    parser.add_argument("--attention-config")
    parser.add_argument("--kernel-config", type=json.loads)
    parser.add_argument("--compilation-config")
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--no-enable-prefix-caching", action="store_true")
    parser.add_argument("--load-format")
    parser.add_argument("--hf-overrides")
    return parser


def _yaml_files() -> list[Path]:
    return sorted(
        p
        for p in (ROOT / "tests" / "ppu").rglob("*.yaml")
        if not p.name.startswith(".")
    )


def test_checked_in_recipes_and_policies_validate_cleanly() -> None:
    files = _yaml_files()
    assert files
    full_report = ppu_recipe.validate_paths(files, vllm_parser_mode="skip")
    assert len(full_report["validated_files"]) == len(files)
    assert full_report["checked_combinations"] >= 35
    # The CPU stub covers the pilot flags. The runtime parser validates new recipes.
    report = ppu_recipe.validate_paths(
        [
            RECIPES_DIR / "zai-org" / "GLM-5.3.yaml",
            RECIPES_DIR / "zai-org" / "GLM-5.3-Flash.yaml",
            RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Flash.yaml",
            RECIPES_DIR / "moonshotai" / "Kimi-K2.6.yaml",
        ],
        vllm_parser_mode="required",
        parser=_sample_vllm_parser(),
    )
    assert report["parser_checked"] is True
    assert report["checked_combinations"] >= 18
    assert report["checked_flag_sets"] >= 20


def test_glm53_flash_tp2_recipe_contract_and_default_fast_sanity() -> None:
    recipe = RECIPES_DIR / "zai-org" / "GLM-5.3-Flash.yaml"
    policy = POLICY_DIR / "models" / "glm-5.3-flash.yaml"
    resolved = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved["ppu_count"] == 2
    assert resolved["hardware"] == "zhenwu_m890"
    assert resolved["precision"] == "mxfp4"
    assert resolved["hf_model_id"] == (
        "T-HEAD/GLM-5.3-Flash-MoE-Quant-W-MXFP4-A-MXFP4-"
        "Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )
    assert resolved["golden_model_key"] == "glm_5_3_flash_mxfp4"
    flags = {
        flag: value
        for flag, value, _ in ppu_recipe._parse_flag_entries(resolved["flags"])
    }
    assert flags["--tensor-parallel-size"] == "2"
    assert flags["--block-size"] == "256"
    assert flags["--max-model-len"] == "16384"
    assert flags["--tool-call-parser"] == "glm47"
    assert flags["--reasoning-parser"] == "glm45"
    assert flags["--distributed-timeout-seconds"] == "3600"
    assert flags["--cpu-distributed-timeout-seconds"] == "3600"
    assert json.loads(flags["--limit-mm-per-prompt"]) == {"image": 0, "video": 0}
    assert "--enable-auto-tool-choice" in flags
    assert "--enable-prefix-caching" in flags
    assert "--speculative-config" not in flags
    fast = ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    assert any(
        item["key"] == "glm-5.3-flash" and item["ppu_count"] == 2 for item in fast
    )


def test_resolve_glm53_matches_catalog_and_supports_presets() -> None:
    recipe = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    policy = POLICY_DIR / "models" / "glm-5.3.yaml"
    decode_policy = POLICY_DIR / "models" / "glm-5.3-decode.yaml"

    resolved_ms = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved_ms["ppu_count"] == 4
    assert resolved_ms["preset"] == "prefill"
    assert resolved_ms["hardware"] == "zhenwu_m890"
    assert resolved_ms["precision"] == "mxfp4"
    assert resolved_ms["runtime_env"] == {"VLLM_SERVER_DEV_MODE": "1"}
    assert resolved_ms["flags"][:-1] == [
        "--trust-remote-code",
        "--tensor-parallel-size",
        "4",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.9",
        "--distributed-timeout-seconds",
        "3600",
        "--cpu-distributed-timeout-seconds",
        "3600",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "glm47",
        "--reasoning-parser",
        "glm47",
    ]
    assert resolved_ms["flags"][-1] == "--enable-prefix-caching"
    assert "--speculative-config" not in resolved_ms["flags"]

    resolved_fs = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity"
    )
    assert resolved_fs["preset"] == "prefill"
    assert "--load-format" in resolved_fs["flags"]
    assert "dummy" in resolved_fs["flags"]
    assert resolved_fs["layer_override"] == "auto"
    assert "--hf-overrides" not in resolved_fs["flags"]

    resolved_fs_7l = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity", layer_override=7
    )
    idx_ov = resolved_fs_7l["flags"].index("--hf-overrides")
    assert json.loads(resolved_fs_7l["flags"][idx_ov + 1]) == {"num_hidden_layers": 7}
    assert resolved_fs_7l["config_digest"] != resolved_fs["config_digest"]

    resolved_fs_full = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity", layer_override=None
    )
    assert "--hf-overrides" not in resolved_fs_full["flags"]
    assert resolved_fs_full["config_digest"] != resolved_fs["config_digest"]
    assert resolved_fs_full["config_digest"] != resolved_fs_7l["config_digest"]

    # Single-node TP8 decode with MTP
    resolved_decode = ppu_recipe.resolve_recipe(
        recipe, policy_path=decode_policy, tier="fast_sanity"
    )
    assert resolved_decode["ppu_count"] == 8
    assert resolved_decode["preset"] == "decode"
    assert resolved_decode["enabled_features"] == [
        "tool_calling",
        "reasoning",
        "spec_decoding",
    ]
    idx_tp = resolved_decode["flags"].index("--tensor-parallel-size")
    assert resolved_decode["flags"][idx_tp + 1] == "8"
    idx_spec = resolved_decode["flags"].index("--speculative-config")
    assert json.loads(resolved_decode["flags"][idx_spec + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }

    # Multi-node 4x8 DP32+EP decode_ep preset
    resolved_ep = ppu_recipe.resolve_recipe(recipe, preset="decode_ep")
    assert resolved_ep["ppu_count"] == 32
    assert resolved_ep["topology"] == {
        "kind": "multi_node_ep",
        "nodes": 4,
        "devices_per_node": 8,
    }
    assert "--tensor-parallel-size" not in resolved_ep["flags"]
    assert "--enable-expert-parallel" in resolved_ep["flags"]
    assert "{master_addr}" in resolved_ep["flags"]
    assert "{node_rank}" in resolved_ep["flags"]
    assert resolved_ep["server_env"]["HGGC_EMBEDDED_COPY_THRESHOLD"] == "0x10000"

    # Paired Mooncake PD disagg presets (wired to actual pinned MooncakeConnector runtime settings)
    for slot, expected_role, expected_kv_role in (
        ("pd_prefill", "prefill", "kv_producer"),
        ("pd_decode", "decode", "kv_consumer"),
    ):
        res_pd = ppu_recipe.resolve_recipe(recipe, preset=slot)
        assert res_pd["ppu_count"] == 8
        assert res_pd["topology"]["kind"] == "pd_disagg"
        assert res_pd["topology"]["role"] == expected_role
        kv_idx = res_pd["flags"].index("--kv-transfer-config")
        kv_cfg = json.loads(res_pd["flags"][kv_idx + 1])
        assert kv_cfg["kv_connector"] == "MooncakeConnector"
        assert kv_cfg["kv_role"] == expected_kv_role
        assert "kv_port" not in kv_cfg
        assert "kv_ip" not in kv_cfg["kv_connector_extra_config"]
        assert kv_cfg["kv_connector_extra_config"]["device_name"] == "{ib_devices}"
        assert res_pd["server_env"]["VLLM_HOST_IP"] == "{kv_ip}"
        if expected_role == "prefill":
            assert res_pd["server_env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "{kv_port}"
        else:
            assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in res_pd["server_env"]

    # Multi-variant asset and hardware overrides (fp8 on 890P, synthetic w8a8_int8 on 810E)
    resolved_fp8 = ppu_recipe.resolve_recipe(recipe, variant="fp8", preset="prefill")
    assert resolved_fp8["hardware"] == "zhenwu_m890"
    assert resolved_fp8["precision"] == "fp8"
    assert resolved_fp8["ppu_count"] == 8
    assert resolved_fp8["hf_model_id"] == "zai-org/GLM-5.3"
    assert resolved_fp8["served_name"] == "glm-5.3-fp8"

    synth_int8_doc = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    synth_int8_doc["variants"]["w8a8_int8"] = {
        "precision": "w8a8_int8",
        "hardware": "zhenwu_810e",
        "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
        "assets": {"model": "glm-5.3-w8a8-int8", "tokenizer": "glm-5.3-w8a8-int8"},
        "hf_model_id": "zai-org/GLM-5.3",
        "golden_model_key": "glm_5_3_w8a8_int8",
        "served_name": "glm-5.3-w8a8-int8",
        "extra_args": ["--tensor-parallel-size", "16"],
        "extra_env": {},
    }
    resolved_int8 = ppu_recipe._resolve_recipe_from_doc(
        synth_int8_doc,
        recipe_label="synth_glm_int8",
        variant="w8a8_int8",
        preset="prefill",
    )
    assert resolved_int8["hardware"] == "zhenwu_810e"
    assert resolved_int8["precision"] == "w8a8_int8"
    assert resolved_int8["ppu_count"] == 16
    assert resolved_int8["hf_model_id"] == "zai-org/GLM-5.3"
    idx_mem = resolved_int8["flags"].index("--gpu-memory-utilization")
    assert resolved_int8["flags"][idx_mem + 1] == "0.95"


def test_resolve_dsv4_matches_catalog_and_dpep_preset() -> None:
    recipe = RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Flash.yaml"
    policy = POLICY_DIR / "models" / "deepseek-v4-flash.yaml"
    resolved_default = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved_default["ppu_count"] == 8
    assert resolved_default["flags"] == [
        "--tensor-parallel-size",
        "8",
        "--gpu-memory-utilization",
        "0.9",
        "--max-model-len",
        "16384",
        "--trust-remote-code",
        "--seed",
        "0",
        "--enable-prefix-caching",
    ]

    resolved_dpep = ppu_recipe.resolve_recipe(
        recipe, preset="dp_ep_low_latency", cache="disabled"
    )
    assert resolved_dpep["ppu_count"] == 8
    assert resolved_dpep["server_env"] == {"VLLM_ENGINE_READY_TIMEOUT_S": "6000"}
    assert "--tensor-parallel-size" not in resolved_dpep["flags"]
    assert "--seed" not in resolved_dpep["flags"]
    assert "--data-parallel-size" in resolved_dpep["flags"]
    assert "--no-enable-prefix-caching" in resolved_dpep["flags"]
    assert "--enable-prefix-caching" not in resolved_dpep["flags"]


def test_resolve_minimax_fp8_recipe_and_golden_contract() -> None:
    recipe = RECIPES_DIR / "MiniMaxAI" / "MiniMax-M3.yaml"
    policy = POLICY_DIR / "models" / "minimax-m3.yaml"
    policy_doc = ppu_recipe._load_yaml(policy)
    # The shared recipe also carries the MXFP4 variant, so the FP8 policy has to
    # pin the default variant explicitly instead of inheriting whatever is first.
    assert policy_doc["variant"] == "default"
    resolved_ms = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved_ms["variant"] == "default"
    assert resolved_ms["ppu_count"] == 8
    assert resolved_ms["precision"] == "fp8"
    assert resolved_ms["hf_model_id"] == (
        "T-HEAD/MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )
    assert resolved_ms["golden_model_key"] == "minimax-m3-fp8"
    assert (
        resolved_ms["served_name"] == "MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )
    assert resolved_ms["runtime_env"] == {"VLLM_SERVER_DEV_MODE": "1"}
    # Serving capability checks are separate from the Nightly golden accuracy gate.
    flags = resolved_ms["flags"]
    assert flags[flags.index("--tensor-parallel-size") + 1] == "8"
    assert flags[flags.index("--kv-cache-dtype") + 1] == "fp8"
    assert flags[flags.index("--block-size") + 1] == "128"
    assert flags[flags.index("--tool-call-parser") + 1] == "minimax_m3"
    assert flags[flags.index("--reasoning-parser") + 1] == "minimax_m3"
    assert flags[flags.index("--distributed-timeout-seconds") + 1] == "3600"
    assert flags[flags.index("--cpu-distributed-timeout-seconds") + 1] == "3600"
    assert "--enable-prefix-caching" in flags
    assert "--no-enable-prefix-caching" not in flags

    golden_path = (
        ROOT
        / "tests"
        / "e2e"
        / "models"
        / "_golden"
        / "accuracy_minimax-m3-fp8_890p.json"
    )
    golden = json.loads(golden_path.read_text())
    model_sanity = policy_doc["tiers"]["model_sanity"]["stages"]
    stages = {stage["id"]: stage for stage in model_sanity}
    assert stages["eval-gsm8k"]["generation"] == golden["generation"]

    resolved_fs = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity"
    )
    assert resolved_fs["ppu_count"] == 8
    assert resolved_fs["dummy_weights"] is True
    assert resolved_fs["layer_override"] == "auto"
    assert "--load-format" in resolved_fs["flags"]
    assert "dummy" in resolved_fs["flags"]
    assert "--hf-overrides" not in resolved_fs["flags"]


@pytest.mark.parametrize(
    (
        "slug",
        "recipe_rel",
        "hf_model_id",
        "golden_key",
        "tool_parser",
        "reasoning_parser",
        "extra_flags",
        "expected_env",
    ),
    [
        (
            "minimax-m3.1-flash",
            "MiniMaxAI/MiniMax-M3.1-Flash.yaml",
            "T-HEAD/MiniMax-M3.1-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken",
            "minimax-m3.1-flash-fp8",
            "minimax_m3",
            "minimax_m3",
            {"--block-size": "128", "--kv-cache-dtype": "fp8"},
            {},
        ),
        (
            "step-5-preview",
            "stepfun-ai/Step-5-Preview.yaml",
            "T-HEAD/Step-5-Preview-MoE-Quant-W-FP8-PerChannel-A-FP8-PerToken",
            "step-5-preview-fp8",
            "step5",
            "step5",
            {},
            {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"},
        ),
    ],
)
def test_resolve_new_tp8_fp8_recipes_and_golden_contracts(
    slug: str,
    recipe_rel: str,
    hf_model_id: str,
    golden_key: str,
    tool_parser: str,
    reasoning_parser: str,
    extra_flags: dict[str, str],
    expected_env: dict[str, str],
) -> None:
    recipe = RECIPES_DIR / recipe_rel
    policy = POLICY_DIR / "models" / f"{slug}.yaml"
    policy_doc = ppu_recipe._load_yaml(policy)

    resolved_ms = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved_ms["ppu_count"] == 8
    assert resolved_ms["hf_model_id"] == hf_model_id
    assert resolved_ms["golden_model_key"] == golden_key
    assert resolved_ms["server_env"] == expected_env
    assert resolved_ms["runtime_env"] == {"VLLM_SERVER_DEV_MODE": "1"}

    flags = resolved_ms["flags"]
    assert flags[flags.index("--tensor-parallel-size") + 1] == "8"
    assert flags[flags.index("--gpu-memory-utilization") + 1] == "0.9"
    assert flags[flags.index("--max-model-len") + 1] == "16384"
    assert flags[flags.index("--tool-call-parser") + 1] == tool_parser
    assert flags[flags.index("--reasoning-parser") + 1] == reasoning_parser
    for flag, value in extra_flags.items():
        assert flags[flags.index(flag) + 1] == value
    assert "--enable-auto-tool-choice" in flags
    assert "--enable-prefix-caching" in flags
    assert "--no-enable-prefix-caching" not in flags

    golden_path = (
        ROOT
        / "tests"
        / "e2e"
        / "models"
        / "_golden"
        / f"accuracy_{golden_key}_890p.json"
    )
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert golden["model"] == golden_key
    assert golden["checkpoint"] == hf_model_id
    assert golden["checkpoint_tail"] == hf_model_id
    stages = {
        stage["id"]: stage for stage in policy_doc["tiers"]["model_sanity"]["stages"]
    }
    assert stages["eval-gsm8k"]["generation"] == golden["generation"]

    resolved_fs = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity"
    )
    assert resolved_fs["ppu_count"] == 8
    assert resolved_fs["dummy_weights"] is True
    assert resolved_fs["layer_override"] == "auto"
    assert "--load-format" in resolved_fs["flags"]
    assert "dummy" in resolved_fs["flags"]

    for tier in ("fast_sanity", "model_sanity"):
        matrix = ppu_e2e_select.build_recipe_matrix("", tier)["include"]
        assert any(item["key"] == slug and item["ppu_count"] == 8 for item in matrix)


def test_minimax_flash_megamoe_recipe() -> None:
    recipe = RECIPES_DIR / "MiniMaxAI" / "MiniMax-M3.1-Flash.yaml"
    prefill = ppu_recipe.resolve_recipe(recipe, preset="prefill")["flags"]
    assert prefill[prefill.index("--tensor-parallel-size") + 1] == "8"
    assert "--enable-expert-parallel" in prefill
    assert prefill[prefill.index("--moe-backend") + 1] == "deep_gemm_mega_moe"

    decode = ppu_recipe.resolve_recipe(recipe, preset="decode")["flags"]
    assert "--moe-backend" not in decode
    assert "--enable-expert-parallel" in decode
    assert decode[decode.index("--all2all-backend") + 1] == "deepep_low_latency"

    int8 = ppu_recipe.resolve_recipe(recipe, variant="w8a8_int8", preset="prefill")
    assert "--enable-expert-parallel" not in int8["flags"]
    assert "--moe-backend" not in int8["flags"]


def test_model_sanity_policy_selects_eight_card_dp_ep_preset() -> None:
    base_slug = "deepseek-v4-flash"
    slug = f"{base_slug}-dp-ep"
    matrix = ppu_e2e_select.build_recipe_matrix(slug, "model_sanity")
    (entry,) = matrix["include"]
    recipe = ROOT / entry["recipe_path"]
    resolved = ppu_recipe.resolve_recipe(
        recipe,
        policy_path=ROOT / entry["policy_path"],
        tier="model_sanity",
        preset=entry["preset"],
    )
    base = ppu_recipe.resolve_recipe(
        recipe,
        policy_path=POLICY_DIR / "models" / f"{base_slug}.yaml",
        tier="model_sanity",
    )
    assert entry["ppu_count"] == resolved["ppu_count"] == 8
    assert entry["preset"] == resolved["preset"] == "dp_ep_low_latency"
    assert entry["config_digest"] == resolved["config_digest"] != base["config_digest"]
    assert resolved["server_env"] == {"VLLM_ENGINE_READY_TIMEOUT_S": "6000"}
    assert resolved["golden_model_key"] == "deepseek_v4_mxfp4"
    assert resolved["hf_model_id"] == base["hf_model_id"]

    def flags(args):
        return {name: value for name, value, _ in ppu_recipe._parse_flag_entries(args)}

    effective = flags(resolved["flags"])
    assert "--tensor-parallel-size" not in effective
    assert effective["--data-parallel-size"] == "8"
    assert "--enable-expert-parallel" in effective
    assert effective["--all2all-backend"] == "deepep_low_latency"
    assert effective["--gpu-memory-utilization"] == "0.9"
    assert effective["--max-model-len"] == "16384"
    assert effective["--max-num-batched-tokens"] == "1024"
    assert effective["--max-num-seqs"] == "128"
    assert effective["--kv-cache-dtype"] == "fp8"
    assert effective["--block-size"] == "256"
    assert effective["--tool-call-parser"] == "deepseek_v4"
    assert effective["--reasoning-parser"] == "deepseek_v4"
    assert effective["--tokenizer-mode"] == "deepseek_v4"
    assert effective["--distributed-timeout-seconds"] == "3600"
    assert effective["--cpu-distributed-timeout-seconds"] == "3600"
    assert "--enable-auto-tool-choice" in effective
    assert "--enable-prefix-caching" in effective
    assert json.loads(effective["--reasoning-config"]) == {
        "reasoning_parser": "deepseek_v4",
        "reasoning_start_str": "",
        "reasoning_end_str": "",
    }
    assert json.loads(effective["--speculative-config"]) == {
        "method": "dspark",
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
    }
    assert json.loads(effective["--compilation-config"]) == {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "custom_ops": ["all"],
    }
    fast_default = ppu_e2e_select.build_recipe_matrix(
        "", "fast_sanity", pr_default=True
    )
    assert slug not in {item["key"] for item in fast_default["include"]}
    fast_matrix = ppu_e2e_select.build_recipe_matrix(
        "", "fast_sanity", include_all=True
    )
    assert slug in {item["key"] for item in fast_matrix["include"]}


def test_resolve_and_validate_variant_overrides_and_policy_variant(
    tmp_path: Path,
) -> None:
    recipe = RECIPES_DIR / "MiniMaxAI" / "MiniMax-M3.yaml"
    policy = POLICY_DIR / "models" / "minimax-m3-mxfp4.yaml"

    resolved_default = ppu_recipe.resolve_recipe(recipe, cache="enabled")
    assert resolved_default["variant"] == "default"
    assert (
        resolved_default["hf_model_id"]
        == "T-HEAD/MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )
    assert resolved_default["golden_model_key"] == "minimax-m3-fp8"
    assert (
        resolved_default["served_name"]
        == "MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )

    resolved_mxfp4 = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity"
    )
    assert resolved_mxfp4["variant"] == "mxfp4_fp8"
    assert resolved_mxfp4["hf_model_id"] == "T-HEAD/MiniMax-M3-MXFP4-FP8"
    assert resolved_mxfp4["golden_model_key"] == "minimax-m3-mxfp4-fp8"
    assert resolved_mxfp4["served_name"] == "minimax-m3-mxfp4-fp8"
    assert resolved_mxfp4["ppu_count"] == 8
    assert resolved_mxfp4["config_digest"] != resolved_default["config_digest"]

    resolved_dpep = ppu_recipe.resolve_recipe(
        recipe, variant="mxfp4_fp8", preset="dp_ep_low_latency", cache="disabled"
    )
    assert resolved_dpep["hf_model_id"] == "T-HEAD/MiniMax-M3-MXFP4-FP8"
    assert resolved_dpep["ppu_count"] == 8
    assert resolved_dpep["server_env"]["HGGC_EMBEDDED_COPY_THRESHOLD"] == "0x10000"
    assert "--data-parallel-size" in resolved_dpep["flags"]
    assert "--tensor-parallel-size" not in resolved_dpep["flags"]

    matrix = ppu_e2e_select.build_recipe_matrix("minimax-m3-mxfp4", tier="fast_sanity")
    assert len(matrix["include"]) == 1
    entry = matrix["include"][0]
    assert entry["variant"] == "mxfp4_fp8"
    assert entry["model_id"] == "T-HEAD/MiniMax-M3-MXFP4-FP8"
    assert entry["golden_model_key"] == "minimax-m3-mxfp4-fp8"

    # Reject unknown or blank policy variant.
    bad_pol = yaml.safe_load(policy.read_text())
    bad_pol["variant"] = "nonexistent"
    bad_pol_path = tmp_path / "bad_var_pol.yaml"
    bad_pol_path.write_text(yaml.safe_dump(bad_pol), encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="unknown variant"):
        ppu_recipe.validate_paths([bad_pol_path], vllm_parser_mode="skip")

    bad_pol["variant"] = "   "
    bad_pol_path.write_text(yaml.safe_dump(bad_pol), encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="must be non-empty string"):
        ppu_recipe.validate_paths([bad_pol_path], vllm_parser_mode="skip")

    # Reject invalid variant metadata and sensitive leaks.
    base_rec = yaml.safe_load(recipe.read_text())
    for mutator, match in (
        (
            lambda d: d["variants"]["mxfp4_fp8"].update({"hf_model_id": ""}),
            "hf_model_id must be non-empty string",
        ),
        (
            lambda d: d["variants"]["mxfp4_fp8"].update(
                {"hf_model_id": "T-HEAD/" + "a" * 97}
            ),
            "max 96 chars",
        ),
        (
            lambda d: d["variants"]["mxfp4_fp8"].update({"assets": {"model": "only"}}),
            "missing required key",
        ),
        (
            lambda d: d["variants"]["mxfp4_fp8"].update(
                {"served_name": "/data/secret"}
            ),
            "local_path",
        ),
    ):
        bad_rec = copy.deepcopy(base_rec)
        mutator(bad_rec)
        bad_rec_path = tmp_path / "bad_var_rec.yaml"
        bad_rec_path.write_text(yaml.safe_dump(bad_rec), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=match):
            ppu_recipe.validate_paths([bad_rec_path], vllm_parser_mode="skip")


def test_resolve_deepseek_v41_and_v4_pro_recipes() -> None:
    v41 = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4.1-Flash.yaml",
        policy_path=POLICY_DIR / "models" / "deepseek-v4.1-flash.yaml",
        tier="fast_sanity",
    )
    assert v41["ppu_count"] == 8
    assert v41["layer_override"] == "auto"
    assert "--hf-overrides" not in v41["flags"]
    assert v41["hf_model_id"].endswith("Engram-MXFP8")
    assert "--engram-config" in v41["flags"]
    assert "--mm-encoder-tp-mode" in v41["flags"]
    assert v41["server_env"]["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"

    v4p = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml",
        policy_path=POLICY_DIR / "models" / "deepseek-v4-pro.yaml",
        tier="fast_sanity",
    )
    assert v4p["ppu_count"] == 8
    assert v4p["layer_override"] == "auto"
    assert "--kv-cache-dtype" in v4p["flags"]
    assert "--compilation-config" in v4p["flags"]
    assert "--block-size" in v4p["flags"]
    assert "--hf-overrides" not in v4p["flags"]

    v4p_5l = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml",
        policy_path=POLICY_DIR / "models" / "deepseek-v4-pro.yaml",
        tier="fast_sanity",
        layer_override=5,
    )
    assert json.loads(v4p_5l["flags"][v4p_5l["flags"].index("--hf-overrides") + 1]) == {
        "num_hidden_layers": 5
    }


def test_resolve_kimi_k26_recipe_and_sampling_contract() -> None:
    recipe = RECIPES_DIR / "moonshotai" / "Kimi-K2.6.yaml"
    policy = POLICY_DIR / "models" / "kimi-k2.6.yaml"
    resolved_ms = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="model_sanity"
    )
    assert resolved_ms["ppu_count"] == 8
    assert resolved_ms["server_env"] == {
        "DG_USE_MOE_DYNAMIC_TILE": "1",
        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
    }
    # The executor injects prefix caching from the policy; the recipe itself
    # must not hardcode it.
    assert resolved_ms["flags"][-1] == "--enable-prefix-caching"
    flags = {
        name: value
        for name, value, _ in ppu_recipe._parse_flag_entries(resolved_ms["flags"])
    }
    assert flags["--tensor-parallel-size"] == "8"
    assert flags["--gpu-memory-utilization"] == "0.9"
    assert flags["--max-model-len"] == "16384"
    assert flags["--distributed-timeout-seconds"] == "3600"
    assert flags["--cpu-distributed-timeout-seconds"] == "3600"
    assert "--trust-remote-code" in flags
    recipe_doc = yaml.safe_load(recipe.read_text())
    assert "--enable-prefix-caching" not in recipe_doc["model"]["base_args"]
    assert "--load-format" not in recipe_doc["model"]["base_args"]
    assert set(recipe_doc["ppu"]["external_env"]) == set(resolved_ms["server_env"])

    resolved_fs = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity"
    )
    assert resolved_fs["layer_override"] == "auto"
    assert "--load-format" in resolved_fs["flags"]
    assert "dummy" in resolved_fs["flags"]
    assert "--hf-overrides" not in resolved_fs["flags"]

    # The eval generation block is the sampling contract the golden gate
    # compares key by key: any drift from the committed 890p golden fails
    # the run before a score is even compared.
    policy_doc = yaml.safe_load(policy.read_text())
    eval_stage = next(
        stage
        for stage in policy_doc["tiers"]["model_sanity"]["stages"]
        if stage["kind"] == "evalscope"
    )
    golden = json.loads(
        (
            ROOT
            / "tests"
            / "e2e"
            / "models"
            / "_golden"
            / "accuracy_kimi_k2_6_mxfp4_890p.json"
        ).read_text()
    )
    assert eval_stage["generation"] == golden["generation"]
    assert resolved_ms["golden_model_key"] == golden["model"]
    assert resolved_ms["hf_model_id"] == golden["checkpoint_tail"]


def test_config_digest_ignores_ephemeral_endpoint_and_tracks_changes() -> None:
    recipe = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    policy = POLICY_DIR / "models" / "glm-5.3.yaml"
    r1 = ppu_recipe.resolve_recipe(
        recipe,
        policy_path=policy,
        tier="model_sanity",
        port=9985,
        served_model_name="a",
    )
    r2 = ppu_recipe.resolve_recipe(
        recipe,
        policy_path=policy,
        tier="model_sanity",
        port=9999,
        served_model_name="b",
    )
    r3 = ppu_recipe.resolve_recipe(
        recipe, policy_path=policy, tier="fast_sanity", port=9985, served_model_name="a"
    )
    assert r1["config_digest"] == r2["config_digest"]
    assert r1["config_digest"] != r3["config_digest"]


def test_kernel_config_is_validated_and_merged(tmp_path: Path) -> None:
    source = RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml"
    doc = yaml.safe_load(source.read_text())
    path = tmp_path / "recipe.yaml"
    doc["model"]["base_args"] += [
        "--kernel-config",
        '{"moe_backend":"auto","enable_flashinfer_autotune":true}',
    ]
    doc["presets"]["decode"]["json_args"] = {
        "--kernel-config": {"moe_backend": "triton"}
    }
    path.write_text(yaml.safe_dump(doc))
    resolved = ppu_recipe.resolve_recipe(path, preset="decode", base_env={})
    flags = resolved["flags"]
    assert json.loads(flags[flags.index("--kernel-config") + 1]) == {
        "moe_backend": "triton",
        "enable_flashinfer_autotune": True,
    }

    doc["model"]["base_args"][-1] = "invalid JSON"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(
        ppu_recipe.ValidationError, match="--kernel-config invalid JSON"
    ):
        ppu_recipe.resolve_recipe(path, preset="decode", base_env={})


@pytest.mark.parametrize(
    "selection,method",
    [(True, "mtp"), (False, None), ("dspark", "dspark"), ("unknown", None), ("", None)],
)
def test_select_feature_mode(tmp_path: Path, selection, method) -> None:
    doc = yaml.safe_load(
        (RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml").read_text()
    )
    path = tmp_path / "recipe.yaml"
    doc["presets"]["decode"]["select"]["features"]["spec_decoding"] = selection
    path.write_text(yaml.safe_dump(doc))
    if selection in ("unknown", ""):
        with pytest.raises(
            ppu_recipe.ValidationError, match="spec_decoding.*known mode"
        ):
            ppu_recipe.resolve_recipe(path, preset="decode", base_env={})
        return
    result = ppu_recipe.resolve_recipe(path, preset="decode", base_env={})
    flags = result["flags"]
    if method is None:
        assert "--speculative-config" not in flags
        assert "spec_decoding" not in result["enabled_features"]
    else:
        assert (
            json.loads(flags[flags.index("--speculative-config") + 1])["method"]
            == method
        )
        assert "spec_decoding" in result["enabled_features"]
    doc["presets"]["decode"]["select"]["features"]["reasoning"] = "dspark"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ppu_recipe.ValidationError, match="reasoning.*known mode"):
        ppu_recipe.resolve_recipe(path, preset="decode", base_env={})


@pytest.mark.parametrize(
    "variant,devices,parallel_flag",
    [
        ("default", 8, "--pipeline-parallel-size"),
        ("w8a8_int8", 16, "--pipeline-parallel-size"),
        ("w8a8_int8", 16, "--data-parallel-size"),
    ],
)
def test_multi_node_tp_pp_or_dp_without_ep(tmp_path, variant, devices, parallel_flag):
    doc = yaml.safe_load(
        (RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml").read_text()
    )
    prefill = doc["presets"]["prefill"]
    prefill["variants"] = [variant]
    prefill["topology"] = {
        "kind": "multi_node",
        "nodes": 2,
        "devices_per_node": devices,
    }
    prefill["args"] = [
        parallel_flag,
        "2",
        "--nnodes",
        "2",
        "--node-rank",
        "{node_rank}",
        "--master-addr",
        "{master_addr}",
    ]
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(doc))
    result = ppu_recipe.resolve_recipe(
        path, variant=variant, preset="prefill", base_env={}
    )
    assert result["ppu_count"] == devices * 2
    assert "--enable-expert-parallel" not in result["flags"]
    assert (
        "not runnable on single-node CI"
        in ppu_recipe.check_single_node_sanity_compatibility(result)
    )
    ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")

    del prefill["args"][-2:]
    with pytest.raises(
        ppu_recipe.ValidationError, match="missing required placeholder.*master_addr"
    ):
        ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")
    prefill["topology"]["nodes"] = 1
    with pytest.raises(
        ppu_recipe.ValidationError, match="multi_node topology requires nodes >= 2"
    ):
        ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")


def test_preset_overrides_select_topology_and_json_per_target(tmp_path: Path) -> None:
    doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    doc["variants"]["w4a16"] = {
        "hardware": "zhenwu_810e",
        "precision": "w4a16_mxfp4",
        "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
        "assets": {"model": "glm-fixture-w4a16", "tokenizer": "glm-fixture-w4a16"},
        "hf_model_id": "example/glm-fixture-w4a16",
        "served_name": "glm-fixture-w4a16",
        "golden_model_key": "glm_fixture_w4a16",
        "extra_args": ["--tensor-parallel-size", "16"],
    }
    for slot, role in (("pd_prefill", "prefill"), ("pd_decode", "decode")):
        preset = doc["presets"][slot]
        preset.pop("hardware", None)
        preset.pop("variants", None)
        preset["args"][preset["args"].index("--gpu-memory-utilization") + 1] = "0.9"
        preset["select"] = {"features": {"spec_decoding": True}}
        preset["hardware_overrides"] = {
            "zhenwu_810e": {
                "topology": {
                    "kind": "pd_disagg",
                    "role": role,
                    "nodes": 1,
                    "devices_per_node": 16,
                },
                "tp": 16,
                "remove_args": ["--data-parallel-size"],
                "select": {"features": {"spec_decoding": False}},
                "json_args": {"--speculative-config": {"kv_cache_dtype": "bfloat16"}},
            }
        }
        preset["variant_overrides"] = {
            "default": {
                "args": ["--gpu-memory-utilization", "0.95", "--block-size", "256"]
            },
            "w4a16": {
                "select": {"features": {"spec_decoding": True}},
                "json_args": {"--speculative-config": {"kv_cache_dtype": "fp8"}},
            },
        }
    decode_ep = doc["presets"]["decode_ep"]
    del decode_ep["hardware"]
    decode_ep["hardware_overrides"] = {
        "zhenwu_810e": {
            "topology": {"kind": "multi_node_ep", "nodes": 4, "devices_per_node": 16},
            "args": ["--data-parallel-size", "64"],
        }
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(doc))
    entries = ppu_recipe.iter_recipe_catalog_entries(path)
    assert {
        (item["variant"], item["hardware"], item["resolved"]["ppu_count"])
        for item in entries
        if item["preset"] == "pd_prefill"
    } == {
        ("default", "zhenwu_m890", 8),
        ("fp8", "zhenwu_m890", 8),
        ("w4a16", "zhenwu_810e", 16),
    }
    assert {
        (item["hardware"], item["resolved"]["ppu_count"])
        for item in entries
        if item["preset"] == "decode_ep"
    } == {("zhenwu_m890", 32), ("zhenwu_810e", 64)}
    for slot in ("pd_prefill", "pd_decode"):
        m890 = ppu_recipe.resolve_recipe(path, preset=slot, base_env={})
        assert m890["flags"][m890["flags"].index("--block-size") + 1] == "256"
        assert (
            m890["flags"][m890["flags"].index("--gpu-memory-utilization") + 1] == "0.95"
        )
        fp8 = ppu_recipe.resolve_recipe(path, variant="fp8", preset=slot, base_env={})
        assert "--block-size" not in fp8["flags"]
        assert fp8["flags"][fp8["flags"].index("--gpu-memory-utilization") + 1] == "0.9"
        zhenwu_810e = ppu_recipe.resolve_recipe(
            path, variant="w4a16", preset=slot, base_env={}
        )
        flags = zhenwu_810e["flags"]
        assert flags[flags.index("--tensor-parallel-size") + 1] == "16"
        assert (
            json.loads(flags[flags.index("--speculative-config") + 1])["kv_cache_dtype"]
            == "fp8"
        )
    preset = doc["presets"]["pd_prefill"]
    for field, key in (
        ("variant_overrides", "missing"),
        ("hardware_overrides", "missing"),
    ):
        preset[field][key] = {}
        with pytest.raises(
            ppu_recipe.ValidationError, match=f"{field}.*unknown key.*missing"
        ):
            ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")
        del preset[field][key]
    preset["hardware_overrides"]["zhenwu_810e"]["topology"]["role"] = "decode"
    with pytest.raises(
        ppu_recipe.ValidationError, match=r"topology.role must be 'prefill'"
    ):
        ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")


def test_external_deepep_env_in_preset_overrides(tmp_path) -> None:
    doc = yaml.safe_load(
        (RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml").read_text()
    )
    peers = "DEEPEP_NUM_MAX_ICN_PEERS"
    if peers not in doc["ppu"]["external_env"]:
        doc["ppu"]["external_env"].append(peers)
    preset = doc["presets"]["decode"]
    preset.setdefault("env", {})[peers] = "32"
    preset["variant_overrides"] = {"default": {"env": {peers: "16"}}}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(doc))
    resolved = ppu_recipe.resolve_recipe(path, preset="decode", base_env={})
    assert resolved["server_env"][peers] == "16"

    del preset["variant_overrides"]
    path.write_text(yaml.safe_dump(doc))
    without_override = ppu_recipe.resolve_recipe(path, preset="decode", base_env={})
    assert without_override["server_env"][peers] == "32"
    doc["ppu"]["external_env"].remove(peers)
    with pytest.raises(
        ppu_recipe.ValidationError, match="must be listed in ppu.external_env"
    ):
        ppu_recipe.validate_serving_recipe_structure(doc, context="recipe")


@pytest.mark.parametrize("preset", ["decode", "pd_decode"])
def test_draft_model_asset_is_resolved_without_exposing_mapped_path(tmp_path, preset):
    doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    settings = doc["presets"][preset]
    settings["json_args"] = {
        "--speculative-config": {
            "method": "eagle3",
            "model": "{draft_model}",
            "num_speculative_tokens": 3,
        }
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ppu_recipe.ValidationError, match="requires assets.draft_model"):
        ppu_recipe.resolve_recipe(path, preset=preset, base_env={})
    doc["ppu"]["assets"]["draft_model"] = "fixture-draft"
    doc["ppu"]["draft_hf_model_id"] = "Inferact/MiniMax-M3-EAGLE3"
    path.write_text(yaml.safe_dump(doc))
    public = ppu_recipe.resolve_recipe(path, preset=preset, base_env={})
    ppu_recipe.redact_and_verify_public_payload(public, allow_loopback=True)
    assert public["resolved_draft_model"] == "Inferact/MiniMax-M3-EAGLE3"
    assets = tmp_path / "assets.yaml"
    local_path = "/" + "ppusw" + "/{release}/fixture-draft"
    assets.write_text(yaml.safe_dump({"fixture-draft": local_path}))
    mapped = ppu_recipe.resolve_recipe(
        path, preset=preset, assets_map_path=assets, base_env={}
    )
    flags = mapped["flags"]
    assert (
        json.loads(flags[flags.index("--speculative-config") + 1])["model"]
        == local_path
    )
    assert mapped["config_digest"] == public["config_digest"]
    settings["json_args"]["--speculative-config"]["model"] = local_path.replace(
        "{release}/", ""
    )
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ppu_recipe.ValidationError, match="matched local_path"):
        ppu_recipe.resolve_recipe(path, preset=preset, base_env={})


def test_validate_rejects_unknown_keys_bad_env_json_and_leaks(tmp_path: Path) -> None:
    base_recipe = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())

    def _check_bad_recipe(mutator, match: str) -> None:
        bad = copy.deepcopy(base_recipe)
        mutator(bad)
        path = tmp_path / "bad_recipe.yaml"
        path.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=match):
            ppu_recipe.validate_paths([path], vllm_parser_mode="skip")

    _check_bad_recipe(lambda d: d.update({"unknown_top": 1}), "unknown key")
    _check_bad_recipe(
        lambda d: d["ppu"].update({"visibility": "internal_restricted"}),
        "internal_restricted",
    )
    _check_bad_recipe(
        lambda d: d["model"]["base_env"].update({"HF_HUB_OFFLINE": "1"}),
        "runtime-mode env",
    )
    _check_bad_recipe(
        lambda d: d["model"]["base_env"].update({"CUSTOM_VAR": "1"}),
        "allowed prefixes",
    )
    _check_bad_recipe(
        lambda d: d["model"]["base_env"].update({"DG_USE_MOE_DYNAMIC_TILE": "1"}),
        "ppu.external_env",
    )
    _check_bad_recipe(
        lambda d: d["model"]["base_args"].extend(["--hf-overrides", "not-json"]),
        "invalid JSON",
    )
    _check_bad_recipe(
        lambda d: d["model"]["base_args"].extend(["--hf-overrides", '{"a": "$(id)"}']),
        "shell substitution",
    )
    _check_bad_recipe(
        lambda d: d.update({"notes": "/nas_aisw/datasets/secret"}),
        "local_path",
    )
    _check_bad_recipe(
        lambda d: d.update({"notes": "host.eng.t-head.cn"}),
        "internal_domain",
    )
    _check_bad_recipe(
        lambda d: d.update({"notes": "10.1.2.3"}),
        "ipv4_literal",
    )
    prohibited = "".join(chr(c) for c in (102, 108, 121, 116, 105, 103, 101, 114))
    _check_bad_recipe(
        lambda d: d.update({"notes": prohibited}),
        "prohibited_token",
    )


def test_validate_policy_guardrails_and_redaction_gate(tmp_path: Path) -> None:
    base_pol = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())

    def _check_bad_pol(mutator, match: str) -> None:
        bad = copy.deepcopy(base_pol)
        mutator(bad)
        path = tmp_path / "bad_pol.yaml"
        path.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=match):
            ppu_recipe.validate_paths([path], vllm_parser_mode="skip")

    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"][1].update({"cache": "disabled"}),
        "requires cache='enabled'",
    )
    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"][2].__delitem__("cache_mode"),
        "requires cache_mode",
    )
    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"][2]["input"].update(
            {"range_ratio": 1.0}
        ),
        "range_ratio must be in",
    )
    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"][2].update({"kind": "evalscope"}),
        "duplicate stage kind",
    )
    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"].pop(),
        "missing required stage kind",
    )
    _check_bad_pol(
        lambda d: d["tiers"]["model_sanity"]["stages"][1].update(
            {"dataset": "missing@2026-11"}
        ),
        "referenced dataset definition not found",
    )

    with pytest.raises(ppu_recipe.ValidationError, match="redaction gate blocked"):
        ppu_recipe.redact_and_verify_public_payload({"err": "token ghp_1234567890ab"})
    with pytest.raises(ppu_recipe.ValidationError, match="redaction gate blocked"):
        ppu_recipe.redact_and_verify_public_payload({"path": "/nas_aisw/datasets/foo"})
    ppu_recipe.redact_and_verify_public_payload(
        {"url": "http://127.0.0.1:9985"}, allow_loopback=True
    )


def test_validate_flags_with_parser_rejects_bad_flag_and_type() -> None:
    parser = _sample_vllm_parser()
    with pytest.raises(ppu_recipe.ValidationError, match="unknown vLLM serve flag"):
        ppu_recipe.validate_flags_with_parser(
            parser, ["--nonexistent-flag"], context="test"
        )
    with pytest.raises(ppu_recipe.ValidationError, match="parser rejected args"):
        ppu_recipe.validate_flags_with_parser(
            parser, ["--tensor-parallel-size", "not-an-int"], context="test"
        )


def test_recipe_selector_matrix_and_cli() -> None:
    matrix = ppu_e2e_select.build_recipe_matrix(
        "glm-5.3,deepseek-v4-flash", tier="fast_sanity"
    )
    assert [item["key"] for item in matrix["include"]] == [
        "glm-5.3",
        "deepseek-v4-flash",
    ]
    assert [item["ppu_count"] for item in matrix["include"]] == [4, 8]
    with pytest.raises(ValueError, match="unknown recipe policy key"):
        ppu_e2e_select.build_recipe_matrix("unknown-model")


@pytest.mark.parametrize("claims", [[], ["retired-case"]])
def test_policy_rejects_removed_replacement_field(claims) -> None:
    policy = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    policy["replaces_legacy_cases"] = claims
    with pytest.raises(
        ppu_recipe.ValidationError, match=r"unknown key\(s\).*replaces_legacy_cases"
    ):
        ppu_recipe.validate_policy_structure(policy, context="test policy")


@pytest.mark.parametrize("mode", ["default", "all", "on-change", "explicit"])
def test_trusted_fast_sanity_reads_pre_retirement_pr_policies(tmp_path, mode):
    source = tmp_path / "candidate"
    shutil.copytree(ROOT / "tests/ppu", source / "tests/ppu")
    policy_rel = "tests/ppu/policy/models/glm-5.3.yaml"
    path = source / policy_rel
    policy = yaml.safe_load(path.read_text())
    case = "glm-5.3" if mode == "explicit" else ""
    options = {
        "default": {"pr_default": True},
        "all": {"include_all": True},
        "on-change": {"changed_files": [policy_rel]},
        "explicit": {},
    }[mode]

    def select():
        return ppu_e2e_select.build_recipe_matrix(
            case, "fast_sanity", repo_root=source, **options
        )

    expected = select()
    assert expected["include"]
    policy["replaces_legacy_cases"] = ["glm-5.3-mxfp4-tp4"]
    path.write_text(yaml.safe_dump(policy))
    assert select() == expected
    assert yaml.safe_load(path.read_text()) == policy
    policy["unknown_policy_key"] = True
    path.write_text(yaml.safe_dump(policy))
    with pytest.raises(ppu_recipe.ValidationError, match="unknown_policy_key"):
        select()


def test_fast_sanity_only_policy_validates_without_model_sanity() -> None:
    policy = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    del policy["tiers"]["model_sanity"]
    ppu_recipe.validate_policy_structure(policy, context="test policy")
    assert set(policy["tiers"]) == {"fast_sanity"}


def test_recipe_defaults_include_every_policy_defining_the_requested_tier(
    tmp_path, monkeypatch
) -> None:
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    policy_dir = tmp_path / "tests/ppu/policy/models"
    pilot = yaml.safe_load((policy_dir / "glm-5.3.yaml").read_text())
    for tier in ("fast_sanity", "model_sanity"):
        single_tier = {**pilot, "tiers": {tier: pilot["tiers"][tier]}}
        ppu_recipe.validate_policy_structure(
            single_tier, context=tier, base_dir=tmp_path
        )
        (policy_dir / f"{tier}-only.yaml").write_text(yaml.safe_dump(single_tier))
    for tier, other in (
        ("fast_sanity", "model_sanity"),
        ("model_sanity", "fast_sanity"),
    ):
        expected = [
            path.stem
            for path in sorted(policy_dir.glob("*.yaml"))
            if tier in yaml.safe_load(path.read_text()).get("tiers", {})
        ]
        assert tier + "-only" in expected
        assert other + "-only" not in expected
        assert [
            entry["key"]
            for entry in ppu_e2e_select.build_recipe_matrix(
                "", tier, hardware=None, include_all=True
            )["include"]
        ] == expected
        if tier == "fast_sanity":
            expected_default = [
                path.stem
                for path in sorted(policy_dir.glob("*.yaml"))
                if yaml.safe_load(path.read_text())
                .get("tiers", {})
                .get("fast_sanity", {})
                .get("pr_default", True)
                and "fast_sanity" in yaml.safe_load(path.read_text()).get("tiers", {})
            ]
            assert [
                entry["key"]
                for entry in ppu_e2e_select.build_recipe_matrix(
                    "", tier, hardware=None, pr_default=True
                )["include"]
            ] == expected_default
        with pytest.raises(ValueError, match=f"{other}-only.*has no tier {tier!r}"):
            ppu_e2e_select.build_recipe_matrix(f"{other}-only", tier)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_chat_probe_accepts_reasoning_only_completion(monkeypatch, field):
    payload = {
        "choices": [
            {
                "message": {"content": None, field: "6 * 7 is 42."},
                "finish_reason": "length",
            }
        ],
        "usage": {"completion_tokens": 128},
    }
    monkeypatch.setattr(
        ppu_recipe_runner,
        "urlopen",
        lambda *_args, **_kwargs: BytesIO(json.dumps(payload).encode()),
    )
    probe = {"prompt": "Compute 6 * 7.", "expected_substring": "42"}
    result = ppu_recipe_runner._send_chat_probe(
        port=9985, served_name="example", probe=probe
    )
    assert result["status"] == "pass"
    probe["expected_substring"] = "41"
    with pytest.raises(RuntimeError, match="missing expected substring"):
        ppu_recipe_runner._send_chat_probe(
            port=9985, served_name="example", probe=probe
        )


def test_810e_recipe_admission_and_golden_identity() -> None:
    from tests.e2e.models._accuracy_gate import read_golden

    fast = ppu_e2e_select.build_recipe_matrix("", "fast_sanity", hardware=None)[
        "include"
    ]
    pr_810e = {row["key"] for row in fast if row["hardware"] == "zhenwu_810e"}
    pr_core = ppu_e2e_select.build_recipe_matrix(
        "", "fast_sanity", hardware="zhenwu_810e", pr_default=True
    )["include"]
    core_keys = {row["key"] for row in pr_core}
    assert core_keys == {
        "deepseek-v4-flash-810e",
        "deepseek-v4.1-flash-810e",
        "minimax-m3-810e",
        "qwen3.8-27b-810e",
    }
    assert len(pr_810e - core_keys) == 5
    nightly = ppu_e2e_select.build_recipe_matrix(
        "", "model_sanity", hardware="zhenwu_810e"
    )["include"]
    assert {row["key"] for row in nightly} == pr_810e - {"deepseek-v4.1-flash-810e"}
    assert len(nightly) == 8
    for row in nightly:
        golden_path = (
            ROOT
            / "tests/e2e/models/_golden"
            / f"accuracy_{row['golden_model_key']}_810e.json"
        )
        golden = read_golden(golden_path)
        assert golden["chip"] == "810e"
        assert golden["dataset"]["num_expected"] == 1319
        assert golden["serving"]["config_digest"] == row["config_digest"]
        ppu_recipe.redact_and_verify_public_payload(golden, allow_loopback=False)

    changed = ppu_e2e_select.build_recipe_matrix(
        "",
        "fast_sanity",
        hardware=None,
        changed_files=["tests/ppu/recipes/moonshotai/Kimi-K2.6.yaml"],
    )["include"]
    assert {row["key"] for row in changed} == {"kimi-k2.6", "kimi-k2.6-810e"}


@pytest.mark.parametrize(
    "hardware,tier,cache_hit,expected_map",
    [
        ("zhenwu_810e", "fast_sanity", False, True),
        ("zhenwu_810e", "model_sanity", False, True),
        ("zhenwu_810e", "model_sanity", True, False),
        ("zhenwu_m890", "fast_sanity", False, False),
        ("zhenwu_810e", "light_perf", False, False),
    ],
)
def test_810e_offline_assets_map(
    tmp_path, monkeypatch, hardware, tier, cache_hit, expected_map
):
    class LocalEntryNotFoundError(Exception):
        pass

    def snapshot_download(*, repo_id, local_files_only):
        assert repo_id == model and local_files_only
        if not cache_hit:
            raise LocalEntryNotFoundError

    catalog = CI_DIR / "ppu_recipe_810e_checkpoints.json"
    model = "Qwen/Qwen3.8-Flash-Next"
    entry = json.loads(catalog.read_text())[model]
    checkpoint = tmp_path / "checkpoints/LLM/Qwen/v1" / entry["checkpoint_name"]
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    output = tmp_path / "assets.json"
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(LocalEntryNotFoundError=LocalEntryNotFoundError),
    )
    monkeypatch.setattr(sys, "argv", ["-", model, tier, str(catalog), str(output)])
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    monkeypatch.setenv("PPU_CI_RECIPE_HARDWARE", hardware)
    script = (CI_DIR / "ppu_e2e_recipe_sanity.sh").read_text()
    cache_phase = script.split("record_phase model_cache_check", 1)[1]
    code = cache_phase.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    if cache_hit or expected_map:
        exec(code, {})
    else:
        with pytest.raises(LocalEntryNotFoundError):
            exec(code, {})
    if expected_map:
        assert json.loads(output.read_text()) == {
            entry["asset"]: str(checkpoint.resolve())
        }
    else:
        assert not output.exists()


def test_dual_board_selector_applies_per_board_device_budget(monkeypatch):
    monkeypatch.setitem(
        ppu_e2e_select.SINGLE_NODE_MAX_DEVICES_BY_HARDWARE, "zhenwu_810e", 1
    )
    rows = ppu_e2e_select.build_recipe_matrix("", "fast_sanity", hardware=None)[
        "include"
    ]
    assert {row["key"] for row in rows if row["hardware"] == "zhenwu_810e"} == {
        "qwen3.8-27b-810e"
    }
    assert any(
        row["hardware"] == "zhenwu_m890" and row["ppu_count"] == 8 for row in rows
    )


def test_qwen_fast_sanity_is_selected_at_tp2() -> None:
    matrix = ppu_e2e_select.build_recipe_matrix("", tier="fast_sanity")
    qwen = next(item for item in matrix["include"] if item["key"] == "qwen3.8-27b")
    assert qwen["ppu_count"] == 2
    assert qwen["model_id"] == "Qwen/Qwen3.8-27B"
    nightly = ppu_e2e_select.build_recipe_matrix("", tier="model_sanity")
    assert "qwen3.8-27b" not in {item["key"] for item in nightly["include"]}


@pytest.mark.parametrize("value", [False, {"max_tokens": True}, {"max_tokens": 129}])
def test_fast_sanity_stream_policy_checks_token_budget(value) -> None:
    policy = yaml.safe_load((POLICY_DIR / "models" / "qwen3.8-27b.yaml").read_text())
    policy["tiers"]["fast_sanity"]["probe"]["stream"] = value
    with pytest.raises(ppu_recipe.ValidationError, match=r"fast_sanity\.probe\.stream"):
        ppu_recipe.validate_policy_structure(policy, context="test policy")


def _stream_event(delta, finish=None):
    chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(chunk)}\r\n\r\n".encode()


_CONTENT = _stream_event({"role": "assistant", "content": "42"})
_FINISH = _stream_event({}, finish="stop")
_DONE = b"data: [DONE]\r\n\r\n"


@pytest.fixture
def probe_server():
    calls = []

    def start(stream_body, *, status=200, keep_sending=False):
        stopped = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body))
                if not body.get("stream"):
                    completed = {
                        "choices": [
                            {"message": {"content": "42"}, "finish_reason": "stop"}
                        ],
                        "usage": {"completion_tokens": 1},
                    }
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(completed).encode())
                    return
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                try:
                    self.wfile.write(stream_body)
                    if keep_sending:
                        while not stopped.wait(0.01):
                            self.wfile.write(b": keepalive\n\n")
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        return server, thread, stopped

    servers = []

    def listen(*args, **kwargs):
        server, thread, stopped = start(*args, **kwargs)
        servers.append((server, thread, stopped))
        return server.server_port, calls

    yield listen
    for server, thread, stopped in servers:
        stopped.set()
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize(
    ("body", "status", "reason"),
    [
        (_CONTENT + _FINISH + _DONE, 200, None),
        (_CONTENT + _FINISH, 200, "missing_done"),
        (_CONTENT, 200, "truncated_stream"),
        (_CONTENT + _DONE, 200, "truncated_stream"),
        (
            _stream_event({"reasoning": "42", "content": "  "}) + _FINISH + _DONE,
            200,
            "empty_stream_content",
        ),
        (b"data: {synthetic-private-response}\n\n", 200, "invalid_stream_chunk"),
        (b": " + b"x" * 65536, 200, "stream_response_too_large"),
        (b"synthetic-private-response", 500, "stream_http_error"),
    ],
)
def test_stream_chat_probe_validates_loopback_http(probe_server, body, status, reason):
    port, calls = probe_server(body, status=status)
    kwargs = {
        "port": port,
        "served_name": "dummy",
        "probe": {
            "prompt": "Say 42",
            "stream": {"max_tokens": 64, "enable_thinking": False},
        },
    }
    if reason is None:
        result = ppu_recipe_runner._send_stream_chat_probe(**kwargs)
        assert result["status"] == "pass"
        assert result["content_chars"] == 2
    else:
        with pytest.raises(ppu_recipe_runner._StreamProbeError, match=f"^{reason}$"):
            ppu_recipe_runner._send_stream_chat_probe(**kwargs)
    assert calls == [
        (
            "/v1/chat/completions",
            {
                "model": "dummy",
                "messages": [{"role": "user", "content": "Say 42"}],
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    ]


def test_stream_probe_deadline_includes_keepalive_traffic(probe_server):
    port, _ = probe_server(_CONTENT, keep_sending=True)
    started = time.monotonic()
    with pytest.raises(ppu_recipe_runner._StreamProbeError, match="^stream_timeout$"):
        ppu_recipe_runner._send_stream_chat_probe(
            port=port,
            served_name="dummy",
            probe={"prompt": "Say 42", "stream": {"max_tokens": 16}},
            timeout=0.15,
        )
    assert time.monotonic() - started < 2


def test_missing_done_fails_fast_sanity_without_restarting_server(
    tmp_path, monkeypatch, probe_server
):
    port, calls = probe_server(
        _stream_event({"content": "synthetic-private-value"}) + _FINISH
    )
    launches = []
    monkeypatch.setattr(
        ppu_recipe_runner, "_launch_resolved_server", lambda *a, **k: launches.append(a)
    )
    monkeypatch.setattr(ppu_recipe_runner, "_wait_server_ready", lambda *a, **k: 10.0)
    phases = tmp_path / "phase.txt"
    monkeypatch.setenv("PPU_RECIPE_PHASE_FILE", str(phases))

    exit_code = ppu_recipe_runner.main(
        [
            "--recipe",
            str(RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml"),
            "--policy",
            str(POLICY_DIR / "models" / "qwen3.8-27b.yaml"),
            "--tier",
            "fast_sanity",
            "--results-dir",
            str(tmp_path),
            "--port",
            str(port),
            "--vllm-parser",
            "skip",
        ]
    )
    assert exit_code == 1
    assert len(launches) == 1
    assert [body.get("stream", False) for _, body in calls] == [False, True]
    assert calls[0][1]["model"] == calls[1][1]["model"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "fail"
    assert summary["attempts"][0]["stream_probe"]["error"] == "missing_done"
    assert summary["timings"]["cold_start_s"] == 10.0
    assert "stream_s" in summary["timings"] and "nonstream_s" in summary["timings"]
    assert phases.read_text().strip() == "missing_done"
    assert "synthetic-private-value" not in json.dumps(summary)
    ppu_recipe.redact_and_verify_public_payload(summary, allow_loopback=True)


def test_runner_fast_sanity_falls_back_from_2l_to_full_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub_dir = tmp_path / "hf_hub"
    snap_dir = (
        hub_dir
        / "models--T-HEAD--GLM-5.3-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken"
        / "snapshots"
        / "abc123"
    )
    snap_dir.mkdir(parents=True)
    (snap_dir.parent.parent / "refs").mkdir(parents=True)
    (snap_dir.parent.parent / "refs" / "main").write_text("abc123\n", encoding="utf-8")
    (snap_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm5_moe",
                "num_hidden_layers": 78,
                "first_k_dense_replace": 3,
                "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
                "indexer_types": ["full"] * 3 + ["shared"] * 3 + ["full"] * 72,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub_dir))

    calls: list[int | None] = []

    def fake_attempt(*, layer_override, label, **kwargs):
        calls.append(layer_override)
        if layer_override == 7:
            return {
                "mode": label,
                "layer_override": 7,
                "status": "fail",
                "cold_start_s": 12.5,
                "eval_s": 0.0,
                "config_digest": "a" * 64,
                "ppu_count": 4,
                "error": ppu_recipe_runner._sanitize_error_text(
                    "7-layer failed at /nas_aisw/datasets/x"
                ),
            }
        return {
            "mode": label,
            "layer_override": None,
            "status": "pass",
            "cold_start_s": 45.0,
            "eval_s": 1.2,
            "config_digest": "b" * 64,
            "ppu_count": 4,
            "probe": {"status": "pass", "elapsed_s": 1.2},
        }

    monkeypatch.setattr(ppu_recipe_runner, "_attempt_fast_sanity_once", fake_attempt)
    res = ppu_recipe_runner.run_fast_sanity(
        recipe_path=RECIPES_DIR / "zai-org" / "GLM-5.3.yaml",
        policy_path=POLICY_DIR / "models" / "glm-5.3.yaml",
        results_dir=tmp_path / "out",
        parser_mode="skip",
        queue_s=3.5,
    )
    assert calls == [7, None]
    assert res["layer_inference"]["layer_override"] == 7
    assert res["layer_inference"]["reason"] == "inferred_prefix_cover"
    assert res["status"] == "pass"
    assert res["timings"] == {
        "queue_s": 3.5,
        "cold_start_s": 45.0,
        "eval_s": 1.2,
        "bench_s": 0.0,
        "nonstream_s": 1.2,
    }
    assert (tmp_path / "out" / "summary.json").is_file()


def test_runner_fast_sanity_uses_policy_variant_and_null_layer_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str | None, int | None]] = []

    def fake_attempt(*, variant, layer_override, label, **kwargs):
        seen.append((variant, layer_override))
        return {
            "mode": label,
            "layer_override": layer_override,
            "status": "pass",
            "cold_start_s": 30.0,
            "eval_s": 1.0,
            "config_digest": "c" * 64,
            "ppu_count": 8,
            "probe": {"status": "pass", "elapsed_s": 1.0},
        }

    pol_doc = yaml.safe_load(
        (POLICY_DIR / "models" / "minimax-m3-mxfp4.yaml").read_text()
    )
    pol_doc["tiers"]["fast_sanity"]["layer_override"] = None
    pol_path = tmp_path / "minimax-full.yaml"
    pol_path.write_text(yaml.safe_dump(pol_doc), encoding="utf-8")

    monkeypatch.setattr(ppu_recipe_runner, "_attempt_fast_sanity_once", fake_attempt)
    res = ppu_recipe_runner.run_fast_sanity(
        recipe_path=RECIPES_DIR / "MiniMaxAI" / "MiniMax-M3.yaml",
        policy_path=pol_path,
        results_dir=tmp_path / "out",
        parser_mode="skip",
    )
    assert seen == [("mxfp4_fp8", None)]
    assert res["status"] == "pass"
    assert res["variant"] == "mxfp4_fp8"


@pytest.mark.parametrize(
    ("score", "failed_file", "counts", "failed_phase", "bootstrap"),
    [
        (0.9689, None, {}, None, False),
        (0.9689, None, {}, None, True),
        (0.9, None, {}, None, False),
        (0.9689, "bench_c16.json", {"completed": 0, "failed": 32}, "measure", False),
        (0.9689, "bench_c16.json", {"completed": 31, "failed": 1}, "measure", False),
        (0.9689, "bench_c16.json", {"completed": 32}, "measure", False),
        (0.9689, "warmup_c16.json", {"completed": 7, "failed": 1}, "warmup", False),
    ],
)
def test_runner_model_sanity_end_to_end_with_checked_in_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: float,
    failed_file: str | None,
    counts: dict[str, int],
    failed_phase: str | None,
    bootstrap: bool,
) -> None:
    """Exercise run_model_sanity against checked-in GLM-5.3 recipe/policy and golden."""
    fake_proc = type("FakeProc", (), {"pid": 999999})()
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k_unused"))
    monkeypatch.setattr(
        ppu_recipe_runner, "_launch_resolved_server", lambda *a, **kw: fake_proc
    )
    monkeypatch.setattr(ppu_recipe_runner, "_stop_server", lambda *a, **kw: None)
    monkeypatch.setattr(ppu_recipe_runner, "_wait_server_ready", lambda *a, **kw: 12.34)
    monkeypatch.setattr(
        ppu_recipe_runner,
        "_send_chat_probe",
        lambda **kw: {
            "status": "pass",
            "elapsed_s": 0.4,
            "finish_reason": "stop",
            "content_chars": 2,
            "completion_tokens": 1,
        },
    )
    monkeypatch.setattr(
        ppu_recipe_runner,
        "_drain_and_reset_cache",
        lambda port: {"cache_reset_evidence": "endpoint_ack_only", "http_status": 200},
    )

    class _FakeEvalModule:
        @staticmethod
        def _ensure_launched_server_alive(*a, **kw):
            return None

        @staticmethod
        def run_evalscope(
            served_name,
            port,
            gsm8k_path,
            *,
            generation_config,
            limit,
            work_dir,
            seed,
            eval_batch_size,
            dataset_options,
        ):
            assert (seed, eval_batch_size) == (42, 128)
            assert dataset_options == {
                "subset_list": ["main"],
                "few_shot_num": 4,
                "few_shot_random": False,
                "filters": {"remove_until": "</think>"},
            }
            _write_review(Path(work_dir), _review_fixture()[:2], model=served_name)
            return {"score": score, "num": 1319}

        @staticmethod
        def extract_score(result):
            return float(result["score"]), int(result["num"])

    real_import = importlib.import_module

    def fake_import(name: str):
        if name == "scripts.eval.ppu_gsm8k_eval":
            return _FakeEvalModule
        return real_import(name)

    monkeypatch.setattr(ppu_recipe_runner.importlib, "import_module", fake_import)

    bench_calls: list[dict[str, object]] = []

    def fake_bench(**kw):
        bench_calls.append(kw)
        return {
            **(
                counts
                if kw["result_filename"] == failed_file
                else {"completed": kw["num_prompts"], "failed": 0}
            ),
            "request_throughput": 12.5,
            "output_throughput": 420.0,
            "mean_ttft_ms": 80.0,
            "mean_tpot_ms": 15.0,
        }

    monkeypatch.setattr(ppu_recipe_runner, "_run_vllm_bench", fake_bench)

    if bootstrap:
        monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
        shutil.copytree(POLICY_DIR / "datasets", tmp_path / "tests/ppu/policy/datasets")
        monkeypatch.setattr(
            ppu_recipe_runner,
            "_extract_per_question_evalscope",
            lambda *a, **kw: {"status": "baseline_established", "count": 1319},
        )
        monkeypatch.setattr(
            ppu_recipe_runner.importlib.metadata, "version", lambda _: "1.14.1"
        )
    out_dir = tmp_path / "ms_out"
    res = ppu_recipe_runner.run_model_sanity(
        recipe_path=RECIPES_DIR / "zai-org" / "GLM-5.3.yaml",
        policy_path=POLICY_DIR / "models" / "glm-5.3.yaml",
        results_dir=out_dir,
        parser_mode="skip",
        queue_s=1.5,
        post_ready_sleep=0,
    )
    if bootstrap:
        from scripts.ci.ppu_recipe_candidate import validate

        candidate = json.loads((out_dir / "gsm8k.pending-review.json").read_bytes())
        assert res["status"] == "fail" and res["accuracy"]["golden_score"] is None
        validate(candidate, res["golden_model_key"], res["hf_model_id"], "zhenwu_m890")
        for corrupt in (
            {"trace": "private-marker"},
            {"serving": {"path": "private-marker"}},
            {"serving": {**candidate["serving"], "preset": "gh" + "p_" + "x" * 20}},
            {"serving": {**candidate["serving"], "preset": "gh" + "r_" + "x" * 20}},
            {"score": 0.25, "score_num": 330},
            {"chip": "810e"},
        ):
            with pytest.raises(ValueError):
                validate(
                    {**candidate, **corrupt},
                    res["golden_model_key"],
                    res["hf_model_id"],
                    "zhenwu_m890",
                )
        validate(
            {**candidate, "model": "sample-v2.1"},
            "sample-v2.1",
            res["hf_model_id"],
            "zhenwu_m890",
        )
        return
    acc_ok = score == 0.9689
    assert res["status"] == ("pass" if acc_ok and not failed_phase else "fail")
    assert res["accuracy"]["score"] == score
    assert res["accuracy"]["num"] == 1319
    assert res["accuracy"]["expected_num"] == 1319
    assert res["accuracy"]["minimum_score"] == pytest.approx(0.9489)
    assert res["accuracy"]["maximum_score"] == pytest.approx(0.9889)
    assert res["accuracy"]["within_band"] is acc_ok
    assert res["micro_e2e_passed"] is (failed_phase is None)
    assert res["accuracy"]["per_question"]["count"] == 2
    assert res["accuracy"]["per_question"]["status"] == "baseline_incomplete"
    assert set(res["bench"].keys()) == {"c1", "c16"}
    assert res["bench"]["c16"]["failed_phase"] == failed_phase
    expected_prompts = [2, 8, 8] if failed_phase == "warmup" else [2, 8, 8, 32]
    assert [c["num_prompts"] for c in bench_calls] == expected_prompts
    assert all(c["range_ratio"] == 0.0 for c in bench_calls)
    assert res["timings"]["queue_s"] == 1.5
    assert res["timings"]["cold_start_s"] == 12.34
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "gsm8k_per_question.jsonl").is_file()


def test_stop_server_kills_outliving_process_group_worker(tmp_path: Path) -> None:
    """Verify _stop_server SIGKILLs workers in the pgid even after the leader exits."""
    import os
    import time

    pid_file = tmp_path / "worker.pid"
    leader_code = (
        "import os, pathlib, signal, subprocess, sys, time; "
        "worker_code = 'import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "time.sleep(60)'; "
        "w = subprocess.Popen([sys.executable, '-c', worker_code, sys.argv[1]]); "
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", leader_code, str(pid_file)],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        raw_pid = ""
        while time.monotonic() < deadline:
            if pid_file.exists():
                raw_pid = pid_file.read_text(encoding="utf-8").strip()
                if raw_pid:
                    break
            time.sleep(0.05)
        assert raw_pid, "detached worker did not start"
        worker_pid = int(raw_pid)

        ppu_recipe_runner._stop_server(proc, grace_s=0.3)
        assert proc.poll() is not None
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"worker {worker_pid} survived _stop_server")
    finally:
        if proc.poll() is None:
            proc.kill()


def test_recipe_workflows_follow_security_and_shell_contracts() -> None:
    for wf_name in (
        "_ppu-recipe-fast-sanity.yaml",
        "ppu-recipe-fast-sanity.yaml",
        "_ppu-recipe-model-sanity.yaml",
        "ppu-accuracy-nightly.yaml",
    ):
        wf = yaml.safe_load((ROOT / ".github" / "workflows" / wf_name).read_text())
        assert wf["cache-mode"] == "none"
        assert wf["permissions"] == {"contents": "read", "actions": "read"}
    fast_wf = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "_ppu-recipe-fast-sanity.yaml").read_text()
    )
    fast_recipe = next(
        step
        for step in fast_wf["jobs"]["sanity"]["steps"]
        if step.get("id") == "recipe"
    )
    assert fast_recipe["env"]["TIER"] == "fast_sanity"
    model_wf = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "_ppu-recipe-model-sanity.yaml").read_text()
    )
    model_recipe = next(
        step
        for step in model_wf["jobs"]["sanity"]["steps"]
        if step.get("id") == "recipe"
    )
    assert model_recipe["env"]["TIER"] == (
        "${{ inputs.light_perf && 'light_perf' || 'model_sanity' }}"
    )
    assert model_recipe["env"]["PRESET"] == "${{ matrix.model.preset || '' }}"
    pr_wf = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ppu-build-and-test.yaml").read_text()
    )
    assert (
        pr_wf["jobs"]["recipe-sanity"]["uses"]
        == "./.github/workflows/_ppu-recipe-fast-sanity.yaml"
    )
    nightly_wf = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ppu-accuracy-nightly.yaml").read_text()
    )
    assert (
        nightly_wf["jobs"]["recipe-model-sanity"]["uses"]
        == "./.github/workflows/_ppu-recipe-model-sanity.yaml"
    )
    script = CI_DIR / "ppu_e2e_recipe_sanity.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    ("tier", "expected_install"),
    [
        ("model_sanity", True),
        ("fast_sanity", False),
    ],
)
def test_recipe_evalscope_install_preserves_runtime_numpy(
    tmp_path: Path, tier: str, expected_install: bool
) -> None:
    script = (CI_DIR / "ppu_e2e_recipe_sanity.sh").read_text()
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("torch===2.13.0\n")
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:] == ['-', 'transformers', '']:\n"
        "    print('transformers==5.19.0')\n"
        "elif sys.argv[1] == '-c' and 'version(\"numpy\")' in sys.argv[2]:\n"
        "    print('1.26.4')\n"
        "elif sys.argv[1] == '-c':\n"
        "    assert sys.argv[2] == 'from evalscope import TaskConfig, run_task'\n"
        "    print('import evalscope')\n"
        "else:\n"
        "    assert sys.argv[1:4] == ['-m', 'pip', 'install']\n"
        "    if '--dry-run' in sys.argv:\n"
        "        sys.exit(1)\n"
        "    print(sys.argv[-1], Path(os.environ['PIP_CONSTRAINT']).read_text().split())\n"
    )
    python.chmod(0o755)
    start = script.index('--constraints "${PIP_CONSTRAINT}"')
    start = script.index("\n", start) + 1
    end = script.index('python "${CI_SCRIPT_DIR}/ppu_image_stack.py" verify')
    result = subprocess.run(
        ["bash", "-euc", script[start:end]],
        env={
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PIP_CONSTRAINT": str(constraints),
            "TIER": tier,
            "ROOT_DIR": str(ROOT),
            "CI_SCRIPT_DIR": str(CI_DIR),
            "SKIP_WHEEL_INSTALL": "false",
            "vllm_wheel": "vllm.whl",
            "sail_wheel": "sail.whl",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    expected = ["torch===2.13.0"]
    if expected_install:
        expected.extend(["numpy===1.26.4", "pyarrow<26"])
    packages = ["vllm.whl", "sail.whl", "transformers==5.19.0"]
    if expected_install:
        packages.append("evalscope==1.14.1")
    expected_output = [f"{package} {expected}" for package in packages]
    if expected_install:
        expected_output.append("import evalscope")
    assert result.stdout.splitlines() == expected_output


def test_recipe_proxy_preserved_for_pip_and_cleared_before_platform_check(
    tmp_path: Path,
) -> None:
    script = (CI_DIR / "ppu_e2e_recipe_sanity.sh").read_text(encoding="utf-8")
    verify_idx = script.index('ppu_image_stack.py" verify')
    platform_idx = script.index("record_phase platform_check")
    unset_marker = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY"
    )
    unset_idx = script.index(unset_marker)
    assert verify_idx < unset_idx < platform_idx
    assert (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY" not in script[:verify_idx]
    )

    deps_script = CI_DIR / "ppu_ci_deps.sh"
    log_file = tmp_path / "pip-calls.log"
    python_bin = tmp_path / "python"
    python_bin.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "proxy = os.environ.get('https_proxy', '')\n"
        f"with Path({str(log_file)!r}).open('a', encoding='utf-8') as f:\n"
        "    f.write(f'{proxy}|{\" \".join(sys.argv[1:])}\\n')\n"
        "if os.environ.get('FAIL_PROXIED') == '1' and proxy:\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )
    python_bin.chmod(0o755)

    # First succeeds directly via proxy without retrying unproxied.
    subprocess.run(
        [
            "bash",
            "-euc",
            f'source "{deps_script}" && ppu_ci_pip_install_online evalscope==1.14.1',
        ],
        env={
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "https_proxy": "http://proxy.invalid:8080",
        },
        check=True,
    )
    assert log_file.read_text(encoding="utf-8").splitlines() == [
        "http://proxy.invalid:8080|-m pip install evalscope==1.14.1"
    ]

    # When proxied pip fails, it retries once with proxy env vars unset.
    log_file.unlink()
    subprocess.run(
        [
            "bash",
            "-euc",
            f'source "{deps_script}" && ppu_ci_pip_install_online evalscope==1.14.1',
        ],
        env={
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "https_proxy": "http://proxy.invalid:8080",
            "FAIL_PROXIED": "1",
        },
        check=True,
    )
    assert log_file.read_text(encoding="utf-8").splitlines() == [
        "http://proxy.invalid:8080|-m pip install evalscope==1.14.1",
        "|-m pip install evalscope==1.14.1",
    ]


def test_prediction_only_file_cannot_supply_baseline(tmp_path: Path) -> None:
    (tmp_path / "predictions.jsonl").write_text(
        json.dumps({"id": "q0", "prediction": "text must not be published"}) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "per_question.jsonl"
    result = ppu_recipe_runner._extract_per_question_evalscope(
        tmp_path, output, expected_count=1, aggregate_score=1.0, aggregate_num=1
    )
    assert result["count"] == 0
    assert result["status"] == "baseline_incomplete"
    assert output.read_text(encoding="utf-8") == ""


def _review_fixture(run: str = "a") -> list[dict]:
    path = (
        ROOT
        / "tests"
        / "ut"
        / "fixtures"
        / (f"evalscope_1_14_1_gsm8k_main_reviews_{run}.jsonl")
    )
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_review(root: Path, rows: list[dict], model: str = "fixture") -> Path:
    path = root / "20261118_102334" / "reviews" / model / "gsm8k_main.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _extract_review(root: Path) -> tuple[dict, list[dict]]:
    report = json.loads(
        (ROOT / "tests/ut/fixtures/evalscope_1_14_1_gsm8k_report_v2.json").read_text()
    )
    primary = next(
        metric
        for metric in report["metrics"]
        if metric["identity"] == report["primary_metric_identity"]
    )
    output = root / "per_question.jsonl"
    result = ppu_recipe_runner._extract_per_question_evalscope(
        root,
        output,
        expected_count=12,
        aggregate_score=primary["score"],
        aggregate_num=primary["num"],
    )
    records = [json.loads(line) for line in output.read_text().splitlines()]
    return result, records


@pytest.mark.parametrize("generation", ["plain answer", "answer\u2028step\u0085result"])
def test_extract_review_uses_only_jsonl_newlines(
    tmp_path: Path, generation: str
) -> None:
    rows = _review_fixture()
    rows[0]["prediction"] = {"content": generation}
    source = _write_review(tmp_path, rows)
    assert generation in source.read_text(encoding="utf-8")

    result, records = _extract_review(tmp_path)

    assert result["status"] == "baseline_established"
    assert result["count"] == result["unique_ids"] == len(rows)
    assert result["unscored"] == 0
    assert records[0] == {"question_id": "6", "correct": True, "score": 1.0}


@pytest.mark.parametrize("prediction_first", [False, True])
def test_extract_real_review_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prediction_first: bool
) -> None:
    monkeypatch.setattr(
        ppu_recipe_runner.importlib.metadata, "version", lambda name: "1.14.1"
    )
    source = _write_review(tmp_path, _review_fixture())
    if prediction_first:
        (tmp_path / "000_predictions.jsonl").write_text(
            json.dumps({"id": "wrong", "prediction": "not a scored review"}) + "\n"
        )
        wrong_subset = source.with_name("gsm8k_other.jsonl")
        wrong_subset.write_text(source.read_text())
        wrong_dataset = source.with_name("aime24_main.jsonl")
        wrong_dataset.write_text(source.read_text())
    result, records = _extract_review(tmp_path)
    assert result["status"] == "baseline_established"
    assert result["reasons"] == []
    assert result["count"] == result["unique_ids"] == 12
    assert result["unscored"] == 0
    assert result["correct_sum"] == 6
    assert result["source_file"] == str(source.relative_to(tmp_path))
    assert result["evalscope_version"] == "1.14.1"
    assert result["dataset"] == "gsm8k"
    assert result["subset"] == "main"
    assert records[0] == {"question_id": "6", "correct": True, "score": 1.0}
    assert all(set(item) == {"question_id", "correct", "score"} for item in records)


@pytest.mark.parametrize("shape", ["accuracy", "acc", "numeric"])
def test_extract_binary_accuracy_shapes(tmp_path: Path, shape: str) -> None:
    rows = _review_fixture()
    for row in rows:
        score = row["sample_score"]["score"]
        value = score["value"]["accuracy"]
        score["value"] = value if shape == "numeric" else {shape: value}
    _write_review(tmp_path, rows)
    result, records = _extract_review(tmp_path)
    assert result["status"] == "baseline_established"
    assert sum(item["correct"] for item in records) == 6


@pytest.mark.parametrize(
    "case", ["prediction", "null", "fractional", "wrong_metric", "error", "malformed"]
)
def test_extract_unscored_rows_are_excluded(tmp_path: Path, case: str) -> None:
    rows = _review_fixture()
    if case == "prediction":
        rows[0].pop("sample_score")
        rows[0]["prediction"] = "not scored"
    elif case == "null":
        rows[0]["sample_score"]["score"]["value"] = None
    elif case == "fractional":
        rows[0]["sample_score"]["score"]["value"] = {"accuracy": 0.75}
    elif case == "wrong_metric":
        rows[0]["sample_score"]["score"]["value"] = {"latency": 1.0}
    elif case == "error":
        rows[0]["sample_score"]["score"]["status"] = "error"
    source = _write_review(tmp_path, rows)
    if case == "malformed":
        source.write_text(source.read_text() + "{broken json\n")
    result, records = _extract_review(tmp_path)
    assert result["status"] == "baseline_incomplete"
    assert result["unscored"] == 1
    assert any("unscored items present" in reason for reason in result["reasons"])
    assert len(records) == (12 if case == "malformed" else 11)
    assert all(item["correct"] is not None for item in records)


@pytest.mark.parametrize("candidates", [0, 2])
def test_review_source_must_be_unique(tmp_path: Path, candidates: int) -> None:
    for i in range(candidates):
        _write_review(tmp_path, _review_fixture(), model=f"fixture-{i}")
    result, records = _extract_review(tmp_path)
    assert result["status"] == "baseline_incomplete"
    assert result["source_file"] is None
    assert any("review file" in reason for reason in result["reasons"])
    assert records == []


def test_review_ids_pair_across_real_run_row_orders(tmp_path: Path) -> None:
    assert _review_fixture("a") != _review_fixture("b")
    paired = []
    for run in ("a", "b"):
        root = tmp_path / run
        _write_review(root, _review_fixture(run))
        result, records = _extract_review(root)
        assert result["status"] == "baseline_established"
        paired.append({item["question_id"]: item["correct"] for item in records})
    assert paired[0] == paired[1]


@pytest.mark.parametrize("missing", [False, True])
def test_review_uses_dataset_index_not_line_number(
    tmp_path: Path, missing: bool
) -> None:
    rows = _review_fixture()
    rows[0]["sample_score"].pop("sample_id")
    if missing:
        rows[0].pop("index")
    _write_review(tmp_path, rows)
    result, records = _extract_review(tmp_path)
    if missing:
        assert result["status"] == "baseline_incomplete"
        assert any(
            "missing stable question ID" in reason for reason in result["reasons"]
        )
        assert len(records) == 11
    else:
        assert result["status"] == "baseline_established"
        assert records[0]["question_id"] == "6"


def test_review_output_drops_all_text(tmp_path: Path) -> None:
    rows = _review_fixture()
    for row in rows:
        row["messages"] = [{"role": "user", "content": "private question"}]
        row["prediction"] = "private prediction"
        row["sample_score"]["score"]["explanation"] = "private explanation"
    _write_review(tmp_path, rows)
    _, records = _extract_review(tmp_path)
    assert all(set(item) == {"question_id", "correct", "score"} for item in records)
    assert "private" not in (tmp_path / "per_question.jsonl").read_text()


def _baseline_records(count: int = 10) -> list[dict[str, object]]:
    return [
        {"question_id": str(i), "correct": i % 2 == 0, "score": float(i % 2 == 0)}
        for i in range(count)
    ]


def test_per_question_baseline_established() -> None:
    records = _baseline_records()
    original = copy.deepcopy(records)
    result = ppu_recipe_runner.assess_per_question_baseline(
        records, expected_count=10, aggregate_score=0.5, aggregate_num=10
    )
    assert result == {
        "status": "baseline_established",
        "reasons": [],
        "count": 10,
        "unique_ids": 10,
        "unscored": 0,
        "correct_sum": 5,
    }
    assert records == original


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("duplicate", "duplicate ID"),
        ("missing_id", "missing stable question ID"),
        ("empty_id", "missing stable question ID"),
        ("count", "count mismatch"),
        ("unscored", "unscored items present"),
        ("null", "unscored items present"),
        ("aggregate_count", "inconsistent with aggregate summary"),
        ("aggregate_score", "inconsistent with aggregate summary"),
        ("nonfinite", "inconsistent with aggregate summary"),
    ],
)
def test_per_question_baseline_incomplete(case: str, reason: str) -> None:
    records = _baseline_records()
    expected_count, aggregate_num, aggregate_score, unscored = 10, 10, 0.5, 0
    if case == "duplicate":
        records[1]["question_id"] = records[0]["question_id"]
    elif case == "missing_id":
        records[0]["question_id"] = None
    elif case == "empty_id":
        records[0]["question_id"] = ""
    elif case == "count":
        records = _baseline_records(1318)
        expected_count, aggregate_num, aggregate_score = 1319, 1318, 0.5
    elif case == "unscored":
        unscored = 1
    elif case == "null":
        records[1]["correct"] = None
    elif case == "aggregate_count":
        aggregate_num = 11
    elif case == "aggregate_score":
        aggregate_score = 0.6
    elif case == "nonfinite":
        aggregate_score = float("nan")
    result = ppu_recipe_runner.assess_per_question_baseline(
        records,
        expected_count=expected_count,
        aggregate_score=aggregate_score,
        aggregate_num=aggregate_num,
        unscored=unscored,
    )
    assert result["status"] == "baseline_incomplete"
    assert any(reason in item for item in result["reasons"])
    if case in {"unscored", "null"}:
        assert result["unscored"] == 1


def test_per_question_baseline_reconciles_rounded_full_report() -> None:
    records = [
        {"question_id": str(i), "correct": i < 1278, "score": float(i < 1278)}
        for i in range(1319)
    ]
    result = ppu_recipe_runner.assess_per_question_baseline(
        records, expected_count=1319, aggregate_score=0.9689, aggregate_num=1319
    )
    assert result["status"] == "baseline_established"
    assert result["correct_sum"] == 1278
    records[0]["correct"] = False
    records[0]["score"] = 0.0
    result = ppu_recipe_runner.assess_per_question_baseline(
        records, expected_count=1319, aggregate_score=0.9689, aggregate_num=1319
    )
    assert abs(1277 / 1319 - 0.9689) < 1 / 1319
    assert result["status"] == "baseline_incomplete"
    assert "inconsistent with aggregate summary" in result["reasons"]


def test_empty_per_question_baseline_is_incomplete() -> None:
    result = ppu_recipe_runner.assess_per_question_baseline(
        [], expected_count=1319, aggregate_score=0.0, aggregate_num=0
    )
    assert result["status"] == "baseline_incomplete"
    assert result["count"] == result["unique_ids"] == result["correct_sum"] == 0


def test_resolve_recipe_reports_enabled_features() -> None:
    dsv4_recipe = RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Flash.yaml"
    dsv4_policy = POLICY_DIR / "models" / "deepseek-v4-flash.yaml"
    assert (
        ppu_recipe.resolve_recipe(
            dsv4_recipe, policy_path=dsv4_policy, tier="model_sanity"
        )["enabled_features"]
        == []
    )
    assert ppu_recipe.resolve_recipe(
        dsv4_recipe, preset="dp_ep_low_latency", cache="enabled"
    )["enabled_features"] == ["tool_calling", "reasoning", "spec_decoding"]

    glm_recipe = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    glm_policy = POLICY_DIR / "models" / "glm-5.3.yaml"
    assert ppu_recipe.resolve_recipe(
        glm_recipe, policy_path=glm_policy, tier="fast_sanity"
    )["enabled_features"] == ["tool_calling", "reasoning"]


def test_checked_in_recipe_matrix_doc_is_up_to_date() -> None:
    expected = ppu_recipe.render_ci_matrix_markdown()
    assert ppu_recipe.DEFAULT_MATRIX_DOC.is_file()
    assert ppu_recipe.DEFAULT_AUTHORING_DOC.is_file()
    actual = ppu_recipe.DEFAULT_MATRIX_DOC.read_text(encoding="utf-8")
    authoring = ppu_recipe.DEFAULT_AUTHORING_DOC.read_text(encoding="utf-8")
    assert actual == expected, (
        "tests/ppu/README.md is out of date; regenerate with: "
        "python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/README.md"
    )
    assert ppu_recipe._scan_text(actual, context="tests/ppu/README.md") == []
    assert (
        ppu_recipe._scan_text(
            authoring, context="tests/ppu/AUTHORING.md", allow_loopback=True
        )
        == []
    )
    assert "[AUTHORING.md](AUTHORING.md)" in actual
    assert "## PR CI (`fast_sanity`)" in actual
    assert "## Nightly CI — Recipe (`model_sanity`)" in actual
    assert "## Registered Serving Presets (Benchmark & Disagg Catalog)" in actual
    assert "Remaining Legacy Accuracy Cases" not in actual
    assert "Replaces legacy" not in actual
    assert "ppu_e2e_models.json" not in actual
    assert "`default` (none)" in actual
    assert "`tool_calling`, `reasoning`" in actual
    fast_section = actual.split("## PR CI (`fast_sanity`)", 1)[1].split(
        "## Nightly CI — Recipe (`model_sanity`)", 1
    )[0]
    nightly_section = actual.split("## Nightly CI — Recipe (`model_sanity`)", 1)[
        1
    ].split("## Registered Serving Presets (Benchmark & Disagg Catalog)", 1)[0]
    catalog_section = actual.split(
        "## Registered Serving Presets (Benchmark & Disagg Catalog)", 1
    )[1]
    assert "`glm-5.3-decode`" in fast_section
    assert "`glm-5.3-decode`" not in nightly_section
    for token in (
        "— (baseline)",
        "`fp8` (`fp8`)",
        "`decode_ep`",
        "`pd_prefill`",
        "`pd_decode`",
        "`multi_node_ep` (4x8)",
        "`pd_disagg` (prefill)",
        "`pd_disagg` (decode)",
    ):
        assert token in catalog_section
    assert "`default` (baseline)" not in catalog_section
    for slug in ("deepseek-v4-flash", "glm-5.3", "deepseek-v4-flash-dp-ep"):
        assert f"[`{slug}`]" in nightly_section
    assert "eval-gsm8k" in nightly_section
    assert "±0.02" in nightly_section


def test_render_matrix_cli_check_passes_and_detects_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ppu_recipe.main(["render-matrix", "--check"]) == 0

    missing = tmp_path / "missing.md"
    assert ppu_recipe.main(["render-matrix", "--output", str(missing), "--check"]) == 1
    assert "matrix doc missing" in capsys.readouterr().err

    target = tmp_path / "README.md"
    target.write_text("# stale\n", encoding="utf-8")
    assert ppu_recipe.main(["render-matrix", "--output", str(target), "--check"]) == 1
    assert "matrix doc out of date" in capsys.readouterr().err

    assert ppu_recipe.main(["render-matrix", "--output", str(target)]) == 0
    assert ppu_recipe.main(["render-matrix", "--output", str(target), "--check"]) == 0
    assert target.read_text(encoding="utf-8") == ppu_recipe.render_ci_matrix_markdown()


@pytest.mark.requires_runtime
def test_runtime_vllm_parser_validates_checked_in_recipes() -> None:
    pytest.importorskip("vllm")
    files = _yaml_files()
    report = ppu_recipe.validate_paths(files, vllm_parser_mode="required")
    assert report["parser_checked"] is True
    assert report["checked_flag_sets"] >= 10


def _write_checkpoint(
    root: Path,
    config: dict,
    *,
    weight_keys: list[str] | None = None,
    single_safetensors: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if weight_keys is not None:
        if single_safetensors:
            header = {
                key: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
                for key in weight_keys
            }
            header_bytes = json.dumps(header).encode("utf-8")
            (root / "model.safetensors").write_bytes(
                len(header_bytes).to_bytes(8, "little") + header_bytes + b"\x00\x00"
            )
        else:
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {"weight_map": {k: "shard.safetensors" for k in weight_keys}}
                ),
                encoding="utf-8",
            )
    return root


@pytest.mark.parametrize(
    (
        "case_name",
        "config",
        "weight_keys",
        "flags",
        "expected_layers",
        "expected_reason",
    ),
    [
        (
            "homogeneous_dense_with_binary_safetensors",
            {"model_type": "llama", "num_hidden_layers": 32},
            [f"model.layers.{i}.mlp.down_proj.weight" for i in range(32)],
            [],
            2,
            "inferred_prefix_cover",
        ),
        (
            "first_dense_then_moe_kimi_style",
            {
                "model_type": "kimi_moe",
                "num_hidden_layers": 61,
                "first_k_dense_replace": 1,
            },
            ["model.layers.0.mlp.down_proj.weight"]
            + [f"model.layers.{i}.mlp.experts.0.w1.weight" for i in range(1, 61)],
            [],
            2,
            "inferred_prefix_cover",
        ),
        (
            "vlm_vision_tower_excluded_minimax_style",
            {
                "model_type": "minimax_m3_vl",
                "vision_config": {"num_hidden_layers": 32},
                "text_config": {
                    "model_type": "minimax_m3",
                    "num_hidden_layers": 60,
                    "moe_layer_freq": [0, 0, 0] + [1] * 57,
                },
            },
            [
                f"vision_tower.encoder.layers.{i}.self_attn.q_proj.weight"
                for i in range(32)
            ]
            + [f"language_model.model.layers.{i}.mlp.fc1.weight" for i in range(3)]
            + [
                f"language_model.model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight"
                for i in range(3, 60)
                for e in (0, 1)
            ],
            [],
            4,
            "inferred_prefix_cover",
        ),
        (
            "hybrid_linear_full_attention_with_ple_qwen_style",
            {
                "model_type": "qwen3_5",
                "text_config": {
                    "num_hidden_layers": 48,
                    "full_attention_interval": 4,
                    "ple_layer_ids": [2],
                    "layer_types": (
                        [
                            "linear_attention",
                            "linear_attention",
                            "linear_attention",
                            "full_attention",
                        ]
                        * 12
                    ),
                },
            },
            None,
            [],
            4,
            "inferred_prefix_cover",
        ),
        (
            "mtp_padded_compress_ratios_dsv4_flash_style",
            {
                "model_type": "deepseek_v4",
                "num_hidden_layers": 43,
                "num_nextn_predict_layers": 3,
                "compress_ratios": [0, 0, 4, 128] + [4, 128] * 21,
            },
            ["model.layers.0.mlp.down_proj.weight"]
            + ["model.layers.1.mlp.experts.0.w1.weight"]
            + [
                "model.layers.2.mlp.experts.0.w1.weight",
                "model.layers.2.self_attn.compressor.weight",
                "model.layers.2.engram.weight",
            ]
            + [f"model.layers.{i}.mlp.experts.0.w1.weight" for i in range(3, 44)]
            + [f"model.layers.{i}.self_attn.compressor.weight" for i in range(3, 44)],
            [],
            5,
            "inferred_prefix_cover",
        ),
        (
            "dense_linear_sparse_dsa_glm_flash_style",
            {
                "model_type": "glm5_moe_lite",
                "num_hidden_layers": 45,
                "first_k_dense_replace": 3,
                "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42,
                "layer_types": ["linear_attention"] * 4
                + ["deepseek_sparse_attention"] * 41,
            },
            None,
            [],
            5,
            "inferred_prefix_cover",
        ),
        (
            "dense_shared_full_indexer_glm53_style",
            {
                "model_type": "glm5_moe",
                "num_hidden_layers": 78,
                "first_k_dense_replace": 3,
                "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
                "indexer_types": ["full"] * 3 + ["shared"] * 3 + ["full"] * 72,
            },
            None,
            [],
            7,
            "inferred_prefix_cover",
        ),
        (
            "segmented_deepseek_v41_uses_full_layers",
            {"model_type": "deepseek_v41", "num_hidden_layers": 40},
            [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(40)],
            [],
            None,
            "segmented_architecture",
        ),
        (
            "unknown_segmented_20_plus_20_exceeds_cap_uses_full",
            {"model_type": "custom_hybrid_enc_dec", "num_hidden_layers": 40},
            [f"model.layers.{i}.encoder_attn.q_proj.weight" for i in range(20)]
            + [f"model.layers.{i}.decoder_attn.q_proj.weight" for i in range(20, 40)],
            [],
            None,
            "exceeds_override_cap",
        ),
        (
            "tail_layer_specialization_exceeds_cap_uses_full",
            {
                "model_type": "custom_moe",
                "num_hidden_layers": 45,
                "moe_layers_enum": "3..44",
                "swiglu_limits": [7.0] * 43 + [None, None],
            },
            None,
            [],
            None,
            "exceeds_override_cap",
        ),
        (
            "online_quantization_flag_uses_full_layers",
            {"model_type": "qwen3_5", "num_hidden_layers": 64},
            [f"model.layers.{i}.mlp.down_proj.weight" for i in range(64)],
            ["--quantization", "w8a8_dynamic_token_symmetric_channel"],
            None,
            "online_quantization",
        ),
        (
            "auto_map_without_weights_or_config_schedule_fails_safe_to_full",
            {
                "model_type": "opaque_custom",
                "num_hidden_layers": 32,
                "auto_map": {
                    "AutoModelForCausalLM": "modeling_opaque.OpaqueForCausalLM"
                },
            },
            None,
            [],
            None,
            "missing_weight_metadata",
        ),
        (
            "compressed_tensors_tail_module_regex_ignore_uses_full",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": [r"re:^model\.layers\.31\.mlp\.down_proj$"],
                },
            },
            None,
            ["--load-format", "dummy"],
            None,
            "exceeds_override_cap",
        ),
        (
            "compressed_tensors_prefix_module_regex_ignore_selects_3l",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": [r"re:^model\.layers\.(0|1)\.mlp\.down_proj$"],
                },
            },
            None,
            ["--load-format", "dummy"],
            3,
            "inferred_prefix_cover",
        ),
        (
            "quark_tail_exclude_and_layer_quant_config_uses_full",
            {
                "model_type": "deepseek_v4",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "quark",
                    "exclude": ["layers.31.ffn.shared_experts"],
                },
            },
            None,
            ["--load-format", "dummy"],
            None,
            "exceeds_override_cap",
        ),
        (
            "quark_layer_quant_config_regex_tail_uses_full",
            {
                "model_type": "deepseek_v4",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "quark",
                    "layer_quant_config": {
                        r"re:layers\.31\.ffn\.shared_experts\.w1": {
                            "weight": {"dtype": "bf16"}
                        }
                    },
                },
            },
            None,
            ["--load-format", "dummy"],
            None,
            "exceeds_override_cap",
        ),
        (
            "compressed_tensors_config_groups_tail_target_uses_full",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "group_tail": {
                            "targets": [r"re:^model\.layers\.31\.self_attn\.q_proj$"],
                            "weights": {"num_bits": 16},
                        }
                    },
                },
            },
            None,
            ["--load-format", "dummy"],
            None,
            "exceeds_override_cap",
        ),
        (
            "unresolved_layer_specific_quant_regex_fails_safe_to_full",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": [r"re:^model\.layers\.31\.custom_proprietary_proj$"],
                },
            },
            None,
            ["--load-format", "dummy"],
            None,
            "unresolved_quantization_rule",
        ),
        (
            "uniform_router_and_lm_head_quant_regex_control_selects_2l",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": [r"re:.*lm_head$", r"re:.*\.mlp\.gate$"],
                },
            },
            None,
            ["--load-format", "dummy"],
            2,
            "inferred_prefix_cover",
        ),
    ],
)
def test_infer_fast_sanity_layer_override_archetypes(
    tmp_path: Path,
    case_name: str,
    config: dict,
    weight_keys: list[str] | None,
    flags: list[str],
    expected_layers: int | None,
    expected_reason: str,
) -> None:
    ckpt_dir = _write_checkpoint(
        tmp_path / case_name,
        config,
        weight_keys=weight_keys,
        single_safetensors=(case_name == "homogeneous_dense_with_binary_safetensors"),
    )
    info = ppu_recipe.infer_fast_sanity_layer_override(ckpt_dir, flags=flags)
    assert info["layer_override"] == expected_layers
    assert info["reason"] == expected_reason
    assert str(tmp_path) not in json.dumps(info)
    ppu_recipe.redact_and_verify_public_payload(info, allow_loopback=True)


@pytest.mark.parametrize(
    "bad_override",
    [0, -2, True, False, 2.5, "bogus", "2"],
)
def test_validate_policy_rejects_invalid_layer_override(bad_override: object) -> None:
    policy = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    policy["tiers"]["fast_sanity"]["layer_override"] = bad_override
    with pytest.raises(
        ppu_recipe.ValidationError, match=r"fast_sanity\.layer_override"
    ):
        ppu_recipe.validate_policy_structure(policy, context="test policy")


def test_resolve_cli_supports_auto_int_and_full_layer_override(
    capsys: pytest.CaptureFixture[str],
) -> None:
    recipe = str(RECIPES_DIR / "zai-org" / "GLM-5.3.yaml")
    policy = str(POLICY_DIR / "models" / "glm-5.3.yaml")
    for cli_val, expected in (("auto", "auto"), ("5", 5), ("full", None)):
        assert (
            ppu_recipe.main(
                [
                    "resolve",
                    "--recipe",
                    recipe,
                    "--policy",
                    policy,
                    "--tier",
                    "fast_sanity",
                    "--layer-override",
                    cli_val,
                ]
            )
            == 0
        )
        out = json.loads(capsys.readouterr().out)
        assert out["layer_override"] == expected
        if type(expected) is int:
            idx = out["flags"].index("--hf-overrides")
            assert json.loads(out["flags"][idx + 1]) == {"num_hidden_layers": expected}
        else:
            assert "--hf-overrides" not in out["flags"]


def test_resolve_and_runner_emit_nested_hf_overrides_for_nested_text_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub_cache = tmp_path / "hub_cache"
    rev = "3" * 40
    qwen_snap = hub_cache / "models--Qwen--Qwen3.8-27B" / "snapshots" / rev
    (qwen_snap.parent.parent / "refs").mkdir(parents=True)
    (qwen_snap.parent.parent / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")
    _write_checkpoint(
        qwen_snap,
        {
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_attention_heads": 24,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "layer_types": (
                    [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ]
                    * 16
                ),
            },
        },
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    qwen_recipe = RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml"
    qwen_policy = POLICY_DIR / "models" / "qwen3.8-27b.yaml"
    resolved = ppu_recipe.resolve_recipe(
        qwen_recipe, policy_path=qwen_policy, tier="fast_sanity", layer_override=4
    )
    ov_idx = resolved["argv"].index("--hf-overrides")
    assert json.loads(resolved["argv"][ov_idx + 1]) == {
        "text_config": {"num_hidden_layers": 4}
    }

    launched_calls: list[tuple[list[str], Path | None]] = []
    fake_proc = type("FakeProc", (), {"pid": 999999})()
    monkeypatch.setattr(
        ppu_recipe_runner,
        "_launch_resolved_server",
        lambda res, **kw: (
            launched_calls.append((list(res["argv"]), kw.get("model_dir"))),
            fake_proc,
        )[1],
    )
    monkeypatch.setattr(ppu_recipe_runner, "_stop_server", lambda *a, **kw: None)
    monkeypatch.setattr(ppu_recipe_runner, "_wait_server_ready", lambda *a, **kw: 5.0)
    monkeypatch.setattr(
        ppu_recipe_runner,
        "_send_chat_probe",
        lambda **kw: {
            "status": "pass",
            "elapsed_s": 0.2,
            "finish_reason": "stop",
            "content_chars": 2,
            "completion_tokens": 1,
        },
    )
    monkeypatch.setattr(
        ppu_recipe_runner,
        "_send_stream_chat_probe",
        lambda **kw: {"status": "pass", "elapsed_s": 0.15, "content_chars": 2},
    )
    auto_qwen_policy = tmp_path / "qwen-auto.yaml"
    pol_doc = yaml.safe_load(qwen_policy.read_text(encoding="utf-8"))
    pol_doc["tiers"]["fast_sanity"]["layer_override"] = "auto"
    auto_qwen_policy.write_text(yaml.safe_dump(pol_doc), encoding="utf-8")

    summary = ppu_recipe_runner.run_fast_sanity(
        recipe_path=qwen_recipe,
        policy_path=auto_qwen_policy,
        results_dir=tmp_path / "qwen_out",
        parser_mode="skip",
    )
    assert summary["status"] == "pass"
    assert summary["layer_inference"]["layer_override"] == 4
    assert len(launched_calls) == 1
    launched_argv, launched_model_dir = launched_calls[0]
    assert launched_model_dir == qwen_snap
    run_ov_idx = launched_argv.index("--hf-overrides")
    assert json.loads(launched_argv[run_ov_idx + 1]) == {
        "text_config": {"num_hidden_layers": 4}
    }

    # Nested llm_config, thinker_config.text_config, dual root+text, and text-only control
    llm_ckpt = _write_checkpoint(
        tmp_path / "llm_vlm",
        {"model_type": "internvl_chat", "llm_config": {"num_hidden_layers": 32}},
    )
    assert ppu_recipe.build_layer_hf_overrides(3, llm_ckpt) == {
        "llm_config": {"num_hidden_layers": 3}
    }
    assert ppu_recipe.infer_fast_sanity_layer_override(llm_ckpt)["layer_override"] == 2

    omni_ckpt = _write_checkpoint(
        tmp_path / "omni_vlm",
        {
            "model_type": "qwen2_5_omni",
            "thinker_config": {"text_config": {"num_hidden_layers": 28}},
        },
    )
    assert ppu_recipe.build_layer_hf_overrides(4, omni_ckpt) == {
        "thinker_config": {"text_config": {"num_hidden_layers": 4}}
    }

    dual_ckpt = _write_checkpoint(
        tmp_path / "dual_vlm",
        {
            "model_type": "custom_vlm",
            "num_hidden_layers": 40,
            "text_config": {"num_hidden_layers": 40},
        },
    )
    assert ppu_recipe.build_layer_hf_overrides(4, dual_ckpt) == {
        "num_hidden_layers": 4,
        "text_config": {"num_hidden_layers": 4},
    }

    flat_ckpt = _write_checkpoint(
        tmp_path / "flat_text",
        {"model_type": "llama", "num_hidden_layers": 64},
    )
    assert ppu_recipe.build_layer_hf_overrides(4, flat_ckpt) == {"num_hidden_layers": 4}


def test_resolve_local_checkpoint_dir_honors_hf_hub_cache_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_home = tmp_path / "hf-home"
    hub_cache = tmp_path / "configured-hub-cache"
    model_id = "Example/LayerCoverage"
    for root, rev, dense_k in (
        (hf_home / "hub", "a" * 40, 1),
        (hub_cache, "b" * 40, 3),
    ):
        repo_dir = root / "models--Example--LayerCoverage"
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / "main").write_text(rev, encoding="utf-8")
        _write_checkpoint(
            repo_dir / "snapshots" / rev,
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "first_k_dense_replace": dense_k,
            },
        )

    both_env = {
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hub_cache),
        "HF_HUB_OFFLINE": "1",
    }
    selected = ppu_recipe.resolve_local_checkpoint_dir(model_id, env=both_env)
    assert selected == hub_cache / "models--Example--LayerCoverage" / "snapshots" / (
        "b" * 40
    )
    assert ppu_recipe.infer_fast_sanity_layer_override(selected)["layer_override"] == 4

    home_only = ppu_recipe.resolve_local_checkpoint_dir(
        model_id, env={"HF_HOME": str(hf_home)}
    )
    assert home_only == (
        hf_home / "hub" / "models--Example--LayerCoverage" / "snapshots" / ("a" * 40)
    )
    assert ppu_recipe.infer_fast_sanity_layer_override(home_only)["layer_override"] == 2

    # Explicit HF_HUB_CACHE must not silently fall back to stale HF_HOME/hub
    empty_hub = tmp_path / "empty-hub-cache"
    empty_hub.mkdir()
    assert (
        ppu_recipe.resolve_local_checkpoint_dir(
            model_id,
            env={"HF_HOME": str(hf_home), "HF_HUB_CACHE": str(empty_hub)},
        )
        is None
    )


def test_default_hub_cache_resolves_nested_overrides_without_hf_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "HOME",
    ):
        monkeypatch.delenv(var, raising=False)

    virtual_home = tmp_path / "virtual-home"
    rev = "a" * 40
    qwen_snap = (
        virtual_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen3.8-27B"
        / "snapshots"
        / rev
    )
    (qwen_snap.parent.parent / "refs").mkdir(parents=True)
    (qwen_snap.parent.parent / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")
    _write_checkpoint(
        qwen_snap,
        {
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_attention_heads": 24,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
            },
        },
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: virtual_home))

    assert ppu_recipe.resolve_local_checkpoint_dir("Qwen/Qwen3.8-27B", env={}) == (
        qwen_snap
    )
    qwen_recipe = RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml"
    qwen_policy = POLICY_DIR / "models" / "qwen3.8-27b.yaml"
    resolved = ppu_recipe.resolve_recipe(
        qwen_recipe, policy_path=qwen_policy, tier="fast_sanity", layer_override=4
    )
    ov_idx = resolved["argv"].index("--hf-overrides")
    assert json.loads(resolved["argv"][ov_idx + 1]) == {
        "text_config": {"num_hidden_layers": 4}
    }

    # XDG_CACHE_HOME overrides HOME/.cache when HF_HOME / HF_HUB_CACHE are unset
    xdg_root = tmp_path / "xdg-cache"
    rev_xdg = "c" * 40
    xdg_snap = (
        xdg_root
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen3.8-27B"
        / "snapshots"
        / rev_xdg
    )
    (xdg_snap.parent.parent / "refs").mkdir(parents=True)
    (xdg_snap.parent.parent / "refs" / "main").write_text(
        f"{rev_xdg}\n", encoding="utf-8"
    )
    _write_checkpoint(
        xdg_snap,
        {
            "model_type": "qwen3_5",
            "text_config": {"num_hidden_layers": 64, "full_attention_interval": 4},
        },
    )
    assert (
        ppu_recipe.resolve_local_checkpoint_dir(
            "Qwen/Qwen3.8-27B",
            env={"HOME": str(virtual_home), "XDG_CACHE_HOME": str(xdg_root)},
        )
        == xdg_snap
    )
    assert (
        ppu_recipe.resolve_local_checkpoint_dir(
            "Qwen/Qwen3.8-27B",
            env={"HOME": str(virtual_home), "HF_HOME": "~/custom-empty-hf"},
        )
        is None
    )


def test_short_layer_dummy_empty_stream_content_falls_back_to_full_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub_cache = tmp_path / "hub"
    rev = "d" * 40
    snap = hub_cache / "models--Qwen--Qwen3.8-27B" / "snapshots" / rev
    (snap.parent.parent / "refs").mkdir(parents=True)
    (snap.parent.parent / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")
    _write_checkpoint(
        snap,
        {
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_attention_heads": 24,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
            },
        },
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    qwen_recipe = RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml"
    pol_doc = yaml.safe_load(
        (POLICY_DIR / "models" / "qwen3.8-27b.yaml").read_text(encoding="utf-8")
    )
    assert pol_doc["tiers"]["fast_sanity"]["layer_override"] is None
    pol_doc["tiers"]["fast_sanity"]["layer_override"] = "auto"
    auto_pol = tmp_path / "qwen-auto.yaml"
    auto_pol.write_text(yaml.safe_dump(pol_doc), encoding="utf-8")

    # 1) Short-stack dummy empty_stream_content falls back to full layers and passes
    seen_layers: list[int | None] = []

    def attempt_recover(*, layer_override, label, **kw):
        seen_layers.append(layer_override)
        if layer_override == 4:
            return {
                "mode": label,
                "layer_override": 4,
                "status": "fail",
                "error": "empty_stream_content",
                "cold_start_s": 294.0,
                "eval_s": 0.44,
                "config_digest": "a" * 64,
                "ppu_count": 2,
                "probe": {"status": "pass", "elapsed_s": 0.29},
                "stream_probe": {
                    "status": "fail",
                    "error": "empty_stream_content",
                    "elapsed_s": 0.15,
                },
            }
        return {
            "mode": label,
            "layer_override": None,
            "status": "pass",
            "cold_start_s": 303.0,
            "eval_s": 1.77,
            "config_digest": "b" * 64,
            "ppu_count": 2,
            "probe": {"status": "pass", "elapsed_s": 0.56},
            "stream_probe": {"status": "pass", "elapsed_s": 1.21, "content_chars": 64},
        }

    monkeypatch.setattr(ppu_recipe_runner, "_attempt_fast_sanity_once", attempt_recover)
    res_ok = ppu_recipe_runner.run_fast_sanity(
        recipe_path=qwen_recipe,
        policy_path=auto_pol,
        results_dir=tmp_path / "out_ok",
        parser_mode="skip",
    )
    assert seen_layers == [4, None]
    assert res_ok["status"] == "pass"
    assert res_ok["timings"]["cold_start_s"] == 303.0
    assert res_ok["timings"]["stream_s"] == 1.21

    # 2) Control: full-layer empty_stream_content still fails and records phase
    phase_file = tmp_path / "phase.txt"
    monkeypatch.setenv("PPU_RECIPE_PHASE_FILE", str(phase_file))

    def attempt_both_empty(*, layer_override, label, **kw):
        return {
            "mode": label,
            "layer_override": layer_override,
            "status": "fail",
            "error": "empty_stream_content",
            "cold_start_s": 100.0,
            "eval_s": 0.3,
            "config_digest": "c" * 64,
            "ppu_count": 2,
            "probe": {"status": "pass", "elapsed_s": 0.2},
            "stream_probe": {
                "status": "fail",
                "error": "empty_stream_content",
                "elapsed_s": 0.1,
            },
        }

    monkeypatch.setattr(
        ppu_recipe_runner, "_attempt_fast_sanity_once", attempt_both_empty
    )
    res_fail = ppu_recipe_runner.run_fast_sanity(
        recipe_path=qwen_recipe,
        policy_path=auto_pol,
        results_dir=tmp_path / "out_fail",
        parser_mode="skip",
    )
    assert res_fail["status"] == "fail"
    assert len(res_fail["attempts"]) == 2
    assert phase_file.read_text(encoding="utf-8").strip() == "empty_stream_content"

    # 3) Control: framing error (missing_done) on short stack fails fast without restart
    framing_layers: list[int | None] = []

    def attempt_missing_done(*, layer_override, label, **kw):
        framing_layers.append(layer_override)
        return {
            "mode": label,
            "layer_override": layer_override,
            "status": "fail",
            "error": "missing_done",
            "cold_start_s": 100.0,
            "eval_s": 0.3,
            "config_digest": "d" * 64,
            "ppu_count": 2,
            "probe": {"status": "pass", "elapsed_s": 0.2},
            "stream_probe": {
                "status": "fail",
                "error": "missing_done",
                "elapsed_s": 0.1,
            },
        }

    monkeypatch.setattr(
        ppu_recipe_runner, "_attempt_fast_sanity_once", attempt_missing_done
    )
    res_framing = ppu_recipe_runner.run_fast_sanity(
        recipe_path=qwen_recipe,
        policy_path=auto_pol,
        results_dir=tmp_path / "out_framing",
        parser_mode="skip",
    )
    assert framing_layers == [4]
    assert res_framing["status"] == "fail"
    assert phase_file.read_text(encoding="utf-8").strip() == "missing_done"

    # 4) Terminal attribution: when short-stack empty_stream_content falls back and
    #    fast_full fails in server_startup or chat_probe, digest/timings/phase/diagnostics
    #    must belong to fast_full rather than reverting to fast_2l's empty_stream_content.
    ppu_recipe_diagnostics = _load_module(
        "ppu_recipe_diagnostics", CI_DIR / "ppu_recipe_diagnostics.py"
    )
    for fail_stage, expected_diag in (
        ("server_startup", "server_startup_failed"),
        ("chat_probe", "chat_probe_failed"),
    ):
        priv_dir = tmp_path / f"priv_{fail_stage}"
        res_dir = priv_dir / "results"
        res_dir.mkdir(parents=True)
        (priv_dir / "runtime.log").write_text("started\n", encoding="utf-8")
        stage_phase = priv_dir / "recipe-phase.txt"
        monkeypatch.setenv("PPU_RECIPE_PHASE_FILE", str(stage_phase))

        def attempt_full_nonstream_fail(
            *,
            layer_override,
            label,
            _stage=fail_stage,
            _phase=stage_phase,
            **kw,
        ):
            if layer_override == 4:
                _phase.write_text("stream_probe\n", encoding="utf-8")
                return {
                    "mode": label,
                    "layer_override": 4,
                    "status": "fail",
                    "error": "empty_stream_content",
                    "cold_start_s": 294.0,
                    "eval_s": 0.44,
                    "config_digest": "a" * 64,
                    "ppu_count": 2,
                    "probe": {"status": "pass", "elapsed_s": 0.29},
                    "stream_probe": {
                        "status": "fail",
                        "error": "empty_stream_content",
                        "elapsed_s": 0.15,
                    },
                }
            _phase.write_text(f"{_stage}\n", encoding="utf-8")
            return {
                "mode": label,
                "layer_override": None,
                "status": "fail",
                "error": f"{_stage} error",
                "cold_start_s": 123.0,
                "eval_s": 0.0,
                "config_digest": "b" * 64,
                "ppu_count": 2,
            }

        monkeypatch.setattr(
            ppu_recipe_runner,
            "_attempt_fast_sanity_once",
            attempt_full_nonstream_fail,
        )
        res_term = ppu_recipe_runner.run_fast_sanity(
            recipe_path=qwen_recipe,
            policy_path=auto_pol,
            results_dir=res_dir,
            parser_mode="skip",
        )
        assert res_term["status"] == "fail"
        assert res_term["config_digest"] == "b" * 64
        assert res_term["timings"]["cold_start_s"] == 123.0
        assert "nonstream_s" not in res_term["timings"]
        assert "stream_s" not in res_term["timings"]
        assert stage_phase.read_text(encoding="utf-8").strip() == fail_stage
        assert (
            ppu_recipe_diagnostics.failure_reason(priv_dir, "fast_sanity")
            == expected_diag
        )


def test_qwen38_flash_next_tp4_and_dp_ep_recipe_contracts() -> None:
    recipe = RECIPES_DIR / "Qwen" / "Qwen3.8-Flash-Next.yaml"
    tp4_policy_path = POLICY_DIR / "models" / "qwen3.8-flash-next.yaml"
    dpep_policy_path = POLICY_DIR / "models" / "qwen3.8-flash-next-dp8-ep.yaml"

    def flags(args: list[str]) -> dict[str, str | None]:
        return {name: value for name, value, _ in ppu_recipe._parse_flag_entries(args)}

    # TP4 Fast Sanity uses auto layer override without --enforce-eager or MTP disable.
    resolved_fs = ppu_recipe.resolve_recipe(
        recipe, policy_path=tp4_policy_path, tier="fast_sanity"
    )
    assert resolved_fs["ppu_count"] == 4
    assert resolved_fs["preset"] is None
    assert resolved_fs["layer_override"] == "auto"
    assert resolved_fs["dummy_weights"] is True
    assert "--enforce-eager" not in resolved_fs["flags"]
    assert "--load-format" in resolved_fs["flags"]
    assert "--speculative-config" in resolved_fs["flags"]

    # TP4 Model Sanity retains the checkpoint and serving capability contract.
    resolved_tp4 = ppu_recipe.resolve_recipe(
        recipe, policy_path=tp4_policy_path, tier="model_sanity"
    )
    assert resolved_tp4["ppu_count"] == 4
    assert resolved_tp4["hf_model_id"] == (
        "T-HEAD/Qwen3.8-Flash-Next-MoE-Quant-W-MXFP4-A-MXFP4-"
        "Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken"
    )
    assert resolved_tp4["golden_model_key"] == "qwen3.8-flash-next"
    assert resolved_tp4["served_name"] == "Qwen3.8-Flash-Next"
    assert resolved_tp4["server_env"] == {"VLLM_ENGINE_READY_TIMEOUT_S": "6000"}
    tp4_flags = flags(resolved_tp4["flags"])
    assert tp4_flags["--tensor-parallel-size"] == "4"
    assert tp4_flags["--gpu-memory-utilization"] == "0.95"
    assert tp4_flags["--max-num-seqs"] == "256"
    assert "--data-parallel-size" not in tp4_flags

    # DP8+EP Model Sanity uses the distinct single-node low-latency preset.
    dpep_matrix = ppu_e2e_select.build_recipe_matrix(
        "qwen3.8-flash-next-dp8-ep", "model_sanity"
    )
    (dpep_entry,) = dpep_matrix["include"]
    resolved_dpep = ppu_recipe.resolve_recipe(
        recipe,
        policy_path=dpep_policy_path,
        tier="model_sanity",
        preset=dpep_entry["preset"],
    )
    assert dpep_entry["ppu_count"] == resolved_dpep["ppu_count"] == 8
    assert dpep_entry["preset"] == resolved_dpep["preset"] == "dp_ep_low_latency"
    assert (
        dpep_entry["config_digest"]
        == resolved_dpep["config_digest"]
        != resolved_tp4["config_digest"]
    )
    assert resolved_dpep["server_env"] == {
        "VLLM_ENGINE_READY_TIMEOUT_S": "6000",
        "VLLM_PLE_CPU_OFFLOAD": "1",
        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
    }
    assert resolved_dpep["hf_model_id"] == resolved_tp4["hf_model_id"]
    assert resolved_dpep["golden_model_key"] == resolved_tp4["golden_model_key"]
    assert "--tensor-parallel-size" not in resolved_dpep["flags"]
    assert "--max-num-seqs" not in resolved_dpep["flags"]
    assert resolved_dpep["flags"].count("--gpu-memory-utilization") == 1
    dpep_flags = flags(resolved_dpep["flags"])
    assert dpep_flags["--data-parallel-size"] == "8"
    assert "--enable-expert-parallel" in dpep_flags
    assert dpep_flags["--all2all-backend"] == "deepep_low_latency"
    assert dpep_flags["--gpu-memory-utilization"] == "0.9"
    assert json.loads(dpep_flags["--engram-config"]) == {
        "cpu_offload": True,
        "embedding_across_dp": True,
    }
    for effective in (tp4_flags, dpep_flags):
        assert effective["--max-model-len"] == "16384"
        assert effective["--moe-backend"] == "ppu-deep-gemm"
        assert effective["--distributed-timeout-seconds"] == "3600"
        assert effective["--cpu-distributed-timeout-seconds"] == "3600"
        assert effective["--tool-call-parser"] == "qwen3_xml"
        assert effective["--reasoning-parser"] == "qwen3"
        assert "--enable-auto-tool-choice" in effective
        assert "--enable-prefix-caching" in effective
        assert json.loads(effective["--speculative-config"]) == {
            "method": "mtp",
            "num_speculative_tokens": 3,
        }

    fast_default_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix(
            "", "fast_sanity", pr_default=True
        )["include"]
    }
    assert "qwen3.8-flash-next" in fast_default_keys
    assert "qwen3.8-flash-next-dp8-ep" not in fast_default_keys

    fast_matrix = ppu_e2e_select.build_recipe_matrix(
        "", "fast_sanity", include_all=True
    )["include"]
    fast_keys = {item["key"] for item in fast_matrix}
    assert "qwen3.8-flash-next" in fast_keys
    assert "qwen3.8-flash-next-dp8-ep" in fast_keys


def test_hardware_precision_binding_contract(tmp_path: Path) -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    glm_pol = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    qwen_doc = yaml.safe_load((RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml").read_text())

    # 1. Valid M890 (bf16/mxfp4/fp4/fp8) and 810E (bf16/int8/w8a8_int8/w4a8_int8) controls
    for hw, prec in (
        ("zhenwu_m890", "bf16"),
        ("zhenwu_m890", "mxfp4"),
        ("zhenwu_m890", "mxfp4_fp8"),
        ("zhenwu_m890", "fp4"),
        ("zhenwu_m890", "fp8"),
        ("zhenwu_m890", "fp8_channel"),
        ("zhenwu_810e", "bf16"),
        ("zhenwu_810e", "int8"),
        ("zhenwu_810e", "w8a8_int8"),
        ("zhenwu_810e", "w4a8_int8"),
        ("zhenwu_810e", "w4a16"),
        ("zhenwu_810e", "w4a16_mxfp4"),
    ):
        ppu_recipe._validate_hardware_precision(
            hardware=hw, precision=prec, context="control"
        )

    # 2. Cross-binding & unsupported precision counterexamples rejected on recipe variants
    for hw, bad_prec, match in (
        ("zhenwu_m890", "w8a8_int8", "only allows bf16 or mxfp4/fp4/fp8"),
        ("zhenwu_m890", "int8", "only allows bf16 or mxfp4/fp4/fp8"),
        ("zhenwu_m890", "fp16", "only allows bf16 or mxfp4/fp4/fp8"),
        ("zhenwu_810e", "fp8", "only allows bf16 or int8 precision"),
        ("zhenwu_810e", "fp16", "only allows bf16 or int8 precision"),
    ):
        bad = copy.deepcopy(glm_doc)
        bad["variants"]["default"]["hardware"] = hw
        bad["variants"]["default"]["precision"] = bad_prec
        with pytest.raises(ppu_recipe.ValidationError, match=match):
            ppu_recipe.validate_serving_recipe_structure(bad, context="bad_hw_prec")

    for precision in ("mxfp4", "mxfp4_fp8"):
        explicit = copy.deepcopy(glm_doc)
        explicit["variants"]["default"].update(
            hardware="zhenwu_810e", precision=precision
        )
        ppu_recipe.validate_serving_recipe_structure(explicit, context="explicit")
        del explicit["variants"]["default"]["hardware"]
        path = tmp_path / "implicit.yaml"
        path.write_text(yaml.safe_dump(explicit))
        expanded = ppu_recipe.iter_recipe_catalog_entries(path)
        assert {row["hardware"] for row in expanded if row["variant"] == "default"} == {
            "zhenwu_m890"
        }
        with pytest.raises(ppu_recipe.ValidationError, match="explicitly bound"):
            ppu_recipe.resolve_recipe(path, hardware="zhenwu_810e")

    # 3. Policy cross-binding rejected (810E policy pointing at MXFP4 variant, or M890 at w8a8_int8)
    synth_int8_variant = {
        "precision": "w8a8_int8",
        "hardware": "zhenwu_810e",
        "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
        "assets": {"model": "glm-5.3-w8a8-int8", "tokenizer": "glm-5.3-w8a8-int8"},
        "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
        "golden_model_key": "glm_5_3_w8a8_int8",
        "served_name": "glm-5.3-w8a8-int8",
        "extra_args": ["--tensor-parallel-size", "16"],
        "extra_env": {},
    }
    glm_with_int8_doc = copy.deepcopy(glm_doc)
    glm_with_int8_doc["variants"]["w8a8_int8"] = copy.deepcopy(synth_int8_variant)
    glm_with_int8_path = tmp_path / "glm_with_int8.yaml"
    glm_with_int8_path.write_text(
        yaml.safe_dump(glm_with_int8_doc, sort_keys=False), encoding="utf-8"
    )

    bad_pol_810e = copy.deepcopy(glm_pol)
    bad_pol_810e["hardware"] = "zhenwu_810e"
    with pytest.raises(ppu_recipe.ValidationError, match="only allows bf16 or int8"):
        ppu_recipe.validate_policy_structure(bad_pol_810e, context="bad_pol_810e")

    bad_pol_m890 = copy.deepcopy(glm_pol)
    bad_pol_m890["recipe"] = str(glm_with_int8_path)
    bad_pol_m890["variant"] = "w8a8_int8"
    with pytest.raises(
        ppu_recipe.ValidationError, match="only allows bf16 or mxfp4/fp4/fp8"
    ):
        ppu_recipe.validate_policy_structure(bad_pol_m890, context="bad_pol_m890")

    # 4. Cross-hardware preset resolution fails closed
    with pytest.raises(ppu_recipe.ValidationError, match="incompatible with"):
        ppu_recipe.resolve_recipe(
            glm_with_int8_path,
            variant="w8a8_int8",
            preset="decode",
        )

    # 5. BF16 is allowed across hardware with presets, sibling quantized variants, and model_sanity
    ppu_recipe.validate_serving_recipe_structure(qwen_doc, context="qwen_control")
    qwen_with_preset = copy.deepcopy(qwen_doc)
    qwen_with_preset["presets"] = {
        "prefill": {"hardware": "zhenwu_m890", "args": []},
        "decode": {"hardware": "zhenwu_810e", "args": []},
    }
    ppu_recipe.validate_serving_recipe_structure(
        qwen_with_preset, context="qwen_preset"
    )

    qwen_two_vars = copy.deepcopy(qwen_doc)
    qwen_two_vars["variants"]["fp8"] = {
        "precision": "fp8",
        "assets": {"model": "qwen3.8-27b-fp8", "tokenizer": "qwen3.8-27b-fp8"},
        "hf_model_id": "Qwen/Qwen3.8-27B-FP8",
        "golden_model_key": "qwen3_8_27b_fp8",
        "served_name": "qwen3.8-27b-fp8",
    }
    ppu_recipe.validate_serving_recipe_structure(qwen_two_vars, context="qwen_two_vars")

    qwen_pol = yaml.safe_load((POLICY_DIR / "models" / "qwen3.8-27b.yaml").read_text())
    qwen_pol_ms = copy.deepcopy(qwen_pol)
    qwen_pol_ms["tiers"]["model_sanity"] = copy.deepcopy(
        glm_pol["tiers"]["model_sanity"]
    )
    for stage in qwen_pol_ms["tiers"]["model_sanity"]["stages"]:
        stage.pop("preset", None)
    ppu_recipe.validate_policy_structure(qwen_pol_ms, context="qwen_ms")

    # 6. Unknown hardware rejected on recipe and policy
    bad_hw_recipe = copy.deepcopy(glm_doc)
    bad_hw_recipe["variants"]["default"]["hardware"] = "unknown_chip"
    with pytest.raises(ppu_recipe.ValidationError, match=r"hardware invalid"):
        ppu_recipe.validate_serving_recipe_structure(bad_hw_recipe, context="bad_hw")

    bad_hw_pol = copy.deepcopy(glm_pol)
    bad_hw_pol["hardware"] = "unknown_chip"
    with pytest.raises(ppu_recipe.ValidationError, match=r"hardware invalid"):
        ppu_recipe.validate_policy_structure(bad_hw_pol, context="bad_hw_pol")

    # 7. Orphan preset matching no variant rejected
    orphan = copy.deepcopy(glm_doc)
    orphan["variants"] = {"w8a8_int8": copy.deepcopy(synth_int8_variant)}
    orphan["presets"] = {"decode": copy.deepcopy(glm_doc["presets"]["decode"])}
    with pytest.raises(ppu_recipe.ValidationError, match="matches no compatible"):
        ppu_recipe.validate_serving_recipe_structure(orphan, context="orphan_preset")

    # Verify temp file round-trip for a clean 810E-only recipe control
    only_810e = copy.deepcopy(glm_doc)
    only_810e["variants"] = {"default": copy.deepcopy(synth_int8_variant)}
    only_810e["presets"] = {"prefill": {"args": []}}
    rec_file = tmp_path / "only_810e.yaml"
    rec_file.write_text(yaml.safe_dump(only_810e), encoding="utf-8")
    report = ppu_recipe.validate_paths(
        [rec_file], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert report["checked_combinations"] == 2
    assert report["parser_checked"] is True


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda d: d["model"]["base_args"].append("--enable-prefix-caching"),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].append("--no-enable-prefix-caching"),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].append("--disable-radix-cache"),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].extend(["--load-format", "dummy"]),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].extend(["--model-path", "foo"]),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].extend(["--host", "0.0.0.0"]),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].extend(["--port", "12345"]),
            "must not be hardcoded in recipe",
        ),
        (
            lambda d: d["model"]["base_args"].extend(["--gpu-memory-utilization", "0"]),
            r"must be in \(0\.0, 1\.0\]",
        ),
        (
            lambda d: d["model"]["base_args"].extend(
                ["--gpu-memory-utilization", "1.2"]
            ),
            r"must be in \(0\.0, 1\.0\]",
        ),
        (
            lambda d: d["model"]["base_env"].update({"VLLM_USE_MODELSCOPE": "True"}),
            "runtime-mode env",
        ),
        (
            lambda d: d["presets"]["pd_prefill"].update(
                {"args": ["--kv-transfer-config", '{"device":"mlx5_bond_0"}']}
            ),
            "nic_device",
        ),
    ],
)
def test_recipe_boundary_and_sanitization_guardrails(mutator, match: str) -> None:
    doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    mutator(doc)
    with pytest.raises(ppu_recipe.ValidationError, match=match):
        ppu_recipe.validate_serving_recipe_structure(doc, context="boundary_check")


def test_topology_placeholder_validation_and_substitution(tmp_path: Path) -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())

    # 1. Placeholder substitution wires real Mooncake env/extra_config and parses cleanly
    res_pd = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "zai-org" / "GLM-5.3.yaml", preset="pd_prefill"
    )
    sub_flags, sub_env = ppu_recipe.substitute_validation_placeholders(
        res_pd["flags"], res_pd["server_env"]
    )
    kv_idx = sub_flags.index("--kv-transfer-config")
    kv_obj = json.loads(sub_flags[kv_idx + 1])
    assert "kv_port" not in kv_obj
    assert "kv_ip" not in kv_obj["kv_connector_extra_config"]
    assert kv_obj["kv_connector_extra_config"]["device_name"] == "rdma0"
    assert sub_env["VLLM_HOST_IP"] == "127.0.0.1"
    assert sub_env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "8998"
    assert sub_env["MOONCAKE_PROTOCOL"] == "rdma"
    ppu_recipe.validate_flags_with_parser(
        _sample_vllm_parser(), sub_flags, context="pd_prefill_sub"
    )

    def _validate_doc(doc: dict, name: str) -> None:
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        ppu_recipe.validate_paths(
            [path], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )

    # 2. single_node forbids placeholders and nodes > 1
    bad_single_ph = copy.deepcopy(glm_doc)
    bad_single_ph["presets"]["prefill"]["args"] = ["--master-addr", "{master_addr}"]
    with pytest.raises(
        ppu_recipe.ValidationError, match="single_node topology must not contain"
    ):
        _validate_doc(bad_single_ph, "single_ph")

    bad_single_nodes = copy.deepcopy(glm_doc)
    bad_single_nodes["presets"]["decode"]["topology"]["nodes"] = 2
    with pytest.raises(
        ppu_recipe.ValidationError, match="single_node topology requires nodes=1"
    ):
        _validate_doc(bad_single_nodes, "single_nodes")

    # 3. multi_node_ep requires nodes >= 2, {master_addr}, {node_rank}, and matching --nnodes
    bad_ep_nodes = copy.deepcopy(glm_doc)
    bad_ep_nodes["presets"]["decode_ep"]["topology"]["nodes"] = 1
    with pytest.raises(
        ppu_recipe.ValidationError, match="multi_node_ep topology requires nodes >= 2"
    ):
        _validate_doc(bad_ep_nodes, "ep_nodes")

    bad_ep_missing_ph = copy.deepcopy(glm_doc)
    bad_ep_missing_ph["presets"]["decode_ep"]["args"] = [
        tok
        for tok in bad_ep_missing_ph["presets"]["decode_ep"]["args"]
        if tok not in {"--master-addr", "{master_addr}"}
    ]
    with pytest.raises(
        ppu_recipe.ValidationError, match="missing required placeholder"
    ):
        _validate_doc(bad_ep_missing_ph, "ep_missing_ph")

    bad_ep_nnodes_mismatch = copy.deepcopy(glm_doc)
    ep_args = bad_ep_nnodes_mismatch["presets"]["decode_ep"]["args"]
    ep_args[ep_args.index("--nnodes") + 1] = "2"
    with pytest.raises(
        ppu_recipe.ValidationError, match="--nnodes .* must match topology.nodes"
    ):
        _validate_doc(bad_ep_nnodes_mismatch, "ep_nnodes_mismatch")

    bad_ep_no_nnodes = copy.deepcopy(glm_doc)
    ep_args2 = bad_ep_no_nnodes["presets"]["decode_ep"]["args"]
    idx_n = ep_args2.index("--nnodes")
    del ep_args2[idx_n : idx_n + 2]
    with pytest.raises(ppu_recipe.ValidationError, match="requires --nnodes"):
        _validate_doc(bad_ep_no_nnodes, "ep_no_nnodes")

    # 4. pd_disagg requires paired pd_prefill + pd_decode, placeholders, and matching kv_role
    unpaired_pd = copy.deepcopy(glm_doc)
    del unpaired_pd["presets"]["pd_decode"]
    with pytest.raises(ppu_recipe.ValidationError, match="must be declared as a pair"):
        _validate_doc(unpaired_pd, "unpaired_pd")

    wrong_role_pd = copy.deepcopy(glm_doc)
    p_args = wrong_role_pd["presets"]["pd_prefill"]["args"]
    p_args[p_args.index("--kv-transfer-config") + 1] = p_args[
        p_args.index("--kv-transfer-config") + 1
    ].replace("kv_producer", "kv_consumer")
    with pytest.raises(ppu_recipe.ValidationError, match="requires kv_role="):
        _validate_doc(wrong_role_pd, "wrong_role_pd")

    missing_ib_pd = copy.deepcopy(glm_doc)
    p_args2 = missing_ib_pd["presets"]["pd_prefill"]["args"]
    p_args2[p_args2.index("--kv-transfer-config") + 1] = p_args2[
        p_args2.index("--kv-transfer-config") + 1
    ].replace("{ib_devices}", "rdma0")
    with pytest.raises(
        ppu_recipe.ValidationError, match="missing required placeholder.*ib_devices"
    ):
        _validate_doc(missing_ib_pd, "missing_ib_pd")

    # 5. Unknown placeholder rejected in flags, env, and json_args
    unknown_ph_flag = copy.deepcopy(glm_doc)
    unknown_ph_flag["presets"]["decode_ep"]["args"].extend(
        ["--master-port", "{bogus_port}"]
    )
    with pytest.raises(ppu_recipe.ValidationError, match="unknown placeholder"):
        _validate_doc(unknown_ph_flag, "unknown_ph_flag")

    unknown_ph_json = copy.deepcopy(glm_doc)
    unknown_ph_json["presets"]["decode"]["json_args"] = {
        "--compilation-config": {"mode": "{bad_mode}"}
    }
    with pytest.raises(ppu_recipe.ValidationError, match="unknown placeholder"):
        _validate_doc(unknown_ph_json, "unknown_ph_json")


def test_single_node_selector_skips_multinode_pd_and_810e_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Checked-in repo matrix: GLM-5.3 has prefill (TP4) + decode (TP8) in fast_sanity,
    # and only prefill (TP4) in model_sanity; catalog-only fp8 is absent.
    fast_checked = ppu_e2e_select.build_recipe_matrix(
        "", "fast_sanity", include_all=True
    )["include"]
    fast_by_key = {item["key"]: item for item in fast_checked}
    assert fast_by_key["glm-5.3"]["ppu_count"] == 4
    assert fast_by_key["glm-5.3"]["preset"] == "prefill"
    assert fast_by_key["glm-5.3-decode"]["ppu_count"] == 8
    assert fast_by_key["glm-5.3-decode"]["preset"] == "decode"
    fast_default_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix(
            "", "fast_sanity", pr_default=True
        )["include"]
    }
    assert "glm-5.3" in fast_default_keys
    assert "glm-5.3-decode" not in fast_default_keys

    nightly_checked = ppu_e2e_select.build_recipe_matrix("", "model_sanity")["include"]
    nightly_by_key = {item["key"]: item for item in nightly_checked}
    assert nightly_by_key["glm-5.3"]["preset"] == "prefill"
    assert "glm-5.3-decode" not in nightly_by_key

    # Synthetic multi-node, PD disagg, and 810E policies in an isolated tree
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    glm_tmp_rec = tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    glm_tmp_doc = yaml.safe_load(glm_tmp_rec.read_text(encoding="utf-8"))
    glm_tmp_doc["variants"]["w8a8_int8"] = {
        "precision": "w8a8_int8",
        "hardware": "zhenwu_810e",
        "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
        "assets": {"model": "glm-5.3-w8a8-int8", "tokenizer": "glm-5.3-w8a8-int8"},
        "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
        "golden_model_key": "glm_5_3_w8a8_int8",
        "served_name": "glm-5.3-w8a8-int8",
        "extra_args": ["--tensor-parallel-size", "16"],
        "extra_env": {},
    }
    glm_tmp_rec.write_text(
        yaml.safe_dump(glm_tmp_doc, sort_keys=False), encoding="utf-8"
    )
    policy_dir = tmp_path / "tests/ppu/policy/models"
    base_fs = yaml.safe_load((policy_dir / "glm-5.3-decode.yaml").read_text())
    base_fs["tiers"].pop("model_sanity", None)
    base_fs["tiers"]["fast_sanity"].pop("pr_default", None)
    base_fs.pop("accuracy_gate", None)

    ep_pol = copy.deepcopy(base_fs)
    ep_pol["tiers"]["fast_sanity"]["preset"] = "decode_ep"
    (policy_dir / "glm-5.3-decode-ep.yaml").write_text(yaml.safe_dump(ep_pol))

    pd_pol = copy.deepcopy(base_fs)
    pd_pol["tiers"]["fast_sanity"]["preset"] = "pd_prefill"
    (policy_dir / "glm-5.3-pd-prefill.yaml").write_text(yaml.safe_dump(pd_pol))

    e810_pol = copy.deepcopy(base_fs)
    e810_pol["variant"] = "w8a8_int8"
    e810_pol["hardware"] = "zhenwu_810e"
    e810_pol["tiers"]["fast_sanity"]["preset"] = "prefill"
    (policy_dir / "glm-5.3-810e.yaml").write_text(yaml.safe_dump(e810_pol))

    default_selected_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix(
            "", "fast_sanity", pr_default=True
        )["include"]
    }
    assert "glm-5.3" in default_selected_keys
    assert "glm-5.3-decode" not in default_selected_keys
    assert not (
        {"glm-5.3-decode-ep", "glm-5.3-pd-prefill", "glm-5.3-810e"}
        & default_selected_keys
    )
    all_selected_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix(
            "", "fast_sanity", include_all=True
        )["include"]
    }
    assert {"glm-5.3", "glm-5.3-decode"} <= all_selected_keys
    assert not (
        {"glm-5.3-decode-ep", "glm-5.3-pd-prefill", "glm-5.3-810e"} & all_selected_keys
    )

    # Explicitly requesting non-single-node or wrong-hardware policy fails fast
    with pytest.raises(ValueError, match="not runnable on single-node CI"):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-decode-ep", "fast_sanity")
    with pytest.raises(ValueError, match="not runnable on single-node CI"):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-pd-prefill", "fast_sanity")
    with pytest.raises(ValueError, match="not runnable on single-node 'zhenwu_m890'"):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-810e", "fast_sanity")

    # Positive control: selecting with hardware='zhenwu_810e' returns the 810E policy
    selected_810e = ppu_e2e_select.build_recipe_matrix(
        "glm-5.3-810e", "fast_sanity", hardware="zhenwu_810e"
    )["include"]
    assert [item["key"] for item in selected_810e] == ["glm-5.3-810e"]
    assert selected_810e[0]["ppu_count"] == 16


def test_model_sanity_rejects_mismatched_stage_presets() -> None:
    pol = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    pol["tiers"]["model_sanity"]["stages"][1]["preset"] = "decode"
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="all shared-server stages must agree on preset",
    ):
        ppu_recipe.validate_policy_structure(pol, context="mismatched_stage_preset")


def test_bf16_supported_across_hardware_and_respects_hardware_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qwen_doc = yaml.safe_load((RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml").read_text())
    qwen_pol = yaml.safe_load((POLICY_DIR / "models" / "qwen3.8-27b.yaml").read_text())

    # 1a. Checked-in Qwen3.8-27B (unpinned BF16 without hardware_overrides) enumerates
    #     both zhenwu_m890 and zhenwu_810e in catalog and parser validation; unpinned
    #     presets also expand both chips without needing hardware_overrides.
    qwen_entries = ppu_recipe.iter_recipe_catalog_entries(
        RECIPES_DIR / "Qwen" / "Qwen3.8-27B.yaml", qwen_doc
    )
    assert [(e["variant"], e["preset"], e["hardware"]) for e in qwen_entries] == [
        ("default", None, "zhenwu_m890"),
        ("default", None, "zhenwu_810e"),
        ("default", "prefill", "zhenwu_810e"),
        ("tp1", None, "zhenwu_m890"),
    ]
    no_override_bf16 = copy.deepcopy(qwen_doc)
    no_override_bf16["variants"] = {"default": {"precision": "bf16"}}
    no_override_bf16["presets"] = {
        "prefill": {"args": ["--max-num-batched-tokens", "8192"]},
        "decode": {
            "hardware": "zhenwu_810e",
            "args": ["--max-num-batched-tokens", "2048"],
        },
    }
    no_override_path = tmp_path / "no_override_bf16.yaml"
    no_override_path.write_text(
        yaml.safe_dump(no_override_bf16, sort_keys=False), encoding="utf-8"
    )
    no_ov_report = ppu_recipe.validate_paths(
        [no_override_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert no_ov_report["checked_combinations"] == 5
    assert [
        (e["variant"], e["preset"], e["hardware"])
        for e in ppu_recipe.iter_recipe_catalog_entries(no_override_path)
    ] == [
        ("default", None, "zhenwu_m890"),
        ("default", None, "zhenwu_810e"),
        ("default", "prefill", "zhenwu_m890"),
        ("default", "prefill", "zhenwu_810e"),
        ("default", "decode", "zhenwu_810e"),
    ]

    # 1b. Portable BF16 recipe with M890 and 810E presets + hardware_overrides passes
    #     structure validation, parser checks, catalog expansion, and hardware-aware policies.
    small_bf16 = copy.deepcopy(qwen_doc)
    small_bf16["variants"] = {"default": {"precision": "bf16"}}
    small_bf16["model"]["model_id"] = "Qwen/Qwen3-8B"
    small_bf16["ppu"]["hf_model_id"] = "Qwen/Qwen3-8B"
    small_bf16["ppu"]["assets"] = {"model": "qwen3-8b", "tokenizer": "qwen3-8b"}
    small_bf16["ppu"]["served_name"] = "qwen3-8b"
    small_bf16["hardware_overrides"] = {
        "zhenwu_810e": {"extra_args": ["--max-num-seqs", "64"]}
    }
    small_bf16["presets"] = {
        "prefill": {
            "hardware": "zhenwu_m890",
            "args": ["--max-num-batched-tokens", "8192"],
        },
        "decode": {
            "hardware": "zhenwu_810e",
            "args": ["--max-num-batched-tokens", "2048"],
        },
    }
    ppu_recipe.validate_serving_recipe_structure(small_bf16, context="small_bf16")

    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    rec_path = tmp_path / "tests/ppu/recipes/Qwen/Qwen3-8B.yaml"
    rec_path.write_text(yaml.safe_dump(small_bf16, sort_keys=False), encoding="utf-8")

    report = ppu_recipe.validate_paths(
        [rec_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    # 2 baselines (m890 default + 810e hardware_override) + 2 presets (prefill/m890, decode/810e)
    assert report["checked_combinations"] == 4
    entries = ppu_recipe.iter_recipe_catalog_entries(rec_path)
    assert [(e["variant"], e["preset"], e["hardware"]) for e in entries] == [
        ("default", None, "zhenwu_m890"),
        ("default", None, "zhenwu_810e"),
        ("default", "prefill", "zhenwu_m890"),
        ("default", "decode", "zhenwu_810e"),
    ]
    decode_810e = ppu_recipe.resolve_recipe(rec_path, preset="decode")
    assert decode_810e["hardware"] == "zhenwu_810e"
    assert "--max-num-seqs" in decode_810e["flags"]
    assert "--max-num-batched-tokens" in decode_810e["flags"]

    pol_m890 = copy.deepcopy(qwen_pol)
    pol_m890["model_id"] = "Qwen/Qwen3-8B"
    pol_m890["recipe"] = "tests/ppu/recipes/Qwen/Qwen3-8B.yaml"
    pol_m890["tiers"]["fast_sanity"]["preset"] = "prefill"
    pol_m890_path = tmp_path / "tests/ppu/policy/models/qwen3-8b.yaml"
    pol_m890_path.write_text(yaml.safe_dump(pol_m890), encoding="utf-8")

    pol_810e = copy.deepcopy(pol_m890)
    pol_810e["hardware"] = "zhenwu_810e"
    pol_810e["tiers"]["fast_sanity"]["preset"] = "decode"
    pol_810e_path = tmp_path / "tests/ppu/policy/models/qwen3-8b-810e.yaml"
    pol_810e_path.write_text(yaml.safe_dump(pol_810e), encoding="utf-8")

    ppu_recipe.validate_policy_structure(
        pol_m890, context="pol_m890", base_dir=tmp_path
    )
    ppu_recipe.validate_policy_structure(
        pol_810e, context="pol_810e", base_dir=tmp_path
    )
    # Default M890 selector picks qwen3-8b and skips qwen3-8b-810e
    m890_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    }
    assert "qwen3-8b" in m890_keys
    assert "qwen3-8b-810e" not in m890_keys

    # 2. Explicitly pinned BF16 variant still enforces hardware pin on presets and policies
    pinned_m890 = copy.deepcopy(small_bf16)
    pinned_m890["variants"]["default"]["hardware"] = "zhenwu_m890"
    with pytest.raises(ppu_recipe.ValidationError, match="matches no compatible"):
        ppu_recipe.validate_serving_recipe_structure(
            pinned_m890, context="pinned_m890_orphan_810e_preset"
        )

    pinned_m890["presets"]["decode"]["variants"] = ["default"]
    with pytest.raises(
        ppu_recipe.ValidationError, match="conflicts with preset hardware 'zhenwu_810e'"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            pinned_m890, context="pinned_m890_conflict_preset"
        )

    pinned_only = copy.deepcopy(qwen_doc)
    pinned_only.pop("presets")
    pinned_only["variants"]["default"]["hardware"] = "zhenwu_m890"
    pinned_path = tmp_path / "tests/ppu/recipes/Qwen/Qwen3-8B-Pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned_only), encoding="utf-8")
    bad_810e_pol = copy.deepcopy(qwen_pol)
    bad_810e_pol["hardware"] = "zhenwu_810e"
    bad_810e_pol["recipe"] = "tests/ppu/recipes/Qwen/Qwen3-8B-Pinned.yaml"
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="targets hardware 'zhenwu_m890', incompatible with policy hardware 'zhenwu_810e'",
    ):
        ppu_recipe.validate_policy_structure(
            bad_810e_pol, context="bad_pinned_bf16_pol", base_dir=tmp_path
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="targets hardware 'zhenwu_m890', incompatible with 'zhenwu_810e'",
    ):
        ppu_recipe.resolve_recipe(pinned_path, hardware="zhenwu_810e")

    # 3. Policy model_id mismatch against recipe canonical model.model_id fails closed
    #    across validate_policy_structure, validate_paths, resolve_recipe, and selector
    #    (while variant hf_model_id overrides like fp8_channel keep working).
    spoof_pol = copy.deepcopy(qwen_pol)
    spoof_pol["model_id"] = "zai-org/GLM-5.3"
    spoof_pol_path = tmp_path / "tests/ppu/policy/models/spoof-glm-on-qwen.yaml"
    spoof_pol_path.write_text(yaml.safe_dump(spoof_pol), encoding="utf-8")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="policy model_id 'zai-org/GLM-5.3' does not match recipe .* model.model_id 'Qwen/Qwen3.8-27B'",
    ):
        ppu_recipe.validate_policy_structure(
            spoof_pol, context="spoof_pol", base_dir=tmp_path
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="policy model_id 'zai-org/GLM-5.3' does not match recipe .* model.model_id 'Qwen/Qwen3.8-27B'",
    ):
        ppu_recipe.resolve_recipe(
            tmp_path / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml",
            policy_path=spoof_pol_path,
            tier="fast_sanity",
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="policy model_id 'zai-org/GLM-5.3' does not match recipe model.model_id 'Qwen/Qwen3.8-27B'",
    ):
        ppu_recipe._resolve_recipe_from_doc(
            qwen_doc,
            recipe_label="qwen_doc",
            policy=spoof_pol,
            policy_label="spoof_pol",
            tier="fast_sanity",
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="policy model_id 'zai-org/GLM-5.3' does not match recipe",
    ):
        ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
    spoof_pol_path.unlink()

    # Positive control: policy using canonical model_id with a variant overriding hf_model_id passes
    glm_fp8_pol = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    glm_fp8_pol["variant"] = "fp8"
    glm_fp8_pol["tiers"] = {"fast_sanity": glm_fp8_pol["tiers"]["fast_sanity"]}
    assert set(glm_fp8_pol["tiers"]) == {"fast_sanity"}
    ppu_recipe.validate_policy_structure(
        glm_fp8_pol, context="glm_fp8_variant_control", base_dir=tmp_path
    )
    glm_fp8_pol_path = tmp_path / "tests/ppu/policy/models/glm-5.3-fp8-ctrl.yaml"
    glm_fp8_pol_path.write_text(yaml.safe_dump(glm_fp8_pol), encoding="utf-8")
    glm_fp8_res = ppu_recipe.resolve_recipe(
        tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml",
        policy_path=glm_fp8_pol_path,
        tier="fast_sanity",
    )
    assert glm_fp8_res["model_id"] == "zai-org/GLM-5.3"
    assert glm_fp8_res["hf_model_id"] == "zai-org/GLM-5.3"


def test_topology_flag_invariant_blocks_multinode_and_disagg_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())

    # 1. Counterexample (R1 P1-02): single_node preset smuggling multi-node launch flags
    #    (--nnodes 4 --node-rank 0 --master-addr localhost) must fail closed across
    #    structure validation, validate_paths, resolve_recipe, and CI selector.
    bypass_doc = copy.deepcopy(glm_doc)
    bypass_doc["presets"]["decode"]["args"] = [
        "--nnodes",
        "4",
        "--node-rank",
        "0",
        "--master-addr",
        "localhost",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set multi-node flag",
    ):
        ppu_recipe.validate_serving_recipe_structure(bypass_doc, context="bypass_mn")

    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    glm_copy = tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    glm_copy.write_text(yaml.safe_dump(bypass_doc), encoding="utf-8")

    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set multi-node flag",
    ):
        ppu_recipe.validate_paths(
            [glm_copy], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set multi-node flag",
    ):
        ppu_recipe.resolve_recipe(
            glm_copy,
            policy_path=tmp_path / "tests/ppu/policy/models/glm-5.3-decode.yaml",
            tier="fast_sanity",
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set multi-node flag",
    ):
        ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set multi-node flag",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")

    # 2. single_node preset injecting --kv-transfer-config or exceeding declared devices
    bad_kv_single = copy.deepcopy(glm_doc)
    bad_kv_single["presets"]["decode"]["args"] = [
        "--kv-transfer-config",
        '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}',
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single_node topology must not set --kv-transfer-config",
    ):
        ppu_recipe.validate_serving_recipe_structure(bad_kv_single, context="kv_single")

    bad_cap_single = copy.deepcopy(glm_doc)
    bad_cap_single["presets"]["decode"]["remove_args"] = ["--tensor-parallel-size"]
    bad_cap_single["presets"]["decode"].pop("tp", None)
    bad_cap_single["presets"]["decode"]["args"] = ["--data-parallel-size", "32"]
    with pytest.raises(
        ppu_recipe.ValidationError, match="exceeding declared topology capacity"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_cap_single, context="cap_single"
        )

    # 3. single-node pd_disagg preset smuggling --nnodes 4 fails closed
    bad_pd_mn = copy.deepcopy(glm_doc)
    bad_pd_mn["presets"]["pd_prefill"]["args"].extend(["--nnodes", "4"])
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="single-node pd_disagg topology must not set multi-node flag",
    ):
        ppu_recipe.validate_serving_recipe_structure(bad_pd_mn, context="pd_mn")

    # 4. Positive control: restoring clean GLM-5.3.yaml passes full validation and selector
    glm_copy.write_text(yaml.safe_dump(glm_doc), encoding="utf-8")
    report = ppu_recipe.validate_paths(
        [glm_copy], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert report["checked_combinations"] == 12
    assert report["parser_checked"] is True
    decode_entry = next(
        item
        for item in ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")[
            "include"
        ]
        if item["key"] == "glm-5.3-decode"
    )
    assert decode_entry["ppu_count"] == 8
    assert decode_entry["preset"] == "decode"


def test_mooncake_pd_endpoint_wiring_nondefault_and_counterexamples(
    tmp_path: Path,
) -> None:
    recipe_path = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    glm_doc = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))

    # 1. Non-default address, port, and IB device list resolve to Mooncake's real runtime inputs
    prefill = ppu_recipe.resolve_recipe(recipe_path, preset="pd_prefill")
    p_flags, p_env = ppu_recipe.substitute_validation_placeholders(
        prefill["flags"],
        prefill["server_env"],
        values={
            "kv_ip": "198.51.100.10",
            "kv_port": 18998,
            "ib_devices": "rdma2,rdma3",
        },
    )
    p_kv = json.loads(p_flags[p_flags.index("--kv-transfer-config") + 1])
    assert p_env["VLLM_HOST_IP"] == "198.51.100.10"
    assert int(p_env["VLLM_MOONCAKE_BOOTSTRAP_PORT"]) == 18998
    assert p_kv["kv_role"] == "kv_producer"
    assert p_kv["kv_connector_extra_config"]["device_name"] == "rdma2,rdma3"
    assert "kv_port" not in p_kv
    assert "kv_ip" not in p_kv["kv_connector_extra_config"]
    ppu_recipe.validate_flags_with_parser(
        _sample_vllm_parser(), p_flags, context="pd_prefill_nondefault"
    )

    decode = ppu_recipe.resolve_recipe(recipe_path, preset="pd_decode")
    d_flags, d_env = ppu_recipe.substitute_validation_placeholders(
        decode["flags"],
        decode["server_env"],
        values={"kv_ip": "198.51.100.20", "ib_devices": "rdma4,rdma5"},
    )
    d_kv = json.loads(d_flags[d_flags.index("--kv-transfer-config") + 1])
    assert d_env["VLLM_HOST_IP"] == "198.51.100.20"
    assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in d_env
    assert d_kv["kv_role"] == "kv_consumer"
    assert d_kv["kv_connector_extra_config"]["device_name"] == "rdma4,rdma5"
    assert "kv_port" not in d_kv
    assert "kv_ip" not in d_kv["kv_connector_extra_config"]
    ppu_recipe.validate_flags_with_parser(
        _sample_vllm_parser(), d_flags, context="pd_decode_nondefault"
    )

    # 2. External bootstrap_server_address mode on prefill also works with non-default host:port
    ext_doc = copy.deepcopy(glm_doc)
    ext_doc["presets"]["pd_prefill"]["env"].pop("VLLM_MOONCAKE_BOOTSTRAP_PORT")
    ext_args = ext_doc["presets"]["pd_prefill"]["args"]
    ext_kv = json.loads(ext_args[ext_args.index("--kv-transfer-config") + 1])
    ext_kv["kv_connector_extra_config"]["bootstrap_server_address"] = (
        "{kv_ip}:{kv_port}"
    )
    ext_args[ext_args.index("--kv-transfer-config") + 1] = json.dumps(
        ext_kv, separators=(",", ":")
    )
    ext_path = tmp_path / "ext_bootstrap.yaml"
    ext_path.write_text(yaml.safe_dump(ext_doc), encoding="utf-8")
    ext_res = ppu_recipe.resolve_recipe(ext_path, preset="pd_prefill")
    ext_flags, ext_env = ppu_recipe.substitute_validation_placeholders(
        ext_res["flags"],
        ext_res["server_env"],
        values={"kv_ip": "198.51.100.30", "kv_port": 19001, "ib_devices": "rdma1"},
    )
    ext_sub_kv = json.loads(ext_flags[ext_flags.index("--kv-transfer-config") + 1])
    assert ext_env["VLLM_HOST_IP"] == "198.51.100.30"
    assert (
        ext_sub_kv["kv_connector_extra_config"]["bootstrap_server_address"]
        == "198.51.100.30:19001"
    )
    assert ppu_recipe._parse_mooncake_host_port(
        ext_sub_kv["kv_connector_extra_config"]["bootstrap_server_address"],
        context="ext_ipv4",
    ) == ("198.51.100.30", 19001)

    # Bracketed IPv6 host:port control passes
    ext_v6 = copy.deepcopy(ext_doc)
    v6_args = ext_v6["presets"]["pd_prefill"]["args"]
    v6_kv = json.loads(v6_args[v6_args.index("--kv-transfer-config") + 1])
    v6_kv["kv_connector_extra_config"]["bootstrap_server_address"] = (
        "[{kv_ip}]:{kv_port}"
    )
    v6_args[v6_args.index("--kv-transfer-config") + 1] = json.dumps(
        v6_kv, separators=(",", ":")
    )
    ppu_recipe.validate_serving_recipe_structure(ext_v6, context="ext_ipv6_control")
    assert ppu_recipe._parse_mooncake_host_port("[::1]:19001", context="v6") == (
        "::1",
        19001,
    )

    # Counterexamples: scheme/path/extra-colon/empty-host bootstrap_server_address rejected
    for bad_addr in (
        "http://{kv_ip}:{kv_port}",
        "{kv_ip}:0:{kv_port}",
        ":{kv_port}",
        "{kv_ip}:{kv_port}/query",
        "[{kv_ip}]:0:{kv_port}",
        "[{kv_ip}]{kv_port}",
    ):
        bad_ext = copy.deepcopy(ext_doc)
        b_args = bad_ext["presets"]["pd_prefill"]["args"]
        b_kv = json.loads(b_args[b_args.index("--kv-transfer-config") + 1])
        b_kv["kv_connector_extra_config"]["bootstrap_server_address"] = bad_addr
        b_args[b_args.index("--kv-transfer-config") + 1] = json.dumps(
            b_kv, separators=(",", ":")
        )
        with pytest.raises(
            ppu_recipe.ValidationError, match="bootstrap_server_address"
        ):
            ppu_recipe.validate_serving_recipe_structure(bad_ext, context="bad_ext")
        bad_ext_path = tmp_path / f"bad_ext_{abs(hash(bad_addr))}.yaml"
        bad_ext_path.write_text(yaml.safe_dump(bad_ext), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError, match="bootstrap_server_address"
        ):
            ppu_recipe.validate_paths(
                [bad_ext_path],
                vllm_parser_mode="required",
                parser=_sample_vllm_parser(),
            )

    # 3. Counterexamples: dead Mooncake fields and missing/ambiguous runtime wiring fail closed
    dead_port = copy.deepcopy(glm_doc)
    dp_args = dead_port["presets"]["pd_prefill"]["args"]
    dp_kv = json.loads(dp_args[dp_args.index("--kv-transfer-config") + 1])
    dp_kv["kv_port"] = "{kv_port}"
    dp_args[dp_args.index("--kv-transfer-config") + 1] = json.dumps(dp_kv)
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"does not read KVTransferConfig\.kv_port",
    ):
        ppu_recipe.validate_serving_recipe_structure(dead_port, context="dead_port")

    dead_ip = copy.deepcopy(glm_doc)
    di_args = dead_ip["presets"]["pd_prefill"]["args"]
    di_kv = json.loads(di_args[di_args.index("--kv-transfer-config") + 1])
    di_kv["kv_connector_extra_config"]["kv_ip"] = "{kv_ip}"
    di_args[di_args.index("--kv-transfer-config") + 1] = json.dumps(di_kv)
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"does not read kv_connector_extra_config\.kv_ip",
    ):
        ppu_recipe.validate_serving_recipe_structure(dead_ip, context="dead_ip")

    no_host_ip = copy.deepcopy(glm_doc)
    no_host_ip["presets"]["pd_decode"]["env"].pop("VLLM_HOST_IP")
    with pytest.raises(
        ppu_recipe.ValidationError, match="missing required placeholder.*kv_ip"
    ):
        ppu_recipe.validate_serving_recipe_structure(no_host_ip, context="no_host_ip")

    both_bootstrap = copy.deepcopy(ext_doc)
    both_bootstrap["presets"]["pd_prefill"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = (
        "{kv_port}"
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="must not set both bootstrap_server_address and VLLM_MOONCAKE_BOOTSTRAP_PORT",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            both_bootstrap, context="both_bootstrap"
        )

    decode_bootstrap = copy.deepcopy(glm_doc)
    decode_bootstrap["presets"]["pd_decode"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = (
        "{kv_port}"
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="decode .* does not read bootstrap_server_address or VLLM_MOONCAKE_BOOTSTRAP_PORT",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            decode_bootstrap, context="decode_bootstrap"
        )


def test_effective_vllm_world_size_pcp_defaults_and_runner_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())

    # 1. TP8 + PCP2 demands 16 devices (not 8): fails against 1x8 topology, resolves to 16 on 1x16
    pcp_oversub = copy.deepcopy(glm_doc)
    pcp_oversub["presets"]["decode"]["args"] = [
        "--prefill-context-parallel-size",
        "2",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="requires 16 devices, exceeding declared topology capacity",
    ):
        ppu_recipe.validate_serving_recipe_structure(pcp_oversub, context="pcp_1x8")

    pcp_16 = copy.deepcopy(pcp_oversub)
    pcp_16["presets"]["decode"]["topology"]["devices_per_node"] = 16
    pcp_path = tmp_path / "glm_pcp16.yaml"
    pcp_path.write_text(yaml.safe_dump(pcp_16), encoding="utf-8")
    resolved_pcp = ppu_recipe.resolve_recipe(pcp_path, preset="decode")
    assert resolved_pcp["ppu_count"] == 16
    report = ppu_recipe.validate_paths(
        [pcp_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert report["parser_checked"] is True

    # 2. Removing --data-parallel-size 32 from 4-node decode_ep yields vLLM default world size 1,
    #    which must fail (not silently copy topology capacity 32)
    no_dp_ep = copy.deepcopy(glm_doc)
    ep_args = no_dp_ep["presets"]["decode_ep"]["args"]
    idx_dp = ep_args.index("--data-parallel-size")
    del ep_args[idx_dp : idx_dp + 2]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"topology\.nodes \(4\) must evenly divide effective vLLM world size \(1\)",
    ):
        ppu_recipe.validate_serving_recipe_structure(no_dp_ep, context="no_dp_ep")

    # 3. Single-node recipe omitting all parallel flags resolves to vLLM default world_size=1
    one_card = copy.deepcopy(glm_doc)
    one_card["ppu"]["topology"]["devices_per_node"] = 1
    one_card["model"]["base_args"] = [
        tok
        for i, tok in enumerate(one_card["model"]["base_args"])
        if tok != "--tensor-parallel-size"
        and (
            i == 0 or one_card["model"]["base_args"][i - 1] != "--tensor-parallel-size"
        )
    ]
    one_card["variants"] = {"default": copy.deepcopy(glm_doc["variants"]["default"])}
    one_card["presets"] = {}
    one_path = tmp_path / "one_card.yaml"
    one_path.write_text(yaml.safe_dump(one_card), encoding="utf-8")
    assert ppu_recipe.resolve_recipe(one_path)["ppu_count"] == 1

    # 4. Single-node M890 selector enforces the 8-card runner cap for both TP16 and TP8xPCP2
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    glm_tp16_doc = copy.deepcopy(glm_doc)
    glm_tp16_doc["presets"]["decode"]["topology"]["devices_per_node"] = 16
    glm_tp16_doc["presets"]["decode"]["tp"] = 16
    (tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml").write_text(
        yaml.safe_dump(glm_tp16_doc), encoding="utf-8"
    )
    # Static validation still passes (preset stays available in static catalog)
    assert (
        ppu_recipe.validate_paths(
            [tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"],
            vllm_parser_mode="required",
            parser=_sample_vllm_parser(),
        )["checked_combinations"]
        == 12
    )
    default_keys = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    }
    assert "glm-5.3" in default_keys
    assert "glm-5.3-decode" not in default_keys
    with pytest.raises(
        ValueError,
        match="requires 16 devices, exceeding single-node 'zhenwu_m890' CI runner limit \\(8\\)",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")
    # Positive control: higher runner cap admits the 16-card entry cleanly
    admitted = ppu_e2e_select.build_recipe_matrix(
        "glm-5.3-decode", "fast_sanity", max_devices=16
    )["include"]
    assert len(admitted) == 1 and admitted[0]["ppu_count"] == 16

    # Same 8-card cap catches TP8 + PCP2 (16 devices) in selector
    (tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml").write_text(
        yaml.safe_dump(pcp_16), encoding="utf-8"
    )
    default_keys_pcp = {
        item["key"]
        for item in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    }
    assert "glm-5.3-decode" not in default_keys_pcp
    with pytest.raises(
        ValueError,
        match="requires 16 devices, exceeding single-node 'zhenwu_m890' CI runner limit \\(8\\)",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")


def test_vllm_recipe_rejects_missing_or_empty_variants(tmp_path: Path) -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())

    for name, mutator in (
        ("empty_variants", lambda d: d.update({"variants": {}, "presets": {}})),
        (
            "missing_variants",
            lambda d: (d.pop("variants", None), d.update({"presets": {}})),
        ),
    ):
        bad = copy.deepcopy(glm_doc)
        mutator(bad)
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"variants must be a non-empty mapping for vllm serving recipes",
        ):
            ppu_recipe.validate_serving_recipe_structure(bad, context=name)

        bad_path = tmp_path / f"{name}.yaml"
        bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"variants must be a non-empty mapping for vllm serving recipes",
        ):
            ppu_recipe.validate_paths(
                [bad_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
            )

    # Positive control: non-empty single variant expands and passes parser check
    good = copy.deepcopy(glm_doc)
    good["variants"] = {"default": copy.deepcopy(glm_doc["variants"]["default"])}
    good["presets"] = {}
    good_path = tmp_path / "nonempty_variants.yaml"
    good_path.write_text(yaml.safe_dump(good), encoding="utf-8")
    report = ppu_recipe.validate_paths(
        [good_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert report["checked_combinations"] == 1
    assert report["parser_checked"] is True


def test_single_node_dp_requires_all_ranks_local_and_admits_dp8_local8_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)

    m3_rec_path = tmp_path / "tests/ppu/recipes/MiniMaxAI/MiniMax-M3.yaml"
    m3_pol_path = tmp_path / "tests/ppu/policy/models/minimax-m3.yaml"
    m3_doc_orig = yaml.safe_load(m3_rec_path.read_text(encoding="utf-8"))
    m3_pol_doc = yaml.safe_load(m3_pol_path.read_text(encoding="utf-8"))
    m3_pol_doc["tiers"]["fast_sanity"]["preset"] = "dp_ep_low_latency"
    m3_pol_path.write_text(yaml.safe_dump(m3_pol_doc), encoding="utf-8")

    # 1. Counterexample (P1 r4694520699): DP8 with --data-parallel-size-local 4 on single_node
    #    fails recipe validation, policy resolution, automatic selection, and explicit selection.
    bad_dpl4 = copy.deepcopy(m3_doc_orig)
    bad_dpl4["presets"]["dp_ep_low_latency"]["args"] = [
        *bad_dpl4["presets"]["dp_ep_low_latency"]["args"],
        "--data-parallel-size-local",
        "4",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(4\) to equal global DP size \(8\)",
    ):
        ppu_recipe.validate_serving_recipe_structure(bad_dpl4, context="bad_dpl4")

    m3_rec_path.write_text(yaml.safe_dump(bad_dpl4), encoding="utf-8")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(4\) to equal global DP size \(8\)",
    ):
        ppu_recipe.validate_paths(
            [m3_rec_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(4\) to equal global DP size \(8\)",
    ):
        ppu_recipe.resolve_recipe(
            m3_rec_path, policy_path=m3_pol_path, tier="fast_sanity"
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(4\) to equal global DP size \(8\)",
    ):
        ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(4\) to equal global DP size \(8\)",
    ):
        ppu_e2e_select.build_recipe_matrix("minimax-m3", "fast_sanity")

    # Additional partial-local-DP counterexamples on single_node (external rank & ray span)
    for extra_args, extra_env, expected in (
        (
            ["--data-parallel-rank", "0"],
            {},
            r"effective local DP size \(1\) to equal global DP size \(8\)",
        ),
        (
            ["--data-parallel-external-lb"],
            {},
            r"--data-parallel-external-lb requires --data-parallel-rank",
        ),
        (
            ["--data-parallel-size-local", "16"],
            {},
            r"--data-parallel-size-local \(16\) cannot exceed --data-parallel-size \(8\)",
        ),
        (
            ["--data-parallel-backend", "ray"],
            {"VLLM_RAY_DP_PACK_STRATEGY": "span"},
            r"effective local DP size \(1\) to equal global DP size \(8\)",
        ),
    ):
        bad_extra = copy.deepcopy(m3_doc_orig)
        bad_extra["presets"]["dp_ep_low_latency"]["args"] = [
            *bad_extra["presets"]["dp_ep_low_latency"]["args"],
            *extra_args,
        ]
        if extra_env:
            bad_extra["presets"]["dp_ep_low_latency"]["env"] = {
                **bad_extra["presets"]["dp_ep_low_latency"].get("env", {}),
                **extra_env,
            }
        with pytest.raises(ppu_recipe.ValidationError, match=expected):
            ppu_recipe.validate_serving_recipe_structure(bad_extra, context="bad_extra")

    # 2. Positive control: DP8 with explicit --data-parallel-size-local 8 passes validation
    #    and is admitted by both automatic and explicit single-node CI selection.
    good_dpl8 = copy.deepcopy(m3_doc_orig)
    good_dpl8["presets"]["dp_ep_low_latency"]["args"] = [
        *good_dpl8["presets"]["dp_ep_low_latency"]["args"],
        "--data-parallel-size-local",
        "8",
    ]
    m3_rec_path.write_text(yaml.safe_dump(good_dpl8), encoding="utf-8")
    report = ppu_recipe.validate_paths(
        [m3_rec_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert report["parser_checked"] is True
    resolved_ctrl = ppu_recipe.resolve_recipe(
        m3_rec_path, policy_path=m3_pol_path, tier="fast_sanity"
    )
    assert resolved_ctrl["ppu_count"] == 8
    assert resolved_ctrl["dp_size"] == 8
    assert resolved_ctrl["dp_size_local"] == 8

    auto_item = next(
        item
        for item in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
        if item["key"] == "minimax-m3"
    )
    explicit_items = ppu_e2e_select.build_recipe_matrix("minimax-m3", "fast_sanity")[
        "include"
    ]
    assert auto_item["ppu_count"] == 8
    assert auto_item["preset"] == "dp_ep_low_latency"
    assert len(explicit_items) == 1 and explicit_items[0]["ppu_count"] == 8

    # 3. Inherited os.environ VLLM_RAY_DP_PACK_STRATEGY=span with --data-parallel-backend ray
    #    and omitted --data-parallel-size-local does not pollute deterministic static catalog
    #    validation, while selected-target resolve_recipe, automatic/explicit selector, and
    #    _launch_resolved_server reject it unless overridden in recipe env (e.g. fill).
    ray_doc = copy.deepcopy(m3_doc_orig)
    ray_doc["presets"]["dp_ep_low_latency"]["args"] = [
        *ray_doc["presets"]["dp_ep_low_latency"]["args"],
        "--data-parallel-backend",
        "ray",
    ]
    m3_rec_path.write_text(yaml.safe_dump(ray_doc), encoding="utf-8")
    pre_resolved_ray = ppu_recipe.resolve_recipe(
        m3_rec_path, policy_path=m3_pol_path, tier="fast_sanity"
    )
    assert pre_resolved_ray["dp_size_local"] == 8

    monkeypatch.setenv("VLLM_RAY_DP_PACK_STRATEGY", "span")
    ppu_recipe.validate_serving_recipe_structure(ray_doc, context="ray_env_span")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(8\)",
    ):
        ppu_recipe.resolve_recipe(
            m3_rec_path, policy_path=m3_pol_path, tier="fast_sanity"
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(8\)",
    ):
        ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(8\)",
    ):
        ppu_e2e_select.build_recipe_matrix("minimax-m3", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(8\)",
    ):
        ppu_recipe_runner._launch_resolved_server(
            pre_resolved_ray, log_path=tmp_path / "never_launched.log"
        )

    ray_fill = copy.deepcopy(ray_doc)
    ray_fill["presets"]["dp_ep_low_latency"]["env"] = {
        **ray_fill["presets"]["dp_ep_low_latency"].get("env", {}),
        "VLLM_RAY_DP_PACK_STRATEGY": "fill",
    }
    m3_rec_path.write_text(yaml.safe_dump(ray_fill), encoding="utf-8")
    resolved_fill = ppu_recipe.resolve_recipe(
        m3_rec_path, policy_path=m3_pol_path, tier="fast_sanity"
    )
    assert resolved_fill["dp_size_local"] == 8
    monkeypatch.delenv("VLLM_RAY_DP_PACK_STRATEGY")

    # 4. Multi-node DP32+EP with --data-parallel-hybrid-lb and omitted --data-parallel-size-local
    #    infers local DP = 8 per node first (matching pinned vllm arg_utils.py:2476-2520) and passes.
    glm_path = tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    glm_hybrid = yaml.safe_load(glm_path.read_text(encoding="utf-8"))
    glm_hybrid["presets"]["decode_ep"]["args"] = [
        *glm_hybrid["presets"]["decode_ep"]["args"],
        "--data-parallel-hybrid-lb",
    ]
    glm_path.write_text(yaml.safe_dump(glm_hybrid), encoding="utf-8")
    glm_hybrid_report = ppu_recipe.validate_paths(
        [glm_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert glm_hybrid_report["checked_combinations"] == 12
    glm_hybrid_ep = ppu_recipe.resolve_recipe(glm_path, preset="decode_ep")
    assert glm_hybrid_ep["ppu_count"] == 32
    assert glm_hybrid_ep["dp_size"] == 32
    assert glm_hybrid_ep["dp_size_local"] == 8


def test_multi_node_ep_requires_effective_expert_parallel(tmp_path: Path) -> None:
    glm_path = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    glm_doc = yaml.safe_load(glm_path.read_text(encoding="utf-8"))

    # Positive control: checked-in GLM-5.3 decode_ep (DP32 + --enable-expert-parallel) passes
    ctrl_report = ppu_recipe.validate_paths(
        [glm_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
    )
    assert ctrl_report["checked_combinations"] == 12
    ctrl_ep = ppu_recipe.resolve_recipe(glm_path, preset="decode_ep")
    assert ctrl_ep["ppu_count"] == 32
    assert "--enable-expert-parallel" in ctrl_ep["flags"]

    # Counterexample 1 (P2 r4694520719): removing --enable-expert-parallel from decode_ep fails
    no_ep = copy.deepcopy(glm_doc)
    no_ep["presets"]["decode_ep"]["args"] = [
        tok
        for tok in no_ep["presets"]["decode_ep"]["args"]
        if tok != "--enable-expert-parallel"
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="multi_node_ep topology requires effective --enable-expert-parallel",
    ):
        ppu_recipe.validate_serving_recipe_structure(no_ep, context="no_ep")

    no_ep_path = tmp_path / "glm_no_ep.yaml"
    no_ep_path.write_text(yaml.safe_dump(no_ep), encoding="utf-8")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="multi_node_ep topology requires effective --enable-expert-parallel",
    ):
        ppu_recipe.validate_paths(
            [no_ep_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )

    # Counterexample 2: disabling EP via --no-enable-expert-parallel or --disable-expert-parallel fails
    for neg_flag in ("--no-enable-expert-parallel", "--disable-expert-parallel"):
        neg_ep = copy.deepcopy(glm_doc)
        neg_ep["presets"]["decode_ep"]["args"] = [
            *neg_ep["presets"]["decode_ep"]["args"],
            neg_flag,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="multi_node_ep topology requires effective --enable-expert-parallel",
        ):
            ppu_recipe.validate_serving_recipe_structure(neg_ep, context=neg_flag)


def test_vllm_dp_env_fallback_crossnode_tp_and_hybrid_headless_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)

    glm_rec_path = tmp_path / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    glm_pol_path = tmp_path / "tests/ppu/policy/models/glm-5.3.yaml"
    glm_orig = yaml.safe_load(glm_rec_path.read_text(encoding="utf-8"))

    # 1. P1 (r4695877063): GLM-5.3 TP4 prefill with no --data-parallel-size flag and
    #    VLLM_DP_SIZE=2 (in preset env or inherited os.environ) activates ParallelConfig
    #    env fallback (global DP=2, local DP=1) and must be rejected everywhere.
    bad_env_dp2 = copy.deepcopy(glm_orig)
    bad_env_dp2["presets"]["prefill"]["env"] = {
        **bad_env_dp2["presets"]["prefill"].get("env", {}),
        "VLLM_DP_SIZE": "2",
    }
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_recipe.validate_serving_recipe_structure(bad_env_dp2, context="env_dp2")

    glm_rec_path.write_text(yaml.safe_dump(bad_env_dp2), encoding="utf-8")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_recipe.validate_paths(
            [glm_rec_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_recipe.resolve_recipe(
            glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")

    # Inherited os.environ VLLM_DP_SIZE=2 on clean recipe is also rejected across
    # resolve_recipe, selector, and _launch_resolved_server.
    glm_rec_path.write_text(yaml.safe_dump(glm_orig), encoding="utf-8")
    clean_resolved = ppu_recipe.resolve_recipe(
        glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
    )
    monkeypatch.setenv("VLLM_DP_SIZE", "2")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_recipe.resolve_recipe(
            glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"effective local DP size \(1\) to equal global DP size \(2\)",
    ):
        ppu_recipe_runner._launch_resolved_server(
            clean_resolved, log_path=tmp_path / "never_started.log"
        )
    monkeypatch.delenv("VLLM_DP_SIZE")

    # Conflicting recipe VLLM_DP_SIZE alongside CLI --data-parallel-size > 1 fails closed
    conflict_dp = copy.deepcopy(glm_orig)
    conflict_dp["presets"]["decode_ep"]["env"] = {
        **conflict_dp["presets"]["decode_ep"]["env"],
        "VLLM_DP_SIZE": "2",
    }
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"recipe env VLLM_DP_SIZE \(2\) conflicts with --data-parallel-size \(32\)",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            conflict_dp, context="conflict_env_dp"
        )

    # Positive control: GLM-5.3 TP4 prefill with VLLM_DP_SIZE=1 agrees on DP=1 / local DP=1 (4 cards)
    good_env_dp1 = copy.deepcopy(glm_orig)
    good_env_dp1["presets"]["prefill"]["env"] = {
        **good_env_dp1["presets"]["prefill"].get("env", {}),
        "VLLM_DP_SIZE": "1",
    }
    glm_rec_path.write_text(yaml.safe_dump(good_env_dp1), encoding="utf-8")
    res_dp1 = ppu_recipe.resolve_recipe(
        glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
    )
    assert res_dp1["ppu_count"] == 4
    assert res_dp1["dp_size"] == 1
    assert res_dp1["dp_size_local"] == 1
    sel_dp1 = ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")["include"]
    assert len(sel_dp1) == 1 and sel_dp1[0]["ppu_count"] == 4

    # 2. P2 (r4695877083): 4x8 multi_node_ep with DP2 x TP16 (each TP16 replica spans 2 nodes)
    #    resolves to 32 devices and local DP=1 both when omitted and when explicitly set to 1.
    for explicit_dpl in (None, "1"):
        dp2_tp16 = copy.deepcopy(glm_orig)
        ep_args = [
            tok
            for tok in dp2_tp16["presets"]["decode_ep"]["args"]
            if tok not in {"--data-parallel-size", "32"}
        ]
        ep_args.extend(["--data-parallel-size", "2", "--tensor-parallel-size", "16"])
        if explicit_dpl is not None:
            ep_args.extend(["--data-parallel-size-local", explicit_dpl])
        dp2_tp16["presets"]["decode_ep"]["args"] = ep_args
        glm_rec_path.write_text(yaml.safe_dump(dp2_tp16), encoding="utf-8")
        rep = ppu_recipe.validate_paths(
            [glm_rec_path], vllm_parser_mode="required", parser=_sample_vllm_parser()
        )
        assert rep["checked_combinations"] == 12
        res_ep = ppu_recipe.resolve_recipe(glm_rec_path, preset="decode_ep")
        assert res_ep["ppu_count"] == 32
        assert res_ep["dp_size"] == 2
        assert res_ep["dp_size_local"] == 1

    bad_dp2_tp16_dpl2 = copy.deepcopy(dp2_tp16)
    bad_dp2_tp16_dpl2["presets"]["decode_ep"]["args"] = [
        *dp2_tp16["presets"]["decode_ep"]["args"][:-2],
        "--data-parallel-size-local",
        "2",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"multi_node_ep --data-parallel-size-local \(2\) must match per-node DP layout \(1\)",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_dp2_tp16_dpl2, context="bad_dp2_tp16_dpl2"
        )

    # 3. P2 (r4695877100): AUTHORING.md qualifies --headless vs --data-parallel-hybrid-lb,
    #    and combining --data-parallel-hybrid-lb with --headless is rejected.
    authoring_text = (ROOT / "tests/ppu/AUTHORING.md").read_text(encoding="utf-8")
    assert "--data-parallel-hybrid-lb" in authoring_text
    assert "without `--headless`" in authoring_text

    bad_hybrid_headless = copy.deepcopy(glm_orig)
    bad_hybrid_headless["presets"]["decode_ep"]["args"] = [
        *bad_hybrid_headless["presets"]["decode_ep"]["args"],
        "--data-parallel-hybrid-lb",
        "--headless",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="--data-parallel-hybrid-lb is not applicable in --headless mode",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_hybrid_headless, context="hybrid_headless"
        )

    # 4. R1 P1-1: Single-node out-of-bounds VLLM_DP_RANK_LOCAL=1 (with VLLM_DP_SIZE=1)
    #    and multi-node env-only VLLM_DP_SIZE=2 without CLI --data-parallel-size fail closed;
    #    VLLM_DP_RANK_LOCAL=0 and CLI --data-parallel-size 2 controls pass.
    bad_rank_local = copy.deepcopy(glm_orig)
    bad_rank_local["presets"]["prefill"]["env"] = {
        **bad_rank_local["presets"]["prefill"].get("env", {}),
        "VLLM_DP_SIZE": "1",
        "VLLM_DP_RANK_LOCAL": "1",
    }
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"VLLM_DP_RANK_LOCAL \(1\) must be in \[0, 0\]",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_rank_local, context="bad_rank_local"
        )

    glm_rec_path.write_text(yaml.safe_dump(glm_orig), encoding="utf-8")
    monkeypatch.setenv("VLLM_DP_SIZE", "1")
    monkeypatch.setenv("VLLM_DP_RANK_LOCAL", "1")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"VLLM_DP_RANK_LOCAL \(1\) must be in \[0, 0\]",
    ):
        ppu_recipe.resolve_recipe(
            glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
        )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"VLLM_DP_RANK_LOCAL \(1\) must be in \[0, 0\]",
    ):
        ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"VLLM_DP_RANK_LOCAL \(1\) must be in \[0, 0\]",
    ):
        ppu_recipe_runner._launch_resolved_server(
            clean_resolved, log_path=tmp_path / "never_started_rank_local.log"
        )
    monkeypatch.setenv("VLLM_DP_RANK_LOCAL", "0")
    ok_rank_local = ppu_recipe.resolve_recipe(
        glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
    )
    assert ok_rank_local["ppu_count"] == 4
    monkeypatch.delenv("VLLM_DP_SIZE")
    monkeypatch.delenv("VLLM_DP_RANK_LOCAL")

    bad_mn_env_dp = copy.deepcopy(glm_orig)
    ep_no_cli_dp = [
        tok
        for tok in bad_mn_env_dp["presets"]["decode_ep"]["args"]
        if tok not in {"--data-parallel-size", "32"}
    ]
    ep_no_cli_dp.extend(["--tensor-parallel-size", "16"])
    bad_mn_env_dp["presets"]["decode_ep"]["args"] = ep_no_cli_dp
    bad_mn_env_dp["presets"]["decode_ep"]["env"] = {
        **bad_mn_env_dp["presets"]["decode_ep"]["env"],
        "VLLM_DP_SIZE": "2",
    }
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"multi-node topology \(nodes=4\) requires CLI --data-parallel-size rather than VLLM_DP_SIZE=2",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_mn_env_dp, context="bad_mn_env_dp"
        )

    # 5. R1 P1-2: ExecutorWithExternalLauncher class path, external_launcher, and
    #    underscore CLI flag spellings fail closed across validation, resolve, selector, and runner.
    for exec_val in (
        "external_launcher",
        "vllm.v1.executor.uniproc_executor.ExecutorWithExternalLauncher",
        "uni",
    ):
        bad_exec = copy.deepcopy(glm_orig)
        bad_exec["presets"]["prefill"]["args"] = [
            *bad_exec["presets"]["prefill"].get("args", []),
            "--distributed-executor-backend",
            exec_val,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError, match="--distributed-executor-backend"
        ):
            ppu_recipe.validate_serving_recipe_structure(bad_exec, context=exec_val)
        glm_rec_path.write_text(yaml.safe_dump(bad_exec), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError, match="--distributed-executor-backend"
        ):
            ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")

    good_exec_mp = copy.deepcopy(glm_orig)
    good_exec_mp["presets"]["prefill"]["args"] = [
        *good_exec_mp["presets"]["prefill"].get("args", []),
        "--distributed-executor-backend",
        "mp",
    ]
    glm_rec_path.write_text(yaml.safe_dump(good_exec_mp), encoding="utf-8")
    assert (
        ppu_recipe.resolve_recipe(
            glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
        )["ppu_count"]
        == 4
    )

    # Multi-node (nodes > 1) rejects --distributed-executor-backend ray / external_launcher /
    # ExecutorWithExternalLauncher (matching pinned parallel.py:1199-1207), rejects 'uni' when
    # replica world > 1 (DP2 x TP16), and accepts 'mp' or 'uni' when replica world == 1 (DP32).
    for bad_mn_exec in (
        "ray",
        "external_launcher",
        "vllm.v1.executor.uniproc_executor.ExecutorWithExternalLauncher",
    ):
        bad_mn_doc = copy.deepcopy(glm_orig)
        bad_mn_doc["presets"]["decode_ep"]["args"] = [
            *bad_mn_doc["presets"]["decode_ep"]["args"],
            "--distributed-executor-backend",
            bad_mn_exec,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"--distributed-executor-backend must be one of \['mp', 'uni'\] for nodes=4",
        ):
            ppu_recipe.validate_serving_recipe_structure(
                bad_mn_doc, context=f"mn_{bad_mn_exec}"
            )
        tampered_mn = ppu_recipe.resolve_recipe(
            ROOT / "tests/ppu/recipes/zai-org/GLM-5.3.yaml", preset="decode_ep"
        )
        tampered_mn["flags"] = [
            *tampered_mn["flags"],
            "--distributed-executor-backend",
            bad_mn_exec,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"--distributed-executor-backend must be one of \['mp', 'uni'\] for nodes=4",
        ):
            ppu_recipe_runner._launch_resolved_server(
                tampered_mn, log_path=tmp_path / "never_started_mn_exec.log"
            )

    bad_mn_uni_tp16 = copy.deepcopy(dp2_tp16)
    bad_mn_uni_tp16["presets"]["decode_ep"]["args"] = [
        *dp2_tp16["presets"]["decode_ep"]["args"],
        "--distributed-executor-backend",
        "uni",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="--distributed-executor-backend 'uni' requires per-replica world size 1, got 16",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            bad_mn_uni_tp16, context="mn_uni_tp16"
        )

    for good_mn_exec in ("mp", "uni"):
        good_mn_doc = copy.deepcopy(glm_orig)
        good_mn_doc["presets"]["decode_ep"]["args"] = [
            *good_mn_doc["presets"]["decode_ep"]["args"],
            "--distributed-executor-backend",
            good_mn_exec,
        ]
        glm_rec_path.write_text(yaml.safe_dump(good_mn_doc), encoding="utf-8")
        assert (
            ppu_recipe.resolve_recipe(glm_rec_path, preset="decode_ep")["ppu_count"]
            == 32
        )

    for bad_us_args in (
        ["--data_parallel_size", "2"],
        ["--distributed_executor_backend", "external_launcher"],
        ["--enable_prefix_caching"],
    ):
        bad_us = copy.deepcopy(glm_orig)
        bad_us["presets"]["prefill"]["args"] = [
            *bad_us["presets"]["prefill"].get("args", []),
            *bad_us_args,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError, match="canonical hyphenated spelling"
        ):
            ppu_recipe.validate_serving_recipe_structure(bad_us, context="bad_us")
        glm_rec_path.write_text(yaml.safe_dump(bad_us), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError, match="canonical hyphenated spelling"
        ):
            ppu_recipe.resolve_recipe(
                glm_rec_path, policy_path=glm_pol_path, tier="fast_sanity"
            )
        with pytest.raises(
            ppu_recipe.ValidationError, match="canonical hyphenated spelling"
        ):
            ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")
        tampered = copy.deepcopy(clean_resolved)
        tampered["flags"] = [*tampered["flags"], *bad_us_args]
        with pytest.raises(
            ppu_recipe.ValidationError, match="canonical hyphenated spelling"
        ):
            ppu_recipe_runner._launch_resolved_server(
                tampered, log_path=tmp_path / "never_started_us.log"
            )

    # Review #6066321892 + #6081760351: separate single-node CLI legality from
    # complete multi-node cluster rank-coverage legality.
    base_ep_flags = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "zai-org" / "GLM-5.3.yaml", preset="decode_ep"
    )["flags"]
    for ext_args in (
        ["--data-parallel-external-lb", "--data-parallel-rank", "0"],
        [
            "--data-parallel-external-lb",
            "--data-parallel-rank",
            "0",
            "--data-parallel-size-local",
            "1",
        ],
        ["--data-parallel-rank", "0", "--data-parallel-size-local", "1"],
        ["--data-parallel-hybrid-lb", "--data-parallel-size-local", "1"],
        ["--data-parallel-start-rank", "0", "--data-parallel-size-local", "1"],
    ):
        # Single-node CLI command on node 0 is accepted when cluster coverage is disabled
        sn_res = ppu_recipe._compute_parallel_dp_and_frontend(
            ppu_recipe._parse_flag_entries([*base_ep_flags, *ext_args]),
            {},
            topo_nodes=4,
            context="ext_lb_single_node_cmd",
            validate_cluster_layout=False,
        )
        assert sn_res[:3] == (32, 32, 1)
        # Complete 4-node DP32 shared recipe template with constant rank/size_local=1
        # covers only [0, 0, 0, 0] instead of 0..31 and must be rejected.
        ext_doc = copy.deepcopy(glm_orig)
        ext_doc["presets"]["decode_ep"]["args"] = [
            *ext_doc["presets"]["decode_ep"]["args"],
            *ext_args,
        ]
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="expected an exact partition of 0\\.\\.31",
        ):
            ppu_recipe.validate_serving_recipe_structure(ext_doc, context="ext_lb_mn")

    # Complete 4-node DP4xTP8 external-LB recipe with {node_rank} passes with both
    # omitted and explicit --data-parallel-size-local 1.
    for full_ext_args in (
        ["--data-parallel-external-lb", "--data-parallel-rank", "{node_rank}"],
        [
            "--data-parallel-external-lb",
            "--data-parallel-rank",
            "{node_rank}",
            "--data-parallel-size-local",
            "1",
        ],
        ["--data-parallel-rank", "{node_rank}", "--data-parallel-size-local", "1"],
    ):
        ext_doc = copy.deepcopy(glm_orig)
        ep_args = ext_doc["presets"]["decode_ep"]["args"]
        ep_args[ep_args.index("--data-parallel-size") + 1] = "4"
        ext_doc["presets"]["decode_ep"]["args"] = [
            *ep_args,
            "--tensor-parallel-size",
            "8",
            *full_ext_args,
        ]
        ppu_recipe.validate_serving_recipe_structure(ext_doc, context="ext_lb_mn_full")
        glm_rec_path.write_text(yaml.safe_dump(ext_doc), encoding="utf-8")
        report = ppu_recipe.validate_paths([glm_rec_path], vllm_parser_mode="skip")
        assert report["checked_combinations"] > 0
        ext_res = ppu_recipe.resolve_recipe(glm_rec_path, preset="decode_ep")
        assert (ext_res["ppu_count"], ext_res["dp_size"], ext_res["dp_size_local"]) == (
            32,
            4,
            1,
        )

    for bad_ext_args, err_pat in (
        (
            [
                "--data-parallel-external-lb",
                "--data-parallel-rank",
                "0",
                "--data-parallel-size-local",
                "8",
            ],
            "external data-parallel mode requires --data-parallel-size-local 1 or omitted",
        ),
        (
            ["--data-parallel-rank", "0"],
            "external data-parallel mode requires --data-parallel-size-local 1 or omitted",
        ),
        (
            ["--data-parallel-start-rank", "32", "--data-parallel-size-local", "1"],
            "--data-parallel-start-rank must be in",
        ),
        (
            ["--data-parallel-start-rank", "bad", "--data-parallel-size-local", "8"],
            "--data-parallel-start-rank must be an integer",
        ),
    ):
        bad_ext_doc = copy.deepcopy(glm_orig)
        bad_ext_doc["presets"]["decode_ep"]["args"] = [
            *bad_ext_doc["presets"]["decode_ep"]["args"],
            *bad_ext_args,
        ]
        with pytest.raises(ppu_recipe.ValidationError, match=err_pat):
            ppu_recipe.validate_serving_recipe_structure(
                bad_ext_doc, context="bad_ext_lb_mn"
            )
        glm_rec_path.write_text(yaml.safe_dump(bad_ext_doc), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=err_pat):
            ppu_recipe.resolve_recipe(glm_rec_path, preset="decode_ep")


def test_build_vllm_serve_parser_falls_back_to_common_cli_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_parser = argparse.ArgumentParser(prog="vllm serve")

    class _FakePlugins:
        @staticmethod
        def load_general_plugins() -> None:
            return None

    class _FakeArgparseUtils:
        FlexibleArgumentParser = argparse.ArgumentParser

    class _FakeCommonCliArgs:
        @staticmethod
        def make_arg_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
            assert isinstance(parser, argparse.ArgumentParser)
            return sentinel_parser

    def _fake_import_module(name: str):
        if name == "vllm.plugins":
            return _FakePlugins
        if name == "vllm.entrypoints.cli.serve":
            raise ImportError("serve subcommand unavailable")
        if name == "vllm.entrypoints.common.cli_args":
            return _FakeCommonCliArgs
        if name == "vllm.utils.argparse_utils":
            return _FakeArgparseUtils
        raise ImportError(name)

    monkeypatch.setattr(ppu_recipe.importlib, "import_module", _fake_import_module)
    assert ppu_recipe._build_vllm_serve_parser() is sentinel_parser


def test_pr462_p1_selector_and_runner_require_http_frontend_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    policy_rel = Path("tests/ppu/policy/models/glm-5.3-decode.yaml")
    orig_recipe = yaml.safe_load((ROOT / recipe_rel).read_text(encoding="utf-8"))
    orig_policy = yaml.safe_load((ROOT / policy_rel).read_text(encoding="utf-8"))
    orig_policy["tiers"].pop("model_sanity", None)
    orig_policy["tiers"]["fast_sanity"].pop("pr_default", None)
    orig_policy.pop("accuracy_gate", None)

    rec_path = tmp_path / recipe_rel
    pol_path = tmp_path / policy_rel
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    pol_path.parent.mkdir(parents=True, exist_ok=True)
    pol_path.write_text(yaml.safe_dump(orig_policy, sort_keys=False), encoding="utf-8")

    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)

    # Positive control: normal HTTP launch is admitted into default Fast Sanity matrix
    rec_path.write_text(yaml.safe_dump(orig_recipe, sort_keys=False), encoding="utf-8")
    res_http = ppu_recipe.resolve_recipe(
        rec_path, policy_path=pol_path, tier="fast_sanity"
    )
    assert res_http["frontend_mode"] == "http"
    assert res_http["api_server_count"] >= 1
    assert [
        (row["key"], row["ppu_count"])
        for row in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    ] == [("glm-5.3-decode", 8)]

    # Counterexamples: --api-server-count 0 (both separate and =0), --grpc, --uds, --tokens-only
    for extra_args, expected_mode in (
        (["--api-server-count", "0"], "headless"),
        (["--api-server-count=0"], "headless"),
        (["--grpc"], "grpc"),
        (["--uds", "vllm.sock"], "uds_http"),
        (["--tokens-only"], "tokens_only"),
    ):
        doc = copy.deepcopy(orig_recipe)
        doc["presets"]["decode"]["args"].extend(extra_args)
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        res_non_http = ppu_recipe.resolve_recipe(
            rec_path, policy_path=pol_path, tier="fast_sanity"
        )
        assert res_non_http["frontend_mode"] == expected_mode
        assert ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"] == []
        with pytest.raises(ValueError, match="does not expose an OpenAI HTTP server"):
            ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")
        with pytest.raises(
            ppu_recipe.ValidationError, match="requires OpenAI HTTP server"
        ):
            ppu_recipe_runner._launch_resolved_server(
                res_non_http, log_path=tmp_path / "server.log"
            )

    # Negative count, invalid --grpc-port (requires Rust frontend), or missing tool-call-parser rejected statically
    for bad_args, err_match in (
        (["--api-server-count", "-1"], "--api-server-count must be >= 0"),
        (["--api-server-count", "bad"], "--api-server-count must be an integer"),
        (["--grpc-port", "9986"], "--grpc-port requires VLLM_USE_RUST_FRONTEND=1"),
        (
            ["--grpc", "--grpc-port", "9986"],
            "--grpc and --grpc-port are mutually exclusive",
        ),
    ):
        bad_doc = copy.deepcopy(orig_recipe)
        bad_doc["presets"]["decode"]["args"].extend(bad_args)
        with pytest.raises(ppu_recipe.ValidationError, match=err_match):
            ppu_recipe.validate_serving_recipe_structure(bad_doc, context="bad_asc")
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=err_match):
            ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")
        tampered = copy.deepcopy(res_http)
        tampered["flags"] = [*tampered["flags"], *bad_args]
        with pytest.raises(ppu_recipe.ValidationError, match=err_match):
            ppu_recipe_runner._launch_resolved_server(
                tampered, log_path=tmp_path / "never_started_grpc_port.log"
            )


def test_pr462_p2_multinode_validates_consuming_rendezvous_and_node_rank_flags(
    tmp_path: Path,
) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    # Positive control: GLM-5.3 decode_ep produces distinct node ranks 0..3 and wires --master-addr
    res_ok = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "zai-org" / "GLM-5.3.yaml", preset="decode_ep"
    )
    ranks = []
    for node in range(4):
        sub_flags, _ = ppu_recipe.substitute_validation_placeholders(
            res_ok["flags"],
            res_ok["server_env"],
            values={"node_rank": node, "master_addr": f"10.0.0.{node + 1}"},
        )
        entries = ppu_recipe._parse_flag_entries(sub_flags)
        ranks.append(int(ppu_recipe._flag_value(entries, "--node-rank") or "0"))
        assert ppu_recipe._flag_value(entries, "--master-addr") == f"10.0.0.{node + 1}"
    assert ranks == [0, 1, 2, 3]

    # Verbatim counterexample: moving {node_rank} from --node-rank to --seed must fail closed
    seed_rank_doc = copy.deepcopy(orig_recipe)
    ep_args = seed_rank_doc["presets"]["decode_ep"]["args"]
    ep_args[ep_args.index("--node-rank")] = "--seed"
    rec_path = tmp_path / "GLM-5.3-seed-rank.yaml"
    rec_path.write_text(
        yaml.safe_dump(seed_rank_doc, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ppu_recipe.ValidationError, match="--node-rank"):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
    with pytest.raises(ppu_recipe.ValidationError, match="--node-rank"):
        ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")

    # Misplaced {master_addr} (omitting --master-addr) or hardcoded --node-rank 0 also rejected
    bad_master_doc = copy.deepcopy(orig_recipe)
    bm_args = bad_master_doc["presets"]["decode_ep"]["args"]
    bm_args[bm_args.index("--master-addr")] = "--tokenizer-mode"
    with pytest.raises(ppu_recipe.ValidationError, match="--master-addr"):
        ppu_recipe.validate_serving_recipe_structure(
            bad_master_doc, context="bad_master"
        )

    const_rank_doc = copy.deepcopy(orig_recipe)
    cr_args = const_rank_doc["presets"]["decode_ep"]["args"]
    cr_args[cr_args.index("{node_rank}")] = "0"
    cr_args.extend(["--data-parallel-rank", "{node_rank}"])
    with pytest.raises(ppu_recipe.ValidationError, match="--node-rank"):
        ppu_recipe.validate_serving_recipe_structure(
            const_rank_doc, context="const_node_rank"
        )


def test_pr462_p2_substitutes_node_rank_template_in_explicit_dp_rank(
    tmp_path: Path,
) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    template_layout = copy.deepcopy(orig_recipe)
    rank_args = template_layout["presets"]["decode_ep"]["args"]
    rank_args[rank_args.index("--data-parallel-size") + 1] = "4"
    rank_args.extend(
        [
            "--tensor-parallel-size",
            "8",
            "--data-parallel-external-lb",
            "--data-parallel-size-local",
            "1",
        ]
    )
    rec_path = tmp_path / "GLM-5.3-dp-rank-template.yaml"
    # Complete 4-node DP4xTP8 layout requires {node_rank} so ranks expand to [0, 1, 2, 3].
    doc = copy.deepcopy(template_layout)
    doc["presets"]["decode_ep"]["args"].extend(["--data-parallel-rank", "{node_rank}"])
    rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    report = ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
    assert report["checked_combinations"] > 0
    res = ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")
    assert (res["ppu_count"], res["dp_size"], res["dp_size_local"]) == (32, 4, 1)
    assert res["frontend_mode"] == "http"
    assert (
        ppu_recipe._flag_value(
            ppu_recipe._parse_flag_entries(res["flags"]), "--data-parallel-rank"
        )
        == "{node_rank}"
    )

    # Constant rank in a single node's command is valid per-node, while in a shared 4-node
    # recipe template it duplicates the same DP rank on all 4 leaders and fails closed.
    for const_rank in ("0", "1", "2", "3"):
        const_doc = copy.deepcopy(template_layout)
        const_doc["presets"]["decode_ep"]["args"].extend(
            ["--data-parallel-rank", const_rank]
        )
        sn_tuple = ppu_recipe._compute_parallel_dp_and_frontend(
            ppu_recipe._parse_flag_entries(const_doc["presets"]["decode_ep"]["args"]),
            {},
            topo_nodes=4,
            context="single_node_const_rank",
            validate_cluster_layout=False,
        )
        assert sn_tuple[:3] == (32, 4, 1)
        rec_path.write_text(
            yaml.safe_dump(const_doc, sort_keys=False), encoding="utf-8"
        )
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="expected an exact partition of 0\\.\\.3",
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="expected an exact partition of 0\\.\\.3",
        ):
            ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")

    # Out-of-bounds templated --data-parallel-rank {node_rank} when DP=2 across 4 nodes fails closed
    oob_doc = copy.deepcopy(orig_recipe)
    oob_args = oob_doc["presets"]["decode_ep"]["args"]
    oob_args[oob_args.index("--data-parallel-size") + 1] = "2"
    oob_args.extend(
        [
            "--tensor-parallel-size",
            "16",
            "--data-parallel-external-lb",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-rank",
            "{node_rank}",
        ]
    )
    with pytest.raises(
        ppu_recipe.ValidationError, match="--data-parallel-rank must be in"
    ):
        ppu_recipe.validate_serving_recipe_structure(oob_doc, context="oob_dp_rank")


def test_pr462_p2_rejects_rank_implied_lb_mode_conflicts(tmp_path: Path) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-lb-conflict.yaml"

    # Positive control: 4-node DP4xTP8 with explicit --data-parallel-rank {node_rank} --data-parallel-size-local 1
    ctrl_doc = copy.deepcopy(orig_recipe)
    ctrl_ep_args = ctrl_doc["presets"]["decode_ep"]["args"]
    ctrl_ep_args[ctrl_ep_args.index("--data-parallel-size") + 1] = "4"
    ctrl_ep_args.extend(
        [
            "--tensor-parallel-size",
            "8",
            "--data-parallel-rank",
            "{node_rank}",
            "--data-parallel-size-local",
            "1",
        ]
    )
    rec_path.write_text(yaml.safe_dump(ctrl_doc, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        > 0
    )
    ctrl_res = ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")
    assert (ctrl_res["ppu_count"], ctrl_res["dp_size"], ctrl_res["dp_size_local"]) == (
        32,
        4,
        1,
    )

    # Conflict cases matching ServeSubcommand.cmd mutual exclusion
    for conflict_args in (
        [
            "--data-parallel-rank",
            "0",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-hybrid-lb",
        ],
        [
            "--data-parallel-rank",
            "0",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-start-rank",
            "0",
        ],
        [
            "--data-parallel-external-lb",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-start-rank",
            "0",
        ],
        [
            "--data-parallel-multi-port-external-lb",
            "--data-parallel-external-lb",
        ],
        [
            "--data-parallel-multi-port-external-lb",
            "--data-parallel-hybrid-lb",
            "--data-parallel-size-local",
            "8",
        ],
    ):
        bad_doc = copy.deepcopy(orig_recipe)
        bad_doc["presets"]["decode_ep"]["args"].extend(conflict_args)
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="cannot use more than one data parallel load balancing mode",
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="cannot use more than one data parallel load balancing mode",
        ):
            ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")


def test_pr462_p2_rejects_mismatched_paired_pd_connectors(tmp_path: Path) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-pd-mismatch.yaml"

    # Verbatim counterexample: pd_prefill keeps MooncakeConnector, pd_decode changes to NixlConnector
    mismatch_doc = copy.deepcopy(orig_recipe)
    dec_args = mismatch_doc["presets"]["pd_decode"]["args"]
    kv_idx = dec_args.index("--kv-transfer-config") + 1
    kv_cfg = json.loads(dec_args[kv_idx])
    kv_cfg["kv_connector"] = "NixlConnector"
    dec_args[kv_idx] = json.dumps(kv_cfg, separators=(",", ":"))
    rec_path.write_text(yaml.safe_dump(mismatch_doc, sort_keys=False), encoding="utf-8")
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.resolve_recipe(rec_path, preset="pd_decode")

    # Intra-preset Mooncake protocol vs MOONCAKE_PROTOCOL env conflict rejected
    env_conflict_doc = copy.deepcopy(orig_recipe)
    ec_dec_args = env_conflict_doc["presets"]["pd_decode"]["args"]
    ec_kv_idx = ec_dec_args.index("--kv-transfer-config") + 1
    ec_kv_cfg = json.loads(ec_dec_args[ec_kv_idx])
    ec_kv_cfg["kv_connector_extra_config"]["mooncake_protocol"] = "tcp"
    ec_dec_args[ec_kv_idx] = json.dumps(ec_kv_cfg, separators=(",", ":"))
    with pytest.raises(
        ppu_recipe.ValidationError, match="conflicts with env MOONCAKE_PROTOCOL"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            env_conflict_doc, context="env_proto_conflict"
        )

    # Cross-preset Mooncake protocol mismatch (rdma vs tcp) also rejected
    proto_doc = copy.deepcopy(env_conflict_doc)
    proto_doc["presets"]["pd_decode"]["env"]["MOONCAKE_PROTOCOL"] = "tcp"
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            proto_doc, context="proto_mismatch"
        )

    # R1 P1-B1: omitting mooncake_protocol on decode defaults to 'rdma' in upstream MooncakeConnector
    # even when MOONCAKE_PROTOCOL=tcp is set in env; must fail closed rather than falling back to env
    env_only_fallback_doc = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        env_only_fallback_doc["presets"][slot]["env"]["MOONCAKE_PROTOCOL"] = "tcp"
    p_args = env_only_fallback_doc["presets"]["pd_prefill"]["args"]
    p_idx = p_args.index("--kv-transfer-config") + 1
    p_cfg = json.loads(p_args[p_idx])
    p_cfg["kv_connector_extra_config"]["mooncake_protocol"] = "tcp"
    p_args[p_idx] = json.dumps(p_cfg, separators=(",", ":"))
    d_args = env_only_fallback_doc["presets"]["pd_decode"]["args"]
    d_idx = d_args.index("--kv-transfer-config") + 1
    d_cfg = json.loads(d_args[d_idx])
    d_cfg["kv_connector_extra_config"].pop("mooncake_protocol", None)
    d_args[d_idx] = json.dumps(d_cfg, separators=(",", ":"))
    with pytest.raises(
        ppu_recipe.ValidationError, match="conflicts with env MOONCAKE_PROTOCOL"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            env_only_fallback_doc, context="mooncake_no_env_fallback"
        )
    no_env_proto_doc = copy.deepcopy(env_only_fallback_doc)
    for slot in ("pd_prefill", "pd_decode"):
        no_env_proto_doc["presets"][slot]["env"].pop("MOONCAKE_PROTOCOL", None)
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            no_env_proto_doc, context="mooncake_default_rdma_vs_tcp"
        )

    # Positive control: NixlConnector (default transfer_mode=pull) paired with NixlPullConnector passes
    nixl_doc = copy.deepcopy(orig_recipe)
    for slot, role_name in (
        ("pd_prefill", "kv_producer"),
        ("pd_decode", "kv_consumer"),
    ):
        s_args = nixl_doc["presets"][slot]["args"]
        s_idx = s_args.index("--kv-transfer-config") + 1
        conn_name = "NixlConnector" if slot == "pd_prefill" else "NixlPullConnector"
        s_args[s_idx] = json.dumps(
            {
                "kv_connector": conn_name,
                "kv_role": role_name,
                "kv_connector_extra_config": {"device": "{ib_devices}"},
            },
            separators=(",", ":"),
        )
        nixl_doc["presets"][slot]["env"]["VLLM_NIXL_SIDE_CHANNEL_HOST"] = "{kv_ip}"
        if slot == "pd_prefill":
            nixl_doc["presets"][slot]["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"] = (
                "{kv_port}"
            )
    ppu_recipe.validate_serving_recipe_structure(nixl_doc, context="nixl_pair_ok")

    # R1 P1-B2: non-canonical NixlConnector transfer_mode ('PULL' / ' pull ') rejected matching KVConnectorFactory
    for bad_mode in ("PULL", " pull "):
        bad_nixl = copy.deepcopy(nixl_doc)
        bn_args = bad_nixl["presets"]["pd_prefill"]["args"]
        bn_idx = bn_args.index("--kv-transfer-config") + 1
        bn_cfg = json.loads(bn_args[bn_idx])
        bn_cfg["kv_connector_extra_config"]["transfer_mode"] = bad_mode
        bn_args[bn_idx] = json.dumps(bn_cfg, separators=(",", ":"))
        with pytest.raises(
            ppu_recipe.ValidationError, match="Invalid NixlConnector transfer_mode"
        ):
            ppu_recipe.validate_serving_recipe_structure(
                bad_nixl, context=f"bad_nixl_{bad_mode}"
            )


def test_pr462_p2_glm53_catalog_variants_use_public_or_mainline_checkpoints() -> None:
    glm_doc = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    assert set(glm_doc["variants"]) == {"default", "fp8"}
    res_fp8 = ppu_recipe.resolve_recipe(
        RECIPES_DIR / "zai-org" / "GLM-5.3.yaml", variant="fp8", preset="prefill"
    )
    assert res_fp8["hf_model_id"] == "zai-org/GLM-5.3"
    assert res_fp8["argv"][2] == "zai-org/GLM-5.3"
    notes = glm_doc["notes"]
    assert "across public checkpoints" not in notes
    assert "provisioned" in notes or "authenticated" in notes
    assert "zai-org/GLM-5.3 is publicly accessible" in notes


def test_pr462_r2_multinode_dp_rank_coverage_supervisor_and_entrypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-mn-dp.yaml"

    # Positive controls across internal LB, hybrid inferred [0,8,16,24], multi-port local=8,
    # 4-node DP4xTP8 {node_rank} [0,1,2,3], and 4-node DP2xTP16 inferred [0,0,1,1].
    for label, layout, extra_args, expected_local in (
        ("internal", None, [], 8),
        (
            "hybrid_inferred",
            None,
            ["--data-parallel-hybrid-lb", "--data-parallel-size-local", "8"],
            8,
        ),
        (
            "multiport_ok",
            None,
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "8",
            ],
            8,
        ),
        (
            "ext_dp4_tp8",
            (4, 8),
            [
                "--data-parallel-external-lb",
                "--data-parallel-size-local",
                "1",
                "--data-parallel-rank",
                "{node_rank}",
            ],
            1,
        ),
        (
            "ext_dp2_tp16",
            (2, 16),
            ["--data-parallel-external-lb", "--data-parallel-size-local", "1"],
            1,
        ),
    ):
        doc = copy.deepcopy(orig_recipe)
        ep_args = doc["presets"]["decode_ep"]["args"]
        if layout is not None:
            ep_args[ep_args.index("--data-parallel-size") + 1] = str(layout[0])
            ep_args.extend(["--tensor-parallel-size", str(layout[1])])
        ep_args.extend(extra_args)
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        report = ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")
        assert report["checked_combinations"] == 12, label
        res = ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")
        assert res["ppu_count"] == 32 and res["dp_size_local"] == expected_local, label

    # Counterexamples: hybrid {node_rank} overlap (0..10), external constant rank 0,
    # multi-port missing local / start=31 overrun / port 9986 collision, and 0-API cluster.
    for _label, layout, bad_args, err_pat in (
        (
            "hybrid_overlap",
            None,
            [
                "--data-parallel-hybrid-lb",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                "{node_rank}",
            ],
            "expected an exact partition of 0\\.\\.31",
        ),
        (
            "ext_duplicate",
            (4, 8),
            [
                "--data-parallel-external-lb",
                "--data-parallel-size-local",
                "1",
                "--data-parallel-rank",
                "0",
            ],
            "expected an exact partition of 0\\.\\.3",
        ),
        (
            "multiport_missing_local",
            None,
            ["--data-parallel-multi-port-external-lb"],
            "requires explicit --data-parallel-size-local >= 2",
        ),
        (
            "multiport_overrun",
            None,
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                "31",
            ],
            "multi-port supervised ranks \\[31, 38\\] exceed --data-parallel-size \\(32\\)",
        ),
        (
            "multiport_port_collision",
            None,
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-supervisor-port",
                "9986",
            ],
            "--data-parallel-supervisor-port \\(9986\\) overlaps with child rank ports \\[9985, 9992\\]",
        ),
        (
            "all_headless",
            None,
            ["--headless"],
            "leaves zero active API/supervisor entrypoints across all nodes",
        ),
        (
            "all_zero_apis",
            None,
            ["--api-server-count", "0"],
            "leaves zero active API/supervisor entrypoints across all nodes",
        ),
    ):
        bad_doc = copy.deepcopy(orig_recipe)
        ep_args = bad_doc["presets"]["decode_ep"]["args"]
        if layout is not None:
            ep_args[ep_args.index("--data-parallel-size") + 1] = str(layout[0])
            ep_args.extend(["--tensor-parallel-size", str(layout[1])])
        ep_args.extend(bad_args)
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=err_pat):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(ppu_recipe.ValidationError, match=err_pat):
            ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")


def test_pr462_r2_pd_pairing_multiconnector_explicit_module_decodebench_and_bootstrap(
    tmp_path: Path,
) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-pd-r2.yaml"
    moon_mod = (
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
    )

    def _set_kv(doc: dict, slot: str, mutator) -> None:
        args = doc["presets"][slot]["args"]
        idx = args.index("--kv-transfer-config") + 1
        args[idx] = json.dumps(mutator(json.loads(args[idx])), separators=(",", ":"))

    def _wrap_multi(cfg: dict) -> dict:
        return {
            "kv_connector": "MultiConnector",
            "kv_role": cfg["kv_role"],
            "kv_connector_extra_config": {"connectors": [cfg]},
        }

    # 1. Explicit stock Mooncake module path matches registry MooncakeConnector (RDMA passes; RDMA vs TCP fails)
    mixed_ok = copy.deepcopy(orig_recipe)
    _set_kv(
        mixed_ok,
        "pd_prefill",
        lambda c: {**c, "kv_connector_module_path": moon_mod},
    )
    rec_path.write_text(yaml.safe_dump(mixed_ok, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )

    both_explicit_ok = copy.deepcopy(mixed_ok)
    _set_kv(
        both_explicit_ok,
        "pd_decode",
        lambda c: {**c, "kv_connector_module_path": moon_mod},
    )
    rec_path.write_text(
        yaml.safe_dump(both_explicit_ok, sort_keys=False), encoding="utf-8"
    )
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )

    explicit_proto_mismatch = copy.deepcopy(both_explicit_ok)
    _set_kv(
        explicit_proto_mismatch,
        "pd_decode",
        lambda c: {
            **c,
            "kv_connector_extra_config": {
                **c["kv_connector_extra_config"],
                "mooncake_protocol": "tcp",
            },
        },
    )
    explicit_proto_mismatch["presets"]["pd_decode"]["env"]["MOONCAKE_PROTOCOL"] = "tcp"
    rec_path.write_text(
        yaml.safe_dump(explicit_proto_mismatch, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # External custom connector with kv_connector_module_path continues to be supported
    custom_ok = copy.deepcopy(orig_recipe)
    for slot, role_name in (
        ("pd_prefill", "kv_producer"),
        ("pd_decode", "kv_consumer"),
    ):
        _set_kv(
            custom_ok,
            slot,
            lambda _c, r=role_name: {
                "kv_connector": "CustomPPUConnector",
                "kv_connector_module_path": "my_ext.kv_connector",
                "kv_role": r,
                "kv_connector_extra_config": {"nic": "{ib_devices}"},
            },
        )
    ppu_recipe.validate_serving_recipe_structure(custom_ok, context="custom_kv_ok")

    # 2. MultiConnector recursive role checks: valid nested passes; missing child kv_role and all-producer decode fail
    nested_ok = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        _set_kv(nested_ok, slot, _wrap_multi)
    rec_path.write_text(yaml.safe_dump(nested_ok, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )

    nested_missing_role = copy.deepcopy(nested_ok)
    _set_kv(
        nested_missing_role,
        "pd_decode",
        lambda c: {
            **c,
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        k: v
                        for k, v in c["kv_connector_extra_config"]["connectors"][
                            0
                        ].items()
                        if k != "kv_role"
                    }
                ]
            },
        },
    )
    with pytest.raises(
        ppu_recipe.ValidationError, match="KVTransferConfig requires kv_role"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            nested_missing_role, context="nested_missing_role"
        )

    nested_decode_producer_only = copy.deepcopy(nested_ok)
    _set_kv(
        nested_decode_producer_only,
        "pd_decode",
        lambda c: {
            **c,
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        **c["kv_connector_extra_config"]["connectors"][0],
                        "kv_role": "kv_producer",
                    }
                ]
            },
        },
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="pd_disagg role 'decode' requires effective connector kv_role",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            nested_decode_producer_only, context="decode_producer_child"
        )

    # 3. DecodeBenchConnector (direct or sole MultiConnector child) rejected for pd_disagg
    for wrap_it in (False, True):
        bench_doc = copy.deepcopy(orig_recipe)
        for slot in ("pd_prefill", "pd_decode"):
            _set_kv(
                bench_doc,
                slot,
                lambda c, w=wrap_it: (
                    _wrap_multi({**c, "kv_connector": "DecodeBenchConnector"})
                    if w
                    else {**c, "kv_connector": "DecodeBenchConnector"}
                ),
            )
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="DecodeBenchConnector fills local dummy KV",
        ):
            ppu_recipe.validate_serving_recipe_structure(
                bench_doc, context=f"decodebench_wrap_{wrap_it}"
            )

    # 4. Mooncake bootstrap & inert kv_port checks apply identically top-level and inside MultiConnector
    for nested in (False, True):
        valid_boot = copy.deepcopy(orig_recipe)
        del valid_boot["presets"]["pd_prefill"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"]
        for slot in ("pd_prefill", "pd_decode"):

            def _mut_ok(c: dict, s: str = slot, n: bool = nested) -> dict:
                c2 = copy.deepcopy(c)
                if s == "pd_prefill":
                    c2["kv_connector_extra_config"]["bootstrap_server_address"] = (
                        "{kv_ip}:{kv_port}"
                    )
                return _wrap_multi(c2) if n else c2

            _set_kv(valid_boot, slot, _mut_ok)
        ppu_recipe.validate_serving_recipe_structure(
            valid_boot, context=f"valid_boot_{nested}"
        )

        bad_boot = copy.deepcopy(orig_recipe)
        del bad_boot["presets"]["pd_prefill"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"]
        for slot in ("pd_prefill", "pd_decode"):

            def _mut_bad(c: dict, s: str = slot, n: bool = nested) -> dict:
                c2 = copy.deepcopy(c)
                if s == "pd_prefill":
                    c2["kv_connector_extra_config"]["bootstrap_server_address"] = (
                        "no-separator-{kv_port}"
                    )
                return _wrap_multi(c2) if n else c2

            _set_kv(bad_boot, slot, _mut_bad)
        with pytest.raises(
            ppu_recipe.ValidationError, match="bootstrap_server_address"
        ):
            ppu_recipe.validate_serving_recipe_structure(
                bad_boot, context=f"bad_boot_{nested}"
            )

        inert_port = copy.deepcopy(orig_recipe)
        del inert_port["presets"]["pd_prefill"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"]
        for slot in ("pd_prefill", "pd_decode"):

            def _mut_inert(c: dict, s: str = slot, n: bool = nested) -> dict:
                c2 = copy.deepcopy(c)
                if s == "pd_prefill":
                    c2["kv_port"] = "{kv_port}"
                return _wrap_multi(c2) if n else c2

            _set_kv(inert_port, slot, _mut_inert)
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="MooncakeConnector does not read KVTransferConfig\\.kv_port",
        ):
            ppu_recipe.validate_serving_recipe_structure(
                inert_port, context=f"inert_port_{nested}"
            )

    # 5. Multi-node pd_disagg (nodes=2) composes cluster layout checks WITH PD semantic checks
    mn_pd_ok = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        mn_pd_ok["presets"][slot]["topology"] = {
            "kind": "pd_disagg",
            "nodes": 2,
            "devices_per_node": 4,
            "role": "prefill" if slot == "pd_prefill" else "decode",
        }
        mn_pd_ok["presets"][slot]["args"].extend(
            [
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--master-addr",
                "{master_addr}",
            ]
        )
    for nested_mn in (False, True):
        mn_ctrl = copy.deepcopy(mn_pd_ok)
        if nested_mn:
            for slot in ("pd_prefill", "pd_decode"):
                _set_kv(mn_ctrl, slot, _wrap_multi)
        rec_path.write_text(yaml.safe_dump(mn_ctrl, sort_keys=False), encoding="utf-8")
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )

        # Wrong decode child/top-level role, DecodeBenchConnector, and inert kv_port must still fail when nodes=2
        mn_bad_role = copy.deepcopy(mn_ctrl)
        _set_kv(
            mn_bad_role,
            "pd_decode",
            lambda c, n=nested_mn: (
                {
                    **c,
                    "kv_connector_extra_config": {
                        "connectors": [
                            {
                                **c["kv_connector_extra_config"]["connectors"][0],
                                "kv_role": "kv_producer",
                            }
                        ]
                    },
                }
                if n
                else {**c, "kv_role": "kv_producer"}
            ),
        )
        with pytest.raises(ppu_recipe.ValidationError, match="kv_role"):
            ppu_recipe.validate_serving_recipe_structure(
                mn_bad_role, context=f"mn_pd_bad_role_{nested_mn}"
            )

        mn_bench = copy.deepcopy(mn_pd_ok)
        for slot in ("pd_prefill", "pd_decode"):
            _set_kv(
                mn_bench,
                slot,
                lambda c, n=nested_mn: (
                    _wrap_multi({**c, "kv_connector": "DecodeBenchConnector"})
                    if n
                    else {**c, "kv_connector": "DecodeBenchConnector"}
                ),
            )
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="DecodeBenchConnector fills local dummy KV",
        ):
            ppu_recipe.validate_serving_recipe_structure(
                mn_bench, context=f"mn_pd_bench_{nested_mn}"
            )

        mn_inert = copy.deepcopy(mn_pd_ok)
        del mn_inert["presets"]["pd_prefill"]["env"]["VLLM_MOONCAKE_BOOTSTRAP_PORT"]
        for slot in ("pd_prefill", "pd_decode"):

            def _mn_inert_mut(c: dict, s: str = slot, n: bool = nested_mn) -> dict:
                c2 = copy.deepcopy(c)
                if s == "pd_prefill":
                    c2["kv_port"] = "{kv_port}"
                return _wrap_multi(c2) if n else c2

            _set_kv(mn_inert, slot, _mn_inert_mut)
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="MooncakeConnector does not read KVTransferConfig\\.kv_port",
        ):
            ppu_recipe.validate_serving_recipe_structure(
                mn_inert, context=f"mn_pd_inert_{nested_mn}"
            )


def test_pr462_r2_single_node_sanity_preset_override_and_probe_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    fast_pol_rel = Path("tests/ppu/policy/models/glm-5.3-decode.yaml")
    model_pol_rel = Path("tests/ppu/policy/models/glm-5.3.yaml")
    ds_rel = Path("tests/ppu/policy/datasets/gsm8k.yaml")

    orig_recipe = yaml.safe_load((ROOT / recipe_rel).read_text(encoding="utf-8"))
    orig_fast_pol = yaml.safe_load((ROOT / fast_pol_rel).read_text(encoding="utf-8"))
    orig_model_pol = yaml.safe_load((ROOT / model_pol_rel).read_text(encoding="utf-8"))

    rec_path = tmp_path / recipe_rel
    fast_pol_path = tmp_path / fast_pol_rel
    model_pol_path = tmp_path / model_pol_rel
    ds_path = tmp_path / ds_rel
    for p in (rec_path, fast_pol_path, model_pol_path, ds_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(yaml.safe_dump(orig_recipe, sort_keys=False), encoding="utf-8")
    fast_pol_path.write_text(
        yaml.safe_dump(orig_fast_pol, sort_keys=False), encoding="utf-8"
    )
    model_pol_path.write_text(
        yaml.safe_dump(orig_model_pol, sort_keys=False), encoding="utf-8"
    )
    ds_path.write_bytes((ROOT / ds_rel).read_bytes())

    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ppu_recipe_runner, "resolve_local_checkpoint_dir", lambda *_a, **_kw: None
    )

    class _StopBeforeProcess(BaseException):
        pass

    popen_argvs: list[list[str]] = []

    def _capture_popen(argv, **_kw):
        popen_argvs.append(list(argv))
        raise _StopBeforeProcess

    monkeypatch.setattr(ppu_recipe_runner.subprocess, "Popen", _capture_popen)
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k_sentinel"))

    # 1. Preset overrides on run_fast_sanity & run_model_sanity:
    #    decode_ep, pd_prefill, pd_decode are skipped by default scan, explained on explicit
    #    selection, and rejected with 0 Popen calls in both runners; decode (8 cards) &
    #    prefill (4 cards) remain runnable.
    for bad_preset in ("decode_ep", "pd_prefill", "pd_decode"):
        pol_bad = copy.deepcopy(orig_fast_pol)
        pol_bad["tiers"]["fast_sanity"]["preset"] = bad_preset
        fast_pol_path.write_text(
            yaml.safe_dump(pol_bad, sort_keys=False), encoding="utf-8"
        )
        assert [
            r["key"]
            for r in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
        ] == ["glm-5.3"]
        with pytest.raises(ValueError, match="not runnable on single-node CI"):
            ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")
        fast_pol_path.write_text(
            yaml.safe_dump(orig_fast_pol, sort_keys=False), encoding="utf-8"
        )

        popen_argvs.clear()
        with pytest.raises(
            ppu_recipe.ValidationError, match="not runnable on single-node CI"
        ):
            ppu_recipe_runner.run_fast_sanity(
                recipe_path=rec_path,
                policy_path=fast_pol_path,
                results_dir=tmp_path / f"fs_{bad_preset}",
                preset=bad_preset,
                layer_mode="full",
                parser_mode="skip",
            )
        assert popen_argvs == []

        popen_argvs.clear()
        with pytest.raises(
            ppu_recipe.ValidationError, match="not runnable on single-node CI"
        ):
            ppu_recipe_runner.run_model_sanity(
                recipe_path=rec_path,
                policy_path=model_pol_path,
                results_dir=tmp_path / f"ms_{bad_preset}",
                preset=bad_preset,
                parser_mode="skip",
            )
        assert popen_argvs == []

    # Positive controls for Fast Sanity decode (8 cards) and Model Sanity prefill (4 cards)
    popen_argvs.clear()
    with pytest.raises(_StopBeforeProcess):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=fast_pol_path,
            results_dir=tmp_path / "fs_decode_ok",
            preset="decode",
            layer_mode="full",
            parser_mode="skip",
        )
    assert len(popen_argvs) == 1 and "--port" in popen_argvs[0]

    popen_argvs.clear()
    with pytest.raises(_StopBeforeProcess):
        ppu_recipe_runner.run_model_sanity(
            recipe_path=rec_path,
            policy_path=model_pol_path,
            results_dir=tmp_path / "ms_prefill_ok",
            preset="prefill",
            parser_mode="skip",
        )
    assert len(popen_argvs) == 1 and "--port" in popen_argvs[0]

    # 2. Static-valid non-probe endpoints (pooling/embed, TLS, --skip-tokenizer-init)
    #    pass recipe catalog validation but are rejected by selector & runner before Popen.
    model_pol_path.unlink()
    for extra_args, extra_env, err_sub in (
        (
            ["--runner", "pooling", "--convert", "embed"],
            {},
            "does not serve /v1/chat/completions",
        ),
        (
            ["--ssl-certfile", "server.crt", "--ssl-keyfile", "server.key"],
            {},
            "enables TLS",
        ),
        (["--skip-tokenizer-init"], {}, "sets --skip-tokenizer-init"),
    ):
        doc = copy.deepcopy(orig_recipe)
        doc["presets"]["decode"]["args"].extend(extra_args)
        doc["presets"]["decode"].setdefault("env", {}).update(extra_env)
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )
        assert ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"] == []
        with pytest.raises(ValueError, match=err_sub):
            ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")

        res_probe = ppu_recipe.resolve_recipe(
            rec_path, policy_path=fast_pol_path, tier="fast_sanity"
        )
        popen_argvs.clear()
        with pytest.raises(ppu_recipe.ValidationError, match=err_sub):
            ppu_recipe_runner._launch_resolved_server(
                res_probe, log_path=tmp_path / "never_spawned.log"
            )
        assert popen_argvs == []

    # 2b. Authentication fields (--api-key / VLLM_API_KEY) are forbidden in serving recipes
    #     and public catalog rendering, while ambient VLLM_API_KEY or direct launch flags
    #     still fail closed before Popen in selector/runner.
    rec_path.write_text(yaml.safe_dump(orig_recipe, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("VLLM_API_KEY", "example-only")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    assert ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"] == []
    with pytest.raises(ValueError, match="requires API key authentication"):
        ppu_e2e_select.build_recipe_matrix("glm-5.3-decode", "fast_sanity")
    clean_decode_res = ppu_recipe.resolve_recipe(
        rec_path, policy_path=fast_pol_path, tier="fast_sanity"
    )
    popen_argvs.clear()
    with pytest.raises(
        ppu_recipe.ValidationError, match="requires API key authentication"
    ):
        ppu_recipe_runner._launch_resolved_server(
            clean_decode_res, log_path=tmp_path / "never_spawned_env_auth.log"
        )
    assert popen_argvs == []
    monkeypatch.delenv("VLLM_API_KEY", raising=False)

    direct_flag_auth = copy.deepcopy(clean_decode_res)
    direct_flag_auth["flags"] = [
        *clean_decode_res["flags"],
        "--api-key",
        "example-only",
    ]
    popen_argvs.clear()
    with pytest.raises(ppu_recipe.ValidationError, match="api-key|API key"):
        ppu_recipe_runner._launch_resolved_server(
            direct_flag_auth, log_path=tmp_path / "never_spawned_flag_auth.log"
        )
    assert popen_argvs == []

    kimi_orig = yaml.safe_load(
        (RECIPES_DIR / "moonshotai" / "Kimi-K2.6.yaml").read_text(encoding="utf-8")
    )
    for base_doc, slot_name in (
        (kimi_orig, "eval_longctx"),
        (orig_recipe, "pd_decode"),
    ):
        for auth_args, auth_env in (
            (["--api-key", "example-only"], {}),
            ([], {"VLLM_API_KEY": "example-only"}),
        ):
            bad_auth_doc = copy.deepcopy(base_doc)
            slot_cfg = bad_auth_doc.setdefault("presets", {}).setdefault(
                slot_name,
                {"hardware": "zhenwu_m890", "args": ["--max-model-len", "65536"]},
            )
            slot_cfg.setdefault("args", []).extend(auth_args)
            slot_cfg.setdefault("env", {}).update(auth_env)
            auth_rec_path = (
                tmp_path / "tests" / "ppu" / "recipes" / f"bad_auth_{slot_name}.yaml"
            )
            auth_rec_path.write_text(
                yaml.safe_dump(bad_auth_doc, sort_keys=False), encoding="utf-8"
            )
            try:
                with pytest.raises(
                    ppu_recipe.ValidationError, match="--api-key|VLLM_API_KEY"
                ):
                    ppu_recipe.validate_paths([auth_rec_path], vllm_parser_mode="skip")
                with pytest.raises(
                    ppu_recipe.ValidationError, match="--api-key|VLLM_API_KEY"
                ):
                    ppu_recipe.resolve_recipe(auth_rec_path, preset=slot_name)
            finally:
                auth_rec_path.unlink(missing_ok=True)
    with pytest.raises(ppu_recipe.ValidationError, match="--api-key|VLLM_API_KEY"):
        ppu_recipe._format_flags_and_env(["--api-key", "example-only"], {})
    with pytest.raises(ppu_recipe.ValidationError, match="--api-key|VLLM_API_KEY"):
        ppu_recipe._format_flags_and_env([], {"VLLM_API_KEY": "example-only"})

    # 3. Loopback HTTP probe contract: health=200 alone fails /v1/models 401 when auth is enabled,
    #    whereas plain unauthenticated HTTP passes /health, /v1/models, and /v1/chat/completions.
    probe_cfg = orig_fast_pol["tiers"]["fast_sanity"]["probe"]
    require_bearer = {"enabled": True}

    class _ProbeHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return None

        def _check_auth(self) -> bool:
            if not require_bearer["enabled"] or self.path == "/health":
                return True
            if self.headers.get("Authorization") == "Bearer example-only":
                return True
            body = json.dumps({"error": "Unauthorized"}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def do_GET(self):
            if not self._check_auth():
                return
            payload = {} if self.path == "/health" else {"data": [{"id": "glm-5.3"}]}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if not self._check_auth():
                return
            body = json.dumps(
                {
                    "choices": [
                        {"message": {"content": "42 ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"completion_tokens": 2},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    from urllib.error import HTTPError

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ProbeHandler)
    srv_port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        # With API-key auth enabled: /health is 200, but _probe_ready (/v1/models) and chat probe fail 401
        assert ppu_recipe_runner._probe_ready(srv_port, "glm-5.3") is False
        with pytest.raises(HTTPError) as exc_info:
            ppu_recipe_runner._send_chat_probe(
                port=srv_port, served_name="glm-5.3", probe=probe_cfg
            )
        assert exc_info.value.code == 401

        # Positive control (plain unauthenticated HTTP): /health, /v1/models, and /v1/chat/completions pass
        require_bearer["enabled"] = False
        assert ppu_recipe_runner._probe_ready(srv_port, "glm-5.3") is True
        chat_res = ppu_recipe_runner._send_chat_probe(
            port=srv_port, served_name="glm-5.3", probe=probe_cfg
        )
        assert chat_res["status"] == "pass" and chat_res["completion_tokens"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_multivariant_isolation_guard_and_allow_shared_fields() -> None:
    glm_doc = yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    ppu_recipe.validate_serving_recipe_structure(glm_doc, context="glm_control")

    # 1. Silent inheritance (omitting any isolated field on a non-default variant) fails closed.
    for missing_field in ("assets", "hf_model_id", "golden_model_key", "served_name"):
        bad = copy.deepcopy(glm_doc)
        bad["variants"]["fp8"].pop(missing_field)
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=rf"requires explicit '{missing_field}' on non-default variant 'fp8'",
        ):
            ppu_recipe.validate_serving_recipe_structure(bad, context="missing_field")

    # 2. Explicit duplication of default/top-level values without allow_shared_fields fails closed.
    dup_assets = copy.deepcopy(glm_doc)
    dup_assets["variants"]["fp8"]["assets"] = copy.deepcopy(glm_doc["ppu"]["assets"])
    with pytest.raises(ppu_recipe.ValidationError, match=r"assets\.model.*duplicates"):
        ppu_recipe.validate_serving_recipe_structure(dup_assets, context="dup_assets")

    for field, dup_val in (
        ("hf_model_id", glm_doc["ppu"]["hf_model_id"]),
        ("golden_model_key", glm_doc["ppu"]["golden_model_key"]),
        ("served_name", glm_doc["ppu"]["served_name"]),
    ):
        dup = copy.deepcopy(glm_doc)
        dup["variants"]["fp8"][field] = dup_val
        with pytest.raises(
            ppu_recipe.ValidationError, match=rf"{field}.*duplicates default/top-level"
        ):
            ppu_recipe.validate_serving_recipe_structure(dup, context=f"dup_{field}")

    # 3. Colliding values between two non-default variants fail closed.
    glm3_doc = copy.deepcopy(glm_doc)
    glm3_doc["variants"]["w8a8_int8"] = copy.deepcopy(glm_doc["variants"]["fp8"])
    glm3_doc["variants"]["w8a8_int8"].update(
        {
            "precision": "w8a8_int8",
            "hardware": "zhenwu_810e",
            "assets": {"model": "glm-5.3-w8a8-int8", "tokenizer": "glm-5.3-w8a8-int8"},
            "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
            "golden_model_key": "glm_5_3_w8a8_int8",
            "served_name": "glm-5.3-w8a8-int8",
        }
    )
    ppu_recipe.validate_serving_recipe_structure(glm3_doc, context="glm3_control")

    sibling_dup = copy.deepcopy(glm3_doc)
    sibling_dup["variants"]["w8a8_int8"]["served_name"] = sibling_dup["variants"][
        "fp8"
    ]["served_name"]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"served_name.*duplicates variant '(?:fp8|w8a8_int8)'",
    ):
        ppu_recipe.validate_serving_recipe_structure(sibling_dup, context="sibling_dup")

    # 4. Unsupported or duplicate allow_shared_fields fail closed.
    bad_exempt = copy.deepcopy(glm_doc)
    bad_exempt["variants"]["fp8"]["allow_shared_fields"] = ["precision"]
    with pytest.raises(
        ppu_recipe.ValidationError, match="allow_shared_fields has unsupported field"
    ):
        ppu_recipe.validate_serving_recipe_structure(bad_exempt, context="bad_exempt")

    dup_exempt = copy.deepcopy(glm_doc)
    dup_exempt["variants"]["fp8"]["allow_shared_fields"] = [
        "served_name",
        "served_name",
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match="allow_shared_fields must not contain duplicates",
    ):
        ppu_recipe.validate_serving_recipe_structure(dup_exempt, context="dup_exempt")

    # 5. Positive control: explicit allow_shared_fields permits intentional sharing only for listed fields.
    shared_ok = copy.deepcopy(glm_doc)
    shared_ok["variants"]["fp8"].pop("served_name")
    shared_ok["variants"]["fp8"]["allow_shared_fields"] = ["served_name"]
    ppu_recipe.validate_serving_recipe_structure(shared_ok, context="shared_ok")

    # Still rejects unexempted fields when only served_name is exempted.
    shared_ok["variants"]["fp8"].pop("hf_model_id")
    with pytest.raises(
        ppu_recipe.ValidationError, match="requires explicit 'hf_model_id'"
    ):
        ppu_recipe.validate_serving_recipe_structure(
            shared_ok, context="partial_exempt"
        )

    # 6. Fallback identity equivalence & exempted-sibling collision fail closed.
    fallback_dup = copy.deepcopy(glm_doc)
    for blk in (fallback_dup["ppu"], fallback_dup["variants"]["default"]):
        blk.pop("golden_model_key", None)
        blk.pop("served_name", None)
        blk.pop("hf_model_id", None)
    fallback_dup["variants"]["fp8"]["served_name"] = fallback_dup["ppu"]["assets"][
        "model"
    ]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"served_name.*duplicates default/top-level value",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            fallback_dup, context="fallback_dup_served_name"
        )

    fallback_hf = copy.deepcopy(glm_doc)
    for blk in (fallback_hf["ppu"], fallback_hf["variants"]["default"]):
        blk.pop("hf_model_id", None)
    fallback_hf["variants"]["fp8"]["hf_model_id"] = fallback_hf["model"]["model_id"]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"hf_model_id.*duplicates default/top-level value",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            fallback_hf, context="fallback_dup_hf"
        )

    exempt_collision = copy.deepcopy(glm3_doc)
    exempt_collision["variants"]["fp8"]["allow_shared_fields"] = [
        "served_name",
        "assets",
    ]
    exempt_collision["variants"]["w8a8_int8"]["served_name"] = exempt_collision[
        "variants"
    ]["fp8"]["served_name"]
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"w8a8_int8\.served_name.*duplicates variant 'fp8'",
    ):
        ppu_recipe.validate_serving_recipe_structure(
            exempt_collision, context="exempt_collision"
        )


def test_multivariant_assets_map_runtime_collision_isolation(tmp_path: Path) -> None:
    glm_path = RECIPES_DIR / "zai-org" / "GLM-5.3.yaml"
    glm_doc = yaml.safe_load(glm_path.read_text(encoding="utf-8"))
    glm3_doc = copy.deepcopy(glm_doc)
    glm3_doc["variants"]["w8a8_int8"] = copy.deepcopy(glm3_doc["variants"]["fp8"])
    glm3_doc["variants"]["w8a8_int8"].update(
        {
            "precision": "w8a8_int8",
            "hardware": "zhenwu_810e",
            "assets": {"model": "glm-5.3-w8a8-int8", "tokenizer": "glm-5.3-w8a8-int8"},
            "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
            "golden_model_key": "glm_5_3_w8a8_int8",
            "served_name": "glm-5.3-w8a8-int8",
        }
    )
    rec_path = tmp_path / "GLM-5.3.yaml"
    rec_path.write_text(yaml.safe_dump(glm3_doc, sort_keys=False), encoding="utf-8")

    # 1. Colliding runtime assets_map between w8a8_int8 and fp8 fails closed across resolve entries.
    colliding_map = tmp_path / "colliding_assets.yaml"
    colliding_map.write_text(
        yaml.safe_dump(
            {
                "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                "glm-5.3-fp8": "/models/glm-5.3-fp8",
                "glm-5.3-w8a8-int8": "/models/glm-5.3-fp8",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    for variant_name in ("default", "fp8", "w8a8_int8"):
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"assets_map resolves model asset.*colliding with",
        ):
            ppu_recipe.resolve_recipe(
                rec_path,
                variant=variant_name,
                assets_map_path=colliding_map,
            )

    slash_nested_map = tmp_path / "slash_nested_assets.yaml"
    slash_nested_map.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                    "glm-5.3-fp8": "/models/glm-5.3-fp8",
                    "glm-5.3-w8a8-int8": "/models/./glm-5.3-fp8/",
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    for variant_name in ("default", "fp8", "w8a8_int8"):
        with pytest.raises(
            ppu_recipe.ValidationError,
            match=r"assets_map resolves model asset.*colliding with",
        ):
            ppu_recipe.resolve_recipe(
                rec_path,
                variant=variant_name,
                assets_map_path=slash_nested_map,
            )

    real_fp8_dir = tmp_path / "real_fp8"
    real_fp8_dir.mkdir()
    symlink_int8_dir = tmp_path / "symlink_int8"
    symlink_int8_dir.symlink_to(real_fp8_dir)
    symlink_map = tmp_path / "symlink_assets.yaml"
    symlink_map.write_text(
        yaml.safe_dump(
            {
                "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                "glm-5.3-fp8": str(real_fp8_dir),
                "glm-5.3-w8a8-int8": str(symlink_int8_dir),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"assets_map resolves model asset.*colliding with",
    ):
        ppu_recipe.resolve_recipe(
            rec_path,
            variant="w8a8_int8",
            assets_map_path=symlink_map,
        )

    # 2. Distinct runtime paths pass as positive control.
    distinct_map = tmp_path / "distinct_assets.yaml"
    distinct_map.write_text(
        yaml.safe_dump(
            {
                "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                "glm-5.3-fp8": "/models/glm-5.3-fp8",
                "glm-5.3-w8a8-int8": "/models/glm-5.3-int8",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res_int8 = ppu_recipe.resolve_recipe(
        rec_path,
        variant="w8a8_int8",
        assets_map_path=distinct_map,
    )
    assert res_int8["argv"][2] == "/models/glm-5.3-int8"

    # 3. Exempted variant may share checkpoint via assets_map, while unexempted sibling colliding with it fails.
    exempt_rec = copy.deepcopy(glm3_doc)
    exempt_rec["variants"]["fp8"]["allow_shared_fields"] = ["assets"]
    exempt_path = tmp_path / "GLM-5.3-exempt.yaml"
    exempt_path.write_text(
        yaml.safe_dump(exempt_rec, sort_keys=False), encoding="utf-8"
    )
    shared_ok_map = tmp_path / "shared_ok_assets.yaml"
    shared_ok_map.write_text(
        yaml.safe_dump(
            {
                "glm-5.3-mxfp4": "/models/glm-5.3-shared",
                "glm-5.3-fp8": "/models/glm-5.3-shared",
                "glm-5.3-w8a8-int8": "/models/glm-5.3-int8",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res_fp8_shared = ppu_recipe.resolve_recipe(
        exempt_path,
        variant="fp8",
        assets_map_path=shared_ok_map,
    )
    assert res_fp8_shared["argv"][2] == "/models/glm-5.3-shared"

    shared_collide_map = tmp_path / "shared_collide_assets.yaml"
    shared_collide_map.write_text(
        yaml.safe_dump(
            {
                "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                "glm-5.3-fp8": "/models/glm-5.3-shared",
                "glm-5.3-w8a8-int8": "/models/glm-5.3-shared",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"w8a8_int8: assets_map resolves.*colliding with variant 'fp8'",
    ):
        ppu_recipe.resolve_recipe(
            exempt_path,
            variant="w8a8_int8",
            assets_map_path=shared_collide_map,
        )


def test_stray_serving_recipe_scan_blocks_wild_copies_and_allows_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/other.yaml").write_text(
        "schema_version: custom/v1\nfoo: bar\n", encoding="utf-8"
    )
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)

    # Positive control: clean tree passes validate --all and direct scan.
    assert ppu_recipe.scan_stray_serving_recipes(tmp_path) == []
    assert ppu_recipe.main(["validate", "--all", "--vllm-parser", "skip"]) == 0

    valid_recipe = (tmp_path / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
        encoding="utf-8"
    )

    # 1. Stray ppu-serving/v1 under candidate_case/ fails validate --all & direct validate_paths.
    stray = tmp_path / "tests/ppu/candidate_case/light_perf/Qwen3.8-27B.yaml"
    stray.parent.mkdir(parents=True)
    stray.write_text(valid_recipe, encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="stray 'ppu-serving/v1'"):
        ppu_recipe.validate_paths(
            ppu_recipe._discover_default_paths(tmp_path),
            vllm_parser_mode="skip",
            check_repo_stray_recipes=True,
        )
    with pytest.raises(ppu_recipe.ValidationError, match="must reside under"):
        ppu_recipe.validate_paths([stray], vllm_parser_mode="skip")
    stray.unlink()

    # 2. Multi-document YAML outside recipes/ containing ppu-serving/v1 fails closed.
    multi = tmp_path / "configs/multi.yml"
    multi.write_text("---\nfoo: 1\n---\n" + valid_recipe, encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="configs/multi.yml"):
        ppu_recipe.scan_stray_serving_recipes(tmp_path)
    multi.unlink()

    # 3. Misnamed .yml inside recipes/ is rejected so it cannot bypass *.yaml discovery.
    bad_ext = tmp_path / "tests/ppu/recipes/Qwen/Stray.yml"
    bad_ext.write_text(valid_recipe, encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="Stray.yml"):
        ppu_recipe.scan_stray_serving_recipes(tmp_path)
    bad_ext.unlink()

    # 4. Unicode-escaped schema_version outside recipes/ (in .yaml, .yml, and multi-doc) fails closed.
    escaped_recipe = valid_recipe.replace(
        "schema_version: ppu-serving/v1",
        'schema_version: "ppu-serving\\u002fv1"',
        1,
    )
    for rel in (
        "configs/escaped.yaml",
        "configs/escaped.yml",
        "configs/escaped_multi.yml",
    ):
        target = tmp_path / rel
        content = (
            escaped_recipe
            if "multi" not in rel
            else "---\nfoo: 1\n---\n" + escaped_recipe
        )
        target.write_text(content, encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=rel):
            ppu_recipe.scan_stray_serving_recipes(tmp_path)
        target.unlink()

    # 5. Hidden dotfile inside recipes/ containing ppu-serving/v1 is also rejected.
    hidden = tmp_path / "tests/ppu/recipes/Qwen/.hidden.yaml"
    hidden.write_text(escaped_recipe, encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match=r"\.hidden\.yaml"):
        ppu_recipe.scan_stray_serving_recipes(tmp_path)
    hidden.unlink()

    # 6. Multi-doc with leading custom YAML tag (!Ref) + quoted/escaped subsequent recipe fails closed across all entrypoints.
    quoted_unescaped = valid_recipe.replace(
        "schema_version: ppu-serving/v1",
        '"schema_version": ppu-serving/v1',
        1,
    )
    quoted_escaped = valid_recipe.replace(
        "schema_version: ppu-serving/v1",
        '"schema_version": "ppu-serving\\u002fv1"',
        1,
    )
    flow_doc = yaml.safe_load(valid_recipe)
    flow_escaped = json.dumps(flow_doc, ensure_ascii=True).replace(
        '"ppu-serving/v1"',
        '"ppu-serving\\u002fv1"',
        1,
    )
    for rel, body in (
        (
            "configs/tag_unescaped.yml",
            "---\nref: !Ref CommonSetting\n---\n" + quoted_unescaped,
        ),
        (
            "configs/tag_escaped.yaml",
            "---\nref: !Ref CommonSetting\n---\n" + quoted_escaped,
        ),
        ("configs/jinja_broken.yml", "---\nfoo: {{ broken }\n---\n" + quoted_escaped),
        (
            "configs/jinja_broken_inline_flow.yml",
            "---\nfoo: {{ broken }\n--- " + flow_escaped + "\n",
        ),
    ):
        target = tmp_path / rel
        target.write_text(body, encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match=rel):
            ppu_recipe.scan_stray_serving_recipes(tmp_path)
        with pytest.raises(ppu_recipe.ValidationError, match=rel):
            ppu_recipe.main(["validate", "--vllm-parser", "skip"])
        with pytest.raises(ppu_recipe.ValidationError, match=rel):
            ppu_recipe.main(["validate", "--all", "--vllm-parser", "skip"])
        target.unlink()

    # Positive control: multi-doc with custom !Ref tag and non-serving schema passes.
    benign_tag = tmp_path / "configs/tag_benign.yaml"
    benign_tag.write_text(
        '---\nref: !Ref CommonSetting\n---\n"schema_version": custom/v1\n',
        encoding="utf-8",
    )
    assert ppu_recipe.scan_stray_serving_recipes(tmp_path) == []
    assert ppu_recipe.main(["validate", "--all", "--vllm-parser", "skip"]) == 0
    benign_tag.unlink()


def test_resolved_command_diff_and_pr_template(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    shutil.copytree(ROOT / "tests/ppu", base_dir / "tests/ppu")
    shutil.copytree(ROOT / "tests/ppu", head_dir / "tests/ppu")

    # 1. Unchanged trees with --only-when-changed emit empty string.
    assert (
        ppu_recipe.render_resolved_diff_markdown(
            base_root=base_dir,
            head_root=head_dir,
            only_when_changed=True,
            include_signoff_hint=True,
        )
        == ""
    )

    # 2. Modify recipe flag/env and policy tier; verify diff table & sign-off checklist.
    qwen_head = head_dir / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
    qwen_doc = yaml.safe_load(qwen_head.read_text(encoding="utf-8"))
    qwen_doc["ppu"]["topology"]["devices_per_node"] = 4
    qwen_doc["model"]["base_args"] = [
        "--tensor-parallel-size",
        "4",
        "--max-model-len",
        "32768",
        "--trust-remote-code",
    ]
    qwen_doc["model"]["base_env"] = {"VLLM_ENGINE_READY_TIMEOUT_S": "4800"}
    qwen_head.write_text(yaml.safe_dump(qwen_doc, sort_keys=False), encoding="utf-8")

    qwen_pol_head = head_dir / "tests/ppu/policy/models/qwen3.8-27b.yaml"
    qwen_pol_doc = yaml.safe_load(qwen_pol_head.read_text(encoding="utf-8"))
    glm_pol_doc = yaml.safe_load(
        (head_dir / "tests/ppu/policy/models/glm-5.3.yaml").read_text(encoding="utf-8")
    )
    qwen_pol_doc["accuracy_gate"] = copy.deepcopy(glm_pol_doc["accuracy_gate"])
    qwen_pol_doc["tiers"]["model_sanity"] = copy.deepcopy(
        glm_pol_doc["tiers"]["model_sanity"]
    )
    for stage in qwen_pol_doc["tiers"]["model_sanity"]["stages"]:
        stage.pop("preset", None)
    qwen_pol_head.write_text(
        yaml.safe_dump(qwen_pol_doc, sort_keys=False), encoding="utf-8"
    )

    diff_md = ppu_recipe.render_resolved_diff_markdown(
        base_root=base_dir,
        head_root=head_dir,
        only_when_changed=True,
        include_signoff_hint=True,
    )
    assert "## Resolved Command Diff (base -> head)" in diff_md
    assert "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml" in diff_md
    assert "--tensor-parallel-size 2" in diff_md
    assert "--tensor-parallel-size 4" in diff_md
    assert "+ VLLM_ENGINE_READY_TIMEOUT_S=4800" in diff_md
    assert "`—` -> `model_sanity`" in diff_md
    assert "### Model Recipe Sign-off Checklist" in diff_md

    # 3. Notes-only metadata edit reports no resolved changes without error.
    meta_head = tmp_path / "meta_head"
    shutil.copytree(ROOT / "tests/ppu", meta_head / "tests/ppu")
    glm_meta = meta_head / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    glm_doc = yaml.safe_load(glm_meta.read_text(encoding="utf-8"))
    glm_doc["notes"] = (glm_doc.get("notes", "") + " Updated note.").strip()
    glm_meta.write_text(yaml.safe_dump(glm_doc, sort_keys=False), encoding="utf-8")
    meta_md = ppu_recipe.render_resolved_diff_markdown(
        base_root=base_dir,
        head_root=meta_head,
        only_when_changed=True,
    )
    assert "_No resolved argv, env, or tier changes" in meta_md

    # 4. Real git commit comparison via CLI `diff --base-ref`.
    git_repo = tmp_path / "git_repo"
    shutil.copytree(ROOT / "tests/ppu", git_repo / "tests/ppu")
    subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=git_repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "-m", "base"], cwd=git_repo, check=True
    )
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=git_repo, text=True
    ).strip()
    shutil.copy2(qwen_head, git_repo / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
    cli_md = ppu_recipe.render_resolved_diff_markdown(
        base_ref=base_sha,
        repo_root=git_repo,
        only_when_changed=True,
    )
    assert "--tensor-parallel-size 4" in cli_md

    rc = ppu_recipe.main(
        [
            "diff",
            "--base-root",
            str(base_dir),
            "--head-root",
            str(head_dir),
            "--only-when-changed",
        ]
    )
    assert rc == 0
    assert "Resolved Command Diff" in capsys.readouterr().out

    # 5. PR template contains the 3-item Model Recipe Sign-off checklist.
    tpl = (ROOT / ".github/pull_request_template.md").read_text(encoding="utf-8")
    for required in (
        "Model Recipe Sign-off",
        "Resolved Command Diff",
        "HTTP 200",
        "Recipe gates & verification links",
        "sampling contract",
    ):
        assert required in tpl
    assert "replaces_legacy_cases" not in tpl

    # 6. _md_code chooses a fence longer than any embedded backtick run.
    assert ppu_recipe._md_code("a``b") == "``` a``b ```"

    # 7. Redaction error never leaks raw private IP literals in diagnostics.
    leak_base = tmp_path / "leak_base"
    shutil.copytree(ROOT / "tests/ppu", leak_base / "tests/ppu")
    qwen_leak = leak_base / "tests/ppu/recipes/Qwen/10.24.3.8.yaml"
    qwen_leak.write_text(
        (leak_base / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ppu_recipe.ValidationError, match="ipv4_literal") as exc_info:
        ppu_recipe.render_resolved_diff_markdown(
            base_root=leak_base,
            head_root=base_dir,
            only_when_changed=True,
        )
    assert "10.24.3.8" not in str(exc_info.value)

    args_leak_base = tmp_path / "args_leak_base"
    shutil.copytree(ROOT / "tests/ppu", args_leak_base / "tests/ppu")
    qwen_args_leak = args_leak_base / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
    qwen_args_doc = yaml.safe_load(qwen_args_leak.read_text(encoding="utf-8"))
    qwen_args_doc["model"]["base_args"] = [
        *qwen_args_doc["model"]["base_args"],
        "--tokenizer-mode",
        "http://10.24.3.8/models",
    ]
    qwen_args_leak.write_text(
        yaml.safe_dump(qwen_args_doc, sort_keys=False), encoding="utf-8"
    )
    args_diff_md = ppu_recipe.render_resolved_diff_markdown(
        base_root=args_leak_base,
        head_root=base_dir,
        only_when_changed=True,
    )
    assert "10.24.3.8" not in args_diff_md

    # 8. Variant isolation & assets_map collision errors redact credentials before stderr/ValidationError.
    fake_cred = "ghp_REVIEW_ONLY_12345678"
    cred_rec = copy.deepcopy(
        yaml.safe_load((RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text())
    )
    cred_rec["ppu"]["served_name"] = fake_cred
    cred_rec["variants"]["default"]["served_name"] = fake_cred
    cred_rec["variants"]["fp8"]["served_name"] = fake_cred
    with pytest.raises(ppu_recipe.ValidationError, match="redacted") as cred_exc:
        ppu_recipe.validate_serving_recipe_structure(cred_rec, context="cred_leak")
    assert fake_cred not in str(cred_exc.value)

    cred_cli_root = tmp_path / "cred_cli"
    shutil.copytree(ROOT / "tests/ppu", cred_cli_root / "tests/ppu")
    cred_cli_rec = cred_cli_root / "tests/ppu/recipes/zai-org/GLM-5.3.yaml"
    cred_cli_rec.write_text(yaml.safe_dump(cred_rec, sort_keys=False), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/ci/ppu_recipe.py"),
            "validate",
            str(cred_cli_rec),
            "--vllm-parser",
            "skip",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert fake_cred not in proc.stdout
    assert fake_cred not in proc.stderr


def test_pr462_r3_tls_combined_pem_vs_multiport_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    recipe_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    pol_rel = Path("tests/ppu/policy/models/glm-5.3.yaml")
    decode_pol_rel = Path("tests/ppu/policy/models/glm-5.3-decode.yaml")
    ds_rel = Path("tests/ppu/policy/datasets/gsm8k.yaml")

    orig_recipe = yaml.safe_load((ROOT / recipe_rel).read_text(encoding="utf-8"))
    for rel in (recipe_rel, pol_rel, decode_pol_rel, ds_rel):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    rec_path = tmp_path / recipe_rel
    pol_path = tmp_path / pol_rel

    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ppu_recipe_runner, "resolve_local_checkpoint_dir", lambda *_a, **_kw: None
    )

    class _StopLaunch(BaseException):
        pass

    popen_calls: list[list[str]] = []

    def _intercept_popen(argv, **_kw):
        popen_calls.append(list(argv))
        raise _StopLaunch

    monkeypatch.setattr(ppu_recipe_runner.subprocess, "Popen", _intercept_popen)
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k_sentinel"))

    # 1. Ordinary serve: combined PEM (--ssl-certfile alone), two-same PEM, and split cert+key
    #    are valid in catalog, skipped ONLY for the affected policy in default matrix scan,
    #    and rejected before Popen on explicit selection and direct Fast/Model runners.
    for label, tls_args in (
        ("combined_cert_only", ["--ssl-certfile=combined.pem"]),
        (
            "two_same_pem",
            ["--ssl-certfile", "combined.pem", "--ssl-keyfile", "combined.pem"],
        ),
        (
            "split_cert_key",
            ["--ssl-certfile=server.pem", "--ssl-keyfile", "server.key"],
        ),
    ):
        doc = copy.deepcopy(orig_recipe)
        doc["presets"]["prefill"]["args"].extend(tls_args)
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        report = ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")
        assert report["checked_combinations"] == 12, label
        # glm-5.3 (prefill) skipped by default scan; glm-5.3-decode (decode, plain HTTP) kept
        assert [
            r["key"]
            for r in ppu_e2e_select.build_recipe_matrix(
                "", "fast_sanity", include_all=True
            )["include"]
        ] == ["glm-5.3-decode"], label
        with pytest.raises(ValueError, match="enables TLS"):
            ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")

        popen_calls.clear()
        with pytest.raises(ppu_recipe.ValidationError, match="enables TLS"):
            ppu_recipe_runner.run_fast_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=tmp_path / f"fs_{label}",
                preset="prefill",
                layer_mode="full",
                parser_mode="skip",
            )
        assert popen_calls == [], label

        popen_calls.clear()
        with pytest.raises(ppu_recipe.ValidationError, match="enables TLS"):
            ppu_recipe_runner.run_model_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=tmp_path / f"ms_{label}",
                preset="prefill",
                parser_mode="skip",
            )
        assert popen_calls == [], label

    # 2. --ssl-ca-certs alone stays plaintext HTTP across catalog, selector, and both runners
    ca_doc = copy.deepcopy(orig_recipe)
    ca_doc["presets"]["prefill"]["args"].append("--ssl-ca-certs=ca.pem")
    rec_path.write_text(yaml.safe_dump(ca_doc, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
            "checked_combinations"
        ]
        == 12
    )
    assert "glm-5.3" in [
        r["key"]
        for r in ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]
    ]
    popen_calls.clear()
    with pytest.raises(_StopLaunch):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "fs_ca_only",
            preset="prefill",
            layer_mode="full",
            parser_mode="skip",
        )
    assert len(popen_calls) == 1
    popen_calls.clear()
    with pytest.raises(_StopLaunch):
        ppu_recipe_runner.run_model_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "ms_ca_only",
            preset="prefill",
            parser_mode="skip",
        )
    assert len(popen_calls) == 1

    # 3. --ssl-keyfile without --ssl-certfile and empty CA path remain invalid on ordinary serve
    for bad_tls in (["--ssl-keyfile", "server.key"], ["--ssl-ca-certs", ""]):
        bad_doc = copy.deepcopy(orig_recipe)
        bad_doc["presets"]["decode"]["args"].extend(bad_tls)
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match="--ssl-"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # 4. Multi-port supervisor still requires --ssl-keyfile and --ssl-certfile as a pair
    for bad_sup_tls in (
        ["--ssl-certfile=combined.pem"],
        ["--ssl-keyfile", "server.key"],
    ):
        sup_bad = copy.deepcopy(orig_recipe)
        sup_bad["presets"]["decode_ep"]["args"].extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "8",
                *bad_sup_tls,
            ]
        )
        rec_path.write_text(yaml.safe_dump(sup_bad, sort_keys=False), encoding="utf-8")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="--ssl-keyfile and --ssl-certfile",
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    for ok_sup_tls in (
        [],
        ["--ssl-ca-certs=ca.pem"],
        ["--ssl-keyfile", "server.key", "--ssl-certfile=server.pem"],
    ):
        sup_ok = copy.deepcopy(orig_recipe)
        sup_ok["presets"]["decode_ep"]["args"].extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "8",
                *ok_sup_tls,
            ]
        )
        rec_path.write_text(yaml.safe_dump(sup_ok, sort_keys=False), encoding="utf-8")
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
                "checked_combinations"
            ]
            == 12
        )


def test_pr462_r3_pd_nested_multiconnector_roles_and_child_engine_id(
    tmp_path: Path,
) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-pd-r3-roles.yaml"

    def _wrap(child: dict, role: str | None = None) -> dict:
        return {
            "kv_connector": "MultiConnector",
            "kv_role": role or child["kv_role"],
            "kv_connector_extra_config": {"connectors": [child]},
        }

    def _mutate(doc: dict, slot: str, fn) -> None:
        args = doc["presets"][slot]["args"]
        idx = args.index("--kv-transfer-config") + 1
        args[idx] = json.dumps(fn(json.loads(args[idx])), separators=(",", ":"))

    for role in ("prefill", "decode"):
        target_slot = f"pd_{role}"
        # Positive controls: aligned middle role, kv_both middle role, and top-level engine_id
        for ok_label in ("aligned_middle", "both_middle", "root_engine_id"):
            doc_ok = copy.deepcopy(orig_recipe)
            for s in ("pd_prefill", "pd_decode"):

                def _mk_ok(c: dict, s_cur: str = s, lbl: str = ok_label) -> dict:
                    r = c["kv_role"]
                    if lbl == "aligned_middle":
                        return _wrap(_wrap(c, r), r)
                    if lbl == "both_middle":
                        return _wrap(_wrap(c, "kv_both"), r)
                    return {**_wrap(c, r), "engine_id": f"engine-{s_cur}"}

                _mutate(doc_ok, s, _mk_ok)
            rec_path.write_text(
                yaml.safe_dump(doc_ok, sort_keys=False), encoding="utf-8"
            )
            assert (
                ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                    "checked_combinations"
                ]
                == 12
            ), f"{role}_{ok_label}"

        # Counterexample 1: root MultiConnector immediate child has opposite role -> scheduler
        # KVTransferConfig._connector_roles() hides consumer/producer capability at the root
        doc_bad_mid = copy.deepcopy(orig_recipe)
        for s in ("pd_prefill", "pd_decode"):

            def _mk_bad_mid(c: dict, s_cur: str = s, ts: str = target_slot) -> dict:
                r = c["kv_role"]
                mid_role = (
                    ("kv_consumer" if r == "kv_producer" else "kv_producer")
                    if s_cur == ts
                    else r
                )
                return _wrap(_wrap(c, mid_role), r)

            _mutate(doc_bad_mid, s, _mk_bad_mid)
        rec_path.write_text(
            yaml.safe_dump(doc_bad_mid, sort_keys=False), encoding="utf-8"
        )
        with pytest.raises(ppu_recipe.ValidationError, match="kv_role"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

        # Counterexample 2: explicit engine_id on a MultiConnector child collides with
        # MultiConnector._get_connector_classes_and_configs(KVTransferConfig(**ktc, engine_id=...))
        doc_child_eid = copy.deepcopy(orig_recipe)
        for s in ("pd_prefill", "pd_decode"):

            def _mk_child_eid(c: dict, s_cur: str = s, ts: str = target_slot) -> dict:
                if s_cur == ts:
                    return _wrap({**c, "engine_id": f"child-{s_cur}"})
                return _wrap(c)

            _mutate(doc_child_eid, s, _mk_child_eid)
        rec_path.write_text(
            yaml.safe_dump(doc_child_eid, sort_keys=False), encoding="utf-8"
        )
        with pytest.raises(
            ppu_recipe.ValidationError, match=r"\.connectors\[0\].*engine_id"
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")


def test_pr462_r3_pd_remote_transport_one_side_wrapper_aux_and_dotted_flags(
    tmp_path: Path,
) -> None:
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-pd-r3-transport.yaml"

    def _wrap(child: dict, role: str | None = None) -> dict:
        return {
            "kv_connector": "MultiConnector",
            "kv_role": role or child["kv_role"],
            "kv_connector_extra_config": {"connectors": [child]},
        }

    def _mutate(doc: dict, slot: str, fn) -> None:
        args = doc["presets"][slot]["args"]
        idx = args.index("--kv-transfer-config") + 1
        args[idx] = json.dumps(fn(json.loads(args[idx])), separators=(",", ":"))

    # 1. ExampleHiddenStatesConnector and HiSparseConnector cannot satisfy cross-instance PD alone
    #    or as sole MultiConnector child, via registry name or official kv_connector_module_path.
    for conn_name, mod_suffix in (
        ("ExampleHiddenStatesConnector", "example_hidden_states_connector"),
        ("HiSparseConnector", "hisparse.connector"),
    ):
        for explicit_mod in (False, True):
            for wrapped in (False, True):
                bad_doc = copy.deepcopy(orig_recipe)
                for s in ("pd_prefill", "pd_decode"):

                    def _mk_local_only(
                        c: dict,
                        cn: str = conn_name,
                        ms: str = mod_suffix,
                        exp: bool = explicit_mod,
                        wr: bool = wrapped,
                    ) -> dict:
                        c2 = dict(c, kv_connector=cn)
                        if exp:
                            c2["kv_connector_module_path"] = (
                                f"vllm.distributed.kv_transfer.kv_connector.v1.{ms}"
                            )
                        return _wrap(c2) if wr else c2

                    _mutate(bad_doc, s, _mk_local_only)
                rec_path.write_text(
                    yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8"
                )
                with pytest.raises(
                    ppu_recipe.ValidationError,
                    match="cross-instance KV transfer connector",
                ):
                    ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # 2. One-sided MultiConnector wrapper around matching Mooncake RDMA passes; RDMA/TCP mismatch fails
    for wrapped_slot in ("pd_prefill", "pd_decode"):
        one_side_ok = copy.deepcopy(orig_recipe)
        _mutate(one_side_ok, wrapped_slot, _wrap)
        rec_path.write_text(
            yaml.safe_dump(one_side_ok, sort_keys=False), encoding="utf-8"
        )
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )

        one_side_mismatch = copy.deepcopy(one_side_ok)
        _mutate(
            one_side_mismatch,
            "pd_decode",
            lambda c: (
                {
                    **c,
                    "kv_connector_extra_config": {
                        "connectors": [
                            {
                                **c["kv_connector_extra_config"]["connectors"][0],
                                "kv_connector_extra_config": {
                                    **c["kv_connector_extra_config"]["connectors"][0][
                                        "kv_connector_extra_config"
                                    ],
                                    "mooncake_protocol": "tcp",
                                },
                            }
                        ]
                    },
                }
                if c["kv_connector"] == "MultiConnector"
                else {
                    **c,
                    "kv_connector_extra_config": {
                        **c["kv_connector_extra_config"],
                        "mooncake_protocol": "tcp",
                    },
                }
            ),
        )
        one_side_mismatch["presets"]["pd_decode"]["env"]["MOONCAKE_PROTOCOL"] = "tcp"
        rec_path.write_text(
            yaml.safe_dump(one_side_mismatch, sort_keys=False), encoding="utf-8"
        )
        with pytest.raises(
            ppu_recipe.ValidationError, match="incompatible KV transfer connector"
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # 3. Auxiliary local connectors coexisting with MooncakeConnector pass when prerequisites hold
    for aux_cfg in (
        {"kv_connector": "SimpleCPUOffloadConnector"},
        {
            "kv_connector": "HiSparseConnector",
            "kv_connector_extra_config": {"host_pool_gib": 4},
        },
        {"kv_connector": "ExampleHiddenStatesConnector"},
    ):
        aux_ok = copy.deepcopy(orig_recipe)
        for s in ("pd_prefill", "pd_decode"):

            def _mk_aux(c: dict, base_aux: dict = aux_cfg) -> dict:
                r = c["kv_role"]
                opp = "kv_producer" if r == "kv_consumer" else "kv_consumer"
                wrapped = _wrap(c)
                wrapped["kv_connector_extra_config"]["connectors"].insert(
                    0, {**copy.deepcopy(base_aux), "kv_role": opp}
                )
                return wrapped

            _mutate(aux_ok, s, _mk_aux)
        rec_path.write_text(yaml.safe_dump(aux_ok, sort_keys=False), encoding="utf-8")
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )

    # HiSparseConnector missing positive host_pool_gib fails even alongside MooncakeConnector
    hisparse_bad = copy.deepcopy(orig_recipe)
    _mutate(
        hisparse_bad,
        "pd_decode",
        lambda c: {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {
                "connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"},
                    c,
                ]
            },
        },
    )
    rec_path.write_text(yaml.safe_dump(hisparse_bad, sort_keys=False), encoding="utf-8")
    with pytest.raises(ppu_recipe.ValidationError, match="host_pool_gib"):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # 4. Multi-transport order semantics preserved: [CustomA, Mooncake] vs [Mooncake, CustomA] fails
    multi_order_ok = copy.deepcopy(orig_recipe)
    for s in ("pd_prefill", "pd_decode"):
        _mutate(
            multi_order_ok,
            s,
            lambda c: {
                "kv_connector": "MultiConnector",
                "kv_role": c["kv_role"],
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": "CustomConnectorA",
                            "kv_connector_module_path": "my_ext.conn_a",
                            "kv_role": c["kv_role"],
                        },
                        c,
                    ]
                },
            },
        )
    rec_path.write_text(
        yaml.safe_dump(multi_order_ok, sort_keys=False), encoding="utf-8"
    )
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )

    multi_order_swapped = copy.deepcopy(multi_order_ok)
    _mutate(
        multi_order_swapped,
        "pd_decode",
        lambda c: {
            **c,
            "kv_connector_extra_config": {
                "connectors": list(
                    reversed(c["kv_connector_extra_config"]["connectors"])
                )
            },
        },
    )
    rec_path.write_text(
        yaml.safe_dump(multi_order_swapped, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(
        ppu_recipe.ValidationError, match="incompatible KV transfer connector"
    ):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")

    # 5. Dotted --kv-transfer-config.* args (pure dotted, JSON+DecodeBench override, JSON+safe dotted) rejected
    for dotted_mode in ("full_dotted", "json_plus_decodebench", "json_plus_safe"):
        dotted_doc = copy.deepcopy(orig_recipe)
        args = dotted_doc["presets"]["pd_decode"]["args"]
        idx = args.index("--kv-transfer-config")
        direct = json.loads(args[idx + 1])
        if dotted_mode == "full_dotted":
            del args[idx : idx + 2]
            args.extend(
                [
                    "--kv-transfer-config.kv_connector",
                    direct["kv_connector"],
                    "--kv-transfer-config.kv_role",
                    direct["kv_role"],
                    "--kv-transfer-config.kv_connector_extra_config",
                    json.dumps(direct["kv_connector_extra_config"]),
                ]
            )
        elif dotted_mode == "json_plus_decodebench":
            args.extend(["--kv-transfer-config.kv_connector", "DecodeBenchConnector"])
        else:
            args.append(f"--kv-transfer-config.kv_role={direct['kv_role']}")
        rec_path.write_text(
            yaml.safe_dump(dotted_doc, sort_keys=False), encoding="utf-8"
        )
        with pytest.raises(ppu_recipe.ValidationError, match="dotted CLI flag"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(ppu_recipe.ValidationError, match="dotted CLI flag"):
            ppu_recipe.resolve_recipe(rec_path, preset="pd_decode")


def test_pr462_r3_dp_supervisor_child_device_slices_and_port_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-dp-slices.yaml"

    def _write_multiport(tp: int, pp: int, local_dp: int, extra: list[str]) -> None:
        doc = copy.deepcopy(orig_recipe)
        flags = doc["presets"]["decode_ep"]["args"]
        flags[flags.index("--data-parallel-size") + 1] = str(32 // (tp * pp))
        flags.extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                str(local_dp),
                "--tensor-parallel-size",
                str(tp),
                "--pipeline-parallel-size",
                str(pp),
                *extra,
            ]
        )
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    # Positive controls: implicit allocation, reordered IDs (space & '=' spellings), PP2, and port 65528..65535
    for label, tp, pp, n, extra in (
        ("implicit", 1, 1, 8, []),
        ("reordered_space", 2, 1, 4, ["--device-ids", "7,6,5,4,3,2,1,0"]),
        ("reordered_eq", 2, 1, 4, ["--device-ids=7,6,5,4,3,2,1,0"]),
        ("pp2_ok", 1, 2, 4, ["--device-ids", "0,1,2,3,4,5,6,7"]),
    ):
        _write_multiport(tp, pp, n, extra)
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
                "checked_combinations"
            ]
            == 12
        ), label

    _write_multiport(1, 1, 8, [])
    assert (
        ppu_recipe.resolve_recipe(rec_path, preset="decode_ep", port=65528)["ppu_count"]
        == 32
    )
    with pytest.raises(ppu_recipe.ValidationError, match="65536"):
        ppu_recipe.resolve_recipe(rec_path, preset="decode_ep", port=65529)

    # Counterexamples: DP8 with 4 IDs (space & '='), short TP2/PP2 slice, duplicate within child,
    # reuse across children, mixed int/UUID, and out-of-range relative index 8 on 8-card node
    for _bad_label, tp, pp, n, bad_extra in (
        ("dp8_4ids_space", 1, 1, 8, ["--device-ids", "0,1,2,3"]),
        ("dp8_4ids_eq", 1, 1, 8, ["--device-ids=0,1,2,3"]),
        ("short_tp2", 2, 1, 4, ["--device-ids", "0,1,2,3,4,5,6"]),
        ("short_pp2", 1, 2, 4, ["--device-ids", "0,1,2,3,4,5,6"]),
        ("dup_same_child", 2, 1, 4, ["--device-ids", "0,0,2,3,4,5,6,7"]),
        ("dup_across_children", 1, 1, 8, ["--device-ids", "0,1,2,3,4,5,6,0"]),
        ("mixed_int_uuid", 2, 1, 4, ["--device-ids", "0,GPU-example,2,3,4,5,6,7"]),
    ):
        _write_multiport(tp, pp, n, bad_extra)
        with pytest.raises(ppu_recipe.ValidationError, match="--device-ids|device"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(ppu_recipe.ValidationError, match="--device-ids|device"):
            ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")

    # Relative index 8: static catalog registration with unknown visible set passes,
    # whereas an explicit 8-card CUDA_VISIBLE_DEVICES rejects index 8 at resolution time.
    _write_multiport(2, 1, 4, ["--device-ids", "0,1,2,3,4,5,6,8"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    with pytest.raises(ppu_recipe.ValidationError, match="index 8 out of range"):
        ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # Implicit multi-port allocation (omitted --device-ids) on 4 visible cards fails closed when
    # local_dp * TP * PP == 8 (rank 4 would consume index 4), while 8 visible cards passes.
    _write_multiport(1, 1, 8, [])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    with pytest.raises(ppu_recipe.ValidationError, match="visible device"):
        ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    assert ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")["ppu_count"] == 32
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_pr462_r3_runner_device_quota_after_overrides_and_scoped_ambient_dp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    pol_rel = Path("tests/ppu/policy/models/glm-5.3.yaml")
    decode_pol_rel = Path("tests/ppu/policy/models/glm-5.3-decode.yaml")
    ds_rel = Path("tests/ppu/policy/datasets/gsm8k.yaml")

    orig_recipe = yaml.safe_load((ROOT / recipe_rel).read_text(encoding="utf-8"))
    for rel in (recipe_rel, pol_rel, decode_pol_rel, ds_rel):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    rec_path = tmp_path / recipe_rel
    pol_path = tmp_path / pol_rel

    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ppu_recipe_runner, "resolve_local_checkpoint_dir", lambda *_a, **_kw: None
    )
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k_sentinel"))

    class _StopLaunch(BaseException):
        pass

    seen_launches: list[dict[str, str | None]] = []

    def _capture_launch(argv, **opts):
        tp = (
            argv[argv.index("--tensor-parallel-size") + 1]
            if "--tensor-parallel-size" in argv
            else "1"
        )
        seen_launches.append(
            {
                "tp": tp,
                "visible": opts["env"].get("CUDA_VISIBLE_DEVICES"),
                "dp": opts["env"].get("VLLM_DP_SIZE"),
            }
        )
        raise _StopLaunch

    monkeypatch.setattr(ppu_recipe_runner.subprocess, "Popen", _capture_launch)

    # 1. Unmodified GLM-5.3 policy allocates 4 cards for prefill; overriding --preset decode
    #    or --variant fp8 raises effective TP to 8 and must fail closed (Popen=0) when allocated 4,
    #    while 4->4 and 8->8 remain runnable across both fast_sanity and model_sanity.
    for tier in ("fast_sanity", "model_sanity"):
        mat = {
            x["key"]: x["ppu_count"]
            for x in ppu_e2e_select.build_recipe_matrix("glm-5.3", tier)["include"]
        }
        assert mat == {"glm-5.3": 4}

        for allocated, preset_ov, variant_ov, expect_launch, expected_tp in (
            (4, None, None, True, "4"),
            (4, "decode", None, False, "8"),
            (4, None, "fp8", False, "8"),
            (8, "decode", None, True, "8"),
            (8, None, "fp8", True, "8"),
        ):
            cli_args = [
                "--recipe",
                str(rec_path),
                "--policy",
                str(pol_path),
                "--tier",
                tier,
                "--results-dir",
                str(tmp_path / f"res_{tier}_{allocated}_{preset_ov}_{variant_ov}"),
                "--layer-mode",
                "full",
                "--vllm-parser",
                "skip",
            ]
            if preset_ov is not None:
                cli_args.extend(["--preset", preset_ov])
            if variant_ov is not None:
                cli_args.extend(["--variant", variant_ov])

            visible_csv = ",".join(str(i) for i in range(allocated))
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_csv)
            monkeypatch.delenv("PPU_CI_DEVICE_COUNT", raising=False)
            seen_launches.clear()
            if expect_launch:
                with pytest.raises(_StopLaunch):
                    ppu_recipe_runner.main(cli_args)
                assert len(seen_launches) == 1
                assert seen_launches[0]["tp"] == expected_tp
                assert seen_launches[0]["visible"] == visible_csv
            else:
                with pytest.raises(
                    ppu_recipe.ValidationError, match="requires 8 devices"
                ):
                    ppu_recipe_runner.main(cli_args)
                assert seen_launches == []

                # Explicit --max-devices 8 cannot override a narrower 4-card job quota or visible set
                monkeypatch.setenv("PPU_CI_DEVICE_COUNT", "4")
                seen_launches.clear()
                with pytest.raises(
                    ppu_recipe.ValidationError, match="requires 8 devices"
                ):
                    ppu_recipe_runner.main([*cli_args, "--max-devices", "8"])
                assert seen_launches == []

                over_res = ppu_recipe.resolve_recipe(
                    rec_path,
                    policy_path=pol_path,
                    tier=tier,
                    preset=preset_ov,
                    variant=variant_ov,
                )
                seen_launches.clear()
                with pytest.raises(
                    ppu_recipe.ValidationError, match="requires 8 devices"
                ):
                    ppu_recipe_runner._launch_resolved_server(
                        over_res,
                        log_path=tmp_path / f"launch_over_{tier}.log",
                        max_devices=8,
                    )
                assert seen_launches == []

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # 2. Default M890 8-card limit rejects TP16 even when CUDA_VISIBLE_DEVICES is unset,
    #    while explicit max_devices=16 admits TP16 in both selector and runner.
    tp16_doc = copy.deepcopy(orig_recipe)
    tp16_doc["presets"]["prefill"]["topology"] = {
        "kind": "single_node",
        "nodes": 1,
        "devices_per_node": 16,
    }
    tp16_doc["presets"]["prefill"]["tp"] = 16
    rec_path.write_text(yaml.safe_dump(tp16_doc, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="requires 16 devices"):
        ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")
    assert (
        ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity", max_devices=16)[
            "include"
        ][0]["ppu_count"]
        == 16
    )

    seen_launches.clear()
    with pytest.raises(ppu_recipe.ValidationError, match="requires 16 devices"):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "fs_tp16_default8",
            layer_mode="full",
            parser_mode="skip",
        )
    assert seen_launches == []

    seen_launches.clear()
    with pytest.raises(_StopLaunch):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "fs_tp16_max16",
            layer_mode="full",
            parser_mode="skip",
            max_devices=16,
        )
    assert len(seen_launches) == 1 and seen_launches[0]["tp"] == "16"

    # 3. Ambient VLLM_DP_SIZE=2 does NOT falsely break static catalog validation or a selected
    #    preset that explicitly pins VLLM_DP_SIZE="1".
    env_doc = copy.deepcopy(orig_recipe)
    env_doc["presets"]["prefill"].setdefault("env", {})["VLLM_DP_SIZE"] = "1"
    rec_path.write_text(yaml.safe_dump(env_doc, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("VLLM_DP_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")

    assert (
        ppu_recipe.validate_paths([rec_path, pol_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    assert [
        (r["key"], r["ppu_count"])
        for r in ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")["include"]
    ] == [("glm-5.3", 4)]

    for runner_fn, rdir in (
        (
            lambda d: ppu_recipe_runner.run_fast_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=d,
                preset="prefill",
                layer_mode="full",
                parser_mode="skip",
            ),
            tmp_path / "fs_ambient_dp2",
        ),
        (
            lambda d: ppu_recipe_runner.run_model_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=d,
                preset="prefill",
                parser_mode="skip",
            ),
            tmp_path / "ms_ambient_dp2",
        ),
    ):
        seen_launches.clear()
        with pytest.raises(_StopLaunch):
            runner_fn(rdir)
        assert len(seen_launches) == 1
        assert seen_launches[0]["tp"] == "4" and seen_launches[0]["dp"] == "1"


def _sim_resolve_physical_device_ids(
    raw_csv: str,
    *,
    cvd: str | None,
    uuid_inventory: dict[str, int] | None = None,
) -> list[int]:
    """Mirror pinned EngineArgs._resolve_device_ids on a synthetic CPU inventory."""
    inv = uuid_inventory or {}
    ids = [
        int(tok) if tok.isdigit() else tok
        for tok in (part.strip() for part in raw_csv.split(","))
    ]
    if len(set(ids)) != len(ids):
        raise ValueError(f"--device-ids must not contain duplicates: {ids}")
    if all(isinstance(i, str) for i in ids):
        return [inv[str(i)] for i in ids]
    if any(isinstance(i, str) for i in ids):
        raise ValueError("--device-ids must not mix integer IDs and UUIDs")
    int_ids = [int(i) for i in ids]
    if cvd:
        cvd_ids = [
            int(x) if x.strip().isdigit() else inv[x.strip()]
            for x in cvd.split(",")
            if x.strip()
        ]
        for i in int_ids:
            if not 0 <= i < len(cvd_ids):
                raise ValueError(
                    f"--device-ids index {i} is out of range for CUDA_VISIBLE_DEVICES={cvd}"
                )
        return [cvd_ids[i] for i in int_ids]
    return int_ids


def test_pr462_r4_1_ordinary_tp4_device_ids_map_lower_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-tp4-map-len.yaml"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")

    for n_ids, expect_ok in ((4, True), (8, True), (3, False)):
        doc = copy.deepcopy(orig_recipe)
        slot = doc["presets"]["prefill"]
        slot.update(
            tp=4,
            topology={"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        )
        raw_ids = ",".join(str(i) for i in range(n_ids))
        slot["args"].extend(["--device-ids", raw_ids])
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        if expect_ok:
            assert (
                ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
                    "checked_combinations"
                ]
                == 12
            )
            res = ppu_recipe.resolve_recipe(rec_path, preset="prefill")
            assert res["ppu_count"] == 4
            phys = _sim_resolve_physical_device_ids(raw_ids, cvd="0,1,2,3,4,5,6,7")
            assert len(phys) >= 4 and phys[:4] == [0, 1, 2, 3]
        else:
            with pytest.raises(ppu_recipe.ValidationError, match="--device-ids length"):
                ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
            with pytest.raises(ppu_recipe.ValidationError, match="--device-ids length"):
                ppu_recipe.resolve_recipe(rec_path, preset="prefill")

    # Ordinary mode continues to check full-list duplicates, mixed int/UUID, and visible bounds
    for bad_ids in (
        "0,1,2,2",
        "0,1,2,3,4,5,6,0",
        "0,1,2,GPU-00000000-0000-0000-0000-000000000003",
        "0,1,2,8",
    ):
        bad_doc = copy.deepcopy(orig_recipe)
        bad_doc["presets"]["prefill"].update(
            tp=4,
            topology={"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        )
        bad_doc["presets"]["prefill"]["args"].extend(["--device-ids", bad_ids])
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match="--device-ids"):
            ppu_recipe.resolve_recipe(rec_path, preset="prefill")


def test_pr462_r4_2_device_ids_visible_indices_vs_declared_job_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    pol_rel = Path("tests/ppu/policy/models/glm-5.3.yaml")
    ds_rel = Path("tests/ppu/policy/datasets/gsm8k.yaml")

    orig_recipe = yaml.safe_load((ROOT / recipe_rel).read_text(encoding="utf-8"))
    for rel in (recipe_rel, pol_rel, ds_rel):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    rec_path = tmp_path / recipe_rel
    pol_path = tmp_path / pol_rel

    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ppu_recipe_runner, "resolve_local_checkpoint_dir", lambda *_a, **_kw: None
    )
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k_sentinel"))

    class _StopLaunch(BaseException):
        pass

    popen_count = 0

    def _intercept_popen(*_a, **_kw):
        nonlocal popen_count
        popen_count += 1
        raise _StopLaunch

    monkeypatch.setattr(ppu_recipe_runner.subprocess, "Popen", _intercept_popen)

    # 1. TP4, devices_per_node=4 with --device-ids 4,5,6,7:
    #    - static catalog passes regardless of ambient CUDA_VISIBLE_DEVICES
    #    - 8 visible cards (0..7) resolves ppu_count=4 -> physical [4,5,6,7], runners launch
    #    - 4 visible cards (0..3) rejects before Popen across resolve_recipe and Fast/Model runners
    upper_doc = copy.deepcopy(orig_recipe)
    upper_doc["presets"]["prefill"].update(
        tp=4,
        topology={"kind": "single_node", "nodes": 1, "devices_per_node": 4},
    )
    upper_doc["presets"]["prefill"]["args"].extend(["--device-ids", "4,5,6,7"])
    rec_path.write_text(yaml.safe_dump(upper_doc, sort_keys=False), encoding="utf-8")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 4
    assert _sim_resolve_physical_device_ids("4,5,6,7", cvd="0,1,2,3,4,5,6,7") == [
        4,
        5,
        6,
        7,
    ]
    popen_count = 0
    with pytest.raises(_StopLaunch):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "fs_upper_8vis",
            preset="prefill",
            layer_mode="full",
            parser_mode="skip",
        )
    assert popen_count == 1

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
            "checked_combinations"
        ]
        == 12
    )
    with pytest.raises(ppu_recipe.ValidationError, match="index 4 out of range"):
        ppu_recipe.resolve_recipe(rec_path, preset="prefill")
    for fn, rdir in (
        (
            lambda d: ppu_recipe_runner.run_fast_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=d,
                preset="prefill",
                layer_mode="full",
                parser_mode="skip",
            ),
            tmp_path / "fs_upper_4vis",
        ),
        (
            lambda d: ppu_recipe_runner.run_model_sanity(
                recipe_path=rec_path,
                policy_path=pol_path,
                results_dir=d,
                preset="prefill",
                parser_mode="skip",
            ),
            tmp_path / "ms_upper_4vis",
        ),
    ):
        popen_count = 0
        with pytest.raises(ppu_recipe.ValidationError, match="index 4 out of range"):
            fn(rdir)
        assert popen_count == 0

    # 2. Opposite positive control: CUDA_VISIBLE_DEVICES="4,5,6,7" with --device-ids 0,1,2,3 -> physical [4,5,6,7]
    low_doc = copy.deepcopy(orig_recipe)
    low_doc["presets"]["prefill"].update(
        tp=4,
        topology={"kind": "single_node", "nodes": 1, "devices_per_node": 4},
    )
    low_doc["presets"]["prefill"]["args"].extend(["--device-ids", "0,1,2,3"])
    rec_path.write_text(yaml.safe_dump(low_doc, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 4
    assert _sim_resolve_physical_device_ids("0,1,2,3", cvd="4,5,6,7") == [4, 5, 6, 7]
    popen_count = 0
    with pytest.raises(_StopLaunch):
        ppu_recipe_runner.run_fast_sanity(
            recipe_path=rec_path,
            policy_path=pol_path,
            results_dir=tmp_path / "fs_low_on_4567",
            preset="prefill",
            layer_mode="full",
            parser_mode="skip",
        )
    assert popen_count == 1


def test_pr462_r4_3_supervisor_per_child_device_id_types_and_unused_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-sup-slice-types.yaml"
    inventory = {f"GPU-00000000-0000-0000-0000-{i:012d}": i for i in range(8)}
    uuids = list(inventory)

    def _write_sup_dp4_tp2(id_tokens: list[str]) -> str:
        doc = copy.deepcopy(orig_recipe)
        flags = doc["presets"]["decode_ep"]["args"]
        flags[flags.index("--data-parallel-size") + 1] = "16"
        raw = ",".join(id_tokens)
        flags.extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size-local",
                "4",
                "--tensor-parallel-size",
                "2",
                "--device-ids",
                raw,
            ]
        )
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        return raw

    for label, ok_tokens in (
        ("numeric", [str(i) for i in range(8)]),
        ("uuids", uuids),
        ("mixed_across", ["0", "1", *uuids[2:4], "4", "5", *uuids[6:8]]),
        ("unused_uuid_tail", [*(str(i) for i in range(8)), uuids[0]]),
    ):
        raw = _write_sup_dp4_tp2(ok_tokens)
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
                "checked_combinations"
            ]
            == 12
        ), label
        child_phys = [
            _sim_resolve_physical_device_ids(
                ",".join(ok_tokens[r * 2 : (r + 1) * 2]),
                cvd="0,1,2,3,4,5,6,7",
                uuid_inventory=inventory,
            )
            for r in range(4)
        ]
        assert child_phys == [[0, 1], [2, 3], [4, 5], [6, 7]], (label, raw)

    for _bad_label, bad_tokens in (
        ("mixed_within_child0", ["0", uuids[1], "2", "3", "4", "5", "6", "7"]),
        ("short_slice", ["0", "1", "2", "3", "4", "5", "6"]),
        ("dup_in_slice", ["0", "0", "2", "3", "4", "5", "6", "7"]),
        ("reuse_across_children_int", ["0", "1", "2", "3", "0", "5", "6", "7"]),
        (
            "reuse_across_children_uuid",
            [
                uuids[0],
                uuids[1],
                uuids[2],
                uuids[3],
                uuids[0],
                uuids[5],
                uuids[6],
                uuids[7],
            ],
        ),
    ):
        _write_sup_dp4_tp2(bad_tokens)
        with pytest.raises(ppu_recipe.ValidationError, match="--device-ids|device"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(ppu_recipe.ValidationError, match="--device-ids|device"):
            ppu_recipe.resolve_recipe(rec_path, preset="decode_ep")


def test_pr462_r4_4_hisparse_host_pool_gib_numeric_and_string_float(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-hisparse-pool.yaml"

    def _build_hisparse_doc(pool_val, *, include_key: bool = True) -> dict:
        doc = copy.deepcopy(orig_recipe)
        for slot in ("pd_prefill", "pd_decode"):
            args = doc["presets"][slot]["args"]
            args.extend(["--attention-config", '{"hisparse_config":{}}'])
            idx = args.index("--kv-transfer-config") + 1
            moon = json.loads(args[idx])
            hs_extra = {"host_pool_gib": pool_val} if include_key else {}
            args[idx] = json.dumps(
                {
                    "kv_connector": "MultiConnector",
                    "kv_role": moon["kv_role"],
                    "kv_connector_extra_config": {
                        "connectors": [
                            moon,
                            {
                                "kv_connector": "HiSparseConnector",
                                "kv_role": "kv_both",
                                "kv_connector_extra_config": hs_extra,
                            },
                        ]
                    },
                },
                separators=(",", ":"),
            )
        return doc

    for valid_val, expected_gib in ((4, 4.0), ("4", 4.0), ("4.5", 4.5)):
        ok_doc = _build_hisparse_doc(valid_val)
        rec_path.write_text(yaml.safe_dump(ok_doc, sort_keys=False), encoding="utf-8")
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
                "checked_combinations"
            ]
            == 12
        )
        assert float(valid_val) == expected_gib

    for bad_doc in (
        _build_hisparse_doc(None, include_key=False),
        _build_hisparse_doc(None),
        _build_hisparse_doc(0),
        _build_hisparse_doc("0"),
        _build_hisparse_doc(-1),
        _build_hisparse_doc("-1"),
        _build_hisparse_doc("invalid"),
        _build_hisparse_doc(True),
        _build_hisparse_doc("nan"),
    ):
        rec_path.write_text(yaml.safe_dump(bad_doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(ppu_recipe.ValidationError, match="host_pool_gib"):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")


def test_pr462_r4_5_hisparse_root_direct_child_depth_vs_nested_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-hisparse-depth.yaml"

    def _wrap(child: dict, role: str | None = None) -> dict:
        return {
            "kv_connector": "MultiConnector",
            "kv_role": role or child["kv_role"],
            "kv_connector_extra_config": {"connectors": [child]},
        }

    # 1. Direct child Multi[Mooncake, HiSparse(4)] with --attention-config hisparse_config passes
    direct_doc = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        args = direct_doc["presets"][slot]["args"]
        args.extend(["--attention-config", '{"hisparse_config":{}}'])
        idx = args.index("--kv-transfer-config") + 1
        moon = json.loads(args[idx])
        parent = _wrap(moon)
        parent["kv_connector_extra_config"]["connectors"].append(
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"host_pool_gib": 4},
            }
        )
        args[idx] = json.dumps(parent, separators=(",", ":"))
    rec_path.write_text(yaml.safe_dump(direct_doc, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
            "checked_combinations"
        ]
        == 12
    )

    # 2. Nested Multi[Mooncake, Multi[HiSparse(4)]] fails because root hisparse_host_pool_gib reads None
    nested_hs_doc = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        args = nested_hs_doc["presets"][slot]["args"]
        args.extend(["--attention-config", '{"hisparse_config":{}}'])
        idx = args.index("--kv-transfer-config") + 1
        moon = json.loads(args[idx])
        parent = _wrap(moon)
        parent["kv_connector_extra_config"]["connectors"].append(
            _wrap(
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 4},
                }
            )
        )
        args[idx] = json.dumps(parent, separators=(",", ":"))
    rec_path.write_text(
        yaml.safe_dump(nested_hs_doc, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ppu_recipe.ValidationError, match="HiSparseConnector"):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
    with pytest.raises(ppu_recipe.ValidationError, match="HiSparseConnector"):
        ppu_recipe.resolve_recipe(rec_path, preset="pd_decode")

    # 3. --attention-config hisparse_config without HiSparseConnector also fails closed
    missing_hs_doc = copy.deepcopy(orig_recipe)
    for slot in ("pd_prefill", "pd_decode"):
        missing_hs_doc["presets"][slot]["args"].extend(
            ["--attention-config", '{"hisparse_config":{}}']
        )
    rec_path.write_text(
        yaml.safe_dump(missing_hs_doc, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ppu_recipe.ValidationError, match="hisparse_config|HiSparse"):
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")


def test_pr462_r4_6_multiport_slice_width_vs_pcp_worker_local_world_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ppu_recipe, "_build_vllm_serve_parser", _sample_vllm_parser)
    orig_recipe = yaml.safe_load(
        (RECIPES_DIR / "zai-org" / "GLM-5.3.yaml").read_text(encoding="utf-8")
    )
    rec_path = tmp_path / "GLM-5.3-multiport-pcp.yaml"

    def _write_sn_multiport(tp: int, pcp: int, extra: list[str] | None = None) -> None:
        doc = copy.deepcopy(orig_recipe)
        slot = doc["presets"]["prefill"]
        slot.update(
            tp=tp,
            topology={"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        )
        slot["args"].extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size",
                "4",
                "--data-parallel-size-local",
                "4",
                "--prefill-context-parallel-size",
                str(pcp),
                *(extra or []),
            ]
        )
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    # TP2 x PCP1: child slice width 2 == child local_world_size 2 -> passes
    _write_sn_multiport(2, 1)
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
            "checked_combinations"
        ]
        == 12
    )
    assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 8

    # TP1 x PCP2 (both implicit and explicit 8-device parent list): child slice width 1 < worker local_world_size 2 -> fails
    for extra_ids in ([], ["--device-ids", "0,1,2,3,4,5,6,7"]):
        _write_sn_multiport(1, 2, extra_ids)
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="prefill_context_parallel_size|local_world_size",
        ):
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")
        with pytest.raises(
            ppu_recipe.ValidationError,
            match="prefill_context_parallel_size|local_world_size",
        ):
            ppu_recipe.resolve_recipe(rec_path, preset="prefill")

    # Ordinary (non-multi-port) single-node TP4 x PCP2 on 8 cards remains valid
    ord_pcp_doc = copy.deepcopy(orig_recipe)
    ord_pcp_doc["presets"]["prefill"].update(
        tp=4,
        topology={"kind": "single_node", "nodes": 1, "devices_per_node": 8},
    )
    ord_pcp_doc["presets"]["prefill"]["args"].extend(
        ["--prefill-context-parallel-size", "2"]
    )
    rec_path.write_text(yaml.safe_dump(ord_pcp_doc, sort_keys=False), encoding="utf-8")
    assert (
        ppu_recipe.validate_paths([rec_path], vllm_parser_mode="required")[
            "checked_combinations"
        ]
        == 12
    )
    assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 8


def test_pr462_r4_uuid_visible_devices_cross_child_and_worker_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 review catch: canonicalize int ordinals and UUIDs against UUID CUDA_VISIBLE_DEVICES."""
    import ppu_e2e_select
    import ppu_recipe_runner

    real_root = ppu_recipe.REPO_ROOT
    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_recipe_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ppu_recipe, "_build_vllm_serve_parser", lambda: _sample_vllm_parser()
    )

    rec_rel = Path("tests/ppu/recipes/zai-org/GLM-5.3.yaml")
    pol_rel = Path("tests/ppu/policy/models/glm-5.3.yaml")
    ds_rel = Path("tests/ppu/policy/datasets/gsm8k.yaml")
    for rel in (rec_rel, pol_rel, ds_rel):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((real_root / rel).read_text(encoding="utf-8"), encoding="utf-8")
    rec_path = tmp_path / rec_rel
    pol_path = tmp_path / pol_rel
    orig_recipe = yaml.safe_load(rec_path.read_text(encoding="utf-8"))
    uuids = [f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(8)]

    # 1. Multi-port supervisor under UUID CUDA_VISIBLE_DEVICES=U0..U7:
    #    0,1,U2,U3,4,5,U6,U7 -> distinct slots 0..7 (passes)
    #    0,1,U0,U3,4,5,U6,U7 -> child 0 slot 0 collides with child 1 U0 (rejected)
    #    0,1,U2,GPU-missing,4,5,U6,U7 -> child 1 UUID not in visible set (rejected)
    def _write_multiport_ids(tokens: list[str], *, use_equals: bool = False) -> None:
        doc = copy.deepcopy(orig_recipe)
        slot = doc["presets"]["prefill"]
        slot.update(
            tp=2,
            topology={"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        )
        raw = ",".join(tokens)
        id_arg = [f"--device-ids={raw}"] if use_equals else ["--device-ids", raw]
        slot["args"].extend(
            [
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-size",
                "4",
                "--data-parallel-size-local",
                "4",
                *id_arg,
            ]
        )
        rec_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(uuids))
    for eq in (False, True):
        _write_multiport_ids(
            ["0", "1", uuids[2], uuids[3], "4", "5", uuids[6], uuids[7]], use_equals=eq
        )
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )
        assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 8

        _write_multiport_ids(
            ["0", "1", uuids[0], uuids[3], "4", "5", uuids[6], uuids[7]], use_equals=eq
        )
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )
        with pytest.raises(ppu_recipe.ValidationError, match="reuses device"):
            ppu_recipe.resolve_recipe(rec_path, preset="prefill")

        _write_multiport_ids(
            ["0", "1", uuids[2], "GPU-not-visible", "4", "5", uuids[6], uuids[7]],
            use_equals=eq,
        )
        with pytest.raises(ppu_recipe.ValidationError, match="not visible"):
            ppu_recipe.resolve_recipe(rec_path, preset="prefill")

    # 2. Ordinary TP4 with --device-ids U4..U7 under UUID CUDA_VISIBLE_DEVICES:
    #    - static catalog passes (12)
    #    - visible=U4,U5,U6,U7 -> resolve=4, selector includes, Fast/Model reach Popen
    #    - visible=U4,U5,U6,U3 -> U7 invisible -> resolve fails, default scan skips,
    #      named select fails, Fast/Model fail closed before Popen (Popen == 0)
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path))
    monkeypatch.setenv("PPU_CI_DEVICE_COUNT", "4")
    for eq in (False, True):
        ord_doc = copy.deepcopy(orig_recipe)
        slot = ord_doc["presets"]["prefill"]
        slot.update(
            tp=4,
            topology={"kind": "single_node", "nodes": 1, "devices_per_node": 4},
        )
        raw_u47 = ",".join(uuids[4:8])
        slot["args"].extend(
            [f"--device-ids={raw_u47}"] if eq else ["--device-ids", raw_u47]
        )
        rec_path.write_text(yaml.safe_dump(ord_doc, sort_keys=False), encoding="utf-8")

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(uuids[4:8]))
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )
        assert ppu_recipe.resolve_recipe(rec_path, preset="prefill")["ppu_count"] == 4
        assert (
            len(ppu_e2e_select.build_recipe_matrix("", "fast_sanity")["include"]) == 1
        )

        monkeypatch.setenv(
            "CUDA_VISIBLE_DEVICES", ",".join([uuids[4], uuids[5], uuids[6], uuids[3]])
        )
        assert (
            ppu_recipe.validate_paths([rec_path], vllm_parser_mode="skip")[
                "checked_combinations"
            ]
            == 12
        )
        with pytest.raises(ppu_recipe.ValidationError, match="not visible"):
            ppu_recipe.resolve_recipe(rec_path, preset="prefill")
        with pytest.raises(ppu_recipe.ValidationError, match="not visible"):
            ppu_e2e_select.build_recipe_matrix("", "fast_sanity")
        with pytest.raises(ppu_recipe.ValidationError, match="not visible"):
            ppu_e2e_select.build_recipe_matrix("glm-5.3", "fast_sanity")

        popen_calls = 0

        def _never_popen(*_a: object, **_kw: object) -> object:
            nonlocal popen_calls
            popen_calls += 1
            raise AssertionError("Popen should not be reached")

        monkeypatch.setattr(ppu_recipe_runner.subprocess, "Popen", _never_popen)
        for tier in ("fast_sanity", "model_sanity"):
            with pytest.raises(ppu_recipe.ValidationError, match="not visible"):
                ppu_recipe_runner.main(
                    [
                        "--recipe",
                        str(rec_path),
                        "--policy",
                        str(pol_path),
                        "--tier",
                        tier,
                        "--results-dir",
                        str(tmp_path / f"res_{tier}_{int(eq)}"),
                        "--layer-mode",
                        "full",
                        "--vllm-parser",
                        "skip",
                    ]
                )
        assert popen_calls == 0


def test_all_model_sanity_policies_match_committed_890p_goldens() -> None:
    from tests.e2e.models import _accuracy_gate as accuracy_gate

    matrix = ppu_e2e_select.build_recipe_matrix("", "model_sanity")["include"]
    assert len(matrix) == 13
    for item in matrix:
        policy_path = ROOT / item["policy_path"]
        recipe_path = ROOT / item["recipe_path"]
        pol_doc = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        resolved = ppu_recipe.resolve_recipe(
            recipe_path, policy_path=policy_path, tier="model_sanity"
        )
        stages = {st["kind"]: st for st in pol_doc["tiers"]["model_sanity"]["stages"]}
        golden_file = (
            ROOT
            / "tests"
            / "e2e"
            / "models"
            / "_golden"
            / accuracy_gate.golden_filename(resolved["golden_model_key"], "890p")
        )
        assert golden_file.is_file(), (
            f"Missing 890p golden for {item['key']}: {golden_file}"
        )
        golden = accuracy_gate.read_golden(golden_file)
        assert accuracy_gate.check_golden_identity(
            golden, chip="890p", checkpoint_tail=resolved["hf_model_id"]
        ) == (True, None)
        assert accuracy_gate.check_generation_config(
            golden, stages["evalscope"]["generation"]
        ) == (True, None)


def test_long_context_presets_reject_noop_and_accept_real_override(
    tmp_path: Path,
) -> None:
    kimi_doc = yaml.safe_load(
        (RECIPES_DIR / "moonshotai" / "Kimi-K2.6.yaml").read_text(encoding="utf-8")
    )
    for slot_name in ("eval_longctx", "prefill_long"):
        for equivalent_args in (
            [],
            ["--max-model-len", "16384"],
            ["--max-model-len", "16K"],
            ["--max-model-len=16K"],
            ["--max-model-len", "16.384k"],
            ["--cpu-distributed-timeout-seconds=3600"],
            ["--cpu-distributed-timeout-seconds=03600"],
            ["--gpu-memory-utilization", "0.90"],
        ):
            noop_doc = copy.deepcopy(kimi_doc)
            noop_doc["presets"] = {
                slot_name: {"hardware": "zhenwu_m890", "args": equivalent_args}
            }
            with pytest.raises(
                ppu_recipe.ValidationError,
                match=rf"presets\.{slot_name}: no-op long-context preset.*variant baseline",
            ):
                ppu_recipe.validate_serving_recipe_structure(
                    noop_doc, context=f"noop_{slot_name}"
                )
            noop_path = tmp_path / f"noop_{slot_name}.yaml"
            noop_path.write_text(
                yaml.safe_dump(noop_doc, sort_keys=False), encoding="utf-8"
            )
            with pytest.raises(
                ppu_recipe.ValidationError,
                match=rf"presets\.{slot_name}: no-op long-context preset.*variant baseline",
            ):
                ppu_recipe.validate_paths([noop_path], vllm_parser_mode="skip")

    m31_doc = yaml.safe_load(
        (RECIPES_DIR / "MiniMaxAI" / "MiniMax-M3.1-Flash.yaml").read_text(
            encoding="utf-8"
        )
    )
    noop_prefill_long = copy.deepcopy(m31_doc)
    noop_prefill_long["presets"]["prefill_long"] = {
        "hardware": "zhenwu_m890",
        "args": [],
    }
    noop_prefill_long_path = tmp_path / "noop_prefill_long.yaml"
    noop_prefill_long_path.write_text(
        yaml.safe_dump(noop_prefill_long, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"presets\.prefill_long: no-op long-context preset",
    ):
        ppu_recipe.validate_paths([noop_prefill_long_path], vllm_parser_mode="skip")

    dsv4_pro_doc = yaml.safe_load(
        (RECIPES_DIR / "deepseek-ai" / "DeepSeek-V4-Pro.yaml").read_text(
            encoding="utf-8"
        )
    )
    same_as_prefill = copy.deepcopy(dsv4_pro_doc)
    same_as_prefill["presets"]["prefill"]["args"] = ["--max-num-seqs", "128"]
    same_as_prefill["presets"]["prefill_long"] = {
        "hardware": "zhenwu_m890",
        "select": {"features": {"spec_decoding": False}},
        "args": ["--max-num-seqs", "128"],
    }
    same_as_prefill_path = tmp_path / "same_as_prefill.yaml"
    same_as_prefill_path.write_text(
        yaml.safe_dump(same_as_prefill, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"presets\.prefill_long: no-op long-context preset.*preset 'prefill'",
    ):
        ppu_recipe.validate_paths([same_as_prefill_path], vllm_parser_mode="skip")

    auto_alias = copy.deepcopy(dsv4_pro_doc)
    auto_alias["presets"]["eval_longctx"] = {
        "hardware": "zhenwu_m890",
        "args": ["--max-model-len", "-1"],
    }
    auto_alias_path = tmp_path / "auto_alias.yaml"
    auto_alias_path.write_text(
        yaml.safe_dump(auto_alias, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"presets\.eval_longctx: no-op long-context preset.*variant baseline",
    ):
        ppu_recipe.validate_paths([auto_alias_path], vllm_parser_mode="skip")

    for valid_args in (
        ["--max-model-len", "131072"],
        ["--max-model-len=131072"],
        ["--max-model-len", "128K"],
        ["--max-model-len=128K"],
    ):
        real_eval = copy.deepcopy(kimi_doc)
        real_eval["presets"] = {
            "eval_longctx": {
                "hardware": "zhenwu_m890",
                "args": valid_args,
            }
        }
        ppu_recipe.validate_serving_recipe_structure(real_eval, context="real_eval")
        real_eval_path = tmp_path / "real_eval.yaml"
        real_eval_path.write_text(
            yaml.safe_dump(real_eval, sort_keys=False), encoding="utf-8"
        )
        report = ppu_recipe.validate_paths([real_eval_path], vllm_parser_mode="skip")
        assert report["checked_combinations"] == 3


def test_diff_reports_historical_base_noop_long_context_deletions(
    tmp_path: Path,
) -> None:
    kimi_doc = yaml.safe_load(
        (RECIPES_DIR / "moonshotai" / "Kimi-K2.6.yaml").read_text(encoding="utf-8")
    )
    base_doc = copy.deepcopy(kimi_doc)
    base_doc["presets"] = {"eval_longctx": {"hardware": "zhenwu_m890", "args": []}}

    base_root = tmp_path / "base"
    head_root = tmp_path / "head"
    rel_recipe = Path("tests/ppu/recipes/moonshotai/Kimi-K2.6.yaml")
    for root_dir, doc in ((base_root, base_doc), (head_root, kimi_doc)):
        target = root_dir / rel_recipe
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    diff_md = ppu_recipe.render_resolved_diff_markdown(
        base_root=base_root, head_root=head_root
    )
    assert "invalid" not in diff_md
    assert "Kimi-K2.6.yaml (default, zhenwu_m890, eval_longctx)" in diff_md
    assert "`catalog` -> `—`" in diff_md
    assert "Kimi-K2.6.yaml (default, zhenwu_m890, baseline)" not in diff_md


@pytest.mark.parametrize("bad_value", ["yes", 1, None, []])
def test_fast_sanity_pr_default_requires_strict_bool(bad_value: object) -> None:
    policy = yaml.safe_load((POLICY_DIR / "models" / "glm-5.3.yaml").read_text())
    policy["tiers"]["fast_sanity"]["pr_default"] = bad_value
    with pytest.raises(
        ppu_recipe.ValidationError,
        match=r"tiers\.fast_sanity\.pr_default must be boolean",
    ):
        ppu_recipe.validate_policy_structure(policy, context="bad_pr_default")


def test_render_matrix_marks_pr_core_and_on_change_policies() -> None:
    rendered = ppu_recipe.render_ci_matrix_markdown()
    assert "(PR core)" in rendered
    assert "(PR on-change)" in rendered
    assert "**PR core** is the default `fast_sanity` selection" in rendered
    assert "**PR on-change** (`pr_default: false`)" in rendered
    assert ppu_recipe.render_ci_matrix_markdown() == (
        ROOT / "tests" / "ppu" / "README.md"
    ).read_text(encoding="utf-8")


def test_ci_coverage_summary_deduplicates_hard_gates() -> None:
    catalog = {
        ("a.yaml", "default", "zhenwu_m890", None): {
            "fast_sanity",
            "PR core",
            "model_sanity",
            "nightly_golden",
        },
        ("a.yaml", "default", "zhenwu_m890", "decode"): {"fast_sanity", "PR on-change"},
        ("a.yaml", "default", "zhenwu_m890", "prefill"): {
            "fast_sanity",
            "PR on-change",
            "model_sanity",
            "nightly_golden",
        },
        ("b.yaml", "default", "zhenwu_m890", None): {"model_sanity"},
        ("c.yaml", "default", "zhenwu_810e", None): set(),
    }

    assert ppu_recipe._render_ci_coverage_summary(catalog)[2:] == [
        "| Zhenwu 810E | 1 | 0 | 0 | 0 | 0 (0.0%) | 1 |",
        "| Zhenwu M890 | 4 | 1 | 2 | 2 | 2 (50.0%) | 0 |",
        "| Total | 5 | 1 | 2 | 2 | 2 (40.0%) | 1 |",
        "",
        "For Zhenwu M890, **1 PR core + 2 Nightly with golden − 1 in both = 2 hard-gated** out of 4 (50.0%).",
        "The 2 PR on-change combinations include **1 with a hard gate** (1 via Nightly) and **1 with conditional PR coverage only**.",
    ]


def test_model_sanity_coverage_requires_committed_accuracy_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e.models import _accuracy_gate as accuracy

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    policy = {
        "accuracy_gate": {"method": "golden_band"},
        "tiers": {"model_sanity": {"stages": [{"kind": "evalscope"}]}},
    }
    resolved = {"golden_model_key": "sample", "hardware": "zhenwu_m890"}
    assert not ppu_recipe.model_sanity_has_accuracy_golden(policy, resolved)

    golden_dir = tmp_path / "tests" / "e2e" / "models" / "_golden"
    golden_dir.mkdir(parents=True)
    (golden_dir / accuracy.pending_golden_filename("sample", "890p")).touch()
    assert not ppu_recipe.model_sanity_has_accuracy_golden(policy, resolved)

    (golden_dir / accuracy.golden_filename("sample", "890p")).touch()
    assert ppu_recipe.model_sanity_has_accuracy_golden(policy, resolved)
    assert not ppu_recipe.model_sanity_has_accuracy_golden(
        policy, {**resolved, "hardware": "zhenwu_810e"}
    )
    policy["tiers"]["model_sanity"]["stages"] = [{"kind": "sanity"}]
    assert not ppu_recipe.model_sanity_has_accuracy_golden(policy, resolved)


@pytest.mark.parametrize("policy_slug", ["minimax-m3", "minimax-m3-810e"])
@pytest.mark.parametrize("sigterm_phase", ["launch_return", "readiness", "cleanup"])
def test_runner_sigterm_stops_start_new_session_server_process_group(
    tmp_path: Path, policy_slug: str, sigterm_phase: str
) -> None:
    """First SIGTERM during launch return, readiness, or cleanup must kill and reap detached servers."""
    pids_file = tmp_path / "server_pids.json"
    ready_file = tmp_path / "server_pids.ready"
    cleanup_file = tmp_path / "server_pids.cleanup"
    results_dir = tmp_path / "results"
    gsm8k_dir = tmp_path / "gsm8k"
    gsm8k_dir.mkdir()
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            """
            import json
            import os
            import signal
            import subprocess
            import sys
            import time
            from pathlib import Path
            from unittest.mock import patch

            sys.path.insert(0, str(Path(sys.argv[1]) / "scripts" / "ci"))
            sys.path.insert(0, sys.argv[1])
            import ppu_recipe_runner as runner

            pids_file = Path(sys.argv[2])
            results_dir = Path(sys.argv[3])
            mode, sigterm_phase, policy_slug = sys.argv[4:7]
            recipe = Path(sys.argv[1]) / "tests/ppu/recipes/MiniMaxAI/MiniMax-M3.yaml"
            policy = Path(sys.argv[1]) / "tests/ppu/policy/models" / (policy_slug + ".yaml")
            ready_file = pids_file.with_suffix(".ready")
            cleanup_file = pids_file.with_suffix(".cleanup")
            server_proc = None
            previous_sigterm = signal.getsignal(signal.SIGTERM)

            # Launch a real start_new_session=True leader + worker that ignores SIGTERM
            # so cleanup must reach os.killpg(pgid, SIGKILL) well within timeout grace.
            server_code = (
                "import json, os, signal, subprocess, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print(os.getpid(), flush=True); time.sleep(60)'], stdout=subprocess.PIPE, text=True); "
                "assert int(child.stdout.readline()) == child.pid; "
                "open(sys.argv[1], 'w').write(json.dumps({'leader': os.getpid(), 'child': child.pid})); "
                "time.sleep(60)"
            )

            def fake_launch(resolved, **_kwargs):
                global server_proc
                expected_hardware = "zhenwu_810e" if policy_slug.endswith("810e") else "zhenwu_m890"
                assert resolved["hardware"] == expected_hardware
                server_proc = subprocess.Popen(
                    [sys.executable, "-c", server_code, str(pids_file)],
                    start_new_session=True,
                )
                if sigterm_phase == "launch_return":
                    deadline = time.monotonic() + 10
                    while not pids_file.exists() and time.monotonic() < deadline:
                        time.sleep(0.05)
                    assert pids_file.exists(), "server did not start"
                    ready_file.write_text("launch_return")
                    os.kill(os.getpid(), signal.SIGTERM)
                return server_proc

            def fake_wait(*_args, **_kwargs):
                deadline = time.monotonic() + 10
                while not pids_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert pids_file.exists(), "server did not start"
                ready_file.write_text("ready")
                if sigterm_phase == "readiness":
                    time.sleep(60)
                elif mode == "model_sanity":
                    raise RuntimeError("synthetic readiness failure")
                # Fast sanity takes its successful return into the same finally.
                return 0.1

            real_stop = runner._stop_server

            def observe_stop(proc, *, grace_s=30.0, **kwargs):
                real_wait = proc.wait

                def observe_wait(*args, **kw):
                    if not cleanup_file.exists():
                        cleanup_file.write_text(str(grace_s))
                    return real_wait(*args, **kw)

                # Observe the real cleanup wait, never replace or shorten it.
                with patch.object(proc, "wait", side_effect=observe_wait):
                    return real_stop(proc, grace_s=grace_s, **kwargs)

            os.environ["GSM8K_DATASET_PATH"] = str(Path(sys.argv[3]).parent / "gsm8k")
            try:
                with (
                    patch.object(runner, "_launch_resolved_server", side_effect=fake_launch),
                    patch.object(runner, "_wait_server_ready", side_effect=fake_wait),
                    patch.object(runner, "_stop_server", side_effect=observe_stop),
                    patch.object(runner, "_send_chat_probe", return_value={"status": "pass", "elapsed_s": 0.1}),
                ):
                    if mode == "model_sanity":
                        runner.run_model_sanity(
                            recipe_path=recipe,
                            policy_path=policy,
                            results_dir=results_dir,
                            parser_mode="skip",
                        )
                    else:
                        runner.run_fast_sanity(
                            recipe_path=recipe,
                            policy_path=policy,
                            results_dir=results_dir,
                            parser_mode="skip",
                            layer_mode="full",
                        )
            except SystemExit as exc:
                assert exc.code == 143
                assert signal.getsignal(signal.SIGTERM) is previous_sigterm
                assert server_proc.returncode == -signal.SIGKILL, "leader not reaped"
                raise
            """
        ),
        encoding="utf-8",
    )

    for mode in ("model_sanity", "fast_sanity"):
        for marker in (pids_file, ready_file, cleanup_file):
            marker.unlink(missing_ok=True)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(driver),
                str(ROOT),
                str(pids_file),
                str(results_dir),
                mode,
                sigterm_phase,
                policy_slug,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        pids: dict[str, int] | None = None
        try:
            deadline = time.monotonic() + 15
            marker = cleanup_file if sigterm_phase == "cleanup" else ready_file
            while not marker.exists() and time.monotonic() < deadline:
                assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
                time.sleep(0.05)
            assert marker.exists(), f"{mode}: {sigterm_phase} did not start"
            pids = json.loads(pids_file.read_text(encoding="utf-8"))
            if sigterm_phase == "cleanup":
                assert float(cleanup_file.read_text()) == 30.0
                # Let the observed wait enter its blocking call before the FIRST SIGTERM.
                time.sleep(0.2)
            t0 = time.monotonic()
            if sigterm_phase != "launch_return":
                proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=14)
            elapsed = time.monotonic() - t0
            assert rc == 143, (
                f"{mode}: expected exit 143, got {rc}; {proc.communicate()[1]}"
            )
            assert elapsed < 12.0, (
                f"{mode}: cleanup exceeded timeout grace ({elapsed:.2f}s)"
            )
            assert elapsed < 6.5, (
                f"{mode}: five-second cleanup cap missed ({elapsed:.2f}s)"
            )
            for role, pid in pids.items():
                alive = True
                check_deadline = time.monotonic() + 2.0
                while time.monotonic() < check_deadline:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        alive = False
                        break
                    time.sleep(0.05)
                assert not alive, f"{mode}: {role} pid {pid} survived SIGTERM cleanup"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if pids is not None:
                for pid in pids.values():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


@pytest.mark.parametrize("during_cleanup", [False, True])
def test_sigterm_cleanup_guard_restores_previous_handler_on_signal(
    during_cleanup,
) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as caught:
        with ppu_recipe_runner._sigterm_cleanup_guard() as state:
            state["cleaning_up"] = during_cleanup
            os.kill(os.getpid(), signal.SIGTERM)
            assert during_cleanup and state["terminated"]
            # Repeated SIGTERM must also leave cleanup uninterrupted.
            os.kill(os.getpid(), signal.SIGTERM)
    assert caught.value.code == 143
    assert signal.getsignal(signal.SIGTERM) is previous


def test_sigterm_cleanup_guard_restores_previous_handler_on_normal_exit() -> None:
    """Normal control: handler is restored after normal completion and exceptions."""
    prev = signal.getsignal(signal.SIGTERM)
    with ppu_recipe_runner._sigterm_cleanup_guard() as state:
        assert state["terminated"] is False
        assert signal.getsignal(signal.SIGTERM) is not prev
    assert signal.getsignal(signal.SIGTERM) is prev

    with pytest.raises(RuntimeError, match="boom"):
        with ppu_recipe_runner._sigterm_cleanup_guard():
            raise RuntimeError("boom")
    assert signal.getsignal(signal.SIGTERM) is prev
