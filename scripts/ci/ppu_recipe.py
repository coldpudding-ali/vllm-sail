#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Temporary location in vllm-sail; migrates to centralized hub executor/ in Phase 2.
"""Thin recipe/policy resolver and validator for ``ppu-serving/v1``."""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import hashlib
import importlib
import json
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_RECIPES_REL = Path("recipes") / "models"
_LEGACY_RECIPES_REL = Path("tests") / "ppu" / "recipes"
_POLICY_REL = Path("tests") / "ppu" / "policy"
DEFAULT_RECIPES_ROOT = REPO_ROOT / _RECIPES_REL
DEFAULT_POLICY_ROOT = REPO_ROOT / _POLICY_REL
DEFAULT_MATRIX_DOC = REPO_ROOT / "tests" / "ppu" / "recipe-matrix.generated.md"
DEFAULT_AUTHORING_DOC = REPO_ROOT / "tests" / "ppu" / "AUTHORING.md"

SERVING_SCHEMA = "ppu-serving/v1"
DATASET_SCHEMA = "ppu-dataset/v1"
POLICY_SCHEMA = "ppu-test-policy/v1"
BUNDLE_SCHEMA = "sail-recipe-bundle/v1"
ALLOWED_META_ARCHITECTURES = frozenset({"dense", "moe", "hybrid"})
ALLOWED_META_TASKS = frozenset({"text", "multimodal", "omni", "embedding"})
ALLOWED_DOC_TIERS = frozenset({"recommended", "optional", "ci_only"})
ALLOWED_DOC_SECTIONS = frozenset({"prefill", "decode", "pd_disagg", "long_context"})
ALLOWED_SOURCE_HUBS = frozenset({"huggingface", "modelscope"})
ALLOWED_PD_ROUTER_KINDS = frozenset({"vllm_router"})
VARIANT_ISOLATED_FIELDS: tuple[str, ...] = (
    "assets",
    "hf_model_id",
    "golden_model_key",
    "served_name",
)
_STRAY_SERVING_SCHEMA_RE = re.compile(
    r"""(?:^\s*|[{\[,]\s*)['"]?schema_version['"]?\s*:\s*(['"]?)([^\r\n#,}\]]+?)\1(?=\s*(?:[,}\]]|#|$))""",
    re.MULTILINE,
)
_YAML_ESCAPE_RE = re.compile(
    r"\\(?:u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|x([0-9a-fA-F]{2}))"
)
_STRAY_SCAN_PRUNE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "target",
        "venv",
    }
)
POLICY_TIERS = frozenset(
    {"fast_sanity", "model_sanity", "light_perf", "nightly", "release"}
)
SUPPORTED_HARDWARE = frozenset({"zhenwu_m890", "zhenwu_810e"})
SINGLE_NODE_MAX_DEVICES_BY_HARDWARE: dict[str, int] = {
    "zhenwu_m890": 8,
    "zhenwu_810e": 16,
}
_M890_PRECISION_RE = re.compile(
    r"^(?:(?:mx)?fp4(?:_fp8)?|fp8(?:_[a-z0-9]+)?|w4a4_mxfp4|w8a8_fp8)$"
)
_810E_PRECISION_RE = re.compile(r"^(?:int8|(?:w[48]a8_int8|w4a16)(?:_[a-z0-9]+)?)$")
_MULTI_NODE_KINDS = frozenset({"multi_node", "multi_node_ep"})
MULTI_NODE_LAUNCH_FLAGS = frozenset(
    {
        "--data-parallel-address",
        "--data-parallel-start-rank",
        "--headless",
        "--master-addr",
        "--master-port",
        "--nnodes",
        "--node-rank",
    }
)
_UNSET: Any = object()

ALLOWED_ENV_PREFIXES = (
    "VLLM_",
    "SGLANG_",
    "SGL_",
    "NCCL_",
    "TORCH_",
    "OMP_",
    "DG_",
    "DEEPEP_",
    "HGGC_",
    "MC_",
    "MOONCAKE_",
)
FORBIDDEN_RECIPE_ENV = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HF_DATASETS_CACHE",
        "HF_DATASETS_OFFLINE",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "HF_MODULES_CACHE",
        "NVIDIA_VISIBLE_DEVICES",
        "SGLANG_USE_MODELSCOPE",
        "SGLANG_WARMUP_TIMEOUT",
        "TRANSFORMERS_OFFLINE",
        "VLLM_API_KEY",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_USE_MODELSCOPE",
        "VLLM_USE_RUST_BENCH",
        "VLLM_USE_RUST_FRONTEND",
    }
)
EXTERNAL_ENV_PREFIXES = ("DG_", "DEEPEP_", "HGGC_")
EXTERNAL_ENV_EXACT = frozenset({"SGLANG_NSA_DUAL_STREAM"})
JSON_FLAGS = frozenset(
    {
        "--attention-config",
        "--compilation-config",
        "--engram-config",
        "--hf-overrides",
        "--kernel-config",
        "--kv-transfer-config",
        "--limit-mm-per-prompt",
        "--override-generation-config",
        "--reasoning-config",
        "--speculative-config",
    }
)
INVERSE_BOOLEAN_GROUPS: tuple[tuple[str, ...], ...] = (
    ("--enable-prefix-caching", "--no-enable-prefix-caching"),
    ("--trust-remote-code", "--no-trust-remote-code"),
    (
        "--enable-auto-tool-choice",
        "--disable-auto-tool-choice",
        "--no-enable-auto-tool-choice",
    ),
    (
        "--enable-expert-parallel",
        "--no-enable-expert-parallel",
        "--disable-expert-parallel",
    ),
    ("--enforce-eager", "--no-enforce-eager"),
    ("--data-parallel-external-lb", "--no-data-parallel-external-lb"),
    ("--data-parallel-hybrid-lb", "--no-data-parallel-hybrid-lb"),
    (
        "--data-parallel-multi-port-external-lb",
        "--no-data-parallel-multi-port-external-lb",
    ),
    ("--tokens-only", "--no-tokens-only"),
    ("--skip-tokenizer-init", "--no-skip-tokenizer-init"),
)
FORBIDDEN_RECIPE_FLAGS = frozenset(
    {
        "--api-key",
        "--disable-radix-cache",
        "--enable-prefix-caching",
        "--host",
        "--load-format",
        "--model-path",
        "--no-enable-prefix-caching",
        "--port",
        "--served-model-name",
        "--tokenizer-path",
    }
)
LIGHT_PERF_PRESETS = frozenset(
    f"{parallelism}_{scenario}"
    for parallelism in ("TP", "TEP", "DEP")
    for scenario in (
        "prefill_only",
        "decode_only",
        "mixed",
        "cached",
        "chunked",
        "verify",
    )
)
ALLOWED_PRESET_SLOTS = frozenset(
    {
        "decode",
        "decode_ep",
        "decode_nographs",
        "dp_ep_low_latency",
        "eval_longctx",
        "pd_decode",
        "pd_prefill",
        "prefill",
        "prefill_light_perf",
        "prefill_long",
        "tp8",
        *LIGHT_PERF_PRESETS,
    }
)
LONG_CONTEXT_PRESET_SLOTS = frozenset({"eval_longctx", "prefill_long"})
_PRESET_SETTINGS = frozenset(
    {"topology", "tp", "select", "args", "env", "remove_args", "json_args"}
)
_FORWARD_BENCH_PREFIX = ["vllm", "bench", "forward"]
_FORWARD_BENCH_FLAGS = frozenset(
    {
        "--case",
        "--seed",
        "--kv-len-jitter",
        "--routing",
        "--exclude-sampler",
        "--exclude-drafter",
        "--iters",
        "--samples",
        "--output-json",
    }
)
ASSET_PLACEHOLDERS = frozenset({"draft_model"})
DRAFT_MODEL_PLACEHOLDER = "{draft_model}"
TOPOLOGY_PLACEHOLDERS: dict[str, tuple[str, Any]] = {
    "master_addr": ("127.0.0.1", "127.0.0.1"),
    "master_port": ("29500", 29500),
    "node_rank": ("0", 0),
    "kv_ip": ("127.0.0.1", "127.0.0.1"),
    "kv_port": ("8998", 8998),
    "ib_devices": ("rdma0", "rdma0"),
}
MULTI_NODE_REQUIRED_PLACEHOLDERS = frozenset({"master_addr", "node_rank"})
_MULTI_NODE_PLACEHOLDERS = frozenset({"master_addr", "master_port", "node_rank"})
_PD_DISAGG_PLACEHOLDERS = frozenset({"kv_ip", "kv_port", "ib_devices"})
_NODE_RANK_ALLOWED_FLAGS = frozenset(
    {"--node-rank", "--data-parallel-rank", "--data-parallel-start-rank"}
)
_MASTER_ADDR_ALLOWED_FLAGS = frozenset({"--master-addr", "--data-parallel-address"})
_MASTER_ADDR_ALLOWED_ENV = frozenset({"VLLM_DP_MASTER_IP"})
_MASTER_PORT_ALLOWED_FLAGS = frozenset({"--master-port", "--data-parallel-rpc-port"})
_MASTER_PORT_ALLOWED_ENV = frozenset({"VLLM_DP_MASTER_PORT"})
_PINNED_VLLM_KV_CONNECTOR_MODULES: dict[str, tuple[str, str]] = {
    "DecodeBenchConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector",
        "DecodeBenchConnector",
    ),
    "ExampleConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.example_connector",
        "ExampleConnector",
    ),
    "ExampleHiddenStatesConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector",
        "ExampleHiddenStatesConnector",
    ),
    "FlexKVConnectorV1": (
        "vllm.distributed.kv_transfer.kv_connector.v1.flexkv_connector",
        "FlexKVConnectorV1",
    ),
    "HF3FSKVConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector",
        "HF3FSKVConnector",
    ),
    "HiSparseConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector",
        "HiSparseConnector",
    ),
    "LMCacheConnectorV1": (
        "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector",
        "LMCacheConnectorV1",
    ),
    "LMCacheMPConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_mp_connector",
        "LMCacheMPConnector",
    ),
    "MoRIIOConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector",
        "MoRIIOConnector",
    ),
    "MooncakeConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
        "MooncakeConnector",
    ),
    "MooncakeStoreConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector",
        "MooncakeStoreConnector",
    ),
    "MultiConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector",
        "MultiConnector",
    ),
    "NixlConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl",
        "NixlConnector",
    ),
    "NixlPullConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl",
        "NixlPullConnector",
    ),
    "NixlPushConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl",
        "NixlPushConnector",
    ),
    "OffloadingConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector",
        "OffloadingConnector",
    ),
    "SimpleCPUOffloadConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector",
        "SimpleCPUOffloadConnector",
    ),
    "UMBPStoreConnector": (
        "vllm.distributed.kv_transfer.kv_connector.v1.umbp",
        "UMBPStoreConnector",
    ),
}
_PINNED_VLLM_KV_CONNECTORS = frozenset(_PINNED_VLLM_KV_CONNECTOR_MODULES)
_BUILTIN_MODULE_CLASS_TO_CONNECTOR: dict[tuple[str, str], str] = {
    **{
        (mod, cls_name): reg_name
        for reg_name, (mod, cls_name) in _PINNED_VLLM_KV_CONNECTOR_MODULES.items()
    },
    (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector",
        "NixlConnector",
    ): "NixlConnector",
    (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector",
        "NixlPullConnector",
    ): "NixlPullConnector",
    (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector",
        "NixlPushConnector",
    ): "NixlPushConnector",
}
_NON_PD_TRANSFER_CONNECTORS = frozenset(
    {
        "DecodeBenchConnector",
        "ExampleHiddenStatesConnector",
        "HiSparseConnector",
        "OffloadingConnector",
        "SimpleCPUOffloadConnector",
    }
)
_ALLOWED_KV_ROLES = frozenset({"kv_producer", "kv_consumer", "kv_both"})
_ALLOWED_KV_TRANSFER_CONFIG_KEYS = frozenset(
    {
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
)
_ALLOWED_RUNNER_MODES = frozenset({"auto", "generate", "pooling", "draft"})
_ALLOWED_CONVERT_MODES = frozenset({"auto", "none", "embed", "classify"})
PD_DISAGG_PREFILL_REQUIRED_PLACEHOLDERS = frozenset({"kv_ip", "kv_port", "ib_devices"})
PD_DISAGG_DECODE_REQUIRED_PLACEHOLDERS = frozenset({"kv_ip", "ib_devices"})
PD_DISAGG_REQUIRED_PLACEHOLDERS = PD_DISAGG_PREFILL_REQUIRED_PLACEHOLDERS
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
ALLOWED_CACHE_MODES = frozenset({"sanity_throughput_guard", "prefix_reuse_bench"})
DEFAULT_MAX_AUTO_LAYER_OVERRIDE = 8
SEGMENTED_MODEL_TYPES = frozenset({"deepseek_v41"})
_SAFE_SIGNAL_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_NON_BACKBONE_PREFIX_RE = re.compile(
    r"(?:^|\.)(?:vision|visual|audio|mtp|draft|mm_projector|multi_modal_projector)[^.]*\."
)
_BACKBONE_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.(.+))?$")
_EXPERT_INDEX_RE = re.compile(r"\bexperts\.\d+\.")
_TENSOR_PARAM_SUFFIX_RE = re.compile(
    r"\.(?:weight|bias|qweight|qzeros|scales|g_idx|"
    r"(?:weight|input|output|k|v|kv)_scale(?:_inv|_2)?)$"
)
_LAYER_SPECIFIC_RULE_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])layers(?:[^A-Za-z0-9]|$)", re.I
)
_CANONICAL_LAYER_MODULE_PROBES: tuple[str, ...] = (
    "",
    "mlp",
    "mlp.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.gate_up_proj",
    "mlp.fc1",
    "mlp.fc2",
    "mlp.c_fc",
    "mlp.c_proj",
    "mlp.gate",
    "mlp.shared_expert_gate",
    "mlp.experts.0.down_proj",
    "mlp.experts.0.gate_proj",
    "mlp.experts.0.up_proj",
    "mlp.experts.0.gate_up_proj",
    "mlp.experts.0.w1",
    "mlp.experts.0.w2",
    "mlp.experts.0.w3",
    "mlp.experts.0.w13_proj",
    "mlp.shared_experts",
    "mlp.shared_experts.down_proj",
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "mlp.shared_experts.gate_up_proj",
    "mlp.shared_experts.w1",
    "mlp.shared_experts.w2",
    "mlp.shared_experts.w3",
    "block_sparse_moe.gate",
    "block_sparse_moe.experts.0.w1",
    "block_sparse_moe.experts.0.w2",
    "block_sparse_moe.experts.0.w3",
    "ffn",
    "ffn.w1",
    "ffn.w2",
    "ffn.w3",
    "ffn.shared_experts",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w2",
    "ffn.shared_experts.w3",
    "self_attn",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.qkv_proj",
    "self_attn.c_attn",
    "self_attn.c_proj",
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.compressor",
    "self_attn.indexer",
    "attn.qkv_proj",
    "attn.o_proj",
    "attn.compressor",
    "linear_attn",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_qkvz",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_ba",
    "linear_attn.conv1d",
    "linear_attn.out_proj",
)
_NON_LAYER_LIST_KEYS = frozenset(
    {
        "architectures",
        "bad_words_ids",
        "begin_suppress_tokens",
        "bos_token_id",
        "eos_token_id",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "head_dim",
        "image_grid_pinpoints",
        "medusa_choices",
        "mrope_section",
        "pad_token_id",
        "rope_scaling",
        "suppress_tokens",
        "torch_dtype",
    }
)

_PROHIBITED_TOKEN_A = "".join(chr(c) for c in (98, 116, 118))
_PROHIBITED_TOKEN_B = "".join(chr(c) for c in (102, 108, 121, 116, 105, 103, 101, 114))
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal_domain", re.compile(r"\.(?:alibaba-inc\.com|eng\.t-head\.cn)\b", re.I)),
    ("internal_mirror", re.compile(r"\brsproxy\.cn\b", re.I)),
    (
        "local_path",
        re.compile(
            r"(?:^|[\s'\"=])(?:/nas_aisw|/ppusw|/mnt/|/Users/|/home/|/root/|/data/)"
        ),
    ),
    (
        "credential",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{8,}|github_pat_|AKIA[0-9A-Z]{8,}|QODER_PAT\b"
        ),
    ),
    (
        "nic_device",
        re.compile(r"\bmlx5_bond_\d+\b", re.I),
    ),
    (
        "prohibited_token",
        re.compile(rf"(?:{_PROHIBITED_TOKEN_A}|{_PROHIBITED_TOKEN_B})", re.I),
    ),
)


class ValidationError(ValueError):
    """Raised when recipe or policy validation fails."""


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValidationError(f"{path}: failed to read YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path}: top-level YAML must be a mapping")
    return data


def _check_keys(
    mapping: Any,
    *,
    allowed: set[str] | frozenset[str],
    required: set[str] | frozenset[str] = frozenset(),
    context: str,
) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise ValidationError(
            f"{context}: expected mapping, got {type(mapping).__name__}"
        )
    if any(not isinstance(key, str) for key in mapping):
        raise ValidationError(f"{context}: mapping keys must be strings")
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValidationError(f"{context}: unknown key(s): {', '.join(unknown)}")
    missing = sorted(set(required) - set(mapping))
    if missing:
        raise ValidationError(
            f"{context}: missing required key(s): {', '.join(missing)}"
        )
    return mapping


def _check_str_list(value: Any, *, context: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValidationError(f"{context}: expected list of strings")
    return value


def _check_str_dict(value: Any, *, context: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValidationError(f"{context}: expected string-to-string mapping")
    return value


def _deep_merge_dicts(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _inverse_map() -> dict[str, frozenset[str]]:
    pairs: dict[str, frozenset[str]] = {}
    for group in INVERSE_BOOLEAN_GROUPS:
        pos = group[0]
        negs = frozenset(group[1:])
        pairs[pos] = negs
        for neg in negs:
            pairs[neg] = frozenset({pos, *(n for n in negs if n != neg)})
    return pairs


_INVERSE_FLAGS = _inverse_map()


def _parse_flag_entries(tokens: list[str]) -> list[tuple[str, str | None, bool]]:
    """Split raw CLI tokens into ``(flag_name, value_or_none, has_equals)``."""
    entries: list[tuple[str, str | None, bool]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if not isinstance(tok, str) or not tok.startswith("--"):
            raise ValidationError(f"expected --flag token, got {tok!r}")
        if "=" in tok:
            flag, val = tok.split("=", 1)
            has_eq = True
            step = 1
        elif idx + 1 < len(tokens) and not str(tokens[idx + 1]).startswith("--"):
            flag, val = tok, str(tokens[idx + 1])
            has_eq = False
            step = 2
        else:
            flag, val = tok, None
            has_eq = False
            step = 1
        opt_head = flag.split(".", 1)[0]
        if len(opt_head) <= 2 or "_" in opt_head:
            raise ValidationError(
                f"CLI flag {flag!r} must use canonical hyphenated spelling "
                f"({opt_head.replace('_', '-')!r})"
            )
        entries.append((flag, val, has_eq))
        idx += step
    return entries


def _apply_flag_entries(
    ordered: list[tuple[str, str | None, bool]],
    new_tokens: list[str],
) -> list[tuple[str, str | None, bool]]:
    """Append flags with last-wins deduplication and inverse-flag clearing."""
    result = list(ordered)
    for flag, val, has_eq in _parse_flag_entries(new_tokens):
        inverses = _INVERSE_FLAGS.get(flag)
        result = [
            item
            for item in result
            if item[0] != flag and (inverses is None or item[0] not in inverses)
        ]
        result.append((flag, val, has_eq))
    return result


def _remove_flag_entries(
    ordered: list[tuple[str, str | None, bool]],
    remove_flags: list[str],
) -> list[tuple[str, str | None, bool]]:
    to_drop = set(remove_flags)
    return [item for item in ordered if item[0] not in to_drop]


def _merge_json_flag(
    ordered: list[tuple[str, str | None, bool]],
    flag: str,
    patch: dict[str, Any],
) -> list[tuple[str, str | None, bool]]:
    existing_obj: dict[str, Any] = {}
    for item_flag, val, _ in ordered:
        if item_flag == flag and val is not None:
            parsed = json.loads(val)
            if not isinstance(parsed, dict):
                raise ValidationError(f"cannot json-merge non-object flag {flag}")
            existing_obj = parsed
    merged = _deep_merge_dicts(existing_obj, patch)
    encoded = json.dumps(merged, separators=(",", ":"), sort_keys=True)
    return _apply_flag_entries(ordered, [flag, encoded])


def _render_entries(ordered: list[tuple[str, str | None, bool]]) -> list[str]:
    tokens: list[str] = []
    for flag, val, has_eq in ordered:
        if val is None:
            tokens.append(flag)
        elif has_eq:
            tokens.append(f"{flag}={val}")
        else:
            tokens.extend([flag, val])
    return tokens


def _flag_value(ordered: list[tuple[str, str | None, bool]], flag: str) -> str | None:
    for item_flag, val, _ in reversed(ordered):
        if item_flag == flag:
            return val
    return None


def _load_assets_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValidationError(f"assets-map {path}: must be a mapping")
    if "models" in loaded and isinstance(loaded["models"], dict):
        return {str(k): str(v) for k, v in loaded["models"].items()}
    return {str(k): str(v) for k, v in loaded.items()}


def _canonical_flags(ordered: list[tuple[str, str | None, bool]]) -> list[str]:
    canonical: list[str] = []
    for flag, val, _ in ordered:
        if val is None:
            canonical.append(flag)
        elif flag in JSON_FLAGS:
            obj = json.loads(val)
            canonical.extend(
                [flag, json.dumps(obj, separators=(",", ":"), sort_keys=True)]
            )
        else:
            canonical.extend([flag, val])
    return canonical


def _expand_env_path(raw: str, active_env: Mapping[str, str]) -> Path:
    expanded = os.path.expandvars(raw)
    if expanded == "~" or expanded.startswith("~/"):
        home_base = Path(active_env["HOME"]) if active_env.get("HOME") else Path.home()
        return home_base if expanded == "~" else home_base / expanded[2:]
    return Path(os.path.expanduser(expanded))


def resolve_local_checkpoint_dir(
    resolved_model: str,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Locate a local Hugging Face checkpoint directory without network I/O."""
    if not resolved_model or not resolved_model.strip():
        return None
    active_env = os.environ if env is None else env
    direct = Path(resolved_model)
    try:
        if direct.is_dir() and (direct / "config.json").is_file():
            return direct
    except OSError:
        pass

    explicit_hub = active_env.get("HF_HUB_CACHE") or active_env.get(
        "HUGGINGFACE_HUB_CACHE"
    )
    cache_roots: list[Path] = []
    primary_hub_cache: Path
    if explicit_hub:
        primary_hub_cache = _expand_env_path(explicit_hub, active_env)
        cache_roots.append(primary_hub_cache)
    elif hf_home := active_env.get("HF_HOME"):
        hf_home_dir = _expand_env_path(hf_home, active_env)
        primary_hub_cache = hf_home_dir / "hub"
        cache_roots.extend([primary_hub_cache, hf_home_dir])
    elif xdg_cache := active_env.get("XDG_CACHE_HOME"):
        primary_hub_cache = (
            _expand_env_path(xdg_cache, active_env) / "huggingface" / "hub"
        )
        cache_roots.append(primary_hub_cache)
    else:
        home_base = (
            _expand_env_path(active_env["HOME"], active_env)
            if active_env.get("HOME")
            else Path.home()
        )
        primary_hub_cache = home_base / ".cache" / "huggingface" / "hub"
        cache_roots.append(primary_hub_cache)

    try:
        hf_hub = importlib.import_module("huggingface_hub")
        local_dir = Path(
            hf_hub.snapshot_download(
                resolved_model,
                cache_dir=str(primary_hub_cache),
                local_files_only=True,
            )
        )
        if (local_dir / "config.json").is_file():
            return local_dir
    except Exception:
        pass

    repo_folder = f"models--{resolved_model.strip('/').replace('/', '--')}"
    seen: set[Path] = set()
    for root in cache_roots:
        if root in seen:
            continue
        seen.add(root)
        repo_dir = root / repo_folder
        try:
            if (repo_dir / "config.json").is_file():
                return repo_dir
            snaps_dir = repo_dir / "snapshots"
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev and (snaps_dir / rev / "config.json").is_file():
                    return snaps_dir / rev
            if snaps_dir.is_dir():
                candidates = sorted(
                    p
                    for p in snaps_dir.iterdir()
                    if p.is_dir() and (p / "config.json").is_file()
                )
                if candidates:
                    return candidates[-1]
        except OSError:
            continue

    return None


def _extract_text_config_and_path(
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    for key in ("text_config", "llm_config", "language_config"):
        sub = cfg.get(key)
        if isinstance(sub, dict):
            return sub, (key,)
    thinker = cfg.get("thinker_config")
    if isinstance(thinker, dict) and isinstance(thinker.get("text_config"), dict):
        return thinker["text_config"], ("thinker_config", "text_config")
    return dict(cfg), ()


def _hf_overrides_has_num_hidden_layers(hf_ov: Mapping[str, Any]) -> bool:
    if "num_hidden_layers" in hf_ov:
        return True
    sub, path = _extract_text_config_and_path(hf_ov)
    return bool(path) and "num_hidden_layers" in sub


def build_layer_hf_overrides(
    num_layers: int,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Build ``--hf-overrides`` payload targeting the checkpoint's text config."""
    if type(num_layers) is not int or num_layers < 1:
        raise ValidationError(f"num_layers must be a positive int, got {num_layers!r}")
    if model_dir is not None and (model_dir / "config.json").is_file():
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = None
        if isinstance(cfg, dict):
            _, path = _extract_text_config_and_path(cfg)
            if path:
                nested: dict[str, Any] = {"num_hidden_layers": num_layers}
                for key in reversed(path):
                    nested = {key: nested}
                if type(cfg.get("num_hidden_layers")) is int:
                    nested["num_hidden_layers"] = num_layers
                return nested
    return {"num_hidden_layers": num_layers}


def _expand_module_suffix_aliases(mod_suffix: str) -> list[str]:
    aliases = [mod_suffix]
    for src_leaf, fused_leaf in (
        (".q_proj", ".qkv_proj"),
        (".k_proj", ".qkv_proj"),
        (".v_proj", ".qkv_proj"),
        (".gate_proj", ".gate_up_proj"),
        (".up_proj", ".gate_up_proj"),
        (".w1", ".w13_proj"),
        (".w3", ".w13_proj"),
    ):
        if mod_suffix.endswith(src_leaf):
            aliases.append(mod_suffix[: -len(src_leaf)] + fused_leaf)
    return aliases


def _read_safetensors_weight_keys(model_dir: Path) -> tuple[list[str], str | None]:
    """Read tensor parameter names from ``index.json`` or ``.safetensors`` headers."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            doc = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map = doc.get("weight_map")
            if isinstance(weight_map, dict) and weight_map:
                return [str(k) for k in weight_map], "safetensors_index"
        except (OSError, ValueError):
            pass

    shard_files = sorted(model_dir.glob("*.safetensors"))
    keys: list[str] = []
    for shard in shard_files:
        try:
            with shard.open("rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) != 8:
                    continue
                header_len = int.from_bytes(raw_len, "little")
                if not (0 < header_len <= 64 * 1024 * 1024):
                    continue
                header = json.loads(fh.read(header_len).decode("utf-8"))
            if isinstance(header, dict):
                keys.extend(str(k) for k in header if k != "__metadata__")
        except (OSError, UnicodeDecodeError, ValueError):
            continue
    return (keys, "safetensors_header") if keys else ([], None)


def _parse_layer_index_enum(raw: str, depth: int) -> set[int]:
    """Parse ``'3,4,5'`` or ``'3..44'`` / ``'3-44'`` layer index expressions."""
    indices: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        sep = ".." if ".." in token else ("-" if "-" in token else None)
        if sep is not None:
            lhs, rhs = token.split(sep, 1)
            if lhs.strip().isdigit() and rhs.strip().isdigit():
                start, end = int(lhs), int(rhs)
                if start <= end:
                    indices.update(i for i in range(start, end + 1) if 0 <= i < depth)
        elif token.isdigit():
            val = int(token)
            if 0 <= val < depth:
                indices.add(val)
    return indices


def _record_signal(signals: list[str], name: str) -> None:
    if name not in signals and _SAFE_SIGNAL_KEY_RE.fullmatch(name):
        signals.append(name)


def infer_fast_sanity_layer_override(
    model_dir: Path | None,
    *,
    flags: Sequence[str] = (),
    max_override_layers: int = DEFAULT_MAX_AUTO_LAYER_OVERRIDE,
) -> dict[str, Any]:
    """Infer minimal ``num_hidden_layers`` prefix covering every layer archetype.

    Returns a public-safe metadata mapping (never containing filesystem paths)
    with ``layer_override`` set to an integer in ``[2, cap]`` when a prefix
    covers all distinct ``(T(i), Q(i), C(i))`` layer signatures, or ``None``
    when ``fast_sanity`` should run the full layer stack.
    """

    def _result(
        override: int | None,
        reason: str,
        *,
        depth: int | None = None,
        distinct: int | None = None,
        min_prefix: int | None = None,
        cap: int | None = None,
        signals: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "layer_override": override,
            "reason": reason,
            "num_hidden_layers": depth,
            "distinct_archetypes": distinct,
            "min_prefix_layers": min_prefix,
            "cap_layers": cap,
            "signals": list(signals or []),
        }

    try:
        parsed_flags = _parse_flag_entries(list(flags))
    except ValidationError:
        parsed_flags = []
    quant_flag = _flag_value(parsed_flags, "--quantization")
    if quant_flag and quant_flag.startswith("w8a8_dynamic"):
        return _result(None, "online_quantization", signals=["flag:quantization"])
    hf_ov_raw = _flag_value(parsed_flags, "--hf-overrides")
    if hf_ov_raw:
        try:
            hf_ov = json.loads(hf_ov_raw)
        except ValueError:
            hf_ov = None
        if isinstance(hf_ov, dict):
            if hf_ov.get("sail_quantization_recipe") or hf_ov.get(
                "ppu_quantization_recipe"
            ):
                return _result(
                    None, "online_quantization", signals=["flag:hf_overrides"]
                )
            if _hf_overrides_has_num_hidden_layers(hf_ov):
                return _result(
                    None, "explicit_hf_override", signals=["flag:hf_overrides"]
                )

    if model_dir is None or not (model_dir / "config.json").is_file():
        return _result(None, "missing_checkpoint")
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _result(None, "invalid_config")
    if not isinstance(cfg, dict):
        return _result(None, "invalid_config")

    text_cfg, _ = _extract_text_config_and_path(cfg)
    merged_cfg: dict[str, Any] = {**cfg, **text_cfg}
    if merged_cfg.get("sail_quantization_recipe") or merged_cfg.get(
        "ppu_quantization_recipe"
    ):
        return _result(None, "online_quantization", signals=["config:quant_recipe"])

    if merged_cfg.get("is_encoder_decoder") is True:
        return _result(None, "encoder_decoder", signals=["config:is_encoder_decoder"])
    for enc_k, dec_k in (
        ("num_encoder_layers", "num_decoder_layers"),
        ("encoder_layers", "decoder_layers"),
    ):
        enc_v, dec_v = merged_cfg.get(enc_k), merged_cfg.get(dec_k)
        if type(enc_v) is int and enc_v > 0 and type(dec_v) is int and dec_v > 0:
            return _result(None, "encoder_decoder", signals=[f"config:{enc_k}"])

    model_types = {
        str(v)
        for v in (cfg.get("model_type"), text_cfg.get("model_type"))
        if isinstance(v, str) and v
    }
    if model_types & SEGMENTED_MODEL_TYPES:
        return _result(
            None,
            "segmented_architecture",
            depth=(
                merged_cfg["num_hidden_layers"]
                if type(merged_cfg.get("num_hidden_layers")) is int
                else None
            ),
            signals=["config:model_type"],
        )

    depth = merged_cfg.get("num_hidden_layers")
    if type(depth) is not int or depth <= 0:
        return _result(None, "missing_num_hidden_layers")
    if depth <= 2:
        return _result(None, "shallow_model", depth=depth)

    signals: list[str] = []
    t_sets: list[set[str]] = [set() for _ in range(depth)]
    layer_mod_suffixes: list[set[str]] = [set() for _ in range(depth)]
    weight_keys, weight_source = _read_safetensors_weight_keys(model_dir)
    has_backbone_weights = False
    for key in weight_keys:
        if _NON_BACKBONE_PREFIX_RE.search(key):
            continue
        match = _BACKBONE_LAYER_RE.search(key)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        rel_key = match.group(2) or "*"
        if 0 <= layer_idx < depth:
            has_backbone_weights = True
            t_sets[layer_idx].add(_EXPERT_INDEX_RE.sub("experts.*.", rel_key))
            mod_suffix = _TENSOR_PARAM_SUFFIX_RE.sub("", rel_key)
            for alias in _expand_module_suffix_aliases(mod_suffix):
                layer_mod_suffixes[layer_idx].add(alias)
    if has_backbone_weights and weight_source:
        _record_signal(signals, weight_source)

    q_sets: list[set[str]] = [set() for _ in range(depth)]
    quant_sources: list[dict[str, Any]] = []
    if isinstance(merged_cfg.get("quantization_config"), dict):
        quant_sources.append(merged_cfg["quantization_config"])
    for qfile in ("quantization_config.json", "hf_quant_config.json"):
        qpath = model_dir / qfile
        if qpath.is_file():
            try:
                qdoc = json.loads(qpath.read_text(encoding="utf-8"))
                if isinstance(qdoc, dict):
                    quant_sources.append(qdoc)
            except (OSError, ValueError):
                pass
    if quant_sources:
        candidates_by_layer: list[list[tuple[str, str]]] = []
        for idx in range(depth):
            suffixes = sorted(
                set(_CANONICAL_LAYER_MODULE_PROBES) | layer_mod_suffixes[idx]
            )
            layer_cands: list[tuple[str, str]] = []
            for suffix in suffixes:
                norm_suffix = (
                    _EXPERT_INDEX_RE.sub("experts.*.", suffix) if suffix else "*"
                )
                for prefix in ("model.layers", "language_model.model.layers", "layers"):
                    if suffix:
                        layer_cands.append((f"{prefix}.{idx}.{suffix}", norm_suffix))
                    else:
                        layer_cands.append((f"{prefix}.{idx}", "*"))
                        layer_cands.append((f"{prefix}.{idx}.", "*"))
            candidates_by_layer.append(layer_cands)

        def _apply_quant_rule(rule_str: str, tag_prefix: str, signal_name: str) -> bool:
            """Apply one quantization rule string; return True if unresolved."""
            if rule_str.startswith("re:"):
                raw_pat = rule_str[3:]
                try:
                    pat = re.compile(raw_pat)
                except re.error:
                    return bool(_LAYER_SPECIFIC_RULE_RE.search(raw_pat))
                matched_any = False
                for idx in range(depth):
                    for cand_name, norm_suffix in candidates_by_layer[idx]:
                        if pat.search(cand_name):
                            q_sets[idx].add(f"{tag_prefix}:{raw_pat}:{norm_suffix}")
                            matched_any = True
                if matched_any:
                    _record_signal(signals, signal_name)
                    return False
                if _LAYER_SPECIFIC_RULE_RE.search(
                    raw_pat
                ) and not _NON_BACKBONE_PREFIX_RE.search(raw_pat):
                    _record_signal(signals, signal_name)
                    return True
                return False

            if _NON_BACKBONE_PREFIX_RE.search(rule_str):
                return False

            if any(ch in rule_str for ch in "*?["):
                matched_any = False
                for idx in range(depth):
                    for cand_name, norm_suffix in candidates_by_layer[idx]:
                        if fnmatchcase(cand_name, rule_str):
                            q_sets[idx].add(f"{tag_prefix}:{rule_str}:{norm_suffix}")
                            matched_any = True
                if matched_any:
                    _record_signal(signals, signal_name)
                    return False
                if _LAYER_SPECIFIC_RULE_RE.search(rule_str):
                    _record_signal(signals, signal_name)
                    return True
                return False

            match = _BACKBONE_LAYER_RE.search(rule_str)
            if match is not None:
                idx = int(match.group(1))
                if 0 <= idx < depth:
                    suffix = match.group(2) or "*"
                    q_sets[idx].add(
                        f"{tag_prefix}:{_EXPERT_INDEX_RE.sub('experts.*.', suffix)}"
                    )
                    _record_signal(signals, signal_name)
            return False

        for qcfg in quant_sources:
            for field in (
                "ignore",
                "ignored_layers",
                "modules_to_not_convert",
                "exclude",
            ):
                entries = qcfg.get(field)
                if not isinstance(entries, list):
                    continue
                for item in entries:
                    if isinstance(item, str) and _apply_quant_rule(
                        item, field, f"quant:{field}"
                    ):
                        return _result(
                            None,
                            "unresolved_quantization_rule",
                            depth=depth,
                            signals=signals,
                        )
            for field in ("layer_quant_config", "quantized_layers"):
                mapping = qcfg.get(field)
                if not isinstance(mapping, dict):
                    continue
                for pattern, scheme in sorted(mapping.items()):
                    if not isinstance(pattern, str):
                        continue
                    scheme_tok = hashlib.sha256(
                        json.dumps(scheme, sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest()[:12]
                    if _apply_quant_rule(
                        pattern, f"{field}:{scheme_tok}", f"quant:{field}"
                    ):
                        return _result(
                            None,
                            "unresolved_quantization_rule",
                            depth=depth,
                            signals=signals,
                        )
            config_groups = qcfg.get("config_groups")
            if isinstance(config_groups, dict):
                for group_name, group_cfg in sorted(config_groups.items()):
                    if not isinstance(group_cfg, dict):
                        continue
                    targets = group_cfg.get("targets")
                    if not isinstance(targets, list):
                        continue
                    scheme_body = {k: v for k, v in group_cfg.items() if k != "targets"}
                    scheme_tok = hashlib.sha256(
                        json.dumps(scheme_body, sort_keys=True, default=str).encode(
                            "utf-8"
                        )
                    ).hexdigest()[:12]
                    for item in targets:
                        if isinstance(item, str) and _apply_quant_rule(
                            item,
                            f"group:{group_name}:{scheme_tok}",
                            "quant:config_groups",
                        ):
                            return _result(
                                None,
                                "unresolved_quantization_rule",
                                depth=depth,
                                signals=signals,
                            )
            mix_layers = qcfg.get("mix_layers")
            if isinstance(mix_layers, list):
                for idx in mix_layers:
                    if type(idx) is int and 0 <= idx < depth:
                        q_sets[idx].add("mix_layer")
                        _record_signal(signals, "quant:mix_layers")

    c_lists: list[list[tuple[str, str]]] = [[] for _ in range(depth)]
    mtp_extra = max(
        [
            val
            for key in (
                "num_nextn_predict_layers",
                "num_mtp_layers",
                "mtp_num_layers",
            )
            if type(val := merged_cfg.get(key)) is int and val > 0
        ],
        default=0,
    )
    max_list_len = depth + max(mtp_extra, 4)

    for key, val in sorted(merged_cfg.items()):
        if key in _NON_LAYER_LIST_KEYS:
            continue
        if isinstance(val, list) and depth <= len(val) <= max_list_len:
            sliced = val[:depth]
            encoded = [
                json.dumps(item, sort_keys=True, separators=(",", ":"))
                for item in sliced
            ]
            if len(set(encoded)) > 1:
                for idx, tok in enumerate(encoded):
                    c_lists[idx].append((key, tok))
                _record_signal(signals, f"config:{key}")
            continue
        if (
            isinstance(val, list)
            and 0 < len(val) < depth
            and key.endswith(("_layer_ids", "_layers", "_layer_indices", "_layer_idxs"))
            and all(type(x) is int and 0 <= x < depth for x in val)
        ):
            idx_set = set(val)
            if 0 < len(idx_set) < depth:
                for idx in range(depth):
                    c_lists[idx].append((key, "1" if idx in idx_set else "0"))
                _record_signal(signals, f"config:{key}")
            continue
        if isinstance(val, str) and key.endswith(("_layers_enum", "_layer_ids")):
            idx_set = _parse_layer_index_enum(val, depth)
            if 0 < len(idx_set) < depth:
                for idx in range(depth):
                    c_lists[idx].append((key, "1" if idx in idx_set else "0"))
                _record_signal(signals, f"config:{key}")

    first_dense = merged_cfg.get("first_k_dense_replace")
    if type(first_dense) is int and 0 < first_dense < depth:
        for idx in range(depth):
            c_lists[idx].append(
                ("first_k_dense_replace", "dense" if idx < first_dense else "moe")
            )
        _record_signal(signals, "config:first_k_dense_replace")

    full_attn_iv = merged_cfg.get("full_attention_interval")
    if type(full_attn_iv) is int and 1 < full_attn_iv <= depth:
        for idx in range(depth):
            c_lists[idx].append(
                (
                    "full_attention_interval",
                    "full" if (idx + 1) % full_attn_iv == 0 else "sub",
                )
            )
        _record_signal(signals, "config:full_attention_interval")

    for step_key, one_based in (
        ("moe_layer_freq", False),
        ("interleave_moe_layer_step", True),
        ("decoder_sparse_step", True),
    ):
        step_val = merged_cfg.get(step_key)
        if type(step_val) is int and 1 < step_val <= depth:
            for idx in range(depth):
                pos = idx + 1 if one_based else idx
                c_lists[idx].append((step_key, "1" if pos % step_val == 0 else "0"))
            _record_signal(signals, f"config:{step_key}")

    has_config_heterogeneity = any(c_lists) or any(q_sets)
    if not has_backbone_weights and not has_config_heterogeneity and "auto_map" in cfg:
        return _result(
            None,
            "missing_weight_metadata",
            depth=depth,
            signals=["config:auto_map"],
        )

    signatures = [
        (tuple(sorted(t_sets[idx])), tuple(sorted(q_sets[idx])), tuple(c_lists[idx]))
        for idx in range(depth)
    ]
    all_archetypes = set(signatures)
    distinct_count = len(all_archetypes)
    seen_archetypes: set[Any] = set()
    min_cover = depth
    for idx, sig in enumerate(signatures):
        seen_archetypes.add(sig)
        if len(seen_archetypes) == distinct_count:
            min_cover = idx + 1
            break

    k_min = max(2, min_cover)
    cap = min(max_override_layers, max(2, depth // 3))
    if k_min > cap:
        return _result(
            None,
            "exceeds_override_cap",
            depth=depth,
            distinct=distinct_count,
            min_prefix=k_min,
            cap=cap,
            signals=signals,
        )
    return _result(
        k_min,
        "inferred_prefix_cover",
        depth=depth,
        distinct=distinct_count,
        min_prefix=k_min,
        cap=cap,
        signals=signals,
    )


def _normalize_precision(precision: Any, *, context: str) -> str:
    if not isinstance(precision, str) or not precision.strip():
        raise ValidationError(f"{context}: precision must be a non-empty string")
    return precision.strip().lower()


def _variant_compatible_hardware(
    var_cfg: Mapping[str, Any], *, context: str
) -> frozenset[str]:
    explicit = var_cfg.get("hardware")
    if explicit is not None:
        if explicit not in SUPPORTED_HARDWARE:
            raise ValidationError(
                f"{context}.hardware invalid: {explicit!r}; "
                f"expected one of {sorted(SUPPORTED_HARDWARE)}"
            )
        return frozenset({str(explicit)})
    prec = _normalize_precision(var_cfg.get("precision"), context=context)
    if prec == "bf16":
        return SUPPORTED_HARDWARE
    if _810E_PRECISION_RE.fullmatch(prec):
        return frozenset({"zhenwu_810e"})
    return frozenset({"zhenwu_m890"})


def _infer_variant_hardware(var_cfg: Mapping[str, Any], *, context: str) -> str:
    explicit = var_cfg.get("hardware")
    if explicit is not None:
        if explicit not in SUPPORTED_HARDWARE:
            raise ValidationError(
                f"{context}.hardware invalid: {explicit!r}; "
                f"expected one of {sorted(SUPPORTED_HARDWARE)}"
            )
        return str(explicit)
    prec = _normalize_precision(var_cfg.get("precision"), context=context)
    if _810E_PRECISION_RE.fullmatch(prec):
        return "zhenwu_810e"
    return "zhenwu_m890"


def _validate_hardware_precision(
    *,
    hardware: str,
    precision: Any,
    context: str,
    explicit_hardware: str | None = None,
) -> None:
    if hardware not in SUPPORTED_HARDWARE:
        raise ValidationError(
            f"{context}: unknown hardware {hardware!r}; "
            f"expected one of {sorted(SUPPORTED_HARDWARE)}"
        )
    prec = _normalize_precision(precision, context=context)
    if prec == "bf16":
        return
    if hardware == "zhenwu_m890":
        if not _M890_PRECISION_RE.fullmatch(prec):
            raise ValidationError(
                f"{context}: hardware 'zhenwu_m890' only allows bf16 or mxfp4/fp4/fp8 "
                f"precision variants, got {prec!r}"
            )
    elif hardware == "zhenwu_810e":
        explicit_mxfp4 = explicit_hardware == hardware and prec in {
            "mxfp4",
            "mxfp4_fp8",
        }
        if not _810E_PRECISION_RE.fullmatch(prec) and not explicit_mxfp4:
            raise ValidationError(
                f"{context}: hardware 'zhenwu_810e' only allows bf16 or int8 precision "
                f"variants, w4a16 variants, or explicitly bound mxfp4/mxfp4_fp8, got {prec!r}"
            )


def _iter_variant_preset_targets(
    recipe: Mapping[str, Any], *, context: str
) -> list[tuple[str, str | None, str]]:
    """Return deterministic ``(variant, preset, hardware)`` expansion tuples."""
    variants_blk = recipe.get("variants", {})
    presets_blk = recipe.get("presets", {})
    targets: list[tuple[str, str | None, str]] = []
    for vname, vcfg in variants_blk.items():
        vctx = f"{context}.variants.{vname}"
        compat_hw = _variant_compatible_hardware(vcfg, context=vctx)
        default_hw = _infer_variant_hardware(vcfg, context=vctx)
        baseline_hws = [default_hw] + [
            hw for hw in sorted(compat_hw) if hw != default_hw
        ]
        for hw in baseline_hws:
            targets.append((vname, None, hw))
        for pname, pcfg in presets_blk.items():
            if pcfg.get("variants") is not None and vname not in pcfg["variants"]:
                continue
            preset_hw = pcfg.get("hardware")
            if preset_hw is not None:
                if preset_hw not in compat_hw:
                    continue
                targets.append((vname, pname, str(preset_hw)))
            else:
                for hw in baseline_hws:
                    targets.append((vname, pname, hw))
    return targets


def _validate_topology_block(
    topo: Any,
    *,
    context: str,
    allow_role: bool = False,
    expected_role: str | None = None,
) -> dict[str, Any]:
    allowed = {"kind", "nodes", "devices_per_node"}
    if allow_role:
        allowed = allowed | {"role"}
    checked = _check_keys(
        topo,
        allowed=allowed,
        required={"kind", "nodes", "devices_per_node"},
        context=context,
    )
    kind = checked["kind"]
    if (
        not isinstance(kind, str)
        or kind not in {"single_node", "pd_disagg"} | _MULTI_NODE_KINDS
    ):
        raise ValidationError(f"{context}.kind invalid: {kind!r}")
    nodes = checked["nodes"]
    devices = checked["devices_per_node"]
    if type(nodes) is not int or nodes <= 0:
        raise ValidationError(f"{context}.nodes must be positive int")
    if type(devices) is not int or devices <= 0:
        raise ValidationError(f"{context}.devices_per_node must be positive int")
    if kind == "single_node" and nodes != 1:
        raise ValidationError(
            f"{context}: single_node topology requires nodes=1, got {nodes}"
        )
    if kind in _MULTI_NODE_KINDS and nodes < 2:
        raise ValidationError(
            f"{context}: {kind} topology requires nodes >= 2, got {nodes}"
        )
    if "role" in checked:
        if kind != "pd_disagg":
            raise ValidationError(
                f"{context}.role is only allowed for pd_disagg topology"
            )
        if checked["role"] not in {"prefill", "decode"}:
            raise ValidationError(
                f"{context}.role must be 'prefill' or 'decode', got {checked['role']!r}"
            )
        if expected_role is not None and checked["role"] != expected_role:
            raise ValidationError(
                f"{context}.role must be {expected_role!r}, got {checked['role']!r}"
            )
    return checked


def _find_placeholders_in_obj(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, str):
        found.update(_PLACEHOLDER_RE.findall(obj))
    elif isinstance(obj, list):
        for elem in obj:
            found.update(_find_placeholders_in_obj(elem))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.update(_find_placeholders_in_obj(k))
            found.update(_find_placeholders_in_obj(v))
    return found


def _extract_placeholders_from_flags_and_env(
    flags: Sequence[str], server_env: Mapping[str, str]
) -> set[str]:
    found: set[str] = set()
    for flag, val, _ in _parse_flag_entries(list(flags)):
        if val is None:
            continue
        if flag in JSON_FLAGS:
            found.update(_find_placeholders_in_obj(json.loads(val)))
        else:
            found.update(_PLACEHOLDER_RE.findall(val))
    for val in server_env.values():
        found.update(_PLACEHOLDER_RE.findall(val))
    return found


def _build_placeholder_table(
    values: Mapping[str, Any] | None = None,
) -> dict[str, tuple[str, Any]]:
    table = dict(TOPOLOGY_PLACEHOLDERS)
    if values is not None:
        unknown = sorted(set(values) - set(TOPOLOGY_PLACEHOLDERS))
        if unknown:
            raise ValidationError(
                f"unknown topology placeholder override(s): {', '.join(unknown)}"
            )
        for name, raw in values.items():
            table[name] = (str(raw), raw)
    return table


def _substitute_placeholders_in_str(
    text: str, table: Mapping[str, tuple[str, Any]] = TOPOLOGY_PLACEHOLDERS
) -> str:
    def _repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in table:
            raise ValidationError(f"unknown topology placeholder '{{{name}}}'")
        return table[name][0]

    return _PLACEHOLDER_RE.sub(_repl, text)


def _substitute_placeholders_in_json_obj(
    obj: Any, table: Mapping[str, tuple[str, Any]] = TOPOLOGY_PLACEHOLDERS
) -> Any:
    if isinstance(obj, str):
        exact = _PLACEHOLDER_RE.fullmatch(obj)
        if exact:
            name = exact.group(1)
            if name not in table:
                raise ValidationError(f"unknown topology placeholder '{{{name}}}'")
            return table[name][1]
        return _substitute_placeholders_in_str(obj, table)
    if isinstance(obj, list):
        return [_substitute_placeholders_in_json_obj(elem, table) for elem in obj]
    if isinstance(obj, dict):
        return {
            _substitute_placeholders_in_str(
                str(k), table
            ): _substitute_placeholders_in_json_obj(v, table)
            for k, v in obj.items()
        }
    return obj


def substitute_validation_placeholders(
    flags: Sequence[str],
    server_env: Mapping[str, str] | None = None,
    *,
    values: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Substitute topology placeholders with valid dummy or caller-supplied values."""
    table = _build_placeholder_table(values)
    sub_entries: list[tuple[str, str | None, bool]] = []
    for flag, val, has_eq in _parse_flag_entries(list(flags)):
        if val is None:
            sub_entries.append((flag, None, has_eq))
        elif flag in JSON_FLAGS:
            parsed = json.loads(val)
            substituted = _substitute_placeholders_in_json_obj(parsed, table)
            encoded = json.dumps(substituted, separators=(",", ":"), sort_keys=True)
            sub_entries.append((flag, encoded, has_eq))
        else:
            sub_entries.append(
                (flag, _substitute_placeholders_in_str(val, table), has_eq)
            )
    sub_env = {
        str(k): _substitute_placeholders_in_str(str(v), table)
        for k, v in (server_env or {}).items()
    }
    return _render_entries(sub_entries), sub_env


def _validate_port_value(raw: str, *, context: str) -> None:
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValidationError(
            f"{context}: port must be an integer in [1, 65535], got {raw!r}"
        ) from exc
    if not 1 <= port <= 65535:
        raise ValidationError(f"{context}: port must be in [1, 65535], got {port}")


def _parse_mooncake_host_port(address: str, *, context: str) -> tuple[str, int]:
    """Parse ``host:port`` or ``[ipv6]:port`` matching pinned vLLM ``split_host_port``."""
    if not address or any(ch.isspace() for ch in address) or "/" in address:
        raise ValidationError(
            f"{context}: bootstrap_server_address must be 'host:port' or '[ipv6]:port' "
            f"(no scheme, path, or whitespace), got {address!r}"
        )
    if address.startswith("["):
        if "]" not in address:
            raise ValidationError(
                f"{context}: bootstrap_server_address has unclosed IPv6 bracket: {address!r}"
            )
        host_part, rest = address.rsplit("]", 1)
        host = host_part[1:]
        if not host or "[" in host or "]" in host or not rest.startswith(":"):
            raise ValidationError(
                f"{context}: bootstrap_server_address must be '[ipv6]:port', got {address!r}"
            )
        port_raw = rest[1:]
        if ":" in port_raw:
            raise ValidationError(
                f"{context}: bootstrap_server_address must be '[ipv6]:port', got {address!r}"
            )
    else:
        parts = address.split(":")
        if len(parts) != 2:
            raise ValidationError(
                f"{context}: bootstrap_server_address must be 'host:port', got {address!r}"
            )
        host, port_raw = parts
    if not host:
        raise ValidationError(
            f"{context}: bootstrap_server_address requires non-empty host, got {address!r}"
        )
    _validate_port_value(port_raw, context=context)
    return host, int(port_raw)


def _parse_pos_int_flag(flag_name: str, raw: str | None, *, context: str) -> int | None:
    if raw is None:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValidationError(
            f"{context}: {flag_name} must be a positive int, got {raw!r}"
        ) from exc
    if val <= 0:
        raise ValidationError(
            f"{context}: {flag_name} must be a positive int, got {raw!r}"
        )
    return val


def _effective_bool_flag(
    entries: Sequence[tuple[str, str | None, bool]],
    pos_flag: str,
    neg_flags: Sequence[str] = (),
    *,
    default: bool = False,
    context: str,
) -> bool:
    neg_set = set(neg_flags)
    state = default
    for flag, val, _ in entries:
        if flag == pos_flag:
            if val is not None:
                raise ValidationError(
                    f"{context}: boolean flag {flag} does not accept a value, got {val!r}"
                )
            state = True
        elif flag in neg_set:
            if val is not None:
                raise ValidationError(
                    f"{context}: boolean flag {flag} does not accept a value, got {val!r}"
                )
            state = False
    return state


def _reject_dotted_cli_flags(
    entries: Sequence[tuple[str, str | None, bool]], *, context: str
) -> None:
    for flag, _val, _ in entries:
        if flag.startswith("-") and "." in flag:
            root_flag = flag.split(".", 1)[0]
            raise ValidationError(
                f"{context}: dotted CLI flag {flag!r} is unsupported in ppu-serving/v1; "
                f"specify a single complete JSON object for {root_flag}"
            )


def _parse_device_ids_flag(raw: str | None, *, context: str) -> list[int | str]:
    """Parse ``--device-ids`` CSV tokens matching pinned ``EngineArgs`` CLI type."""
    if raw is None or not raw.strip():
        raise ValidationError(
            f"{context}: --device-ids requires comma-separated device indices or UUIDs"
        )
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValidationError(
            f"{context}: --device-ids contains an empty entry: {raw!r}"
        )
    parsed: list[int | str] = []
    for part in parts:
        if part.isdigit():
            parsed.append(int(part))
        elif part.startswith("-") and part[1:].isdigit():
            raise ValidationError(
                f"{context}: --device-ids integer index must be >= 0, got {part!r}"
            )
        else:
            parsed.append(part)
    return parsed


def _check_device_slice_uniform_type(
    items: Sequence[int | str], *, context: str
) -> None:
    has_int = any(type(item) is int for item in items)
    has_str = any(type(item) is str for item in items)
    if has_int and has_str:
        raise ValidationError(
            f"{context}: --device-ids cannot mix integer device indices and UUID strings: {list(items)!r}"
        )


def _known_visible_device_tokens(
    effective_env: Mapping[str, str],
) -> tuple[list[str] | None, bool]:
    if "CUDA_VISIBLE_DEVICES" not in effective_env:
        return None, False
    cvd_raw = effective_env["CUDA_VISIBLE_DEVICES"].strip()
    if cvd_raw == "":
        return [], False
    if cvd_raw in {"-1", "void", "none", "NoDevFiles"}:
        return [], True
    return [tok.strip() for tok in cvd_raw.split(",") if tok.strip()], False


def _validate_topology_flag_and_placeholder_wiring(
    flags: Sequence[str],
    server_env: Mapping[str, Any],
    *,
    topo_kind: str,
    topo_nodes: int,
    context: str,
) -> set[str]:
    """Validate topology-specific launch flags and consuming-flag placeholder wiring."""
    str_env = {str(k): str(v) for k, v in server_env.items()}
    entries = _parse_flag_entries(list(flags))
    _reject_dotted_cli_flags(entries, context=context)
    flag_names = {name for name, _, _ in entries}
    placeholders = _extract_placeholders_from_flags_and_env(flags, str_env)
    unknown = sorted(placeholders - set(TOPOLOGY_PLACEHOLDERS))
    if unknown:
        raise ValidationError(
            f"{context}: unknown topology placeholder(s): {', '.join(unknown)}"
        )

    if topo_kind == "single_node":
        if placeholders:
            raise ValidationError(
                f"{context}: single_node topology must not contain placeholders: "
                f"{', '.join(sorted(placeholders))}"
            )
        bad_mn = sorted(flag_names & MULTI_NODE_LAUNCH_FLAGS)
        if bad_mn:
            raise ValidationError(
                f"{context}: single_node topology must not set multi-node flag(s): "
                f"{', '.join(bad_mn)}"
            )
        if "--kv-transfer-config" in flag_names:
            raise ValidationError(
                f"{context}: single_node topology must not set --kv-transfer-config; "
                f"declare paired pd_disagg presets instead"
            )
    elif topo_kind in _MULTI_NODE_KINDS:
        if "--kv-transfer-config" in flag_names:
            raise ValidationError(
                f"{context}: {topo_kind} topology must not set --kv-transfer-config; "
                f"use paired pd_disagg presets instead"
            )
        bad_pd_ph = sorted(placeholders & _PD_DISAGG_PLACEHOLDERS)
        if bad_pd_ph:
            raise ValidationError(
                f"{context}: {topo_kind} topology must not contain pd_disagg placeholder(s): "
                f"{', '.join(bad_pd_ph)}"
            )
    elif topo_kind == "pd_disagg" and topo_nodes == 1:
        bad_mn_ph = sorted(placeholders & _MULTI_NODE_PLACEHOLDERS)
        if bad_mn_ph:
            raise ValidationError(
                f"{context}: single-node pd_disagg topology must not contain multi-node "
                f"placeholder(s): {', '.join(bad_mn_ph)}"
            )
        bad_mn = sorted(flag_names & MULTI_NODE_LAUNCH_FLAGS)
        if bad_mn:
            raise ValidationError(
                f"{context}: single-node pd_disagg topology must not set multi-node flag(s): "
                f"{', '.join(bad_mn)}"
            )

    for flag, val, _ in entries:
        if val is None:
            continue
        ph_in_flag = (
            _find_placeholders_in_obj(json.loads(val))
            if flag in JSON_FLAGS
            else set(_PLACEHOLDER_RE.findall(val))
        )
        if "node_rank" in ph_in_flag and flag not in _NODE_RANK_ALLOWED_FLAGS:
            raise ValidationError(
                f"{context}: placeholder '{{node_rank}}' is only valid in --node-rank, "
                f"--data-parallel-rank, or --data-parallel-start-rank (found in {flag})"
            )
        if "master_addr" in ph_in_flag and flag not in _MASTER_ADDR_ALLOWED_FLAGS:
            raise ValidationError(
                f"{context}: placeholder '{{master_addr}}' is only valid in --master-addr, "
                f"--data-parallel-address, or env VLLM_DP_MASTER_IP (found in {flag})"
            )
        if "master_port" in ph_in_flag and flag not in _MASTER_PORT_ALLOWED_FLAGS:
            raise ValidationError(
                f"{context}: placeholder '{{master_port}}' is only valid in --master-port, "
                f"--data-parallel-rpc-port, or env VLLM_DP_MASTER_PORT (found in {flag})"
            )

    for env_key, env_val in str_env.items():
        ph_in_env = set(_PLACEHOLDER_RE.findall(env_val))
        if "node_rank" in ph_in_env:
            raise ValidationError(
                f"{context}: placeholder '{{node_rank}}' is only valid in --node-rank, "
                f"--data-parallel-rank, or --data-parallel-start-rank (found in env {env_key})"
            )
        if "master_addr" in ph_in_env and env_key not in _MASTER_ADDR_ALLOWED_ENV:
            raise ValidationError(
                f"{context}: placeholder '{{master_addr}}' is only valid in --master-addr, "
                f"--data-parallel-address, or env VLLM_DP_MASTER_IP (found in env {env_key})"
            )
        if "master_port" in ph_in_env and env_key not in _MASTER_PORT_ALLOWED_ENV:
            raise ValidationError(
                f"{context}: placeholder '{{master_port}}' is only valid in --master-port, "
                f"--data-parallel-rpc-port, or env VLLM_DP_MASTER_PORT (found in env {env_key})"
            )

    if topo_nodes > 1:
        topo_label = "multi-node pd_disagg" if topo_kind == "pd_disagg" else topo_kind
        missing = sorted(MULTI_NODE_REQUIRED_PLACEHOLDERS - placeholders)
        if missing:
            raise ValidationError(
                f"{context}: {topo_label} topology missing required placeholder(s): "
                f"{', '.join(missing)}"
            )
        nnodes_raw = _flag_value(entries, "--nnodes")
        if nnodes_raw is None:
            raise ValidationError(
                f"{context}: {topo_kind} topology (nodes={topo_nodes}) requires "
                f"--nnodes matching topology.nodes ({topo_nodes})"
            )
        try:
            nnodes_val = int(nnodes_raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: --nnodes must be an integer, got {nnodes_raw!r}"
            ) from exc
        if nnodes_val != topo_nodes:
            raise ValidationError(
                f"{context}: --nnodes ({nnodes_val}) must match topology.nodes ({topo_nodes})"
            )

        master_addr_raw = _flag_value(entries, "--master-addr")
        if master_addr_raw is None or "{master_addr}" not in master_addr_raw:
            raise ValidationError(
                f"{context}: {topo_kind} topology (nodes={topo_nodes}) requires "
                f"--master-addr wiring '{{master_addr}}'"
            )
        dp_addr_raw = _flag_value(entries, "--data-parallel-address")
        if dp_addr_raw is not None and "{master_addr}" not in dp_addr_raw:
            raise ValidationError(
                f"{context}: --data-parallel-address must wire '{{master_addr}}' on multi-node topology"
            )

        node_rank_raw = _flag_value(entries, "--node-rank")
        if node_rank_raw is None or "{node_rank}" not in node_rank_raw:
            raise ValidationError(
                f"{context}: {topo_kind} topology (nodes={topo_nodes}) requires "
                f"--node-rank wiring '{{node_rank}}'"
            )
        resolved_node_ranks: list[int] = []
        for node_idx in range(topo_nodes):
            sub_rank = _substitute_placeholders_in_str(
                node_rank_raw, _build_placeholder_table({"node_rank": node_idx})
            )
            try:
                resolved_node_ranks.append(int(sub_rank))
            except ValueError as exc:
                raise ValidationError(
                    f"{context}: --node-rank must resolve to an integer, got {sub_rank!r}"
                ) from exc
        if resolved_node_ranks != list(range(topo_nodes)):
            raise ValidationError(
                f"{context}: --node-rank template {node_rank_raw!r} must resolve to "
                f"{list(range(topo_nodes))}, got {resolved_node_ranks}"
            )

    return placeholders


def _eval_single_node_parallel_dp_and_frontend(
    entries: list[tuple[str, str | None, bool]],
    server_env: Mapping[str, Any],
    *,
    topo_nodes: int,
    node_idx: int,
    context: str,
    base_env: Mapping[str, str] | None = None,
    http_port: int = 9985,
    topo_devices_per_node: int | None = None,
) -> tuple[tuple[int, int, int, int | None, int, bool, str, int], tuple[int, ...]]:
    """Evaluate per-node parallelism, LB mode, frontend contract, and DP rank slice."""
    _reject_dotted_cli_flags(entries, context=context)
    effective_env: dict[str, str] = dict(os.environ if base_env is None else base_env)
    effective_env.update({k: str(v) for k, v in server_env.items()})

    cli_dp_val = (
        _parse_pos_int_flag(
            "--data-parallel-size",
            _flag_value(entries, "--data-parallel-size"),
            context=context,
        )
        or 1
    )
    tp_val = (
        _parse_pos_int_flag(
            "--tensor-parallel-size",
            _flag_value(entries, "--tensor-parallel-size"),
            context=context,
        )
        or 1
    )
    pp_val = (
        _parse_pos_int_flag(
            "--pipeline-parallel-size",
            _flag_value(entries, "--pipeline-parallel-size"),
            context=context,
        )
        or 1
    )
    pcp_val = (
        _parse_pos_int_flag(
            "--prefill-context-parallel-size",
            _flag_value(entries, "--prefill-context-parallel-size"),
            context=context,
        )
        or 1
    )
    world_within_dp = tp_val * pp_val * pcp_val
    cli_world = cli_dp_val * world_within_dp

    dist_exec_backend = _flag_value(entries, "--distributed-executor-backend")
    if dist_exec_backend is not None:
        allowed_exec = {"mp", "ray", "uni"} if topo_nodes == 1 else {"mp", "uni"}
        if dist_exec_backend not in allowed_exec:
            raise ValidationError(
                f"{context}: --distributed-executor-backend must be one of "
                f"{sorted(allowed_exec)} for nodes={topo_nodes}, got {dist_exec_backend!r}"
            )
        if dist_exec_backend == "uni" and world_within_dp > 1:
            raise ValidationError(
                f"{context}: --distributed-executor-backend 'uni' requires per-replica "
                f"world size 1, got {world_within_dp}"
            )

    dpl_explicit = _parse_pos_int_flag(
        "--data-parallel-size-local",
        _flag_value(entries, "--data-parallel-size-local"),
        context=context,
    )
    if dpl_explicit is not None and dpl_explicit > cli_dp_val:
        raise ValidationError(
            f"{context}: --data-parallel-size-local ({dpl_explicit}) "
            f"cannot exceed --data-parallel-size ({cli_dp_val})"
        )
    dpl_val: int | None = dpl_explicit

    dp_rank_raw = _flag_value(entries, "--data-parallel-rank")
    dp_rank_explicit_val: int | None = None
    if dp_rank_raw is not None:
        try:
            dp_rank_explicit_val = int(dp_rank_raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: --data-parallel-rank must be an integer, got {dp_rank_raw!r}"
            ) from exc
        if not 0 <= dp_rank_explicit_val < cli_dp_val:
            raise ValidationError(
                f"{context}: --data-parallel-rank must be in [0, {cli_dp_val - 1}], "
                f"got {dp_rank_explicit_val}"
            )
    dp_rank_val: int | None = dp_rank_explicit_val

    dp_start_rank_raw = _flag_value(entries, "--data-parallel-start-rank")
    dp_start_rank_val: int | None = None
    if dp_start_rank_raw is not None:
        try:
            dp_start_rank_val = int(dp_start_rank_raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: --data-parallel-start-rank must be an integer, got {dp_start_rank_raw!r}"
            ) from exc

    dp_backend = _flag_value(entries, "--data-parallel-backend") or "mp"
    if dp_backend not in {"mp", "ray"}:
        raise ValidationError(
            f"{context}: --data-parallel-backend must be 'mp' or 'ray', got {dp_backend!r}"
        )

    ext_lb_flag = _effective_bool_flag(
        entries,
        "--data-parallel-external-lb",
        ("--no-data-parallel-external-lb",),
        default=False,
        context=context,
    )
    hybrid_lb_flag = _effective_bool_flag(
        entries,
        "--data-parallel-hybrid-lb",
        ("--no-data-parallel-hybrid-lb",),
        default=False,
        context=context,
    )
    multi_port_ext_lb = _effective_bool_flag(
        entries,
        "--data-parallel-multi-port-external-lb",
        ("--no-data-parallel-multi-port-external-lb",),
        default=False,
        context=context,
    )
    grpc = _effective_bool_flag(entries, "--grpc", (), default=False, context=context)
    headless = _effective_bool_flag(
        entries, "--headless", (), default=False, context=context
    )
    tokens_only = _effective_bool_flag(
        entries,
        "--tokens-only",
        ("--no-tokens-only",),
        default=False,
        context=context,
    )
    _effective_bool_flag(
        entries,
        "--skip-tokenizer-init",
        ("--no-skip-tokenizer-init",),
        default=False,
        context=context,
    )

    ssl_keyfile_present = any(flag == "--ssl-keyfile" for flag, _, _ in entries)
    ssl_certfile_present = any(flag == "--ssl-certfile" for flag, _, _ in entries)
    ssl_ca_present = any(flag == "--ssl-ca-certs" for flag, _, _ in entries)
    ssl_keyfile = _flag_value(entries, "--ssl-keyfile")
    ssl_certfile = _flag_value(entries, "--ssl-certfile")
    ssl_ca_certs = _flag_value(entries, "--ssl-ca-certs")
    if ssl_keyfile_present and (ssl_keyfile is None or not ssl_keyfile.strip()):
        raise ValidationError(f"{context}: --ssl-keyfile requires a non-empty path")
    if ssl_certfile_present and (ssl_certfile is None or not ssl_certfile.strip()):
        raise ValidationError(f"{context}: --ssl-certfile requires a non-empty path")
    if ssl_ca_present and (ssl_ca_certs is None or not ssl_ca_certs.strip()):
        raise ValidationError(f"{context}: --ssl-ca-certs requires a non-empty path")

    device_ids_present = any(flag == "--device-ids" for flag, _, _ in entries)
    device_ids_raw = _flag_value(entries, "--device-ids")
    parsed_device_ids = (
        _parse_device_ids_flag(device_ids_raw, context=context)
        if device_ids_present
        else None
    )
    cvd_tokens, cvd_disabled = _known_visible_device_tokens(effective_env)
    known_visible = len(cvd_tokens) if cvd_tokens is not None else None
    cvd_enumerates_uuids = cvd_disabled or (
        bool(cvd_tokens) and all(not tok.lstrip("-").isdigit() for tok in cvd_tokens)
    )
    cvd_token_set = set(cvd_tokens) if cvd_tokens is not None else set()

    runner_present = any(flag == "--runner" for flag, _, _ in entries)
    runner_val = _flag_value(entries, "--runner")
    if runner_present and (
        runner_val is None or runner_val not in _ALLOWED_RUNNER_MODES
    ):
        raise ValidationError(
            f"{context}: --runner must be one of {sorted(_ALLOWED_RUNNER_MODES)}, got {runner_val!r}"
        )
    convert_present = any(flag == "--convert" for flag, _, _ in entries)
    convert_val = _flag_value(entries, "--convert")
    if convert_present and (
        convert_val is None or convert_val not in _ALLOWED_CONVERT_MODES
    ):
        raise ValidationError(
            f"{context}: --convert must be one of {sorted(_ALLOWED_CONVERT_MODES)}, got {convert_val!r}"
        )

    sup_port_present = any(
        flag == "--data-parallel-supervisor-port" for flag, _, _ in entries
    )
    sup_port_raw = _flag_value(entries, "--data-parallel-supervisor-port")
    supervisor_port = 9256
    if sup_port_present:
        if sup_port_raw is None:
            raise ValidationError(
                f"{context}: --data-parallel-supervisor-port must be an integer"
            )
        _validate_port_value(
            sup_port_raw, context=f"{context}.--data-parallel-supervisor-port"
        )
        supervisor_port = int(sup_port_raw)

    grpc_port_present = any(flag == "--grpc-port" for flag, _, _ in entries)
    grpc_port_raw = _flag_value(entries, "--grpc-port")
    if grpc_port_present:
        if grpc_port_raw is None:
            raise ValidationError(f"{context}: --grpc-port must be an integer")
        try:
            grpc_port_val = int(grpc_port_raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: --grpc-port must be an integer, got {grpc_port_raw!r}"
            ) from exc
        if not 0 <= grpc_port_val <= 65535:
            raise ValidationError(
                f"{context}: --grpc-port must be between 0 and 65535, got {grpc_port_val}"
            )
        if grpc:
            raise ValidationError(
                f"{context}: --grpc and --grpc-port are mutually exclusive"
            )
        raise ValidationError(
            f"{context}: --grpc-port requires VLLM_USE_RUST_FRONTEND=1 vllm serve "
            f"(unsupported in ppu-serving/v1 recipes)"
        )

    auto_tool_choice = _effective_bool_flag(
        entries,
        "--enable-auto-tool-choice",
        ("--disable-auto-tool-choice", "--no-enable-auto-tool-choice"),
        default=False,
        context=context,
    )
    tool_call_parser = _flag_value(entries, "--tool-call-parser")
    if auto_tool_choice and (tool_call_parser is None or not tool_call_parser.strip()):
        raise ValidationError(
            f"{context}: --enable-auto-tool-choice requires --tool-call-parser"
        )

    asc_present = any(flag == "--api-server-count" for flag, _, _ in entries)
    asc_raw = _flag_value(entries, "--api-server-count")
    asc_explicit: int | None = None
    if asc_present:
        if asc_raw is None:
            raise ValidationError(f"{context}: --api-server-count must be an integer")
        try:
            asc_explicit = int(asc_raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: --api-server-count must be an integer, got {asc_raw!r}"
            ) from exc
        if asc_explicit < 0:
            raise ValidationError(
                f"{context}: --api-server-count must be >= 0, got {asc_explicit}"
            )
    if headless and asc_explicit is not None and asc_explicit > 0:
        raise ValidationError(
            f"{context}: --api-server-count={asc_explicit} cannot be used with --headless"
        )

    uds_present = any(flag == "--uds" for flag, _, _ in entries)
    uds_raw = _flag_value(entries, "--uds")
    if uds_present and (uds_raw is None or not uds_raw.strip()):
        raise ValidationError(f"{context}: --uds requires a non-empty socket path")

    hybrid_lb = hybrid_lb_flag
    if headless and hybrid_lb:
        raise ValidationError(
            f"{context}: --data-parallel-hybrid-lb is not applicable in --headless mode"
        )

    serve_ext_lb = ext_lb_flag or (dp_rank_explicit_val is not None)
    if not hybrid_lb_flag and not multi_port_ext_lb:
        serve_hybrid_lb = dp_start_rank_val is not None
        serve_multi_port = False
    else:
        serve_hybrid_lb = hybrid_lb_flag
        serve_multi_port = multi_port_ext_lb
    if sum([serve_multi_port, serve_ext_lb, serve_hybrid_lb]) > 1:
        raise ValidationError(
            f"{context}: cannot use more than one data parallel load balancing mode "
            f"(multi-port external, external, or hybrid)"
        )

    if serve_multi_port:
        if bool(ssl_keyfile) != bool(ssl_certfile):
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb requires "
                f"--ssl-keyfile and --ssl-certfile to be provided together"
            )
        if grpc or uds_present:
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb cannot be combined with --grpc or --uds"
            )
        if headless or (asc_explicit is not None and asc_explicit != 1):
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb requires --api-server-count=1 and cannot use --headless"
            )
        if cli_dp_val < 2:
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb requires --data-parallel-size >= 2, got {cli_dp_val}"
            )
        if dpl_explicit is None or dpl_explicit < 2:
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb requires explicit --data-parallel-size-local >= 2"
            )
        if cli_dp_val % dpl_explicit != 0:
            raise ValidationError(
                f"{context}: --data-parallel-size ({cli_dp_val}) must be divisible by "
                f"--data-parallel-size-local ({dpl_explicit})"
            )
        last_child_port = http_port + dpl_explicit - 1
        if http_port < 1 or last_child_port > 65535:
            raise ValidationError(
                f"{context}: multi-port child rank ports [{http_port}, {last_child_port}] "
                f"exceed valid TCP port range [1, 65535]"
            )
        if http_port <= supervisor_port <= last_child_port:
            raise ValidationError(
                f"{context}: --data-parallel-supervisor-port ({supervisor_port}) overlaps with "
                f"child rank ports [{http_port}, {last_child_port}]"
            )
        sup_start_rank = (
            dp_start_rank_val
            if dp_start_rank_val is not None
            else node_idx * dpl_explicit
        )
        if sup_start_rank < 0 or sup_start_rank + dpl_explicit > cli_dp_val:
            raise ValidationError(
                f"{context}: multi-port supervised ranks [{sup_start_rank}, "
                f"{sup_start_rank + dpl_explicit - 1}] exceed --data-parallel-size ({cli_dp_val})"
            )
        slice_width = tp_val * pp_val
        child_local_world_size = tp_val * pp_val * pcp_val
        if slice_width < child_local_world_size:
            raise ValidationError(
                f"{context}: --data-parallel-multi-port-external-lb slices "
                f"TP*PP={slice_width} device(s) per child, which is smaller than "
                f"child local_world_size TP*PP*PCP={child_local_world_size} "
                f"(prefill_context_parallel_size={pcp_val})"
            )
        effective_device_ids: list[int | str] = (
            parsed_device_ids
            if parsed_device_ids is not None
            else list(range(dpl_explicit * slice_width))
        )
        seen_child_devs: dict[tuple[str, int | str], int] = {}
        for local_rank in range(dpl_explicit):
            start_idx = local_rank * slice_width
            end_idx = start_idx + slice_width
            child_slice = effective_device_ids[start_idx:end_idx]
            if len(child_slice) < slice_width:
                raise ValidationError(
                    f"{context}: --device-ids provides {len(effective_device_ids)} device(s), "
                    f"but multi-port child rank {local_rank} requires slice [{start_idx}:{end_idx}] "
                    f"of width TP*PP={slice_width} (need at least {dpl_explicit * slice_width})"
                )
            _check_device_slice_uniform_type(
                child_slice,
                context=f"{context} (multi-port child rank {local_rank})",
            )
            if len(set(child_slice)) != len(child_slice):
                raise ValidationError(
                    f"{context}: --device-ids slice {child_slice} for multi-port child rank "
                    f"{local_rank} contains duplicate device IDs"
                )
            for dev in child_slice:
                if (
                    type(dev) is int
                    and known_visible is not None
                    and not (0 <= dev < known_visible)
                ):
                    source_desc = (
                        "--device-ids index"
                        if parsed_device_ids is not None
                        else f"implicit multi-port child rank {local_rank} device index"
                    )
                    raise ValidationError(
                        f"{context}: {source_desc} {dev} out of range for "
                        f"{known_visible} visible device(s)"
                    )
                if (
                    type(dev) is str
                    and cvd_enumerates_uuids
                    and dev not in cvd_token_set
                ):
                    raise ValidationError(
                        f"{context}: --device-ids UUID {dev!r} is not visible in CUDA_VISIBLE_DEVICES"
                    )
                if (
                    type(dev) is int
                    and cvd_tokens is not None
                    and 0 <= dev < len(cvd_tokens)
                ):
                    mapped_tok = cvd_tokens[dev]
                    canon_dev: tuple[str, int | str] = (
                        ("int", int(mapped_tok))
                        if mapped_tok.isdigit()
                        else ("uuid", mapped_tok)
                    )
                elif type(dev) is int:
                    canon_dev = ("int", dev)
                else:
                    canon_dev = ("uuid", dev)
                if canon_dev in seen_child_devs:
                    raise ValidationError(
                        f"{context}: --device-ids reuses device {dev!r} across local DP child "
                        f"ranks ({seen_child_devs[canon_dev]} and {local_rank})"
                    )
                seen_child_devs[canon_dev] = local_rank
    elif ssl_keyfile and not ssl_certfile:
        raise ValidationError(
            f"{context}: --ssl-keyfile requires --ssl-certfile "
            f"(ordinary vllm serve also accepts a combined PEM via --ssl-certfile alone)"
        )

    if topo_nodes > 1 and dp_backend != "mp":
        raise ValidationError(
            f"{context}: multi-node topology (nodes={topo_nodes}) requires "
            f"--data-parallel-backend mp, got {dp_backend!r}"
        )

    inferred_dp_rank = 0
    if topo_nodes > 1:
        if cli_world % topo_nodes != 0:
            raise ValidationError(
                f"{context}: topology.nodes ({topo_nodes}) must evenly divide effective "
                f"vLLM world size ({cli_world})"
            )
        local_world = cli_world // topo_nodes
        inferred_dp_rank = (node_idx * local_world) // world_within_dp
        if cli_dp_val > 1 and ext_lb_flag:
            if dp_rank_val is None:
                if topo_nodes % cli_dp_val != 0:
                    raise ValidationError(
                        f"{context}: --node-rank cannot unambiguously identify external "
                        f"data-parallel ranks when --nnodes ({topo_nodes}) is not divisible "
                        f"by --data-parallel-size ({cli_dp_val})"
                    )
                nodes_per_dp_rank = topo_nodes // cli_dp_val
                dp_rank_val = node_idx // nodes_per_dp_rank
        elif dpl_val is None:
            dpl_val = max(local_world // world_within_dp, 1)

    ext_lb = ext_lb_flag or (dp_rank_val is not None)
    if ext_lb:
        if dp_rank_val is None:
            raise ValidationError(
                f"{context}: --data-parallel-external-lb requires --data-parallel-rank when nodes=1"
            )
        if dpl_val not in (None, 1):
            raise ValidationError(
                f"{context}: external data-parallel mode requires --data-parallel-size-local 1 "
                f"or omitted, got {dpl_val}"
            )
        dp_local_val = 1
        hybrid_lb = False
    elif dpl_val is not None:
        dp_local_val = dpl_val
        if dp_start_rank_val is not None and not headless:
            hybrid_lb = True
        if hybrid_lb and dp_local_val == 1:
            ext_lb = True
            hybrid_lb = False
            if dp_rank_val is None:
                dp_rank_val = (
                    dp_start_rank_val
                    if dp_start_rank_val is not None
                    else inferred_dp_rank
                )
        if (
            dp_start_rank_val is not None
            and cli_dp_val > 1
            and not 0 <= dp_start_rank_val < cli_dp_val
        ):
            raise ValidationError(
                f"{context}: --data-parallel-start-rank must be in [0, {cli_dp_val - 1}], "
                f"got {dp_start_rank_val}"
            )
    else:
        if hybrid_lb:
            raise ValidationError(
                f"{context}: --data-parallel-hybrid-lb requires --data-parallel-size-local"
            )
        if (
            dp_backend == "ray"
            and effective_env.get("VLLM_RAY_DP_PACK_STRATEGY", "") == "span"
        ):
            dp_local_val = 1
        else:
            dp_local_val = cli_dp_val

    if cli_dp_val <= 1 and ext_lb:
        raise ValidationError(
            f"{context}: data_parallel_external_lb can only be set when data_parallel_size > 1"
        )
    if not serve_multi_port and parsed_device_ids is not None:
        _check_device_slice_uniform_type(parsed_device_ids, context=context)
        if len(set(parsed_device_ids)) != len(parsed_device_ids):
            raise ValidationError(
                f"{context}: --device-ids contains duplicate device IDs: {parsed_device_ids}"
            )
        expected_local_devs = (
            dp_local_val
            if dist_exec_backend == "ray"
            else (
                max(world_within_dp // topo_nodes, 1)
                if topo_nodes > 1 and world_within_dp > (cli_world // topo_nodes)
                else dp_local_val * world_within_dp
            )
        )
        if len(parsed_device_ids) < expected_local_devs:
            raise ValidationError(
                f"{context}: --device-ids length ({len(parsed_device_ids)}) is smaller than "
                f"local device requirement ({expected_local_devs})"
            )
        if known_visible is not None:
            for dev in parsed_device_ids:
                if type(dev) is int and not (0 <= dev < known_visible):
                    raise ValidationError(
                        f"{context}: --device-ids index {dev} out of range for "
                        f"{known_visible} visible device(s)"
                    )
        if dist_exec_backend != "ray" and cvd_enumerates_uuids:
            for dev in parsed_device_ids[:expected_local_devs]:
                if type(dev) is str and dev not in cvd_token_set:
                    raise ValidationError(
                        f"{context}: --device-ids UUID {dev!r} is not visible in CUDA_VISIBLE_DEVICES"
                    )

    def _parse_dp_env_int(var_name: str, *, positive: bool = False) -> int:
        raw = effective_env[var_name]
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValidationError(
                f"{context}: environment variable {var_name} must be an integer"
            ) from exc
        if positive and val <= 0:
            raise ValidationError(
                f"{context}: environment variable {var_name} must be a positive integer"
            )
        return val

    # Validate VLLM_DP_* env vars and apply ParallelConfig.__post_init__ fallback when CLI DP == 1
    env_dp_size = (
        _parse_dp_env_int("VLLM_DP_SIZE", positive=True)
        if "VLLM_DP_SIZE" in effective_env
        else 1
    )
    env_dp_rank = (
        _parse_dp_env_int("VLLM_DP_RANK") if "VLLM_DP_RANK" in effective_env else 0
    )
    env_dp_rank_local = (
        _parse_dp_env_int("VLLM_DP_RANK_LOCAL")
        if "VLLM_DP_RANK_LOCAL" in effective_env
        else env_dp_rank
    )
    if "VLLM_DP_MASTER_PORT" in effective_env:
        env_dp_port = _parse_dp_env_int("VLLM_DP_MASTER_PORT")
        if not 0 <= env_dp_port <= 65535:
            raise ValidationError(
                f"{context}: VLLM_DP_MASTER_PORT must be in [0, 65535], got {env_dp_port}"
            )

    if cli_dp_val > 1:
        if "VLLM_DP_SIZE" in server_env and env_dp_size != cli_dp_val:
            raise ValidationError(
                f"{context}: recipe env VLLM_DP_SIZE ({env_dp_size}) conflicts with "
                f"--data-parallel-size ({cli_dp_val})"
            )
        for dead_dp_var in ("VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL"):
            if dead_dp_var in server_env:
                raise ValidationError(
                    f"{context}: recipe env {dead_dp_var} is ignored when "
                    f"--data-parallel-size ({cli_dp_val}) > 1"
                )
        dp_val = cli_dp_val
    else:
        if topo_nodes > 1 and env_dp_size > 1:
            raise ValidationError(
                f"{context}: multi-node topology (nodes={topo_nodes}) requires CLI "
                f"--data-parallel-size rather than VLLM_DP_SIZE={env_dp_size} env fallback"
            )
        dp_val = env_dp_size
        if not 0 <= env_dp_rank < dp_val:
            raise ValidationError(
                f"{context}: VLLM_DP_RANK must be in [0, {dp_val - 1}], got {env_dp_rank}"
            )
        if not 0 <= env_dp_rank_local < dp_local_val:
            raise ValidationError(
                f"{context}: VLLM_DP_RANK_LOCAL ({env_dp_rank_local}) must be in "
                f"[0, {dp_local_val - 1}] for allocated local DP size ({dp_local_val})"
            )

    ppu_count = dp_val * world_within_dp
    if topo_nodes > 1:
        if ppu_count % topo_nodes != 0:
            raise ValidationError(
                f"{context}: topology.nodes ({topo_nodes}) must evenly divide effective "
                f"vLLM world size ({ppu_count})"
            )
        if not ext_lb:
            dp_node_size = dp_val // dp_local_val
            if dp_val % dp_local_val != 0 or topo_nodes % dp_node_size != 0:
                raise ValidationError(
                    f"{context}: topology.nodes ({topo_nodes}) must be divisible by "
                    f"data-parallel node groups ({dp_val} / {dp_local_val})"
                )
            nnodes_within_dp = topo_nodes // dp_node_size
            if world_within_dp % nnodes_within_dp != 0:
                raise ValidationError(
                    f"{context}: per-replica world size ({world_within_dp}) must be divisible "
                    f"by nodes per DP replica ({nnodes_within_dp})"
                )

    if serve_multi_port:
        assert dpl_explicit is not None
        eff_start_rank = (
            dp_start_rank_val
            if dp_start_rank_val is not None
            else node_idx * dpl_explicit
        )
        dp_rank_slice = tuple(range(eff_start_rank, eff_start_rank + dpl_explicit))
    elif ext_lb:
        assert dp_rank_val is not None
        if not 0 <= dp_rank_val < dp_val:
            raise ValidationError(
                f"{context}: effective external DP rank ({dp_rank_val}) must be in [0, {dp_val - 1}]"
            )
        dp_rank_slice = (dp_rank_val,)
    else:
        eff_start_rank = (
            dp_start_rank_val
            if dp_start_rank_val is not None
            else (inferred_dp_rank if topo_nodes > 1 else env_dp_rank)
        )
        expected_node_dpl = (
            max((ppu_count // topo_nodes) // world_within_dp, 1)
            if topo_nodes > 1
            else dp_local_val
        )
        if (
            hybrid_lb
            or dp_start_rank_val is not None
            or dp_local_val <= expected_node_dpl
        ):
            if eff_start_rank < 0 or eff_start_rank + dp_local_val > dp_val:
                raise ValidationError(
                    f"{context}: data-parallel rank slice [{eff_start_rank}, {eff_start_rank + dp_local_val - 1}] "
                    f"exceeds --data-parallel-size ({dp_val})"
                )
            dp_rank_slice = tuple(range(eff_start_rank, eff_start_rank + dp_local_val))
        else:
            dp_rank_slice = ()

    if grpc:
        eff_api_server_count = 0
        frontend_mode = "grpc"
    else:
        if headless:
            eff_api_server_count = 0
        elif asc_explicit is not None:
            eff_api_server_count = asc_explicit
        elif serve_multi_port or serve_ext_lb:
            eff_api_server_count = 1
        elif serve_hybrid_lb:
            eff_api_server_count = dpl_explicit or 1
        else:
            eff_api_server_count = cli_dp_val

        if serve_multi_port:
            frontend_mode = "multi_port_http"
        elif eff_api_server_count < 1:
            frontend_mode = "headless"
        elif uds_present:
            frontend_mode = "uds_http"
        elif tokens_only:
            frontend_mode = "tokens_only"
        else:
            frontend_mode = "http"

    return (
        (
            ppu_count,
            dp_val,
            dp_local_val,
            dpl_explicit,
            world_within_dp,
            ext_lb,
            frontend_mode,
            eff_api_server_count,
        ),
        dp_rank_slice,
    )


def _compute_parallel_dp_and_frontend(
    entries: list[tuple[str, str | None, bool]],
    server_env: Mapping[str, Any],
    *,
    topo_nodes: int,
    context: str,
    base_env: Mapping[str, str] | None = None,
    http_port: int = 9985,
    topo_devices_per_node: int | None = None,
    validate_cluster_layout: bool = True,
) -> tuple[int, int, int, int | None, int, bool, str, int]:
    """Evaluate parallelism, DP layout, and ServeSubcommand frontend across all nodes."""
    raw_flags = _render_entries(entries)
    str_env = {str(k): str(v) for k, v in server_env.items()}
    node_results: list[tuple[int, int, int, int | None, int, bool, str, int]] = []
    node_slices: list[tuple[int, ...]] = []
    for node_idx in range(max(topo_nodes, 1)):
        if topo_nodes > 1:
            sub_flags, sub_env = substitute_validation_placeholders(
                raw_flags, str_env, values={"node_rank": node_idx}
            )
            node_entries = _parse_flag_entries(sub_flags)
            node_env: Mapping[str, Any] = sub_env
        else:
            node_entries = entries
            node_env = server_env
        node_res, node_slice = _eval_single_node_parallel_dp_and_frontend(
            node_entries,
            node_env,
            topo_nodes=topo_nodes,
            node_idx=node_idx,
            context=context,
            base_env=base_env,
            http_port=http_port,
            topo_devices_per_node=topo_devices_per_node,
        )
        node_results.append(node_res)
        node_slices.append(node_slice)

    first_result = node_results[0]
    if topo_nodes > 1 and validate_cluster_layout:
        if all(res[6] == "headless" for res in node_results):
            raise ValidationError(
                f"{context}: multi-node serving recipe (nodes={topo_nodes}) leaves zero active "
                f"API/supervisor entrypoints across all nodes"
            )
        ppu_count_0, dp_val_0, _, _, world_within_dp_0, *_ = first_result
        local_world_0 = ppu_count_0 // topo_nodes
        if world_within_dp_0 > local_world_0:
            if world_within_dp_0 % local_world_0 != 0:
                raise ValidationError(
                    f"{context}: per-replica world size ({world_within_dp_0}) must be a multiple of "
                    f"per-node world size ({local_world_0})"
                )
            nodes_per_replica = world_within_dp_0 // local_world_0
        else:
            nodes_per_replica = 1
        if topo_nodes % nodes_per_replica != 0:
            raise ValidationError(
                f"{context}: topology.nodes ({topo_nodes}) must be divisible by "
                f"nodes per DP replica ({nodes_per_replica})"
            )
        group_slices: list[tuple[int, ...]] = []
        for g_start in range(0, topo_nodes, nodes_per_replica):
            grp = node_slices[g_start : g_start + nodes_per_replica]
            if len(set(grp)) != 1:
                raise ValidationError(
                    f"{context}: cross-node replica group nodes [{g_start}..{g_start + nodes_per_replica - 1}] "
                    f"disagree on DP rank assignment: {grp}"
                )
            group_slices.append(grp[0])
        covered_ranks = [r for sl in group_slices for r in sl]
        if len(covered_ranks) != dp_val_0 or set(covered_ranks) != set(range(dp_val_0)):
            raise ValidationError(
                f"{context}: multi-node DP layout across {topo_nodes} nodes covers ranks "
                f"{covered_ranks}, expected an exact partition of 0..{dp_val_0 - 1}"
            )
    return first_result


def _canonical_kv_connector_dict_spec(
    kv_obj: Mapping[str, Any],
    server_env: Mapping[str, Any],
    *,
    context: str,
    require_role: bool = False,
    is_child: bool = False,
) -> tuple[Any, ...]:
    extra_keys = sorted(set(kv_obj) - _ALLOWED_KV_TRANSFER_CONFIG_KEYS)
    if extra_keys:
        raise ValidationError(
            f"{context}: unexpected KVTransferConfig field(s): {', '.join(extra_keys)}"
        )
    if "engine_id" in kv_obj:
        if is_child:
            raise ValidationError(
                f"{context}: MultiConnector child must not set explicit engine_id; "
                f"MultiConnector forwards the parent engine_id and rejects duplicate 'engine_id'"
            )
        eid = kv_obj["engine_id"]
        if eid is not None and (not isinstance(eid, str) or not eid.strip()):
            raise ValidationError(
                f"{context}: KVTransferConfig engine_id must be a non-empty string or null"
            )
    connector = kv_obj.get("kv_connector")
    if not isinstance(connector, str) or not connector:
        raise ValidationError(
            f"{context}: --kv-transfer-config requires non-empty kv_connector"
        )
    if connector != connector.strip():
        raise ValidationError(
            f"{context}: kv_connector must not contain leading/trailing whitespace: {connector!r}"
        )
    kv_role = kv_obj.get("kv_role")
    if require_role:
        if kv_role not in _ALLOWED_KV_ROLES:
            raise ValidationError(
                f"{context}: KVTransferConfig requires kv_role in {sorted(_ALLOWED_KV_ROLES)}, got {kv_role!r}"
            )
    elif kv_role is not None and kv_role not in _ALLOWED_KV_ROLES:
        raise ValidationError(
            f"{context}: KVTransferConfig kv_role must be in {sorted(_ALLOWED_KV_ROLES)}, got {kv_role!r}"
        )

    module_path = kv_obj.get("kv_connector_module_path")
    if module_path is not None:
        if not isinstance(module_path, str) or not module_path:
            raise ValidationError(
                f"{context}: kv_connector_module_path cannot be an empty string"
            )
        if module_path != module_path.strip():
            raise ValidationError(
                f"{context}: kv_connector_module_path must not contain leading/trailing whitespace: {module_path!r}"
            )
    extra = kv_obj.get("kv_connector_extra_config")
    if extra is not None and not isinstance(extra, dict):
        raise ValidationError(
            f"{context}: --kv-transfer-config kv_connector_extra_config must be a JSON object"
        )
    extra = extra or {}

    if module_path:
        canonical_builtin = _BUILTIN_MODULE_CLASS_TO_CONNECTOR.get(
            (module_path, connector)
        )
        if canonical_builtin is None:
            return ("custom", module_path, connector)
        if canonical_builtin == "NixlConnector":
            mode = extra.get("transfer_mode", "pull")
            if type(mode) is not str or mode != "pull":
                raise ValidationError(
                    f"{context}: explicit {module_path}.NixlConnector ignores non-'pull' "
                    f"transfer_mode={mode!r}; use NixlPushConnector or omit kv_connector_module_path"
                )
            return ("builtin", "NixlPullConnector")
    else:
        if connector not in _PINNED_VLLM_KV_CONNECTORS:
            raise ValidationError(
                f"{context}: unsupported builtin kv_connector {connector!r} "
                f"(set kv_connector_module_path for external connectors)"
            )
        canonical_builtin = connector

    if canonical_builtin == "NixlConnector":
        mode = extra.get("transfer_mode", "pull")
        if type(mode) is not str or mode not in ("pull", "push"):
            raise ValidationError(
                f"{context}: Invalid NixlConnector transfer_mode: {mode!r} "
                f"(expected exact 'pull' or 'push')"
            )
        return ("builtin", f"Nixl{mode.capitalize()}Connector")
    if canonical_builtin == "MooncakeConnector":
        protocol = extra.get("mooncake_protocol", "rdma")
        if (
            type(protocol) is not str
            or not protocol
            or protocol != protocol.strip()
            or protocol != protocol.lower()
        ):
            raise ValidationError(
                f"{context}: MooncakeConnector mooncake_protocol must be a non-empty "
                f"lowercase string without whitespace, got {protocol!r}"
            )
        env_proto = server_env.get("MOONCAKE_PROTOCOL")
        if env_proto is not None and str(env_proto) != protocol:
            raise ValidationError(
                f"{context}: MooncakeConnector effective mooncake_protocol ({protocol!r}) "
                f"conflicts with env MOONCAKE_PROTOCOL ({env_proto!r}); MooncakeConnector "
                f"reads kv_connector_extra_config.mooncake_protocol (default 'rdma')"
            )
        return ("builtin", "MooncakeConnector", protocol)
    if canonical_builtin == "MultiConnector":
        children = extra.get("connectors")
        if not isinstance(children, list) or not children:
            raise ValidationError(
                f"{context}: MultiConnector requires non-empty kv_connector_extra_config.connectors list"
            )
        child_specs = []
        for idx, child in enumerate(children):
            if not isinstance(child, dict):
                raise ValidationError(
                    f"{context}: MultiConnector connectors[{idx}] must be a JSON object"
                )
            child_specs.append(
                _canonical_kv_connector_dict_spec(
                    child,
                    server_env,
                    context=f"{context}.connectors[{idx}]",
                    require_role=True,
                    is_child=True,
                )
            )
        return ("builtin", "MultiConnector", tuple(child_specs))
    return ("builtin", canonical_builtin)


def _canonical_kv_connector_spec(
    flags: Sequence[str],
    server_env: Mapping[str, Any],
    *,
    context: str,
) -> tuple[Any, ...]:
    """Return canonical KV transfer connector/protocol tuple matching KVConnectorFactory."""
    entries = _parse_flag_entries(list(flags))
    kv_raw = _flag_value(entries, "--kv-transfer-config")
    if kv_raw is None:
        raise ValidationError(
            f"{context}: pd_disagg preset requires --kv-transfer-config"
        )
    kv_obj = json.loads(kv_raw)
    return _canonical_kv_connector_dict_spec(
        kv_obj, server_env, context=context, require_role=True
    )


def _collect_kv_connector_leaves(
    kv_obj: Mapping[str, Any],
    server_env: Mapping[str, Any],
    *,
    context: str,
    ancestor_has_kv_port: bool = False,
    is_child: bool = False,
) -> list[tuple[tuple[Any, ...], str, Mapping[str, Any], str, bool]]:
    """Flatten a validated KVTransferConfig tree into leaf connector records."""
    spec = _canonical_kv_connector_dict_spec(
        kv_obj,
        server_env,
        context=context,
        require_role=True,
        is_child=is_child,
    )
    has_kv_port = ancestor_has_kv_port or ("kv_port" in kv_obj)
    if spec[:2] == ("builtin", "MultiConnector"):
        children = (kv_obj.get("kv_connector_extra_config") or {})["connectors"]
        leaves: list[tuple[tuple[Any, ...], str, Mapping[str, Any], str, bool]] = []
        for idx, child in enumerate(children):
            leaves.extend(
                _collect_kv_connector_leaves(
                    child,
                    server_env,
                    context=f"{context}.connectors[{idx}]",
                    ancestor_has_kv_port=has_kv_port,
                    is_child=True,
                )
            )
        return leaves
    return [(spec, str(kv_obj["kv_role"]), kv_obj, context, has_kv_port)]


def _kv_config_exposes_roles(kv_obj: Mapping[str, Any]) -> tuple[bool, bool]:
    """Match pinned ``KVTransferConfig._connector_roles()`` -> ``(is_kv_producer, is_kv_consumer)``."""
    roles: set[str] = set()
    top_role = kv_obj.get("kv_role")
    if isinstance(top_role, str):
        roles.add(top_role)
    connector = kv_obj.get("kv_connector")
    mod_path = kv_obj.get("kv_connector_module_path")
    is_multi = connector == "MultiConnector" and (
        not mod_path
        or _BUILTIN_MODULE_CLASS_TO_CONNECTOR.get((mod_path, connector))
        == "MultiConnector"
    )
    if is_multi:
        roles.clear()
        extra = kv_obj.get("kv_connector_extra_config") or {}
        for sub in extra.get("connectors", []):
            if isinstance(sub, Mapping) and isinstance(sub.get("kv_role"), str):
                roles.add(sub["kv_role"])
    return (
        bool(roles & {"kv_producer", "kv_both"}),
        bool(roles & {"kv_consumer", "kv_both"}),
    )


def _validate_pd_kv_role_tree(
    kv_obj: Mapping[str, Any],
    server_env: Mapping[str, Any],
    *,
    role: str | None,
    allowed_roles: set[str],
    context: str,
    is_child: bool = False,
) -> bool:
    """Validate scheduler- and connector-visible ``kv_role`` along remote PD transfer branches."""
    spec = _canonical_kv_connector_dict_spec(
        kv_obj,
        server_env,
        context=context,
        require_role=True,
        is_child=is_child,
    )
    if spec[:2] == ("builtin", "MultiConnector"):
        children = (kv_obj.get("kv_connector_extra_config") or {})["connectors"]
        child_has_transfer = [
            _validate_pd_kv_role_tree(
                child,
                server_env,
                role=role,
                allowed_roles=allowed_roles,
                context=f"{context}.connectors[{idx}]",
                is_child=True,
            )
            for idx, child in enumerate(children)
        ]
        has_transfer = any(child_has_transfer)
        if has_transfer:
            node_role = kv_obj.get("kv_role")
            if node_role not in allowed_roles:
                raise ValidationError(
                    f"{context}: pd_disagg role {role!r} requires MultiConnector "
                    f"kv_role in {sorted(allowed_roles)}, got {node_role!r}"
                )
            is_prod, is_cons = _kv_config_exposes_roles(kv_obj)
            if role == "prefill" and not is_prod:
                raise ValidationError(
                    f"{context}: pd_disagg role 'prefill' requires immediate MultiConnector "
                    f"children to expose kv_role in ['kv_both', 'kv_producer'] "
                    f"(KVTransferConfig.is_kv_producer=False)"
                )
            if role == "decode" and not is_cons:
                raise ValidationError(
                    f"{context}: pd_disagg role 'decode' requires immediate MultiConnector "
                    f"children to expose kv_role in ['kv_both', 'kv_consumer'] "
                    f"(KVTransferConfig.is_kv_consumer=False)"
                )
        return has_transfer

    is_transfer = spec[0] == "custom" or spec[1] not in _NON_PD_TRANSFER_CONNECTORS
    if is_transfer and kv_obj.get("kv_role") not in allowed_roles:
        raise ValidationError(
            f"{context}: pd_disagg role {role!r} requires effective connector "
            f"kv_role in {sorted(allowed_roles)}, got {kv_obj.get('kv_role')!r}"
        )
    return is_transfer


def _canonical_pd_transfer_specs(
    flags: Sequence[str],
    server_env: Mapping[str, Any],
    *,
    context: str,
) -> tuple[tuple[Any, ...], ...]:
    """Return ordered canonical specs of cross-instance KV transfer leaves."""
    entries = _parse_flag_entries(list(flags))
    kv_raw = _flag_value(entries, "--kv-transfer-config")
    if kv_raw is None:
        raise ValidationError(
            f"{context}: pd_disagg preset requires --kv-transfer-config"
        )
    kv_obj = json.loads(kv_raw)
    leaves = _collect_kv_connector_leaves(kv_obj, server_env, context=context)
    return tuple(
        item[0]
        for item in leaves
        if item[0][0] == "custom" or item[0][1] not in _NON_PD_TRANSFER_CONNECTORS
    )


def _parse_positive_hisparse_pool_gib(raw_val: Any, *, context: str) -> float:
    """Validate ``host_pool_gib`` matching pinned ``hisparse_host_pool_gib`` ``float()`` semantics."""
    if (
        raw_val is None
        or isinstance(raw_val, bool)
        or not isinstance(raw_val, int | float | str)
        or (isinstance(raw_val, str) and not raw_val.strip())
    ):
        raise ValidationError(
            f"{context}: HiSparseConnector requires positive "
            f"kv_connector_extra_config.host_pool_gib, got {raw_val!r}"
        )
    try:
        pool_val = float(raw_val)
    except ValueError as exc:
        raise ValidationError(
            f"{context}: HiSparseConnector host_pool_gib must be convertible to a "
            f"positive float, got {raw_val!r}"
        ) from exc
    if not math.isfinite(pool_val) or pool_val <= 0:
        raise ValidationError(
            f"{context}: HiSparseConnector requires positive "
            f"kv_connector_extra_config.host_pool_gib, got {raw_val!r}"
        )
    return pool_val


def _root_hisparse_host_pool_gib(
    kv_obj: Mapping[str, Any] | None, *, context: str
) -> float | None:
    """Mirror pinned ``vllm.config.kv_transfer.hisparse_host_pool_gib`` root/direct-child lookup."""
    if kv_obj is None:
        return None
    if kv_obj.get("kv_connector") == "MultiConnector":
        raw_children = (kv_obj.get("kv_connector_extra_config") or {}).get(
            "connectors"
        ) or []
        candidates = [
            (f"{context}.connectors[{idx}]", sub)
            for idx, sub in enumerate(raw_children)
            if isinstance(sub, Mapping)
        ]
    else:
        candidates = [(context, kv_obj)]

    matched = [
        (sub_ctx, sub_obj)
        for sub_ctx, sub_obj in candidates
        if sub_obj.get("kv_connector") == "HiSparseConnector"
    ]
    if len(matched) > 1:
        raise ValidationError(
            f"{matched[1][0]}: only one HiSparseConnector may be configured"
        )
    if not matched:
        return None
    hs_ctx, hs_obj = matched[0]
    hs_extra = hs_obj.get("kv_connector_extra_config") or {}
    return _parse_positive_hisparse_pool_gib(
        hs_extra.get("host_pool_gib"), context=hs_ctx
    )


def _validate_mooncake_pd_leaf(
    kv_obj: Mapping[str, Any],
    *,
    server_env: Mapping[str, Any],
    role: str | None,
    context: str,
    has_inert_kv_port: bool,
) -> None:
    extra = kv_obj.get("kv_connector_extra_config")
    if extra is not None and not isinstance(extra, dict):
        raise ValidationError(
            f"{context}: MooncakeConnector kv_connector_extra_config must be a JSON object"
        )
    extra = extra or {}
    if has_inert_kv_port:
        raise ValidationError(
            f"{context}: MooncakeConnector does not read KVTransferConfig.kv_port; "
            f"wire {{kv_port}} via VLLM_MOONCAKE_BOOTSTRAP_PORT or "
            f"kv_connector_extra_config.bootstrap_server_address"
        )
    if "kv_ip" in extra:
        raise ValidationError(
            f"{context}: MooncakeConnector does not read kv_connector_extra_config.kv_ip; "
            f"wire {{kv_ip}} via VLLM_HOST_IP (and optional bootstrap_server_address)"
        )
    dev_name = extra.get("device_name")
    if not isinstance(dev_name, str) or "{ib_devices}" not in dev_name:
        raise ValidationError(
            f"{context}: MooncakeConnector requires kv_connector_extra_config.device_name "
            f"to wire {{ib_devices}}"
        )
    host_ip_env = server_env.get("VLLM_HOST_IP")
    if not isinstance(host_ip_env, str) or "{kv_ip}" not in host_ip_env:
        raise ValidationError(
            f"{context}: MooncakeConnector requires env VLLM_HOST_IP to wire {{kv_ip}}"
        )
    bootstrap_addr = extra.get("bootstrap_server_address")
    bootstrap_port_env = server_env.get("VLLM_MOONCAKE_BOOTSTRAP_PORT")
    if role == "prefill":
        if bootstrap_addr is not None and bootstrap_port_env is not None:
            raise ValidationError(
                f"{context}: MooncakeConnector prefill must not set both "
                f"bootstrap_server_address and VLLM_MOONCAKE_BOOTSTRAP_PORT"
            )
        if bootstrap_addr is not None:
            if not isinstance(bootstrap_addr, str) or "{kv_port}" not in bootstrap_addr:
                raise ValidationError(
                    f"{context}: MooncakeConnector bootstrap_server_address must "
                    f"be a 'host:port' string wiring {{kv_port}}"
                )
            sub_addr = _substitute_placeholders_in_str(bootstrap_addr)
            _parse_mooncake_host_port(
                sub_addr,
                context=f"{context}.bootstrap_server_address",
            )
        else:
            if (
                not isinstance(bootstrap_port_env, str)
                or "{kv_port}" not in bootstrap_port_env
            ):
                raise ValidationError(
                    f"{context}: MooncakeConnector prefill requires env "
                    f"VLLM_MOONCAKE_BOOTSTRAP_PORT (or kv_connector_extra_config."
                    f"bootstrap_server_address) to wire {{kv_port}}"
                )
            _validate_port_value(
                _substitute_placeholders_in_str(bootstrap_port_env),
                context=f"{context}.VLLM_MOONCAKE_BOOTSTRAP_PORT",
            )
    elif role == "decode":
        if bootstrap_addr is not None or bootstrap_port_env is not None:
            raise ValidationError(
                f"{context}: MooncakeConnector decode (kv_consumer) does not read "
                f"bootstrap_server_address or VLLM_MOONCAKE_BOOTSTRAP_PORT; "
                f"decoders receive remote_bootstrap_addr via kv_transfer_params"
            )


def _extract_argv_http_port(argv: Sequence[str], *, default: int = 9985) -> int:
    for idx, tok in enumerate(argv):
        if tok == "--port" and idx + 1 < len(argv):
            try:
                return int(argv[idx + 1])
            except ValueError:
                return default
        if tok.startswith("--port="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                return default
    return default


def check_single_node_sanity_compatibility(
    resolved: Mapping[str, Any],
    *,
    hardware: str | None = None,
    max_devices: int | None = None,
    base_env: Mapping[str, str] | None = None,
) -> str | None:
    """Return ``None`` if ``resolved`` is runnable by single-node HTTP chat sanity, else a reason."""
    topo = resolved.get("topology") or {"kind": "single_node", "nodes": 1}
    if (
        int(topo.get("nodes", 1)) > 1
        or topo.get("kind", "single_node") != "single_node"
    ):
        return (
            f"requires topology {topo.get('kind')!r} (nodes={topo.get('nodes')}), "
            f"which is not runnable on single-node CI"
        )
    if hardware is not None and resolved.get("hardware") != hardware:
        return (
            f"targets hardware {resolved.get('hardware')!r}, "
            f"which is not runnable on single-node {hardware!r} CI"
        )

    server_env = dict(resolved.get("server_env", {}))
    effective_env: dict[str, str] = dict(os.environ if base_env is None else base_env)
    effective_env.update({k: str(v) for k, v in server_env.items()})
    http_port = _extract_argv_http_port(resolved.get("argv", ()), default=9985)

    if "flags" in resolved:
        entries = _parse_flag_entries(list(resolved["flags"]))
        topo_dev_per_node = (
            int(topo["devices_per_node"]) if "devices_per_node" in topo else None
        )
        (
            calc_ppu,
            calc_dp,
            calc_dp_local,
            _,
            _,
            _,
            eff_frontend,
            eff_asc,
        ) = _compute_parallel_dp_and_frontend(
            entries,
            server_env,
            topo_nodes=int(topo.get("nodes", 1)),
            context="single_node_sanity",
            base_env=effective_env,
            http_port=http_port,
            topo_devices_per_node=topo_dev_per_node,
        )
        eff_ppu_count = max(int(resolved.get("ppu_count", calc_ppu)), calc_ppu)
        dp_global = calc_dp
        dp_local = calc_dp_local
    else:
        entries = []
        eff_ppu_count = int(resolved.get("ppu_count", 1))
        dp_global = int(resolved.get("dp_size", 1))
        dp_local = int(resolved.get("dp_size_local", 1))
        eff_frontend = str(resolved.get("frontend_mode", "http"))
        eff_asc = resolved.get("api_server_count", 1)

    if dp_local != dp_global:
        return (
            f"has effective local DP size {dp_local} != global DP size {dp_global}, "
            f"which cannot become ready in a single-server CI launch"
        )

    declared_frontend = str(resolved.get("frontend_mode", eff_frontend))
    if eff_frontend != "http" or declared_frontend != "http":
        bad_mode = eff_frontend if eff_frontend != "http" else declared_frontend
        return (
            f"resolves to frontend_mode={bad_mode!r} (api_server_count={eff_asc!r}), "
            f"which does not expose an OpenAI HTTP server"
        )

    if entries:
        ssl_certfile = _flag_value(entries, "--ssl-certfile")
        ssl_keyfile = _flag_value(entries, "--ssl-keyfile")
        if ssl_certfile or ssl_keyfile:
            return (
                "enables TLS (--ssl-certfile/--ssl-keyfile), which is incompatible with "
                "plaintext HTTP sanity probes"
            )
        runner_mode = _flag_value(entries, "--runner")
        convert_mode = _flag_value(entries, "--convert")
        task_mode = _flag_value(entries, "--task")
        if (
            (runner_mode is not None and runner_mode not in {"auto", "generate"})
            or (convert_mode is not None and convert_mode not in {"auto", "none"})
            or (task_mode is not None and task_mode not in {"auto", "generate"})
        ):
            return (
                f"configures non-generative endpoint (runner={runner_mode!r}, "
                f"convert={convert_mode!r}), which does not serve /v1/chat/completions"
            )
        if _effective_bool_flag(
            entries,
            "--skip-tokenizer-init",
            ("--no-skip-tokenizer-init",),
            default=False,
            context="single_node_sanity",
        ):
            return (
                "sets --skip-tokenizer-init, which cannot render text messages for "
                "/v1/chat/completions sanity probes"
            )
        api_key_present = any(flag == "--api-key" for flag, _, _ in entries)
        api_key_val = _flag_value(entries, "--api-key")
        if api_key_present and api_key_val is None:
            raise ValidationError("single_node_sanity: --api-key requires a value")
        if (api_key_present and bool(api_key_val)) or bool(
            effective_env.get("VLLM_API_KEY", "").strip()
        ):
            return (
                "requires API key authentication (--api-key / VLLM_API_KEY), which "
                "unauthenticated sanity probes do not send"
            )
    elif bool(effective_env.get("VLLM_API_KEY", "").strip()):
        return (
            "requires API key authentication (--api-key / VLLM_API_KEY), which "
            "unauthenticated sanity probes do not send"
        )

    if max_devices is not None and eff_ppu_count > max_devices:
        return (
            f"requires {eff_ppu_count} devices, exceeding single-node "
            f"{hardware or resolved.get('hardware')!r} CI runner limit ({max_devices})"
        )
    return None


def _validate_resolved_topology_and_placeholders(
    resolved: Mapping[str, Any],
    *,
    context: str,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Validate topology/placeholder invariants and return dummy-substituted flags/env."""
    flags = list(resolved["flags"])
    # An asset map can supply a local draft path just like the main checkpoint.
    # Validate the authored public reference and keep the mapped path in argv.
    if draft_hf_model_id := resolved.get("draft_hf_model_id"):
        draft_entries = _parse_flag_entries(flags)
        spec = _flag_value(draft_entries, "--speculative-config")
        if spec and json.loads(spec).get("model") == resolved.get(
            "resolved_draft_model"
        ):
            flags = _render_entries(
                _merge_json_flag(
                    draft_entries, "--speculative-config", {"model": draft_hf_model_id}
                )
            )
    server_env = dict(resolved["server_env"])
    topo = resolved["topology"]
    topo_kind = topo["kind"]
    topo_nodes = int(topo["nodes"])
    topo_devices_per_node = int(topo["devices_per_node"])
    topo_capacity = topo_nodes * topo_devices_per_node
    preset_name = resolved.get("preset")

    placeholders = _validate_topology_flag_and_placeholder_wiring(
        flags,
        server_env,
        topo_kind=topo_kind,
        topo_nodes=topo_nodes,
        context=context,
    )

    entries = _parse_flag_entries(flags)
    http_port = _extract_argv_http_port(resolved.get("argv", ()), default=9985)
    (
        calc_ppu_count,
        dp_val,
        dp_local_val,
        dpl_explicit,
        world_within_dp,
        ext_lb,
        _frontend_mode,
        _api_server_count,
    ) = _compute_parallel_dp_and_frontend(
        entries,
        server_env,
        topo_nodes=topo_nodes,
        context=context,
        base_env=base_env,
        http_port=http_port,
        topo_devices_per_node=topo_devices_per_node,
        validate_cluster_layout=False,
    )
    ppu_count = max(int(resolved["ppu_count"]), calc_ppu_count)

    if topo_nodes == 1 and dp_local_val != dp_val:
        raise ValidationError(
            f"{context}: single-node launch requires effective local DP size "
            f"({dp_local_val}) to equal global DP size ({dp_val})"
        )
    if ppu_count > topo_capacity:
        raise ValidationError(
            f"{context}: resolved parallelism requires {ppu_count} devices, "
            f"exceeding declared topology capacity ({topo_nodes}x{topo['devices_per_node']}={topo_capacity})"
        )
    if topo_nodes > 1 and ppu_count % topo_nodes != 0:
        raise ValidationError(
            f"{context}: topology.nodes ({topo_nodes}) must evenly divide effective "
            f"vLLM world size ({ppu_count})"
        )

    if topo_kind in _MULTI_NODE_KINDS and ppu_count != topo_capacity:
        raise ValidationError(
            f"{context}: {topo_kind} parallelism ({ppu_count}) must match "
            f"declared topology capacity ({topo_nodes}x{topo['devices_per_node']}={topo_capacity})"
        )
    if topo_kind == "multi_node_ep":
        ep_enabled = _effective_bool_flag(
            entries,
            "--enable-expert-parallel",
            ("--no-enable-expert-parallel", "--disable-expert-parallel"),
            default=False,
            context=context,
        )
        if not ep_enabled:
            raise ValidationError(
                f"{context}: multi_node_ep topology requires effective --enable-expert-parallel"
            )
        expected_multi_dpl = (
            1 if ext_lb else max((ppu_count // topo_nodes) // world_within_dp, 1)
        )
        if dpl_explicit is not None and dpl_explicit != expected_multi_dpl:
            layout_desc = (
                "external-LB per-process DP layout" if ext_lb else "per-node DP layout"
            )
            raise ValidationError(
                f"{context}: multi_node_ep --data-parallel-size-local ({dpl_explicit}) "
                f"must match {layout_desc} ({expected_multi_dpl}) for {topo_nodes} nodes "
                f"(DP={dp_val}, replica world={world_within_dp})"
            )
    if topo_nodes > 1:
        _compute_parallel_dp_and_frontend(
            entries,
            server_env,
            topo_nodes=topo_nodes,
            context=context,
            base_env=base_env,
            http_port=http_port,
            topo_devices_per_node=topo_devices_per_node,
            validate_cluster_layout=True,
        )
    if topo_kind == "pd_disagg":
        kv_raw = _flag_value(entries, "--kv-transfer-config")
        if kv_raw is None:
            raise ValidationError(
                f"{context}: pd_disagg preset requires --kv-transfer-config"
            )
        kv_obj = json.loads(kv_raw)
        connector = kv_obj.get("kv_connector")
        if not isinstance(connector, str) or not connector.strip():
            raise ValidationError(
                f"{context}: --kv-transfer-config requires non-empty kv_connector"
            )
        _canonical_kv_connector_spec(flags, server_env, context=context)
        role = topo.get("role")
        if role is None:
            if preset_name == "pd_prefill":
                role = "prefill"
            elif preset_name == "pd_decode":
                role = "decode"
        required_pd_ph = (
            PD_DISAGG_DECODE_REQUIRED_PLACEHOLDERS
            if role == "decode"
            else PD_DISAGG_PREFILL_REQUIRED_PLACEHOLDERS
        )
        missing = sorted(required_pd_ph - placeholders)
        if missing:
            raise ValidationError(
                f"{context}: pd_disagg topology missing required placeholder(s): "
                f"{', '.join(missing)}"
            )
        expected_kv_role = (
            "kv_producer"
            if role == "prefill"
            else ("kv_consumer" if role == "decode" else None)
        )
        if expected_kv_role is not None and kv_obj.get("kv_role") != expected_kv_role:
            raise ValidationError(
                f"{context}: pd_disagg role {role!r} requires "
                f"kv_role={expected_kv_role!r}, got {kv_obj.get('kv_role')!r}"
            )
        leaves = _collect_kv_connector_leaves(kv_obj, server_env, context=context)
        for leaf_spec, _leaf_role, _leaf_obj, leaf_ctx, _has_kv_port in leaves:
            if leaf_spec[:2] == ("builtin", "DecodeBenchConnector"):
                raise ValidationError(
                    f"{leaf_ctx}: DecodeBenchConnector fills local dummy KV and cannot "
                    f"transfer KV across disaggregated pd_prefill/pd_decode instances"
                )
        transfer_leaves = [
            item
            for item in leaves
            if item[0][0] == "custom" or item[0][1] not in _NON_PD_TRANSFER_CONNECTORS
        ]
        if not transfer_leaves:
            raise ValidationError(
                f"{context}: pd_disagg requires at least one cross-instance KV transfer "
                f"connector, got {[item[0] for item in leaves]}"
            )
        allowed_leaf_roles = (
            {"kv_producer", "kv_both"}
            if role == "prefill"
            else ({"kv_consumer", "kv_both"} if role == "decode" else _ALLOWED_KV_ROLES)
        )
        _validate_pd_kv_role_tree(
            kv_obj,
            server_env,
            role=role,
            allowed_roles=allowed_leaf_roles,
            context=context,
        )
        hisparse_leaves = [
            (leaf_ctx, leaf_obj)
            for leaf_spec, _leaf_role, leaf_obj, leaf_ctx, _has_kv_port in leaves
            if leaf_spec[:2] == ("builtin", "HiSparseConnector")
        ]
        if len(hisparse_leaves) > 1:
            raise ValidationError(
                f"{hisparse_leaves[1][0]}: only one HiSparseConnector may be configured"
            )
        if hisparse_leaves:
            hs_ctx, hs_obj = hisparse_leaves[0]
            hs_extra = hs_obj.get("kv_connector_extra_config") or {}
            _parse_positive_hisparse_pool_gib(
                hs_extra.get("host_pool_gib"), context=hs_ctx
            )
            if _root_hisparse_host_pool_gib(kv_obj, context=context) is None:
                raise ValidationError(
                    f"{hs_ctx}: HiSparseConnector must be configured at the root or as "
                    f"a direct child of the root MultiConnector so "
                    f"VllmConfig.hisparse_host_pool_gib can read host_pool_gib"
                )
        for leaf_spec, _leaf_role, leaf_obj, leaf_ctx, has_kv_port in leaves:
            if leaf_spec[:2] == ("builtin", "MooncakeConnector"):
                _validate_mooncake_pd_leaf(
                    leaf_obj,
                    server_env=server_env,
                    role=role,
                    context=leaf_ctx,
                    has_inert_kv_port=has_kv_port,
                )

    attn_raw = _flag_value(entries, "--attention-config")
    if attn_raw is not None:
        attn_obj = json.loads(attn_raw)
        if (
            isinstance(attn_obj, Mapping)
            and attn_obj.get("hisparse_config") is not None
        ):
            kv_for_hs_raw = _flag_value(entries, "--kv-transfer-config")
            kv_for_hs_obj = (
                json.loads(kv_for_hs_raw) if kv_for_hs_raw is not None else None
            )
            if _root_hisparse_host_pool_gib(kv_for_hs_obj, context=context) is None:
                raise ValidationError(
                    f"{context}: --attention-config hisparse_config requires "
                    f"HiSparseConnector at the root or as a direct child of the "
                    f"root MultiConnector with positive host_pool_gib"
                )

    sub_flags, sub_env = substitute_validation_placeholders(flags, server_env)
    _validate_flag_list(sub_flags, context=context, allow_policy_flags=True)
    for loc, s in _walk_strings({"flags": sub_flags, "env": sub_env}, context):
        findings = _scan_text(s, context=loc, allow_loopback=True)
        if findings:
            raise ValidationError("; ".join(findings))
    return sub_flags, sub_env


def _validate_assets_map_variant_isolation(
    ppu_blk: Mapping[str, Any],
    model_blk: Mapping[str, Any],
    variants_blk: Mapping[str, Any],
    assets_map: Mapping[str, str],
    *,
    context: str,
) -> None:
    """Reject multi-variant assets_map collisions that merge distinct variants into one checkpoint."""
    if not assets_map or len(variants_blk) <= 1:
        return
    top_id = _effective_variant_identity(ppu_blk, model_blk, {})
    eff_ids = {
        vn: _effective_variant_identity(ppu_blk, model_blk, vc)
        for vn, vc in variants_blk.items()
    }

    def _canonicalize_ckpt_ref(raw: str) -> str:
        val = raw.strip()
        if not val:
            return val
        norm = posixpath.normpath(val)
        if norm.startswith("//") and not norm.startswith("///"):
            norm = "/" + norm.lstrip("/")
        if os.path.exists(norm):
            return os.path.realpath(norm)
        return norm

    def _resolved_ckpt(ident: Mapping[str, Any]) -> str:
        asset_key = ident["assets"]["model"]
        return _canonicalize_ckpt_ref(assets_map.get(asset_key, ident["hf_model_id"]))

    top_asset = top_id["assets"]["model"]
    top_ckpt = _resolved_ckpt(top_id)
    for vname, vcfg in variants_blk.items():
        if vname == "default":
            continue
        exempt = set(vcfg.get("allow_shared_fields", []))
        if "assets" in exempt:
            continue
        vid = eff_ids[vname]
        v_asset = vid["assets"]["model"]
        v_ckpt = _resolved_ckpt(vid)
        if (v_asset in assets_map or top_asset in assets_map) and v_ckpt == top_ckpt:
            raise ValidationError(
                f"{context}.variants.{vname}: assets_map resolves model asset {_safe_diag_repr(v_asset)} "
                f"to {_safe_diag_repr(v_ckpt)}, colliding with default/top-level checkpoint "
                "(use distinct mapped paths or declare allow_shared_fields: [assets])"
            )
        for other_name, other_id in eff_ids.items():
            if other_name == vname:
                continue
            o_asset = other_id["assets"]["model"]
            o_ckpt = _resolved_ckpt(other_id)
            if (v_asset in assets_map or o_asset in assets_map) and v_ckpt == o_ckpt:
                target = (
                    "default/top-level checkpoint"
                    if other_name == "default"
                    else f"variant {other_name!r}"
                )
                raise ValidationError(
                    f"{context}.variants.{vname}: assets_map resolves model asset {_safe_diag_repr(v_asset)} "
                    f"to {_safe_diag_repr(v_ckpt)}, colliding with {target} "
                    "(use distinct mapped paths or declare allow_shared_fields: [assets])"
                )


def _effective_variant_identity(
    ppu_blk: Mapping[str, Any],
    model_blk: Mapping[str, Any],
    var_blk: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute effective runtime asset/model identity using resolver fallback order."""
    eff_assets = {**ppu_blk["assets"], **(var_blk.get("assets") or {})}
    asset_name = eff_assets["model"]
    hf_model_id = (
        var_blk.get("hf_model_id")
        or ppu_blk.get("hf_model_id")
        or model_blk["model_id"]
    )
    served_name = var_blk.get("served_name") or ppu_blk.get("served_name") or asset_name
    golden_model_key = (
        var_blk.get("golden_model_key") or ppu_blk.get("golden_model_key") or asset_name
    )
    return {
        "assets": eff_assets,
        "hf_model_id": hf_model_id,
        "served_name": served_name,
        "golden_model_key": golden_model_key,
    }


def _resolve_recipe_from_doc(
    recipe: Mapping[str, Any],
    *,
    recipe_label: str,
    policy: Mapping[str, Any] | None = None,
    policy_label: str = "",
    tier: str | None = None,
    variant: str | None = None,
    hardware: str | None = None,
    preset: str | None = None,
    cache: str | None = None,
    dummy_weights: bool = False,
    layer_override: Any = _UNSET,
    assets_map_path: Path | None = None,
    model_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9985,
    served_model_name: str | None = None,
    base_env: Mapping[str, str] | None = None,
    _check_pd_pair: bool = True,
) -> dict[str, Any]:
    """Resolve an already structurally validated recipe dict (+ optional policy dict)."""
    ppu_blk = recipe["ppu"]
    if ppu_blk["framework"] != "vllm":
        raise ValidationError(
            f"{recipe_label}: vllm-sail executor only resolves framework='vllm', got {ppu_blk['framework']!r}"
        )

    eff_cache = cache
    eff_dummy = dummy_weights
    eff_layers: int | str | None = None if layer_override is _UNSET else layer_override
    eff_preset = preset
    eff_variant = (
        variant
        if variant is not None
        else (policy.get("variant") if policy is not None else None) or "default"
    )
    needs_dev_mode = False

    if policy is not None:
        if tier is None:
            raise ValidationError("--tier is required when --policy is supplied")
        policy_model_id = policy.get("model_id")
        recipe_model_id = recipe["model"]["model_id"]
        if policy_model_id != recipe_model_id:
            raise ValidationError(
                f"{policy_label or recipe_label}: policy model_id {policy_model_id!r} "
                f"does not match recipe model.model_id {recipe_model_id!r}"
            )
        tiers = policy.get("tiers", {})
        if tier not in tiers:
            raise ValidationError(f"{policy_label}: tier {tier!r} not found")
        tier_cfg = tiers[tier]
        if tier == "fast_sanity":
            if eff_cache is None:
                eff_cache = tier_cfg.get("cache", "enabled")
            if not dummy_weights:
                eff_dummy = bool(tier_cfg.get("dummy_weights", True))
            if layer_override is _UNSET:
                eff_layers = tier_cfg.get("layer_override", "auto")
            if eff_preset is None:
                eff_preset = tier_cfg.get("preset")
        elif tier == "model_sanity":
            stages = tier_cfg.get("stages", [])
            if eff_cache is None and stages:
                eff_cache = stages[0].get("cache", "enabled")
            if any(st.get("kind") == "bench" for st in stages):
                needs_dev_mode = True
            for st in stages:
                if eff_preset is None and st.get("preset"):
                    eff_preset = st["preset"]
                    break
        elif tier == "light_perf":
            selected = tier_cfg.get("presets", [tier_cfg.get("preset")])
            if eff_preset is None:
                if len(selected) != 1:
                    raise ValidationError(
                        f"{policy_label}: specify --preset for a multi-preset light_perf policy"
                    )
                eff_preset = selected[0]
            elif eff_preset not in selected:
                raise ValidationError(
                    f"{policy_label}: light_perf policy does not select {eff_preset!r}"
                )

    variants_blk = recipe.get("variants", {})
    if eff_variant not in variants_blk:
        raise ValidationError(f"{recipe_label}: unknown variant {eff_variant!r}")
    var_blk = variants_blk[eff_variant]

    presets_blk = recipe.get("presets", {})
    preset_blk: Mapping[str, Any] = {}
    if eff_preset is not None:
        if eff_preset not in presets_blk:
            raise ValidationError(f"{recipe_label}: unknown preset {eff_preset!r}")
        preset_blk = presets_blk[eff_preset]
        allowed_vars = preset_blk.get("variants")
        if allowed_vars is not None and eff_variant not in allowed_vars:
            raise ValidationError(
                f"{recipe_label}: preset {eff_preset!r} does not support variant {eff_variant!r}"
            )

    var_hw = _infer_variant_hardware(
        var_blk, context=f"{recipe_label}.variants.{eff_variant}"
    )
    preset_hw = preset_blk.get("hardware")
    policy_hw = policy.get("hardware") if policy is not None else None
    if hardware is not None:
        eff_hardware = hardware
        if policy_hw is not None and policy_hw != eff_hardware:
            raise ValidationError(
                f"{recipe_label}: requested hardware {eff_hardware!r} conflicts with policy hardware {policy_hw!r}"
            )
    elif policy_hw is not None:
        eff_hardware = str(policy_hw)
    elif preset_hw is not None:
        eff_hardware = str(preset_hw)
    else:
        eff_hardware = var_hw

    if var_blk.get("hardware") is not None and var_blk["hardware"] != eff_hardware:
        raise ValidationError(
            f"{recipe_label}: variant {eff_variant!r} targets hardware "
            f"{var_blk['hardware']!r}, incompatible with {eff_hardware!r}"
        )
    if preset_hw is not None and preset_hw != eff_hardware:
        raise ValidationError(
            f"{recipe_label}: preset {eff_preset!r} targets hardware "
            f"{preset_hw!r}, incompatible with {eff_hardware!r}"
        )
    _validate_hardware_precision(
        hardware=eff_hardware,
        precision=var_blk["precision"],
        context=f"{recipe_label}.variants.{eff_variant}",
        explicit_hardware=var_blk.get("hardware"),
    )

    preset_layers = (
        preset_blk,
        preset_blk.get("hardware_overrides", {}).get(eff_hardware, {}),
        preset_blk.get("variant_overrides", {}).get(eff_variant, {}),
    )
    forward_command = next(
        (layer["command"] for layer in reversed(preset_layers) if "command" in layer),
        None,
    )
    if tier == "light_perf" and eff_preset is not None and forward_command is None:
        raise ValidationError(
            "The light_perf policy requires a vllm bench forward preset"
        )
    if forward_command is not None and tier not in {None, "light_perf"}:
        raise ValidationError(f"Tier {tier!r} requires a vllm serve preset")
    if tier == "light_perf" or forward_command is not None:
        eff_cache = "disabled"
        eff_dummy = True
        eff_layers = None

    ordered: list[tuple[str, str | None, bool]] = []
    server_env: dict[str, str] = {}
    # 1. base_args / base_env
    model_blk = recipe["model"]
    ordered = _apply_flag_entries(ordered, list(model_blk.get("base_args", [])))
    server_env.update(model_blk.get("base_env", {}))

    # 2. variants.<variant>
    ordered = _apply_flag_entries(ordered, list(var_blk.get("extra_args", [])))
    server_env.update(var_blk.get("extra_env", {}))

    # 3. hardware_overrides.<hw>
    hw_blk = recipe.get("hardware_overrides", {}).get(eff_hardware, {})
    ordered = _apply_flag_entries(ordered, list(hw_blk.get("extra_args", [])))
    server_env.update(hw_blk.get("extra_env", {}))

    # 4. enabled features (ppu.default_features overridden by preset.select.features)
    enabled_features: dict[str, bool | str] = dict.fromkeys(
        ppu_blk.get("default_features", []), True
    )
    for layer in preset_layers:
        enabled_features.update(layer.get("select", {}).get("features", {}))

    features_blk = recipe.get("features", {})
    active_features: list[str] = []
    for feat_name, is_enabled in enabled_features.items():
        if not is_enabled:
            continue
        if feat_name not in features_blk:
            raise ValidationError(f"{recipe_label}: unknown feature {feat_name!r}")
        active_features.append(feat_name)
        feat = features_blk[feat_name]
        if "modes" in feat:
            mode_name = (
                is_enabled
                if isinstance(is_enabled, str)
                else feat.get("default_mode") or next(iter(feat["modes"]))
            )
            feat = feat["modes"][mode_name]
        ordered = _apply_flag_entries(ordered, list(feat.get("args", [])))
        server_env.update(feat.get("env", {}))

    # 5. preset, then its matching hardware and variant overrides
    topology = var_blk.get("topology") or ppu_blk["topology"]
    for layer in preset_layers:
        if layer.get("remove_args"):
            ordered = _remove_flag_entries(ordered, list(layer["remove_args"]))
        if layer.get("tp") is not None:
            ordered = _apply_flag_entries(
                ordered, ["--tensor-parallel-size", str(layer["tp"])]
            )
        for json_flag, json_patch in layer.get("json_args", {}).items():
            ordered = _merge_json_flag(ordered, json_flag, json_patch)
        ordered = _apply_flag_entries(ordered, list(layer.get("args", [])))
        server_env.update(layer.get("env", {}))
        topology = layer.get("topology", topology)

    eff_topology = copy.deepcopy(topology)
    if (
        eff_preset in {"pd_prefill", "pd_decode"}
        and eff_topology["kind"] != "pd_disagg"
    ):
        raise ValidationError(
            f"{recipe_label}.presets.{eff_preset}: requires topology.kind='pd_disagg'"
        )
    if eff_topology["kind"] == "pd_disagg" and "role" not in eff_topology:
        if eff_preset == "pd_prefill":
            eff_topology["role"] = "prefill"
        elif eff_preset == "pd_decode":
            eff_topology["role"] = "decode"

    # 6. assets-map + runtime endpoint resolution
    assets_map = _load_assets_map(assets_map_path)
    _validate_assets_map_variant_isolation(
        ppu_blk,
        model_blk,
        variants_blk,
        assets_map,
        context=recipe_label,
    )
    eff_identity = _effective_variant_identity(ppu_blk, model_blk, var_blk)
    eff_assets = eff_identity["assets"]
    asset_name = eff_assets["model"]
    hf_model_id = eff_identity["hf_model_id"]
    resolved_model = assets_map.get(asset_name, hf_model_id)
    if forward_command is not None and model_dir is not None:
        resolved_model = str(model_dir)
    resolved_draft_model = None
    draft_hf_model_id = None
    speculative = _flag_value(ordered, "--speculative-config")
    if speculative and json.loads(speculative).get("model") == DRAFT_MODEL_PLACEHOLDER:
        draft_asset = eff_assets.get("draft_model")
        draft_hf_model_id = var_blk.get(
            "draft_hf_model_id", ppu_blk.get("draft_hf_model_id")
        )
        if not draft_asset or not draft_hf_model_id:
            raise ValidationError(
                f"{recipe_label}: {{draft_model}} requires assets.draft_model and draft_hf_model_id"
            )
        resolved_draft_model = assets_map.get(draft_asset, draft_hf_model_id)
    effective_served_name = served_model_name or eff_identity["served_name"]
    golden_model_key = eff_identity["golden_model_key"]

    # 7. policy switches (prefix cache, dummy load format, layer override)
    if eff_cache == "enabled":
        ordered = _apply_flag_entries(ordered, ["--enable-prefix-caching"])
    elif eff_cache == "disabled":
        ordered = _apply_flag_entries(ordered, ["--no-enable-prefix-caching"])
    elif eff_cache is not None:
        raise ValidationError(f"unsupported cache value: {eff_cache!r}")

    if eff_dummy:
        ordered = _apply_flag_entries(ordered, ["--load-format", "dummy"])
    if eff_layers is not None and eff_layers != "auto":
        if type(eff_layers) is not int or eff_layers < 1:
            raise ValidationError(
                f"layer_override must be a positive int, 'auto', or None, got {eff_layers!r}"
            )
        eff_model_dir = model_dir
        if eff_model_dir is None:
            lookup_env = {**os.environ, **{k: str(v) for k, v in server_env.items()}}
            eff_model_dir = resolve_local_checkpoint_dir(resolved_model, env=lookup_env)
        ordered = _merge_json_flag(
            ordered,
            "--hf-overrides",
            build_layer_hf_overrides(eff_layers, eff_model_dir),
        )

    digest_flags = ordered
    if resolved_draft_model is not None:
        digest_flags = _merge_json_flag(
            ordered, "--speculative-config", {"model": draft_hf_model_id}
        )
        ordered = _merge_json_flag(
            ordered, "--speculative-config", {"model": resolved_draft_model}
        )
    flags_only = _render_entries(ordered)
    if forward_command is None:
        argv = [
            "vllm",
            "serve",
            resolved_model,
            "--served-model-name",
            effective_served_name,
            "--host",
            host,
            "--port",
            str(port),
            *flags_only,
        ]
    else:
        argv = [
            *forward_command[:3],
            "--model",
            resolved_model,
            *flags_only,
            *forward_command[3:],
        ]

    resolved_ctx = f"{recipe_label}:{eff_variant}:{eff_preset or 'baseline'}"
    _validate_topology_flag_and_placeholder_wiring(
        _render_entries(digest_flags),
        server_env,
        topo_kind=str(eff_topology["kind"]),
        topo_nodes=int(eff_topology["nodes"]),
        context=resolved_ctx,
    )
    (
        ppu_count,
        dp_val,
        dp_local_val,
        _,
        _,
        _,
        frontend_mode,
        api_server_count,
    ) = _compute_parallel_dp_and_frontend(
        ordered,
        server_env,
        topo_nodes=int(eff_topology["nodes"]),
        context=recipe_label,
        base_env=base_env,
        http_port=port,
        topo_devices_per_node=int(eff_topology["devices_per_node"]),
        validate_cluster_layout=False,
    )
    if eff_preset in LIGHT_PERF_PRESETS:
        ep = _effective_bool_flag(
            ordered,
            "--enable-expert-parallel",
            ("--no-enable-expert-parallel", "--disable-expert-parallel"),
            context=resolved_ctx,
        )
        if eff_topology["kind"] != "single_node":
            raise ValidationError(f"{resolved_ctx}: light_perf requires a single node")
        if (_flag_value(ordered, "--decode-context-parallel-size") or "1") != "1":
            raise ValidationError(
                f"{resolved_ctx}: light_perf does not support decode context parallelism"
            )
        parallelism = eff_preset.partition("_")[0]
        if parallelism == "DEP":
            if (
                dp_val <= 1
                or dp_local_val != dp_val
                or ppu_count != dp_val
                or not ep
                or _flag_value(ordered, "--all2all-backend") != "deepep_low_latency"
            ):
                raise ValidationError(
                    f"{resolved_ctx}: DEP requires DP+EP with deepep_low_latency "
                    "and one device per DP rank"
                )
        elif (
            ep != (parallelism == "TEP")
            or dp_val != 1
            or ppu_count < 2
            or int(_flag_value(ordered, "--tensor-parallel-size") or "1") != ppu_count
        ):
            if parallelism == "TEP":
                raise ValidationError(
                    f"{resolved_ctx}: TEP requires TP+EP with DP=1 and "
                    "at least two devices in one tensor parallel group"
                )
            raise ValidationError(
                f"{resolved_ctx}: TP requires tensor parallelism only"
            )
    elif (tier == "light_perf" or forward_command is not None) and (
        dp_val != 1
        or int(_flag_value(ordered, "--tensor-parallel-size") or "1") < 2
        or (forward_command is not None and eff_topology["kind"] != "single_node")
    ):
        raise ValidationError(
            "The light_perf prefill policy requires a TP recipe on one node"
        )
    if forward_command is not None:
        for flag in ("--max-model-len", "--max-num-batched-tokens", "--max-num-seqs"):
            if not re.fullmatch(r"[1-9][0-9]*", _flag_value(ordered, flag) or ""):
                raise ValidationError(
                    f"{resolved_ctx}: light_perf requires a positive {flag}"
                )
        if eff_preset in LIGHT_PERF_PRESETS:
            _validate_light_perf_shapes(
                eff_preset, forward_command, ordered, context=resolved_ctx
            )

    runtime_env: dict[str, str] = {}
    if needs_dev_mode:
        runtime_env["VLLM_SERVER_DEV_MODE"] = "1"

    digest_payload = {
        "framework": ppu_blk["framework"],
        "model_id": model_blk["model_id"],
        "hf_model_id": hf_model_id,
        "variant": eff_variant,
        "hardware": eff_hardware,
        "preset": eff_preset,
        "tier": tier,
        "cache": eff_cache,
        "dummy_weights": eff_dummy,
        "layer_override": eff_layers,
        "flags": _canonical_flags(digest_flags),
        "server_env": dict(sorted(server_env.items())),
    }
    if forward_command is not None:
        digest_payload["command"] = forward_command
    config_digest = hashlib.sha256(
        json.dumps(digest_payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()

    result = {
        "argv": argv,
        "flags": flags_only,
        "server_env": server_env,
        "runtime_env": runtime_env,
        "ppu_count": ppu_count,
        "dp_size": dp_val,
        "dp_size_local": dp_local_val,
        "frontend_mode": frontend_mode,
        "api_server_count": api_server_count,
        "model_id": model_blk["model_id"],
        "hf_model_id": hf_model_id,
        "resolved_model": resolved_model,
        "golden_model_key": golden_model_key,
        "served_name": effective_served_name,
        "config_digest": config_digest,
        "tier": tier,
        "preset": eff_preset,
        "variant": eff_variant,
        "precision": _normalize_precision(
            var_blk["precision"], context=f"{recipe_label}.variants.{eff_variant}"
        ),
        "hardware": eff_hardware,
        "topology": eff_topology,
        "enabled_features": active_features,
        "layer_override": eff_layers,
        "dummy_weights": eff_dummy,
    }
    if resolved_draft_model is not None:
        result["resolved_draft_model"] = resolved_draft_model
        result["draft_hf_model_id"] = draft_hf_model_id
    _validate_resolved_topology_and_placeholders(
        result, context=resolved_ctx, base_env=base_env
    )
    if _check_pd_pair and eff_preset in {"pd_prefill", "pd_decode"}:
        peer_preset = "pd_decode" if eff_preset == "pd_prefill" else "pd_prefill"
        peer_res = _resolve_recipe_from_doc(
            recipe,
            recipe_label=recipe_label,
            variant=eff_variant,
            hardware=eff_hardware,
            preset=peer_preset,
            cache=None,
            base_env=base_env,
            _check_pd_pair=False,
        )
        self_spec = _canonical_pd_transfer_specs(
            result["flags"], result["server_env"], context=resolved_ctx
        )
        peer_ctx = f"{recipe_label}:{eff_variant}:{peer_preset}"
        peer_spec = _canonical_pd_transfer_specs(
            peer_res["flags"], peer_res["server_env"], context=peer_ctx
        )
        if self_spec != peer_spec:
            prefill_spec, decode_spec = (
                (self_spec, peer_spec)
                if eff_preset == "pd_prefill"
                else (peer_spec, self_spec)
            )
            raise ValidationError(
                f"{recipe_label}: paired pd_prefill and pd_decode have incompatible KV transfer "
                f"connector configuration for variant={eff_variant!r}, hardware={eff_hardware!r}: "
                f"pd_prefill={prefill_spec} vs pd_decode={decode_spec}"
            )
    return result


def resolve_recipe(
    recipe_path: Path,
    *,
    policy_path: Path | None = None,
    base_dir: Path | None = None,
    tier: str | None = None,
    variant: str | None = None,
    hardware: str | None = None,
    preset: str | None = None,
    cache: str | None = None,
    dummy_weights: bool = False,
    layer_override: Any = _UNSET,
    assets_map_path: Path | None = None,
    model_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9985,
    served_model_name: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve recipe + optional policy tier into effective vLLM argv, env, and digest."""
    recipe = _load_yaml(recipe_path)
    validate_serving_recipe_structure(
        recipe, context=str(recipe_path), validate_expansions=False
    )

    policy: dict[str, Any] | None = None
    if policy_path is not None:
        policy = _load_yaml(policy_path)
        validate_policy_structure(
            policy,
            context=str(policy_path),
            base_dir=base_dir if base_dir is not None else REPO_ROOT,
        )

    return _resolve_recipe_from_doc(
        recipe,
        recipe_label=str(recipe_path),
        policy=policy,
        policy_label=str(policy_path) if policy_path is not None else "",
        tier=tier,
        variant=variant,
        hardware=hardware,
        preset=preset,
        cache=cache,
        dummy_weights=dummy_weights,
        layer_override=layer_override,
        assets_map_path=assets_map_path,
        model_dir=model_dir,
        host=host,
        port=port,
        served_model_name=served_model_name,
        base_env=base_env,
    )


def _scan_text(text: str, *, context: str, allow_loopback: bool = False) -> list[str]:
    findings: list[str] = []
    for label, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            findings.append(f"{context}: matched {label}")
    for match in _IPV4_RE.finditer(text):
        ip = match.group(0)
        if allow_loopback and ip == "127.0.0.1":
            continue
        findings.append(f"{context}: matched ipv4_literal")
    return findings


def _safe_diag_repr(value: str) -> str:
    """Return ``repr(value)`` unless ``value`` contains sensitive text, else ``'<redacted>'``."""
    if _scan_text(value, context="diag", allow_loopback=True):
        return "<redacted>"
    return repr(value)


def _redact_error_text(text: str) -> str:
    """Scrub secret tokens, internal domains, prohibited tokens, and private IPs from error text."""
    scrubbed = text
    for label, pattern in _SENSITIVE_PATTERNS:
        if label != "local_path":
            scrubbed = pattern.sub("<redacted>", scrubbed)
    return _IPV4_RE.sub(
        lambda m: m.group(0) if m.group(0) == "127.0.0.1" else "<redacted-ip>",
        scrubbed,
    )


def _walk_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if isinstance(obj, str):
        items.append((prefix, obj))
    elif isinstance(obj, list):
        for idx, elem in enumerate(obj):
            items.extend(_walk_strings(elem, f"{prefix}[{idx}]"))
    elif isinstance(obj, dict):
        for key, val in obj.items():
            items.extend(_walk_strings(key, f"{prefix}.{key}(key)"))
            items.extend(_walk_strings(val, f"{prefix}.{key}"))
    return items


def redact_and_verify_public_payload(
    payload: Any, *, allow_loopback: bool = True
) -> None:
    """Fail closed if a public output dict/text contains internal paths, hosts, IPs, or tokens."""
    text = (
        payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    )
    findings = _scan_text(text, context="public_payload", allow_loopback=allow_loopback)
    if findings:
        raise ValidationError("redaction gate blocked output: " + "; ".join(findings))


def _validate_env_block(
    env: Any,
    *,
    external_env: set[str],
    context: str,
) -> None:
    checked = _check_str_dict(env, context=context)
    for name, val in checked.items():
        if name in FORBIDDEN_RECIPE_ENV:
            raise ValidationError(
                f"{context}: runtime-mode env {name!r} must not be set in recipe"
            )
        if not name.startswith(ALLOWED_ENV_PREFIXES):
            raise ValidationError(
                f"{context}: env {name!r} does not match allowed prefixes"
            )
        if (name.startswith(EXTERNAL_ENV_PREFIXES) or name in EXTERNAL_ENV_EXACT) and (
            name not in external_env
        ):
            raise ValidationError(
                f"{context}: external env {name!r} must be listed in ppu.external_env"
            )
        unknown_ph = sorted(
            set(_PLACEHOLDER_RE.findall(val)) - set(TOPOLOGY_PLACEHOLDERS)
        )
        if unknown_ph:
            raise ValidationError(
                f"{context}: env {name!r} has unknown placeholder(s): "
                f"{', '.join(unknown_ph)}"
            )


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_hf_model_id(value: Any, *, context: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{context} must be non-empty string")
    if not _HF_REPO_ID_RE.fullmatch(value):
        raise ValidationError(
            f"{context} must be a valid owner/name Hugging Face repo ID: {value!r}"
        )
    owner, repo = value.split("/", 1)
    if owner.endswith(("-", ".")) or repo.endswith(("-", ".")) or len(repo) > 96:
        raise ValidationError(
            f"{context} violates Hugging Face repo ID rules (max 96 chars for name): {value!r}"
        )


def _validate_modelscope_repo_id(value: Any, *, context: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{context} must be non-empty string")
    if not _HF_REPO_ID_RE.fullmatch(value) or ".." in value:
        raise ValidationError(
            f"{context} must be a valid owner/name ModelScope repo ID: {value!r}"
        )
    owner, repo = value.split("/", 1)
    if owner.endswith(("-", ".")) or repo.endswith(("-", ".")) or len(repo) > 200:
        raise ValidationError(
            f"{context} violates ModelScope repo ID rules (max 200 chars for name): {value!r}"
        )


def _validate_flag_list(
    tokens: Any, *, context: str, allow_policy_flags: bool = False
) -> None:
    raw = _check_str_list(tokens, context=context)
    parsed_entries = _parse_flag_entries(raw)
    _reject_dotted_cli_flags(parsed_entries, context=context)
    for flag, val, _ in parsed_entries:
        if not allow_policy_flags and flag in FORBIDDEN_RECIPE_FLAGS:
            raise ValidationError(
                f"{context}: policy/runtime flag {flag!r} must not be hardcoded in recipe"
            )
        if flag == "--gpu-memory-utilization":
            if val is None:
                raise ValidationError(
                    f"{context}: --gpu-memory-utilization requires a float in (0.0, 1.0]"
                )
            try:
                util = float(val)
            except ValueError as exc:
                raise ValidationError(
                    f"{context}: --gpu-memory-utilization must be a float in (0.0, 1.0], got {val!r}"
                ) from exc
            if not (0.0 < util <= 1.0):
                raise ValidationError(
                    f"{context}: --gpu-memory-utilization must be in (0.0, 1.0], got {val!r}"
                )
        if flag in JSON_FLAGS:
            if val is None:
                raise ValidationError(f"{context}: JSON flag {flag} requires a value")
            if "`" in val or "$(" in val:
                raise ValidationError(
                    f"{context}: JSON flag {flag} must not contain shell substitution"
                )
            try:
                parsed = json.loads(val)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"{context}: JSON flag {flag} invalid JSON: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValidationError(
                    f"{context}: JSON flag {flag} must decode to a JSON object"
                )
            _validate_json_placeholders(flag, parsed, context=context)
        elif val is not None:
            unknown_ph = sorted(
                set(_PLACEHOLDER_RE.findall(val)) - set(TOPOLOGY_PLACEHOLDERS)
            )
            if unknown_ph:
                raise ValidationError(
                    f"{context}: flag {flag} has unknown placeholder(s): "
                    f"{', '.join(unknown_ph)}"
                )


def _validate_json_placeholders(
    flag: str, value: Mapping[str, Any], *, context: str
) -> None:
    if flag == "--speculative-config" and value.get("model") == DRAFT_MODEL_PLACEHOLDER:
        value = {key: item for key, item in value.items() if key != "model"}
    unknown = sorted(_find_placeholders_in_obj(value) - TOPOLOGY_PLACEHOLDERS.keys())
    if unknown:
        raise ValidationError(
            f"{context}: JSON flag {flag} has unknown placeholder(s): {', '.join(unknown)}"
        )


_HUMAN_READABLE_INT_RE = re.compile(r"^(\d+(?:\.\d+)?)([kKmMgGtT])$")
_DECIMAL_INT_MULTIPLIERS: dict[str, int] = {
    "k": 10**3,
    "m": 10**6,
    "g": 10**9,
    "t": 10**12,
}
_BINARY_INT_MULTIPLIERS: dict[str, int] = {
    "K": 2**10,
    "M": 2**20,
    "G": 2**30,
    "T": 2**40,
}
_HUMAN_READABLE_INT_OR_AUTO_FLAGS = frozenset({"--max-model-len"})
_HUMAN_READABLE_INT_FLAGS = frozenset(
    {
        "--kv-cache-memory-bytes",
        "--max-num-batched-tokens",
        "--max-num-queued-tokens",
        "--max-num-scheduled-tokens",
        "--safetensors-prefetch-block-size",
    }
)
_INT_FLAGS = frozenset(
    {
        "--api-server-count",
        "--block-size",
        "--cpu-distributed-timeout-seconds",
        "--data-parallel-rank",
        "--data-parallel-rpc-port",
        "--data-parallel-size",
        "--data-parallel-size-local",
        "--data-parallel-start-rank",
        "--data-parallel-supervisor-port",
        "--distributed-timeout-seconds",
        "--grpc-port",
        "--master-port",
        "--max-num-seqs",
        "--nnodes",
        "--node-rank",
        "--pipeline-parallel-size",
        "--port",
        "--prefill-context-parallel-size",
        "--seed",
        "--tensor-parallel-size",
    }
)
_FLOAT_FLAGS = frozenset({"--gpu-memory-utilization"})


def _parse_human_readable_int(raw: str) -> int:
    """Parse vLLM human-readable integers (decimal k/m/g/t, binary K/M/G/T, or plain int)."""
    text = raw.strip()
    match = _HUMAN_READABLE_INT_RE.fullmatch(text)
    if match:
        number, suffix = match.groups()
        if suffix in _DECIMAL_INT_MULTIPLIERS:
            return int(float(number) * _DECIMAL_INT_MULTIPLIERS[suffix])
        return int(number) * _BINARY_INT_MULTIPLIERS[suffix]
    return int(text)


def _parse_human_readable_int_or_auto(raw: str) -> int:
    """Parse vLLM ``--max-model-len`` values where ``auto`` and ``-1`` are equivalent."""
    text = raw.strip()
    if text == "-1" or text.lower() == "auto":
        return -1
    return _parse_human_readable_int(text)


def _canonical_flag_value(flag: str, val: str | None) -> str | None:
    if val is None:
        return None
    if flag in JSON_FLAGS:
        return json.dumps(json.loads(val), separators=(",", ":"), sort_keys=True)
    try:
        if flag in _HUMAN_READABLE_INT_OR_AUTO_FLAGS:
            return str(_parse_human_readable_int_or_auto(val))
        if flag in _HUMAN_READABLE_INT_FLAGS:
            return str(_parse_human_readable_int(val))
        if flag in _INT_FLAGS:
            return str(int(val.strip()))
        if flag in _FLOAT_FLAGS:
            return repr(0.0 + float(val.strip()))
    except ValueError:
        return val
    return val


def _canonical_serving_signature(
    resolved: Mapping[str, Any],
) -> tuple[tuple[tuple[str, str | None], ...], tuple[tuple[str, str], ...]]:
    """Normalize resolved flags and server environment for no-op comparison."""
    parsed_flags: dict[str, str | None] = {
        flag: _canonical_flag_value(flag, val)
        for flag, val, _ in _parse_flag_entries(list(resolved["flags"]))
    }
    return (
        tuple(sorted(parsed_flags.items())),
        tuple(sorted(dict(resolved["server_env"]).items())),
    )


def _validate_non_noop_long_context_presets(
    expanded_entries: Sequence[tuple[str, str | None, str, Mapping[str, Any]]],
    *,
    context: str,
) -> None:
    baseline_by_target: dict[
        tuple[str, str],
        tuple[tuple[tuple[str, str | None], ...], tuple[tuple[str, str], ...]],
    ] = {}
    prefill_by_target: dict[
        tuple[str, str],
        tuple[tuple[tuple[str, str | None], ...], tuple[tuple[str, str], ...]],
    ] = {}
    for vname, pname, target_hw, resolved in expanded_entries:
        sig = _canonical_serving_signature(resolved)
        if pname is None:
            baseline_by_target[(vname, target_hw)] = sig
        elif pname == "prefill":
            prefill_by_target[(vname, target_hw)] = sig

    for vname, pname, target_hw, resolved in expanded_entries:
        if pname not in LONG_CONTEXT_PRESET_SLOTS:
            continue
        target = (vname, target_hw)
        sig = _canonical_serving_signature(resolved)
        if target in baseline_by_target and sig == baseline_by_target[target]:
            raise ValidationError(
                f"{context}.presets.{pname}: no-op long-context preset for "
                f"variant={vname!r}, hardware={target_hw!r} resolves to the same "
                f"(flags, server_env) as the variant baseline; declare {pname!r} "
                "only when it adds actual long-context serving overrides"
            )
        if target in prefill_by_target and sig == prefill_by_target[target]:
            raise ValidationError(
                f"{context}.presets.{pname}: no-op long-context preset for "
                f"variant={vname!r}, hardware={target_hw!r} resolves to the same "
                f"(flags, server_env) as preset 'prefill'; declare {pname!r} "
                "only when it adds actual long-context serving overrides"
            )


def _validate_preset_settings(
    settings: Mapping[str, Any],
    *,
    preset: str,
    features: Mapping[str, Any],
    external_env: set[str],
    context: str,
) -> None:
    if "command" in settings:
        _validate_forward_command(
            settings["command"], context=f"{context}.command", preset=preset
        )
    if "topology" in settings:
        pd_roles = {"pd_prefill": "prefill", "pd_decode": "decode"}
        topo = _validate_topology_block(
            settings["topology"],
            context=f"{context}.topology",
            allow_role=True,
            expected_role=pd_roles.get(preset),
        )
        if preset in pd_roles and topo["kind"] != "pd_disagg":
            raise ValidationError(f"{context}.topology.kind must be 'pd_disagg'")
        if topo["kind"] == "pd_disagg" and preset not in pd_roles:
            raise ValidationError(
                f"{context}: pd_disagg topology must use paired 'pd_prefill' and "
                "'pd_decode' preset slots"
            )
    if "tp" in settings and (type(settings["tp"]) is not int or settings["tp"] <= 0):
        raise ValidationError(f"{context}.tp must be positive int")
    if "select" in settings:
        select = _check_keys(
            settings["select"], allowed={"features"}, context=f"{context}.select"
        )
        selections = _check_keys(
            select.get("features", {}),
            allowed=set(features),
            context=f"{context}.select.features",
        )
        for name, selection in selections.items():
            if isinstance(selection, bool):
                continue
            if (
                not isinstance(selection, str)
                or not selection
                or selection not in features[name].get("modes", {})
            ):
                raise ValidationError(
                    f"{context}.select.features.{name} must be a boolean or select a known mode"
                )
    _check_str_list(settings.get("remove_args", []), context=f"{context}.remove_args")
    json_args = _check_keys(
        settings.get("json_args", {}),
        allowed=JSON_FLAGS,
        context=f"{context}.json_args",
    )
    for flag, value in json_args.items():
        if not isinstance(value, dict):
            raise ValidationError(f"{context}.json_args.{flag} invalid")
        _validate_json_placeholders(flag, value, context=f"{context}.json_args.{flag}")
    _validate_flag_list(settings.get("args", []), context=f"{context}.args")
    _validate_env_block(
        settings.get("env", {}), external_env=external_env, context=f"{context}.env"
    )


def _validate_forward_command(
    raw: Any, *, context: str, preset: str = "prefill_light_perf"
) -> None:
    command = _check_str_list(raw, context=context)
    if command[:3] != _FORWARD_BENCH_PREFIX:
        raise ValidationError(f"{context} must start with 'vllm bench forward'")
    case_names: set[str] = set()
    entries = _parse_flag_entries(command[3:])
    # The retention job collects this file relative to the benchmark working directory.
    scenario = preset in LIGHT_PERF_PRESETS
    filename = "forward.json" if scenario else "prefill.json"
    if [value for flag, value, _ in entries if flag == "--output-json"] != [filename]:
        raise ValidationError(f"{context}: expected --output-json {filename}")
    for flag, value, _ in entries:
        if flag not in _FORWARD_BENCH_FLAGS or (
            flag == "--exclude-drafter" and not scenario
        ):
            raise ValidationError(
                f"{context}: unexpected forward benchmark flag {flag!r}"
            )
        if flag == "--case":
            name, _, shape = (value or "").partition("=")
            if (
                not re.fullmatch(r"[a-z0-9_]{1,64}", name)
                or not shape
                or name in case_names
            ):
                raise ValidationError(f"{context}: expected unique NAME=SHAPE cases")
            case_names.add(name)
        elif flag in {"--seed", "--iters", "--samples"}:
            minimum = 0 if flag == "--seed" else 1
            try:
                valid = value is not None and int(value) >= minimum
            except ValueError:
                valid = False
            if not valid:
                requirement = "non-negative" if minimum == 0 else "positive"
                raise ValidationError(
                    f"{context}: {flag} must be a {requirement} integer"
                )
        elif flag == "--kv-len-jitter":
            try:
                valid = value is not None and 0 <= float(value) < 1
            except ValueError:
                valid = False
            if not valid:
                raise ValidationError(f"{context}: --kv-len-jitter must be in [0, 1)")
        elif flag in {"--exclude-sampler", "--exclude-drafter"} and value is not None:
            raise ValidationError(f"{context}: {flag} takes no value")
    if not case_names:
        raise ValidationError(f"{context}: at least one --case is required")
    if scenario:
        flags = {flag for flag, _, _ in entries}
        if float(_flag_value(entries, "--kv-len-jitter") or "nan") != 0:
            raise ValidationError(f"{context}: expected --kv-len-jitter 0")
        if "--exclude-sampler" not in flags:
            raise ValidationError(f"{context}: expected --exclude-sampler")
        if preset.endswith("_verify") and "--exclude-drafter" not in flags:
            raise ValidationError(f"{context}: verify requires --exclude-drafter")
    routing_modes = [value for flag, value, _ in entries if flag == "--routing"]
    if not routing_modes or any(
        mode not in {"real", "balanced", "zipf"} for mode in routing_modes
    ):
        raise ValidationError(
            f"{context}: --routing must explicitly select real, balanced, or zipf"
        )


def _forward_cases(argv: list[str]) -> Iterator[str]:
    return (
        value
        for flag, value, _ in _parse_flag_entries(argv[3:])
        if flag == "--case" and value is not None
    )


def light_perf_cases(resolved: Mapping[str, Any]) -> dict[str, str]:
    """Return the resolved --case arguments in command order, keyed by name."""
    return {case.partition("=")[0]: case for case in _forward_cases(resolved["argv"])}


def _light_perf_requests(case: str) -> Iterator[tuple[int, int, int, bool, int]]:
    """Parse [N*]Q[@K][c][:D] without importing vLLM or expanding N copies."""
    for item in case.partition("=")[2].split(","):
        match = re.fullmatch(
            r"(?:(\d+)\*)?(\d+)(?:@(\d+))?(c)?(?::(\d+))?", item.strip()
        )
        if match is None:
            raise ValidationError(f"Invalid forward request {item!r} in {case!r}")
        n, q, k, chunk, d = match.groups()
        count, query, kv, drafts = int(n or 1), int(q), int(k or q), int(d or 0)
        if (
            count < 1
            or query < 1
            or kv < query
            or (drafts and (query != drafts + 1 or kv == query))
            or (chunk and (kv == query or query == 1 or drafts))
        ):
            raise ValidationError(f"Invalid forward request {item!r} in {case!r}")
        yield count, query, kv, bool(chunk), drafts


def light_perf_max_prefix(case: str) -> int:
    """Largest per-request prefix in a NAME=SHAPE case."""
    return max(kv - query for _, query, kv, _, _ in _light_perf_requests(case))


def _validate_light_perf_shapes(
    preset: str,
    command: list[str],
    engine: list[tuple[str, str | None, bool]],
    *,
    context: str,
) -> None:
    scenario = preset.split("_", 1)[1]
    flags = {flag: value for flag, value, _ in engine}
    if flags.keys() & {"--case", "--shapes", "--output-json", "--profile-dir"}:
        raise ValidationError(f"{context}: supply forward cases and output in command")
    max_len = int(flags["--max-model-len"])
    max_tokens = int(flags["--max-num-batched-tokens"])
    max_seqs = int(flags["--max-num-seqs"])
    if max_tokens < max_seqs:
        raise ValidationError(f"{context}: --max-num-batched-tokens < --max-num-seqs")
    spec = flags.get("--speculative-config")
    draft_limit = 0
    if scenario == "verify":
        draft_limit = json.loads(spec or "{}").get("num_speculative_tokens")
        if type(draft_limit) is not int or draft_limit < 1:
            raise ValidationError(
                f"{context}: verify requires --speculative-config with "
                "positive num_speculative_tokens"
            )
    elif spec is not None:
        raise ValidationError(f"{context}: only verify accepts --speculative-config")

    expected = {"prefill_only", "decode_only"} if scenario == "mixed" else {scenario}
    for case in _forward_cases(command):
        kinds = set()
        seqs = tokens = 0
        for count, query, kv, chunked, drafts in _light_perf_requests(case):
            if kv > max_len:
                raise ValidationError(f"{context}: {case} exceeds --max-model-len")
            if drafts:
                if drafts > draft_limit:
                    raise ValidationError(
                        f"{context}: {case} exceeds draft token limit"
                    )
                kinds.add("verify")
            elif query == kv:
                kinds.add("prefill_only")
            elif query == 1:
                kinds.add("decode_only")
            else:
                kinds.add("chunked" if chunked else "cached")
            seqs += count
            # Model-dependent SWA replay can add tokens at runtime.
            tokens += count * query
        if kinds != expected:
            raise ValidationError(f"{context}: {case} does not match {scenario}")
        if seqs > max_seqs:
            raise ValidationError(f"{context}: {case} exceeds --max-num-seqs")
        if tokens > max_tokens:
            raise ValidationError(f"{context}: {case} exceeds --max-num-batched-tokens")


def _validate_draft_asset(
    assets: Mapping[str, str], repo_id: Any, *, context: str
) -> None:
    if "draft_model" in assets:
        if not assets["draft_model"].strip() or repo_id is None:
            raise ValidationError(
                f"{context}: assets.draft_model requires a non-empty asset key and draft_hf_model_id"
            )


def validate_serving_recipe_structure(
    recipe: dict[str, Any],
    *,
    context: str,
    allow_internal_visibility: bool = False,
    validate_expansions: bool = True,
) -> None:
    """Validate structure, env allowlist, JSON flags, and redaction for ``ppu-serving/v1``."""
    _check_keys(
        recipe,
        allowed={
            "schema_version",
            "meta",
            "ppu",
            "model",
            "features",
            "variants",
            "hardware_overrides",
            "presets",
            "notes",
        },
        required={"schema_version", "ppu", "model"},
        context=context,
    )
    if recipe["schema_version"] != SERVING_SCHEMA:
        raise ValidationError(f"{context}: schema_version must be {SERVING_SCHEMA!r}")

    if "meta" in recipe:
        meta = _check_keys(
            recipe["meta"],
            allowed={
                "title",
                "provider",
                "architecture",
                "context_length",
                "tasks",
                "summary_zh",
            },
            context=f"{context}.meta",
        )
        for key in ("title", "provider", "summary_zh"):
            if key in meta and (
                not isinstance(meta[key], str) or not meta[key].strip()
            ):
                raise ValidationError(f"{context}.meta.{key} must be non-empty string")
        if (
            "architecture" in meta
            and meta["architecture"] not in ALLOWED_META_ARCHITECTURES
        ):
            raise ValidationError(
                f"{context}.meta.architecture invalid: {meta['architecture']!r}; "
                f"expected one of {sorted(ALLOWED_META_ARCHITECTURES)}"
            )
        if "context_length" in meta and (
            type(meta["context_length"]) is not int or meta["context_length"] <= 0
        ):
            raise ValidationError(f"{context}.meta.context_length must be positive int")
        if "tasks" in meta:
            tasks = _check_str_list(meta["tasks"], context=f"{context}.meta.tasks")
            if not tasks:
                raise ValidationError(f"{context}.meta.tasks must be non-empty")
            bad_tasks = sorted(set(tasks) - ALLOWED_META_TASKS)
            if bad_tasks:
                raise ValidationError(
                    f"{context}.meta.tasks has unsupported task(s): {', '.join(bad_tasks)}"
                )

    ppu = _check_keys(
        recipe["ppu"],
        allowed={
            "framework",
            "visibility",
            "upstream_schema",
            "assets",
            "hf_model_id",
            "draft_hf_model_id",
            "golden_model_key",
            "served_name",
            "topology",
            "default_features",
            "external_env",
        },
        required={"framework", "visibility", "assets", "topology"},
        context=f"{context}.ppu",
    )
    if ppu["framework"] not in {"vllm", "sglang"}:
        raise ValidationError(f"{context}.ppu.framework invalid: {ppu['framework']!r}")
    if ppu["visibility"] not in {"public", "internal_restricted"}:
        raise ValidationError(
            f"{context}.ppu.visibility invalid: {ppu['visibility']!r}"
        )
    if ppu["visibility"] == "internal_restricted" and not allow_internal_visibility:
        raise ValidationError(
            f"{context}.ppu.visibility='internal_restricted' is forbidden in public repo"
        )
    assets = _check_keys(
        ppu["assets"],
        allowed={"model", "tokenizer"} | ASSET_PLACEHOLDERS,
        required={"model", "tokenizer"},
        context=f"{context}.ppu.assets",
    )
    _check_str_dict(assets, context=f"{context}.ppu.assets")
    if "draft_hf_model_id" in ppu:
        _validate_hf_model_id(
            ppu["draft_hf_model_id"], context=f"{context}.ppu.draft_hf_model_id"
        )
    _validate_draft_asset(
        assets, ppu.get("draft_hf_model_id"), context=f"{context}.ppu"
    )

    _validate_topology_block(ppu["topology"], context=f"{context}.ppu.topology")

    if "hf_model_id" in ppu:
        _validate_hf_model_id(ppu["hf_model_id"], context=f"{context}.ppu.hf_model_id")
    external_env = set(
        _check_str_list(
            ppu.get("external_env", []), context=f"{context}.ppu.external_env"
        )
    )

    model = _check_keys(
        recipe["model"],
        allowed={"model_id", "base_args", "base_env"},
        required={"model_id", "base_args"},
        context=f"{context}.model",
    )
    if not isinstance(model["model_id"], str) or not model["model_id"]:
        raise ValidationError(f"{context}.model.model_id must be non-empty string")
    _validate_flag_list(model["base_args"], context=f"{context}.model.base_args")
    _validate_env_block(
        model.get("base_env", {}),
        external_env=external_env,
        context=f"{context}.model.base_env",
    )

    features = recipe.get("features", {})
    if not isinstance(features, dict):
        raise ValidationError(f"{context}.features must be mapping")
    for fname in ppu.get("default_features", []):
        if fname not in features:
            raise ValidationError(
                f"{context}.ppu.default_features references unknown feature {fname!r}"
            )
    for fname, fcfg in features.items():
        if not isinstance(fcfg, dict):
            raise ValidationError(f"{context}.features.{fname} must be mapping")
        if "modes" in fcfg:
            _check_keys(
                fcfg,
                allowed={"default_mode", "modes"},
                required={"modes"},
                context=f"{context}.features.{fname}",
            )
            if not isinstance(fcfg["modes"], dict) or not fcfg["modes"]:
                raise ValidationError(
                    f"{context}.features.{fname}.modes must be non-empty mapping"
                )
            if "default_mode" in fcfg and (
                not isinstance(fcfg["default_mode"], str)
                or fcfg["default_mode"] not in fcfg["modes"]
            ):
                raise ValidationError(
                    f"{context}.features.{fname}.default_mode must select a known mode"
                )
            for mname, mcfg in fcfg["modes"].items():
                _check_keys(
                    mcfg,
                    allowed={"args", "env"},
                    context=f"{context}.features.{fname}.modes.{mname}",
                )
                _validate_flag_list(
                    mcfg.get("args", []),
                    context=f"{context}.features.{fname}.modes.{mname}.args",
                )
                _validate_env_block(
                    mcfg.get("env", {}),
                    external_env=external_env,
                    context=f"{context}.features.{fname}.modes.{mname}.env",
                )
        else:
            _check_keys(
                fcfg, allowed={"args", "env"}, context=f"{context}.features.{fname}"
            )
            _validate_flag_list(
                fcfg.get("args", []), context=f"{context}.features.{fname}.args"
            )
            _validate_env_block(
                fcfg.get("env", {}),
                external_env=external_env,
                context=f"{context}.features.{fname}.env",
            )

    if ppu["framework"] == "vllm":
        raw_variants = recipe.get("variants")
        if not isinstance(raw_variants, dict) or not raw_variants:
            raise ValidationError(
                f"{context}.variants must be a non-empty mapping for vllm serving recipes"
            )
        variants_blk = raw_variants
    else:
        variants_blk = recipe.get("variants", {})
        if not isinstance(variants_blk, dict):
            raise ValidationError(f"{context}.variants must be mapping")
    variant_compat_hw_map: dict[str, frozenset[str]] = {}
    for vname, vcfg in variants_blk.items():
        _check_keys(
            vcfg,
            allowed={
                "precision",
                "hardware",
                "topology",
                "extra_args",
                "extra_env",
                "assets",
                "hf_model_id",
                "sources",
                "label",
                "doc_tier",
                "draft_hf_model_id",
                "golden_model_key",
                "served_name",
                "allow_shared_fields",
            },
            required={"precision"},
            context=f"{context}.variants.{vname}",
        )
        allow_shared_list = _check_str_list(
            vcfg.get("allow_shared_fields", []),
            context=f"{context}.variants.{vname}.allow_shared_fields",
        )
        unknown_shared = sorted(set(allow_shared_list) - set(VARIANT_ISOLATED_FIELDS))
        if unknown_shared:
            raise ValidationError(
                f"{context}.variants.{vname}.allow_shared_fields has unsupported field(s): "
                f"{', '.join(unknown_shared)}"
            )
        if len(set(allow_shared_list)) != len(allow_shared_list):
            raise ValidationError(
                f"{context}.variants.{vname}.allow_shared_fields must not contain duplicates"
            )
        compat_hw = _variant_compatible_hardware(
            vcfg, context=f"{context}.variants.{vname}"
        )
        for hw in sorted(compat_hw):
            _validate_hardware_precision(
                hardware=hw,
                precision=vcfg["precision"],
                context=f"{context}.variants.{vname}",
                explicit_hardware=vcfg.get("hardware"),
            )
        variant_compat_hw_map[vname] = compat_hw
        if "topology" in vcfg:
            _validate_topology_block(
                vcfg["topology"], context=f"{context}.variants.{vname}.topology"
            )
        if "assets" in vcfg:
            v_assets = _check_keys(
                vcfg["assets"],
                allowed={"model", "tokenizer"} | ASSET_PLACEHOLDERS,
                required={"model", "tokenizer"},
                context=f"{context}.variants.{vname}.assets",
            )
            _check_str_dict(v_assets, context=f"{context}.variants.{vname}.assets")
        _validate_draft_asset(
            {**assets, **vcfg.get("assets", {})},
            vcfg.get("draft_hf_model_id", ppu.get("draft_hf_model_id")),
            context=f"{context}.variants.{vname}",
        )
        if "hf_model_id" in vcfg:
            _validate_hf_model_id(
                vcfg["hf_model_id"], context=f"{context}.variants.{vname}.hf_model_id"
            )
        if "sources" in vcfg:
            v_sources = _check_keys(
                vcfg["sources"],
                allowed=ALLOWED_SOURCE_HUBS,
                context=f"{context}.variants.{vname}.sources",
            )
            if not v_sources:
                raise ValidationError(
                    f"{context}.variants.{vname}.sources must be non-empty mapping"
                )
            for hub, repo_id in v_sources.items():
                if hub == "modelscope":
                    _validate_modelscope_repo_id(
                        repo_id, context=f"{context}.variants.{vname}.sources.{hub}"
                    )
                else:
                    _validate_hf_model_id(
                        repo_id, context=f"{context}.variants.{vname}.sources.{hub}"
                    )
        if "label" in vcfg and (
            not isinstance(vcfg["label"], str) or not vcfg["label"].strip()
        ):
            raise ValidationError(
                f"{context}.variants.{vname}.label must be non-empty string"
            )
        if "doc_tier" in vcfg and vcfg["doc_tier"] not in ALLOWED_DOC_TIERS:
            raise ValidationError(
                f"{context}.variants.{vname}.doc_tier invalid: {vcfg['doc_tier']!r}; "
                f"expected one of {sorted(ALLOWED_DOC_TIERS)}"
            )
        if "draft_hf_model_id" in vcfg:
            _validate_hf_model_id(
                vcfg["draft_hf_model_id"],
                context=f"{context}.variants.{vname}.draft_hf_model_id",
            )
        for key in ("golden_model_key", "served_name"):
            if key in vcfg and (
                not isinstance(vcfg[key], str) or not vcfg[key].strip()
            ):
                raise ValidationError(
                    f"{context}.variants.{vname}.{key} must be non-empty string"
                )
        _validate_flag_list(
            vcfg.get("extra_args", []), context=f"{context}.variants.{vname}.extra_args"
        )
        _validate_env_block(
            vcfg.get("extra_env", {}),
            external_env=external_env,
            context=f"{context}.variants.{vname}.extra_env",
        )

    if len(variants_blk) > 1:
        top_id = _effective_variant_identity(ppu, model, {})
        eff_ids = {
            vn: _effective_variant_identity(ppu, model, vc)
            for vn, vc in variants_blk.items()
        }
        for vname, vcfg in variants_blk.items():
            if vname == "default":
                continue
            exempt = set(vcfg.get("allow_shared_fields", []))
            vid = eff_ids[vname]
            if "assets" not in exempt:
                if "assets" not in vcfg:
                    raise ValidationError(
                        f"{context}.variants.{vname}: multi-variant recipe requires explicit "
                        f"'assets' on non-default variant {vname!r} "
                        "(or declare allow_shared_fields: [assets])"
                    )
                v_model_asset = vid["assets"]["model"]
                if v_model_asset == top_id["assets"]["model"]:
                    raise ValidationError(
                        f"{context}.variants.{vname}.assets.model ({_safe_diag_repr(v_model_asset)}) "
                        "duplicates default/top-level value "
                        "(set distinct assets or declare allow_shared_fields: [assets])"
                    )
                for other_name, other_id in eff_ids.items():
                    if other_name == vname:
                        continue
                    if v_model_asset == other_id["assets"]["model"]:
                        target = (
                            "default/top-level value"
                            if other_name == "default"
                            else f"variant {other_name!r}"
                        )
                        raise ValidationError(
                            f"{context}.variants.{vname}.assets.model ({_safe_diag_repr(v_model_asset)}) "
                            f"duplicates {target} "
                            "(set distinct assets or declare allow_shared_fields: [assets])"
                        )

            for field in ("hf_model_id", "golden_model_key", "served_name"):
                if field in exempt:
                    continue
                if field not in vcfg:
                    raise ValidationError(
                        f"{context}.variants.{vname}: multi-variant recipe requires explicit "
                        f"{field!r} on non-default variant {vname!r} "
                        f"(or declare allow_shared_fields: [{field}])"
                    )
                val = vid[field]
                if val == top_id[field]:
                    raise ValidationError(
                        f"{context}.variants.{vname}.{field} ({_safe_diag_repr(val)}) duplicates "
                        f"default/top-level value (set distinct {field} or declare "
                        f"allow_shared_fields: [{field}])"
                    )
                for other_name, other_id in eff_ids.items():
                    if other_name == vname:
                        continue
                    if val == other_id[field]:
                        target = (
                            "default/top-level value"
                            if other_name == "default"
                            else f"variant {other_name!r}"
                        )
                        raise ValidationError(
                            f"{context}.variants.{vname}.{field} ({_safe_diag_repr(val)}) duplicates "
                            f"{target} (set distinct {field} or declare "
                            f"allow_shared_fields: [{field}])"
                        )

    for hname, hcfg in recipe.get("hardware_overrides", {}).items():
        if hname not in SUPPORTED_HARDWARE:
            raise ValidationError(
                f"{context}.hardware_overrides: unknown hardware {hname!r}"
            )
        _check_keys(
            hcfg,
            allowed={"extra_args", "extra_env"},
            context=f"{context}.hardware_overrides.{hname}",
        )
        _validate_flag_list(
            hcfg.get("extra_args", []),
            context=f"{context}.hardware_overrides.{hname}.extra_args",
        )
        _validate_env_block(
            hcfg.get("extra_env", {}),
            external_env=external_env,
            context=f"{context}.hardware_overrides.{hname}.extra_env",
        )

    presets_blk = recipe.get("presets", {})
    if not isinstance(presets_blk, dict):
        raise ValidationError(f"{context}.presets must be mapping")
    if ("pd_prefill" in presets_blk) != ("pd_decode" in presets_blk):
        raise ValidationError(
            f"{context}.presets: pd_prefill and pd_decode must be declared as a pair"
        )
    for pname, pcfg in presets_blk.items():
        if pname not in ALLOWED_PRESET_SLOTS:
            raise ValidationError(f"{context}.presets: unknown preset slot {pname!r}")
        preset_context = f"{context}.presets.{pname}"
        command_fields = (
            {"command"}
            if pname == "prefill_light_perf" or pname in LIGHT_PERF_PRESETS
            else set()
        )
        _check_keys(
            pcfg,
            allowed=_PRESET_SETTINGS
            | {"doc_section", "doc_label", "doc_tier", "pd_router"}
            | {"hardware", "variants", "hardware_overrides", "variant_overrides"}
            | command_fields,
            required=command_fields,
            context=preset_context,
        )
        if "doc_section" in pcfg and pcfg["doc_section"] not in ALLOWED_DOC_SECTIONS:
            raise ValidationError(
                f"{context}.presets.{pname}.doc_section invalid: {pcfg['doc_section']!r}; "
                f"expected one of {sorted(ALLOWED_DOC_SECTIONS)}"
            )
        if "doc_label" in pcfg and (
            not isinstance(pcfg["doc_label"], str) or not pcfg["doc_label"].strip()
        ):
            raise ValidationError(
                f"{context}.presets.{pname}.doc_label must be non-empty string"
            )
        if "doc_tier" in pcfg and pcfg["doc_tier"] not in ALLOWED_DOC_TIERS:
            raise ValidationError(
                f"{context}.presets.{pname}.doc_tier invalid: {pcfg['doc_tier']!r}; "
                f"expected one of {sorted(ALLOWED_DOC_TIERS)}"
            )
        if "pd_router" in pcfg:
            if pname not in {"pd_prefill", "pd_decode"}:
                raise ValidationError(
                    f"{context}.presets.{pname}.pd_router is only allowed on pd_prefill/pd_decode"
                )
            router = _check_keys(
                pcfg["pd_router"],
                allowed={"kind", "policy", "kv_connector", "extra_args"},
                required={"kind"},
                context=f"{context}.presets.{pname}.pd_router",
            )
            if router["kind"] not in ALLOWED_PD_ROUTER_KINDS:
                raise ValidationError(
                    f"{context}.presets.{pname}.pd_router.kind invalid: {router['kind']!r}"
                )
            for rkey in ("policy", "kv_connector"):
                if rkey in router and (
                    not isinstance(router[rkey], str) or not router[rkey].strip()
                ):
                    raise ValidationError(
                        f"{context}.presets.{pname}.pd_router.{rkey} must be non-empty string"
                    )
            if "extra_args" in router:
                _parse_flag_entries(
                    _check_str_list(
                        router["extra_args"],
                        context=f"{context}.presets.{pname}.pd_router.extra_args",
                    )
                )
        if "hardware" in pcfg and pcfg["hardware"] not in SUPPORTED_HARDWARE:
            raise ValidationError(
                f"{context}.presets.{pname}.hardware invalid: {pcfg['hardware']!r}"
            )
        if "variants" in pcfg:
            p_variants = _check_str_list(
                pcfg["variants"], context=f"{context}.presets.{pname}.variants"
            )
            if not p_variants:
                raise ValidationError(
                    f"{context}.presets.{pname}.variants must be non-empty"
                )
            for vname in p_variants:
                if vname not in variants_blk:
                    raise ValidationError(
                        f"{context}.presets.{pname}.variants references unknown variant {vname!r}"
                    )
                if (
                    "hardware" in pcfg
                    and pcfg["hardware"] not in variant_compat_hw_map[vname]
                ):
                    raise ValidationError(
                        f"{context}.presets.{pname}: variant {vname!r} compatible hardware "
                        f"{sorted(variant_compat_hw_map[vname])} conflicts with preset hardware {pcfg['hardware']!r}"
                    )
        _validate_preset_settings(
            pcfg,
            preset=pname,
            features=features,
            external_env=external_env,
            context=preset_context,
        )
        allowed_overrides = {
            "hardware_overrides": (
                {pcfg["hardware"]} if "hardware" in pcfg else SUPPORTED_HARDWARE
            ),
            "variant_overrides": pcfg.get("variants", variants_blk),
        }
        for field, allowed in allowed_overrides.items():
            overrides = _check_keys(
                pcfg.get(field, {}),
                allowed=set(allowed),
                context=f"{preset_context}.{field}",
            )
            for key, override in overrides.items():
                override_context = f"{preset_context}.{field}.{key}"
                _check_keys(
                    override,
                    allowed=_PRESET_SETTINGS | command_fields,
                    context=override_context,
                )
                _validate_preset_settings(
                    override,
                    preset=pname,
                    features=features,
                    external_env=external_env,
                    context=override_context,
                )
        if variants_blk:
            matched_variants = [
                vname
                for vname in variants_blk
                if (pcfg.get("variants") is None or vname in pcfg["variants"])
                and (
                    pcfg.get("hardware") is None
                    or pcfg["hardware"] in variant_compat_hw_map[vname]
                )
            ]
            if not matched_variants:
                raise ValidationError(
                    f"{context}.presets.{pname}: matches no compatible variant in recipe"
                )

    for loc, s in _walk_strings(recipe, context):
        findings = _scan_text(s, context=loc, allow_loopback=False)
        if findings:
            raise ValidationError("; ".join(findings))

    if ppu["framework"] == "vllm" and "pd_prefill" in presets_blk:
        all_targets = _iter_variant_preset_targets(recipe, context=context)
        prefill_targets = {
            (vname, target_hw)
            for vname, pname, target_hw in all_targets
            if pname == "pd_prefill"
        }
        decode_targets = {
            (vname, target_hw)
            for vname, pname, target_hw in all_targets
            if pname == "pd_decode"
        }
        if prefill_targets != decode_targets:
            raise ValidationError(
                f"{context}.presets: paired pd_prefill and pd_decode must cover identical "
                f"(variant, hardware) targets, got pd_prefill={sorted(prefill_targets)} "
                f"vs pd_decode={sorted(decode_targets)}"
            )

    if validate_expansions and ppu["framework"] == "vllm":
        expanded_entries = [
            (
                vname,
                pname,
                target_hw,
                _resolve_recipe_from_doc(
                    recipe,
                    recipe_label=context,
                    variant=vname,
                    hardware=target_hw,
                    preset=pname,
                    cache=None,
                    base_env={},
                ),
            )
            for vname, pname, target_hw in _iter_variant_preset_targets(
                recipe, context=context
            )
        ]
        _validate_non_noop_long_context_presets(expanded_entries, context=context)


def validate_dataset_structure(dataset: dict[str, Any], *, context: str) -> None:
    """Validate structure and redaction for ``ppu-dataset/v1``."""
    _check_keys(
        dataset,
        allowed={
            "schema_version",
            "id",
            "version",
            "dataset_asset",
            "subset_list",
            "few_shot_num",
            "few_shot_random",
            "num_expected",
            "scoring",
            "filters",
            "sandbox",
        },
        required={"schema_version", "id", "version", "dataset_asset", "scoring"},
        context=context,
    )
    if dataset["schema_version"] != DATASET_SCHEMA:
        raise ValidationError(f"{context}: schema_version must be {DATASET_SCHEMA!r}")
    if "sandbox" in dataset:
        sb = _check_keys(
            dataset["sandbox"], allowed={"enabled"}, context=f"{context}.sandbox"
        )
        if not isinstance(sb.get("enabled"), bool):
            raise ValidationError(f"{context}.sandbox.enabled must be bool")
    for loc, s in _walk_strings(dataset, context):
        findings = _scan_text(s, context=loc, allow_loopback=False)
        if findings:
            raise ValidationError("; ".join(findings))


def _validate_stage_cache_rules(
    stage: dict[str, Any],
    *,
    resolved_flags: list[str],
    context: str,
) -> None:
    kind = stage.get("kind")
    cache = stage.get("cache")
    cache_mode = stage.get("cache_mode")
    if kind in {"sanity", "evalscope"}:
        if cache != "enabled":
            raise ValidationError(f"{context}: kind={kind!r} requires cache='enabled'")
        if any(
            f in resolved_flags for f in ("--disable-cuda-graph", "--enforce-eager")
        ):
            raise ValidationError(
                f"{context}: kind={kind!r} cannot run with --disable-cuda-graph or --enforce-eager"
            )
    elif kind == "bench":
        if cache == "enabled" and cache_mode not in ALLOWED_CACHE_MODES:
            raise ValidationError(
                f"{context}: bench with cache='enabled' requires cache_mode in {sorted(ALLOWED_CACHE_MODES)}"
            )
        if cache not in {"enabled", "disabled"}:
            raise ValidationError(f"{context}: invalid bench cache={cache!r}")
        bench_input = stage.get("input")
        if isinstance(bench_input, dict) and "range_ratio" in bench_input:
            ratio = bench_input["range_ratio"]
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, int | float)
                or not (0.0 <= float(ratio) < 1.0)
            ):
                raise ValidationError(
                    f"{context}: input.range_ratio must be in [0.0, 1.0), got {ratio!r}"
                )


def _validate_light_perf_groups(groups: Any, *, context: str) -> None:
    fields = {"max_model_len", "max_num_batched_tokens", "max_num_seqs", "cases"}
    _check_keys(
        groups,
        allowed={"prefill"},
        required={"prefill"},
        context=context,
    )
    names = set()
    for group, raw in groups.items():
        label = f"{context}.groups.{group}"
        config = _check_keys(
            raw,
            allowed=fields,
            required=fields,
            context=label,
        )
        for key in config.keys() - {"cases"}:
            if type(config[key]) is not int or config[key] < 1:
                raise ValidationError(f"{label}.{key} must be a positive integer")
        cases = _check_str_list(config["cases"], context=f"{label}.cases")
        if not cases:
            raise ValidationError(f"{label}.cases must not be empty")
        for case in cases:
            name, sep, shape = case.partition("=")
            if (
                not re.fullmatch(r"[a-z0-9_]{1,64}", name)
                or not sep
                or not shape
                or name in names
            ):
                raise ValidationError(f"{label}: expected unique NAME=SHAPE cases")
            names.add(name)


MODEL_SANITY_DEFAULTS = {
    "priority": 0,
    "queue_timeout_minutes": 210,
    "execution_timeout_minutes": 120,
    "recipe_timeout_minutes": 110,
}


def model_sanity_schedule(tier: dict[str, Any], *, context: str) -> dict[str, int]:
    """Higher priority runs first. Leave time for pod cleanup and artifact upload."""
    schedule = MODEL_SANITY_DEFAULTS | _check_keys(
        tier.get("scheduling", {}),
        allowed=set(MODEL_SANITY_DEFAULTS),
        context=f"{context}.scheduling",
    )
    for key, value in schedule.items():
        minimum = 0 if key == "priority" else 1
        if type(value) is not int or not minimum <= value <= 999:
            raise ValidationError(
                f"{context}.scheduling.{key} must be an integer in [{minimum}, 999]"
            )
    execution = schedule["execution_timeout_minutes"]
    if schedule["recipe_timeout_minutes"] >= execution:
        raise ValidationError(
            f"{context}.scheduling.recipe_timeout_minutes must be below execution_timeout_minutes"
        )
    if schedule["queue_timeout_minutes"] + execution > 330:
        raise ValidationError(
            f"{context}.scheduling: queue and execution cannot exceed 330 minutes combined"
        )
    return schedule


def model_sanity_overrides() -> dict[str, dict[str, int]]:
    """Schedules from the workflow ref for older checkouts without this metadata."""
    models_dir = DEFAULT_POLICY_ROOT / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Expected model policy directory at {models_dir}")

    # releases/v0.36.0 has the 810E policies but predates scheduling.
    overrides = {}
    for path in sorted(models_dir.glob("*.yaml")):
        policy = _load_yaml(path)
        tier = policy.get("tiers", {}).get("model_sanity", {})
        if "scheduling" in tier:
            overrides[path.stem] = model_sanity_schedule(tier, context=str(path))
    return overrides


def validate_policy_structure(
    policy: dict[str, Any],
    *,
    context: str,
    base_dir: Path = REPO_ROOT,
) -> None:
    """Validate structure, cache guardrails, and redaction for ``ppu-test-policy/v1``."""
    _check_keys(
        policy,
        allowed={
            "schema_version",
            "model_id",
            "recipe",
            "variant",
            "hardware",
            "frameworks",
            "measurement",
            "accuracy_gate",
            "eval_defaults",
            "stages",
            "tiers",
        },
        required={"schema_version", "model_id", "hardware"},
        context=context,
    )
    if policy["schema_version"] != POLICY_SCHEMA:
        raise ValidationError(f"{context}: schema_version must be {POLICY_SCHEMA!r}")
    if policy["hardware"] not in SUPPORTED_HARDWARE:
        raise ValidationError(
            f"{context}.hardware invalid: {policy['hardware']!r}; "
            f"expected one of {sorted(SUPPORTED_HARDWARE)}"
        )
    if "tiers" not in policy and "stages" not in policy:
        raise ValidationError(f"{context}: policy must define 'tiers' or 'stages'")

    if not isinstance(policy["model_id"], str) or not policy["model_id"].strip():
        raise ValidationError(f"{context}.model_id must be non-empty string")
    if "variant" in policy and (
        not isinstance(policy["variant"], str) or not policy["variant"].strip()
    ):
        raise ValidationError(f"{context}.variant must be non-empty string")
    policy_variant = policy.get("variant", "default")

    recipe_path: Path | None = None
    rec_doc: dict[str, Any] | None = None
    if "recipe" in policy:
        rel = Path(policy["recipe"])
        recipe_path = rel if rel.is_absolute() else (base_dir / rel)
        if not recipe_path.is_file():
            raise ValidationError(
                f"{context}: referenced recipe not found: {policy['recipe']}"
            )
        rec_doc = _load_yaml(recipe_path)
        recipe_model_blk = rec_doc.get("model")
        recipe_model_id = (
            recipe_model_blk.get("model_id")
            if isinstance(recipe_model_blk, Mapping)
            else None
        )
        if not isinstance(recipe_model_id, str) or not recipe_model_id.strip():
            raise ValidationError(
                f"{context}: referenced recipe {policy['recipe']} is missing model.model_id"
            )
        if policy["model_id"] != recipe_model_id:
            raise ValidationError(
                f"{context}: policy model_id {policy['model_id']!r} does not match "
                f"recipe {policy['recipe']} model.model_id {recipe_model_id!r}"
            )
        variants_blk = rec_doc.get("variants", {})
        if policy_variant not in variants_blk:
            raise ValidationError(
                f"{context}: unknown variant {policy_variant!r} in {policy['recipe']}"
            )
        var_cfg = variants_blk[policy_variant]
        _validate_hardware_precision(
            hardware=policy["hardware"],
            precision=var_cfg.get("precision"),
            context=f"{context} ({policy['recipe']}#{policy_variant})",
            explicit_hardware=var_cfg.get("hardware"),
        )
        var_explicit_hw = var_cfg.get("hardware")
        if var_explicit_hw is not None and var_explicit_hw != policy["hardware"]:
            raise ValidationError(
                f"{context}: variant {policy_variant!r} in {policy['recipe']} targets hardware "
                f"{var_explicit_hw!r}, incompatible with policy hardware {policy['hardware']!r}"
            )

    tiers = policy.get("tiers", {})
    if tiers:
        _check_keys(
            tiers,
            allowed=POLICY_TIERS,
            context=f"{context}.tiers",
        )
    if tiers:
        if "light_perf" in tiers:
            light_perf_context = f"{context}.tiers.light_perf"
            light_perf = _check_keys(
                tiers["light_perf"],
                allowed={"groups", "preset", "presets", "group_by_topology"},
                context=light_perf_context,
            )
            if recipe_path is None or rec_doc is None:
                raise ValidationError(f"{light_perf_context} requires a recipe")
            if len(light_perf.keys() - {"group_by_topology"}) != 1:
                raise ValidationError(
                    f"{light_perf_context} requires exactly one of groups or preset or presets"
                )
            if "group_by_topology" in light_perf and (
                type(light_perf["group_by_topology"]) is not bool
                or "presets" not in light_perf
            ):
                raise ValidationError(
                    f"{light_perf_context}.group_by_topology must be a boolean "
                    "and requires a presets list"
                )
            if "groups" in light_perf:
                _validate_light_perf_groups(
                    light_perf["groups"], context=light_perf_context
                )
            elif "presets" in light_perf:
                names = _check_str_list(
                    light_perf["presets"], context=f"{light_perf_context}.presets"
                )
                if not names or not all(names) or len(names) != len(set(names)):
                    raise ValidationError(
                        f"{light_perf_context}.presets requires non-empty unique preset names"
                    )
                if (
                    "group_by_topology" in light_perf
                    and not LIGHT_PERF_PRESETS.issuperset(names)
                ):
                    raise ValidationError(
                        f"{light_perf_context}.group_by_topology only supports TP, TEP and DEP scenario presets"
                    )
            elif not isinstance(light_perf["preset"], str) or not light_perf["preset"]:
                raise ValidationError(
                    f"{light_perf_context}.preset must be a preset name"
                )
            validate_serving_recipe_structure(
                rec_doc, context=str(recipe_path), validate_expansions=False
            )
            devices_by_topology = {}
            for preset in light_perf.get("presets", [light_perf.get("preset")]):
                resolved = _resolve_recipe_from_doc(
                    rec_doc,
                    recipe_label=str(recipe_path),
                    tier="light_perf",
                    variant=policy_variant,
                    hardware=policy["hardware"],
                    preset=preset,
                )
                if light_perf.get("group_by_topology"):
                    topology = preset.partition("_")[0]
                    devices = resolved["ppu_count"]
                    if devices_by_topology.setdefault(topology, devices) != devices:
                        raise ValidationError(
                            f"{light_perf_context}: grouped {topology} presets "
                            "must use the same device count"
                        )
        if "fast_sanity" in tiers:
            fs = _check_keys(
                tiers["fast_sanity"],
                allowed={
                    "dummy_weights",
                    "layer_override",
                    "fallback_full_layers",
                    "cache",
                    "preset",
                    "probe",
                    "pr_default",
                },
                required={"dummy_weights", "cache", "probe"},
                context=f"{context}.tiers.fast_sanity",
            )
            if "pr_default" in fs and type(fs["pr_default"]) is not bool:
                raise ValidationError(
                    f"{context}.tiers.fast_sanity.pr_default must be boolean"
                )
            if fs["cache"] != "enabled":
                raise ValidationError(
                    f"{context}.tiers.fast_sanity.cache must be 'enabled'"
                )
            if type(fs["dummy_weights"]) is not bool:
                raise ValidationError(
                    f"{context}.tiers.fast_sanity.dummy_weights must be boolean"
                )
            if "layer_override" in fs:
                lo = fs["layer_override"]
                if lo is not None and lo != "auto" and (type(lo) is not int or lo < 1):
                    raise ValidationError(
                        f"{context}.tiers.fast_sanity.layer_override must be a positive integer, 'auto', or null"
                    )
            if (
                "fallback_full_layers" in fs
                and type(fs["fallback_full_layers"]) is not bool
            ):
                raise ValidationError(
                    f"{context}.tiers.fast_sanity.fallback_full_layers must be boolean"
                )
            probe_context = f"{context}.tiers.fast_sanity.probe"
            if not isinstance(fs["probe"], dict):
                raise ValidationError(f"{probe_context} must be mapping")
            if "long_prefill_tokens" in fs["probe"]:
                tokens = fs["probe"]["long_prefill_tokens"]
                if type(tokens) is not int or not 1 <= tokens <= 65536:
                    raise ValidationError(
                        f"{probe_context}.long_prefill_tokens must be an integer in [1, 65536]"
                    )
            if "stream" in fs["probe"]:
                stream_context = f"{probe_context}.stream"
                stream = _check_keys(
                    fs["probe"]["stream"],
                    allowed={"max_tokens", "enable_thinking"},
                    required={"max_tokens"},
                    context=stream_context,
                )
                budget = stream["max_tokens"]
                if type(budget) is not int or not 1 <= budget <= 128:
                    raise ValidationError(
                        f"{stream_context}.max_tokens must be an integer in [1, 128]"
                    )
                if (
                    "enable_thinking" in stream
                    and type(stream["enable_thinking"]) is not bool
                ):
                    raise ValidationError(
                        f"{stream_context}.enable_thinking must be boolean"
                    )
            if recipe_path is not None:
                resolve_recipe(
                    recipe_path,
                    variant=policy_variant,
                    hardware=policy["hardware"],
                    preset=fs.get("preset"),
                    cache=fs.get("cache"),
                    tier="fast_sanity",
                    base_env={},
                )
        if "model_sanity" in tiers:
            ms = _check_keys(
                tiers["model_sanity"],
                allowed={"stages", "scheduling"},
                required={"stages"},
                context=f"{context}.tiers.model_sanity",
            )
            model_sanity_schedule(ms, context=f"{context}.tiers.model_sanity")
            if not isinstance(ms["stages"], list):
                raise ValidationError(
                    f"{context}.tiers.model_sanity.stages must be a list"
                )
            seen_kinds: set[str] = set()
            for idx, stage in enumerate(ms["stages"]):
                _check_keys(
                    stage,
                    allowed={
                        "id",
                        "kind",
                        "cache",
                        "cache_mode",
                        "preset",
                        "dataset",
                        "limit",
                        "seed",
                        "eval_batch_size",
                        "generation",
                        "probe",
                        "engine",
                        "input",
                        "concurrencies",
                        "request_count_by_concurrency",
                        "warmup_count_by_concurrency",
                    },
                    required={"id", "kind", "cache"},
                    context=f"{context}.tiers.model_sanity.stages[{idx}]",
                )
                stage_kind = stage["kind"]
                if stage_kind not in {"sanity", "evalscope", "bench"}:
                    raise ValidationError(
                        f"{context}.tiers.model_sanity.stages[{idx}]: invalid kind {stage_kind!r}"
                    )
                if stage_kind in seen_kinds:
                    raise ValidationError(
                        f"{context}.tiers.model_sanity: duplicate stage kind {stage_kind!r}"
                    )
                seen_kinds.add(stage_kind)
                flags: list[str] = []
                if recipe_path is not None:
                    resolved = resolve_recipe(
                        recipe_path,
                        variant=policy_variant,
                        hardware=policy["hardware"],
                        preset=stage.get("preset"),
                        cache=stage.get("cache"),
                        tier="model_sanity",
                        base_env={},
                    )
                    flags = resolved["flags"]
                _validate_stage_cache_rules(
                    stage,
                    resolved_flags=flags,
                    context=f"{context}.tiers.model_sanity.stages[{idx}]",
                )
                if stage.get("cache") != "enabled":
                    raise ValidationError(
                        f"{context}.tiers.model_sanity.stages[{idx}]: requires cache='enabled' for shared model_sanity server"
                    )
                dataset_ref = stage.get("dataset")
                if dataset_ref is not None:
                    if not isinstance(dataset_ref, str) or "@" not in dataset_ref:
                        raise ValidationError(
                            f"{context}.tiers.model_sanity.stages[{idx}].dataset must be <id>@<version>"
                        )
                    ds_id, ds_ver = dataset_ref.split("@", 1)
                    ds_path = (
                        base_dir
                        / "tests"
                        / "ppu"
                        / "policy"
                        / "datasets"
                        / f"{ds_id}.yaml"
                    )
                    if not ds_path.is_file():
                        raise ValidationError(
                            f"{context}: referenced dataset definition not found: {dataset_ref}"
                        )
                    ds_doc = _load_yaml(ds_path)
                    if (
                        ds_doc.get("id") != ds_id
                        or str(ds_doc.get("version")) != ds_ver
                    ):
                        raise ValidationError(
                            f"{context}: dataset {dataset_ref} version mismatch in {ds_path}"
                        )
            missing_kinds = sorted({"sanity", "evalscope", "bench"} - seen_kinds)
            if missing_kinds:
                raise ValidationError(
                    f"{context}.tiers.model_sanity: missing required stage kind(s): {', '.join(missing_kinds)}"
                )
            stage_presets = {stage.get("preset") for stage in ms["stages"]}
            if len(stage_presets) > 1:
                raise ValidationError(
                    f"{context}.tiers.model_sanity: all shared-server stages must agree on preset, got {sorted(str(p) for p in stage_presets)}"
                )

    for idx, stage in enumerate(policy.get("stages", [])):
        _validate_stage_cache_rules(
            stage, resolved_flags=[], context=f"{context}.stages[{idx}]"
        )

    for loc, s in _walk_strings(policy, context):
        findings = _scan_text(s, context=loc, allow_loopback=False)
        if findings:
            raise ValidationError("; ".join(findings))


def _build_vllm_serve_parser() -> argparse.ArgumentParser:
    """Build the real ``vllm serve`` ArgumentParser with PPU plugin patches loaded."""
    plugins = importlib.import_module("vllm.plugins")
    plugins.load_general_plugins()
    try:
        serve_mod = importlib.import_module("vllm.entrypoints.cli.serve")
        argparse_utils = importlib.import_module("vllm.utils.argparse_utils")
        root_parser = argparse_utils.FlexibleArgumentParser(prog="vllm")
        subparsers = root_parser.add_subparsers(dest="subcommand")
        return serve_mod.ServeSubcommand().subparser_init(subparsers)
    except Exception:
        try:
            cli_args = importlib.import_module("vllm.entrypoints.common.cli_args")
        except ImportError:
            cli_args = importlib.import_module("vllm.entrypoints.openai.cli_args")
        argparse_utils = importlib.import_module("vllm.utils.argparse_utils")
        return cli_args.make_arg_parser(argparse_utils.FlexibleArgumentParser())


def _build_vllm_forward_parser(*, load_plugins: bool = True) -> argparse.ArgumentParser:
    """Build the parser used by ``vllm bench forward``."""
    if load_plugins:
        importlib.import_module("vllm.plugins").load_general_plugins()
    argparse_utils = importlib.import_module("vllm.utils.argparse_utils")
    parser = argparse_utils.FlexibleArgumentParser(add_help=False)
    importlib.import_module("vllm.benchmarks.forward.main").add_cli_args(parser)
    return parser


def validate_flags_with_parser(
    parser: argparse.ArgumentParser,
    flags: list[str],
    *,
    context: str,
    subcommand: str = "serve",
) -> None:
    """Validate every ``--flag`` and parsed types/choices against an argparse parser."""
    option_actions = getattr(parser, "_option_string_actions", {})
    for flag, _, _ in _parse_flag_entries(flags):
        if flag not in option_actions:
            raise ValidationError(f"{context}: unknown vLLM {subcommand} flag {flag!r}")

    has_positional = subcommand == "serve" and any(
        not action.option_strings for action in parser._actions
    )
    test_argv = ["placeholder/model", *flags] if has_positional else list(flags)
    orig_error = parser.error
    errors: list[str] = []

    def _capture_error(message: str) -> None:
        errors.append(message)
        raise SystemExit(2)

    parser.error = _capture_error  # type: ignore[method-assign]
    try:
        parser.parse_args(test_argv)
    except SystemExit as exc:
        detail = "; ".join(errors) if errors else f"exit={exc.code}"
        raise ValidationError(f"{context}: parser rejected args: {detail}") from exc
    finally:
        parser.error = orig_error  # type: ignore[method-assign]


def iter_recipe_catalog_entries(
    recipe_path: Path,
    recipe: dict[str, Any] | None = None,
    *,
    allow_internal_visibility: bool = False,
    validate_long_context_presets: bool = True,
) -> list[dict[str, Any]]:
    """Expand every compatible ``variant x preset`` entry (including each variant baseline)."""
    rdoc = recipe if recipe is not None else _load_yaml(recipe_path)
    validate_serving_recipe_structure(
        rdoc,
        context=str(recipe_path),
        allow_internal_visibility=allow_internal_visibility,
        validate_expansions=False,
    )
    entries: list[dict[str, Any]] = []
    for vname, pname, target_hw in _iter_variant_preset_targets(
        rdoc, context=str(recipe_path)
    ):
        resolved = _resolve_recipe_from_doc(
            rdoc,
            recipe_label=str(recipe_path),
            variant=vname,
            hardware=target_hw,
            preset=pname,
            cache=None,
            base_env={},
        )
        entries.append(
            {
                "recipe_path": recipe_path,
                "variant": vname,
                "preset": pname,
                "hardware": target_hw,
                "resolved": resolved,
            }
        )
    if validate_long_context_presets and rdoc.get("ppu", {}).get("framework") == "vllm":
        _validate_non_noop_long_context_presets(
            [
                (
                    item["variant"],
                    item["preset"],
                    item["hardware"],
                    item["resolved"],
                )
                for item in entries
            ],
            context=str(recipe_path),
        )
    return entries


def _collect_all_recipe_flag_sets(
    recipe_path: Path,
    recipe: dict[str, Any],
    *,
    catalog_entries: Sequence[dict[str, Any]] | None = None,
) -> list[tuple[str, str, list[str]]]:
    sets: list[tuple[str, str, list[str]]] = []
    entries = (
        list(catalog_entries)
        if catalog_entries is not None
        else iter_recipe_catalog_entries(recipe_path, recipe)
    )
    for item in entries:
        vname = item["variant"]
        pname = item["preset"]
        hw = item["hardware"]
        label = (
            f"{recipe_path.name}:{vname}:{hw}:baseline"
            if pname is None
            else f"{recipe_path.name}:{vname}:{hw}:{pname}"
        )
        resolved = item["resolved"]
        if resolved["argv"][:3] == _FORWARD_BENCH_PREFIX:
            forward_args, _ = substitute_validation_placeholders(
                resolved["argv"][3:], resolved["server_env"]
            )
            sets.append(("bench forward", label, forward_args))
        else:
            sub_flags, _ = _validate_resolved_topology_and_placeholders(
                resolved, context=label, base_env={}
            )
            sets.append(("serve", label, sub_flags))
        if (
            pname is None
            and vname == "default"
            and item["resolved"]["topology"]["kind"] == "single_node"
        ):
            fs_res = _resolve_recipe_from_doc(
                recipe,
                recipe_label=str(recipe_path),
                variant=vname,
                hardware=hw,
                cache="enabled",
                dummy_weights=True,
                layer_override=2,
                base_env={},
            )
            fs_flags, _ = _validate_resolved_topology_and_placeholders(
                fs_res, context=f"{recipe_path.name}:{hw}:fast_sanity_2l", base_env={}
            )
            sets.append(("serve", f"{recipe_path.name}:{hw}:fast_sanity_2l", fs_flags))

    for feat_name, feat_cfg in recipe.get("features", {}).items():
        if "modes" in feat_cfg:
            for mode_name, mode_cfg in feat_cfg["modes"].items():
                sub_f, _ = substitute_validation_placeholders(
                    list(mode_cfg.get("args", [])), {}
                )
                sets.append(
                    (
                        "serve",
                        f"{recipe_path.name}:feature:{feat_name}.{mode_name}",
                        sub_f,
                    )
                )
        else:
            sub_f, _ = substitute_validation_placeholders(
                list(feat_cfg.get("args", [])), {}
            )
            sets.append(("serve", f"{recipe_path.name}:feature:{feat_name}", sub_f))
    return sets


def _recipes_root(repo_root: Path | None = None) -> Path:
    return (repo_root or REPO_ROOT) / _RECIPES_REL


def _policy_root(repo_root: Path | None = None) -> Path:
    return (repo_root or REPO_ROOT) / _POLICY_REL


def _is_canonical_recipe_path(path: Path, *, repo_root: Path) -> bool:
    abs_path = path.resolve()
    recipes_root = _recipes_root(repo_root).resolve()
    return (
        abs_path.is_relative_to(recipes_root)
        and abs_path.suffix == ".yaml"
        and not abs_path.name.startswith(".")
    )


def _iter_repo_yaml_files(repo_root: Path) -> list[Path]:
    root = repo_root.resolve()
    if (root / ".git").exists():
        proc = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={root}",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "*.yaml",
                "*.yml",
                ":(glob)**/*.yaml",
                ":(glob)**/*.yml",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            found: list[Path] = []
            for raw in proc.stdout.split(b"\0"):
                if not raw:
                    continue
                candidate = root / os.fsdecode(raw)
                if candidate.is_file():
                    found.append(candidate)
            return sorted(set(found))

    walked: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _STRAY_SCAN_PRUNE_DIRS and not d.startswith(".venv")
        )
        for fname in sorted(filenames):
            if fname.endswith((".yaml", ".yml")):
                candidate = Path(dirpath) / fname
                if candidate.is_file():
                    walked.append(candidate)
    return walked


def _unescape_yaml_scalar_text(raw: str) -> str:
    return _YAML_ESCAPE_RE.sub(
        lambda m: chr(int(m.group(1) or m.group(2) or m.group(3), 16)),
        raw,
    )


def _text_has_stray_serving_schema(text: str) -> bool:
    for match in _STRAY_SERVING_SCHEMA_RE.finditer(text):
        raw_val = match.group(2).strip()
        if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in {"'", '"'}:
            raw_val = raw_val[1:-1]
        if (
            raw_val == SERVING_SCHEMA
            or _unescape_yaml_scalar_text(raw_val) == SERVING_SCHEMA
        ):
            return True
    return False


def _mapping_node_has_serving_schema(
    node: yaml.Node,
    seen: set[int] | None = None,
) -> bool:
    if not isinstance(node, yaml.MappingNode):
        return False
    visited = seen if seen is not None else set()
    node_id = id(node)
    if node_id in visited:
        return False
    visited.add(node_id)
    for k_node, v_node in node.value:
        if (
            isinstance(k_node, yaml.ScalarNode)
            and k_node.value == "schema_version"
            and isinstance(v_node, yaml.ScalarNode)
            and v_node.value == SERVING_SCHEMA
        ):
            return True
        if (
            isinstance(k_node, yaml.ScalarNode)
            and k_node.tag == "tag:yaml.org,2002:merge"
        ):
            if isinstance(
                v_node, yaml.MappingNode
            ) and _mapping_node_has_serving_schema(v_node, visited):
                return True
            if isinstance(v_node, yaml.SequenceNode) and any(
                _mapping_node_has_serving_schema(item, visited) for item in v_node.value
            ):
                return True
    return False


def scan_stray_serving_recipes(repo_root: Path | None = None) -> list[Path]:
    """Fail closed if any ``ppu-serving/v1`` YAML exists outside ``recipes/models/*.yaml``."""
    root = (repo_root or REPO_ROOT).resolve()
    stray: list[Path] = []
    for path in _iter_repo_yaml_files(root):
        if _is_canonical_recipe_path(path, repo_root=root):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        matched = False
        try:
            for doc_node in yaml.compose_all(text):
                if doc_node is not None and _mapping_node_has_serving_schema(doc_node):
                    matched = True
                    break
        except yaml.YAMLError:
            for chunk in re.split(r"(?m)^(?:---|\.\.\.)(?=$|[\s#])", text):
                try:
                    doc_node = yaml.compose(chunk)
                except yaml.YAMLError:
                    continue
                if doc_node is not None and _mapping_node_has_serving_schema(doc_node):
                    matched = True
                    break
        if not matched and _text_has_stray_serving_schema(text):
            matched = True
        if matched:
            stray.append(path)
    if stray:
        rels = ", ".join(
            p.resolve().relative_to(root).as_posix() for p in sorted(stray)
        )
        raise ValidationError(
            f"stray {SERVING_SCHEMA!r} recipe file(s) outside {_RECIPES_REL.as_posix()}/*.yaml: "
            f"{rels}"
        )
    return []


def validate_paths(
    paths: list[Path],
    *,
    vllm_parser_mode: str = "auto",
    parser: argparse.ArgumentParser | None = None,
    allow_internal_visibility: bool = False,
    check_repo_stray_recipes: bool = False,
) -> dict[str, Any]:
    """Validate recipe, dataset, and policy YAML files."""
    if vllm_parser_mode not in {"auto", "required", "skip"}:
        raise ValidationError(f"invalid vllm_parser_mode: {vllm_parser_mode!r}")

    if check_repo_stray_recipes:
        scan_stray_serving_recipes(REPO_ROOT)

    repo_root_res = REPO_ROOT.resolve()
    recipe_items: list[tuple[Path, dict[str, Any]]] = []
    validated: list[str] = []

    for path in paths:
        doc = _load_yaml(path)
        schema = doc.get("schema_version")
        if schema == SERVING_SCHEMA:
            abs_path = path.resolve()
            if abs_path.is_relative_to(repo_root_res) and not _is_canonical_recipe_path(
                abs_path, repo_root=repo_root_res
            ):
                raise ValidationError(
                    f"{path}: {SERVING_SCHEMA!r} files inside repository must reside under "
                    f"{_RECIPES_REL.as_posix()}/*.yaml"
                )
            validate_serving_recipe_structure(
                doc,
                context=str(path),
                allow_internal_visibility=allow_internal_visibility,
                validate_expansions=False,
            )
            recipe_items.append((path, doc))
        elif schema == DATASET_SCHEMA:
            validate_dataset_structure(doc, context=str(path))
        elif schema == POLICY_SCHEMA:
            validate_policy_structure(doc, context=str(path), base_dir=REPO_ROOT)
        else:
            raise ValidationError(f"{path}: unsupported schema_version {schema!r}")
        validated.append(str(path))

    expanded_flag_sets: list[tuple[str, str, list[str]]] = []
    checked_combinations = 0
    for rpath, rdoc in recipe_items:
        if rdoc["ppu"]["framework"] != "vllm":
            continue
        entries = iter_recipe_catalog_entries(
            rpath, rdoc, allow_internal_visibility=allow_internal_visibility
        )
        checked_combinations += len(entries)
        expanded_flag_sets.extend(
            _collect_all_recipe_flag_sets(rpath, rdoc, catalog_entries=entries)
        )

    checked_flag_sets = 0
    if vllm_parser_mode != "skip":
        builders = {
            "serve": _build_vllm_serve_parser,
            "bench forward": _build_vllm_forward_parser,
        }
        parsers: dict[str, argparse.ArgumentParser | None] = {}
        if parser is not None:
            parsers["serve"] = parser
        for subcommand, label, flag_set in expanded_flag_sets:
            if subcommand not in parsers:
                try:
                    parsers[subcommand] = builders[subcommand]()
                except ImportError as exc:
                    if vllm_parser_mode == "required":
                        raise ValidationError(
                            f"vLLM {subcommand} parser check required but vllm is not importable: {exc}"
                        ) from exc
                    parsers[subcommand] = None
            active_parser = parsers[subcommand]
            if active_parser is not None:
                validate_flags_with_parser(
                    active_parser, flag_set, context=label, subcommand=subcommand
                )
                checked_flag_sets += 1

    return {
        "validated_files": validated,
        "parser_checked": checked_flag_sets > 0,
        "checked_flag_sets": checked_flag_sets,
        "checked_combinations": checked_combinations,
    }


def _discover_default_paths(repo_root: Path | None = None) -> list[Path]:
    paths: list[Path] = []
    for root in (_recipes_root(repo_root), _policy_root(repo_root)):
        if root.is_dir():
            paths.extend(
                sorted(p for p in root.rglob("*.yaml") if not p.name.startswith("."))
            )
    if not paths:
        raise ValidationError(
            "no recipe or policy YAML files found under recipes/models or tests/ppu/policy"
        )
    return paths


def _md_cell(value: str) -> str:
    return (
        value.strip().replace("|", "&#124;").replace("\r\n", "\n").replace("\n", "<br>")
    )


def _md_code(value: str) -> str:
    longest = max(
        (len(match.group(0)) for match in re.finditer(r"`+", value)), default=0
    )
    if longest:
        fence = "`" * (longest + 1)
        return f"{fence} {value} {fence}"
    return f"`{value}`"


def _md_link(label: str, repo_relative_path: str, *, base_dir: Path) -> str:
    rel = os.path.relpath(
        (REPO_ROOT / repo_relative_path).resolve(), base_dir.resolve()
    )
    posix_rel = Path(rel).as_posix()
    return f"[{_md_code(label)}]({posix_rel})"


def _format_preset(resolved: dict[str, Any]) -> str:
    preset = resolved.get("preset")
    variant = resolved.get("variant", "default")
    preset_text = _md_code(preset) if preset else f"{_md_code('default')} (none)"
    if variant != "default":
        return f"variant {_md_code(variant)}, {preset_text}"
    return preset_text


def _format_features(resolved: dict[str, Any]) -> str:
    features = resolved.get("enabled_features") or []
    if not features:
        return _md_code("none")
    return ", ".join(_md_code(name) for name in features)


def _format_flags_and_env(flags: list[str], server_env: dict[str, str]) -> str:
    for flag_name, _, _ in _parse_flag_entries(flags):
        if flag_name == "--api-key":
            raise ValidationError(
                "public CI matrix cannot render authentication flag '--api-key'"
            )
    if "VLLM_API_KEY" in server_env:
        raise ValidationError(
            "public CI matrix cannot render authentication env 'VLLM_API_KEY'"
        )
    parts: list[str] = []
    if flags:
        parts.append(_md_code(shlex.join(flags)))
    else:
        parts.append(_md_code("none"))
    if server_env:
        env_items = ", ".join(
            _md_code(f"{k}={v}") for k, v in sorted(server_env.items())
        )
        parts.append(f"env: {env_items}")
    return "<br>".join(parts)


def _format_fast_sanity_weights(
    policy_doc: dict[str, Any], resolved: dict[str, Any]
) -> str:
    weight = _md_code("dummy") if resolved.get("dummy_weights") else "real"
    layer_override = resolved.get("layer_override")
    if layer_override is None:
        return f"{weight}, full layers"
    fs_cfg = policy_doc.get("tiers", {}).get("fast_sanity", {})
    suffix = " (fallback: full)" if fs_cfg.get("fallback_full_layers") else ""
    if layer_override == "auto":
        return f"{weight}, {_md_code('auto')} layers{suffix}"
    return f"{weight}, {layer_override} layers{suffix}"


def _format_model_sanity_stages(policy_doc: dict[str, Any]) -> str:
    stages = policy_doc.get("tiers", {}).get("model_sanity", {}).get("stages", [])
    gate = policy_doc.get("accuracy_gate") or {}
    band = gate.get("golden_band_abs")
    items: list[str] = []
    for stage in stages:
        stage_id = str(stage["id"])
        kind = stage["kind"]
        if kind == "evalscope":
            limit = stage.get("limit")
            scope = "full" if limit is None else f"limit={limit}"
            if band is not None:
                items.append(f"{_md_code(stage_id)} ({scope}, ±{band})")
            else:
                items.append(f"{_md_code(stage_id)} ({scope})")
        elif kind == "bench":
            concs = stage.get("concurrencies") or []
            if concs:
                conc_str = ",".join(str(c) for c in concs)
                items.append(f"{_md_code(stage_id)} ({_md_code(f'C={conc_str}')})")
            else:
                items.append(_md_code(stage_id))
        else:
            items.append(_md_code(stage_id))
    return ", ".join(items) if items else _md_code("none")


def _render_md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return lines


def _format_topology_summary(resolved: Mapping[str, Any]) -> str:
    hw = _md_code(str(resolved["hardware"]))
    cards = int(resolved["ppu_count"])
    topo = resolved["topology"]
    kind = str(topo["kind"])
    if kind in _MULTI_NODE_KINDS:
        return (
            f"{hw} / {cards} / {_md_code(kind)} "
            f"({topo['nodes']}x{topo['devices_per_node']})"
        )
    if kind == "pd_disagg":
        role = topo.get("role")
        if not role:
            preset = resolved.get("preset")
            role = (
                "prefill"
                if preset == "pd_prefill"
                else ("decode" if preset == "pd_decode" else "disagg")
            )
        return f"{hw} / {cards} / {_md_code(kind)} ({role})"
    return f"{hw} / {cards} / {_md_code(kind)}"


def _format_catalog_gate_tiers(tiers: Sequence[str]) -> str:
    if not tiers:
        return f"{_md_code('static')} (catalog only)"
    ordered = ["static", *[t for t in ("fast_sanity", "model_sanity") if t in tiers]]
    return ", ".join(_md_code(t) for t in ordered)


def model_sanity_has_accuracy_golden(
    policy: Mapping[str, Any], resolved: Mapping[str, Any]
) -> bool:
    stages = policy["tiers"]["model_sanity"]["stages"]
    if (policy.get("accuracy_gate") or {}).get("method") != "golden_band" or not any(
        stage["kind"] == "evalscope" for stage in stages
    ):
        return False

    repo_root = str(REPO_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    accuracy = importlib.import_module("tests.e2e.models._accuracy_gate")
    chip = {"zhenwu_m890": "890p", "zhenwu_810e": "810e"}[resolved["hardware"]]
    golden = accuracy.golden_filename(resolved["golden_model_key"], chip)
    return (REPO_ROOT / "tests" / "e2e" / "models" / "_golden" / golden).is_file()


def _render_ci_coverage_summary(
    catalog_gates: Mapping[tuple[str, str, str, str | None], set[str]],
) -> list[str]:
    hardware_names = {"zhenwu_810e": "Zhenwu 810E", "zhenwu_m890": "Zhenwu M890"}
    by_hardware: dict[str, list[set[str]]] = {}
    for (_, _, hardware, _), gates in catalog_gates.items():
        by_hardware.setdefault(hardware, []).append(gates)

    rows: list[list[str]] = []
    example: list[str] = []
    hard_gate_lanes = {"PR core", "nightly_golden"}
    for hardware, combinations in [
        *sorted(by_hardware.items()),
        ("Total", list(catalog_gates.values())),
    ]:
        pr_core = sum("PR core" in gates for gates in combinations)
        pr_on_change = sum("PR on-change" in gates for gates in combinations)
        nightly_golden = sum("nightly_golden" in gates for gates in combinations)
        hard_gated = sum(bool(gates & hard_gate_lanes) for gates in combinations)
        total = len(combinations)
        hard_gate_rate = hard_gated / total if total else 0.0
        rows.append(
            [
                hardware_names.get(hardware, hardware),
                str(total),
                str(pr_core),
                str(pr_on_change),
                str(nightly_golden),
                f"{hard_gated} ({hard_gate_rate:.1%})",
                str(sum(not gates for gates in combinations)),
            ]
        )
        if hardware == "zhenwu_m890":
            overlap = pr_core + nightly_golden - hard_gated
            example = [
                "",
                f"For Zhenwu M890, **{pr_core} PR core + {nightly_golden} Nightly with golden"
                f" − {overlap} in both = {hard_gated} hard-gated** out of {total} ({hard_gate_rate:.1%}).",
            ]
            if pr_on_change:
                on_change_with_gate = sum(
                    "PR on-change" in gates and bool(gates & hard_gate_lanes)
                    for gates in combinations
                )
                on_change_with_nightly = sum(
                    {"PR on-change", "nightly_golden"} <= gates
                    for gates in combinations
                )
                example.append(
                    f"The {pr_on_change} PR on-change combinations include"
                    f" **{on_change_with_gate} with a hard gate** ({on_change_with_nightly} via Nightly) and"
                    f" **{pr_on_change - on_change_with_gate} with conditional PR coverage only**."
                )
    return (
        _render_md_table(
            [
                "Hardware",
                "Defined",
                "PR core",
                "PR on-change",
                "Nightly with golden",
                "Hard-gated",
                "Static only",
            ],
            rows,
        )
        + example
    )


def _ci_recipe_entries(tier: str, *, repo_root: Path | None = None):
    ci_dir = str(Path(__file__).resolve().parent)
    if ci_dir not in sys.path:
        sys.path.insert(0, ci_dir)
    select = importlib.import_module("ppu_e2e_select")
    return select._recipe_entries("", tier, hardware=None, repo_root=repo_root)


def _gate_key(entry, resolved):
    return (
        entry["recipe_path"],
        resolved["variant"],
        resolved["hardware"],
        resolved["preset"],
    )


def render_ci_matrix_markdown(*, base_dir: Path | None = None) -> str:
    """Render the PR, Nightly, and Catalog PPU CI recipe matrix Markdown document."""
    doc_dir = base_dir if base_dir is not None else DEFAULT_MATRIX_DOC.parent
    authoring_rel = Path(
        os.path.relpath(
            (REPO_ROOT / "tests" / "ppu" / "AUTHORING.md").resolve(),
            doc_dir.resolve(),
        )
    ).as_posix()

    gate_tiers_by_key: dict[tuple[str, str, str, str | None], set[str]] = {}
    hard_gated_810e_policies: set[str] = set()

    fast_rows: list[list[str]] = []
    for entry, resolved in _ci_recipe_entries("fast_sanity"):
        pol_doc = _load_yaml(REPO_ROOT / entry["policy_path"])
        gate_key = _gate_key(entry, resolved)
        pr_mode = (
            "PR core"
            if pol_doc.get("tiers", {}).get("fast_sanity", {}).get("pr_default", True)
            else "PR on-change"
        )
        gate_tiers_by_key.setdefault(gate_key, set()).update(("fast_sanity", pr_mode))
        if pr_mode == "PR core" and resolved["hardware"] == "zhenwu_810e":
            hard_gated_810e_policies.add(entry["key"])
        fast_rows.append(
            [
                _md_link(entry["key"], entry["policy_path"], base_dir=doc_dir),
                _md_link(
                    Path(entry["recipe_path"]).name,
                    entry["recipe_path"],
                    base_dir=doc_dir,
                ),
                f"{_md_code(resolved['hardware'])} / {resolved['ppu_count']} ({pr_mode})",
                _format_preset(resolved),
                _format_features(resolved),
                _format_fast_sanity_weights(pol_doc, resolved),
                _format_flags_and_env(resolved["flags"], resolved["server_env"]),
            ]
        )

    nightly_rows: list[list[str]] = []
    for entry, resolved in _ci_recipe_entries("model_sanity"):
        pol_doc = _load_yaml(REPO_ROOT / entry["policy_path"])
        gate_key = _gate_key(entry, resolved)
        gates = gate_tiers_by_key.setdefault(gate_key, set())
        gates.add("model_sanity")
        if model_sanity_has_accuracy_golden(pol_doc, resolved):
            gates.add("nightly_golden")
            if resolved["hardware"] == "zhenwu_810e":
                hard_gated_810e_policies.add(entry["key"])
        nightly_rows.append(
            [
                _md_link(entry["key"], entry["policy_path"], base_dir=doc_dir),
                _md_link(
                    Path(entry["recipe_path"]).name,
                    entry["recipe_path"],
                    base_dir=doc_dir,
                ),
                f"{_md_code(resolved['hardware'])} / {resolved['ppu_count']}",
                _format_preset(resolved),
                _format_features(resolved),
                _format_model_sanity_stages(pol_doc),
                _format_flags_and_env(resolved["flags"], resolved["server_env"]),
            ]
        )

    perf_rows = [
        [
            _md_link(
                Path(entry["policy_path"]).stem, entry["policy_path"], base_dir=doc_dir
            ),
            _md_link(resolved["preset"], entry["recipe_path"], base_dir=doc_dir),
            _format_topology_summary(resolved),
            _md_code(shlex.join(resolved["argv"])),
        ]
        for entry, resolved in _ci_recipe_entries("light_perf")
        if resolved["argv"][:3] == _FORWARD_BENCH_PREFIX
    ]
    catalog_rows: list[list[str]] = []
    catalog_gates: dict[tuple[str, str, str, str | None], set[str]] = {}
    recipes_root = _recipes_root()
    if recipes_root.is_dir():
        recipe_files = sorted(
            (p for p in recipes_root.rglob("*.yaml") if not p.name.startswith(".")),
            key=lambda p: p.relative_to(REPO_ROOT).as_posix(),
        )
        for rec_path in recipe_files:
            rec_doc = _load_yaml(rec_path)
            if rec_doc.get("schema_version") != SERVING_SCHEMA:
                continue
            if rec_doc.get("ppu", {}).get("framework") != "vllm":
                continue
            rec_rel = rec_path.relative_to(REPO_ROOT).as_posix()
            for item in iter_recipe_catalog_entries(rec_path, rec_doc):
                resolved = item["resolved"]
                if resolved["argv"][:2] != ["vllm", "serve"]:
                    continue
                preset_name = item["preset"]
                gate_key = (
                    rec_rel,
                    item["variant"],
                    item["hardware"],
                    preset_name,
                )
                gates = gate_tiers_by_key.get(gate_key, set())
                catalog_gates[gate_key] = gates
                preset_cell = (
                    _md_code(preset_name) if preset_name is not None else "— (baseline)"
                )
                catalog_rows.append(
                    [
                        _md_link(rec_path.name, rec_rel, base_dir=doc_dir),
                        f"{_md_code(item['variant'])} ({_md_code(resolved['precision'])})",
                        preset_cell,
                        _format_topology_summary(resolved),
                        _format_catalog_gate_tiers(sorted(gates)),
                        _format_flags_and_env(
                            resolved["flags"], resolved["server_env"]
                        ),
                    ]
                )

    lines = [
        "<!-- Generated by `python3 scripts/ci/ppu_recipe.py render-matrix`. Do not edit manually. -->",
        "",
        "# PPU Recipe CI Matrix",
        "",
        "This document uses the GitHub Actions selector with `recipes/models/`,",
        "`tests/ppu/policy/models/`, and `tests/e2e/models/_golden/`.",
        f"For recipe/preset authoring rules, hardware-precision bindings, and CI gate admission criteria, see [AUTHORING.md]({authoring_rel}).",
        "",
        "## CI Coverage Summary",
        "",
        "Each combination is a recipe, hardware, variant, and preset.",
        "",
        "- **PR core** is the default `fast_sanity` selection for a general code PR (`pr_default: true`). PRs that change only Recipe, policy, golden, or probe files select the affected policies.",
        "- **PR on-change** (`pr_default: false`) is selected when its Recipe, policy, golden, probe, model code, or applicable shared DP/EP code changes. Explicit selection or `ready-run-all-tests` can also include it.",
        "- **Hard-gated** counts each combination once if it has PR core or a Nightly with a committed accuracy golden. An on-change combination contributes when it also has one of those gates.",
        "- **Static only** counts combinations with catalog validation only.",
        "",
        "These counts describe configured Recipe CI.",
        "",
        *_render_ci_coverage_summary(catalog_gates),
        *(
            [
                "",
                f"Zhenwu 810E has **{len(hard_gated_810e_policies)} hard-gated policies** "
                "when counting each policy once, even if its PR and Nightly presets differ.",
            ]
            if hard_gated_810e_policies
            else []
        ),
        "",
        "## Configuration Resolution Rules",
        "",
        "- **Resolution order**: `model.base_args` -> `variants.<variant>` (default: `default`) -> `hardware_overrides.<hardware>` -> `ppu.default_features` -> optional `presets.<preset>` -> policy runtime switches (`--enable-prefix-caching`, `--load-format dummy`, `--hf-overrides`).",
        "- **Auto layer override in `fast_sanity`**: When `layer_override: auto` (default), the runner inspects local checkpoint metadata (`config.json` and safetensors headers) to select the minimal prefix covering every distinct layer archetype (`2..8` layers), or runs full layers when prefix coverage exceeds the cap or the architecture is segmented.",
        "- **Preset selection** follows the recipe baseline unless a policy or `--preset` selects a named preset. By default, Nightly runs one job per entry in `tiers.light_perf.presets`. With `tiers.light_perf.group_by_topology: true`, each topology (TP, TEP or DEP) runs in a separate job with presets in policy order. To resolve one command, pass `--preset` with one of the listed names.",
        "- **Shared server in `model_sanity`**: All stages in `model_sanity` run against one server process; when a `bench` stage is present, the runner injects `VLLM_SERVER_DEV_MODE=1` into the server process environment for cache resets between concurrency points.",
        "- **Regenerate / verify**:",
        "  ```bash",
        "  python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md",
        "  python3 scripts/ci/ppu_recipe.py render-matrix --check",
        "  ```",
        "",
        "## PR CI (`fast_sanity`)",
        "",
    ]
    if fast_rows:
        lines.extend(
            _render_md_table(
                [
                    "Policy",
                    "Recipe",
                    "Hardware / Cards",
                    "Preset",
                    "Features",
                    "Weights / Layers",
                    "Effective serve flags",
                ],
                fast_rows,
            )
        )
    else:
        lines.append("_None._")

    lines.extend(["", "## Nightly CI — Recipe (`model_sanity`)", ""])
    if nightly_rows:
        lines.extend(
            _render_md_table(
                [
                    "Policy",
                    "Recipe",
                    "Hardware / Cards",
                    "Preset",
                    "Features",
                    "Stages",
                    "Effective serve flags",
                ],
                nightly_rows,
            )
        )
    else:
        lines.append("_None._")

    if perf_rows:
        lines.extend(["", "## Lightweight performance presets (`light_perf`)", ""])
        lines.extend(
            _render_md_table(
                ["Policy", "Preset", "Hardware / Cards / Topology", "Command"],
                perf_rows,
            )
        )

    lines.extend(
        [
            "",
            "## Registered Serving Presets (Benchmark & Disagg Catalog)",
            "",
            "Every compatible `variant x preset` expansion below is statically validated by",
            "`ppu_recipe.py validate --all` (and real `vllm serve` argparse in PPU pin-UT with",
            "topology placeholders substituted). Policy-injected switches such as prefix caching",
            "and dummy weights are intentionally omitted from serving recipes.",
            "",
        ]
    )
    if catalog_rows:
        lines.extend(
            _render_md_table(
                [
                    "Recipe",
                    "Variant (Precision)",
                    "Preset",
                    "Hardware / Cards / Topology",
                    "Gate Tier",
                    "Effective `vllm serve` args",
                ],
                catalog_rows,
            )
        )
    else:
        lines.append("_None._")

    rendered = "\n".join(lines) + "\n"
    redact_and_verify_public_payload(rendered, allow_loopback=True)
    return rendered


@contextlib.contextmanager
def _clean_diff_env() -> Iterator[None]:
    """Strip host cache/framework variables so diff resolution is deterministic."""
    prefixes = (
        "CUDA_VISIBLE_DEVICES",
        "HF_",
        "HUGGINGFACE_",
        "TRANSFORMERS_",
        "PPU_",
        "VLLM_",
        "SGLANG_",
        "NCCL_",
        "MC_",
        "MOONCAKE_",
    )
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(prefixes)}
    try:
        yield
    finally:
        os.environ.update(saved)


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    root = repo_root.resolve()
    return subprocess.run(
        ["git", "-c", f"safe.directory={root}", "-C", str(root), *args],
        capture_output=True,
        check=False,
    )


def _resolve_git_merge_base(
    repo_root: Path,
    base_ref: str,
    head_ref: str | None = None,
    *,
    use_merge_base: bool = True,
) -> str:
    head_target = head_ref or "HEAD"
    if use_merge_base:
        mb = _run_git(repo_root, "merge-base", base_ref, head_target)
        if mb.returncode == 0 and mb.stdout.strip():
            return os.fsdecode(mb.stdout.strip())
    rev = _run_git(repo_root, "rev-parse", "--verify", f"{base_ref}^{{tree}}")
    if rev.returncode != 0:
        err = os.fsdecode(rev.stderr).strip()
        raise ValidationError(f"git ref {base_ref!r} not found: {err}")
    return base_ref


def _materialize_git_tree_snapshot(repo_root: Path, ref: str, dest_root: Path) -> None:
    verify = _run_git(repo_root, "rev-parse", "--verify", f"{ref}^{{tree}}")
    if verify.returncode != 0:
        err = os.fsdecode(verify.stderr).strip()
        raise ValidationError(f"git ref {ref!r} not found: {err}")
    ls = _run_git(
        repo_root,
        "ls-tree",
        "-r",
        "-z",
        "--name-only",
        ref,
        "--",
        _RECIPES_REL.as_posix(),
        _LEGACY_RECIPES_REL.as_posix(),
        _POLICY_REL.as_posix(),
    )
    if ls.returncode != 0:
        err = os.fsdecode(ls.stderr).strip()
        raise ValidationError(f"failed to list recipe/policy tree at {ref!r}: {err}")
    rel_paths = [os.fsdecode(p) for p in ls.stdout.split(b"\0") if p]
    if not rel_paths:
        return
    for rel in rel_paths:
        show = _run_git(repo_root, "show", f"{ref}:{rel}")
        if show.returncode != 0:
            err = os.fsdecode(show.stderr).strip()
            raise ValidationError(f"failed to read {ref}:{rel}: {err}")
        out_path = dest_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(show.stdout)


def _snapshot_yaml_map(snapshot_root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for rel_dir in (_RECIPES_REL, _LEGACY_RECIPES_REL, _POLICY_REL):
        root = snapshot_root / rel_dir
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if (
                path.is_file()
                and path.suffix in {".yaml", ".yml"}
                and not path.name.startswith(".")
            ):
                rel = path.relative_to(snapshot_root).as_posix()
                files[rel] = path.read_bytes()
    return files


def _collect_resolved_diff_entries(
    snapshot_root: Path, *, strict: bool
) -> dict[tuple[str, str], dict[str, Any]]:
    entries: dict[tuple[str, str], dict[str, Any]] = {}
    gate_tiers_by_key: dict[tuple[str, str, str, str | None], set[str]] = {}
    recipes_dir = _recipes_root(snapshot_root)
    if not strict and not recipes_dir.is_dir():
        legacy_dir = snapshot_root / _LEGACY_RECIPES_REL
        if legacy_dir.is_dir():
            recipes_dir = legacy_dir
    policy_models_dir = _policy_root(snapshot_root) / "models"

    with _clean_diff_env():
        if policy_models_dir.is_dir():
            for pol_path in sorted(
                p
                for p in policy_models_dir.glob("*.yaml")
                if not p.name.startswith(".")
            ):
                pol_rel = pol_path.relative_to(snapshot_root).as_posix()
                slug = pol_path.stem
                try:
                    pol_doc = _load_yaml(pol_path)
                    if strict:
                        validate_policy_structure(
                            pol_doc, context=pol_rel, base_dir=snapshot_root
                        )
                    rec_rel = str(pol_doc["recipe"])
                    rec_path = snapshot_root / rec_rel
                    rec_doc = _load_yaml(rec_path)
                    if rec_doc.get("ppu", {}).get("framework") != "vllm":
                        continue
                    tiers_blk = pol_doc.get("tiers") or {}
                    for tier_name in sorted(tiers_blk):
                        if tier_name not in {
                            "fast_sanity",
                            "model_sanity",
                            "light_perf",
                        }:
                            continue
                        tier_cfg = tiers_blk[tier_name]
                        # Older Light Perf groups construct argv outside the resolver.
                        if tier_name == "light_perf" and "groups" in tier_cfg:
                            continue
                        for preset in tier_cfg.get("presets", [None]):
                            resolved = _resolve_recipe_from_doc(
                                rec_doc,
                                recipe_label=rec_rel,
                                policy=pol_doc,
                                policy_label=pol_rel,
                                tier=tier_name,
                                preset=preset,
                                base_env={},
                            )
                            gate_key = (
                                rec_rel,
                                resolved["variant"],
                                resolved["hardware"],
                                resolved["preset"],
                            )
                            gate_tiers_by_key.setdefault(gate_key, set()).add(tier_name)
                            env = {
                                **resolved["server_env"],
                                **resolved.get("runtime_env", {}),
                            }
                            suffix = f":{preset}" if preset else ""
                            entries[("policy", f"{slug}:{tier_name}{suffix}")] = {
                                "label": f"policy:{slug}{suffix}",
                                "tier": tier_name,
                                "argv": list(resolved["argv"]),
                                "env": dict(sorted(env.items())),
                            }
                except ValidationError as exc:
                    if strict:
                        raise
                    entries[("policy", f"{slug}:error")] = {
                        "label": f"policy:{slug}",
                        "tier": "invalid",
                        "argv": [f"<unresolved: {_redact_error_text(str(exc))}>"],
                        "env": {},
                    }

        if recipes_dir.is_dir():
            for rec_path in sorted(
                (p for p in recipes_dir.rglob("*.yaml") if not p.name.startswith(".")),
                key=lambda p: p.relative_to(snapshot_root).as_posix(),
            ):
                rec_rel = rec_path.relative_to(snapshot_root).as_posix()
                model_rel = rec_path.relative_to(recipes_dir).as_posix()
                try:
                    rec_doc = _load_yaml(rec_path)
                    if (
                        rec_doc.get("schema_version") != SERVING_SCHEMA
                        or rec_doc.get("ppu", {}).get("framework") != "vllm"
                    ):
                        continue
                    for item in iter_recipe_catalog_entries(
                        rec_path, rec_doc, validate_long_context_presets=strict
                    ):
                        resolved = item["resolved"]
                        gate_key = (
                            rec_rel,
                            item["variant"],
                            item["hardware"],
                            item["preset"],
                        )
                        tiers = sorted(gate_tiers_by_key.get(gate_key, set()))
                        tier_str = ",".join(tiers) if tiers else "catalog"
                        preset_name = item["preset"] or "baseline"
                        selector = (
                            f"({item['variant']}, {item['hardware']}, {preset_name})"
                        )
                        env = {
                            **resolved["server_env"],
                            **resolved.get("runtime_env", {}),
                        }
                        entries[("recipe", f"{model_rel} {selector}")] = {
                            "label": f"{rec_rel} {selector}",
                            "tier": tier_str,
                            "argv": list(resolved["argv"]),
                            "env": dict(sorted(env.items())),
                        }
                except ValidationError as exc:
                    if strict:
                        raise
                    entries[("recipe", f"{model_rel} (error)")] = {
                        "label": rec_rel,
                        "tier": "invalid",
                        "argv": [f"<unresolved: {_redact_error_text(str(exc))}>"],
                        "env": {},
                    }
    return entries


def _format_argv_diff(base_argv: list[str] | None, head_argv: list[str] | None) -> str:
    if base_argv is None and head_argv is None:
        return "—"
    if base_argv is None:
        assert head_argv is not None
        return _md_code("+ " + shlex.join(head_argv))
    if head_argv is None:
        return _md_code("- " + shlex.join(base_argv))
    if base_argv == head_argv:
        return "unchanged"
    base_units = _group_argv_units(base_argv)
    head_units = _group_argv_units(head_argv)
    matcher = difflib.SequenceMatcher(a=base_units, b=head_units)
    delta_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            delta_parts.append("- " + " ".join(base_units[i1:i2]))
        if tag in {"replace", "insert"}:
            delta_parts.append("+ " + " ".join(head_units[j1:j2]))
    delta_parts.append("head: " + shlex.join(head_argv))
    return _md_cell("\n".join(_md_code(part) for part in delta_parts))


def _group_argv_units(argv: list[str]) -> list[str]:
    units: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if (
            tok.startswith("-")
            and "=" not in tok
            and idx + 1 < len(argv)
            and not argv[idx + 1].startswith("-")
        ):
            units.append(shlex.join([tok, argv[idx + 1]]))
            idx += 2
        else:
            units.append(shlex.quote(tok))
            idx += 1
    return units


def _format_env_diff(
    base_env: dict[str, str] | None, head_env: dict[str, str] | None
) -> str:
    b_env = base_env or {}
    h_env = head_env or {}
    if b_env == h_env:
        return "—"
    parts: list[str] = []
    for key in sorted(set(b_env) | set(h_env)):
        if key not in h_env:
            parts.append(_md_code(f"- {key}={b_env[key]}"))
        elif key not in b_env:
            parts.append(_md_code(f"+ {key}={h_env[key]}"))
        elif b_env[key] != h_env[key]:
            parts.append(_md_code(f"- {key}={b_env[key]}"))
            parts.append(_md_code(f"+ {key}={h_env[key]}"))
    return _md_cell("\n".join(parts)) if parts else "—"


def render_resolved_diff_markdown(
    *,
    base_ref: str | None = None,
    head_ref: str | None = None,
    base_root: Path | None = None,
    head_root: Path | None = None,
    repo_root: Path | None = None,
    use_merge_base: bool = True,
    only_when_changed: bool = False,
    include_signoff_hint: bool = False,
) -> str:
    """Render a Markdown table of ``base -> head`` resolved ``argv``, ``env``, and ``tier`` changes."""
    if (base_ref is None) == (base_root is None):
        raise ValidationError("specify exactly one of base_ref or base_root")
    if head_ref is not None and head_root is not None:
        raise ValidationError("specify at most one of head_ref or head_root")

    active_repo = (repo_root or REPO_ROOT).resolve()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        if base_ref is not None:
            resolved_base_ref = _resolve_git_merge_base(
                active_repo, base_ref, head_ref, use_merge_base=use_merge_base
            )
            eff_base_root = tmp_path / "base"
            eff_base_root.mkdir()
            _materialize_git_tree_snapshot(
                active_repo, resolved_base_ref, eff_base_root
            )
        else:
            assert base_root is not None
            eff_base_root = base_root.resolve()

        if head_ref is not None:
            eff_head_root = tmp_path / "head"
            eff_head_root.mkdir()
            _materialize_git_tree_snapshot(active_repo, head_ref, eff_head_root)
        elif head_root is not None:
            eff_head_root = head_root.resolve()
        else:
            eff_head_root = active_repo

        base_files = _snapshot_yaml_map(eff_base_root)
        head_files = _snapshot_yaml_map(eff_head_root)
        changed_files = sorted(
            path
            for path in (set(base_files) | set(head_files))
            if base_files.get(path) != head_files.get(path)
        )
        if only_when_changed and not changed_files:
            return ""

        base_entries = _collect_resolved_diff_entries(eff_base_root, strict=False)
        head_entries = _collect_resolved_diff_entries(eff_head_root, strict=True)

    rows: list[list[str]] = []
    for key in sorted(set(base_entries) | set(head_entries)):
        b_item = base_entries.get(key)
        h_item = head_entries.get(key)
        if (
            b_item is not None
            and h_item is not None
            and b_item["tier"] == h_item["tier"]
            and b_item["argv"] == h_item["argv"]
            and b_item["env"] == h_item["env"]
        ):
            continue
        label = (h_item or b_item)["label"]  # type: ignore[index]
        b_tier = b_item["tier"] if b_item is not None else "—"
        h_tier = h_item["tier"] if h_item is not None else "—"
        tier_cell = (
            _md_code(h_tier)
            if b_tier == h_tier
            else f"{_md_code(b_tier)} -> {_md_code(h_tier)}"
        )
        rows.append(
            [
                _md_code(label),
                tier_cell,
                _format_argv_diff(
                    b_item["argv"] if b_item is not None else None,
                    h_item["argv"] if h_item is not None else None,
                ),
                _format_env_diff(
                    b_item["env"] if b_item is not None else None,
                    h_item["env"] if h_item is not None else None,
                ),
            ]
        )

    lines = ["## Resolved Command Diff (base -> head)", ""]
    if changed_files:
        files_summary = ", ".join(_md_code(p) for p in changed_files)
        lines.append(f"Changed recipe/policy files: {files_summary}")
        lines.append("")
    if rows:
        lines.extend(
            _render_md_table(
                ["Target", "Tier (base -> head)", "Argv Changes", "Env Changes"],
                rows,
            )
        )
    else:
        lines.append(
            f"_No resolved argv, env, or tier changes across {len(head_entries)} expanded target(s)._"
        )

    if include_signoff_hint:
        lines.extend(
            [
                "",
                "### Model Recipe Sign-off Checklist",
                "",
                "- [ ] **Preserved capabilities & intentional command diff**: Required serving capabilities (topology/parallelism, quantization/KV dtype, tool-call & reasoning parsers, speculative decoding) are preserved, and every `base -> head` change above is intentional.",
                "- [ ] **Behavioral assertion beyond HTTP 200**: Verified non-empty generation (`content` or `reasoning_content`), complete SSE `[DONE]` framing, and/or bounded GSM8K accuracy.",
                "- [ ] **Recipe gates & verification links**: Ran `ppu_recipe.py validate --all`, reviewed the generated matrix and command diff, preserved the Recipe accuracy golden and sampling contract, and linked verification evidence.",
            ]
        )

    output = "\n".join(lines) + "\n"
    findings = _scan_text(output, context="resolved_command_diff", allow_loopback=True)
    if findings:
        raise ValidationError(
            "redaction gate blocked diff output: " + "; ".join(findings)
        )
    return output


_DEFAULT_PROVIDER_BY_ORG: dict[str, str] = {
    "deepseek-ai": "DeepSeek",
    "zai-org": "GLM",
    "moonshotai": "Kimi",
    "minimaxai": "MiniMax",
    "qwen": "Qwen",
    "stepfun-ai": "StepFun",
}

_DEFAULT_VARIANT_LABEL_BY_PRECISION: dict[str, str] = {
    "bf16": "BF16",
    "fp8": "FP8",
    "fp8_channel": "FP8-Channelwise",
    "fp8_block": "FP8-Blockwise",
    "w8a8_fp8": "W8A8-FP8",
    "mxfp4": "MXFP4-FP8",
    "mxfp4_fp8": "MXFP4-FP8",
    "w4a4_mxfp4": "MXFP4",
    "int8": "W8A8-INT8",
    "w8a8_int8": "W8A8-INT8",
    "w4a8_int8": "W4A8-INT8",
}


def _infer_doc_section(preset_name: str | None, topo_kind: str) -> str:
    if topo_kind == "pd_disagg" or preset_name in {"pd_prefill", "pd_decode"}:
        return "pd_disagg"
    if preset_name in {"prefill", "prefill_long"}:
        return "prefill"
    if preset_name == "eval_longctx":
        return "long_context"
    if preset_name in {"decode", "decode_ep", "decode_nographs", "dp_ep_low_latency"}:
        return "decode"
    if topo_kind == "multi_node_ep":
        return "decode"
    return "prefill"


def _infer_doc_label(resolved: Mapping[str, Any]) -> str:
    flags = list(resolved.get("flags", []))
    entries = _parse_flag_entries(flags)
    tp = _flag_value(entries, "--tensor-parallel-size")
    dp = _flag_value(entries, "--data-parallel-size")
    ep = any(f == "--enable-expert-parallel" for f, _, _ in entries)
    spec = _flag_value(entries, "--speculative-config")
    topo = resolved.get("topology") or {}
    nodes = int(topo.get("nodes", 1))

    parts: list[str] = []
    if nodes > 1:
        parts.append(f"{nodes}节点")
    if tp:
        parts.append(f"TP{tp}")
    if dp:
        parts.append(f"DP{dp}")
    if ep:
        parts.append("EP")
    if spec:
        try:
            method = str(json.loads(spec).get("method", "")).upper()
        except ValueError:
            method = "SPEC"
        if method:
            parts.append(method)
    return " + ".join(parts) if parts else f"{resolved.get('ppu_count', 1)}卡"


def _default_provider_for_model(model_id: str) -> str:
    org = model_id.split("/", 1)[0]
    return _DEFAULT_PROVIDER_BY_ORG.get(org.lower(), org)


def _default_title_for_model(model_id: str) -> str:
    return model_id.split("/", 1)[-1]


def _git_source_metadata(repo_root: Path) -> dict[str, str]:
    sha_proc = _run_git(repo_root, "rev-parse", "HEAD")
    commit_sha = (
        os.fsdecode(sha_proc.stdout).strip() if sha_proc.returncode == 0 else "unknown"
    )
    branch_proc = _run_git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    branch = (
        os.fsdecode(branch_proc.stdout).strip()
        if branch_proc.returncode == 0
        else "unknown"
    )
    return {
        "repo": "vllm-project/vllm-sail",
        "commit_sha": commit_sha,
        "branch": branch,
        "recipes_dir": _RECIPES_REL.as_posix(),
    }


def export_recipe_bundle(
    *,
    repo_root: Path | None = None,
    include_ci_only: bool = False,
) -> dict[str, Any]:
    """Export all canonical vLLM recipes into a resolved ``sail-recipe-bundle/v1`` IR."""
    root = (repo_root or REPO_ROOT).resolve()
    recipes_root = _recipes_root(root)
    if not recipes_root.is_dir():
        raise ValidationError(f"recipes directory not found: {recipes_root}")

    gate_tiers_by_key: dict[tuple[str, str, str, str | None], set[str]] = {}
    for tier in ("fast_sanity", "model_sanity"):
        for entry, resolved in _ci_recipe_entries(tier, repo_root=root):
            gate_tiers_by_key.setdefault(_gate_key(entry, resolved), set()).add(tier)

    recipe_files = sorted(
        (p for p in recipes_root.rglob("*.yaml") if not p.name.startswith(".")),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    models_out: list[dict[str, Any]] = []
    for rec_path in recipe_files:
        rec_rel = rec_path.relative_to(root).as_posix()
        rec_doc = _load_yaml(rec_path)
        if rec_doc.get("schema_version") != SERVING_SCHEMA:
            continue
        ppu = rec_doc["ppu"]
        if ppu.get("framework") != "vllm":
            continue

        model_blk = rec_doc["model"]
        model_id = str(model_blk["model_id"])
        raw_meta = rec_doc.get("meta") or {}
        meta_out: dict[str, Any] = {
            "title": str(raw_meta.get("title") or _default_title_for_model(model_id)),
            "provider": str(
                raw_meta.get("provider") or _default_provider_for_model(model_id)
            ),
            "architecture": raw_meta.get("architecture"),
            "context_length": raw_meta.get("context_length"),
            "tasks": list(raw_meta.get("tasks") or ["text"]),
            "summary_zh": raw_meta.get("summary_zh"),
        }

        variants_blk = rec_doc.get("variants") or {}
        presets_blk = rec_doc.get("presets") or {}

        variants_out: list[dict[str, Any]] = []
        variant_meta_map: dict[str, dict[str, Any]] = {}
        for vname, vcfg in variants_blk.items():
            doc_tier = str(vcfg.get("doc_tier", "recommended"))
            if doc_tier == "ci_only" and not include_ci_only:
                continue
            eff_id = _effective_variant_identity(ppu, model_blk, vcfg)
            prec = _normalize_precision(
                vcfg["precision"], context=f"{rec_rel}.variants.{vname}"
            )
            label = str(
                vcfg.get("label")
                or _DEFAULT_VARIANT_LABEL_BY_PRECISION.get(prec, prec.upper())
            )
            compat_hw = sorted(
                _variant_compatible_hardware(
                    vcfg, context=f"{rec_rel}.variants.{vname}"
                )
            )
            v_entry = {
                "name": vname,
                "label": label,
                "precision": prec,
                "hardware": compat_hw,
                "doc_tier": doc_tier,
                "hf_model_id": eff_id["hf_model_id"],
                "sources": dict(vcfg.get("sources", {})),
                "served_name": eff_id["served_name"],
            }
            variants_out.append(v_entry)
            variant_meta_map[vname] = v_entry

        entries_out: list[dict[str, Any]] = []
        for item in iter_recipe_catalog_entries(rec_path, rec_doc):
            vname = str(item["variant"])
            if vname not in variant_meta_map:
                continue
            pname = item["preset"]
            pcfg = presets_blk.get(pname, {}) if pname is not None else {}
            preset_doc_tier = str(pcfg.get("doc_tier", "recommended"))
            if preset_doc_tier == "ci_only" and not include_ci_only:
                continue
            resolved = item["resolved"]
            if resolved["argv"][:2] != ["vllm", "serve"]:
                continue
            topo = dict(resolved["topology"])
            doc_section = str(
                pcfg.get("doc_section") or _infer_doc_section(pname, str(topo["kind"]))
            )
            doc_label = str(pcfg.get("doc_label") or _infer_doc_label(resolved))
            flags = list(resolved["flags"])
            server_env = dict(sorted(resolved["server_env"].items()))
            placeholders = sorted(
                _extract_placeholders_from_flags_and_env(flags, server_env)
            )
            gate_key = (rec_rel, vname, str(item["hardware"]), pname)
            tiers = ["static"] + [
                t
                for t in ("fast_sanity", "model_sanity")
                if t in gate_tiers_by_key.get(gate_key, set())
            ]
            pd_router = copy.deepcopy(pcfg.get("pd_router"))
            entries_out.append(
                {
                    "variant": vname,
                    "variant_label": variant_meta_map[vname]["label"],
                    "precision": str(resolved["precision"]),
                    "hardware": str(item["hardware"]),
                    "preset": pname,
                    "doc_section": doc_section,
                    "doc_label": doc_label,
                    "doc_tier": preset_doc_tier,
                    "topology": topo,
                    "ppu_count": int(resolved["ppu_count"]),
                    "enabled_features": list(resolved.get("enabled_features") or []),
                    "flags": flags,
                    "server_env": server_env,
                    "placeholders": placeholders,
                    "gate_tiers": tiers,
                    "pd_router": pd_router,
                }
            )

        models_out.append(
            {
                "model_id": model_id,
                "recipe_path": rec_rel,
                "framework": "vllm",
                "meta": meta_out,
                "notes": rec_doc.get("notes") or "",
                "variants": variants_out,
                "entries": entries_out,
            }
        )

    bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA,
        "source": _git_source_metadata(root),
        "models": models_out,
    }
    serialized = json.dumps(bundle, indent=2, ensure_ascii=False)
    redact_and_verify_public_payload(serialized, allow_loopback=False)
    return bundle


def _parse_layer_override_cli(raw: str) -> int | str | None:
    lowered = raw.strip().lower()
    if lowered == "auto":
        return "auto"
    if lowered in {"none", "null", "full"}:
        return None
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "layer-override must be a positive int, 'auto', or 'full'"
        ) from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("layer-override must be >= 1")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve and validate ppu-serving/v1")
    sub = parser.add_subparsers(dest="command", required=True)

    res = sub.add_parser("resolve", help="Resolve a recipe into argv/env/digest")
    res.add_argument("--recipe", type=Path, required=True)
    res.add_argument("--policy", type=Path, default=None)
    res.add_argument(
        "--tier", choices=["fast_sanity", "model_sanity", "light_perf"], default=None
    )
    res.add_argument("--variant", default=None)
    res.add_argument("--hardware", default=None)
    res.add_argument("--preset", default=None)
    res.add_argument("--cache", choices=["enabled", "disabled"], default=None)
    res.add_argument("--dummy-weights", action="store_true")
    res.add_argument(
        "--layer-override", type=_parse_layer_override_cli, default=argparse.SUPPRESS
    )
    res.add_argument("--assets-map", type=Path, default=None)
    res.add_argument("--model-dir", type=Path, default=None)
    res.add_argument("--host", default="127.0.0.1")
    res.add_argument("--port", type=int, default=9985)
    res.add_argument("--served-model-name", default=None)

    val = sub.add_parser("validate", help="Validate recipe/policy/dataset files")
    val.add_argument("paths", nargs="*", type=Path)
    val.add_argument("--all", action="store_true")
    val.add_argument(
        "--vllm-parser",
        choices=["auto", "required", "skip"],
        default="auto",
    )
    val.add_argument("--require-vllm-parser", action="store_true")

    rmat = sub.add_parser(
        "render-matrix",
        help="Render or check the generated PR/Nightly CI recipe matrix Markdown",
    )
    rmat.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Target Markdown path (default: stdout, or "
            "tests/ppu/recipe-matrix.generated.md with --check)"
        ),
    )
    rmat.add_argument(
        "--check",
        action="store_true",
        help="Verify the target Markdown file matches the generated matrix",
    )

    diff_cmd = sub.add_parser(
        "diff",
        help="Render a Markdown diff of resolved argv, env, and tier between base and head",
    )
    diff_cmd.add_argument(
        "--base-ref",
        default=None,
        help="Base git ref or commit SHA (uses merge-base with head by default)",
    )
    diff_cmd.add_argument(
        "--head-ref",
        default=None,
        help="Head git ref or commit SHA (defaults to current working tree)",
    )
    diff_cmd.add_argument(
        "--no-merge-base",
        action="store_true",
        help="Compare directly against --base-ref without resolving git merge-base",
    )
    diff_cmd.add_argument(
        "--base-root",
        type=Path,
        default=None,
        help="Directory root containing base tests/ppu tree (alternative to --base-ref)",
    )
    diff_cmd.add_argument(
        "--head-root",
        type=Path,
        default=None,
        help="Directory root containing head tests/ppu tree (alternative to --head-ref)",
    )
    diff_cmd.add_argument(
        "--only-when-changed",
        action="store_true",
        help="Produce empty output when no files under recipes/models or tests/ppu/policy changed",
    )
    diff_cmd.add_argument(
        "--include-signoff-hint",
        action="store_true",
        help="Append the 3-item Model Recipe Sign-off checklist below the diff table",
    )
    diff_cmd.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write rendered Markdown to this path instead of stdout",
    )

    exp_cmd = sub.add_parser(
        "export",
        help="Export resolved canonical recipes into a downstream bundle JSON",
    )
    exp_cmd.add_argument(
        "--format",
        choices=["bundle-v1"],
        default="bundle-v1",
        help="Export schema format (default: bundle-v1)",
    )
    exp_cmd.add_argument(
        "--include-ci-only",
        action="store_true",
        help="Include variants and presets marked doc_tier=ci_only",
    )
    exp_cmd.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write exported JSON to this path instead of stdout",
    )

    args = parser.parse_args(argv)
    if args.command == "export":
        bundle = export_recipe_bundle(include_ci_only=args.include_ci_only)
        rendered_json = json.dumps(bundle, indent=2, ensure_ascii=False) + "\n"
        if args.output is None:
            print(rendered_json, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered_json, encoding="utf-8")
        return 0
    if args.command == "resolve":
        result = resolve_recipe(
            args.recipe,
            policy_path=args.policy,
            tier=args.tier,
            variant=args.variant,
            hardware=args.hardware,
            preset=args.preset,
            cache=args.cache,
            dummy_weights=args.dummy_weights,
            layer_override=getattr(args, "layer_override", _UNSET),
            assets_map_path=args.assets_map,
            model_dir=args.model_dir,
            host=args.host,
            port=args.port,
            served_model_name=args.served_model_name,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "diff":
        rendered = render_resolved_diff_markdown(
            base_ref=args.base_ref,
            head_ref=args.head_ref,
            base_root=args.base_root,
            head_root=args.head_root,
            use_merge_base=not args.no_merge_base,
            only_when_changed=args.only_when_changed,
            include_signoff_hint=args.include_signoff_hint,
        )
        if args.output is None:
            print(rendered, end="")
        else:
            args.output.write_text(rendered, encoding="utf-8")
        return 0

    if args.command == "render-matrix":
        target = args.output
        expected = render_ci_matrix_markdown()
        if args.check:
            check_path = target if target is not None else DEFAULT_MATRIX_DOC
            if not check_path.is_file():
                print(
                    f"matrix doc missing: {check_path}. Regenerate with:\n"
                    "  python3 scripts/ci/ppu_recipe.py render-matrix "
                    "--output tests/ppu/recipe-matrix.generated.md",
                    file=sys.stderr,
                )
                return 1
            actual = check_path.read_text(encoding="utf-8")
            if actual != expected:
                print(
                    f"matrix doc out of date: {check_path}. Regenerate with:\n"
                    "  python3 scripts/ci/ppu_recipe.py render-matrix "
                    "--output tests/ppu/recipe-matrix.generated.md",
                    file=sys.stderr,
                )
                return 1
            return 0
        if target is None:
            print(expected, end="")
        else:
            target.write_text(expected, encoding="utf-8")
        return 0

    target_paths = list(args.paths)
    check_stray = bool(args.all or not target_paths)
    if check_stray:
        target_paths = _discover_default_paths()
    parser_mode = "required" if args.require_vllm_parser else args.vllm_parser
    report = validate_paths(
        target_paths,
        vllm_parser_mode=parser_mode,
        check_repo_stray_recipes=check_stray,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as error:
        print(f"validation error: {_redact_error_text(str(error))}", file=sys.stderr)
        raise SystemExit(1) from error
