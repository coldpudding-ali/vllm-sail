# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI_DIR = ROOT / "scripts/ci"
POLICY = ROOT / "tests/ppu/policy/models/deepseek-v4.1-flash.yaml"
PREFILL_KEY = "deepseek-v4.1-flash-tp-prefill-only"
BASELINE = ROOT / "tests/e2e/perf/baselines/890p" / f"{PREFILL_KEY}-light-perf.json"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(CI_DIR))
    monkeypatch.syspath_prepend(str(ROOT / "tests/e2e/perf"))
    import ppu_recipe
    import ppu_recipe_light_perf

    return ppu_recipe, ppu_recipe_light_perf


def _write_policy(root, recipe_module, kind):
    policy = recipe_module._load_yaml(POLICY)
    policy["tiers"].pop("model_sanity")
    recipe_path = root / policy["recipe"]
    recipe_path.parent.mkdir(parents=True)
    recipe_doc = recipe_module._load_yaml(ROOT / policy["recipe"])
    # Reconstruct the two legacy formats without any newer benchmark presets.
    for name in policy["tiers"]["light_perf"]["presets"]:
        del recipe_doc["presets"][name]
    cases = [
        "prefill_4k=4096",
        "prefill_16k=16384",
        "prefill_64k=65536",
        "prefill_100k=102400",
    ]
    limits = {
        "max_model_len": 102528,
        "max_num_batched_tokens": 102528,
        "max_num_seqs": 1,
    }
    if kind == "groups":
        policy["tiers"]["light_perf"] = {
            "groups": {"prefill": {**limits, "cases": cases}}
        }
    else:
        recipe_doc["presets"]["prefill_light_perf"] = {
            "hardware": "zhenwu_m890",
            "select": {
                "features": {
                    "tool_calling": False,
                    "reasoning": False,
                    "spec_decoding": False,
                }
            },
            "args": [
                "--tokenizer-mode",
                "deepseek_v41",
                *[
                    f"--{flag.replace('_', '-')}={value}"
                    for flag, value in limits.items()
                ],
            ],
            "command": [
                "vllm",
                "bench",
                "forward",
                "--routing",
                "zipf",
                "--exclude-sampler",
                "--iters",
                "2",
                "--samples",
                "3",
                "--output-json",
                "prefill.json",
                *[token for case in cases for token in ("--case", case)],
            ],
        }
        policy["tiers"]["light_perf"] = {"preset": "prefill_light_perf"}
    recipe_path.write_text(yaml.safe_dump(recipe_doc))
    policy_path = root / POLICY.relative_to(ROOT)
    policy_path.parent.mkdir(parents=True)
    policy_path.write_text(yaml.safe_dump(policy))
    return recipe_path, policy_path


def test_trusted_fast_sanity_accepts_both_light_perf_formats(tmp_path, modules):
    import ppu_e2e_select

    recipe, _ = modules
    legacy, candidate = tmp_path / "legacy", tmp_path / "candidate"
    _write_policy(legacy, recipe, "groups")
    _write_policy(candidate, recipe, "preset")
    for models in ("", POLICY.stem):
        legacy_matrix = ppu_e2e_select.build_recipe_matrix(
            models, "fast_sanity", repo_root=legacy
        )
        assert legacy_matrix["include"]
        assert (
            ppu_e2e_select.build_recipe_matrix(
                models, "fast_sanity", repo_root=candidate
            )
            == legacy_matrix
        )
    light_perf = ppu_e2e_select.build_recipe_matrix(
        POLICY.stem, "light_perf", repo_root=candidate
    )
    assert light_perf["include"][0]["preset"] == "prefill_light_perf"


def test_light_perf_policy_rejects_combined_formats(tmp_path, modules):
    recipe, _ = modules
    _, policy_path = _write_policy(tmp_path, recipe, "groups")
    policy = recipe._load_yaml(policy_path)
    policy["tiers"]["light_perf"]["preset"] = "prefill_light_perf"
    with pytest.raises(recipe.ValidationError, match="exactly one of groups or preset"):
        recipe.validate_policy_structure(
            policy, context="test policy", base_dir=tmp_path
        )


@pytest.mark.parametrize(
    "routing", [[], ["--routing", "auto"], ["--routing", "unknown"]]
)
def test_forward_command_requires_concrete_routing(modules, routing):
    recipe, _ = modules
    command = [
        "vllm",
        "bench",
        "forward",
        "--case",
        "probe=128",
        "--output-json",
        "prefill.json",
        *routing,
    ]
    with pytest.raises(
        recipe.ValidationError, match="--routing must explicitly select"
    ):
        recipe._validate_forward_command(command, context="prefill_light_perf")


@pytest.mark.parametrize(
    "options, error",
    [
        (["--iters", "--samples", "5"], "--iters must be a positive integer"),
        (["--iters", "1.5"], "--iters must be a positive integer"),
        (["--iters=0"], "--iters must be a positive integer"),
        (["--samples", "-2"], "--samples must be a positive integer"),
        (["--samples", "many"], "--samples must be a positive integer"),
        (["--seed", "-1"], "--seed must be a non-negative integer"),
        (["--seed", "0.5"], "--seed must be a non-negative integer"),
        (["--kv-len-jitter", "1"], "--kv-len-jitter must be in"),
        (["--kv-len-jitter", "NaN"], "--kv-len-jitter must be in"),
        (["--exclude-sampler", "true"], "--exclude-sampler takes no value"),
    ],
)
def test_forward_command_rejects_invalid_options(modules, options, error):
    recipe, _ = modules
    command = [
        "vllm",
        "bench",
        "forward",
        "--case",
        "probe=128",
        "--output-json",
        "prefill.json",
        "--routing",
        "zipf",
        *options,
    ]
    with pytest.raises(recipe.ValidationError, match=error):
        recipe._validate_forward_command(command, context="prefill_light_perf")


@pytest.mark.parametrize("routing", ["real", "balanced", "zipf"])
def test_forward_command_accepts_explicit_routing_and_fractional_jitter(
    modules, routing
):
    recipe, _ = modules
    recipe._validate_forward_command(
        [
            "vllm",
            "bench",
            "forward",
            "--case",
            "probe=128",
            "--output-json",
            "prefill.json",
            "--routing",
            routing,
            "--kv-len-jitter",
            "0.25",
            "--seed",
            "0",
        ],
        context="prefill_light_perf",
    )


@pytest.mark.parametrize(
    "tier, preset, error",
    [
        ("fast_sanity", "prefill_light_perf", "requires a vllm serve preset"),
        ("light_perf", "prefill", "requires a vllm bench forward preset"),
    ],
)
def test_invalid_tier_preset_combinations(tmp_path, modules, tier, preset, error):
    recipe, _ = modules
    recipe_path, _ = _write_policy(tmp_path, recipe, "preset")
    with pytest.raises(recipe.ValidationError, match=error):
        recipe.resolve_recipe(recipe_path, preset=preset, tier=tier)


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--max-model-len", "0"),
        ("--max-num-batched-tokens", "-1"),
        ("--max-num-seqs", "0"),
    ],
)
def test_forward_preset_requires_positive_engine_limits(tmp_path, modules, flag, value):
    recipe, _ = modules
    recipe_path, _ = _write_policy(tmp_path, recipe, "preset")
    doc = recipe._load_yaml(recipe_path)
    doc["presets"]["prefill_light_perf"]["args"].append(f"{flag}={value}")
    recipe_path.write_text(yaml.safe_dump(doc))
    with pytest.raises(recipe.ValidationError, match=f"requires a positive {flag}"):
        recipe.resolve_recipe(recipe_path, preset="prefill_light_perf")


def test_required_parser_validation_uses_complete_forward_argv(
    tmp_path, modules, monkeypatch
):
    recipe, _ = modules
    recipe_path, _ = _write_policy(tmp_path, recipe, "preset")
    resolved = recipe.resolve_recipe(recipe_path, preset="prefill_light_perf")
    serve_parser = Mock()
    forward_parser = argparse.ArgumentParser(add_help=False)
    for flag, value, _ in recipe._parse_flag_entries(resolved["flags"]):
        forward_parser.add_argument(
            flag, action="store_true" if value is None else "store"
        )
    forward_parser.add_argument("--model", required=True)
    forward_parser.add_argument("--case", action="append", required=True)
    forward_parser.add_argument("--output-json", required=True)
    forward_parser.add_argument("--routing", choices=["zipf"])
    forward_parser.add_argument("--exclude-sampler", action="store_true")
    forward_parser.add_argument("--iters", type=int)
    forward_parser.add_argument("--samples", type=int)
    parse_forward = Mock(wraps=forward_parser.parse_args)
    monkeypatch.setattr(forward_parser, "parse_args", parse_forward)
    build_forward = Mock(return_value=forward_parser)
    monkeypatch.setattr(recipe, "_build_vllm_forward_parser", build_forward)
    validate_flags = recipe.validate_flags_with_parser

    def check(parser, flags, *, context, subcommand):
        if parser is serve_parser:
            assert subcommand == "serve"
            assert "--case" not in flags
            assert "--output-json" not in flags
        else:
            validate_flags(parser, flags, context=context, subcommand=subcommand)

    monkeypatch.setattr(recipe, "validate_flags_with_parser", check)
    report = recipe.validate_paths(
        [recipe_path], vllm_parser_mode="required", parser=serve_parser
    )
    assert report["parser_checked"] and report["checked_flag_sets"] > 1
    build_forward.assert_called_once_with()
    parse_forward.assert_called_once_with(resolved["argv"][3:])

    doc = recipe._load_yaml(recipe_path)
    doc["presets"]["prefill_light_perf"]["select"]["features"]["tool_calling"] = True
    recipe_path.write_text(yaml.safe_dump(doc))
    with pytest.raises(
        recipe.ValidationError,
        match=r"unknown vLLM bench forward flag '--enable-auto-tool-choice'",
    ):
        recipe.validate_paths(
            [recipe_path], vllm_parser_mode="required", parser=serve_parser
        )


def test_matrix_and_diff_display_preset_benchmarks(tmp_path, modules, monkeypatch):
    import ppu_e2e_select

    recipe, _ = modules
    legacy_root, preset_root = tmp_path / "legacy", tmp_path / "preset"
    _write_policy(legacy_root, recipe, "groups")
    recipe_path, policy_path = _write_policy(preset_root, recipe, "preset")
    resolved = recipe.resolve_recipe(
        recipe_path, policy_path=policy_path, base_dir=preset_root, tier="light_perf"
    )
    for root in (legacy_root, preset_root):
        monkeypatch.setattr(recipe, "REPO_ROOT", root)
        monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", root)
        docs = recipe.render_ci_matrix_markdown(base_dir=root / "tests/ppu")
        if root == preset_root:
            header = "## Lightweight performance presets (`light_perf`)"
            perf, catalog = docs.split(header)[1].split("## Registered Serving Presets")
            assert "vllm bench forward" in perf
            assert "--case prefill_100k=102400" in perf
            assert "prefill_light_perf" not in catalog
        else:
            assert "vllm bench forward" not in docs
        entries = recipe._collect_resolved_diff_entries(root, strict=True)
        perf_key = ("policy", f"{POLICY.stem}:light_perf")
        if root == preset_root:
            assert entries[perf_key]["argv"] == resolved["argv"]
        else:
            assert perf_key not in entries


def test_legacy_recipe_resolves_only_the_tp_prefill_command(tmp_path, modules):
    recipe, runner = modules
    recipe_path, policy_path = _write_policy(tmp_path, recipe, "groups")
    policy = recipe._load_yaml(policy_path)
    resolved = recipe.resolve_recipe(
        recipe_path, policy_path=policy_path, base_dir=tmp_path, tier="light_perf"
    )
    commands = runner.commands(
        resolved, policy["tiers"]["light_perf"]["groups"], tmp_path, tmp_path
    )
    assert list(commands) == ["prefill"]
    for cmd in commands.values():
        assert "--nproc-per-node=8" in cmd
        assert "--standalone" in cmd
        assert "--local-addr=127.0.0.1" in cmd[: cmd.index(runner.VLLM_CLI_MODULE)]
        assert "--shutdown-timeout=20" in cmd[: cmd.index(runner.VLLM_CLI_MODULE)]
        assert "--exclude-sampler" in cmd[cmd.index(runner.VLLM_CLI_MODULE) + 1 :]
        assert cmd[cmd.index("--load-format") + 1] == "dummy"
        assert "--no-enable-prefix-caching" in cmd
        assert "--tool-call-parser" not in cmd
        assert "--engram-config" in cmd
        assert cmd[cmd.index("--model") + 1] == str(tmp_path)
    assert "--max-model-len=102528" in commands["prefill"]
    assert not any(
        arg.startswith("--kv-cache-memory-bytes") for arg in commands["prefill"]
    )
    prefill = commands["prefill"]
    assert [prefill[i + 1] for i, flag in enumerate(prefill) if flag == "--case"] == [
        "prefill_4k=4096",
        "prefill_16k=16384",
        "prefill_64k=65536",
        "prefill_100k=102400",
    ]


def test_recipe_preset_resolves_only_the_tp_prefill_command(tmp_path, modules):
    recipe, _ = modules
    policy = recipe._load_yaml(POLICY)
    resolved = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(CI_DIR / "ppu_recipe.py"),
                "resolve",
                "--recipe",
                str(ROOT / policy["recipe"]),
                "--policy",
                str(POLICY),
                "--tier",
                "light_perf",
                "--preset",
                "TP_prefill_only",
                "--model-dir",
                str(tmp_path),
            ],
            text=True,
        )
    )
    assert resolved["preset"] == "TP_prefill_only"
    assert resolved["preset"] in policy["tiers"]["light_perf"]["presets"]
    prefill = resolved["argv"]
    assert (
        prefill
        == recipe.resolve_recipe(
            ROOT / policy["recipe"], preset="TP_prefill_only", model_dir=tmp_path
        )["argv"]
    )
    assert prefill[:5] == ["vllm", "bench", "forward", "--model", str(tmp_path)]
    assert "--exclude-sampler" in prefill
    assert prefill[prefill.index("--load-format") + 1] == "dummy"
    assert "--no-enable-prefix-caching" in prefill
    assert "--tool-call-parser" not in prefill
    assert "--engram-config" in prefill
    assert prefill[prefill.index("--gpu-memory-utilization") + 1] == "0.80"
    assert "--max-model-len=102528" in prefill
    assert not any(arg.startswith("--kv-cache-memory-bytes") for arg in prefill)
    assert [prefill[i + 1] for i, flag in enumerate(prefill) if flag == "--case"] == [
        "prefill_4k=4096",
        "prefill_16k=16384",
        "prefill_32k=32768",
        "prefill_64k=65536",
        "prefill_100k=102400",
    ]


def test_policy_validation_rejects_non_tp_light_perf_recipe(tmp_path, modules):
    recipe, _ = modules
    policy = recipe._load_yaml(POLICY)
    doc = recipe._load_yaml(ROOT / policy["recipe"])
    flags = doc["model"]["base_args"]
    flags[flags.index("--tensor-parallel-size") + 1] = "1"
    model_recipe = tmp_path / "prefill.yaml"
    model_recipe.write_text(yaml.safe_dump(doc))
    policy["recipe"] = model_recipe.name
    with pytest.raises(recipe.ValidationError, match="TP requires tensor parallelism"):
        recipe.validate_policy_structure(
            policy, context="light_perf", base_dir=tmp_path
        )


def test_variant_command_overrides_preset_command(tmp_path, modules):
    recipe, _ = modules
    model, _ = _write_policy(tmp_path, recipe, "preset")
    doc = recipe._load_yaml(model)
    preset = doc["presets"]["prefill_light_perf"]
    command = [
        "vllm",
        "bench",
        "forward",
        "--case",
        "probe=1",
        "--routing",
        "zipf",
        "--output-json",
        "prefill.json",
    ]
    preset["variant_overrides"] = {"default": {"command": command}}
    fixture = tmp_path / "recipe.yaml"
    fixture.write_text(yaml.safe_dump(doc))
    resolved = recipe.resolve_recipe(fixture, preset="prefill_light_perf")
    argv = resolved["argv"]
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--case"] == ["probe=1"]
    assert (
        resolved["config_digest"]
        != recipe.resolve_recipe(model, preset="prefill_light_perf")["config_digest"]
    )


@pytest.mark.parametrize(
    "command,error",
    [
        (["vllm", "serve"], "vllm bench forward"),
        (
            ["vllm", "bench", "forward", "--output-json", "../prefill.json"],
            "prefill.json",
        ),
        (
            ["vllm", "bench", "forward", "--output-json", "prefill.json"],
            "at least one --case",
        ),
        (
            [
                "vllm",
                "bench",
                "forward",
                "--case",
                "same=1",
                "--case",
                "same=2",
                "--output-json",
                "prefill.json",
            ],
            "unique NAME=SHAPE",
        ),
    ],
)
@pytest.mark.parametrize("variant_override", [False, True])
def test_prefill_preset_rejects_invalid_command(
    tmp_path, modules, command, error, variant_override
):
    recipe, _ = modules
    model, _ = _write_policy(tmp_path, recipe, "preset")
    doc = recipe._load_yaml(model)
    preset = doc["presets"]["prefill_light_perf"]
    if variant_override:
        preset["variant_overrides"] = {"default": {"command": command}}
    else:
        preset["command"] = command
    with pytest.raises(recipe.ValidationError, match=error):
        recipe.validate_serving_recipe_structure(doc, context="test recipe")


def test_snapshot_provenance_supports_commit_and_local_cache_ref(tmp_path, modules):
    recipe, runner = modules
    snapshots = tmp_path / "snapshots"
    alias = "local-ci-20261119"
    revision = "a" * 40
    local = runner.snapshot_provenance(snapshots / alias)
    assert local == {
        "checkpoint_source": "hf_snapshot",
        "checkpoint_revision": None,
        "checkpoint_cache_ref": alias,
    }
    recipe.redact_and_verify_public_payload(local)
    assert runner.snapshot_provenance(snapshots / revision) == {
        "checkpoint_source": "hf_snapshot",
        "checkpoint_revision": revision,
    }
    with pytest.raises(
        ValueError, match="Invalid offline checkpoint snapshot reference"
    ):
        runner.snapshot_provenance(snapshots / "invalid ref")


@pytest.mark.parametrize("routing", ["zipf", "balanced"])
def test_result_validation_and_comparison(tmp_path, modules, routing):
    _, runner = modules
    expected = {"prefill_4k": [{"query_len": 4096}]}
    path = tmp_path / "prefill.json"
    rank = {
        "finite": True,
        "routing": routing,
        "latency_us": {
            "timer": "graph_events_rank_max",
            "median": 100,
            "count": 100,
            "samples_us": [100] * 100,
        },
    }
    runner.write_json(
        path,
        [
            {
                "case": "prefill_4k",
                "requests": expected["prefill_4k"],
                "median_us": 100,
                "ranks": [rank] * 8,
            }
        ],
    )
    metrics = runner.read_measurements(path, expected, 8, routing=routing)
    wrong_routing = "balanced" if routing == "zipf" else "zipf"
    with pytest.raises(ValueError, match="rank evidence"):
        runner.read_measurements(path, expected, 8, routing=wrong_routing)
    with pytest.raises(ValueError, match="rank count"):
        runner.read_measurements(path, expected, 4)
    baseline = {"schema_version": 1, "config": {"devices": 8}, "metrics": metrics}
    result = runner.assess(baseline, baseline)
    assert result["status"] == "pass"
    assert runner.assess({**baseline, "config": None}, baseline) == {
        **result,
        "config_mismatch": ["devices"],
    }


@pytest.mark.parametrize(
    "kind, routing, capture, oom",
    [
        ("groups", "zipf", False, False),
        ("groups", "balanced", False, False),
        ("preset", "zipf", False, False),
        ("preset", "zipf", True, False),
        ("preset", "zipf", False, True),
    ],
)
def test_run_light_perf_with_both_policy_formats(
    tmp_path, monkeypatch, modules, kind, routing, capture, oom
):
    recipe, runner = modules
    source = tmp_path / "source"
    recipe_path, policy_path = _write_policy(source, recipe, kind)
    monkeypatch.setattr(recipe, "REPO_ROOT", source)
    baseline = json.loads(BASELINE.read_text())
    # Legacy policies use their original four prompts.
    baseline["metrics"] = {
        name: baseline["metrics"][name]
        for name in ("prefill_4k", "prefill_16k", "prefill_64k", "prefill_100k")
    }
    baseline["config"] = {"sdk_sha256": "e" * 64, "torch_sha256": "d" * 64}
    for metric in baseline["metrics"].values():
        metric["cv"] = 0
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        (checkpoint / name).write_bytes(b"{}\n")
    runner.write_json(
        checkpoint / "config.json",
        {
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "mxfp4"},
        },
    )
    baseline_path = (
        tmp_path / BASELINE.parent.relative_to(ROOT) / f"{POLICY.stem}-light-perf.json"
    )
    baseline_path.parent.mkdir(parents=True)
    if not capture:
        runner.write_json(baseline_path, baseline)
    runner.write_json(tmp_path / "provenance.json", {"commits": {}})
    image_stack = tmp_path / "image-stack.json"
    runner.write_json(
        image_stack,
        {"sdk_sha256": baseline["config"]["sdk_sha256"], "torch_sha256": "f" * 64},
    )

    resolved = recipe.resolve_recipe(
        recipe_path, policy_path=policy_path, tier="light_perf", model_dir=checkpoint
    )

    def add_forward_args(parser):
        choices = ["auto", "real", "balanced"]
        if routing == "zipf":
            choices.append("zipf")
            parser.add_argument("--exclude-sampler", action="store_true")
        parser.add_argument("--routing", choices=choices)
        if kind == "preset":
            for flag, value, _ in recipe._parse_flag_entries(resolved["flags"]):
                parser.add_argument(
                    flag, action="store_true" if value is None else "store"
                )
            parser.add_argument("--model")
            parser.add_argument("--iters", type=int)
            parser.add_argument("--samples", type=int)
            parser.add_argument("--case", action="append")
            parser.add_argument("--output-json")

    imports = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 8, get_device_name=lambda _: "ZW-M890P"
            )
        ),
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *_, **__: checkpoint
        ),
        "vllm.platforms": SimpleNamespace(
            current_platform=SimpleNamespace(is_ppu=lambda: True)
        ),
        "vllm.plugins": SimpleNamespace(load_general_plugins=lambda: None),
        "vllm.benchmarks.forward.main": SimpleNamespace(add_cli_args=add_forward_args),
        "vllm.utils.argparse_utils": SimpleNamespace(
            FlexibleArgumentParser=argparse.ArgumentParser
        ),
        "vllm.benchmarks.forward.shapes": SimpleNamespace(
            parse_case=lambda raw: SimpleNamespace(
                name=raw.partition("=")[0], requests=[]
            )
        ),
    }
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    launch = Mock(
        side_effect=runner.BenchmarkOutOfMemory("rank 3 OOM") if oom else None
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "run_benchmark", launch)
    measurements = Mock(return_value=baseline["metrics"])
    monkeypatch.setattr(runner, "read_measurements", measurements)
    args = SimpleNamespace(
        recipe=recipe_path,
        policy=policy_path,
        results_dir=tmp_path / "results",
        image_stack=image_stack,
        capture_baseline=capture,
        local_checkpoint=None,
        assets_map=None,
    )
    assert runner.run(args) == (1 if oom else 0)
    launch.assert_called_once()
    command = launch.call_args.args[0]
    assert command[command.index("--routing") + 1] == routing
    assert ("--exclude-sampler" in command) == (routing == "zipf")
    if kind == "preset":
        assert command[command.index("--no-python") + 1 :] == resolved["argv"]
        assert launch.call_args.kwargs["cwd"] == args.results_dir
    else:
        assert runner.VLLM_CLI_MODULE in command
    summary = json.loads((args.results_dir / "summary.json").read_text())
    if oom:
        measurements.assert_not_called()
        assert summary == {
            "status": "fail",
            "failure_reason": "light_perf_measurement_oom",
            "cases": [],
        }
        return
    measurements.assert_called_once_with(
        args.results_dir / "prefill.json",
        dict.fromkeys(baseline["metrics"], []),
        8,
        routing=routing,
        sample_count=6 if kind == "preset" else 100,
    )
    assert summary["status"] == "pass"
    if capture:
        captured = json.loads((args.results_dir / baseline_path.name).read_text())
        assert captured == {
            "schema_version": 1,
            "metrics": {
                name: {"median_us": metric["median_us"]}
                for name, metric in baseline["metrics"].items()
            },
        }
        return
    assert {"checkpoint_files_sha256", "torch_sha256"} <= set(
        summary["config_mismatch"]
    )
    assert {case["case"]: case["status"] for case in summary["cases"]} == dict.fromkeys(
        baseline["metrics"], "PASS"
    )


@pytest.mark.parametrize(
    "capture, mounted", [(True, False), (True, True), (False, False)]
)
def test_run_launches_resolved_preset_and_round_trips_baseline(
    tmp_path, monkeypatch, modules, capture, mounted
):
    recipe, runner = modules
    policy = recipe._load_yaml(POLICY)
    baseline = json.loads(BASELINE.read_text())
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        (checkpoint / name).write_bytes(b"{}\n")
    quant = {"quant_method": "mxfp4"}
    config = {"model_type": "deepseek_v41"}
    if capture:
        config["text_config"] = {"quantization_config": quant}
    else:
        config["quantization_config"] = quant
    runner.write_json(checkpoint / "config.json", config)
    baseline_name = BASELINE.name
    baseline_path = tmp_path / BASELINE.relative_to(ROOT)
    baseline_path.parent.mkdir(parents=True)
    if not capture:
        runner.write_json(baseline_path, baseline)
    runner.write_json(tmp_path / "provenance.json", {"commits": {}})
    image_stack = tmp_path / "image-stack.json"
    runner.write_json(
        image_stack,
        {"sdk_sha256": "e" * 64, "torch_sha256": "f" * 64},
    )

    resolved = recipe.resolve_recipe(
        ROOT / policy["recipe"],
        policy_path=POLICY,
        tier="light_perf",
        preset="TP_prefill_only",
        model_dir=checkpoint,
    )

    def add_forward_args(parser):
        for flag, value, _ in recipe._parse_flag_entries(resolved["flags"]):
            if flag == "--max-num-batched-tokens":
                parser.add_argument(flag, type=int)
            else:
                parser.add_argument(
                    flag, action="store_true" if value is None else "store"
                )
        for flag in (
            "--model",
            "--seed",
            "--kv-len-jitter",
            "--routing",
            "--output-json",
        ):
            parser.add_argument(flag)
        parser.add_argument("--exclude-sampler", action="store_true")
        parser.add_argument("--iters", type=int)
        parser.add_argument("--samples", type=int)
        parser.add_argument("--case", action="append")

    @dataclass
    class PrefillRequest:
        query_len: int
        prefix_hit = False

    def parse_prefill(raw):
        name, _, length = raw.partition("=")
        return SimpleNamespace(name=name, requests=[PrefillRequest(int(length))])

    imports = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 8, get_device_name=lambda _: "ZW-M890P"
            )
        ),
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *_, **__: checkpoint
        ),
        "vllm.platforms": SimpleNamespace(
            current_platform=SimpleNamespace(is_ppu=lambda: True)
        ),
        "vllm.plugins": SimpleNamespace(load_general_plugins=lambda: None),
        "vllm.benchmarks.forward.main": SimpleNamespace(add_cli_args=add_forward_args),
        "vllm.utils.argparse_utils": SimpleNamespace(
            FlexibleArgumentParser=argparse.ArgumentParser
        ),
        "vllm.benchmarks.forward.shapes": SimpleNamespace(parse_case=parse_prefill),
    }
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    launch = Mock()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "run_benchmark", launch)
    measurements = Mock(
        return_value={
            name: {**metric, "cv": 0.0} for name, metric in baseline["metrics"].items()
        }
    )
    monkeypatch.setattr(runner, "read_measurements", measurements)
    args = SimpleNamespace(
        recipe=ROOT / policy["recipe"],
        policy=POLICY,
        preset="TP_prefill_only",
        results_dir=tmp_path / "results",
        image_stack=image_stack,
        capture_baseline=capture,
        local_checkpoint=checkpoint if capture and not mounted else None,
        assets_map=None,
    )
    if mounted:
        args.assets_map = tmp_path / "assets.json"
        runner.write_json(
            args.assets_map, {"deepseek-v4.1-flash-mxfp4": str(checkpoint)}
        )
        imports["huggingface_hub"].snapshot_download = Mock(side_effect=AssertionError)
    if not capture:
        misplaced = baseline_path.parents[1] / "810e" / baseline_name
        misplaced.parent.mkdir()
        baseline_path.rename(misplaced)
        with pytest.raises(FileNotFoundError) as missing:
            runner.run(args)
        assert Path(missing.value.filename) == baseline_path
        launch.assert_not_called()
        misplaced.rename(baseline_path)
    assert runner.run(args) == 0
    launch.assert_called_once()
    assert launch.call_args.args[0] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--shutdown-timeout=20",
        "--nproc-per-node=8",
        "--no-python",
        *resolved["argv"],
    ]
    assert launch.call_args.kwargs["cwd"] == args.results_dir
    tokens = {f"prefill_{n}k": n * 1024 for n in (4, 16, 32, 64, 100)}
    measurements.assert_called_once_with(
        args.results_dir / "forward.json",
        {name: [{"query_len": n}] for name, n in tokens.items()},
        8,
        routing="zipf",
        sample_count=100,
        expected_tokens=tokens,
    )
    summary = json.loads((args.results_dir / "summary.json").read_text())
    assert summary["status"] == "pass"
    measurement = json.loads((args.results_dir / "measurement.json").read_text())
    assert measurement["config"]["hardware"] == resolved["hardware"]
    assert measurement["config"]["precision"] == resolved["precision"]
    assert measurement["config"]["variant"] == resolved["variant"]
    if mounted:
        assert measurement["provenance"]["checkpoint_source"] == "mounted_checkpoint"
    assert "config_mismatch" not in summary
    if capture:
        captured = json.loads((args.results_dir / baseline_name).read_text())
        assert captured == baseline
        assert set(captured) == {"schema_version", "metrics"}
        assert all(
            set(metric) == {"median_us"} for metric in captured["metrics"].values()
        )
    else:
        assert {
            case["case"]: case["status"] for case in summary["cases"]
        } == dict.fromkeys(baseline["metrics"], "PASS")

    runner.write_json(
        checkpoint / "config.json",
        {
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "compressed-tensors"},
        },
    )
    launch.reset_mock()
    with pytest.raises(
        ValueError, match=f"Expected a DeepSeek V4.1 {resolved['precision']} checkpoint"
    ):
        runner.run(args)
    launch.assert_not_called()


@pytest.mark.parametrize(
    "devices",
    [
        ["ZW-M890P"] * 8,
        ["PPU-ZW810E"] * 7,
        ["PPU-ZW810E"] * 7 + ["ZW-M890P"],
        ["unknown"] * 8,
    ],
)
def test_light_perf_rejects_wrong_board_or_count(modules, devices):
    _, runner = modules
    with pytest.raises(ValueError, match="requires 8 PPU-ZW810E"):
        runner.baseline_chip({"hardware": "zhenwu_810e", "ppu_count": 8}, devices)


def test_light_perf_selects_baseline_chip_for_matching_devices(modules):
    _, runner = modules
    assert (
        runner.baseline_chip(
            {"hardware": "zhenwu_810e", "ppu_count": 2}, ["PPU-ZW810E"] * 2
        )
        == "810e"
    )


@pytest.mark.parametrize("torch_differs", [False, True])
@pytest.mark.parametrize(
    "median_us, cv, case_status, reason",
    [
        (99, 0, "PASS", "not_applicable"),
        (104.99, 0, "PASS", "not_applicable"),
        (105, 0, "PASS", "not_applicable"),
        (105.00001, 0, "FAIL", "light_perf_regression"),
        (106, 0.10, "FAIL", "light_perf_regression"),
        (104, 0.16, "PASS", "not_applicable"),
        (105, 0.35, "PASS", "not_applicable"),
        (105.00001, 0.35, "FAIL", "light_perf_regression"),
        (104, 0.35001, "UNSTABLE", "light_perf_measurement_unstable"),
        (106, 0.35001, "FAIL", "light_perf_regression"),
    ],
)
def test_light_perf_regression_threshold(
    modules, median_us, cv, case_status, reason, torch_differs
):
    _, runner = modules
    baseline = {
        "schema_version": 1,
        "config": {"torch_sha256": "baseline"},
        "metrics": {"prefill_4k": {"median_us": 100, "cv": 0}},
    }
    current = {
        **baseline,
        "config": {"torch_sha256": "current" if torch_differs else "baseline"},
        "metrics": {"prefill_4k": {"median_us": median_us, "cv": cv}},
    }
    actual = runner.assess(current, baseline)
    assert actual["cases"][0]["status"] == case_status
    assert actual["failure_reason"] == reason
    assert actual["status"] == ("pass" if case_status == "PASS" else "fail")
    assert actual.get("config_mismatch", []) == (
        ["torch_sha256"] if torch_differs else []
    )


@pytest.mark.parametrize("median,status", [(105, "PASS"), (106, "FAIL")])
def test_light_perf_assesses_latency_only_baseline(modules, median, status):
    _, runner = modules
    baseline = {"schema_version": 1, "metrics": {"prefill_4k": {"median_us": 100}}}
    current = {
        "schema_version": 1,
        "config": {"torch_sha256": "current"},
        "metrics": {"prefill_4k": {"median_us": median, "cv": 0}},
    }
    report = runner.assess(current, baseline)
    assert report["cases"][0]["status"] == status
    assert report["status"] == status.lower()
    assert report["failure_reason"] == (
        "not_applicable" if status == "PASS" else "light_perf_regression"
    )
    assert "config_mismatch" not in report


def test_one_regressed_case_is_reported_to_nightly(tmp_path, monkeypatch, modules):
    _, runner = modules
    from ppu_notify_nightly import collect
    from ppu_notify_summary import JobExecution, make_payload

    baseline = json.loads(BASELINE.read_text())
    baseline["config"] = {"torch_sha256": "baseline"}
    baseline["metrics"] = {
        name: {**metric, "cv": 0} for name, metric in baseline["metrics"].items()
    }
    baseline_us = baseline["metrics"]["prefill_16k"]["median_us"]
    current = {
        **baseline,
        "config": {**baseline["config"], "torch_sha256": "current"},
        "metrics": {
            **baseline["metrics"],
            "prefill_16k": {"median_us": baseline_us * 1.06, "cv": 0},
        },
    }
    report = runner.assess(current, baseline)
    assert report["status"] == "fail"
    assert sum(case["status"] == "FAIL" for case in report["cases"]) == 1

    private = tmp_path / "private"
    (private / "results").mkdir(parents=True)
    runner.write_json(private / "results/summary.json", report)
    public = tmp_path / f"ppu-recipe-light_perf-{PREFILL_KEY}-123-1"
    public.mkdir()
    summary = tmp_path / "step-summary.md"
    for key, value in {
        "PRIVATE_DIR": str(private),
        "PUBLIC_DIR": str(public),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "RECIPE_OUTCOME": "failure",
        "RETENTION_OUTCOME": "success",
        "GITHUB_REPOSITORY": "example/framework",
        "GITHUB_RUN_ID": "123",
        "NOTIFY_SELECT_RESULT": "success",
        "NOTIFY_BUILD_RESULT": "success",
        "NOTIFY_RECIPE_RESULT": "success",
        "NOTIFY_LEGACY_RESULT": "skipped",
        "NOTIFY_RECIPE_MATRIX": '{"include":[{"key":"atlas"}]}',
        "NOTIFY_LEGACY_MATRIX": "",
        "NOTIFY_LIGHT_PERF_MODELS": f"{PREFILL_KEY},atlas",
    }.items():
        monkeypatch.setenv(key, value)
    assert runner.publish() == 0
    assert (tmp_path / "outputs").read_text() == "status=fail\n"
    assert "| +6.00% | FAIL |" in summary.read_text()
    assert "Baseline configuration differs in torch_sha256." in summary.read_text()

    recipe_job = "Recipe model sanity & micro-E2E / Model sanity & micro-E2E atlas"
    light_perf_job = f"Lightweight Performance Regression / Light perf {PREFILL_KEY}"
    atlas_perf_job = "Lightweight Performance Regression / Light perf atlas"
    artifact = tmp_path / "ppu-recipe-model_sanity-atlas-123-1"
    artifact.mkdir()
    runner.write_json(
        artifact / "summary.json",
        {
            "model_key": "atlas",
            "status": "pass",
            "failure_reason": "not_applicable",
            "gsm8k": {"gate": "pass", "score": 0.9, "golden_score": 0.9},
            "micro_e2e": "pass",
        },
    )
    atlas_perf_artifact = tmp_path / "ppu-recipe-light_perf-atlas-123-1"
    atlas_perf_artifact.mkdir()
    runner.write_json(
        atlas_perf_artifact / "summary.json", runner.assess(baseline, baseline)
    )
    jobs = {
        recipe_job: JobExecution("success", 1, 201, 60),
        light_perf_job: JobExecution("failure", 1, 202, 720),
        atlas_perf_job: JobExecution("success", 1, 203, 60),
    }
    monkeypatch.setattr(
        "ppu_notify_nightly.run_jobs",
        lambda expected: ({name: jobs[name] for name in expected}, 0),
    )
    report = collect(tmp_path)
    rows = report["results"]
    assert [(row["model"], row["status"]) for row in rows] == [
        ("atlas", "pass"),
        (f"{PREFILL_KEY}-light-perf", "fail"),
        ("atlas-light-perf", "pass"),
    ]
    markdown = make_payload(report, {}, 0, version="main")["markdown"]
    assert markdown["title"] == "[vllm-sail | main] PPU Nightly 晨报"
    assert (
        f"`{PREFILL_KEY}-light-perf` · lightweight performance regression"
        in markdown["text"]
    )
    assert "actions/runs/123/job/202" in markdown["text"]
    monkeypatch.setenv("NOTIFY_LIGHT_PERF_MODELS", "")
    assert collect(tmp_path)["results"] == rows[:1]


@pytest.mark.parametrize(
    "results, recipe_outcome, retention_outcome, reason",
    [
        ("missing", "failure", "success", "model_cache_check_failed"),
        ("legacy_mismatch", "failure", "success", "light_perf_config_mismatch"),
        ("malformed", "success", "success", "light_perf_measurement_failed"),
        ("empty", "success", "success", "light_perf_measurement_failed"),
        ("pass", "success", "failure", "private_retention_failed"),
        ("pass", "success", "success", "not_applicable"),
        ("oom", "failure", "success", "light_perf_measurement_oom"),
        ("timeout", "failure", "success", "light_perf_measurement_timeout"),
    ],
)
def test_isolated_publisher_emits_verdict_without_private_details(
    tmp_path, results, recipe_outcome, retention_outcome, reason
):
    private = tmp_path / "private"
    (private / "results").mkdir(parents=True)
    phase = "model_cache_check" if results == "missing" else "light_perf_measurement"
    (private / "recipe-phase.txt").write_text(phase + "\n")
    (private / "runtime.log").write_text("private-runtime-error\n")
    evidence = private / "results/summary.json"
    row = {
        "case": "prefill_4k",
        "status": "PASS",
        "median_us": 100,
        "baseline_us": 100,
        "delta": 0,
    }
    if results == "malformed":
        evidence.write_text("{-private-detail")
    elif results != "missing":
        report = {
            "status": "pass" if results in ("empty", "pass") else "fail",
            "failure_reason": "not_applicable"
            if results in ("empty", "pass")
            else reason,
            "cases": [row] if results == "pass" else [],
        }
        if results in ("legacy_mismatch", "pass"):
            report["config_mismatch"] = ["torch_sha256", "private-detail"]
        evidence.write_text(json.dumps(report))

    public = tmp_path / "public"
    public.mkdir()
    summary = tmp_path / "step-summary.md"
    result = subprocess.run(
        [sys.executable, "-IB", str(CI_DIR / "ppu_recipe_light_perf.py"), "publish"],
        env={
            **os.environ,
            "PRIVATE_DIR": str(private),
            "PUBLIC_DIR": str(public),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
            "RECIPE_OUTCOME": recipe_outcome,
            "RETENTION_OUTCOME": retention_outcome,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    expected = {
        "status": "pass" if reason == "not_applicable" else "fail",
        "failure_reason": reason,
        "cases": [row] if results == "pass" else [],
    }
    if results in ("legacy_mismatch", "pass"):
        expected["config_mismatch"] = ["torch_sha256"]
        assert "Baseline configuration differs in torch_sha256." in summary.read_text()
    assert json.loads((public / "summary.json").read_text()) == expected
    assert (tmp_path / "outputs").read_text() == f"status={expected['status']}\n"
    assert expected["failure_reason"] in summary.read_text()
    for output in (result.stdout, result.stderr, summary.read_text()):
        assert "private-runtime-error" not in output
        assert "private-detail" not in output


@pytest.mark.parametrize(
    "reason, phase",
    [
        ("wheel_verification_failed", "runtime_setup"),
        ("runtime_dependencies_failed", "runtime_setup"),
        ("platform_check_failed", "runtime_setup"),
        ("recipe_validation_failed", "runtime_setup"),
        ("runtime_setup_failed", "runtime_setup"),
        ("model_cache_check_failed", "model_cache_check"),
        ("private_retention_failed", "private_retention"),
        ("light_perf_config_mismatch", "runtime_setup"),
        ("light_perf_measurement_oom", "lightweight performance regression"),
        ("light_perf_measurement_timeout", "lightweight performance regression"),
        ("light_perf_regression", "lightweight performance regression"),
        ("unexpected", "unknown"),
    ],
)
def test_nightly_attributes_light_perf_failures(tmp_path, modules, reason, phase):
    _, runner = modules
    from ppu_notify_nightly import light_perf_evidence

    artifact = tmp_path / "ppu-recipe-light_perf-deepseek-v4.1-flash-123-1"
    artifact.mkdir()
    runner.write_json(
        artifact / "summary.json",
        {"status": "fail", "failure_reason": reason, "cases": []},
    )
    assert light_perf_evidence(tmp_path, POLICY.stem, "123", 1) == (
        "fail",
        phase,
        None,
        None,
    )


@pytest.mark.parametrize("launch_signal", [None, signal.SIGTERM, signal.SIGINT])
def test_light_perf_timeout_or_cancellation_stops_launcher(
    tmp_path, monkeypatch, modules, launch_signal
):
    _, runner = modules
    launch = subprocess.Popen
    processes = []

    def track(*args, **kwargs):
        assert kwargs["start_new_session"] is True
        proc = launch(*args, **kwargs)
        processes.append(proc)
        if launch_signal is not None:
            os.kill(os.getpid(), launch_signal)
        return proc

    monkeypatch.setattr(subprocess, "Popen", track)
    monkeypatch.setattr(runner, "BENCHMARK_TIMEOUT_S", 0.1)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    argv = [sys.executable, "-c", "import time; time.sleep(60)"]
    expected = subprocess.TimeoutExpired if launch_signal is None else SystemExit
    with (tmp_path / "log").open("w") as log, pytest.raises(expected) as error:
        runner.run_benchmark(argv, os.environ, log)
    if launch_signal is not None:
        assert error.value.code == 128 + launch_signal
    assert len(processes) == 1
    assert processes[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert all(signal.getsignal(sig) == handler for sig, handler in handlers.items())


def test_light_perf_rank_oom_stops_hung_launcher(tmp_path, monkeypatch, modules):
    _, runner = modules
    launch = subprocess.Popen
    processes = []

    def track(*args, **kwargs):
        process = launch(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", track)
    monkeypatch.setattr(runner, "BENCHMARK_TIMEOUT_S", 10)
    argv = [
        sys.executable,
        "-c",
        "import sys, time\n"
        "sys.stderr.write('[rank3]: torch.OutOf')\n"
        "sys.stderr.flush()\n"
        "time.sleep(1.2)\n"
        "sys.stderr.write('MemoryError: CUDA out of memory\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(60)\n",
    ]
    with (
        (tmp_path / "prefill.log").open("w") as log,
        pytest.raises(runner.BenchmarkOutOfMemory, match="rank 3"),
    ):
        runner.run_benchmark(argv, os.environ, log)
    assert len(processes) == 1
    assert processes[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)


def test_light_perf_ignores_recovered_oom_warning(tmp_path, modules):
    _, runner = modules
    argv = [
        sys.executable,
        "-c",
        "print('[rank0]: WARNING recovered from CUDA out of memory')",
    ]
    with (tmp_path / "prefill.log").open("w") as log:
        runner.run_benchmark(argv, os.environ, log)


@pytest.mark.parametrize(
    "models, scheduled, enabled, skip_build, light_perf",
    [
        ("light_perf:deepseek-v4.1-flash", False, False, False, True),
        ("", True, False, False, False),
        ("", True, True, False, True),
        ("", False, True, False, True),
        ("recipe:all", False, True, False, True),
        ("recipe:all", False, True, True, False),
        ("", False, True, True, False),
        ("recipe:deepseek-v4.1-flash", False, True, False, False),
        ("recipe:deepseek-v4.1-flash", False, False, False, False),
        ("recipe:all", False, False, False, False),
        ("", False, False, True, False),
    ],
)
def test_nightly_selection(
    tmp_path, models, scheduled, enabled, skip_build, light_perf
):
    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(s for s in flow["jobs"]["select"]["steps"] if s.get("id") == "select")
    assert step["env"]["SCHEDULED_LIGHT_PERF_ENABLED"] == "true"
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "output"
    env = {
        **os.environ,
        "TARGET_SHA": "b" * 40,
        "GITHUB_OUTPUT": str(output),
        "MODELS": models,
        "SKIP_WHEEL_BUILD": str(skip_build).lower(),
        "RECIPE_PUBLIC_ENABLED": "true",
        "SCHEDULED_RECIPE_ENABLED": str(scheduled).lower(),
        "SCHEDULED_LIGHT_PERF_ENABLED": str(enabled).lower(),
    }
    subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, env=env, check=True)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if light_perf:
        jobs = json.loads(values["light_perf_matrix"])["include"]
        slugs = list(dict.fromkeys(Path(job["policy_path"]).stem for job in jobs))
        assert values["light_perf_models"] == ",".join(slugs)
        if models.startswith("light_perf:"):
            assert slugs == [models.removeprefix("light_perf:")]
        else:
            assert POLICY.stem in slugs
    else:
        assert values["light_perf_models"] == ""
    assert bool(values.get("light_perf_keys")) == light_perf
    if models.startswith("light_perf:"):
        assert not values.get("matrix") and values.get("run_recipe") != "true"
        assert values.get("run_recipe_810e") != "true"
        assert values["full_run"] == "false"
    elif models.startswith("recipe:"):
        assert "matrix" not in values
        if models == "recipe:all":
            assert values["recipe_models"] == ""
            assert values["full_run"] == "true"
            assert json.loads(values["recipe_matrix"])["include"]
        else:
            assert values["recipe_models"] == "deepseek-v4.1-flash"
            assert (
                json.loads(values["recipe_matrix"])["include"][0]["key"]
                == "deepseek-v4.1-flash"
            )
    else:
        assert "matrix" not in values
        assert values["recipe_models"] == ""
        assert values["run_recipe"] == "true"
        assert values["full_run"] == "true"
        assert json.loads(values["recipe_matrix"])["include"]


def test_nightly_rejects_unprefixed_model_key(tmp_path):
    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(s for s in flow["jobs"]["select"]["steps"] if s.get("id") == "select")
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "output"
    selection = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "TARGET_SHA": "b" * 40,
            "GITHUB_OUTPUT": str(output),
            "MODELS": "deepseek-v4-int8",
            "SKIP_WHEEL_BUILD": "false",
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": "false",
            "SCHEDULED_LIGHT_PERF_ENABLED": "false",
        },
        capture_output=True,
        text=True,
    )
    assert selection.returncode != 0
    assert "recipe:" in selection.stderr
    assert "unprefixed model keys" in selection.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    "scheduled, light_perf_policies",
    [(False, ()), (True, ()), (True, (POLICY.stem, "extra-light-perf"))],
)
def test_nightly_light_perf_uses_policies_from_target(
    tmp_path, scheduled, light_perf_policies
):
    target = tmp_path / "target"
    policy = yaml.safe_load(POLICY.read_text())
    for path in (
        CI_DIR / "ppu_recipe.py",
        CI_DIR / "ppu_e2e_select.py",
        ROOT / policy["recipe"],
        ROOT / "tests/ppu/policy/datasets/gsm8k.yaml",
    ):
        copy = target / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    target_policy = target / POLICY.relative_to(ROOT)
    target_policy.parent.mkdir(parents=True)
    if not light_perf_policies:
        policy["tiers"].pop("light_perf")
    target_policy.write_text(yaml.safe_dump(policy))
    if "extra-light-perf" in light_perf_policies:
        policy["tiers"].pop("model_sanity")
        target_policy.with_name("extra-light-perf.yaml").write_text(
            yaml.safe_dump(policy)
        )

    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(
        step for step in flow["jobs"]["select"]["steps"] if step.get("id") == "select"
    )
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "outputs"
    selection = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=target,
        env={
            **os.environ,
            "TARGET_SHA": "b" * 40,
            "GITHUB_OUTPUT": str(output),
            "MODELS": "" if scheduled else "light_perf:deepseek-v4.1-flash",
            "SKIP_WHEEL_BUILD": "false",
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": str(scheduled).lower(),
            "SCHEDULED_LIGHT_PERF_ENABLED": str(scheduled).lower(),
        },
        capture_output=True,
        text=True,
    )
    if scheduled:
        assert selection.returncode == 0, selection.stderr
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert values["light_perf_models"] == ",".join(light_perf_policies)
        assert values["run_recipe"] == "true"
        return
    assert selection.returncode != 0
    assert (
        "Light perf policy is unavailable for the selected target_ref"
        in selection.stderr
    )
    assert "has no tier 'light_perf'" in selection.stderr
    assert not output.exists()
