# SPDX-License-Identifier: Apache-2.0
"""Verify coalescing, rank evidence and independent preset verdicts on CPU."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest


@dataclass
class Request:
    query_len: int
    kv_len: int

    @property
    def prefix_hit(self):
        return self.kv_len > self.query_len > 1

    @property
    def prefix_len(self):
        return self.kv_len - self.query_len


def parse_case(raw):
    name, shape = raw.split("=")
    q, _, k = shape.partition("@")
    return SimpleNamespace(name=name, requests=[Request(int(q), int(k or q))])


def result(raw):
    case = parse_case(raw)
    return {
        "case": case.name,
        "requests": [asdict(r) for r in case.requests],
        "median_us": 100.25,
        "ranks": [
            {
                "routing": "zipf",
                "timing_scope": "target_only",
                "num_tokens": case.requests[0].query_len,
                "finite": True,
                "latency_us": {
                    "timer": "graph_events_rank_max",
                    "median": 100.25,
                    "count": 4,
                    "samples_us": [100.25] * 4,
                },
            }
            for _ in range(2)
        ],
    }


@pytest.fixture
def bench(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts/ci"))
    monkeypatch.syspath_prepend(str(root / "tests/e2e/perf"))
    import ppu_recipe
    import ppu_recipe_light_perf as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for file in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        runner.write_json(checkpoint / file, {})
    presets = {
        "TP_prefill_only": ["--case=small=128", "--case", "medium=256"],
        "TP_cached": ["--case", "cached=16@48", "--seed=1"],
        "TP_decode_only": ["--case", "small=1@64"],
    }
    args = argparse.Namespace(
        recipe=tmp_path / "recipe.yaml",
        policy=tmp_path / "example.yaml",
        preset=None,
        presets=",".join(presets),
        capture_baseline=True,
        capture_cases=None,
        results_dir=tmp_path / "results",
        image_stack=tmp_path / "image-stack.json",
        assets_map=None,
        local_checkpoint=None,
    )
    runner.write_json(
        args.policy, {"tiers": {"light_perf": {"presets": list(presets)}}}
    )
    runner.write_json(tmp_path / "provenance.json", {"commits": {}})
    runner.write_json(
        args.image_stack, {"sdk_sha256": "a" * 64, "torch_sha256": "b" * 64}
    )
    state = SimpleNamespace(
        runner=runner,
        args=args,
        presets=presets,
        overrides={},
        launches=[],
        invalid=None,
        baseline=tmp_path / "tests/e2e/perf/baselines/890p",
    )

    def resolve(recipe, *, policy_path, tier, preset, model_dir=None):
        model = "example/model"
        return {
            "model_id": model,
            "hf_model_id": model,
            "preset": preset,
            "topology": {"kind": "single_node"},
            "ppu_count": 2,
            "dp_size": 1,
            "dp_size_local": 1,
            "hardware": "zhenwu_m890",
            "precision": "fp8",
            "variant": "default",
            "server_env": {},
            "config_digest": "c" * 64,
            "argv": [
                "vllm",
                "bench",
                "forward",
                "--model",
                str(model_dir or model),
                *presets[preset],
                "--output-json",
                "forward.json",
            ],
            **state.overrides.get(preset, {}),
        }

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--model")
    parser.add_argument("--seed")
    parser.add_argument("--output-json")
    parser.set_defaults(routing="zipf", iters=2, samples=2, max_num_batched_tokens=512)
    monkeypatch.setattr(ppu_recipe, "resolve_recipe", resolve)
    monkeypatch.setattr(ppu_recipe, "_build_vllm_forward_parser", lambda **_: parser)
    for module, stub in {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 2, get_device_name=lambda _: "ZW-M890P"
            )
        ),
        "vllm.platforms": SimpleNamespace(
            current_platform=SimpleNamespace(is_ppu=lambda: True)
        ),
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *a, **kw: checkpoint
        ),
        "vllm.benchmarks.forward.shapes": SimpleNamespace(parse_case=parse_case),
    }.items():
        monkeypatch.setitem(sys.modules, module, stub)

    def launch(argv, env, log, *, cwd):
        cli = parser.parse_args(argv[argv.index("forward") + 1 :])
        assert cli.model == str(checkpoint)
        assert "--nproc-per-node=2" in argv
        assert cwd != args.results_dir and args.results_dir not in cwd.parents
        state.launches.append((cli.case, cwd))
        # Reusing the combined log here would let a previous OOM poison this run.
        with Path(log.name).open("rb") as stream:
            runner._check_benchmark_oom(stream)
        log.write(f"launch {len(state.launches)}\n")
        rows = [result(raw) for raw in cli.case]
        if len(state.launches) == 1:
            if state.invalid == "oom":
                log.write("[rank0]: torch.OutOfMemoryError: test\n")
                raise runner.BenchmarkOutOfMemory()
            if state.invalid == "timeout":
                raise subprocess.TimeoutExpired(argv, 1)
            if state.invalid == "missing":
                rows.pop()
            if state.invalid == "scope":
                rows[0]["ranks"][1]["timing_scope"] = "target_and_sampler"
            if state.invalid == "unstable":
                for rank in rows[0]["ranks"]:
                    rank["latency_us"]["samples_us"][0] = 400
        runner.write_json(cwd / cli.output_json, rows)

    monkeypatch.setattr(runner, "run_benchmark", launch)
    return state


def read(bench, filename):
    return json.loads((bench.args.results_dir / filename).read_text())


def test_merge_only_identical_arguments_and_split_evidence(bench):
    assert bench.runner.run_grouped(bench.args) == 0
    assert [cases for cases, _ in bench.launches] == [
        ["small=128", "medium=256", "small=1@64"],
        ["cached=16@48"],
    ]
    assert all(not cwd.exists() for _, cwd in bench.launches)
    assert {p.name for p in bench.args.results_dir.iterdir()} == {
        "commands.json",
        "forward.log",
        "summary.json",
        "measurement.json",
        "forward.json",
    }
    assert read(bench, "commands.json")["groups"][0]["presets"] == [
        "TP_prefill_only",
        "TP_decode_only",
    ]
    raw = read(bench, "forward.json")["presets"]
    assert raw["TP_decode_only"] == [result("small=1@64")]
    assert raw["TP_prefill_only"] == [result("small=128"), result("medium=256")]
    measurements = read(bench, "measurement.json")["presets"]
    assert set(measurements["TP_decode_only"]["metrics"]) == {"small"}
    assert (
        "small=1@64"
        not in measurements["TP_prefill_only"]["config"]["benchmark_args"][
            "TP_prefill_only"
        ]
    )
    summary = read(bench, "summary.json")
    assert summary["status"] == "captured"
    assert all(r["status"] == "captured" for r in summary["presets"].values())


@pytest.mark.parametrize("capture", [True, False])
def test_tep_group_has_its_own_baseline_and_public_verdict(bench, capture):
    bench.args.presets = "TEP_decode_only"
    bench.args.capture_baseline = capture
    bench.presets["TEP_decode_only"] = ["--case", "small=1@64"]
    if not capture:
        bench.baseline.mkdir(parents=True)
        bench.runner.write_json(
            bench.baseline / "example-tep-decode-only-light-perf.json",
            {"schema_version": 1, "metrics": {"small": {"median_us": 100}}},
        )
    assert bench.runner.run_grouped(bench.args) == 0
    report = read(bench, "summary.json")
    assert report["status"] == ("captured" if capture else "pass")
    expected = {"TEP_decode_only": ["small"]}
    assert (
        bench.runner._grouped_summary(bench.args.results_dir, report, expected, capture)
        == report
    )


def test_environment_changes_split_launches(bench):
    bench.overrides["TP_decode_only"] = {"server_env": {"VLLM_LOGGING_LEVEL": "INFO"}}
    assert bench.runner.run_grouped(bench.args) == 0
    assert len(bench.launches) == 3


@pytest.mark.parametrize(
    "invalid", ["duplicate", "mixed", "topology", "empty", "filter"]
)
def test_bad_group_rejected_before_launch(bench, invalid):
    if invalid == "duplicate":
        bench.args.presets += ",TP_cached"
    if invalid == "mixed":
        bench.args.presets += ",DEP_verify"
    if invalid == "topology":
        bench.overrides["TP_cached"] = {"dp_size": 2}
    if invalid == "empty":
        bench.presets["TP_cached"] = []
    if invalid == "filter":
        bench.args.capture_cases = "small"
    with pytest.raises(ValueError):
        bench.runner.run_grouped(bench.args)
    assert not bench.launches


@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("oom", "oom"),
        ("timeout", "timeout"),
        ("missing", "failed"),
        ("scope", "failed"),
        ("unstable", "unstable"),
    ],
)
def test_failure_preserves_other_launch(bench, invalid, reason):
    bench.invalid = invalid
    assert bench.runner.run_grouped(bench.args) == 1
    summary = read(bench, "summary.json")
    assert summary["status"] == "fail"
    assert summary["failure_reason"] == "light_perf_measurement_" + reason
    assert summary["presets"]["TP_cached"]["status"] == "captured"
    log = (bench.args.results_dir / "forward.log").read_text()
    assert "launch 1" in log and "launch 2" in log
    assert all(not cwd.exists() for _, cwd in bench.launches)


@pytest.mark.parametrize("mode", ["missing", "wrong", "regression", "ok"])
def test_independent_baseline_gates(bench, mode):
    bench.args.capture_baseline = False
    bench.baseline.mkdir(parents=True)
    for suffix, cases in {
        "prefill-only": ["small", "medium"],
        "decode-only": ["small"],
        "cached": ["cached"],
    }.items():
        median = 100.25
        if suffix == "decode-only":
            if mode == "missing":
                continue
            if mode == "wrong":
                cases = ["other"]
            if mode == "regression":
                median = 90
        bench.runner.write_json(
            bench.baseline / f"example-tp-{suffix}-light-perf.json",
            {
                "schema_version": 1,
                "metrics": {case: {"median_us": median} for case in cases},
            },
        )
    assert bench.runner.run_grouped(bench.args) == int(mode != "ok")
    summary = read(bench, "summary.json")
    assert summary["presets"]["TP_prefill_only"]["status"] == "pass"
    assert summary["presets"]["TP_cached"]["status"] == "pass"
    assert (
        summary["failure_reason"]
        == {
            "missing": "light_perf_config_mismatch",
            "wrong": "light_perf_config_mismatch",
            "regression": "light_perf_regression",
            "ok": "not_applicable",
        }[mode]
    )


@pytest.mark.parametrize(
    "prefill_reason", ["light_perf_measurement_unstable", "light_perf_config_mismatch"]
)
def test_group_regression_takes_precedence(bench, prefill_reason):
    bench.args.capture_baseline = False
    bench.args.presets = "TP_prefill_only,TP_decode_only"
    bench.baseline.mkdir(parents=True)
    if prefill_reason == "light_perf_measurement_unstable":
        bench.invalid = "unstable"
        bench.runner.write_json(
            bench.baseline / "example-tp-prefill-only-light-perf.json",
            {
                "schema_version": 1,
                "metrics": {k: {"median_us": 100} for k in ("small", "medium")},
            },
        )
    bench.runner.write_json(
        bench.baseline / "example-tp-decode-only-light-perf.json",
        {"schema_version": 1, "metrics": {"small": {"median_us": 90}}},
    )

    assert bench.runner.run_grouped(bench.args) == 1
    report = read(bench, "summary.json")
    assert report["presets"]["TP_prefill_only"]["failure_reason"] == prefill_reason
    assert (
        report["presets"]["TP_decode_only"]["failure_reason"] == "light_perf_regression"
    )
    assert report["failure_reason"] == "light_perf_regression"

    # Publication must independently rebuild the same verdict in either order.
    expected = {"TP_prefill_only": ["small", "medium"], "TP_decode_only": ["small"]}
    for cases in (expected, dict(reversed(expected.items()))):
        assert (
            bench.runner._grouped_summary(
                bench.args.results_dir, report, cases, capture=False
            )
            == report
        )
    with pytest.raises(ValueError, match="Inconsistent light perf group verdict"):
        bench.runner._grouped_summary(
            bench.args.results_dir,
            {**report, "failure_reason": prefill_reason},
            expected,
            capture=False,
        )
