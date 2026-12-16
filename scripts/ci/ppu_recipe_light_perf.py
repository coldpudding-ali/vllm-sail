# SPDX-License-Identifier: Apache-2.0
"""Run and report recipe-backed lightweight performance regression tests."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tests/e2e/perf"))
ITERS = 20
SAMPLES = 5
BENCHMARK_TIMEOUT_S = 45 * 60
VLLM_CLI_MODULE = "vllm.entrypoints.cli.main"
REGRESSION_LIMIT = Decimal("1.05")
MAX_CV = 0.15
CASE_NAME = re.compile(r"[a-z0-9_]{1,64}")
RANK_OOM = re.compile(rb"^\[rank([0-9]+)\]: torch(?:\.cuda)?\.OutOfMemoryError:")
PERF_BOARDS = {
    "zhenwu_m890": ("ZW-M890P", "890p"),
    "zhenwu_810e": ("PPU-ZW810E", "810e"),
}
BASELINE_CONFIG_FIELDS = (
    "benchmark_args",
    "checkpoint_files_sha256",
    "devices",
    "groups",
    "recipe_config_digest",
    "sdk_sha256",
    "torch_sha256",
)


class BenchmarkOutOfMemory(RuntimeError):
    """A benchmark rank reported an uncaught device OOM."""


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot_provenance(checkpoint):
    cache_ref = checkpoint.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", cache_ref):
        raise ValueError("Invalid offline checkpoint snapshot reference")
    provenance = {"checkpoint_source": "hf_snapshot", "checkpoint_revision": None}
    if re.fullmatch(r"[0-9a-f]{40}", cache_ref):
        provenance["checkpoint_revision"] = cache_ref
    else:
        provenance["checkpoint_cache_ref"] = cache_ref
    return provenance


def _torchrun_prefix(count):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        # c10d advertises a bootstrap address to the local ranks.
        "--local-addr=127.0.0.1",
        # Give the elastic agent time to terminate its worker groups.
        "--shutdown-timeout=20",
        f"--nproc-per-node={count}",
    ]


def commands(
    resolved, groups, checkpoint, results_dir, *, routing="zipf", exclude_sampler=True
):
    """Build the launch command for policies that still use groups."""
    from ppu_recipe import _parse_flag_entries, _render_entries

    sampler_options = ["--exclude-sampler"] if exclude_sampler else []
    ignored = {"--enable-auto-tool-choice", "--tool-call-parser", "--reasoning-parser"}
    result = {}
    for name, group in groups.items():
        limits = {
            "--" + key.replace("_", "-"): str(value)
            for key, value in group.items()
            if key != "cases"
        }
        flags = _render_entries(
            [
                entry
                for entry in _parse_flag_entries(resolved["flags"])
                if entry[0] not in ignored and entry[0] not in limits
            ]
        )
        result[name] = [
            *_torchrun_prefix(resolved["ppu_count"]),
            "-m",
            VLLM_CLI_MODULE,
            "bench",
            "forward",
            "--model",
            str(checkpoint),
            *flags,
            *(f"{key}={value}" for key, value in limits.items()),
            "--seed",
            "0",
            "--kv-len-jitter",
            "0",
            "--routing",
            routing,
            *sampler_options,
            "--iters",
            str(ITERS),
            "--samples",
            str(SAMPLES),
        ]
        for case in group["cases"]:
            result[name].extend(("--case", case))
        result[name].extend(("--output-json", str(results_dir / f"{name}.json")))
    return result


def benchmark_args(argv, model_id):
    args = argv[argv.index(VLLM_CLI_MODULE) + 1 : -2]
    args[args.index("--model") + 1] = model_id
    # Earlier vLLM builds excluded sampling by default when recording the baseline.
    return [arg for arg in args if arg != "--exclude-sampler"]


def _check_benchmark_oom(log):
    remaining = os.fstat(log.fileno()).st_size - log.tell()
    while remaining > 0:
        line = log.readline(remaining)
        if not line.endswith(b"\n"):
            # A rank can write a traceback line in several pieces.
            log.seek(-len(line), os.SEEK_CUR)
            return
        if match := RANK_OOM.match(line):
            rank = match[1].decode("ascii")
            raise BenchmarkOutOfMemory(
                f"Light perf rank {rank} ran out of device memory (see prefill.log)"
            )
        remaining -= len(line)


def _wait_for_benchmark(process, log_path):
    deadline = time.monotonic() + BENCHMARK_TIMEOUT_S
    with log_path.open("rb") as log:
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                returncode = process.wait(timeout=min(1.0, remaining))
            except subprocess.TimeoutExpired:
                returncode = None
            # A rank can report a fatal OOM and hang during distributed teardown.
            _check_benchmark_oom(log)
            if returncode is not None:
                return returncode
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(process.args, BENCHMARK_TIMEOUT_S)


def run_benchmark(argv, env, log, *, cwd=None):
    from ppu_recipe_runner import _stop_server as stop_process_group

    from scripts.eval.ppu_model_sanity import defer_termination_signals

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        process = None
        returncode = None
        try:
            with defer_termination_signals() as launch_signals:
                process = subprocess.Popen(
                    argv,
                    env=env,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if launch_signals:
                raise SystemExit(128 + launch_signals[-1])
            returncode = _wait_for_benchmark(process, Path(log.name))
        finally:
            if process is not None and returncode != 0:
                with defer_termination_signals():
                    stop_process_group(process)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    if returncode:
        raise subprocess.CalledProcessError(returncode, argv)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_measurements(
    path, expected, rank_count, *, routing="zipf", sample_count=ITERS * SAMPLES
):
    from _baseline_store import compute_cv

    data = json.loads(path.read_text())
    if not isinstance(data, list) or len(data) != len(expected):
        raise ValueError("Expected one benchmark result per case")
    metrics = {}
    for row in data:
        name = row["case"]
        if name in metrics or name not in expected or row["requests"] != expected[name]:
            raise ValueError("Unexpected benchmark case or request shape")
        ranks = row["ranks"]
        median = row["median_us"]
        if not positive(median) or len(ranks) != rank_count:
            raise ValueError("Invalid benchmark median or rank count")
        for rank in ranks:
            latency = rank["latency_us"]
            if (
                rank["finite"] is not True
                or rank["routing"] != routing
                or latency["timer"] != "graph_events_rank_max"
                or latency["median"] != median
                or latency["count"] != sample_count
                or len(latency["samples_us"]) != sample_count
                or not all(positive(sample) for sample in latency["samples_us"])
            ):
                raise ValueError("Invalid benchmark rank evidence")
        metrics[name] = {
            "median_us": median,
            "cv": compute_cv(ranks[0]["latency_us"]["samples_us"]),
        }
    return metrics


def assess(current, baseline):
    if baseline["schema_version"] != 1:
        raise ValueError("Unsupported light perf baseline schema")
    current_metrics, baseline_metrics = current["metrics"], baseline["metrics"]
    if current_metrics.keys() != baseline_metrics.keys():
        raise ValueError("Baseline must contain exactly the measured cases")
    rows = []
    for name, metric in current_metrics.items():
        reference = baseline_metrics[name]
        baseline_us, cv = reference["median_us"], reference.get("cv", 0)
        median_us = metric["median_us"]
        if (
            not positive(baseline_us)
            or type(cv) not in (int, float)
            or not 0 <= cv <= MAX_CV
        ):
            raise ValueError("Invalid light perf baseline metric")
        if Decimal(str(median_us)) > Decimal(str(baseline_us)) * REGRESSION_LIMIT:
            status = "FAIL"
        elif metric["cv"] > MAX_CV:
            status = "UNSTABLE"
        else:
            status = "PASS"
        rows.append(
            {
                "case": name,
                "status": status,
                "median_us": median_us,
                "baseline_us": baseline_us,
                "delta": (median_us - baseline_us) / baseline_us,
            }
        )
    failed = {row["status"] for row in rows}
    reason = (
        "light_perf_regression"
        if "FAIL" in failed
        else "light_perf_measurement_unstable"
        if "UNSTABLE" in failed
        else "not_applicable"
    )
    summary = {
        "status": "pass" if reason == "not_applicable" else "fail",
        "failure_reason": reason,
        "cases": rows,
    }
    baseline_config = baseline.get("config")
    if isinstance(baseline_config, dict):
        current_config = current.get("config")
        if not isinstance(current_config, dict):
            current_config = {}
        config_mismatch = [
            field
            for field in BASELINE_CONFIG_FIELDS
            if baseline_config.get(field) != current_config.get(field)
        ]
        if config_mismatch:
            summary["config_mismatch"] = config_mismatch
    return summary


def baseline_chip(resolved, devices):
    device_name, chip = PERF_BOARDS[resolved["hardware"]]
    count = resolved["ppu_count"]
    if devices != [device_name] * count:
        raise ValueError(
            f"Light perf requires {count} {device_name} devices, got {devices}"
        )
    return chip


def verify_checkpoint_precision(resolved, checkpoint):
    if resolved["model_id"] != "deepseek-ai/DeepSeek-V4.1-Flash":
        return
    from vllm_sail.models.deepseek_v41.config import is_w8a8_int8_export

    config = json.loads((checkpoint / "config.json").read_text())
    # DeepseekV41Config flattens text_config before applying top-level fields.
    text_config = config.get("text_config") or {}
    quant = (
        config.get("quantization_config", text_config.get("quantization_config")) or {}
    )
    method = quant.get("quant_method")
    precision = resolved["precision"]
    matches = (precision == "mxfp4" and method == "mxfp4") or (
        precision == "w8a8_int8"
        and method == "compressed-tensors"
        and is_w8a8_int8_export(quant)
    )
    if (
        config.get("model_type") not in {"deepseek_v41", "deepseek_v41_text"}
        or not matches
    ):
        raise ValueError(
            f"Expected a DeepSeek V4.1 {precision} checkpoint for {resolved['hardware']}"
        )


def resolve_benchmark_checkpoint(args, resolved):
    from huggingface_hub import snapshot_download
    from ppu_recipe import resolve_recipe

    if args.assets_map is not None:
        benchmark = resolve_recipe(
            args.recipe,
            policy_path=args.policy,
            tier="light_perf",
            assets_map_path=args.assets_map,
        )
        checkpoint = Path(benchmark["resolved_model"])
        if not checkpoint.is_absolute():
            raise ValueError(
                "Missing mounted checkpoint for the selected light perf variant"
            )
        return (
            benchmark,
            checkpoint,
            {"checkpoint_source": "mounted_checkpoint", "checkpoint_revision": None},
        )

    if args.local_checkpoint is None:
        checkpoint = Path(
            snapshot_download(resolved["hf_model_id"], local_files_only=True)
        )
        info = snapshot_provenance(checkpoint)
    else:
        if not args.capture_baseline or not args.local_checkpoint.is_absolute():
            raise ValueError("Local checkpoint paths require explicit baseline capture")
        checkpoint = args.local_checkpoint
        info = {"checkpoint_source": "local_export", "checkpoint_revision": None}
    benchmark = resolve_recipe(
        args.recipe, policy_path=args.policy, tier="light_perf", model_dir=checkpoint
    )
    return benchmark, checkpoint, info


def run(args):
    from dataclasses import asdict

    import torch
    from ppu_recipe import (
        _build_vllm_forward_parser,
        _load_yaml,
        redact_and_verify_public_payload,
        resolve_recipe,
    )
    from vllm.benchmarks.forward.shapes import parse_case
    from vllm.platforms import current_platform

    output = args.results_dir
    output.mkdir(parents=True, exist_ok=True)
    policy = _load_yaml(args.policy)
    resolved = resolve_recipe(args.recipe, policy_path=args.policy, tier="light_perf")
    groups = policy["tiers"]["light_perf"].get("groups")
    count = resolved["ppu_count"]
    if not current_platform.is_ppu():
        raise ValueError("Lightweight performance regression requires a PPU platform")
    devices = [
        torch.cuda.get_device_name(rank) for rank in range(torch.cuda.device_count())
    ]
    chip = baseline_chip(resolved, devices)
    baseline_name = f"{args.policy.stem}-light-perf.json"
    baseline = None
    if not args.capture_baseline:
        path = ROOT / "tests/e2e/perf/baselines" / chip / baseline_name
        baseline = json.loads(path.read_text())
    benchmark, checkpoint, checkpoint_info = resolve_benchmark_checkpoint(
        args, resolved
    )
    verify_checkpoint_precision(resolved, checkpoint)
    # The mounted export and the CI cache can use different directory layouts.
    checkpoint_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    )
    checkpoint_hashes = {
        name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        for name in checkpoint_files
    }
    provenance = json.loads((output.parent / "provenance.json").read_text())
    stack = json.loads(args.image_stack.read_text())
    forward_parser = _build_vllm_forward_parser(load_plugins=groups is None)
    if groups is None:
        forward_args = forward_parser.parse_args(benchmark["argv"][3:])
        argv = [*_torchrun_prefix(count), "--no-python", *benchmark["argv"]]
        cases = forward_args.case
        routing = forward_args.routing
        sample_count = forward_args.iters * forward_args.samples
        result_path = output / forward_args.output_json
        cwd = output
        command_config = {"benchmark_args": {"prefill": resolved["argv"][1:]}}
    else:
        options = forward_parser._option_string_actions
        # Legacy groups support wheels that predate Zipf routing and timed sampling.
        routing = "zipf" if "zipf" in options["--routing"].choices else "balanced"
        argv = commands(
            benchmark,
            groups,
            checkpoint,
            output,
            routing=routing,
            exclude_sampler="--exclude-sampler" in options,
        )["prefill"]
        cases = groups["prefill"]["cases"]
        sample_count = ITERS * SAMPLES
        result_path = output / "prefill.json"
        cwd = None
        command_config = {
            "groups": groups,
            "benchmark_args": {
                "prefill": benchmark_args(argv, resolved["hf_model_id"])
            },
        }
    current = {
        "schema_version": 1,
        "config": {
            "recipe_config_digest": resolved["config_digest"],
            "hardware": resolved["hardware"],
            "variant": resolved["variant"],
            "precision": resolved["precision"],
            "checkpoint_files_sha256": checkpoint_hashes,
            "devices": devices,
            "sdk_sha256": stack["sdk_sha256"],
            "torch_sha256": stack["torch_sha256"],
            **command_config,
        },
        "provenance": {
            "commits": provenance["commits"],
            **checkpoint_info,
            "runtime_image_digest": provenance.get("runtime_image_digest"),
            "runtime_image_id": provenance.get("runtime_image_id"),
        },
        "metrics": {},
    }
    write_json(
        output / "commands.json",
        {"argv": {"prefill": argv}, "env": benchmark["server_env"]},
    )
    env = {**os.environ, **benchmark["server_env"]}
    expected = {}
    for raw in cases:
        case = parse_case(raw)
        expected[case.name] = [asdict(req) for req in case.requests]
    try:
        with (output / "prefill.log").open("w") as log:
            run_benchmark(argv, env, log, cwd=cwd)
    except BenchmarkOutOfMemory as error:
        print(error, file=sys.stderr)
        failure = "light_perf_measurement_oom"
    except subprocess.TimeoutExpired:
        print(
            f"Light perf benchmark exceeded {BENCHMARK_TIMEOUT_S} seconds",
            file=sys.stderr,
        )
        failure = "light_perf_measurement_timeout"
    else:
        failure = None
    if failure is not None:
        write_json(
            output / "summary.json",
            {
                "status": "fail",
                "failure_reason": failure,
                "cases": [],
            },
        )
        return 1
    current["metrics"] = read_measurements(
        result_path, expected, count, routing=routing, sample_count=sample_count
    )
    redact_and_verify_public_payload(current)
    write_json(output / "measurement.json", current)

    if baseline is not None:
        summary = assess(current, baseline)
    else:
        if any(metric["cv"] > MAX_CV for metric in current["metrics"].values()):
            raise ValueError("Cannot capture unstable light perf measurements")
        captured = current
        if groups is None:
            captured = {
                "schema_version": current["schema_version"],
                "metrics": {
                    name: {"median_us": metric["median_us"]}
                    for name, metric in current["metrics"].items()
                },
            }
        write_json(output / baseline_name, captured)
        summary = {"status": "pass", "failure_reason": "not_applicable", "cases": []}
    write_json(output / "summary.json", summary)
    return 0 if summary["status"] == "pass" else 1


def publish():
    # The runner host can have an older system Python than the runtime image.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ppu_recipe_diagnostics import failure_reason

    artifacts = Path(os.environ["PRIVATE_DIR"])
    private = artifacts / "results"
    public = Path(os.environ["PUBLIC_DIR"])
    status = "fail"
    reason = failure_reason(artifacts, "light_perf")
    rows = []
    config_mismatch = []
    try:
        path = private / "summary.json"
        if not stat.S_ISDIR(private.lstat().st_mode):
            raise ValueError("Expected regular result directory")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024:
            raise ValueError("Expected bounded regular summary")
        report = json.loads(path.read_text())
        if report["status"] == "fail" and report["failure_reason"] in {
            # Older target refs can fail this check before measuring.
            "light_perf_config_mismatch",
            "light_perf_regression",
            "light_perf_measurement_oom",
            "light_perf_measurement_timeout",
            "light_perf_measurement_unstable",
        }:
            reason = report["failure_reason"]
        reported_mismatch = report.get("config_mismatch")
        if isinstance(reported_mismatch, list):
            config_mismatch = [
                field for field in BASELINE_CONFIG_FIELDS if field in reported_mismatch
            ]
        cases = report["cases"]
        if not isinstance(cases, list):
            raise ValueError("Expected a list of light perf results")
        for row in cases:
            if (
                CASE_NAME.fullmatch(row["case"])
                and row["status"] in {"PASS", "FAIL", "UNSTABLE"}
                and positive(row["median_us"])
                and positive(row["baseline_us"])
                and type(row["delta"]) in (int, float)
                and math.isfinite(row["delta"])
            ):
                rows.append(
                    {
                        key: row[key]
                        for key in (
                            "case",
                            "status",
                            "median_us",
                            "baseline_us",
                            "delta",
                        )
                    }
                )
        if (
            os.environ["RECIPE_OUTCOME"] == "success"
            and report["status"] == "pass"
            and report["failure_reason"] == "not_applicable"
            and rows
            and len(cases) == len(rows)
            and all(row["status"] == "PASS" for row in rows)
        ):
            status = "pass"
            reason = "not_applicable"
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    if os.environ["RETENTION_OUTCOME"] == "failure":
        status = "fail"
        reason = "private_retention_failed"
    summary = {"status": status, "failure_reason": reason, "cases": rows}
    if config_mismatch:
        summary["config_mismatch"] = config_mismatch
    write_json(public / "summary.json", summary)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        stream.write(
            f"### Lightweight Performance Regression\n\nResult: **{status}** ({reason})\n\n"
            "A case fails when its median latency is more than 5% above baseline.\n\n"
        )
        if config_mismatch:
            stream.write(
                f"Baseline configuration differs in {', '.join(config_mismatch)}.\n\n"
            )
        if rows:
            stream.write(
                "| Case | Current (µs) | Baseline (µs) | Change | Result |\n"
                "| --- | ---: | ---: | ---: | --- |\n"
            )
            for row in rows:
                stream.write(
                    f"| {row['case']} | {row['median_us']:.2f} | "
                    f"{row['baseline_us']:.2f} | {row['delta']:+.2%} | {row['status']} |\n"
                )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.write(f"status={status}\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    run_parser = sub.add_parser("run")
    for name in ("recipe", "policy", "results-dir", "image-stack"):
        run_parser.add_argument(f"--{name}", type=Path, required=True)
    run_parser.add_argument("--capture-baseline", action="store_true")
    checkpoints = run_parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--local-checkpoint", type=Path)
    checkpoints.add_argument("--assets-map", type=Path)
    sub.add_parser("publish")
    args = parser.parse_args()
    if args.action is None:
        parser.error("the following arguments are required: action")
    return run(args) if args.action == "run" else publish()


if __name__ == "__main__":
    raise SystemExit(main())
