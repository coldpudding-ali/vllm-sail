# SPDX-License-Identifier: Apache-2.0
"""Run and report recipe-backed lightweight performance regression tests."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tests/e2e/perf"))
ITERS = 20
SAMPLES = 5
BENCHMARK_TIMEOUT_S = 45 * 60
VLLM_CLI_MODULE = "vllm.entrypoints.cli.main"
REGRESSION_LIMIT = Decimal("1.05")
MAX_CV = 0.35
CASE_NAME = re.compile(r"[a-z0-9_]{1,64}")
RANK_OOM = re.compile(rb"^\[rank([0-9]+)\]: torch(?:\.cuda)?\.OutOfMemoryError:")
PERF_BOARDS = {
    "zhenwu_m890": ("ZW-M890P", "890p"),
    "zhenwu_810e": ("PPU-ZW810E", "810e"),
}
# A regression requires case evidence. The other failures can have no timings.
EMPTY_CASE_FAILURES = (
    "light_perf_measurement_oom",
    "light_perf_measurement_timeout",
    "light_perf_measurement_failed",
    "light_perf_config_mismatch",
    "light_perf_measurement_unstable",
)
GROUP_FAILURE_PRIORITY = ("light_perf_regression", *EMPTY_CASE_FAILURES)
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
                f"Light perf rank {rank} ran out of device memory (see {Path(log.name).name})"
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


def read_measurements(path, expected, rank_count, **options):
    return _validate_measurements(
        json.loads(path.read_text()), expected, rank_count, **options
    )


def _validate_measurements(
    data,
    expected,
    rank_count,
    *,
    routing="zipf",
    sample_count=ITERS * SAMPLES,
    expected_tokens=None,
):
    from _baseline_store import compute_cv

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
            if expected_tokens is not None and (
                rank.get("timing_scope") != "target_only"
                or type(rank.get("num_tokens")) is not int
                or rank.get("num_tokens") != expected_tokens[name]
                or latency["samples_us"] != ranks[0]["latency_us"]["samples_us"]
            ):
                raise ValueError(
                    f"Unexpected timing scope, tokens or rank samples for {name}"
                )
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


def _channelwise_fp8(group):
    weights = group.get("weights") or {}
    inputs = group.get("input_activations") or {}
    return (
        weights.get("type") == inputs.get("type") == "float"
        and weights.get("num_bits") == inputs.get("num_bits") == 8
        and weights.get("strategy") == "channel"
        and inputs.get("strategy") == "token"
        and inputs.get("dynamic") is True
    )


def verify_checkpoint_precision(resolved, checkpoint):
    """Check the mounted export and return its bounded prefix replay window."""
    if resolved["model_id"] == "zai-org/GLM-5.3-Flash":
        config = json.loads((checkpoint / "config.json").read_text())
        text = config.get("text_config") or {}
        quant = (
            config.get("quantization_config") or text.get("quantization_config") or {}
        )
        if (
            resolved["precision"] != "mxfp4"
            or config.get("model_type") != "glm5_next"
            or quant.get("quant_method") != "mxfp4"
            or not quant.get("fp8_channelwise_layers")
            or text.get("index_kpool") != 4
            or text.get("index_topk") != 2048
            or (text.get("layer_types") or []).count("linear_attention") != 34
            or (text.get("layer_types") or []).count("deepseek_sparse_attention") != 11
        ):
            raise ValueError(
                "Expected a GLM-5.3-Flash MXFP4-FP8 checkpoint with KDA and K-pool"
            )
        return 0
    if resolved["model_id"] == "MiniMaxAI/MiniMax-M3.1-Flash":
        config = json.loads((checkpoint / "config.json").read_text())
        text = config.get("text_config") or {}
        sparse = text.get("sparse_attention_config") or {}
        quant = (
            config.get("quantization_config") or text.get("quantization_config") or {}
        )
        groups = quant.get("config_groups") or {}
        if (
            resolved["precision"] != "fp8"
            or config.get("model_type") != "minimax_m3_vl"
            or text.get("num_hidden_layers") != 60
            or sparse.get("sparse_block_size") != 128
            or sparse.get("sparse_topk_blocks") != 16
            or quant.get("quant_method") != "compressed-tensors"
            or not any(_channelwise_fp8(group) for group in groups.values())
        ):
            raise ValueError(
                "Expected a MiniMax-M3.1-Flash channelwise FP8 checkpoint with MSA"
            )
        return 0
    if resolved["model_id"] != "deepseek-ai/DeepSeek-V4.1-Flash":
        return 0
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
    return config.get("sliding_window", text_config.get("sliding_window"))


def scheduled_tokens(case, replay_window):
    """Match bench forward's prefix replay accounting, per DP rank."""
    total = 0
    for req in case.requests:
        total += req.query_len
        if req.prefix_hit:
            if type(replay_window) is not int or replay_window < 0:
                raise ValueError("Expected a checkpoint SWA window for prefix hits")
            total += min(req.prefix_len, replay_window)
    return total


def _resolve_benchmark(args, **kwargs):
    from ppu_recipe import resolve_recipe

    resolved = resolve_recipe(
        args.recipe,
        policy_path=args.policy,
        tier="light_perf",
        preset=getattr(args, "preset", None),
        **kwargs,
    )
    cases = getattr(args, "capture_cases", None)
    if cases is None:
        return resolved
    if not args.capture_baseline:
        raise ValueError("--capture-cases requires --capture-baseline")
    from ppu_e2e_select import select_capture_cases

    return select_capture_cases(resolved, cases.split(","))


def resolve_benchmark_checkpoint(args, resolved):
    from huggingface_hub import snapshot_download

    if args.assets_map is not None:
        benchmark = _resolve_benchmark(args, assets_map_path=args.assets_map)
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
    benchmark = _resolve_benchmark(args, model_dir=checkpoint)
    return benchmark, checkpoint, info


@dataclass
class _Benchmark:
    key: str
    resolved: dict
    argv: list
    server_env: dict
    result_path: Path
    baseline_path: Path
    measurement: dict
    expected: dict
    options: dict
    legacy_groups: bool

    def launch_command(self):
        if self.legacy_groups:
            return self.argv
        return [
            *_torchrun_prefix(self.resolved["ppu_count"]),
            "--no-python",
            *self.argv,
        ]


def _prepare_benchmark(args):
    import torch
    from ppu_recipe import (
        LIGHT_PERF_PRESETS,
        _build_vllm_forward_parser,
        _load_yaml,
    )
    from vllm.benchmarks.forward.shapes import parse_case
    from vllm.platforms import current_platform

    output = args.results_dir
    output.mkdir(parents=True, exist_ok=True)
    policy = _load_yaml(args.policy)
    resolved = _resolve_benchmark(args)
    groups = policy["tiers"]["light_perf"].get("groups")
    if not current_platform.is_ppu():
        raise ValueError("Lightweight performance regression requires a PPU platform")
    devices = [
        torch.cuda.get_device_name(rank) for rank in range(torch.cuda.device_count())
    ]
    chip = baseline_chip(resolved, devices)
    preset = resolved["preset"]
    scenario = preset in LIGHT_PERF_PRESETS
    key = preset if scenario else "prefill"
    suffix = "-" + preset.lower().replace("_", "-") if scenario else ""
    baseline_name = f"{args.policy.stem}{suffix}-light-perf.json"
    baseline_path = ROOT / "tests/e2e/perf/baselines" / chip / baseline_name
    benchmark, checkpoint, checkpoint_info = resolve_benchmark_checkpoint(
        args, resolved
    )
    if getattr(args, "presets", None) and not checkpoint.is_absolute():
        raise ValueError("Grouped light perf requires an absolute checkpoint path")
    replay_window = verify_checkpoint_precision(resolved, checkpoint)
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
        argv = benchmark["argv"]
        cases = forward_args.case
        routing = forward_args.routing
        sample_count = forward_args.iters * forward_args.samples
        result_path = output / forward_args.output_json
        command_config = {"benchmark_args": {key: resolved["argv"][1:]}}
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
    expected = {}
    tokens = {}
    for raw in cases:
        case = parse_case(raw)
        expected[case.name] = [asdict(req) for req in case.requests]
        if scenario:
            tokens[case.name] = scheduled_tokens(case, replay_window)
            if tokens[case.name] > int(forward_args.max_num_batched_tokens):
                raise ValueError(f"{case.name} exceeds the token budget with replay")
    if not expected or len(expected) != len(cases):
        raise ValueError("Expected nonempty, unique light perf cases")
    options = {"routing": routing, "sample_count": sample_count}
    if scenario:
        options["expected_tokens"] = tokens
    return _Benchmark(
        key=key,
        resolved=resolved,
        argv=argv,
        server_env=benchmark["server_env"],
        result_path=result_path,
        baseline_path=baseline_path,
        measurement=current,
        expected=expected,
        options=options,
        legacy_groups=groups is not None,
    )


def _launch(argv, server_env, log_path, cwd):
    env = {**os.environ, **server_env}
    try:
        with log_path.open("w") as log:
            run_benchmark(argv, env, log, cwd=cwd)
    except BenchmarkOutOfMemory as error:
        print(error, file=sys.stderr)
        return "light_perf_measurement_oom"
    except subprocess.TimeoutExpired:
        print(
            f"Light perf benchmark exceeded {BENCHMARK_TIMEOUT_S} seconds",
            file=sys.stderr,
        )
        return "light_perf_measurement_timeout"
    return None


def _failure(reason):
    return {"status": "fail", "failure_reason": reason, "cases": []}


def run(args):
    from ppu_recipe import redact_and_verify_public_payload

    output = args.results_dir
    plan = _prepare_benchmark(args)
    baseline = None
    if not args.capture_baseline:
        baseline = json.loads(plan.baseline_path.read_text())
    current = plan.measurement
    argv = plan.launch_command()
    write_json(
        output / "commands.json",
        {"argv": {plan.key: argv}, "env": plan.server_env},
    )
    failure = _launch(
        argv,
        plan.server_env,
        plan.result_path.with_suffix(".log"),
        None if plan.legacy_groups else output,
    )
    if failure is not None:
        write_json(output / "summary.json", _failure(failure))
        return 1
    current["metrics"] = read_measurements(
        plan.result_path,
        plan.expected,
        plan.resolved["ppu_count"],
        **plan.options,
    )
    redact_and_verify_public_payload(current)
    write_json(output / "measurement.json", current)

    if not args.capture_baseline:
        summary = assess(current, baseline)
    elif getattr(args, "capture_cases", None) is not None:
        # K8s transports fixed, allowlisted paths only. Local capture below
        # additionally writes a file ready to promote into baselines/.
        summary = capture_summary(current["metrics"], args.capture_cases)
    else:
        if any(metric["cv"] > MAX_CV for metric in current["metrics"].values()):
            raise ValueError("Cannot capture unstable light perf measurements")
        captured = current
        if not plan.legacy_groups:
            captured = {
                "schema_version": current["schema_version"],
                "metrics": {
                    name: {"median_us": metric["median_us"]}
                    for name, metric in current["metrics"].items()
                },
            }
        write_json(output / plan.baseline_path.name, captured)
        summary = {"status": "pass", "failure_reason": "not_applicable", "cases": []}
    write_json(output / "summary.json", summary)
    return 0 if summary["status"] in {"pass", "captured"} else 1


def _group_commands(plans):
    """Only --case may vary within one bench forward process."""
    from ppu_recipe import _parse_flag_entries, _render_entries

    groups = {}
    first = next(iter(plans.values())).resolved
    for name, plan in plans.items():
        if any(
            plan.resolved[field] != first[field]
            for field in (
                "model_id",
                "hf_model_id",
                "variant",
                "precision",
                "hardware",
                "topology",
                "ppu_count",
                "dp_size",
                "dp_size_local",
            )
        ):
            raise ValueError("Grouped light perf requires one model and topology")
        entries = _parse_flag_entries(plan.argv[3:])
        fixed = plan.argv[:3] + _render_entries(
            [e for e in entries if e[0] != "--case"]
        )
        key = (tuple(fixed), tuple(sorted(plan.server_env.items())))
        if key not in groups:
            groups[key] = {
                "presets": [],
                "argv": [*_torchrun_prefix(first["ppu_count"]), "--no-python", *fixed],
                "env": plan.server_env,
            }
        groups[key]["presets"].append(name)
        groups[key]["argv"].extend(
            _render_entries([e for e in entries if e[0] == "--case"])
        )
    return list(groups.values())


def _run_group(command, plans, combined_log):
    """Keep each launch's output and OOM scan separate until the process exits."""
    names = command["presets"]
    with tempfile.TemporaryDirectory(prefix="light-perf-") as workdir:
        cwd = Path(workdir).resolve()
        log = cwd / "forward.log"
        combined_log.write(f"\n=== {', '.join(names)} ===\n".encode())
        try:
            failure = _launch(command["argv"], command["env"], log, cwd)
        finally:
            with log.open("rb") as stream:
                shutil.copyfileobj(stream, combined_log)
            combined_log.flush()
        if failure:
            return failure, {}
        rows = json.loads((cwd / "forward.json").read_text())
        # vLLM emits one result per --case in command order. Different
        # presets can legitimately use the same name for different shapes.
        expected = [case for name in names for case in plans[name].expected]
        if not isinstance(rows, list) or [row["case"] for row in rows] != expected:
            raise ValueError("Unexpected grouped benchmark cases or order")
        results = {}
        offset = 0
        for name in names:
            end = offset + len(plans[name].expected)
            results[name] = rows[offset:end]
            offset = end
        return None, results


def _group_verdict(presets, capture):
    """Keep regressions and launch failures ahead of noise regardless of policy order."""
    status = "captured" if capture else "pass"
    failures = {
        child["failure_reason"]
        for child in presets.values()
        if child["status"] != status
    }
    reason = min(failures, key=GROUP_FAILURE_PRIORITY.index, default="not_applicable")
    return {
        "status": "fail" if failures else status,
        "failure_reason": reason,
        "presets": presets,
    }


def run_grouped(args):
    """Launch compatible presets together, retaining independent verdicts."""
    from ppu_recipe import LIGHT_PERF_PRESETS, redact_and_verify_public_payload

    names = args.presets.split(",")
    if (
        args.preset is not None
        or args.capture_cases is not None
        or len(names) != len(set(names))
        or not set(names) <= LIGHT_PERF_PRESETS
        or len({name.split("_", 1)[0] for name in names}) != 1
    ):
        raise ValueError("Expected unique light perf presets with one parallel mode")
    plans = {}
    for name in names:
        plan = _prepare_benchmark(argparse.Namespace(**{**vars(args), "preset": name}))
        if (
            plan.legacy_groups
            or plan.resolved["preset"] != name
            or plan.result_path != args.results_dir / "forward.json"
            or plan.argv[:3] != ["vllm", "bench", "forward"]
        ):
            raise ValueError(f"Invalid grouped benchmark preset {name}")
        plans[name] = plan

    output = args.results_dir
    launches = _group_commands(plans)
    write_json(output / "commands.json", {"groups": launches})
    results, measurements, reports = {}, {}, {}
    invalid_data = (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
    )
    with (output / "forward.log").open("wb") as log:
        for command in launches:
            try:
                failure, rows = _run_group(command, plans, log)
            except (*invalid_data, subprocess.CalledProcessError) as error:
                log.write(f"Launch failed: {error}\n".encode())
                print(f"Light perf launch {command['presets']} failed", file=sys.stderr)
                failure = "light_perf_measurement_failed"
            if failure:
                for name in command["presets"]:
                    reports[name] = _failure(failure)
                continue
            for name, data in rows.items():
                plan = plans[name]
                reason = "light_perf_measurement_failed"
                try:
                    current = plan.measurement
                    current["metrics"] = _validate_measurements(
                        data, plan.expected, plan.resolved["ppu_count"], **plan.options
                    )
                    redact_and_verify_public_payload(current)
                    results[name] = data
                    measurements[name] = current
                    if args.capture_baseline:
                        reports[name] = capture_summary(
                            current["metrics"], ",".join(plan.expected)
                        )
                    else:
                        reason = "light_perf_config_mismatch"
                        reports[name] = assess(
                            current, json.loads(plan.baseline_path.read_text())
                        )
                except invalid_data as error:
                    log.write(f"Preset {name} failed: {error}\n".encode())
                    print(f"Light perf preset {name} failed", file=sys.stderr)
                    reports[name] = _failure(reason)

    summary = _group_verdict(
        {name: reports[name] for name in names}, args.capture_baseline
    )
    write_json(output / "forward.json", {"presets": results})
    write_json(output / "measurement.json", {"presets": measurements})
    write_json(output / "summary.json", summary)
    return int(summary["status"] == "fail")


def capture_summary(metrics, capture_cases):
    """Project validated metrics onto the exact cases selected for this job."""
    names = capture_cases.split(",")
    if (
        not isinstance(metrics, dict)
        or len(names) != len(metrics)
        or set(names) != metrics.keys()
        or not all(CASE_NAME.fullmatch(name) for name in names)
    ):
        raise ValueError("Unexpected light perf capture cases")
    rows = []
    for name in names:
        metric = metrics[name]
        cv = metric["cv"]
        if (
            not positive(metric["median_us"])
            or type(cv) not in (int, float)
            or not math.isfinite(cv)
            or cv < 0
        ):
            raise ValueError("Invalid light perf capture metric")
        rows.append({"case": name, "median_us": metric["median_us"]})
    # Validate every case before reporting noise, so bad data cannot be
    # mistaken for a valid but unstable measurement.
    if any(metric["cv"] > MAX_CV for metric in metrics.values()):
        return _failure("light_perf_measurement_unstable")
    return {"status": "captured", "failure_reason": "not_applicable", "cases": rows}


def _read_private_json(path, limit):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError("Expected bounded regular light perf result")
    return json.loads(path.read_text())


def _grouped_summary(private, report, expected, capture):
    """Rebuild public verdicts from bounded measurements and the trusted matrix."""
    measured = _read_private_json(private / "measurement.json", 24 * 1024 * 1024)[
        "presets"
    ]
    children = report["presets"]
    if (
        not isinstance(expected, dict)
        or not expected
        or children.keys() != expected.keys()
        or not measured.keys() <= expected.keys()
    ):
        raise ValueError("Unexpected light perf presets")
    summaries = {}
    for preset, names in expected.items():
        if (
            not re.fullmatch(
                r"(TP|TEP|DEP)_(prefill_only|decode_only|mixed|cached|chunked|verify)",
                preset,
            )
            or not isinstance(names, list)
            or not names
            or not all(CASE_NAME.fullmatch(name) for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Invalid preset or case list")
        child = children[preset]
        if not child["cases"] and child["failure_reason"] in EMPTY_CASE_FAILURES:
            # A failed launch or invalid baseline can have no usable timings.
            summary = _failure(child["failure_reason"])
        elif capture:
            summary = capture_summary(measured[preset]["metrics"], ",".join(names))
        else:
            metrics = measured[preset]["metrics"]
            if metrics.keys() != set(names) or any(
                not positive(m["median_us"])
                or type(m["cv"]) not in (int, float)
                or not math.isfinite(m["cv"])
                or m["cv"] < 0
                for m in metrics.values()
            ):
                raise ValueError("Unexpected light perf metrics")
            baseline = {
                row["case"]: {"median_us": row["baseline_us"]} for row in child["cases"]
            }
            summary = assess(
                {"metrics": {name: metrics[name] for name in names}},
                {"schema_version": 1, "metrics": baseline},
            )
            if "config_mismatch" in child:
                summary["config_mismatch"] = [
                    key
                    for key in BASELINE_CONFIG_FIELDS
                    if key in child["config_mismatch"]
                ]
        if summary != child:
            raise ValueError("Inconsistent light perf preset verdict")
        summaries[preset] = summary
    result = _group_verdict(summaries, capture)
    if result != report:
        raise ValueError("Inconsistent light perf group verdict")
    return result


def _single_summary(private, report, capture, reason):
    status = "fail"
    rows = []
    config_mismatch = []
    if report["status"] == "fail":
        failure = report["failure_reason"]
        if failure in {
            "light_perf_measurement_oom",
            "light_perf_measurement_timeout",
            "light_perf_measurement_unstable",
        }:
            # Failed captures have no publishable timings, and a failed
            # launch may not even produce measurement.json.
            if capture and report["cases"] == []:
                return _failure(failure)
            reason = failure
        elif failure in {"light_perf_config_mismatch", "light_perf_regression"}:
            # Older target refs can fail the config check before measuring.
            reason = failure
    reported_mismatch = report.get("config_mismatch")
    if isinstance(reported_mismatch, list):
        config_mismatch = [
            field for field in BASELINE_CONFIG_FIELDS if field in reported_mismatch
        ]
    cases = report["cases"]
    if not isinstance(cases, list):
        raise ValueError("Expected a list of light perf results")
    if capture or report["status"] == "captured":
        if not capture or report["status"] != "captured":
            raise ValueError("Mismatched light perf capture mode")
        measurement = _read_private_json(private / "measurement.json", 24 * 1024 * 1024)
        expected = capture_summary(
            measurement["metrics"], os.environ["PPU_LIGHT_PERF_CAPTURE_CASES"]
        )
        if (
            report == expected
            and os.environ["RECIPE_OUTCOME"] == "success"
            and os.environ["RETENTION_OUTCOME"] == "success"
        ):
            status = "captured"
            reason = "not_applicable"
            rows = expected["cases"]
        cases = []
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
    summary = {"status": status, "failure_reason": reason, "cases": rows}
    if config_mismatch:
        summary["config_mismatch"] = config_mismatch
    return summary


def _write_cases(stream, summary, capture):
    rows = summary["cases"]
    config_mismatch = summary.get("config_mismatch")
    if config_mismatch:
        stream.write(
            f"Baseline configuration differs in {', '.join(config_mismatch)}.\n\n"
        )
    if capture and rows:
        stream.write("| Case | Captured median (µs) |\n| --- | ---: |\n")
        for row in rows:
            stream.write(f"| {row['case']} | {row['median_us']} |\n")
    elif rows:
        stream.write(
            "| Case | Current (µs) | Baseline (µs) | Change | Result |\n"
            "| --- | ---: | ---: | ---: | --- |\n"
        )
        for row in rows:
            stream.write(
                f"| {row['case']} | {row['median_us']:.2f} | "
                f"{row['baseline_us']:.2f} | {row['delta']:+.2%} | {row['status']} |\n"
            )


def publish():
    # The runner host can have an older system Python than the runtime image.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ppu_recipe_diagnostics import failure_reason

    artifacts = Path(os.environ["PRIVATE_DIR"])
    private = artifacts / "results"
    public = Path(os.environ["PUBLIC_DIR"])
    reason = failure_reason(artifacts, "light_perf")
    capture = os.environ.get("PPU_LIGHT_PERF_CAPTURE_BASELINE") == "true"
    groups = os.environ.get("PPU_LIGHT_PERF_PRESET_CASES")
    try:
        if not stat.S_ISDIR(private.lstat().st_mode):
            raise ValueError("Expected regular result directory")
        report = _read_private_json(private / "summary.json", 64 * 1024)
        if groups:
            summary = _grouped_summary(private, report, json.loads(groups), capture)
            if summary["status"] != "fail" and (
                os.environ["RECIPE_OUTCOME"] != "success"
                or (capture and os.environ["RETENTION_OUTCOME"] != "success")
            ):
                summary = _failure(reason)
        else:
            summary = _single_summary(private, report, capture, reason)
    except (
        OSError,
        AttributeError,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
    ):
        summary = _failure(reason)
    if os.environ["RETENTION_OUTCOME"] == "failure":
        summary.update(status="fail", failure_reason="private_retention_failed")
    status, reason = summary["status"], summary["failure_reason"]
    write_json(public / "summary.json", summary)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        title = "Baseline Capture" if capture else "Regression"
        stream.write(
            f"### Lightweight Performance {title}\n\nResult: **{status}** ({reason})\n\n"
        )
        if not capture:
            stream.write(
                "A case fails when its median latency is more than 5% above baseline.\n\n"
            )
        if "presets" in summary:
            for name, child in summary["presets"].items():
                stream.write(
                    f"#### {name} — {child['status']} ({child['failure_reason']})\n\n"
                )
                _write_cases(stream, child, capture)
                stream.write("\n")
        else:
            _write_cases(stream, summary, capture)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.write(f"status={status}\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    run_parser = sub.add_parser("run")
    for name in ("recipe", "policy", "results-dir", "image-stack"):
        run_parser.add_argument(f"--{name}", type=Path, required=True)
    presets = run_parser.add_mutually_exclusive_group()
    presets.add_argument("--preset")
    presets.add_argument(
        "--presets", help="Comma-separated light perf presets for one topology"
    )
    run_parser.add_argument("--capture-baseline", action="store_true")
    run_parser.add_argument("--capture-cases", help="Comma-separated CI capture cases")
    checkpoints = run_parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--local-checkpoint", type=Path)
    checkpoints.add_argument("--assets-map", type=Path)
    sub.add_parser("publish")
    args = parser.parse_args()
    if args.action is None:
        parser.error("the following arguments are required: action")
    if args.action == "publish":
        return publish()
    return run_grouped(args) if args.presets is not None else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
