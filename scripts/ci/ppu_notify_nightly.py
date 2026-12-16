# SPDX-License-Identifier: Apache-2.0
"""Join vLLM SAIL Nightly job conclusions to their checked public summaries."""

import json
import os
from functools import partial

from ppu_notify_summary import MODEL, json_file, model_result, public_context, run_jobs

STARTUP = (
    "server_startup_failed",
    "server_readiness_timeout",
    "chat_probe_failed",
    "stream_probe_failed",
    "stream_http_error",
    "stream_transport_error",
    "stream_response_too_large",
    "stream_timeout",
    "invalid_stream_chunk",
    "truncated_stream",
    "missing_done",
    "empty_stream_content",
)
ACCURACY = (
    "gsm8k_eval_failed",
    "gsm8k_gate_failed",
    "completeness_failed",
    "golden_identity_mismatch",
    "golden_config_mismatch",
)
SETUP = (
    "light_perf_config_mismatch",
    "runtime_setup_failed",
    "wheel_verification_failed",
    "recipe_validation_failed",
    "runtime_dependencies_failed",
    "platform_check_failed",
)
LIGHT_PERF = (
    "light_perf_measurement_failed",
    "light_perf_measurement_oom",
    "light_perf_measurement_timeout",
    "light_perf_measurement_unstable",
    "light_perf_regression",
)


def runtime_failure_phase(reason):
    if reason in SETUP:
        return "runtime_setup"
    if reason == "model_cache_check_failed":
        return "model_cache_check"
    if reason == "private_retention_failed":
        return "private_retention"
    return "unknown"


def evidence(root, model, run_id, attempt):
    report = json_file(
        root / f"ppu-recipe-model_sanity-{model}-{run_id}-{attempt}" / "summary.json"
    )
    if report.get("model_key") != model:
        raise ValueError("Recipe model mismatch")
    status, reason = report["status"], report["failure_reason"]
    gsm8k = report["gsm8k"]
    if not isinstance(gsm8k, dict):
        raise ValueError("Invalid public GSM8K summary")
    if status == "pass" and (
        gsm8k.get("gate") != "pass" or report.get("micro_e2e") != "pass"
    ):
        raise ValueError("Missing passing gate evidence")

    phase = runtime_failure_phase(reason)
    if reason in STARTUP:
        phase = "startup"
    elif reason in ACCURACY:
        phase = "gsm8k_score vs golden"
    elif reason == "micro_e2e_failed":
        phase = "micro_e2e"
    elif phase == "unknown" and report.get("retention") == "failed":
        phase = "private_retention"
    return status, phase, gsm8k.get("score"), gsm8k.get("golden_score")


def keys(variable, field):
    matrix = json.loads(os.environ.get(variable) or '{"include":[]}')
    values = [item[field] for item in matrix["include"]]
    if len(values) != len(set(values)) or any(
        not MODEL.fullmatch(key) for key in values
    ):
        raise ValueError("Invalid model selection")
    return values


def failure(model, phase):
    return {"model": model, "status": "fail", "phase": phase}


def light_perf_evidence(root, model, run_id, attempt):
    report = json_file(
        root / f"ppu-recipe-light_perf-{model}-{run_id}-{attempt}" / "summary.json"
    )
    status = report["status"]
    if status == "pass" and not report["cases"]:
        raise ValueError("Missing lightweight performance regression evidence")
    reason = report.get("failure_reason")
    phase = (
        "lightweight performance regression"
        if reason in LIGHT_PERF
        else runtime_failure_phase(reason)
    )
    return status, phase, None, None


REUSE_JOB = "Upstream reuse / Check every upstream reuse shard"


def reuse_results(root, run_id, job, outcome):
    # Publish only validated module names and durations. The workflow summary
    # carries the detailed file list and the resource breakdown.
    missing = [failure("upstream-reuse", "missing evidence")]
    if not job:
        return missing
    try:
        summary = json_file(
            root / f"reuse-summary-{run_id}-{job.attempt}" / "reuse-summary.json"
        )
        modules = summary["modules"]
        if not isinstance(modules, dict) or not modules:
            return missing
        rows = []
        for name, module in modules.items():
            label = "reuse-" + name
            if not MODEL.fullmatch(label) or not isinstance(module, dict):
                return missing
            if not isinstance(module["failed_files"], list) or module["files"] < 1:
                return missing
            passed = not module["failed_files"] and module["passed"] >= module["files"]
            rows.append(
                {
                    "model": label,
                    "status": "pass" if passed else "fail",
                    "phase": "upstream reuse",
                    "job_id": job.job_id,
                    "job_elapsed_s": int(module["seconds"]),
                }
            )
        if (
            job.conclusion != "success"
            or outcome != "success"
            or summary["errors"] != []
        ) and all(row["status"] == "pass" for row in rows):
            rows.append(failure("upstream-reuse", "upstream reuse"))
        return rows
    except (OSError, KeyError, TypeError, OverflowError, ValueError, RecursionError):
        return missing


def collect(root):
    _, _, _, run_id = public_context()
    recipe = keys("NOTIFY_RECIPE_MATRIX", "key")
    recipe_810e = keys("NOTIFY_RECIPE_810E_MATRIX", "key")
    recipe_jobs = {
        f"Recipe model sanity & micro-E2E / Model sanity & micro-E2E {key}": key
        for key in recipe
    }
    recipe_jobs.update(
        {
            f"Recipe model sanity & micro-E2E (810E) / Model sanity & micro-E2E {key}": key
            for key in recipe_810e
        }
    )
    light_perf_models = os.environ.get("NOTIFY_LIGHT_PERF_MODELS")
    light_perf = light_perf_models.split(",") if light_perf_models else []
    if len(light_perf) != len(set(light_perf)) or any(
        not MODEL.fullmatch(key) for key in light_perf
    ):
        raise ValueError("Invalid lightweight performance selection")
    light_perf_jobs = {
        f"Lightweight Performance Regression / Light perf {key}": key
        for key in light_perf
    }
    selected_keys = recipe + recipe_810e + [f"{key}-light-perf" for key in light_perf]
    expected_jobs = recipe_jobs.keys() | light_perf_jobs.keys()
    reuse = os.environ.get("NOTIFY_REUSE_RESULT")
    if reuse:
        expected_jobs.add(REUSE_JOB)
    jobs, elapsed = run_jobs(expected_jobs)
    build = os.environ["NOTIFY_BUILD_RESULT"]
    skip_build = os.environ.get("NOTIFY_SKIP_BUILD") == "true"
    if os.environ["NOTIFY_SELECT_RESULT"] != "success":
        results = [failure("select", "selection")]
    elif build != "success" and not (skip_build and build == "skipped"):
        results = [failure(key, "build") for key in selected_keys] or [
            failure("build", "build")
        ]
    elif os.environ.get("NOTIFY_IMAGE_RESULT", "skipped") not in ("success", "skipped"):
        results = [failure(key, "runtime_setup") for key in selected_keys] or [
            failure("resolve-image", "runtime_setup")
        ]
    else:
        results = []
        for name, key in recipe_jobs.items():
            results.append(
                model_result(key, jobs.get(name), partial(evidence, root, key, run_id))
            )
        for name, key in light_perf_jobs.items():
            results.append(
                model_result(
                    f"{key}-light-perf",
                    jobs.get(name),
                    partial(light_perf_evidence, root, key, run_id),
                )
            )
        if not results:
            results.append(failure("model-matrix", "selection"))
        if all(row["status"] == "pass" for row in results) and (
            os.environ["NOTIFY_RECIPE_RESULT"] == "failure"
        ):
            results.append(failure("model-matrix", "matrix"))
    if reuse:
        results.extend(reuse_results(root, run_id, jobs.get(REUSE_JOB), reuse))
    return {"elapsed_s": elapsed, "results": results}
