# SPDX-License-Identifier: Apache-2.0
import ast
import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
DEFAULT_BRANCH = "${{ github.event.repository.default_branch }}"
EXPECTED_SHA = "${{ inputs.pr_head_sha || github.sha }}"
DEFAULT_REF_GUARD = (
    "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
)
BUILD_IMAGE = (
    "download.t-head.cn/docker_release/pytorch@sha256:"
    "a33a67832f7ec442c481421e94255518dd67e464406f8e610c15d2b594b21f80"
)
EXPECTED_CLUSTER_RUN_USES = (
    "t-head/ci-infra/cluster-run@3661b2f715e378431ea06f2124fb0e78b4c1c20b"
)


def workflow(name):
    path = WORKFLOWS / name
    assert path.is_file(), f"Missing workflow: {name}"
    return yaml.safe_load(path.read_text())


def checkouts(job):
    return [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    ]


@pytest.mark.parametrize(
    "name,job_id,ref",
    [
        ("run-ci-command.yml", "command", DEFAULT_BRANCH),
        ("notify-ci-authorized.yml", "notify", DEFAULT_BRANCH),
        ("ppu-pr-ci.yaml", "validate", "${{ github.sha }}"),
        ("ppu-pr-ci.yaml", "report", "${{ github.sha }}"),
    ],
)
def test_control_jobs_only_execute_trusted_code(name, job_id, ref):
    job = workflow(name)["jobs"][job_id]
    assert job["runs-on"] == "ubuntu-slim"
    assert job["timeout-minutes"] <= 15
    assert len(checkouts(job)) == 1
    checkout = checkouts(job)[0]
    assert checkout["with"]["ref"] == ref
    assert checkout["with"]["sparse-checkout"] == "scripts/ci"
    assert checkout["with"]["persist-credentials"] is False
    assert not any(
        step.get("uses", "").startswith("actions/setup-python@")
        for step in job["steps"]
    )
    run_steps = [step["run"] for step in job["steps"] if "run" in step]
    module = (
        "scripts.ci.ppu_pr_nightly"
        if name == "run-ci-command.yml"
        else "scripts.ci.ppu_ci_command"
    )
    assert f"python3 -m {module} {job_id}" in run_steps
    if name == "ppu-pr-ci.yaml":
        assert DEFAULT_REF_GUARD in job.get("if", checkout.get("if", "")) or (
            job_id == "report"
            and all(DEFAULT_REF_GUARD in step.get("if", "") for step in job["steps"])
        )


def test_ppu_jobs_use_hosted_build_and_self_hosted_runtime_runners():
    assert workflow("_ppu-build.yaml")["jobs"]["build"]["runs-on"] == "ubuntu-24.04"
    assert (
        workflow("_ppu-model-tests.yaml")["jobs"]["prepare"]["runs-on"]
        == "ubuntu-latest"
    )
    assert (
        workflow("_ppu-ops-tests.yaml")["jobs"]["ops-tests"]["runs-on"] == "8-ppu-m890p"
    )
    for filename, job_id in (
        ("_ppu-pin-ut.yaml", "pin-unit-tests"),
        ("_ppu-model-tests.yaml", "e2e"),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"),
    ):
        job = workflow(filename)["jobs"][job_id]
        assert job["runs-on"] == "sail-cluster"
        assert job["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}


def test_controller_filters_comments_serializes_all_commands_and_reports_failure():
    config = workflow("run-ci-command.yml")
    assert config[True] == {"issue_comment": {"types": ["created"]}}
    job = config["jobs"]["command"]
    assert "github.event.issue.pull_request" in job["if"]
    assert "github.event.comment.user.type == 'User'" in job["if"]
    assert "contains(github.event.comment.body, '/ci')" in job["if"]
    assert job["concurrency"] == {
        "group": "ppu-ci-command-${{ github.event.issue.number }}",
        "cancel-in-progress": False,
        "queue": "max",
    }
    fallback = next(step for step in job["steps"] if step.get("if") == "failure()")
    assert fallback["uses"].startswith("actions/github-script@")
    assert "ppu-ci-command:" in fallback["with"]["script"]
    assert "context.runId" in fallback["with"]["script"]


def test_notify_only_receives_label_events_with_minimum_permissions():
    config = workflow("notify-ci-authorized.yml")
    assert config[True] == {"pull_request_target": {"types": ["labeled"]}}
    job = config["jobs"]["notify"]
    assert "ready-run-all-tests" in job["if"]


# GITHUB_TOKEN needs pull-requests: write to comment or react on a PR;
# issues: write alone returns 403 "Resource not accessible by integration".
@pytest.mark.parametrize(
    "name,job_id,expected",
    [
        (
            "run-ci-command.yml",
            "command",
            {
                "contents": "read",
                "actions": "write",
                "issues": "write",
                "pull-requests": "write",
                "statuses": "write",
            },
        ),
        (
            "notify-ci-authorized.yml",
            "notify",
            {"contents": "read", "issues": "write", "pull-requests": "write"},
        ),
        (
            "ppu-pr-ci.yaml",
            "report",
            {
                "contents": "read",
                "actions": "read",
                "statuses": "write",
                "issues": "write",
                "pull-requests": "write",
            },
        ),
    ],
)
def test_pr_commenting_jobs_can_write_pull_request_comments(name, job_id, expected):
    assert workflow(name)["jobs"][job_id]["permissions"] == expected


def test_executor_uses_only_dispatch_with_a_stable_request_identity():
    config = workflow("ppu-pr-ci.yaml")
    assert set(config[True]) == {"workflow_dispatch"}
    inputs = config[True]["workflow_dispatch"]["inputs"]
    required_inputs = {"pr_number", "head_sha", "requester", "comment_id"}
    assert set(inputs) == required_inputs
    for name in required_inputs:
        assert inputs[name]["type"] == "string" and inputs[name]["required"]
    assert config["run-name"] == (
        "PPU PR #${{ inputs.pr_number }} @ ${{ inputs.head_sha }} "
        "by ${{ inputs.requester }} (comment ${{ inputs.comment_id }})"
    )
    assert config["permissions"] == {}
    assert config["cache-mode"] == "none"
    assert config["concurrency"] == {
        "group": "ppu-pr-ci-${{ inputs.pr_number }}",
        "cancel-in-progress": False,
        "queue": "max",
    }
    assert set(config["jobs"]) == {"validate", "cpu", "ppu", "report"}


def test_executor_separates_read_only_pr_execution_and_always_reporting():
    jobs = workflow("ppu-pr-ci.yaml")["jobs"]
    cpu = jobs["cpu"]
    assert cpu["needs"] == "validate"
    assert cpu["uses"] == "./.github/workflows/ut.yaml"
    assert cpu["permissions"] == {"contents": "read"}
    assert cpu["with"] == {
        "pr_head_sha": "${{ inputs.head_sha }}",
        "pr_number": "${{ inputs.pr_number }}",
        "pr_head_ref": "${{ needs.validate.outputs.pr_head_ref }}",
    }
    assert cpu["if"] == "needs.validate.outputs.upstream_reuse_only != 'true'"
    assert "secrets" not in cpu
    ppu = jobs["ppu"]
    assert ppu["needs"] == "validate"
    assert ppu["uses"] == "./.github/workflows/ppu-build-and-test.yaml"
    assert ppu["permissions"] == {"contents": "read", "actions": "read"}
    assert "secrets" not in ppu
    assert ppu["with"] == {
        "pr_head_sha": "${{ inputs.head_sha }}",
        "skip_ppu": "${{ needs.validate.outputs.skip_ppu == 'true' }}",
        "existing_build_run_id": "${{ needs.validate.outputs.existing_build_run_id }}",
        "resolve_native_donors": True,
        "wheel_source_sha": "${{ needs.validate.outputs.wheel_source_sha }}",
        "run_all_tests": "${{ needs.validate.outputs.run_all_tests == 'true' }}",
        "changed_files": "${{ needs.validate.outputs.changed_files }}",
        "upstream_reuse_only": "${{ needs.validate.outputs.upstream_reuse_only == 'true' }}",
    }
    validate = jobs["validate"]
    assert validate["permissions"] == {
        "contents": "read",
        "actions": "read",
        "pull-requests": "read",
        "statuses": "write",
    }
    step = next(step for step in validate["steps"] if "run" in step)
    assert step["run"] == "python3 -m scripts.ci.ppu_ci_command validate"
    assert "continue-on-error" not in step
    assert validate["outputs"] == {
        key: "${{ steps." + step["id"] + ".outputs." + key + " }}"
        for key in (
            "pr_head_ref",
            "skip_ppu",
            "existing_build_run_id",
            "wheel_source_sha",
            "run_all_tests",
            "changed_files",
            "upstream_reuse_only",
        )
    }
    report = jobs["report"]
    assert report["if"] == "always()"
    assert report["needs"] == ["validate", "cpu", "ppu"]
    assert all("always()" in step["if"] for step in report["steps"])
    step = next(step for step in report["steps"] if "run" in step)
    assert step["env"]["NEEDS"] == "${{ toJSON(needs) }}"
    assert "continue-on-error" not in step
    assert step["run"] == "python3 -m scripts.ci.ppu_ci_command report"


@pytest.mark.parametrize(
    "name",
    [
        "ppu-build-and-test.yaml",
        "_ppu-build.yaml",
        "_ppu-pin-ut.yaml",
        "_ppu-model-tests.yaml",
        "_ppu-kernel-perf.yaml",
        "_ppu-upstream-reuse.yaml",
        "ppu-ops-tests.yaml",
        "ppu-debug.yaml",
        "kernel-perf-label.yaml",
        "perf-regression.yaml",
    ],
)
def test_untrusted_workflows_have_no_write_permissions_or_inherited_secrets(name):
    config = workflow(name)
    assert config["cache-mode"] == "none"
    assert config["permissions"] == {"contents": "read", "actions": "read"}
    for job in config["jobs"].values():
        assert "secrets" not in job
        assert all(value != "write" for value in job.get("permissions", {}).values())
        for step in checkouts(job) if "steps" in job else []:
            assert step["with"]["persist-credentials"] is False


@pytest.mark.parametrize(
    "name,job_ids",
    [
        ("_ppu-build.yaml", ["build"]),
        ("_ppu-pin-ut.yaml", ["pin-unit-tests"]),
        ("_ppu-model-tests.yaml", ["prepare", "e2e"]),
        ("_ppu-kernel-perf.yaml", ["kernel-perf"]),
        ("_ppu-upstream-reuse.yaml", ["upstream-reuse"]),
    ],
)
def test_every_pr_checkout_verifies_the_requested_sha_before_execution(name, job_ids):
    config = workflow(name)
    inputs = config[True]["workflow_call"]["inputs"]
    if name in ("_ppu-build.yaml",):
        assert "pr_mode" not in inputs
    else:
        assert inputs["pr_mode"]["type"] == "boolean"
        assert inputs["pr_mode"]["default"] is False
    assert inputs["pr_head_sha"]["type"] == "string"
    assert inputs["pr_head_sha"]["default"] == ""
    for job_id in job_ids:
        job = config["jobs"][job_id]
        checkout = next(
            step for step in checkouts(job) if step.get("id") != "donor-checkout"
        )
        assert checkout["with"]["ref"] == EXPECTED_SHA
        index = job["steps"].index(checkout)
        verify = job["steps"][index + 1]
        assert verify["env"]["EXPECTED_SHA"] == EXPECTED_SHA
        if "SOURCE_DIR" in verify["env"]:
            assert checkout["with"]["path"] == "${{ steps.runtime.outputs.source_rel }}"
            assert verify["env"]["SOURCE_DIR"] == "${{ steps.runtime.outputs.source }}"
            assert (
                'test "$(git -c safe.directory="$SOURCE_DIR" -C "$SOURCE_DIR" rev-parse HEAD)" = "$EXPECTED_SHA"'
                == verify["run"]
            )
        else:
            assert (
                'test "$(git -c safe.directory="$PWD" rev-parse HEAD)" = "$EXPECTED_SHA"'
                == verify["run"]
            )
        guard = next(
            step
            for step in job["steps"]
            if step.get("name") == "Require disabled cache access"
        )
        assert job["steps"].index(guard) < index
        assert "process.env.ACTIONS_CACHE_MODE !== 'none'" in guard["with"]["script"]


@pytest.mark.parametrize(
    "name,job_id",
    [
        ("_ppu-build.yaml", "build"),
        ("_ppu-pin-ut.yaml", "pin-unit-tests"),
        ("_ppu-model-tests.yaml", "prepare"),
        ("_ppu-model-tests.yaml", "e2e"),
        ("_ppu-kernel-perf.yaml", "kernel-perf"),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"),
    ],
)
def test_sha_verification_allows_different_owner_but_rejects_wrong_sha(
    name, job_id, tmp_path
):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    sha = "a" * 40
    (tmp_path / ".git" / "HEAD").write_text(sha + "\n")
    env = {
        **os.environ,
        "LC_ALL": "C",
        "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "",
        "EXPECTED_SHA": sha,
    }
    untrusted = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert untrusted.returncode != 0
    assert "dubious ownership" in untrusted.stderr
    job = workflow(name)["jobs"][job_id]
    command = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Verify checked-out revision"
    )
    for expected, returncode in ((sha, 0), ("b" * 40, 1)):
        result = subprocess.run(
            ["sh", "-e", "-c", command],
            cwd=tmp_path,
            env={**env, "EXPECTED_SHA": expected, "SOURCE_DIR": str(tmp_path)},
            capture_output=True,
            text=True,
        )
        assert result.returncode == returncode, result.stderr
        assert not result.stderr


def test_pr_pipeline_structure():
    config = workflow("ppu-build-and-test.yaml")
    assert set(config[True]) == {"workflow_call", "pull_request"}
    inputs = config[True]["workflow_call"]["inputs"]
    assert set(inputs) == {
        "pr_head_sha",
        "skip_ppu",
        "existing_build_run_id",
        "resolve_native_donors",
        "skip_device_tests",
        "runtime_version",
        "wheel_source_sha",
        "run_all_tests",
        "changed_files",
        "upstream_reuse_only",
    }
    assert inputs["pr_head_sha"]["type"] == "string"
    assert inputs["pr_head_sha"]["required"] is True
    assert inputs["skip_ppu"] == {
        "description": "Report success without allocating PPU runners for non-impacting changes",
        "type": "boolean",
        "default": False,
    }
    assert inputs["skip_device_tests"] == {
        "description": "Build wheels only, without pin-UT, model checks or upstream-reuse lanes",
        "type": "boolean",
        "default": False,
    }
    for name in (
        "existing_build_run_id",
        "wheel_source_sha",
    ):
        assert inputs[name]["type"] == "string"
        assert inputs[name]["default"] == ""
        assert not inputs[name].get("required", False)
    jobs = config["jobs"]
    assert set(jobs) == {
        "runtime-image",
        "build",
        "pin-unit-tests",
        "model-tests",
        "recipe-sanity",
        "upstream-reuse",
        "gate",
    }
    runtime = jobs["runtime-image"]
    assert runtime["runs-on"] == "ubuntu-latest"
    assert runtime["timeout-minutes"] == 10
    assert "!inputs.skip_ppu" in runtime["if"]
    assert runtime["outputs"] == {
        "upstream_reuse": "${{ steps.reuse.outputs.supported }}",
        "recipe_sanity": "${{ steps.recipe.outputs.supported }}",
        "recipe_matrix": "${{ steps.recipe_matrix.outputs.recipe_matrix }}",
        "recipe_lanes": "${{ steps.recipe_matrix.outputs.recipe_lanes }}",
        "recipe_allow_empty": "${{ steps.recipe_matrix.outputs.allow_empty }}",
        "ready_epoch": "${{ steps.ready.outputs.ready_epoch }}",
    }
    resolve = next(
        step
        for step in runtime["steps"]
        if step.get("name") == "Validate trusted PPU runtime image config"
    )
    assert "ppu_ci_images.py" in resolve["run"]
    assert "PPU_CI_RUNTIME_IMAGE" not in resolve.get("env", {})
    build = jobs["build"]
    assert "ci-preview" in build["if"]
    assert "inputs.existing_build_run_id || ''" in build["if"]
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert build["with"] == {
        "pr_head_sha": "${{ inputs.pr_head_sha || github.sha }}",
        "resolve_native_donors": "${{ github.event_name == 'pull_request' || inputs.resolve_native_donors }}",
    }
    assert inputs["resolve_native_donors"]["type"] == "boolean"
    assert inputs["resolve_native_donors"]["default"] is False
    assert inputs["upstream_reuse_only"]["type"] == "boolean"
    assert inputs["upstream_reuse_only"]["default"] is False
    assert build["needs"] == "runtime-image"
    assert jobs["gate"]["needs"] == [
        "runtime-image",
        "build",
        "pin-unit-tests",
        "model-tests",
        "recipe-sanity",
        "upstream-reuse",
    ]
    assert "always()" in jobs["gate"]["if"]
    assert "ci-preview" in jobs["gate"]["if"]
    assert jobs["gate"]["runs-on"] == "ubuntu-latest"
    gate = jobs["gate"]["steps"][0]
    assert gate["env"] == {
        "JOB_RESULTS": "${{ toJSON(needs) }}",
        "SKIP_PPU": "${{ inputs.skip_ppu }}",
        "SKIP_DEVICE_TESTS": "${{ inputs.skip_device_tests }}",
        "UPSTREAM_REUSE_ONLY": "${{ inputs.upstream_reuse_only }}",
        "RUN_ALL_TESTS": "${{ inputs.run_all_tests || '' }}",
        "EXISTING_BUILD_RUN_ID": "${{ inputs.existing_build_run_id || '' }}",
        "WHEEL_SOURCE_SHA": "${{ inputs.wheel_source_sha || '' }}",
    }
    assert "PR_MODE" not in gate["run"]
    assert "smoke" not in gate["run"]
    for job_id, name, target in (
        ("pin-unit-tests", "PPU pin UT", "_ppu-pin-ut.yaml"),
        ("model-tests", "PPU model tests", "_ppu-model-tests.yaml"),
        (
            "recipe-sanity",
            "PPU recipe fast sanity (${{ matrix.hardware }})",
            "_ppu-recipe-fast-sanity.yaml",
        ),
        ("upstream-reuse", "PPU upstream reuse", "_ppu-upstream-reuse.yaml"),
    ):
        job = jobs[job_id]
        assert job["name"] == name
        assert job["needs"] == ["runtime-image", "build"]
        assert job["uses"] == f"./.github/workflows/{target}"
        assert "!cancelled()" in job["if"]
        assert "ci-preview" in job["if"]
        assert "needs.build.result == 'success'" in job["if"]
        expected_with = {
            "pr_mode": True,
            "pr_head_sha": "${{ inputs.pr_head_sha || github.sha }}",
            "wheel_source_sha": "${{ inputs.wheel_source_sha || '' }}",
            "build_run_id": "${{ inputs.existing_build_run_id || github.run_id }}",
        }
        if job_id == "recipe-sanity":
            assert job["strategy"] == {
                "fail-fast": False,
                "matrix": "${{ fromJson(needs.runtime-image.outputs.recipe_lanes || '{\"include\":[]}') }}",
            }
            expected_with.update(
                {
                    "hardware": "${{ matrix.hardware }}",
                    "recipe_matrix": "${{ matrix.models }}",
                    "ready_epoch": "${{ needs.build.outputs.ready_epoch || needs.runtime-image.outputs.ready_epoch || '' }}",
                }
            )
        assert job["with"] == expected_with
    # kernel-perf is no longer in the gate; it lives in kernel-perf-label.yaml
    assert "kernel-perf" not in jobs


def test_docs_only_call_uses_hosted_gate_without_ppu_jobs():
    jobs = workflow("ppu-build-and-test.yaml")["jobs"]
    context = {
        "github.event_name": "workflow_dispatch",
        "inputs.skip_ppu": True,
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "skipped",
        "needs.build.result": "skipped",
    }
    for job_id in (
        "runtime-image",
        "build",
        "pin-unit-tests",
        "model-tests",
        "recipe-sanity",
        "upstream-reuse",
    ):
        assert not expression(jobs[job_id]["if"], context)
    assert expression(jobs["gate"]["if"], context)
    gate = jobs["gate"]["steps"][0]["run"].replace(
        "python3 - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    result = subprocess.run(
        ["bash", "-e", "-c", gate],
        env={
            **os.environ,
            "JOB_RESULTS": json.dumps(
                {
                    job: {"result": "skipped"}
                    for job in (
                        "runtime-image",
                        "build",
                        "pin-unit-tests",
                        "model-tests",
                        "recipe-sanity",
                        "upstream-reuse",
                    )
                }
            ),
            "SKIP_PPU": "true",
            "SKIP_DEVICE_TESTS": "false",
            "EXISTING_BUILD_RUN_ID": "",
            "WHEEL_SOURCE_SHA": "",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "PPU CI skipped: no PPU-impacting changes" in result.stdout


def test_skip_device_tests_guards_the_device_lanes():
    jobs = workflow("ppu-build-and-test.yaml")["jobs"]
    context = {
        "github.event_name": "workflow_dispatch",
        "inputs.skip_ppu": False,
        "inputs.skip_device_tests": True,
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "success",
        "needs.build.result": "success",
    }
    # Building wheels for a lane that tests elsewhere must not also allocate
    # the pin-UT and Fast Sanity hosts.
    for job_id in ("pin-unit-tests", "model-tests", "recipe-sanity", "upstream-reuse"):
        assert not expression(jobs[job_id]["if"], context)
    assert expression(jobs["build"]["if"], context)
    assert expression(jobs["gate"]["if"], context)


@pytest.mark.parametrize("recipe_supported", ["true", "false"])
def test_upstream_reuse_only_skips_unrelated_ppu_lanes(build_jobs, recipe_supported):
    context = {
        "github.event_name": "workflow_dispatch",
        "inputs.upstream_reuse_only": True,
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.upstream_reuse": "true",
        "needs.runtime-image.outputs.recipe_sanity": recipe_supported,
        "needs.build.result": "success",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    for job_id in ("pin-unit-tests", "model-tests", "recipe-sanity"):
        assert not expression(build_jobs[job_id]["if"], context)
    for job_id in ("runtime-image", "build", "upstream-reuse", "gate"):
        assert expression(build_jobs[job_id]["if"], context)
    for step in build_jobs["runtime-image"]["steps"]:
        if step.get("id") in {"recipe", "recipe_matrix"}:
            assert not expression(step["if"], context)


@pytest.mark.parametrize("skip_device_tests,returncode", [("true", 0), ("false", 1)])
def test_gate_honours_skip_device_tests(skip_device_tests, returncode):
    step = workflow("ppu-build-and-test.yaml")["jobs"]["gate"]["steps"][0]
    script = step["run"].replace(
        "python3 - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    env = {
        **os.environ,
        "JOB_RESULTS": json.dumps(
            {
                "runtime-image": {"result": "success"},
                "build": {"result": "success"},
                "pin-unit-tests": {"result": "skipped"},
                "model-tests": {"result": "skipped"},
                "recipe-sanity": {"result": "skipped"},
                "upstream-reuse": {"result": "skipped"},
            }
        ),
        "SKIP_PPU": "false",
        "SKIP_DEVICE_TESTS": skip_device_tests,
        "EXISTING_BUILD_RUN_ID": "",
        "WHEEL_SOURCE_SHA": "",
    }
    result = subprocess.run(
        ["bash", "-e", "-c", script], env=env, capture_output=True, text=True
    )
    # Only the explicit switch tolerates the skipped lanes; the default stays
    # fail-closed so a broken device lane cannot hide behind it.
    assert result.returncode == returncode, result.stderr


def test_ops_manual_entry_structure():
    config = workflow("ppu-ops-tests.yaml")
    assert config["name"] == "PPU ops tests (manual)"
    assert set(config[True]) == {"workflow_dispatch"}
    assert config[True]["workflow_dispatch"]["inputs"] == {
        "build_image": {
            "description": "Digest-pinned SDK image; CI installs the checksum-pinned SAIL Torch",
            "required": False,
            "default": BUILD_IMAGE,
            "type": "string",
        },
        "ops_image": {
            "description": "Digest-pinned operator runtime image (required; value is not stored in the repository)",
            "required": True,
            "type": "string",
        },
        "ops_test_scope": {
            "description": "Initial manual runs always use full; auto remains disabled until qualification",
            "default": "full",
            "type": "choice",
            "options": ["auto", "full"],
        },
        "vllm_ref": {
            "description": "vLLM ref (blank uses .github/vllm-main-verified.commit)",
            "required": False,
            "default": "",
            "type": "string",
        },
        "pytorch_sail_arch": {
            "description": "Semicolon-separated HG architectures",
            "required": True,
            "default": "ppu_15;ppu_10",
            "type": "string",
        },
    }
    assert config["concurrency"] == {
        "group": "ppu-ops-tests-${{ github.ref }}",
        "cancel-in-progress": True,
    }
    jobs = config["jobs"]
    assert set(jobs) == {
        "detect-ops-changes",
        "ops-build",
        "select-ops-tests",
        "ops-tests",
    }
    assert "if" not in jobs["detect-ops-changes"]
    assert jobs["ops-build"]["needs"] == "detect-ops-changes"
    assert "if" not in jobs["ops-build"]
    assert jobs["select-ops-tests"]["needs"] == ["detect-ops-changes", "ops-build"]
    assert "if" not in jobs["select-ops-tests"]
    assert jobs["ops-tests"]["needs"] == ["detect-ops-changes", "select-ops-tests"]
    assert (
        jobs["ops-tests"]["if"] == "needs.select-ops-tests.outputs.has_tests == 'true'"
    )
    assert jobs["ops-tests"]["uses"] == "./.github/workflows/_ppu-ops-tests.yaml"


@pytest.mark.parametrize(
    "filename", ["ppu-accuracy-nightly.yaml", "ppu-pr-nightly.yaml", "ppu-debug.yaml"]
)
def test_ppu_workflows_keep_cache_and_queue_contracts(filename):
    wf = workflow(filename)
    assert wf["cache-mode"] == "none"
    if filename != "ppu-debug.yaml":
        assert wf["concurrency"]["queue"] == "max"


def test_debug_structure():
    config = workflow("ppu-debug.yaml")
    assert config["name"] == "PPU debug"
    assert set(config[True]) == {"workflow_dispatch"}
    inputs = config[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "build_run_id",
        "wheel_source_sha",
        "target",
        "models",
    }
    assert inputs["build_run_id"]["type"] == "string"
    assert inputs["build_run_id"]["required"] is True
    assert inputs["wheel_source_sha"]["type"] == "string"
    assert inputs["wheel_source_sha"]["required"] is True
    assert inputs["target"]["type"] == "choice"
    assert inputs["target"]["options"] == [
        "both",
        "pin-ut",
        "model-tests",
        "kernel-perf",
    ]
    assert inputs["target"]["default"] == "both"
    assert inputs["models"]["type"] == "string"
    assert inputs["models"]["default"] == "qwen3.8-27b-m890p"
    assert "concurrency" not in config
    jobs = config["jobs"]
    expected_jobs = {
        "pin-unit-tests": (
            "inputs.target == 'both' || inputs.target == 'pin-ut'",
            "_ppu-pin-ut.yaml",
            {},
        ),
        "model-tests": (
            "inputs.target == 'both' || inputs.target == 'model-tests'",
            "_ppu-model-tests.yaml",
            {"models": "${{ inputs.models }}"},
        ),
        "kernel-perf": (
            "inputs.target == 'both' || inputs.target == 'kernel-perf'",
            "_ppu-kernel-perf.yaml",
            {},
        ),
    }
    assert set(jobs) == set(expected_jobs)
    for job_id, (condition, target, extra_inputs) in expected_jobs.items():
        job = jobs[job_id]
        assert job["if"] == condition
        assert "needs" not in job
        assert job["uses"] == f"./.github/workflows/{target}"
        assert job["with"] == {
            "pr_mode": False,
            "build_run_id": "${{ inputs.build_run_id }}",
            "wheel_source_sha": "${{ inputs.wheel_source_sha }}",
            **extra_inputs,
        }


def test_build_leaf_preserves_retry_identity_and_image_output():
    config = workflow("_ppu-build.yaml")
    assert set(config[True]) == {"workflow_call"}
    call = config[True]["workflow_call"]
    assert set(call["inputs"]) == {
        "pr_head_sha",
        "build_image",
        "vllm_ref",
        "pytorch_sail_arch",
        "resolve_native_donors",
        "diagnostics_mode",
    }
    assert call["inputs"]["resolve_native_donors"]["type"] == "boolean"
    assert call["inputs"]["resolve_native_donors"]["default"] is False
    for key, value in call["inputs"].items():
        if key == "resolve_native_donors":
            continue
        assert value["type"] == "string"
        assert value["default"] == ""
        assert not value.get("required", False)
    assert set(call["outputs"]) == {
        "image",
        "ready_epoch",
        "repo",
        "commit",
        "branch",
        "tag",
    }
    assert call["outputs"]["image"]["value"] == "${{ jobs.build.outputs.image }}"
    assert (
        call["outputs"]["ready_epoch"]["value"]
        == "${{ jobs.build.outputs.ready_epoch }}"
    )
    assert set(config["jobs"]) == {"build"}
    build = config["jobs"]["build"]
    # The controller identifies successful wheel builds by the leaf job name on retry.
    assert build["name"] == "PPU wheel build"
    assert build["outputs"] == {
        "image": "${{ steps.image.outputs.image }}",
        "ready_epoch": "${{ steps.ready.outputs.ready_epoch }}",
        "repo": "${{ steps.source.outputs.repo }}",
        "commit": "${{ steps.source.outputs.commit }}",
        "branch": "${{ steps.source.outputs.branch }}",
        "tag": "${{ steps.source.outputs.tag }}",
    }
    assert "if" not in build
    image_id = next(
        step for step in build["steps"] if step.get("id") == "build-image-id"
    )
    assert image_id["env"] == {"CONTAINER_ID": "${{ job.container.id }}"}
    assert image_id["continue-on-error"] is True
    assert build["steps"].index(image_id) < build["steps"].index(checkouts(build)[0])
    caller = workflow("ppu-build-and-test.yaml")["jobs"]["build"]
    assert caller["uses"] == "./.github/workflows/_ppu-build.yaml"
    role = next(step for step in build["steps"] if step.get("id") == "donor-checkout")
    assert role["if"] == "inputs.resolve_native_donors"
    assert role["continue-on-error"] is True
    assert role["with"]["ref"] == "${{ github.sha }}"
    assert role["with"]["persist-credentials"] is False
    select = next(step for step in build["steps"] if step.get("id") == "donors")
    assert select["if"] == "steps.donor-checkout.outcome == 'success'"
    assert select["continue-on-error"] is True
    assert select["env"]["WORKFLOW_SHA"] == "${{ github.sha }}"
    assert select["run"].splitlines() == [
        'test "$(git -c safe.directory="$PWD" rev-parse HEAD)" = "$WORKFLOW_SHA"',
        "python3 -m scripts.ci.ppu_wheel_donors",
    ]
    assert select["env"]["CANDIDATE_SHA"] == "${{ inputs.pr_head_sha || github.sha }}"
    downloads = [
        step
        for step in build["steps"]
        if step.get("uses") == "actions/download-artifact@v4"
    ]
    assert len(downloads) == 4
    for slot, download in zip((1, 2, 3, "upstream"), downloads, strict=True):
        assert download["id"] == f"donor-{slot}"
        assert download["if"] == (
            f"steps.donors.outputs.run_{slot} != '' && steps.donors.outputs.artifact_{slot} != ''"
        )
        assert download["continue-on-error"] is True
        assert download["with"] == {
            "artifact-ids": f"${{{{ steps.donors.outputs.artifact_{slot} }}}}",
            "path": f"${{{{ runner.temp }}}}/ppu-native-donors/{slot}",
            "merge-multiple": True,
            "github-token": "${{ github.token }}",
            "run-id": f"${{{{ steps.donors.outputs.run_{slot} }}}}",
        }
    package = next(
        step
        for step in build["steps"]
        if step.get("name") == "Build or repackage wheels"
    )
    assert (
        package["env"]["VLLM_SAIL_BUILD_IMAGE_ID"]
        == "${{ steps.build-image-id.outputs.image_id }}"
    )
    assert (
        package["env"]["VLLM_SAIL_NATIVE_REUSE_ROOT"]
        == "${{ runner.temp }}/ppu-native-donors"
    )
    assert downloads[-1]["name"] == "Download upstream vLLM wheel donor"
    for slot in (1, 2, 3, "upstream"):
        assert package["env"][f"SOURCE_{str(slot).upper()}"] == (
            f"${{{{ steps.donor-{slot}.outcome == 'success' && steps.donors.outputs.source_{slot} || '' }}}}"
        )


def test_workflow_filenames_distinguish_reusable_calls_from_entrypoints():
    for path in WORKFLOWS.glob("*.y*ml"):
        triggers = workflow(path.name)[True]
        if path.name == "ppu-build-and-test.yaml":
            assert set(triggers) == {"workflow_call", "pull_request"}
        elif path.name == "ut.yaml":
            assert set(triggers) == {"workflow_call", "push", "workflow_dispatch"}
        elif path.name.startswith("_"):
            assert set(triggers) == {"workflow_call"}, path.name
        else:
            assert "workflow_call" not in triggers, path.name


@pytest.mark.parametrize(
    "name", ["build-ppu-wheels.yaml", "ppu-pin-ut.yaml", "e2e-ppu.yaml"]
)
def test_obsolete_workflow_paths_are_absent(name):
    assert not (WORKFLOWS / name).exists(), name


def test_pr_pipeline_is_the_only_ppu_pull_request_route():
    for path in WORKFLOWS.glob("*.y*ml"):
        triggers = workflow(path.name)[True]
        if path.name == "ppu-build-and-test.yaml":
            assert set(triggers) == {"workflow_call", "pull_request"}
        elif path.name == "kernel-perf-label.yaml":
            assert set(triggers) == {"pull_request"}
        elif path.name.startswith(("_ppu-", "ppu-")):
            assert "pull_request" not in triggers, path.name


def test_preview_route_requires_the_ci_preview_label():
    config = workflow("ppu-build-and-test.yaml")
    assert config["name"] == "PPU build and test"
    assert config["run-name"] == (
        "${{ github.event_name == 'pull_request' && "
        "format('PPU preview PR #{0} @ {1}', github.event.pull_request.number, "
        "github.sha) || 'PPU build and test' }}"
    )
    assert config[True]["pull_request"] == {
        "branches": ["main"],
        "types": [
            "opened",
            "synchronize",
            "reopened",
            "ready_for_review",
            "labeled",
            "unlabeled",
        ],
        "paths": [".github/workflows/**", "scripts/ci/**"],
    }
    assert not (WORKFLOWS / "ppu-pr-preview.yaml").exists()
    for job in config["jobs"].values():
        guard = job["if"]
        assert "github.event_name != 'pull_request'" in guard
        assert "!github.event.pull_request.draft" in guard
        assert "ci-preview" in guard
        assert "github.event.label.name == 'ci-preview'" in guard


@pytest.mark.parametrize(
    "event,formal,full_artifact,run_build,resolve_donors",
    [
        ("pull_request", False, "", True, True),
        ("workflow_dispatch", True, "", True, True),
        ("workflow_dispatch", True, "101", False, True),
        ("schedule", False, "", True, False),
    ],
)
def test_shared_native_lookup_preserves_formal_full_reuse(
    event, formal, full_artifact, run_build, resolve_donors
):
    jobs = workflow("ppu-build-and-test.yaml")["jobs"]
    context = {
        "github.event_name": event,
        "github.event.action": "synchronize",
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["ci-preview"],
        "github.run_id": "200",
        "needs.runtime-image.result": "success",
        "inputs.resolve_native_donors": formal,
        "inputs.existing_build_run_id": full_artifact,
    }
    assert bool(expression(jobs["build"]["if"], context)) == run_build
    assert (
        bool(expression(jobs["build"]["with"]["resolve_native_donors"], context))
        == resolve_donors
    )
    assert expression(jobs["recipe-sanity"]["with"]["build_run_id"], context) == (
        full_artifact or "200"
    )


def test_preview_label_is_distinct_from_formal_ready_authorization():
    text = (WORKFLOWS / "ppu-build-and-test.yaml").read_text()
    assert "ci-preview" in text
    assert "ready and ready-run-all-tests continue to authorize only" in text
    for label in ("ready", "ready-run-all-tests"):
        assert label not in config_preview_guards()


def config_preview_guards():
    return "\n".join(
        job["if"] for job in workflow("ppu-build-and-test.yaml")["jobs"].values()
    )


def test_preview_cancellation_is_per_pr_and_formal_calls_are_isolated():
    concurrency = workflow("ppu-build-and-test.yaml")["concurrency"]
    cancel = concurrency["cancel-in-progress"]
    assert "github.event.label.name == 'ci-preview'" in cancel

    groups = []
    for number in (49, 50):
        context = {
            "github.event_name": "pull_request",
            "github.event.action": "synchronize",
            "github.event.label.name": None,
            "github.event.pull_request.number": number,
            "github.run_id": "900",
        }
        group = re.sub(
            r"\$\{\{.*?\}\}",
            lambda match, context=context: str(expression(match[0], context)),
            concurrency["group"],
        )
        assert group == f"ppu-build-and-test-{number}"
        assert expression(cancel, context) is True
        groups.append(group)
    assert len(set(groups)) == 2

    formal = {
        "github.event_name": "workflow_dispatch",
        "github.event.pull_request.number": 0,
        "github.run_id": "901",
    }
    group = re.sub(
        r"\$\{\{.*?\}\}",
        lambda match: str(expression(match[0], formal)),
        concurrency["group"],
    )
    assert group == "ppu-build-and-test-901"
    assert expression(cancel, formal) is False


def test_unrelated_label_events_do_not_cancel_or_start_preview():
    config = workflow("ppu-build-and-test.yaml")
    concurrency = config["concurrency"]
    context = {
        "github.event_name": "pull_request",
        "github.event.action": "labeled",
        "github.event.label.name": "ready",
        "github.event.pull_request.number": 49,
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["ci-preview", "ready"],
        "github.run_id": "902",
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "skipped",
        "needs.build.result": "skipped",
    }
    group = re.sub(
        r"\$\{\{.*?\}\}",
        lambda match: str(expression(match[0], context)),
        concurrency["group"],
    )
    assert group == "ppu-build-and-test-902"
    assert expression(concurrency["cancel-in-progress"], context) is False
    assert all(not expression(job["if"], context) for job in config["jobs"].values())


def test_removing_ci_preview_cancels_active_preview_without_starting_jobs():
    config = workflow("ppu-build-and-test.yaml")
    concurrency = config["concurrency"]
    context = {
        "github.event_name": "pull_request",
        "github.event.action": "unlabeled",
        "github.event.label.name": "ci-preview",
        "github.event.pull_request.number": 49,
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": [],
        "github.run_id": "903",
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "skipped",
        "needs.build.result": "skipped",
    }
    group = re.sub(
        r"\$\{\{.*?\}\}",
        lambda match: str(expression(match[0], context)),
        concurrency["group"],
    )
    assert group == "ppu-build-and-test-49"
    assert expression(concurrency["cancel-in-progress"], context) is True
    assert all(not expression(job["if"], context) for job in config["jobs"].values())


@pytest.mark.parametrize(
    "caller_id,leaf_name,job_ids",
    [
        ("build", "_ppu-build.yaml", ["build"]),
        ("pin-unit-tests", "_ppu-pin-ut.yaml", ["pin-unit-tests"]),
        ("model-tests", "_ppu-model-tests.yaml", ["prepare", "e2e"]),
        ("recipe-sanity", "_ppu-recipe-fast-sanity.yaml", ["prepare", "sanity"]),
        ("upstream-reuse", "_ppu-upstream-reuse.yaml", ["upstream-reuse"]),
    ],
)
def test_labeled_preview_propagates_merge_sha_to_build_and_test_checkouts(
    caller_id, leaf_name, job_ids
):
    merge_sha, head_sha = "a" * 40, "b" * 40
    context = {
        "github.event_name": "pull_request",
        "github.event.action": "synchronize",
        "github.event.label.name": None,
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["ci-preview"],
        "github.sha": merge_sha,
        "github.event.pull_request.head.sha": head_sha,
        "github.run_id": "200",
        "inputs.pr_head_sha": "",
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "success",
        "needs.build.result": "success",
    }
    pipeline = workflow("ppu-build-and-test.yaml")["jobs"]
    assert expression(pipeline["build"]["if"], context)
    caller = pipeline[caller_id]
    assert caller["uses"] == f"./.github/workflows/{leaf_name}"
    context["inputs.pr_head_sha"] = expression(caller["with"]["pr_head_sha"], context)
    assert context["inputs.pr_head_sha"] == merge_sha
    if caller_id != "build":
        assert caller["with"]["pr_mode"] is True
        assert expression(caller["with"]["wheel_source_sha"], context) == ""
    for job_id in job_ids:
        job = workflow(leaf_name)["jobs"][job_id]
        checkout = next(
            step for step in checkouts(job) if step.get("id") != "donor-checkout"
        )
        assert expression(checkout["with"]["ref"], context) == merge_sha
        verify = job["steps"][job["steps"].index(checkout) + 1]
        assert expression(verify["env"]["EXPECTED_SHA"], context) == merge_sha


@pytest.mark.parametrize(
    "labels,draft", [([], False), (["ready"], False), (["ci-preview"], True)]
)
def test_preview_jobs_skip_without_an_active_ci_preview_label(labels, draft):
    jobs = workflow("ppu-build-and-test.yaml")["jobs"]
    context = {
        "github.event_name": "pull_request",
        "github.event.action": "synchronize",
        "github.event.label.name": None,
        "github.event.pull_request.draft": draft,
        "github.event.pull_request.labels.*.name": labels,
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "skipped",
        "needs.build.result": "skipped",
    }
    assert all(not expression(job["if"], context) for job in jobs.values())


@pytest.mark.parametrize(
    "target,expected",
    [
        ("both", (True, True, True)),
        ("pin-ut", (True, False, False)),
        ("model-tests", (False, True, False)),
        ("kernel-perf", (False, False, True)),
    ],
)
def test_debug_targets_select_requested_consumers(target, expected):
    jobs = workflow("ppu-debug.yaml")["jobs"]
    context = {"inputs.target": target}
    assert (
        tuple(
            bool(expression(jobs[job_id]["if"], context))
            for job_id in ("pin-unit-tests", "model-tests", "kernel-perf")
        )
        == expected
    )


def test_pr_wheel_verification_runs_inside_the_runtime_container():
    source = "${{ inputs.wheel_source_sha || inputs.pr_head_sha || github.sha }}"
    for workflow_name, job_id, mode in (
        ("_ppu-pin-ut.yaml", "pin-unit-tests", "pin-ut"),
        ("_ppu-model-tests.yaml", "e2e", "model-test"),
    ):
        job = workflow(workflow_name)["jobs"][job_id]
        assert not any(
            "ppu_wheel_manifest.py" in step.get("run", "") for step in job["steps"]
        )
        runtime = next(
            step
            for step in job["steps"]
            if step.get("uses") == EXPECTED_CLUSTER_RUN_USES
        )
        assert runtime["env"]["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
        assert runtime["env"]["PPU_CI_WHEEL_SOURCE_SHA"] == source
        assert runtime["with"]["namespace"] == "ppu-sched"
        assert runtime["with"]["node_selector"] == "board-type=ZW-M890P"
        assert runtime["with"]["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
        assert f'ppu_k8s_pod_entrypoint.sh" {mode}' in runtime["with"]["command"]

    pin_script = (ROOT / "scripts/ci/ppu_pin_ut.sh").read_text()
    model_script = (ROOT / "scripts/ci/ppu_e2e_smoke.sh").read_text()
    for script in (pin_script, model_script):
        assert '--vllm-commit "${EXPECTED_VLLM_COMMIT}"' in script
        assert '--sail-commit "${EXPECTED_SAIL_COMMIT}"' in script
    assert "PPU PIN UT SKIP" not in pin_script
    assert "PPU PIN UT UNVERIFIED" in pin_script
    assert "PPU E2E SMOKE UNVERIFIED" in model_script

    # perf_regression.sh also verifies commits when the env vars are set
    perf_script = (ROOT / "scripts/ci/perf_regression.sh").read_text()
    assert "EXPECTED_VLLM_COMMIT" in perf_script
    assert "EXPECTED_SAIL_COMMIT" in perf_script
    assert "--vllm-commit" in perf_script
    assert "--sail-commit" in perf_script


def test_retry_reuses_build_artifacts_but_keeps_pin_diagnostics_per_attempt():
    for name, job_id in (
        ("_ppu-build.yaml", "build"),
        ("ppu-ops-tests.yaml", "ops-build"),
    ):
        uploads = {
            step["with"]["name"]: step["with"]
            for step in workflow(name)["jobs"][job_id]["steps"]
            if step.get("uses") == "actions/upload-artifact@v4"
        }
        assert uploads["ppu-wheels-${{ github.run_id }}"]["overwrite"] is True
        assert (
            uploads["ppu-build-diagnostics-${{ github.run_id }}"]["overwrite"] is True
        )
    pin = workflow("_ppu-pin-ut.yaml")["jobs"]["pin-unit-tests"]
    upload = next(
        step
        for step in pin["steps"]
        if step.get("uses") == "actions/upload-artifact@v4"
    )
    assert (
        upload["with"]["name"]
        == "ppu-pin-main-verified-${{ github.run_id }}-${{ github.run_attempt }}"
    )


def test_bare_cpu_matrix_is_on_demand_and_uses_the_exact_pr_head():
    config = workflow("ut.yaml")
    assert config["name"] == "CPU unit tests"
    assert set(config[True]) == {"workflow_call", "push", "workflow_dispatch"}
    assert config[True]["push"]["branches"] == ["main", "master"]
    assert set(config[True]["workflow_call"]["inputs"]) == {
        "pr_head_sha",
        "pr_number",
        "pr_head_ref",
    }
    assert config["permissions"] == {"contents": "read"}
    assert config["concurrency"] == {
        "group": "ut-${{ inputs.pr_head_sha && github.run_id || github.ref }}",
        "cancel-in-progress": True,
    }
    assert set(config["jobs"]) == {"cpu-unit-tests"}
    cpu = config["jobs"]["cpu-unit-tests"]
    assert cpu["runs-on"] == "ubuntu-latest"
    assert cpu["timeout-minutes"] == 45
    assert cpu["strategy"]["matrix"]["python-version"] == [
        "3.10",
        "3.11",
        "3.12",
        "3.13",
    ]
    assert "secrets" not in cpu
    expected_ref = "${{ inputs.pr_head_sha || github.sha }}"
    assert checkouts(cpu)[0]["with"] == {
        "ref": expected_ref,
        "persist-credentials": False,
    }
    for step in cpu["steps"]:
        assert "cache" not in step.get("with", {})
        if "pip install" in step.get("run", ""):
            assert step["run"] == (
                "python -m pip install --no-cache-dir -r requirements/dev.txt"
            )
    pytest_steps = [step for step in cpu["steps"] if "pytest" in step.get("run", "")]
    assert len(pytest_steps) == 2
    cov_step = next(
        step
        for step in pytest_steps
        if step.get("if") == "matrix.python-version == '3.11'"
    )
    plain_step = next(
        step
        for step in pytest_steps
        if step.get("if") == "matrix.python-version != '3.11'"
    )
    assert "--cov=vllm_sail" in cov_step["run"]
    assert "--cov-branch" in cov_step["run"]
    assert "--cov" not in plain_step["run"]
    coverage = next(
        step for step in cpu["steps"] if step.get("uses") == "codecov/codecov-action@v5"
    )
    assert coverage.get("if") == "matrix.python-version == '3.11'"
    assert coverage["with"]["override_commit"] == expected_ref
    assert coverage["with"]["override_pr"] == "${{ inputs.pr_number }}"
    assert coverage["with"]["override_branch"] == (
        "${{ inputs.pr_head_ref || github.ref_name }}"
    )


def test_ops_partial_retry_downloads_diagnostics_from_successful_previous_attempt():
    build = workflow("ppu-ops-tests.yaml")["jobs"]
    producer = next(
        step["with"]["name"]
        for step in build["ops-build"]["steps"]
        if step.get("uses") == "actions/upload-artifact@v4"
        and step["with"]["name"].startswith("ppu-build-diagnostics-")
    )
    uploaded = producer.replace("${{ github.run_id }}", "100").replace(
        "${{ github.run_attempt }}", "1"
    )
    consumers = [
        build["select-ops-tests"],
        *workflow("_ppu-ops-tests.yaml")["jobs"].values(),
    ]
    for job in consumers:
        name = next(
            step["with"]["name"]
            for step in job["steps"]
            if step.get("uses") == "actions/download-artifact@v4"
            and step["with"].get("name", "").startswith("ppu-build-diagnostics-")
        )
        downloaded = (
            name.replace("${{ github.run_id }}", "100")
            .replace("${{ inputs.build_run_id }}", "100")
            .replace("${{ github.run_attempt }}", "2")
        )
        assert downloaded == uploaded


@pytest.mark.parametrize(
    "name", ["ppu-build-and-test.yaml", "_ppu-pin-ut.yaml", "_ppu-model-tests.yaml"]
)
def test_wheel_source_is_optional_internal_input_only(name):
    triggers = workflow(name)[True]
    source = triggers["workflow_call"]["inputs"].get("wheel_source_sha")
    assert source is not None
    assert source["type"] == "string"
    assert source["default"] == ""
    assert not source.get("required", False)
    assert "wheel_source_sha" not in triggers.get("workflow_dispatch", {}).get(
        "inputs", {}
    )


def test_all_local_reusable_calls_use_declared_inputs():
    for path in WORKFLOWS.iterdir():
        if path.suffix not in {".yaml", ".yml"}:
            continue
        for job_id, job in workflow(path.name)["jobs"].items():
            target = job.get("uses", "")
            if not target.startswith("./.github/workflows/"):
                continue
            declared = workflow(Path(target).name)[True]["workflow_call"].get(
                "inputs", {}
            )
            supplied = job.get("with", {})
            assert supplied.keys() <= declared.keys(), (path.name, job_id)
            required = {key for key, value in declared.items() if value.get("required")}
            assert required <= supplied.keys(), (path.name, job_id)


def expression(value, context):
    """Evaluate only the Boolean/context subset used by these workflow guards."""
    value = value.removeprefix("${{").removesuffix("}}").strip()
    value = re.sub(
        r"\b(?:inputs|github|needs|steps|vars|matrix)(?:\.[\w*-]+)+",
        lambda match: repr(context.get(match[0])),
        value,
    )
    value = value.replace("always()", "True").replace("cancelled()", "False")
    value = value.replace("contains(", "contains_value(")
    value = value.replace("&&", " and ").replace("||", " or ")
    value = re.sub(r"!(?!=)", "not ", value)
    value = re.sub(r"(?<!['\"])\btrue\b(?!['\"])", "True", value)
    value = re.sub(r"(?<!['\"])\bfalse\b(?!['\"])", "False", value)

    def contains_value(values, item):
        return item in values

    def starts_with(text, prefix):
        return (
            ("" if text is None else str(text))
            .lower()
            .startswith(("" if prefix is None else str(prefix)).lower())
        )

    return eval(
        value.strip(),
        {
            "__builtins__": {},
            "contains_value": contains_value,
            "format": str.format,
            "startsWith": starts_with,
        },
        {},
    )


@pytest.mark.parametrize(
    "pr_mode,event",
    [
        (True, "workflow_dispatch"),
        (False, "workflow_dispatch"),
    ],
)
def test_e2e_concurrency_isolates_reuse_consumers_only_in_pr_mode(pr_mode, event):
    concurrency = workflow("_ppu-model-tests.yaml")["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    assert "queue" not in concurrency
    refs = ("refs/heads/main", "refs/heads/release")
    groups_by_ref = []
    for ref in refs:
        groups_by_attempt = []
        for attempt in (1, 2):
            groups = {}
            for run_id in ("901", "902", "903"):
                context = {
                    "inputs.pr_mode": pr_mode,
                    "inputs.build_run_id": "555",
                    "github.ref": ref,
                    "github.event_name": event,
                    "github.run_id": run_id,
                    "github.run_attempt": attempt,
                }
                groups[run_id] = re.sub(
                    r"\$\{\{.*?\}\}",
                    lambda match, context=context: str(expression(match[0], context)),
                    concurrency["group"],
                )
            # One running and two pending consumers must not share a PR-mode key.
            assert len(set(groups.values())) == (3 if pr_mode else 1)
            assert groups == {
                run_id: f"e2e-ppu-{ref}-{run_id if pr_mode else '555'}"
                for run_id in groups
            }
            groups_by_attempt.append(groups)
        assert groups_by_attempt[0] == groups_by_attempt[1]
        groups_by_ref.append(set(groups_by_attempt[0].values()))
    assert groups_by_ref[0].isdisjoint(groups_by_ref[1])


@pytest.fixture(scope="module")
def build_jobs():
    return workflow("ppu-build-and-test.yaml")["jobs"]


@pytest.mark.parametrize("build", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize(
    "run_id,source", [("", ""), ("123", "a" * 40), ("999", ""), ("", "a" * 40)]
)
def test_consumers_require_build_or_valid_reuse(build_jobs, build, run_id, source):
    context = {
        "github.event_name": "workflow_dispatch",
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": [],
        "inputs.skip_ppu": False,
        "inputs.existing_build_run_id": run_id,
        "inputs.wheel_source_sha": source,
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.upstream_reuse": "true",
        "needs.runtime-image.outputs.recipe_sanity": "true",
        "needs.build.result": build,
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    reuse = bool(run_id) and bool(source)
    eligible = build == "success" or (build == "skipped" and reuse)
    for job_id in ("pin-unit-tests", "recipe-sanity", "upstream-reuse"):
        assert bool(expression(build_jobs[job_id]["if"], context)) == eligible
    assert bool(expression(build_jobs["build"]["if"], context)) == (not run_id)
    # Gate must execute even after failed/cancelled/skipped dependencies.
    assert bool(expression(build_jobs["gate"]["if"], context)) is True


@pytest.mark.parametrize(
    "states",
    itertools.product(["success", "failure", "cancelled", "skipped"], repeat=4),
)
@pytest.mark.parametrize(
    "run_id,source", [("", ""), ("123", "a" * 40), ("999", ""), ("", "a" * 40)]
)
@pytest.mark.parametrize("upstream_reuse_only", [False, True])
def test_gate_executes_fail_closed_truth_table(
    build_jobs, monkeypatch, states, run_id, source, upstream_reuse_only
):
    step = build_jobs["gate"]["steps"][0]
    context = {
        "inputs.skip_ppu": False,
        "inputs.skip_device_tests": False,
        "inputs.upstream_reuse_only": upstream_reuse_only,
        "inputs.existing_build_run_id": run_id,
        "inputs.wheel_source_sha": source,
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    for key, value in step["env"].items():
        if key != "JOB_RESULTS":
            resolved = expression(value, context)
            monkeypatch.setenv(
                key, str(resolved).lower() if isinstance(resolved, bool) else resolved
            )
    results = {
        "runtime-image": {"result": "success"},
        "model-tests": {"result": "skipped"},
    }
    results.update(
        zip(
            (
                "build",
                "pin-unit-tests",
                "recipe-sanity",
                "upstream-reuse",
            ),
            ({"result": state} for state in states),
            strict=True,
        )
    )
    monkeypatch.setenv("JOB_RESULTS", json.dumps(results))
    script = step["run"].removeprefix("python3 - <<'PYTHON'\n").removesuffix("PYTHON\n")
    try:
        exec(compile(script, "ppu-ci-gate", "exec"), {})
        passed = True
    except SystemExit as error:
        assert error.code
        passed = False
    other_lanes = "skipped" if upstream_reuse_only else "success"
    expected = (
        states[0] == "success"
        or (states[0] == "skipped" and bool(run_id) and bool(source))
    ) and states[1:] == (other_lanes, other_lanes, "success")
    assert passed is expected


@pytest.mark.parametrize("present", [True, False])
def test_runtime_preflight_detects_the_upstream_reuse_entry_script(
    build_jobs, tmp_path, present
):
    step = next(
        step
        for step in build_jobs["runtime-image"]["steps"]
        if step.get("id") == "reuse"
    )
    assert step["env"] == {"SOURCE_DIR": "${{ steps.workspace.outputs.source }}"}
    if present:
        (tmp_path / "scripts/ci").mkdir(parents=True)
        (tmp_path / "scripts/ci/ppu_upstream_reuse.sh").write_text("")
    output = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={**os.environ, "SOURCE_DIR": str(tmp_path), "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == f"supported={str(present).lower()}\n"


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "scripts/ci/ppu_e2e_recipe_sanity.sh",
        "scripts/ci/ppu_recipe.py",
        "scripts/ci/ppu_recipe_runner.py",
        "scripts/ci/ppu_recipe_retention.py",
        "scripts/ci/ppu_e2e_select.py",
        "tests/ppu/recipes",
        "tests/ppu/policy/models",
        "selector dispatch",
        "runtime dispatch",
    ],
)
def test_recipe_capability_probes_candidate_checkout(build_jobs, tmp_path, missing):
    step = next(
        step
        for step in build_jobs["runtime-image"]["steps"]
        if step.get("id") == "recipe"
    )
    assert step["env"] == {"SOURCE_DIR": "${{ steps.workspace.outputs.source }}"}
    for directory in ("scripts/ci", "tests/ppu/recipes", "tests/ppu/policy/models"):
        if directory != missing:
            (tmp_path / directory).mkdir(parents=True)
    for script in (
        "ppu_e2e_recipe_sanity.sh",
        "ppu_recipe.py",
        "ppu_recipe_runner.py",
        "ppu_recipe_retention.py",
        "ppu_e2e_select.py",
        "ppu_runtime_container.sh",
    ):
        relative = Path("scripts/ci") / script
        if str(relative) == missing:
            continue
        candidate = (ROOT / relative).read_text()
        if script == "ppu_e2e_select.py" and missing == "selector dispatch":
            candidate = '# A future version may support "--recipes"\n'
        if script == "ppu_runtime_container.sh" and missing == "runtime dispatch":
            candidate = "# An older runtime with no recipe-sanity mode.\n"
        (tmp_path / relative).write_text(candidate)

    output = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={**os.environ, "SOURCE_DIR": str(tmp_path), "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    supported = str(missing is None).lower()
    assert output.read_text() == f"supported={supported}\n"
    context = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "github.event_name": "workflow_dispatch",
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.recipe_sanity": supported,
        "needs.build.result": "success",
    }
    assert bool(expression(build_jobs["recipe-sanity"]["if"], context)) == (
        missing is None
    )
    assert bool(expression(build_jobs["model-tests"]["if"], context)) == (
        missing is not None
    )


@pytest.mark.parametrize(
    "outputs,outcome,legacy_outcome,expected_error",
    [
        ({"recipe_sanity": "false"}, "skipped", "success", None),
        ({"recipe_sanity": "false"}, "skipped", "skipped", "model-tests"),
        ({"recipe_sanity": "false"}, "skipped", "failure", "model-tests"),
        ({"recipe_sanity": "false"}, "failure", "success", "recipe-sanity"),
        ({"recipe_sanity": "true"}, "success", "skipped", None),
        ({"recipe_sanity": "true"}, "skipped", "skipped", "recipe-sanity"),
        ({"recipe_sanity": "true"}, "failure", "skipped", "recipe-sanity"),
        ({"recipe_sanity": ""}, "skipped", "skipped", "recipe-sanity"),
        ({}, "skipped", "skipped", "recipe-sanity"),
    ],
)
def test_recipe_gate_accepts_skip_only_for_unsupported_source(
    build_jobs, outputs, outcome, legacy_outcome, expected_error
):
    script = build_jobs["gate"]["steps"][0]["run"].replace(
        "python - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    results = {key: {"result": "success"} for key in build_jobs["gate"]["needs"]}
    results["runtime-image"]["outputs"] = outputs
    results["recipe-sanity"]["result"] = outcome
    results["model-tests"]["result"] = legacy_outcome
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        env={
            **os.environ,
            "JOB_RESULTS": json.dumps(results),
            "SKIP_PPU": "false",
            "SKIP_DEVICE_TESTS": "false",
            "RECIPE_PUBLIC_ENABLED": "true",
            "EXISTING_BUILD_RUN_ID": "",
            "WHEEL_SOURCE_SHA": "",
        },
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == (expected_error is None), result.stderr
    if expected_error is None and outcome == "skipped":
        assert "source does not support Recipe Fast Sanity" in result.stdout
    if expected_error:
        assert f"{expected_error} did not succeed" in result.stderr


@pytest.mark.parametrize("supported", ["true", "false", None])
def test_upstream_reuse_lane_requires_the_entry_script(build_jobs, supported):
    context = {
        "github.event_name": "workflow_dispatch",
        "inputs.skip_ppu": False,
        "inputs.skip_device_tests": False,
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.upstream_reuse": supported,
        "needs.build.result": "success",
    }
    assert bool(expression(build_jobs["upstream-reuse"]["if"], context)) == (
        supported == "true"
    )
    # Only the reuse lane depends on the entry script.
    context["vars.PPU_RECIPE_PUBLIC_ENABLED"] = "true"
    context["needs.runtime-image.outputs.recipe_sanity"] = "true"
    for job_id in ("pin-unit-tests", "recipe-sanity"):
        assert expression(build_jobs[job_id]["if"], context)


@pytest.mark.parametrize(
    "outputs,lanes,passed",
    [
        ({"upstream_reuse": "false"}, ("success", "skipped"), True),
        ({"upstream_reuse": "false"}, ("success", "failure"), False),
        ({"upstream_reuse": "false"}, ("skipped", "skipped"), False),
        ({"upstream_reuse": "true"}, ("success", "skipped"), False),
        ({"upstream_reuse": ""}, ("success", "skipped"), False),
        ({}, ("success", "skipped"), False),
    ],
)
def test_gate_accepts_skipped_reuse_only_without_the_entry_script(
    build_jobs, outputs, lanes, passed
):
    script = build_jobs["gate"]["steps"][0]["run"].replace(
        "python - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    results = {
        "runtime-image": {"result": "success", "outputs": outputs},
        "build": {"result": "success"},
        "model-tests": {"result": "skipped"},
        "recipe-sanity": {"result": "success"},
    }
    results.update(
        (job, {"result": state})
        for job, state in zip(("pin-unit-tests", "upstream-reuse"), lanes, strict=True)
    )
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        env={
            **os.environ,
            "JOB_RESULTS": json.dumps(results),
            "SKIP_PPU": "false",
            "SKIP_DEVICE_TESTS": "false",
            "EXISTING_BUILD_RUN_ID": "",
            "WHEEL_SOURCE_SHA": "",
        },
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is passed, result.stderr


@pytest.mark.parametrize("enabled", ["", "false", "true", "typo"])
def test_recipe_public_flag_controls_callers_and_gate(build_jobs, enabled):
    context = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": enabled,
        "github.event_name": "workflow_dispatch",
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "inputs.skip_wheel_build": False,
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.recipe_sanity": "true",
        "needs.build.result": "success",
        "needs.select.result": "success",
        "needs.resolve-image.result": "skipped",
        "needs.select.outputs.recipe_models": "glm-5.3",
        "needs.select.outputs.run_recipe": "true",
    }
    fast_manual = workflow("ppu-recipe-fast-sanity.yaml")["jobs"]
    fast_leaf = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]
    model_leaf = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]
    accuracy_nightly = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    for job in (
        fast_manual["build"],
        fast_manual["recipe-fast-sanity"],
        model_leaf["prepare"],
        accuracy_nightly["recipe-model-sanity"],
    ):
        assert bool(expression(job["if"], context)) == (enabled == "true")
    assert bool(expression(fast_leaf["prepare"]["if"], context)) == (
        enabled in ("", "true")
    )
    for labels in ([], ["ci-preview"]):
        preview = {
            **context,
            "github.event_name": "pull_request",
            "github.event.action": "synchronize",
            "github.event.pull_request.draft": False,
            "github.event.pull_request.labels.*.name": labels,
        }
        assert bool(expression(build_jobs["recipe-sanity"]["if"], preview)) == (
            "ci-preview" in labels and enabled in ("", "true")
        )
    assert (
        fast_manual["recipe-fast-sanity"]["with"]["wheel_source_sha"]
        == "${{ github.sha }}"
    )
    assert (
        fast_manual["recipe-fast-sanity"]["with"]["build_run_id"]
        == "${{ github.run_id }}"
    )
    assert (
        accuracy_nightly["recipe-model-sanity"]["with"]["wheel_source_sha"]
        == "${{ !inputs.skip_wheel_build && needs.select.outputs.target_sha || '' }}"
    )
    assert (
        accuracy_nightly["recipe-model-sanity"]["with"]["build_run_id"]
        == "${{ !inputs.skip_wheel_build && github.run_id || '' }}"
    )
    gate = build_jobs["gate"]["steps"][0]["run"].replace(
        "python3 - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    results = {key: {"result": "success"} for key in build_jobs["gate"]["needs"]}
    env = {
        **os.environ,
        "SKIP_PPU": "false",
        "SKIP_DEVICE_TESTS": "false",
        "EXISTING_BUILD_RUN_ID": "",
        "WHEEL_SOURCE_SHA": "",
    }
    for outcome in ("skipped", "success", "failure"):
        results["recipe-sanity"]["result"] = outcome
        result = subprocess.run(
            ["bash", "-e", "-c", gate],
            env={**env, "JOB_RESULTS": json.dumps(results)},
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == (outcome == "success")


def test_recipe_model_sanity_has_one_scheduled_entry():
    callers = {}
    for path in WORKFLOWS.iterdir():
        if path.suffix not in {".yaml", ".yml"}:
            continue
        config = workflow(path.name)
        if "schedule" not in config[True]:
            continue
        ms_jobs = [
            job
            for job in config["jobs"].values()
            if job.get("uses") == "./.github/workflows/_ppu-recipe-model-sanity.yaml"
        ]
        if ms_jobs:
            callers[path.name] = ms_jobs
    assert set(callers) <= {"ppu-accuracy-nightly.yaml", "upstream-canary.yaml"}
    assert "ppu-accuracy-nightly.yaml" in callers
    if "upstream-canary.yaml" in callers:
        assert all(
            "rc_qualify" in job.get("if", "") for job in callers["upstream-canary.yaml"]
        )


@pytest.mark.parametrize(
    "event,models,enabled,recipe_slugs,error",
    [
        ("schedule", "", "true", "", ""),
        ("schedule", "", "TRUE", "", ""),
        ("workflow_dispatch", "", "true", "", ""),
        ("workflow_dispatch", " \t", "true", "", ""),
        ("workflow_dispatch", "recipe:all", "true", "", ""),
        ("workflow_dispatch", "recipe:all ", "true", "", ""),
        ("workflow_dispatch", " recipe:all ", "true", "", ""),
        ("workflow_dispatch", "recipe:qwen3.8-27b-810e", "true", None, ""),
        (
            "workflow_dispatch",
            "recipe:qwen3.8-27b-810e,glm-5.3,minimax-m3.1-flash-810e,minimax-m3-810e",
            "true",
            "glm-5.3",
            "",
        ),
        (
            "workflow_dispatch",
            "recipe:deepseek-v4.1-flash-810e",
            "true",
            None,
            "has no tier 'model_sanity'",
        ),
        (
            "workflow_dispatch",
            "recipe:glm-5.3, deepseek-v4-flash",
            "true",
            "glm-5.3,deepseek-v4-flash",
            "",
        ),
        ("workflow_dispatch", " light_perf:deepseek-v4.1-flash ", "true", None, ""),
        (
            "workflow_dispatch",
            "light_perf:typo",
            "true",
            None,
            "Unknown light perf policy",
        ),
        ("workflow_dispatch", "glm-5.3-mxfp4-tp4", "true", None, "Use recipe:"),
        ("workflow_dispatch", "glm-5.3", "true", None, "Use recipe:"),
        (
            "workflow_dispatch",
            "recipe: ,",
            "true",
            None,
            "nonempty Recipe policy slugs",
        ),
        ("workflow_dispatch", "recipe:glm-5.3,glm-5.3", "true", None, "distinct"),
        ("workflow_dispatch", "recipe:all,glm-5.3", "true", None, "Specify recipe:all"),
        ("workflow_dispatch", "recipe:typo", "true", None, "unknown recipe policy key"),
        (
            "workflow_dispatch",
            "recipe:all",
            "false",
            None,
            "Recipe accuracy is disabled",
        ),
        (
            "workflow_dispatch",
            "recipe:glm-5.3",
            "TRUE",
            None,
            "Recipe accuracy is disabled",
        ),
        ("workflow_dispatch", "", "false", None, "Recipe accuracy is disabled"),
        ("schedule", "", "false", None, "Recipe accuracy is disabled"),
    ],
)
def test_accuracy_nightly_routes_selected_models(
    tmp_path, event, models, enabled, recipe_slugs, error
):
    jobs = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    selector = next(
        step for step in jobs["select"]["steps"] if step.get("id") == "select"
    )
    output = tmp_path / "github-output"
    assert selector["env"]["SCHEDULED_RECIPE_ENABLED"] == (
        "${{ github.event_name == 'schedule' && vars.PPU_RECIPE_PUBLIC_ENABLED == 'true' }}"
    )
    assert (
        "vars.PPU_RECIPE_PUBLIC_ENABLED == 'true'" in jobs["recipe-model-sanity"]["if"]
    )
    recipe_enabled = enabled.lower() == "true"
    script = selector["run"].replace("python3 -", f'"{sys.executable}" -', 1)
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "MODELS": models,
            "RECIPE_PUBLIC_ENABLED": enabled,
            "SCHEDULED_RECIPE_ENABLED": str(
                event == "schedule" and recipe_enabled
            ).lower(),
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
    )
    assert jobs["build"]["needs"] == "select"
    if error:
        assert result.returncode != 0 and error in result.stderr
        assert not output.exists()
        assert expression(
            jobs["notify-summary"]["if"],
            {
                "github.repository": "vllm-project/vllm-sail",
                "github.ref": "refs/heads/main",
                "github.event_name": event,
                "inputs.models": models,
                "inputs.notify": True,
                "needs.select.result": "failure",
                "needs.select.outputs.full_run": "true",
            },
        ) == (event == "schedule")
        return
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert "matrix" not in values
    context = {
        "github.repository": "vllm-project/vllm-sail",
        "github.ref": "refs/heads/main",
        "github.event_name": event,
        "vars.PPU_RECIPE_PUBLIC_ENABLED": str(recipe_enabled).lower(),
        "inputs.skip_wheel_build": False,
        "needs.build.result": "success",
        "needs.select.result": "success",
        "needs.resolve-image.result": "skipped",
        "needs.select.outputs.recipe_models": values.get("recipe_models", ""),
        "needs.select.outputs.run_recipe": values.get("run_recipe", "false"),
        "needs.select.outputs.run_light_perf": values.get("run_light_perf", ""),
    }
    context.update(
        {
            "inputs.models": models,
            "inputs.notify": True,
            "needs.select.outputs.full_run": values.get("full_run", ""),
        }
    )
    full_selection = recipe_slugs == ""
    assert values["full_run"] == str(full_selection).lower()
    assert bool(expression(jobs["notify-summary"]["if"], context)) == full_selection
    if event == "workflow_dispatch" and full_selection:
        assert (
            bool(
                expression(
                    jobs["notify-summary"]["if"], {**context, "inputs.notify": False}
                )
            )
            is False
        )
        assert (
            bool(
                expression(
                    jobs["notify-summary"]["if"],
                    {k: v for k, v in context.items() if k != "inputs.notify"},
                )
            )
            is False
        )
    assert "accuracy" not in jobs
    assert bool(expression(jobs["recipe-light-perf"]["if"], context)) == (
        models.strip() == "light_perf:deepseek-v4.1-flash"
    )
    if recipe_slugs is not None:
        selected = [r["key"] for r in json.loads(values["recipe_matrix"])["include"]]
        if recipe_slugs:
            assert selected == recipe_slugs.split(",")
        else:
            expected = subprocess.check_output(
                [
                    sys.executable,
                    "scripts/ci/ppu_e2e_select.py",
                    "--recipes",
                    "all",
                    "model_sanity",
                ],
                cwd=ROOT,
                text=True,
            )
            assert selected == [
                r["key"]
                for r in json.loads(expected.removeprefix("recipe_matrix="))["include"]
            ]
            assert selected
    recipe = jobs["recipe-model-sanity"]
    assert "accuracy" not in recipe["needs"]
    assert bool(expression(recipe["if"], context)) == (recipe_slugs is not None)
    assert recipe["with"]["models"] == "${{ needs.select.outputs.recipe_models }}"

    lane_810e = jobs["recipe-model-sanity-810e"]
    assert lane_810e["uses"] == recipe["uses"]
    assert lane_810e["secrets"] == recipe["secrets"]
    assert lane_810e["needs"] == ["build", "select", "resolve-image"]
    assert "selected_matrix" not in lane_810e["with"]
    assert lane_810e["with"] == {
        **recipe["with"],
        "hardware": "zhenwu_810e",
        "models": "${{ needs.select.outputs.recipe_810e_models }}",
    }
    assert "recipe-model-sanity-810e" in jobs["notify-summary"]["needs"]
    entries_810e = json.loads(values["recipe_810e_matrix"])["include"]
    keys_810e = [entry["key"] for entry in entries_810e]
    if recipe_slugs == "":
        assert len(keys_810e) == 8
        assert keys_810e[:2] == ["minimax-m3-810e", "minimax-m3.1-flash-810e"]
    elif "minimax-m3.1-flash-810e" in models:
        assert keys_810e == [
            "minimax-m3.1-flash-810e",
            "minimax-m3-810e",
            "qwen3.8-27b-810e",
        ]
    elif models == "recipe:qwen3.8-27b-810e":
        assert keys_810e == ["qwen3.8-27b-810e"]
    else:
        assert keys_810e == []
    assert all(entry["hardware"] == "zhenwu_810e" for entry in entries_810e)
    assert values.get("recipe_models", "") == (recipe_slugs or "")

    lane_810e = jobs["recipe-model-sanity-810e"]
    assert lane_810e["uses"] == recipe["uses"]
    assert lane_810e["secrets"] == recipe["secrets"]
    assert lane_810e["needs"] == ["build", "select", "resolve-image"]
    assert "selected_matrix" not in lane_810e["with"]
    assert lane_810e["with"] == {
        **recipe["with"],
        "hardware": "zhenwu_810e",
        "models": "${{ needs.select.outputs.recipe_810e_models }}",
    }
    assert "recipe-model-sanity-810e" in jobs["notify-summary"]["needs"]
    payload = values["recipe_810e_matrix"]
    entries = json.loads(payload)["include"]
    keys = [entry["key"] for entry in entries]
    if recipe_slugs == "":
        assert len(keys) == 8
        assert keys[:2] == ["minimax-m3-810e", "minimax-m3.1-flash-810e"]
    elif "minimax-m3.1-flash-810e" in models:
        assert keys == [
            "minimax-m3.1-flash-810e",
            "minimax-m3-810e",
            "qwen3.8-27b-810e",
        ]
    elif models == "recipe:qwen3.8-27b-810e":
        assert keys == ["qwen3.8-27b-810e"]
    else:
        assert keys == []
    assert all(entry["hardware"] == "zhenwu_810e" for entry in entries)
    assert values["recipe_810e_models"] == ",".join(keys)
    context["needs.select.outputs.run_recipe_810e"] = values["run_recipe_810e"]
    assert bool(expression(lane_810e["if"], context)) == bool(keys)
    if not keys:
        assert payload == '{"include":[]}'
        return

    # Exercise the real reusable workflow selection (trusted Nightly, no selected_matrix)
    # and confirm it preserves the emitted long-evaluation-first order.
    leaf = workflow("_ppu-recipe-model-sanity.yaml")
    prepare = next(
        step for step in leaf["jobs"]["prepare"]["steps"] if step.get("id") == "select"
    )
    validated = tmp_path / "validated"
    subprocess.run(
        ["bash", "-e", "-c", prepare["run"]],
        cwd=ROOT,
        env={
            **os.environ,
            "HARDWARE": "zhenwu_810e",
            "MODELS": values["recipe_810e_models"],
            "SELECTED_MATRIX": "",
            "PR_MODE": "false",
            "TIER": "model_sanity",
            "BUILD_RUN_ID": "123",
            "GITHUB_RUN_ID": "123",
            "GITHUB_OUTPUT": str(validated),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert validated.read_text().splitlines()[0] == f"recipe_matrix={payload}"


def test_nightly_select_installs_recipe_dependencies_when_enabled():
    steps = workflow("ppu-accuracy-nightly.yaml")["jobs"]["select"]["steps"]
    for step in steps:
        if (
            step.get("uses", "").startswith("actions/setup-python@")
            or step.get("name") == "Install Recipe selector dependency"
        ):
            assert step["if"] == "vars.PPU_RECIPE_PUBLIC_ENABLED == 'true'"


def test_light_perf_artifact_upload_precedes_failed_verdict():
    job = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    steps = job["steps"]
    publish = next(step for step in steps if step.get("id") == "publish-light-perf")
    upload = next(
        step for step in steps if step.get("name") == "Upload public light perf summary"
    )
    gate = next(
        step for step in steps if step.get("name") == "Enforce light perf verdict"
    )
    assert steps.index(publish) < steps.index(upload) < steps.index(gate)
    assert gate["run"] == "exit 1"
    context = {"steps.publish-light-perf.outcome": "success"}
    for status in ("pass", "fail"):
        context["steps.publish-light-perf.outputs.status"] = status
        assert expression(upload["if"], context)
        assert expression(gate["if"], context) == (status == "fail")
    step = next(s for s in steps if s.get("id") == "recipe")
    for hardware, key, light_perf, expected in (
        ("zhenwu_m890", "deepseek-v4.1-flash", False, (210, 120, "110")),
        ("zhenwu_m890", "deepseek-v4.1-flash", True, (210, 120, "")),
        ("zhenwu_810e", "qwen3.8-27b-810e", False, (210, 120, "110")),
        ("zhenwu_810e", "minimax-m3-810e", False, (120, 210, "195")),
        ("zhenwu_810e", "minimax-m3.1-flash-810e", False, (120, 210, "195")),
    ):
        ctx = {
            "inputs.hardware": hardware,
            "inputs.light_perf": light_perf,
            "matrix.model.key": key,
        }
        queue_m = expression(step["with"]["timeout_minutes"], ctx)
        exec_m = expression(step["with"]["execution_timeout_minutes"], ctx)
        inner_m = expression(step["env"]["SAIL_K8S_RECIPE_TIMEOUT_MINUTES"], ctx)
        assert (queue_m, exec_m, inner_m) == expected
        assert queue_m + exec_m < job["timeout-minutes"]
    assert job["timeout-minutes"] == 350


@pytest.mark.parametrize(
    ("event", "disabled", "selection", "expected"),
    [
        ("schedule", "false", "failure", True),
        ("schedule", "true", "failure", False),
        ("workflow_dispatch", "false", "skipped", False),
        ("workflow_dispatch", "false", "success", False),
    ],
)
def test_accuracy_nightly_notification_when_selection_did_not_confirm_full_run(
    event, disabled, selection, expected
):
    notify = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]
    context = {
        "github.repository": "vllm-project/vllm-sail",
        "github.ref": "refs/heads/main",
        "github.event_name": event,
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": disabled,
        "inputs.notify": True,
        "needs.select.result": selection,
    }
    assert bool(expression(notify["if"], context)) == expected


@pytest.mark.parametrize(
    (
        "repository",
        "ref",
        "event",
        "disabled",
        "notify_input",
        "selection",
        "full_run",
        "expected",
    ),
    [
        (
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.34.0",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.35.0",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "workflow_dispatch",
            "false",
            False,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.34.0",
            "workflow_dispatch",
            "false",
            False,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.35.0",
            "workflow_dispatch",
            "false",
            False,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "schedule",
            "false",
            False,
            "success",
            "true",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/ci/deepseek-v41-forward-perf",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/feat/test",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases-preview",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "someone/vllm-sail",
            "refs/heads/main",
            "schedule",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "someone/vllm-sail",
            "refs/heads/main",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/tags/v1.0.0",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
        (
            "someone/vllm-sail",
            "refs/heads/releases/v0.34.0",
            "workflow_dispatch",
            "false",
            True,
            "success",
            "true",
            False,
        ),
    ],
)
def test_accuracy_nightly_notification_requires_official_repo_and_branch(
    repository, ref, event, disabled, notify_input, selection, full_run, expected
):
    notify = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]
    context = {
        "github.repository": repository,
        "github.ref": ref,
        "github.event_name": event,
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": disabled,
        "inputs.notify": notify_input,
        "needs.select.result": selection,
        "needs.select.outputs.full_run": full_run,
    }
    assert bool(expression(notify["if"], context)) == expected


@pytest.mark.parametrize(
    ("repository", "ref", "webhook", "targets_json", "expected"),
    [
        (
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "https://example.invalid",
            "",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "",
            '{"default":{"webhook_url":"https://example.invalid"}}',
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.34.0",
            "https://example.invalid",
            "",
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/v0.35.0",
            "",
            '{"routes":{"v0.35.0":{"webhook_url":"https://example.invalid"}}}',
            True,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/Main",
            "https://example.invalid",
            "",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/Main",
            "",
            '{"default":{"webhook_url":"https://example.invalid"}}',
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/Releases/candidate",
            "https://example.invalid",
            "",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/releases/",
            "https://example.invalid",
            "",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/heads/ci/deepseek-v41-forward-perf",
            "https://example.invalid",
            "",
            False,
        ),
        (
            "vllm-project/vllm-sail",
            "refs/tags/v1.0.0",
            "https://example.invalid",
            "",
            False,
        ),
        (
            "VLLM-PROJECT/vllm-sail",
            "refs/heads/main",
            "https://example.invalid",
            "",
            False,
        ),
        ("someone/vllm-sail", "refs/heads/main", "https://example.invalid", "", False),
        ("vllm-project/vllm-sail", "refs/heads/main", "", "", False),
    ],
)
def test_accuracy_nightly_notification_configured_step_enforces_exact_case(
    tmp_path, repository, ref, webhook, targets_json, expected
):
    steps = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]["steps"]
    configured = next(step for step in steps if step.get("id") == "configured")
    output = tmp_path / "github_output.txt"
    result = subprocess.run(
        ["bash", "-e", "-c", configured["run"]],
        env={
            **os.environ,
            "GITHUB_REPOSITORY": repository,
            "GITHUB_REF": ref,
            "PPU_CI_NOTIFY_WEBHOOK_URL": webhook,
            "PPU_CI_NOTIFY_TARGETS_JSON": targets_json,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.returncode == 0
    published = (
        dict(line.split("=", 1) for line in output.read_text().splitlines())
        if output.exists()
        else {}
    )
    assert (published.get("enabled") == "true") is expected


def test_accuracy_nightly_notification_passes_targets_json_secret():
    steps = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]["steps"]
    configured = next(step for step in steps if step.get("id") == "configured")
    send = next(
        step for step in steps if step.get("name") == "Send one Markdown notification"
    )
    assert (
        configured["env"]["PPU_CI_NOTIFY_TARGETS_JSON"]
        == "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}"
    )
    assert (
        send["env"]["PPU_CI_NOTIFY_TARGETS_JSON"]
        == "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}"
    )


@pytest.mark.parametrize("models", ["", " \t"])
def test_accuracy_nightly_devops_dispatch_dual_mode_and_cron_switch(tmp_path, models):
    wf = workflow("ppu-accuracy-nightly.yaml")
    inputs = wf[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "models",
        "target_ref",
        "image_tag",
        "image_digest",
        "skip_wheel_build",
        "notify",
    }
    for name, spec in inputs.items():
        default = str(spec.get("default", ""))
        assert "/" not in default and ":" not in default and "docker_" not in default, (
            name
        )

    jobs = wf["jobs"]
    # Schedule kill-switch disables cron when PPU_NIGHTLY_SCHEDULE_DISABLED == 'true',
    # while still allowing manual/DevOps workflow_dispatch.
    assert (
        expression(
            jobs["select"]["if"],
            {
                "github.event_name": "schedule",
                "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "true",
            },
        )
        is False
    )
    assert (
        expression(
            jobs["select"]["if"],
            {"github.event_name": "schedule", "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": ""},
        )
        is True
    )
    assert (
        expression(
            jobs["select"]["if"],
            {
                "github.event_name": "workflow_dispatch",
                "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "true",
            },
        )
        is True
    )

    # Validate dispatch inputs rejects illegal tags, digests, target_ref, and
    # skip_wheel_build without an image override.
    validate_step = next(
        step for step in jobs["select"]["steps"] if step.get("id") == "validate_inputs"
    )
    valid_digest = "sha256:" + "a" * 64
    for bad_env in (
        {"IMAGE_TAG": "evil.example/vllm:nightly"},
        {"IMAGE_TAG": "org/vllm-sail:v1"},
        {"IMAGE_TAG": "nightly@sha256:" + "a" * 64},
        {"IMAGE_TAG": "../escape"},
        {"IMAGE_TAG": "-leading-dash"},
        {"IMAGE_TAG": "a" * 129},
        {"IMAGE_DIGEST": "sha256:nothex"},
        {"IMAGE_DIGEST": "evil.example/vllm@" + valid_digest},
        {"TARGET_REF": "refs/pull/123/head"},
        {"TARGET_REF": "-flag"},
        {"TARGET_REF": "main..other"},
        {"SKIP_WHEEL_BUILD": "true"},
    ):
        proc = subprocess.run(
            ["bash", "-e", "-c", validate_step["run"]],
            env={
                **os.environ,
                "TARGET_REF": "",
                "IMAGE_TAG": "",
                "IMAGE_DIGEST": "",
                "SKIP_WHEEL_BUILD": "false",
                **bad_env,
            },
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, bad_env

    for good_env in (
        {"IMAGE_TAG": "nightly-20261122-rc1", "SKIP_WHEEL_BUILD": "false"},
        {
            "IMAGE_TAG": "nightly-20261122-rc1",
            "IMAGE_DIGEST": valid_digest,
            "TARGET_REF": "main",
            "SKIP_WHEEL_BUILD": "true",
        },
    ):
        proc = subprocess.run(
            ["bash", "-e", "-c", validate_step["run"]],
            env={
                **os.environ,
                "TARGET_REF": "",
                "IMAGE_TAG": "",
                "IMAGE_DIGEST": "",
                "SKIP_WHEEL_BUILD": "false",
                **good_env,
            },
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (good_env, proc.stderr)

    # skip_wheel_build=true + blank models routes directly to Recipe model_sanity
    # and skips the build.
    selector = next(
        step for step in jobs["select"]["steps"] if step.get("id") == "select"
    )
    output = tmp_path / "prebuilt-output"
    script = selector["run"].replace("python3 -", f'"{sys.executable}" -', 1)
    proc = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "MODELS": models,
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": "false",
            "SKIP_WHEEL_BUILD": "true",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert "matrix" not in values
    assert values["recipe_models"] == ""
    assert values["run_recipe"] == "true"
    assert values["run_recipe_810e"] == "true"
    assert len(json.loads(values["recipe_810e_matrix"])["include"]) == 8
    assert values["full_run"] == "true"
    assert len(values["target_sha"]) == 40
    prebuilt_ctx = {
        "github.repository": "vllm-project/vllm-sail",
        "github.ref": "refs/heads/main",
        "github.event_name": "workflow_dispatch",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "inputs.skip_wheel_build": True,
        "inputs.notify": True,
        "needs.select.result": "success",
        "needs.build.result": "skipped",
        "needs.resolve-image.result": "success",
        "needs.select.outputs.recipe_models": values["recipe_models"],
        "needs.select.outputs.run_recipe": values["run_recipe"],
        "needs.select.outputs.run_recipe_810e": values["run_recipe_810e"],
        "needs.select.outputs.full_run": values["full_run"],
    }
    assert expression(jobs["build"]["if"], prebuilt_ctx) is False
    assert expression(jobs["recipe-model-sanity"]["if"], prebuilt_ctx) is True
    assert expression(jobs["recipe-model-sanity-810e"]["if"], prebuilt_ctx) is True

    assert expression(jobs["notify-summary"]["if"], prebuilt_ctx) is True
    assert (
        expression(
            jobs["notify-summary"]["if"], {**prebuilt_ctx, "inputs.notify": False}
        )
        is False
    )

    # Verify GitHub Actions truthiness for skip_wheel_build ternary expressions
    # across caller and leaf workflows ('' is falsy, so `true && '' || x` would break).
    rec_leaf = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    rec_run = next(s for s in rec_leaf if s.get("id") == "recipe")
    for skip, exp_run_id, exp_sha in (
        (True, "", ""),
        (False, "12345", "a" * 40),
    ):
        expr_ctx = {
            "inputs.skip_wheel_build": skip,
            "inputs.wheel_source_sha": "",
            "inputs.pr_head_sha": "a" * 40,
            "github.run_id": "12345",
            "github.sha": "b" * 40,
            "needs.select.outputs.target_sha": "a" * 40,
        }
        assert (
            expression(jobs["recipe-model-sanity"]["with"]["build_run_id"], expr_ctx)
            == exp_run_id
        )
        assert (
            expression(
                jobs["recipe-model-sanity"]["with"]["wheel_source_sha"], expr_ctx
            )
            == exp_sha
        )
        download = next(
            s for s in rec_leaf if s.get("uses") == "actions/download-artifact@v4"
        )
        assert expression(download["if"], expr_ctx) is (not skip)
        assert (
            expression(rec_run["env"]["PPU_CI_WHEEL_SOURCE_SHA"], expr_ctx) == exp_sha
        )


def test_accuracy_nightly_hardening_target_trust_digest_pin_and_cron_concurrency(
    tmp_path,
):
    wf = workflow("ppu-accuracy-nightly.yaml")
    jobs = wf["jobs"]

    # P1 #1a: target_ref must be validated against trusted branch/tag history
    # before checkout, and checkout must pin steps.verify_target.outputs.target_sha.
    select_steps = jobs["select"]["steps"]
    verify_idx = next(
        i for i, step in enumerate(select_steps) if step.get("id") == "verify_target"
    )
    checkout_idx = next(
        i
        for i, step in enumerate(select_steps)
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert verify_idx < checkout_idx
    verify_script = select_steps[verify_idx]["with"]["script"]
    for marker in (
        "default_branch",
        "releases/",
        "listTags",
        "compareCommitsWithBasehead",
        "identical",
        "ahead",
    ):
        assert marker in verify_script
    assert (
        select_steps[checkout_idx]["with"]["ref"]
        == "${{ steps.verify_target.outputs.target_sha }}"
    )
    select_step = next(s for s in select_steps if s.get("id") == "select")
    assert (
        select_step["env"]["VERIFIED_TARGET_SHA"]
        == "${{ steps.verify_target.outputs.target_sha }}"
    )

    # P1 #1b: ppu-build-and-test.yaml runtime-image runs ppu_runtime_image.sh from
    # a trusted sparse checkout of github.sha rather than inputs.pr_head_sha.
    runtime_steps = workflow("ppu-build-and-test.yaml")["jobs"]["runtime-image"][
        "steps"
    ]
    trusted_checkout = next(
        s
        for s in runtime_steps
        if s.get("name") == "Check out trusted CI scripts"
        and s.get("uses", "").startswith("actions/checkout@")
    )
    assert trusted_checkout["with"]["ref"] == "${{ github.sha }}"
    assert trusted_checkout["with"]["sparse-checkout"] == "scripts/ci"
    assert trusted_checkout["with"]["persist-credentials"] is False
    resolve_step = next(
        s
        for s in runtime_steps
        if s.get("name") == "Validate trusted PPU runtime image config"
    )
    assert resolve_step["env"] == {
        "TRUSTED_DIR": "${{ steps.workspace.outputs.trusted }}",
    }
    assert (
        'python3 -I "${TRUSTED_DIR}/scripts/ci/ppu_ci_images.py" --print-runtime-image'
        in resolve_step["run"]
    )
    assert "SOURCE_DIR" not in resolve_step["run"]

    # P1 #3: tag-only dispatch resolves an immutable sha256 digest once per run
    # and passes that single digest to the model sanity and light perf jobs.
    resolve_job = jobs["resolve-image"]
    assert resolve_job["needs"] == "select"
    assert resolve_job["runs-on"] == "sail-cluster"
    assert resolve_job["container"] == {
        "image": "ghcr.io/actions/actions-runner:latest"
    }
    assert resolve_job["defaults"]["run"]["shell"] == "bash"
    assert resolve_job["outputs"] == {
        "image_digest": "${{ steps.resolve.outputs.image_digest }}"
    }
    tools = next(
        s
        for s in resolve_job["steps"]
        if s.get("uses", "").startswith("actions/setup-python@")
    )
    assert tools["with"]["python-version"] == "3.11"
    resolve_checkout = checkouts(resolve_job)[0]
    assert resolve_checkout["with"]["ref"] == "${{ github.sha }}"
    assert resolve_checkout["with"]["sparse-checkout"] == "scripts/ci"
    for tag, digest, expected in (
        ("nightly-1", "", True),
        ("nightly-1", "sha256:" + "a" * 64, False),
        ("", "sha256:" + "a" * 64, False),
        ("", "", False),
    ):
        ctx = {
            "needs.select.result": "success",
            "inputs.image_tag": tag,
            "inputs.image_digest": digest,
        }
        assert bool(expression(resolve_job["if"], ctx)) is expected

    pin_step = next(s for s in resolve_job["steps"] if s.get("id") == "resolve")
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_VERSION"]
        == "${{ needs.select.outputs.version }}"
    )
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_IMAGE_DIGEST"] == "${{ inputs.image_digest }}"
    )
    assert "--resolve-image --github-output" in pin_step["run"]
    assert "ppu_runtime_image.sh" not in pin_step["run"]
    assert "docker" not in pin_step["run"]
    assert not any("cluster-run" in s.get("uses", "") for s in resolve_job["steps"])
    fake_trusted = tmp_path / "trusted"
    (fake_trusted / "scripts/ci").mkdir(parents=True)
    expected_digest = "sha256:" + "f" * 64
    (fake_trusted / "scripts/ci/ppu_ci_images.py").write_text(
        "import os, pathlib, sys\n"
        "assert sys.argv[1:] == ['--resolve-image', '--github-output', os.environ['GITHUB_OUTPUT']]\n"
        f"pathlib.Path(os.environ['GITHUB_OUTPUT']).write_text('image_digest={expected_digest}\\n')\n",
        encoding="utf-8",
    )
    gh_out = tmp_path / "resolve-output"
    runner_tmp = tmp_path / "runner-tmp"
    runner_tmp.mkdir()
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", pin_step["run"]],
        env={
            **os.environ,
            "TRUSTED_DIR": str(fake_trusted),
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1",
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(gh_out),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert gh_out.read_text().strip() == f"image_digest={expected_digest}"

    for consumer in ("recipe-light-perf", "recipe-model-sanity"):
        assert "resolve-image" in jobs[consumer]["needs"]
        assert (
            jobs[consumer]["with"]["image_digest"]
            == "${{ needs.resolve-image.outputs.image_digest || inputs.image_digest }}"
        )
        fail_ctx = {
            "github.event_name": "workflow_dispatch",
            "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
            "inputs.skip_wheel_build": True,
            "needs.select.result": "success",
            "needs.build.result": "skipped",
            "needs.resolve-image.result": "failure",
            "needs.select.outputs.matrix": '{"include":[{"model":"m"}]}',
            "needs.select.outputs.recipe_models": "glm-5.3",
            "needs.select.outputs.run_recipe": "true",
        }
        assert bool(expression(jobs[consumer]["if"], fail_ctx)) is False

    # P2 #5: disabled scheduled triggers must not enter the active DevOps
    # concurrency group and evict pending dispatches.
    concurrency = wf["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    group_expr = concurrency["group"]
    assert "PPU_NIGHTLY_SCHEDULE_DISABLED == 'true'" in group_expr
    assert "accuracy-nightly-disabled-schedule-" in group_expr
    assert "github.run_id" in group_expr
    # Workflow-level concurrency.group cannot reference env.* in GitHub Actions.
    assert "env." not in group_expr
    assert concurrency["queue"] == "max"
    for ref, version in (
        ("refs/heads/main", "main"),
        ("refs/heads/releases/v0.34.0", "v0.34.0"),
    ):
        for event in ("workflow_dispatch", "schedule"):
            context = {
                "github.event_name": event,
                "github.ref": ref,
                "github.run_id": 42,
                "github.run_attempt": "1",
                "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
            }
            assert expression(group_expr, context) == f"accuracy-nightly-{version}"
            assert expression(wf["env"]["NIGHTLY_VERSION"], context) == version
            dispatch = jobs["dispatch-release"]
            assert "-f notify=true" in dispatch["steps"][0]["run"]
            assert bool(expression(dispatch["if"], context)) is (
                event == "schedule" and version == "main"
            )
            context["vars.PPU_NIGHTLY_SCHEDULE_DISABLED"] = "true"
            if event == "schedule":
                assert (
                    expression(group_expr, context)
                    == "accuracy-nightly-disabled-schedule-42"
                )
            else:
                assert expression(group_expr, context) == f"accuracy-nightly-{version}"
            assert not expression(dispatch["if"], context)
    for workflow_ref, target, version in (
        ("refs/heads/main", "releases/v0.34.0", "v0.34.0"),
        ("refs/heads/main", "refs/heads/releases/v0.34.0", "v0.34.0"),
        ("refs/heads/releases/v0.34.0", "main", "main"),
        ("refs/heads/releases/v0.34.0", "refs/heads/main", "main"),
        ("refs/heads/releases/v0.34.0", "v0.34.0", "v0.34.0"),
    ):
        override_ctx = {
            "github.event_name": "workflow_dispatch",
            "github.ref": workflow_ref,
            "inputs.target_ref": target,
            "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
        }
        assert expression(wf["env"]["NIGHTLY_VERSION"], override_ctx) == version
        assert expression(group_expr, override_ctx) == f"accuracy-nightly-{version}"
    dev_ctx = {
        "github.event_name": "workflow_dispatch",
        "github.ref_type": "branch",
        "github.ref": "refs/heads/ci/deepseek-v41-forward-perf",
        "github.ref_name": "ci/deepseek-v41-forward-perf",
        "inputs.target_ref": "",
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
    }
    assert (
        expression(group_expr, dev_ctx)
        == "accuracy-nightly-dev-ci/deepseek-v41-forward-perf"
    )
    branch_same_name_ctx = {
        "github.event_name": "workflow_dispatch",
        "github.ref_type": "branch",
        "github.ref": "refs/heads/v1.0.0",
        "github.ref_name": "v1.0.0",
        "inputs.target_ref": "",
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
    }
    assert expression(group_expr, branch_same_name_ctx) == "accuracy-nightly-dev-v1.0.0"
    release_dev_ctx = {
        **dev_ctx,
        "github.ref": "refs/heads/releases/v0.35.0",
        "github.ref_name": "releases/v0.35.0",
    }
    assert (
        expression(group_expr, release_dev_ctx)
        == "accuracy-nightly-dev-releases/v0.35.0"
    )
    tag_ctx = {
        "github.event_name": "workflow_dispatch",
        "github.ref_type": "tag",
        "github.ref": "refs/tags/v1.0.0",
        "github.ref_name": "v1.0.0",
        "inputs.target_ref": "",
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
    }
    assert expression(group_expr, tag_ctx) == "accuracy-nightly-main"
    assert (
        expression(group_expr, {**tag_ctx, "inputs.target_ref": "releases/v0.34.0"})
        == "accuracy-nightly-v0.34.0"
    )
    for target, expected_group in (
        ("releases/v0.34.0", "accuracy-nightly-v0.34.0"),
        ("main", "accuracy-nightly-main"),
    ):
        dev_override_ctx = {**dev_ctx, "inputs.target_ref": target}
        assert expression(group_expr, dev_override_ctx) == expected_group
    assert dispatch["permissions"] == {"actions": "write"}
    assert "--ref releases/v0.34.0" in dispatch["steps"][0]["run"]
    for consumer in ("build", "recipe-light-perf", "recipe-model-sanity"):
        assert (
            jobs[consumer]["with"]["runtime_version"]
            == "${{ needs.select.outputs.version }}"
        )
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_VERSION"]
        == "${{ needs.select.outputs.version }}"
    )


def test_recipe_model_sanity_runs_two_way_parallel():
    recipe = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    assert recipe["strategy"]["max-parallel"] == 2


def test_nightly_public_summary_exports_safe_image_digest_and_versions(tmp_path):
    steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    publish = next(step for step in steps if step.get("id") == "publish")
    private_dir = tmp_path / "private"
    (private_dir / "results").mkdir(parents=True)
    digest = "@sha256:" + "b" * 64
    (private_dir / "runtime-fingerprint.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "install_mode": "prebuilt_image",
                "runtime_image_digest": digest,
                "versions": {
                    "vllm": "0.10.2+sail",
                    "vllm_sail": "0.34.0.dev1",
                    "torch": "2.13.0",
                },
            }
        ),
        encoding="utf-8",
    )
    job_summary = tmp_path / "job-summary.md"
    subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "success",
            "RETENTION_OUTCOME": "success",
            "RETENTION": "retained",
            "MODEL_KEY": "glm-5.3",
            "TIER": "model_sanity",
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(job_summary),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    public = json.loads((tmp_path / "summary.json").read_text())
    assert public["install_mode"] == "prebuilt_image"
    assert public["runtime_image_digest"] == digest
    assert public["runtime_versions"] == {
        "vllm": "0.10.2+sail",
        "vllm_sail": "0.34.0.dev1",
        "torch": "2.13.0",
    }
    summary_text = job_summary.read_text()
    assert digest in summary_text
    assert "vllm=`0.10.2+sail`" in summary_text
    assert "vllm_sail=`0.34.0.dev1`" in summary_text

    # Unsafe domain/IP/path values (including PEP 440 dotted local suffixes)
    # in runtime-fingerprint.json must be dropped.
    (private_dir / "runtime-fingerprint.json").write_text(
        json.dumps(
            {
                "install_mode": "evil",
                "runtime_image_digest": "private.internal/repo" + digest,
                "versions": {
                    "vllm": "0.10.2+registry.internal",
                    "vllm_sail": "0.1.0",
                    "torch": "2.13.0+10.1.2.3",
                },
            }
        ),
        encoding="utf-8",
    )
    out2 = tmp_path / "out2"
    out2.mkdir()
    summary2 = tmp_path / "job-summary-2.md"
    subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "success",
            "RETENTION_OUTCOME": "success",
            "RETENTION": "retained",
            "MODEL_KEY": "glm-5.3",
            "TIER": "model_sanity",
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(out2),
            "GITHUB_STEP_SUMMARY": str(summary2),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    public2 = json.loads((out2 / "summary.json").read_text())
    assert "install_mode" not in public2
    assert "runtime_image_digest" not in public2
    assert public2["runtime_versions"] == {"vllm_sail": "0.1.0"}
    combined = (out2 / "summary.json").read_text() + summary2.read_text()
    assert "private.internal" not in combined
    assert "registry.internal" not in combined
    assert "10.1.2.3" not in combined


@pytest.mark.parametrize(
    "leaf_name,pr_mode,tier,build_run,allowed",
    [
        ("_ppu-recipe-model-sanity.yaml", "false", "model_sanity", "101", True),
        ("_ppu-recipe-model-sanity.yaml", "false", "model_sanity", "100", False),
        ("_ppu-recipe-fast-sanity.yaml", "false", "fast_sanity", "100", False),
        ("_ppu-recipe-fast-sanity.yaml", "true", "fast_sanity", "100", True),
        ("_ppu-recipe-model-sanity.yaml", "true", "model_sanity", "101", False),
    ],
)
def test_recipe_workflow_refuses_arbitrary_wheel_run(
    tmp_path, leaf_name, pr_mode, tier, build_run, allowed
):
    prepare = workflow(leaf_name)["jobs"]["prepare"]
    select = next(step for step in prepare["steps"] if step.get("id") == "select")
    selector = tmp_path / "scripts/ci/ppu_e2e_select.py"
    selector.parent.mkdir(parents=True)
    selector.write_text("print('recipe_matrix={\"include\":[]}')\n")
    output = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", select["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "TIER": tier,
            "PR_MODE": pr_mode,
            "BUILD_RUN_ID": build_run,
            "GITHUB_RUN_ID": "101",
            "GITHUB_OUTPUT": str(output),
            "MODELS": "",
            "SELECTED_MATRIX": "",
        },
    )
    assert (result.returncode == 0) is allowed
    assert output.exists() is allowed


@pytest.mark.parametrize(
    "leaf_name,tier",
    [
        ("_ppu-recipe-fast-sanity.yaml", "fast_sanity"),
        ("_ppu-recipe-model-sanity.yaml", "model_sanity"),
    ],
)
@pytest.mark.parametrize("exit_code,status", [(0, "pass"), (3, "fail")])
@pytest.mark.parametrize(
    "retention_case",
    [
        "configured",
        "shared_root",
        "writable_root",
        "public_subtree",
        "unset",
        "empty",
        "copy_error",
        "retry",
        "unsafe_source",
        "ephemeral",
    ],
)
def test_recipe_retention_and_publication(
    tmp_path, leaf_name, tier, exit_code, status, retention_case
):
    config = workflow(leaf_name)
    steps = config["jobs"]["sanity"]["steps"]
    runtime = next(step for step in steps if step.get("id") == "recipe")
    retain = next(step for step in steps if step.get("id") == "retain")
    publish = next(step for step in steps if step.get("id") == "publish")
    upload = next(
        step for step in steps if step.get("uses") == "actions/upload-artifact@v4"
    )
    assert upload["with"]["path"] == "${{ steps.runtime.outputs.public }}/summary.json"
    assert steps.index(runtime) < steps.index(retain) < steps.index(publish)
    assert "steps.runtime.outcome == 'success'" in retain["if"]
    if tier == "model_sanity":
        assert (
            "steps.verify-trusted.outcome == 'success'" in retain["if"]
            and "steps.tools.outcome == 'success'" in retain["if"]
        )
    if tier == "model_sanity":
        light_perf = config[True]["workflow_call"]["inputs"]["light_perf"]
        assert light_perf["type"] == "boolean"
        assert light_perf["default"] is False
        context = {"inputs.light_perf": light_perf["default"]}
        assert expression(retain["env"]["TIER"], context) == tier
        assert (
            expression(retain["env"]["TIER"], {"inputs.light_perf": True})
            == "light_perf"
        )
    else:
        assert retain["env"]["TIER"] == tier
    assert all(
        "PPU_CI_PRIVATE_RESULTS_ROOT" not in step.get("env", {}) for step in steps
    )
    assert (
        not {"PPU_CI_HF_HOME", "GSM8K_DATASET_PATH", "PPU_CI_DG_CACHE_DIR"}
        & runtime["env"].keys()
    )

    private_dir, public_dir = tmp_path / "private", tmp_path / "public"
    private_dir.mkdir()
    public_dir.mkdir()
    runner_temp = tmp_path / "runner-temp"
    retention_root = (
        runner_temp if retention_case == "ephemeral" else tmp_path
    ) / "mock-intranet-retention"
    retention_root.mkdir(parents=True)
    retention_root.chmod(
        {"shared_root": 0o755, "writable_root": 0o777}.get(retention_case, 0o700)
    )
    if retention_case in {"shared_root", "public_subtree"}:
        subtree = retention_root / "vllm-sail"
        subtree.mkdir()
        subtree.chmod(0o700 if retention_case == "shared_root" else 0o755)
    attempt_dir = retention_root / "vllm-sail" / "101-2" / tier
    retained_dir = attempt_dir / "glm-5.3"
    if retention_case == "retry":
        for directory in (
            retention_root / "vllm-sail",
            attempt_dir.parent,
            attempt_dir,
            retained_dir,
        ):
            directory.mkdir(mode=0o700)
        (retained_dir / "index.json").write_text("original index")
    job_summary = tmp_path / "job-summary.md"
    private_summary = {
        "path": str(retention_root),
        "accuracy": {
            "score": 0.96,
            "num": 1319,
            "expected_num": 1319,
            "golden_score": 0.97,
            "minimum_score": 0.95,
            "maximum_score": 0.99,
            "within_band": True,
            "error": "synthetic-private-error",
            "per_question": {
                "status": "baseline_established",
                "source_file": "synthetic-private-review.jsonl",
            },
        },
        "micro_e2e_passed": exit_code == 0,
        "bench": {"c1": {"status": "synthetic-private-bench"}},
        "timings": {
            "queue_s": 1,
            "cold_start_s": 2.5,
            "eval_s": "synthetic-private-timing",
            "bench_s": False,
            "nonstream_s": float("nan"),
            "stream_s": 0.25,
            "extra_s": 9999,
        },
    }
    if tier == "model_sanity":
        private_summary["timings"] = {
            "queue_s": 2.5,
            "cold_start_s": 10,
            "eval_s": str(retention_root),
            "bench_s": -1,
            "private": str(retention_root),
        }

    assert runtime["uses"] == EXPECTED_CLUSTER_RUN_USES
    assert runtime["with"]["namespace"] == "ppu-sched"
    assert "ZW-M890P" in runtime["with"]["node_selector"]
    assert runtime["with"]["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
    collect = next(
        step
        for step in steps
        if step.get("name") == "Collect and validate K8s pod artifacts"
    )
    assert steps.index(runtime) < steps.index(collect) < steps.index(retain)
    import base64
    import io
    import tarfile

    buf = io.BytesIO()
    files_to_pack = {
        "results/summary.json": (json.dumps(private_summary) + "\n").encode("utf-8"),
        "provenance.json": b"private provenance",
        "runtime-fingerprint.json": b"{}",
    }
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_name, payload in files_to_pack.items():
            ti = tarfile.TarInfo(name=rel_name)
            ti.size = len(payload)
            ti.mode = 0o600
            tf.addfile(ti, io.BytesIO(payload))
    raw_tar = buf.getvalue()
    nonce = "0123456789abcdef0123456789abcdef"
    digest = hashlib.sha256(raw_tar).hexdigest()
    b64 = base64.b64encode(raw_tar).decode("ascii")
    chunks = [b64[i : i + 76] for i in range(0, len(b64), 76)]
    bundle_lines = [
        f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={digest} bytes={len(raw_tar)}",
        *[
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}"
            for idx, chunk in enumerate(chunks)
        ],
        f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}",
    ]

    k8s_log_dir = tmp_path / "k8s_logs"
    (k8s_log_dir / "_setup").mkdir(parents=True)
    (k8s_log_dir / "job-1").mkdir(parents=True)
    (k8s_log_dir / "_setup" / "setup-101-2.log").write_text(
        "synthetic-private-stdout\n", encoding="utf-8"
    )
    (k8s_log_dir / "job-1" / "stage.log").write_text(
        "synthetic-private-stderr\n", encoding="utf-8"
    )
    (k8s_log_dir / "job-1" / "monitor.log").write_text(
        f"[worker-0] {retention_root}\n" + "\n".join(bundle_lines) + "\n",
        encoding="utf-8",
    )
    collect_result = subprocess.run(
        ["bash", "-e", "-c", collect["run"]],
        env={
            **os.environ,
            "TRUSTED_DIR": str(ROOT),
            "TIER": tier,
            "ARTIFACT_MODE": "recipe-sanity",
            "ART_NONCE": nonce,
            "WORKER_OUTCOME": "failure" if exit_code else "success",
            "PPU_CI_ARTIFACT_DIR": str(private_dir),
            "LOG_DIR": str(k8s_log_dir),
            "JOB_NAME": "job-1",
        },
        capture_output=True,
        text=True,
    )
    assert collect_result.returncode == 0, collect_result.stderr
    assert (private_dir / "launcher.log").read_text().splitlines() == [
        "synthetic-private-stdout",
        "synthetic-private-stderr",
    ]
    results_dir = private_dir / "results"
    (private_dir / "provenance.json").unlink(missing_ok=True)
    if retention_case == "unsafe_source":
        (private_dir / "provenance.json").symlink_to(results_dir / "summary.json")
    elif retention_case != "copy_error":
        (private_dir / "provenance.json").write_text("private provenance")
    retained_sources = {
        "summary.json": results_dir / "summary.json",
        "runtime-fingerprint.json": private_dir / "runtime-fingerprint.json",
        "provenance.json": private_dir / "provenance.json",
        "launcher.log": private_dir / "launcher.log",
    }
    if tier == "model_sanity":
        per_question = results_dir / "gsm8k_per_question.jsonl"
        per_question.write_text("private scores")
        retained_sources[per_question.name] = per_question
    (private_dir / "summary.json").write_text('{"accuracy":{"score":0.01}}')
    runtime_log = private_dir / "runtime.log"
    runtime_log.write_text(f"{retention_root}\n")
    retained_sources[runtime_log.name] = runtime_log
    phase_file = private_dir / "recipe-phase.txt"
    phase_file.write_text("micro_e2e\n" if tier == "model_sanity" else "chat_probe\n")
    retained_sources[phase_file.name] = phase_file
    (private_dir / "unlisted.log").write_text("not on the retention allowlist")
    outputs = tmp_path / "retention-output"
    retention_env = os.environ.copy()
    if retention_case == "unset":
        retention_env.pop("PPU_CI_PRIVATE_RESULTS_ROOT", None)
    else:
        retention_env["PPU_CI_PRIVATE_RESULTS_ROOT"] = (
            "" if retention_case == "empty" else str(retention_root)
        )
    retain_result = subprocess.run(
        ["bash", "-e", "-c", retain["run"]],
        env={
            **retention_env,
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "PPU_CI_TRUSTED_HOST_DIR": str(ROOT),
            "PPU_CI_SOURCE_SHA": "a" * 40,
            "PPU_CI_ARTIFACT_DIR": str(private_dir),
            "TIER": tier,
            "MODEL_KEY": "glm-5.3",
            "RECIPE_OUTCOME": "failure" if exit_code else "success",
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
            "GITHUB_RUN_ID": "101",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_OUTPUT": str(outputs),
        },
        capture_output=True,
        text=True,
    )
    expected_retention = {
        "configured": "retained",
        "shared_root": "retained",
        "unset": "not_configured",
        "empty": "not_configured",
    }.get(
        retention_case,
        "retained" if retention_case == "copy_error" and exit_code else "failed",
    )
    retention = outputs.read_text().removeprefix("retention=").strip()
    assert retention == expected_retention
    expected_error = expected_retention == "failed"
    assert retain_result.returncode == int(expected_error)
    assert retain_result.stderr == ""
    if expected_retention == "retained":
        if retention_case == "copy_error":
            del retained_sources["provenance.json"]
        assert {
            file.name for file in retained_dir.iterdir()
        } == retained_sources.keys() | {"index.json"}
        assert json.loads((retained_dir / "index.json").read_text()) == {
            "checkout_sha": "a" * 40,
            "tier": tier,
            "model_key": "glm-5.3",
            "run_id": "101",
            "attempt": "2",
            "files": {
                name: hashlib.sha256(source.read_bytes()).hexdigest()
                for name, source in retained_sources.items()
            },
        }
        for entry in retention_root.rglob("*"):
            assert stat.S_IMODE(entry.stat().st_mode) == (
                0o700 if entry.is_dir() else 0o600
            )
        for name, source in retained_sources.items():
            assert (retained_dir / name).read_bytes() == source.read_bytes()
    elif retention_case == "retry":
        assert (retained_dir / "index.json").read_text() == "original index"
    else:
        assert not retained_dir.exists()
    assert not list(retention_root.rglob(".staging-*"))
    if expected_retention == "not_configured":
        assert (
            retain_result.stdout
            == "::warning::private results retention not configured\n"
        )
    else:
        assert retain_result.stdout == ""

    publish_result = subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "failure" if exit_code else "success",
            "RETENTION_OUTCOME": "failure" if retain_result.returncode else "success",
            "RETENTION": retention,
            "MODEL_KEY": "glm-5.3",
            "TIER": tier,
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "PPU_CI_TRUSTED_HOST_DIR": str(ROOT),
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(public_dir),
            "GITHUB_STEP_SUMMARY": str(job_summary),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    if expected_error:
        status = "fail"
    public_summary = (public_dir / "summary.json").read_text()
    reason = (
        {"model_sanity": "micro_e2e_failed", "fast_sanity": "chat_probe_failed"}[tier]
        if exit_code
        else "not_applicable"
    )
    assert publish_result.stdout == (
        f"Recipe sanity: {status}\nretention: {retention}\nfailure_reason: {reason}\n"
    )
    assert not publish_result.stderr
    expected_public = {
        "status": status,
        "retention": retention,
        "failure_reason": reason,
    }
    if tier == "model_sanity":
        micro_e2e = "fail" if exit_code else "pass"
        expected_public.update(
            model_key="glm-5.3",
            gsm8k={
                "score": 0.96,
                "evaluated_samples": 1319,
                "expected_samples": 1319,
                "golden_score": 0.97,
                "minimum_score": 0.95,
                "maximum_score": 0.99,
                "gate": "pass",
            },
            timings={
                "queue_s": 2.5,
                "cold_start_s": 10,
                "eval_s": None,
                "bench_s": None,
            },
            baseline_completeness="baseline_established",
            micro_e2e=micro_e2e,
        )
        assert f"**Result:** {status}" in job_summary.read_text()
        assert f"**Private retention:** {retention}" in job_summary.read_text()
        assert f"**Recipe failure reason:** {reason}" in job_summary.read_text()
        assert "96.00% (golden: 97.00%)" in job_summary.read_text()
        assert "1319 / 1319" in job_summary.read_text()
        assert "min: 95.00%, max: 99.00%" in job_summary.read_text()
        assert f"**Micro-E2E:** {micro_e2e}" in job_summary.read_text()
    else:
        expected_public["timings"] = {
            "queue_s": 1,
            "cold_start_s": 2.5,
            "eval_s": None,
            "bench_s": None,
            "nonstream_s": None,
            "stream_s": 0.25,
        }
        assert job_summary.read_text() == (
            publish_result.stdout + "queue_s: 1\ncold_start_s: 2.5\nstream_s: 0.25\n"
        )
    assert json.loads(public_summary) == expected_public
    for public_output in (
        retain_result.stdout + retain_result.stderr + publish_result.stdout,
        job_summary.read_text(),
        public_summary,
    ):
        assert str(retention_root) not in public_output
        assert "mock-intranet-retention" not in public_output
        assert "synthetic-private-" not in public_output


@pytest.mark.parametrize(
    "tier,server_label,error,reason",
    [
        ("fast_sanity", None, None, "runtime_setup_failed"),
        (
            "model_sanity",
            "model_sanity",
            "The size of tensor a (2) must match the size of tensor b (4)"
            " at non-singleton dimension 1",
            "mla_metadata_shape_mismatch",
        ),
        (
            "model_sanity",
            "model_sanity",
            "The expanded size of the tensor (2) must match the existing size (4)"
            " at non-singleton dimension 1. Target sizes: [313, 2]. Tensor sizes: [630, 4]",
            "mla_metadata_shape_mismatch",
        ),
    ],
)
def test_failed_recipe_retains_logs_without_summary(
    tmp_path, tier, server_label, error, reason
):
    leaf = f"_ppu-recipe-{tier.replace('_', '-')}.yaml"
    steps = workflow(leaf)["jobs"]["sanity"]["steps"]
    retain = next(step for step in steps if step.get("id") == "retain")
    publish = next(step for step in steps if step.get("id") == "publish")
    private_dir = tmp_path / "private"
    private_dir.mkdir()
    retention_root = tmp_path / "synthetic-private-retention"
    retention_root.mkdir(mode=0o700)
    logs = {"launcher.log": f"synthetic-private-launcher {retention_root}\n"}
    if server_label:
        (private_dir / "results").mkdir()
        logs["runtime.log"] = f"synthetic-private-runtime {retention_root}\n"
        logs["recipe-phase.txt"] = "server_startup\n"
        logs[f"results/vllm_serve_{server_label}.log"] = (
            f'File "{retention_root}/mla_indexer.py", line 315\n'
            "    self.scheduler_metadata_buffer.copy_(schedule_metadata)\n"
            f"RuntimeError: {error}\n"
        )
    for name, content in logs.items():
        (private_dir / name).write_text(content)
    outputs = tmp_path / "retention-output"
    summary = tmp_path / "job-summary.md"
    env = {
        **os.environ,
        "PPU_CI_SOURCE_DIR": str(ROOT),
        "PPU_CI_TRUSTED_HOST_DIR": str(ROOT),
        "PPU_CI_SOURCE_SHA": "a" * 40,
        "PPU_CI_ARTIFACT_DIR": str(private_dir),
        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retention_root),
        "TIER": tier,
        "MODEL_KEY": "test-model",
        "RUNNER_TEMP": str(tmp_path / "runner-temp"),
        "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
        "GITHUB_RUN_ID": "101",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(outputs),
        "RECIPE_OUTCOME": "failure",
    }
    retained = subprocess.run(
        ["bash", "-e", "-c", retain["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert outputs.read_text() == "retention=retained\n"
    destination = retention_root / "vllm-sail" / "101-2" / tier / "test-model"
    index = json.loads((destination / "index.json").read_text())
    assert index["files"] == {
        Path(name).name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in logs.items()
    }
    assert not (destination / "summary.json").exists()
    for name, value in logs.items():
        assert (destination / Path(name).name).read_text() == value
    published = subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **env,
            "RETENTION_OUTCOME": "success",
            "RETENTION": "retained",
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    public_json = (tmp_path / "summary.json").read_text()
    assert json.loads(public_json)["failure_reason"] == reason
    assert json.loads(public_json)["status"] == "fail"
    assert f"failure_reason: {reason}" in published.stdout
    assert reason in summary.read_text()
    assert "synthetic-private-" not in (
        retained.stdout
        + retained.stderr
        + published.stdout
        + published.stderr
        + public_json
        + summary.read_text()
    )


@pytest.mark.parametrize(
    "private_summary",
    [
        None,
        b'{"token":"synthetic-private-value"',
        b"\xffsynthetic-private-value",
        b'{"accuracy":{"score":NaN,"num":true,"expected_num":1319.5,'
        b'"within_band":"pass","golden_score":"synthetic-private-value",'
        b'"per_question":{"status":"synthetic-private-value"}},'
        b'"micro_e2e_passed":"pass"}',
    ],
)
def test_nightly_public_summary_drops_missing_and_unsafe_metrics(
    tmp_path, private_summary
):
    steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    publish = next(step for step in steps if step.get("id") == "publish")
    private_dir = tmp_path / "private"
    results_dir = private_dir / "results"
    results_dir.mkdir(parents=True)
    if private_summary is not None:
        (results_dir / "summary.json").write_bytes(private_summary)
    job_summary = tmp_path / "job-summary.md"
    result = subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "failure",
            "RETENTION_OUTCOME": "failure",
            "RETENTION": "failed",
            "MODEL_KEY": "deepseek-v4-flash",
            "TIER": "model_sanity",
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(job_summary),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    public_summary = (tmp_path / "summary.json").read_text()
    public = json.loads(public_summary)
    assert public["status"] == "fail"
    assert public["model_key"] == "deepseek-v4-flash"
    assert public["micro_e2e"] == public["baseline_completeness"] == "not_available"
    assert public["gsm8k"].pop("gate") == "not_available"
    assert all(value is None for value in public["gsm8k"].values())
    assert "synthetic-private-value" not in (
        result.stdout + result.stderr + job_summary.read_text() + public_summary
    )


def test_runtime_workflows_use_the_checked_in_docker_wrapper():
    pin = workflow("_ppu-pin-ut.yaml")["jobs"]["pin-unit-tests"]
    model = workflow("_ppu-model-tests.yaml")["jobs"]["e2e"]
    pin_step = next(
        step for step in pin["steps"] if step.get("uses") == EXPECTED_CLUSTER_RUN_USES
    )
    model_step = next(
        step for step in model["steps"] if step.get("uses") == EXPECTED_CLUSTER_RUN_USES
    )
    assert 'ppu_k8s_pod_entrypoint.sh" pin-ut' in pin_step["with"]["command"]
    assert pin_step["env"]["PPU_CI_DEVICE_COUNT"] == "1"
    assert "PPU_RUNTIME_IMAGE" not in pin_step["env"]
    assert pin_step["env"]["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
    assert 'ppu_k8s_pod_entrypoint.sh" model-test' in model_step["with"]["command"]
    assert model_step["env"]["PPU_CI_DEVICE_COUNT"] == "${{ matrix.model.ppu_count }}"
    # Smoke cases keep their parallelism inside one process, so the tensor
    # parallel size is the card count they asked for.
    assert model_step["env"]["TP_SIZE"] == "${{ matrix.model.ppu_count }}"
    assert model_step["env"]["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
    assert (
        pin_step["env"]["SAIL_K8S_SOURCE_REL"]
        == "${{ steps.runtime.outputs.source_rel }}"
    )
    assert (
        model_step["env"]["SAIL_K8S_SOURCE_REL"]
        == "${{ steps.runtime.outputs.source_rel }}"
    )
    assert model_step["env"]["MODEL_ID"] == "${{ matrix.model.model_id }}"
    assert "MODEL_PATH" not in model_step["env"]
    assert "ppu-scheduler-action" not in (WORKFLOWS / "_ppu-pin-ut.yaml").read_text()
    assert (
        "ppu-scheduler-action" not in (WORKFLOWS / "_ppu-model-tests.yaml").read_text()
    )
    kperf = workflow("_ppu-kernel-perf.yaml")["jobs"]["kernel-perf"]
    kperf_step = next(
        step
        for step in kperf["steps"]
        if "ppu_runtime_container.sh" in step.get("run", "")
    )
    assert (
        kperf_step["run"]
        == 'bash "${PPU_CI_SOURCE_DIR}/scripts/ci/ppu_runtime_container.sh" kernel-perf'
    )
    assert kperf_step["env"]["PPU_CI_DEVICE_COUNT"] == "8"
    assert kperf_step["env"]["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
    assert kperf_step["env"]["PPU_CI_WHEEL_SOURCE_SHA"] == (
        "${{ inputs.wheel_source_sha }}"
    )
    assert kperf_step["env"]["SUITE"] == "kernel"
    assert (
        kperf_step["env"]["PPU_CI_SOURCE_DIR"] == "${{ steps.runtime.outputs.source }}"
    )
    assert (
        "ppu-scheduler-action" not in (WORKFLOWS / "_ppu-kernel-perf.yaml").read_text()
    )


@pytest.mark.parametrize(
    "name,job_id,mode",
    [
        ("_ppu-pin-ut.yaml", "pin-unit-tests", "pin-ut"),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse", "upstream-reuse"),
    ],
)
def test_ut_and_reuse_leaves_prepare_verified_upstream_source(name, job_id, mode):
    job = workflow(name)["jobs"][job_id]
    source = checkouts(job)[2]
    assert source["with"] == {
        "repository": "vllm-project/vllm",
        "ref": "${{ steps.upstream.outputs.ref }}",
        "path": "${{ steps.runtime.outputs.upstream_rel }}",
        "persist-credentials": False,
    }
    verify = job["steps"][job["steps"].index(source) + 1]
    assert verify["env"]["EXPECTED_SHA"] == source["with"]["ref"]
    assert verify["env"]["UPSTREAM_DIR"] == "${{ steps.runtime.outputs.upstream }}"
    assert 'rev-parse HEAD)" = "$EXPECTED_SHA"' in verify["run"]
    runtime = next(
        step for step in job["steps"] if step.get("uses") == EXPECTED_CLUSTER_RUN_USES
    )
    assert (
        runtime["env"]["SAIL_K8S_UPSTREAM_REL"]
        == "${{ steps.runtime.outputs.upstream_rel }}"
    )
    assert f'ppu_k8s_pod_entrypoint.sh" {mode}' in runtime["with"]["command"]


def test_upstream_reuse_only_runs_in_the_authorized_pipeline():
    texts = {path.name: path.read_text() for path in WORKFLOWS.glob("*.y*ml")}
    callers = {
        name for name, text in texts.items() if "_ppu-upstream-reuse.yaml" in text
    }
    assert callers == {"ppu-build-and-test.yaml"}
    runners = {
        name
        for name, text in texts.items()
        if "tests/upstream_reuse" in text
        or 'ppu_runtime_container.sh" upstream-reuse' in text
        or 'ppu_k8s_pod_entrypoint.sh" upstream-reuse' in text
    }
    assert runners == {"_ppu-upstream-reuse.yaml"}


def test_upstream_reuse_leaf_uses_exact_pin_and_dual_source_identity():
    config = workflow("_ppu-upstream-reuse.yaml")
    assert set(config[True]) == {"workflow_call"}
    assert set(config[True]["workflow_call"]["inputs"]) == {
        "pr_mode",
        "pr_head_sha",
        "build_run_id",
        "wheel_source_sha",
    }
    assert set(config["jobs"]) == {"upstream-reuse"}
    job = config["jobs"]["upstream-reuse"]
    assert job["runs-on"] == "sail-cluster"
    assert job["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}
    assert "strategy" not in job
    assert "GIT_CONFIG_GLOBAL" not in job["steps"][0]["run"]
    assert "mktemp" in job["steps"][0]["run"]
    upstream = checkouts(job)[2]
    assert upstream["with"] == {
        "repository": "vllm-project/vllm",
        "ref": "${{ steps.upstream.outputs.ref }}",
        "path": "${{ steps.runtime.outputs.upstream_rel }}",
        "persist-credentials": False,
    }
    verify = job["steps"][job["steps"].index(upstream) + 1]
    assert verify["env"]["EXPECTED_SHA"] == upstream["with"]["ref"]
    assert "rev-parse HEAD" in verify["run"]
    runtime = next(
        s for s in job["steps"] if s.get("uses") == EXPECTED_CLUSTER_RUN_USES
    )
    assert runtime["with"]["namespace"] == "ppu-sched"
    assert runtime["with"]["node_selector"] == "board-type=ZW-M890P"
    assert runtime["with"]["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
    assert 'ppu_k8s_pod_entrypoint.sh" upstream-reuse' in runtime["with"]["command"]
    assert runtime["env"]["PPU_CI_DEVICE_COUNT"] == "1"
    assert (
        runtime["env"]["SAIL_K8S_UPSTREAM_REL"]
        == "${{ steps.runtime.outputs.upstream_rel }}"
    )
    assert runtime["env"]["PPU_CI_SOURCE_SHA"] == EXPECTED_SHA
    assert runtime["env"]["PPU_CI_WHEEL_SOURCE_SHA"] == (
        "${{ inputs.wheel_source_sha || inputs.pr_head_sha || github.sha }}"
    )
    assert runtime["env"]["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
    assert not any("TOKEN" in key or "IMAGE" in key for key in runtime["env"])
    download = next(
        s for s in job["steps"] if s.get("uses") == "actions/download-artifact@v4"
    )
    assert download["with"]["run-id"] == "${{ inputs.build_run_id }}"
    assert download["with"]["name"] == "ppu-wheels-${{ inputs.build_run_id }}"
    upload = next(
        s for s in job["steps"] if s.get("uses") == "actions/upload-artifact@v4"
    )
    assert upload["if"] == "always()"
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert "github.run_attempt" in upload["with"]["name"]
    jobs = workflow("ppu-build-and-test.yaml")["jobs"]
    runtime_ok = "needs.runtime-image.result == 'success' &&"
    assert jobs["upstream-reuse"]["if"] == (
        jobs["pin-unit-tests"]["if"]
        .replace(" !inputs.upstream_reuse_only &&", "")
        .replace(
            runtime_ok,
            runtime_ok + " needs.runtime-image.outputs.upstream_reuse == 'true' &&",
        )
    )


@pytest.mark.parametrize(
    "upstream_sha,count,missing_cache,accepted",
    [
        ("b" * 40, "1", None, True),
        ("c" * 40, "1", None, False),
        ("b" * 40, "2", None, False),
        ("b" * 40, "0", None, False),
        ("b" * 40, "1", "hub", False),
        ("b" * 40, "1", "checkpoints", False),
    ],
)
def test_upstream_reuse_container_mounts_pin_readonly_without_host_sdk_or_token(
    tmp_path, upstream_sha, count, missing_cache, accepted
):
    source, upstream, wheels, artifacts, binaries = [
        tmp_path / name for name in ("source", "upstream", "wheels", "artifacts", "bin")
    ]
    for directory in (source, upstream, wheels, artifacts, binaries):
        directory.mkdir()
    (source / ".github").mkdir()
    (source / ".github/vllm-main-verified.commit").write_text("b" * 40 + "\n")
    (source / "scripts/ci").mkdir(parents=True)
    (source / "scripts/ci/ppu_runtime_image.sh").write_text(
        (ROOT / "scripts/ci/ppu_runtime_image.sh").read_text()
    )
    (upstream / "vllm").mkdir()
    (upstream / "vllm/__init__.py").write_text("")
    hf_home = tmp_path / "hf_cache"
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / "opt-125m"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_type":"opt"}')
    snapshots = hf_home / "hub/models--facebook--opt-125m/snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / "main").symlink_to(
        os.path.relpath(checkpoint, snapshots), target_is_directory=True
    )
    commands = {
        "git": (
            "import os,sys\n"
            "print(os.environ['UPSTREAM_SHA'] if sys.argv[sys.argv.index('-C')+1].endswith('/upstream') "
            "else 'a'*40)\n"
        ),
        "flock": "pass\n",
        "docker": (
            "import json,os,sys\n"
            "with open(os.environ['DOCKER_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
            "if sys.argv[1:3] == ['image','inspect']: print('sha256:'+'d'*64)\n"
        ),
    }
    for name, body in commands.items():
        path = binaries / name
        path.write_text(f"#!{sys.executable}\n" + body)
        path.chmod(0o755)
    log = tmp_path / "docker.jsonl"
    env = {
        **os.environ,
        "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
        "PPU_CI_SOURCE_DIR": str(source),
        "PPU_CI_SOURCE_SHA": "a" * 40,
        "PPU_CI_UPSTREAM_DIR": str(upstream),
        "PPU_CI_WHEELS_DIR": str(wheels),
        "PPU_CI_ARTIFACT_DIR": str(artifacts),
        "PPU_CI_DEVICE_COUNT": count,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "true",
        "PPU_CI_WHEEL_SOURCE_SHA": "e" * 40,
        "PPU_CI_RUNTIME_IMAGE": "runner-configured",
        "HF_HOME": str(hf_home / "missing" if missing_cache == "hub" else hf_home),
        "PPU_CI_REUSE_CHECKPOINT_ROOT": str(
            checkpoint_root / "missing"
            if missing_cache == "checkpoints"
            else checkpoint_root
        ),
        "GITHUB_TOKEN": "never-pass-this-token",
        "UPSTREAM_SHA": upstream_sha,
        "DOCKER_LOG": str(log),
    }
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_container.sh"), "upstream-reuse"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is accepted, result.stderr
    calls = (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )
    creates = [call for call in calls if call[0] == "create"]
    if not accepted:
        assert not creates
        return
    args = creates[0]
    assert f"type=bind,source={upstream},target=/upstream,readonly" in args
    assert f"type=bind,source={source},target=/source,readonly" in args
    assert f"type=bind,source={wheels},target=/wheels,readonly" in args
    assert f"type=bind,source={artifacts},target=/artifacts" in args
    assert f"type=bind,source={hf_home},target={hf_home},readonly" in args
    assert (
        f"type=bind,source={checkpoint_root},target={checkpoint_root},readonly" in args
    )
    assert not Path(os.readlink(snapshots / "main")).is_absolute()
    assert (snapshots / "main/config.json").is_file()
    assert (snapshots / "main").resolve() == checkpoint
    assert "HF_HOME=" + str(hf_home) in args
    assert "HF_HUB_CACHE=" + str(hf_home / "hub") in args
    assert "HUGGINGFACE_HUB_CACHE=" + str(hf_home / "hub") in args
    assert "TRANSFORMERS_CACHE=" + str(hf_home / "hub") in args
    assert "HF_MODULES_CACHE=/tmp/hf-modules" in args
    assert "HF_HUB_OFFLINE=1" in args
    assert "TRANSFORMERS_OFFLINE=1" in args
    assert "REUSE_CHECKPOINT_ROOT=" + str(checkpoint_root) in args
    assert "TESTED_SAIL_COMMIT=" + "a" * 40 in args
    assert "EXPECTED_SAIL_COMMIT=" + "e" * 40 in args
    assert "EXPECTED_VLLM_COMMIT=" + "b" * 40 in args
    assert "VLLM_SOURCE_ROOT=/upstream" in args
    assert args[-1] == "/source/scripts/ci/ppu_upstream_reuse.sh"
    assert "--ipc=host" in args
    assert sum(arg.startswith("--device=/dev/alixpu_ppu") for arg in args) == 1
    assert not any(
        "TOKEN" in arg or "never-pass" in arg or "PPU_SDK" in arg for arg in args
    )


def test_upstream_reuse_script_protects_image_and_wheel_imports_and_is_fail_closed():
    text = (ROOT / "scripts/ci/ppu_upstream_reuse.sh").read_text()
    assert '--sail-commit "${EXPECTED_SAIL_COMMIT}"' in text
    assert '--vllm-commit "${EXPECTED_VLLM_COMMIT}"' in text
    assert "PPU PIN UT SKIP" not in text
    assert "810E skipped: runner unavailable" in text
    assert "unset VLLM_VERSION PYTHONPATH GH_TOKEN GITHUB_TOKEN" in text
    assert "--no-index --no-deps --force-reinstall" in text
    assert 'PIP_CONSTRAINT="${REUSE_RESULTS_DIR}/image-constraints.txt"' in text
    assert 'ppu_image_stack.py" capture' in text
    assert 'ppu_image_stack.py" verify' in text
    assert "trap cleanup EXIT" in text
    assert "ppu_ci_install_wheel_dependency transformers '' --no-cache-dir" in text
    assert "'numba>=0.65'" in text
    assert "requirements/dev.txt" not in text
    assert "current_platform.is_ppu()" in text
    assert "export VLLM_PLUGINS=ppu" in text
    assert "VLLM_TARGET_DEVICE" not in text
    assert "import torchvision" in text
    assert "torch.cuda.is_available()" in text
    assert "assert count == 1" in text
    assert "capability == (8, 9)" in text
    assert 'assert "890" in name.upper()' in text
    assert 'cp -a "${ROOT_DIR}/tests" "${WORK_DIR}/tests"' in text
    assert 'cp "${ROOT_DIR}/pyproject.toml" "${WORK_DIR}/pyproject.toml"' in text
    assert 'cd "${WORK_DIR}"' in text
    assert "cp -a /upstream" not in text and "PYTHONPATH=" not in text
    assert "python -m pytest tests/ut/test_upstream_reuse_harness.py -q" in text
    for arg in (
        "tests/upstream_reuse -q -rs -m upstream_source",
        "--require-upstream-source --strict-upstream-reuse",
        "--upstream-reuse-target=890p",
        "--upstream-reuse-report-dir=/artifacts/reuse",
    ):
        assert arg in text


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, None),
        ({"is_ppu": False}, "namespace"),
        ({"available": False}, "real PPU"),
        ({"count": 0}, "visible card"),
        ({"count": 2}, "visible card"),
        ({"capability": (8, 0)}, "non-M890"),
        ({"platform_capability": (8, 0)}, "8, 0"),
        ({"name": "NVIDIA RTX 4090"}, "non-M890"),
        ({"vllm_path": "/upstream/vllm/__init__.py"}, "vllm"),
        ({"sail_path": "/source/vllm_sail/__init__.py"}, "vllm_sail"),
    ],
)
def test_reuse_preflight_rejects_wrong_device_and_checkout_imports(
    tmp_path, monkeypatch, change, reason
):
    values = {
        "is_ppu": True,
        "available": True,
        "count": 1,
        "capability": (8, 9),
        "platform_capability": (8, 9),
        "name": "ZW-M890P",
        "vllm_path": "/site-packages/vllm/__init__.py",
        "sail_path": "/site-packages/vllm_sail/__init__.py",
        **change,
    }
    platform = types.SimpleNamespace(
        is_ppu=lambda: values["is_ppu"],
        get_device_capability=lambda _: values["platform_capability"],
    )
    torch = types.SimpleNamespace(
        __file__="/site-packages/torch/__init__.py",
        __version__="2.13+sail",
        cuda=types.SimpleNamespace(
            is_available=lambda: values["available"],
            device_count=lambda: values["count"],
            get_device_name=lambda _: values["name"],
            get_device_capability=lambda _: values["capability"],
        ),
    )
    modules = {
        "numba": types.SimpleNamespace(__version__="0.65.0"),
        "tblib": types.SimpleNamespace(__version__="3.1.0"),
        "torchvision": types.SimpleNamespace(__version__="0.28.0"),
        "torch": torch,
        "vllm": types.SimpleNamespace(__file__=values["vllm_path"]),
        "vllm_sail": types.SimpleNamespace(__file__=values["sail_path"]),
        "vllm.platforms": types.SimpleNamespace(current_platform=platform),
        "vllm_sail.compat": types.SimpleNamespace(
            check_vllm_compatibility=lambda **_: None
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    for key, value in {
        "TESTED_SAIL_COMMIT": "a" * 40,
        "EXPECTED_SAIL_COMMIT": "b" * 40,
        "EXPECTED_VLLM_COMMIT": "c" * 40,
        "HF_HOME": "/nas_aisw/datasets/hf_cache",
        "HF_HUB_CACHE": "/nas_aisw/datasets/hf_cache/hub",
        "REUSE_CHECKPOINT_ROOT": "/nas_aisw/datasets/checkpoints/LLM",
        "REUSE_RESULTS_DIR": str(tmp_path),
    }.items():
        monkeypatch.setenv(key, value)
    text = (ROOT / "scripts/ci/ppu_upstream_reuse.sh").read_text()
    code = text.split("python - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    if reason is not None:
        with pytest.raises(AssertionError, match=reason):
            exec(compile(code, "reuse-preflight", "exec"), {})
        assert not (tmp_path / "runtime-identity.json").exists()
    else:
        exec(compile(code, "reuse-preflight", "exec"), {})
        identity = json.loads((tmp_path / "runtime-identity.json").read_text())
        assert identity["tested_sha"] == "a" * 40
        assert identity["wheel_source_sha"] == "b" * 40
        assert identity["is_ppu"] is True
        assert identity["device_count"] == 1
        assert identity["capability"] == [8, 9]
        assert identity["torchvision_version"] == "0.28.0"
        assert identity["hf_home"] == "/nas_aisw/datasets/hf_cache"
        assert identity["hf_hub_cache"] == "/nas_aisw/datasets/hf_cache/hub"
        assert identity["checkpoint_root"] == "/nas_aisw/datasets/checkpoints/LLM"
        assert identity["810e"] == "skipped: runner unavailable"


# --- kernel-perf label workflow ------------------------------------------------


def test_kernel_perf_label_workflow_triggers_only_on_correct_label():
    config = workflow("kernel-perf-label.yaml")
    assert config["name"] == "Kernel Perf Gate"
    assert set(config[True]) == {"pull_request"}
    pr = config[True]["pull_request"]
    assert set(pr["types"]) == {"labeled", "synchronize", "reopened"}
    assert pr["branches"] == ["main"]

    # Top-level permissions include actions:read for artifact access
    assert config["permissions"] == {"contents": "read", "actions": "read"}
    assert config["cache-mode"] == "none"

    # The build job carries the label / draft / action guard
    assert set(config["jobs"]) == {"build", "kernel-perf"}
    build = config["jobs"]["build"]
    guard = build["if"]

    # Build calls the reusable _ppu-build.yaml with the PR head SHA
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert build["with"] == {
        "pr_head_sha": "${{ github.event.pull_request.head.sha }}",
    }

    # kernel-perf calls _ppu-kernel-perf.yaml with run_id (same workflow)
    kp = config["jobs"]["kernel-perf"]
    assert kp["needs"] == "build"
    assert kp["uses"] == "./.github/workflows/_ppu-kernel-perf.yaml"
    assert kp["with"] == {
        "pr_mode": True,
        "pr_head_sha": "${{ github.event.pull_request.head.sha }}",
        "build_run_id": "${{ github.run_id }}",
        "wheel_source_sha": "${{ github.event.pull_request.head.sha }}",
    }

    # labeled event for a *different* label must NOT trigger
    ctx_other_label = {
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["kernel-perf", "ready"],
        "github.event.action": "labeled",
        "github.event.label.name": "ready",
    }
    assert not expression(guard, ctx_other_label)

    # labeled event for kernel-perf label triggers
    ctx_kp_label = {
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["kernel-perf"],
        "github.event.action": "labeled",
        "github.event.label.name": "kernel-perf",
    }
    assert expression(guard, ctx_kp_label)

    # synchronize with label present triggers
    ctx_sync = {
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["kernel-perf"],
        "github.event.action": "synchronize",
        "github.event.label.name": None,
    }
    assert expression(guard, ctx_sync)

    # reopened with label present triggers
    ctx_reopen = {
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["kernel-perf"],
        "github.event.action": "reopened",
        "github.event.label.name": None,
    }
    assert expression(guard, ctx_reopen)

    # draft PRs do NOT trigger
    ctx_draft = {
        "github.event.pull_request.draft": True,
        "github.event.pull_request.labels.*.name": ["kernel-perf"],
        "github.event.action": "labeled",
        "github.event.label.name": "kernel-perf",
    }
    assert not expression(guard, ctx_draft)

    # synchronize without label does NOT trigger
    ctx_no_label = {
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": [],
        "github.event.action": "synchronize",
        "github.event.label.name": None,
    }
    assert not expression(guard, ctx_no_label)


def test_kernel_perf_label_is_independent_of_ci_gate():
    """kernel-perf-label.yaml is not referenced by ppu-build-and-test gate."""
    gate = workflow("ppu-build-and-test.yaml")
    assert "kernel-perf" not in gate["jobs"]
    gate_text = (WORKFLOWS / "ppu-build-and-test.yaml").read_text()
    assert "kernel-perf-label" not in gate_text
    assert "_ppu-kernel-perf.yaml" not in gate_text


# --- perf-regression schedule --------------------------------------------------


def test_perf_regression_is_weekly_and_has_no_update_baseline():
    config = workflow("perf-regression.yaml")
    assert config[True]["schedule"] == [{"cron": "0 20 * * 1"}]
    assert "workflow_dispatch" in config[True]
    dispatch_inputs = (config[True]["workflow_dispatch"] or {}).get("inputs") or {}
    assert "update_baseline" not in dispatch_inputs
    assert config["concurrency"] == {
        "group": "perf-regression-${{ github.ref }}",
        "cancel-in-progress": True,
    }
    perf_text = (WORKFLOWS / "perf-regression.yaml").read_text()
    assert "UPDATE_BASELINE" not in perf_text
    assert "update-baseline" not in perf_text.lower().replace("update_baseline", "")
    for legacy_token in (
        "k8s-runner-group-cpu-thead",
        "ppu-scheduler-action",
    ):
        assert legacy_token not in perf_text, legacy_token
    assert set(config["jobs"]["perf"]) == {
        "name",
        "needs",
        "uses",
        "permissions",
        "with",
    }


def test_perf_regression_script_has_no_update_baseline():
    text = (ROOT / "scripts" / "ci" / "perf_regression.sh").read_text()
    assert "UPDATE_BASELINE" not in text
    assert "--update-baseline" not in text


def test_kernel_perf_workflow_reclaims_owned_containers_on_cancel_or_timeout(tmp_path):
    kp = workflow("_ppu-kernel-perf.yaml")["jobs"]["kernel-perf"]
    runtime_step = next(s for s in kp["steps"] if s.get("id") == "runtime")
    reclaim_step = next(s for s in kp["steps"] if s.get("id") == "reclaim")
    assert reclaim_step["if"] == "always() && steps.runtime.outcome == 'success'"
    upload_idx = next(
        i
        for i, s in enumerate(kp["steps"])
        if s.get("uses", "").startswith("actions/upload-artifact")
    )
    assert kp["steps"].index(reclaim_step) < upload_idx

    ws = tmp_path / "ws"
    runner_temp = tmp_path / "runner_temp"
    bin_dir = tmp_path / "bin"
    for d in (ws, runner_temp, bin_dir):
        d.mkdir()
    gha_out = tmp_path / "gha_out"
    gha_env = tmp_path / "gha_env"
    gha_out.write_text("", encoding="utf-8")
    gha_env.write_text("", encoding="utf-8")

    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_WORKSPACE": str(ws),
        "GITHUB_OUTPUT": str(gha_out),
        "GITHUB_ENV": str(gha_env),
        "GITHUB_RUN_ID": "555",
        "GITHUB_RUN_ATTEMPT": "2",
    }
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", runtime_step["run"]],
        env=base_env,
        check=True,
    )
    outputs = dict(
        line.split("=", 1)
        for line in gha_out.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    env_exports = dict(
        line.split("=", 1)
        for line in gha_env.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert env_exports["PPU_CI_OWNED_CONTAINERS_FILE"] == outputs["owned_containers"]

    # Simulate container created before step was killed without running subshell EXIT trap,
    # alongside a sibling job container in the same ppu-debug run (555, attempt 2, mode=pin-ut)
    # and a foreign run container (999, attempt 1).
    owned_cid = "deadbeef1234" * 5 + "abcd"
    sibling_cid = "112233445566" * 5 + "7788"
    foreign_cid = "cafebabe5678" * 5 + "ef01"
    Path(outputs["owned_containers"]).write_text(
        f"vllm-sail-555-2-kernel-perf\n{owned_cid}\nvllm-sail-555-2-pin-ut\n{sibling_cid}\nvllm-sail-999-1-kernel-perf\n",
        encoding="utf-8",
    )
    (Path(outputs["artifacts"]) / "container-id.txt").write_text(
        f"{owned_cid}\n", encoding="utf-8"
    )
    docker_log = tmp_path / "docker.log"
    fake_docker = bin_dir / "docker"
    fake_docker.write_text(
        f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{docker_log}"
case "$1" in
  ps)
    if [[ "$*" == *"io.vllm-sail.run-id=555"* && "$*" == *"io.vllm-sail.mode=kernel-perf"* ]]; then
      echo "{owned_cid}"
    elif [[ "$*" == *"io.vllm-sail.run-id=555"* ]]; then
      printf '%s\\n%s\\n' "{owned_cid}" "{sibling_cid}"
    elif [[ "$*" == *"name=^/vllm-sail-555-2-kernel-perf$"* ]]; then
      echo "vllm-sail-555-2-kernel-perf"
    elif [[ "$*" == *"name=^/vllm-sail-555-2-"* ]]; then
      printf '%s\\n%s\\n' "vllm-sail-555-2-kernel-perf" "vllm-sail-555-2-pin-ut"
    fi
    exit 0
    ;;
  stop)
    exit 0
    ;;
  rm)
    if [[ "${{FAIL_RM:-0}}" == "1" ]]; then
      echo "Error: cannot remove" >&2
      exit 1
    fi
    exit 0
    ;;
  inspect)
    target="${{@: -1}}"
    if [[ "$target" == "{foreign_cid}" ]]; then
      echo "999:1:kernel-perf:/vllm-sail-999-1-kernel-perf"
      exit 0
    fi
    if [[ "$target" == "{sibling_cid}" ]]; then
      echo "555:2:pin-ut:/vllm-sail-555-2-pin-ut"
      exit 0
    fi
    echo "555:2:kernel-perf:/vllm-sail-555-2-kernel-perf"
    exit 0
    ;;
esac
exit 0
""",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)

    reclaim_env = {
        **base_env,
        "ARTIFACT_DIR": outputs["artifacts"],
        "OWNED_CONTAINERS_FILE": outputs["owned_containers"],
    }
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", reclaim_step["run"]],
        env=reclaim_env,
        check=True,
    )
    calls = docker_log.read_text(encoding="utf-8")
    assert f"stop --time=2 {owned_cid}" in calls
    assert f"rm --force {owned_cid}" in calls
    assert "rm --force vllm-sail-555-2-kernel-perf" in calls
    assert "555-2-pin-ut" not in calls
    assert f"stop --time=2 {sibling_cid}" not in calls
    assert f"rm --force {sibling_cid}" not in calls
    assert "999-1" not in calls
    assert not Path(outputs["owned_containers"]).exists()

    # If an owned container still exists after rm fails, reclaim must fail closed.
    Path(outputs["owned_containers"]).write_text(f"{owned_cid}\n", encoding="utf-8")
    failed = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", reclaim_step["run"]],
        env={**reclaim_env, "FAIL_RM": "1"},
        capture_output=True,
        text=True,
    )
    assert failed.returncode == 1


def test_perf_regression_avoids_source_shadowing():
    """perf_regression.sh must keep the source tree off pytest's sys.path.

    The script copies tests/ and pyproject.toml into a clean directory that
    does NOT contain vllm_sail/.  pyproject.toml's pythonpath=["."] is safe
    in that context because "." only exposes tests/, so the installed wheel
    is never shadowed by the uncompiled source tree.
    """
    text = (ROOT / "scripts" / "ci" / "perf_regression.sh").read_text()
    # Isolated run directory: tests/ copied, vllm_sail/ excluded.
    assert 'PERF_RUN_DIR="/tmp/ppu-perf-run"' in text
    assert 'cp -r "${ROOT_DIR}/tests" "${PERF_RUN_DIR}/tests"' in text
    assert 'cp "${ROOT_DIR}/pyproject.toml" "${PERF_RUN_DIR}/pyproject.toml"' in text
    assert 'cd "${PERF_RUN_DIR}"' in text
    # vllm_sail must NOT be copied into the run directory.
    assert (
        "cp" not in text.split('cd "${PERF_RUN_DIR}"')[1].split("pytest_args")[0]
        or "vllm_sail"
        not in text.split('cd "${PERF_RUN_DIR}"')[1].split("pytest_args")[0]
    )
    # unset PYTHONPATH still guards against external environment leaks.
    assert "unset PYTHONPATH" in text
    # No legacy three-layer workarounds remain.
    assert '-o "pythonpath="' not in text
    assert '-c "${ROOT_DIR}/pyproject.toml"' not in text
    assert '--rootdir="${ROOT_DIR}"' not in text
    # TEST_PATH is relative (no ROOT_DIR prefix) since CWD is the run dir.
    assert '"${ROOT_DIR}/${TEST_PATH}"' not in text
    assert '"${TEST_PATH}"' in text


# --- debug workflow still includes kernel-perf ---------------------------------


def test_debug_workflow_retains_kernel_perf_target():
    config = workflow("ppu-debug.yaml")
    assert "kernel-perf" in config["jobs"]
    kp = config["jobs"]["kernel-perf"]
    assert kp["uses"] == "./.github/workflows/_ppu-kernel-perf.yaml"
    assert (
        "kernel-perf"
        in config[True]["workflow_dispatch"]["inputs"]["target"]["options"]
    )


@pytest.mark.parametrize(
    ("diff_bytes", "expected"),
    [
        (
            b"tests/ppu/policy/models/kimi-k2.6-810e.yaml\0space file\0",
            {
                "changed_files": [
                    "tests/ppu/policy/models/kimi-k2.6-810e.yaml",
                    "space file",
                ]
            },
        ),
        (b"\xff\0", {"run_all": "true"}),
        (b"line\nbreak\0", {"run_all": "true"}),
        (b"x" * (32 * 1024) + b"\0", {"run_all": "true"}),
    ],
)
def test_preview_extracts_changed_paths_from_tested_merge(
    build_jobs, tmp_path, diff_bytes, expected
):
    runtime = build_jobs["runtime-image"]
    preview = next(
        step for step in runtime["steps"] if step.get("id") == "preview_files"
    )
    assert any(
        step.get("with", {}).get("fetch-depth")
        == "${{ github.event_name == 'pull_request' && 2 || 1 }}"
        for step in runtime["steps"]
    )
    git = tmp_path / "git"
    git.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "prefix = ['-c', 'safe.directory=' + os.path.realpath(os.environ['SOURCE_DIR']), '-C', os.path.realpath(os.environ['SOURCE_DIR'])]\n"
        "if sys.argv[1:] == [*prefix, 'rev-parse', '--verify', '--quiet', 'HEAD^1']:\n"
        "    sys.exit(0)\n"
        "assert sys.argv[1:] == [*prefix, 'diff', '--name-only', '--no-renames', '-z', 'HEAD^1', 'HEAD', '--']\n"
        f"sys.stdout.buffer.write({diff_bytes!r})\n"
    )
    git.chmod(0o755)
    output = tmp_path / "output"
    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            preview["run"].replace("python3 -I", f'"{sys.executable}" -I', 1),
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "SOURCE_DIR": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if "changed_files" in values:
        values["changed_files"] = json.loads(values["changed_files"])
    assert values == expected


def test_preview_falls_back_to_run_all_without_first_parent(build_jobs, tmp_path):
    preview = next(
        step
        for step in build_jobs["runtime-image"]["steps"]
        if step.get("id") == "preview_files"
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Tester"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "tester@example.com"],
        check=True,
    )
    (repo / "README.md").write_text("init\n")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "commit",
            "--no-gpg-sign",
            "-m",
            "initial commit",
        ],
        check=True,
    )
    output = tmp_path / "output"
    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            preview["run"].replace("python3 -I", f'"{sys.executable}" -I', 1),
        ],
        env={
            **os.environ,
            "SOURCE_DIR": str(repo),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values == {"run_all": "true"}


def test_runtime_preflight_resolves_fast_sanity_matrix_in_isolated_container(
    build_jobs, tmp_path
):
    step = next(
        s
        for s in build_jobs["runtime-image"]["steps"]
        if s.get("id") == "recipe_matrix"
    )
    base_ctx = {
        "inputs.skip_device_tests": False,
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "",
        "steps.recipe.outputs.supported": "true",
    }
    assert bool(expression(step["if"], base_ctx)) is True
    assert (
        bool(expression(step["if"], {**base_ctx, "inputs.skip_device_tests": True}))
        is False
    )
    assert (
        bool(
            expression(
                step["if"], {**base_ctx, "vars.PPU_RECIPE_PUBLIC_ENABLED": "false"}
            )
        )
        is False
    )
    assert (
        bool(
            expression(
                step["if"], {**base_ctx, "steps.recipe.outputs.supported": "false"}
            )
        )
        is False
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    src_dir = tmp_path / "src"
    (src_dir / "scripts/ci").mkdir(parents=True)
    (src_dir / "scripts/ci/ppu_e2e_select.py").write_text(
        "raise SystemExit('candidate selector must not be executed')\n",
        encoding="utf-8",
    )
    trusted_dir = tmp_path / "trusted"
    (trusted_dir / "scripts/ci").mkdir(parents=True)
    args_file = tmp_path / "selector-args.json"
    (trusted_dir / "scripts/ci/ppu_e2e_select.py").write_text(
        "import json, os, sys\n"
        f"open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        "sys.stdout.write(os.environ['FAKE_SELECTOR_OUT'])\n",
        encoding="utf-8",
    )
    py_shim = bin_dir / "python3"
    py_shim.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1:4] == ['-I', '-c', 'import yaml']:\n"
        "    raise SystemExit(0)\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    py_shim.chmod(0o755)

    output = tmp_path / "github-output"
    rows = [
        {"key": "glm-5.3", "hardware": "zhenwu_m890"},
        {"key": "qwen3.8-27b-810e", "hardware": "zhenwu_810e"},
    ]
    valid = (
        "recipe_matrix=" + json.dumps({"include": rows}, separators=(",", ":")) + "\n"
    )
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "GITHUB_OUTPUT": str(output),
            "FAKE_SELECTOR_OUT": valid,
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["allow_empty"] == "false"
    assert f"recipe_matrix={values['recipe_matrix']}\n" == valid
    lanes = json.loads(values["recipe_lanes"])["include"]
    assert [(lane["hardware"], json.loads(lane["models"])) for lane in lanes] == [
        (row["hardware"], {"include": [row]}) for row in rows
    ]
    argv = json.loads(args_file.read_text())
    assert argv[:7] == [
        "--recipes",
        "",
        "fast_sanity",
        "--hardware",
        "all",
        "--repo-root",
        str(src_dir.resolve()),
    ]

    for bad in (
        'recipe_matrix={"include":[]}\ninjected=true\n',
        "supported=false\n",
        "",
    ):
        bad_out = tmp_path / "bad-output"
        res_bad = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", step["run"]],
            env={
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "SOURCE_DIR": str(src_dir),
                "TRUSTED_DIR": str(trusted_dir),
                "GITHUB_OUTPUT": str(bad_out),
                "FAKE_SELECTOR_OUT": bad,
            },
            capture_output=True,
            text=True,
        )
        assert res_bad.returncode != 0
        assert not bad_out.exists()


def test_fast_sanity_skips_hosted_prepare_with_preflight_and_uses_board_parallelism(
    tmp_path,
):
    wf = workflow("_ppu-recipe-fast-sanity.yaml")
    fast = wf["jobs"]
    prepare = fast["prepare"]
    sanity = fast["sanity"]
    worker = next(step for step in sanity["steps"] if step.get("id") == "recipe")
    retention = next(step for step in sanity["steps"] if step.get("id") == "retain")
    assert worker["env"]["TIER"] == "fast_sanity"
    assert worker["env"]["PPU_CI_RECIPE_HARDWARE"] == "${{ inputs.hardware }}"
    assert retention["env"]["JOB_NAME"] == "${{ steps.recipe.outputs.job_name }}"
    assert retention["env"]["LOG_DIR"] == "${{ steps.runtime.outputs.log_dir }}"
    assert sanity["timeout-minutes"] == 120
    assert (
        int(worker["with"]["timeout_minutes"])
        + int(worker["with"]["execution_timeout_minutes"])
        < sanity["timeout-minutes"]
    )
    assert "${{ inputs.hardware }}" in wf["concurrency"]["group"]
    for hardware, board, pr_mode, limit in (
        ("zhenwu_m890", "ZW-M890P", True, 4),
        ("zhenwu_m890", "ZW-M890P", False, 6),
        ("zhenwu_810e", "OAM-810E", True, 4),
        ("zhenwu_810e", "OAM-810E", False, 4),
    ):
        ctx = {"inputs.hardware": hardware, "inputs.pr_mode": pr_mode}
        assert expression(sanity["strategy"]["max-parallel"], ctx) == limit
        selector = worker["with"]["node_selector"].removeprefix("board-type=")
        assert expression(selector, ctx) == board
    assert (
        sanity["strategy"]["matrix"]["model"]
        == "${{ fromJson(inputs.recipe_matrix || needs.prepare.outputs.matrix || '{\"include\":[]}').include }}"
    )

    pr_preflight_ctx = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "inputs.pr_mode": True,
        "inputs.recipe_matrix": '{"include":[{"key":"glm-5.3"}]}',
        "needs.prepare.result": "skipped",
    }
    assert bool(expression(prepare["if"], pr_preflight_ctx)) is False
    assert bool(expression(sanity["if"], pr_preflight_ctx)) is True

    # Manual dispatch (pr_mode=False) still runs prepare and refuses foreign wheel runs.
    manual_ctx = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "inputs.pr_mode": False,
        "inputs.recipe_matrix": '{"include":[{"key":"glm-5.3"}]}',
        "needs.prepare.result": "skipped",
    }
    assert bool(expression(prepare["if"], manual_ctx)) is True
    assert bool(expression(sanity["if"], manual_ctx)) is False

    runtime_step = next(s for s in sanity["steps"] if s.get("id") == "runtime")
    for pr_mode, build_run, ready_epoch, ok in (
        ("true", "100", "", True),
        ("true", "100", "not-a-number", True),
        ("false", "101", "1700000000", True),
        ("false", "100", "1700000000", False),
    ):
        out_file = tmp_path / f"out-{pr_mode}-{build_run}-{ready_epoch or 'empty'}"
        runner_tmp = tmp_path / f"rt-{pr_mode}-{build_run}-{ready_epoch or 'empty'}"
        runner_tmp.mkdir()
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", runtime_step["run"]],
            env={
                **os.environ,
                "PR_MODE": pr_mode,
                "BUILD_RUN_ID": build_run,
                "GITHUB_RUN_ID": "101",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_WORKSPACE": str(tmp_path),
                "RUNNER_TEMP": str(runner_tmp),
                "READY_EPOCH": ready_epoch,
                "GITHUB_OUTPUT": str(out_file),
            },
            capture_output=True,
            text=True,
        )
        assert (res.returncode == 0) is ok, res.stderr
        if ok:
            kv = dict(line.split("=", 1) for line in out_file.read_text().splitlines())
            assert kv["log_dir"]
            assert re.fullmatch(r"[0-9a-f]{32}", kv["art_nonce"])
            assert kv["trusted_host_rel"]
            if not ready_epoch.isdigit():
                assert kv["queue_s"] == "0"
            else:
                assert int(kv["queue_s"]) > 0


def test_ppu_gate_avoids_hosted_runner_queue_except_when_skip_ppu_is_set(build_jobs):
    assert build_jobs["gate"]["runs-on"] == "ubuntu-latest"


def test_recipe_validate_workflow_runs_guardrails_and_command_diff(tmp_path):
    cfg = workflow("recipe-validate.yaml")
    assert cfg["permissions"] == {"contents": "read"}
    pr_trigger = cfg[True]["pull_request"]
    assert pr_trigger["branches"] == ["main", "releases/**"]
    assert "tests/ppu/**" in pr_trigger["paths"]
    assert "tests/e2e/models/**" in pr_trigger["paths"]
    assert "scripts/ci/ppu_e2e_models.json" not in pr_trigger["paths"]
    assert "scripts/ci/ppu_recipe.py" in pr_trigger["paths"]

    def _matches_actions_glob(rel_path: str, pattern: str) -> bool:
        escaped = re.escape(pattern)
        regex_str = (
            escaped.replace(r"\*\*/", "(?:.*/)?")
            .replace(r"\*\*", ".*")
            .replace(r"\*", "[^/]*")
            .replace(r"\?", "[^/]")
        )
        return re.fullmatch(regex_str, rel_path) is not None

    def _matches_pr_paths(rel_path: str) -> bool:
        return any(_matches_actions_glob(rel_path, pat) for pat in pr_trigger["paths"])

    for should_match in (
        "configs/copied-model.yaml",
        "configs/copied-model.yml",
        "copied-model.yaml",
        ".github/workflows/recipe-validate.yaml",
        "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml",
        "tests/e2e/models/test_dummy.py",
        "scripts/ci/ppu_recipe.py",
    ):
        assert _matches_pr_paths(should_match), should_match
    for should_skip in ("README.md", "vllm_sail/platform.py"):
        assert not _matches_pr_paths(should_skip), should_skip

    job = cfg["jobs"]["validate"]
    assert job["runs-on"] == "ubuntu-latest"
    checkout = checkouts(job)[0]
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False

    step = next(s for s in job["steps"] if "ppu_recipe.py diff" in s.get("run", ""))
    assert "ppu_recipe.py validate --all --vllm-parser skip" in step["run"]
    assert "ppu_recipe.py render-matrix --check" in step["run"]
    assert "--only-when-changed" in step["run"]
    assert "--include-signoff-hint" in step["run"]
    assert "$GITHUB_STEP_SUMMARY" in step["run"]
    assert "Model Recipe Sign-off Checklist" in step["run"]

    # Smoke-execute the workflow step shell block against a synthetic git repo with legacy-only change.
    repo = tmp_path / "repo"
    (repo / "scripts/ci").mkdir(parents=True)
    shutil.copytree(
        ROOT / "tests/e2e/models/_golden", repo / "tests/e2e/models/_golden"
    )
    for path in (
        "tests/__init__.py",
        "tests/e2e/models/__init__.py",
        "tests/e2e/models/_accuracy_gate.py",
        "tests/e2e/models/_offline_runner.py",
    ):
        shutil.copy2(ROOT / path, repo / path)
    shutil.copytree(ROOT / "tests/ppu", repo / "tests/ppu")
    shutil.copy2(ROOT / "scripts/ci/ppu_recipe.py", repo / "scripts/ci/ppu_recipe.py")
    shutil.copy2(
        ROOT / "scripts/ci/ppu_e2e_select.py", repo / "scripts/ci/ppu_e2e_select.py"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "-m", "base"], cwd=repo, check=True
    )
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    (repo / "tests/e2e/models/test_dummy.py").write_text("# changed\n")
    subprocess.run(
        ["git", "add", "tests/e2e/models/test_dummy.py"], cwd=repo, check=True
    )
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "-m", "legacy change"],
        cwd=repo,
        check=True,
    )

    summary_file = tmp_path / "summary.md"
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        cwd=repo,
        env={
            **os.environ,
            "BASE_SHA": base_sha,
            "GITHUB_STEP_SUMMARY": str(summary_file),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "::notice title=Model Recipe Sign-off Checklist::" in res.stdout
    assert "Model Recipe Sign-off Reminder" in summary_file.read_text()

    # Positive control: ordinary non-recipe YAML under configs/ passes with empty summary.
    ordinary_base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    (repo / "configs").mkdir(parents=True, exist_ok=True)
    (repo / "configs/ordinary.yaml").write_text("kind: ordinary_config\n")
    subprocess.run(["git", "add", "configs/ordinary.yaml"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "-m", "ordinary yaml"],
        cwd=repo,
        check=True,
    )
    ordinary_summary = tmp_path / "ordinary-summary.md"
    ordinary_res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        cwd=repo,
        env={
            **os.environ,
            "BASE_SHA": ordinary_base,
            "GITHUB_STEP_SUMMARY": str(ordinary_summary),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert ordinary_res.returncode == 0, ordinary_res.stderr
    assert ordinary_summary.read_text() == ""

    # Counterexample: stray ppu-serving/v1 YAML copied under configs/ fails the workflow step.
    shutil.copy2(
        repo / "tests/ppu/recipes/Qwen/Qwen3.8-27B.yaml",
        repo / "configs/copied-model.yaml",
    )
    subprocess.run(["git", "add", "configs/copied-model.yaml"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "-m", "stray copied recipe"],
        cwd=repo,
        check=True,
    )
    stray_summary = tmp_path / "stray-summary.md"
    stray_res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        cwd=repo,
        env={
            **os.environ,
            "BASE_SHA": ordinary_base,
            "GITHUB_STEP_SUMMARY": str(stray_summary),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert stray_res.returncode != 0
    assert (
        "stray 'ppu-serving/v1' recipe file(s) outside tests/ppu/recipes/*.yaml: "
        "configs/copied-model.yaml"
    ) in (stray_res.stdout + stray_res.stderr)


def test_isolated_self_hosted_checkouts_clean_up_on_job_exit():
    pattern = re.compile(
        r"^\$\{\{\s*steps\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_]+)\s*\}\}$"
    )
    discovered = {}
    for wf_path in sorted(WORKFLOWS.glob("*.y*ml")):
        wf = workflow(wf_path.name)
        for job_id, job in wf.get("jobs", {}).items():
            if "steps" not in job:
                continue
            refs = []
            for checkout in checkouts(job):
                checkout_path = checkout.get("with", {}).get("path", "")
                match = pattern.fullmatch(str(checkout_path))
                if match:
                    refs.append((match.group(1), match.group(2)))
            if refs:
                setup_ids = {setup_id for setup_id, _ in refs}
                assert len(setup_ids) == 1
                discovered[(wf_path.name, job_id)] = (
                    next(iter(setup_ids)),
                    tuple(rel_key for _, rel_key in refs),
                )

    expected = {
        ("_ppu-kernel-perf.yaml", "kernel-perf"): ("runtime", ("source_rel",)),
        ("_ppu-model-tests.yaml", "e2e"): ("runtime", ("source_rel", "trusted_rel")),
        ("_ppu-pin-ut.yaml", "pin-unit-tests"): (
            "runtime",
            ("source_rel", "trusted_rel", "upstream_rel"),
        ),
        ("_ppu-recipe-fast-sanity.yaml", "sanity"): (
            "runtime",
            ("source_rel", "trusted_rel", "trusted_host_rel"),
        ),
        ("_ppu-recipe-model-sanity.yaml", "sanity"): (
            "runtime",
            ("source_rel", "trusted_rel"),
        ),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"): (
            "runtime",
            ("source_rel", "trusted_rel", "upstream_rel"),
        ),
        ("ppu-accuracy-nightly.yaml", "resolve-image"): (
            "workspace",
            ("trusted_rel",),
        ),
        ("ppu-build-and-test.yaml", "runtime-image"): (
            "workspace",
            ("source_rel", "trusted_rel"),
        ),
    }
    custom_cleanup = {
        ("upstream-canary.yaml", "ppu-probe-smoke"): ("runtime", ("source_rel",)),
    }
    assert discovered == {**expected, **custom_cleanup}

    for (wf_name, job_id), (setup_id, rel_keys) in expected.items():
        job = workflow(wf_name)["jobs"][job_id]
        cleanup = job["steps"][-1]
        assert cleanup["name"] == "Clean up isolated checkout directories"
        assert cleanup["if"] == f"always() && steps.{setup_id}.outcome == 'success'"
        assert cleanup.get("continue-on-error") is True
        assert cleanup.get("shell") == "bash"
        assert "${{" not in cleanup["run"]
        env_values = set(cleanup.get("env", {}).values())
        for rel_key in rel_keys:
            assert f"${{{{ steps.{setup_id}.outputs.{rel_key} }}}}" in env_values

    canary_job = workflow("upstream-canary.yaml")["jobs"]["ppu-probe-smoke"]
    canary_cleanup = canary_job["steps"][-1]
    assert canary_cleanup["name"] == "Remove temporary runner directories"
    assert canary_cleanup["if"] == "always()"
    assert (
        canary_cleanup.get("env", {}).get("SOURCE_DIR")
        == "${{ steps.runtime.outputs.source }}"
    )
    assert '"${SOURCE_DIR:-}"' in canary_cleanup["run"]
    assert 'rm -rf "${cleanup_dirs[@]}"' in canary_cleanup["run"]


def test_isolated_checkout_cleanup_step_removes_only_owned_ppu_dirs(tmp_path):
    cleanup = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"][-1]
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside-sentinel.txt"
    outside.write_text("keep", encoding="utf-8")

    owned_source = ws / ".ppu-recipe-source-45926894412-1"
    ro_subdir = owned_source / "readonly-dir"
    ro_subdir.mkdir(parents=True)
    ro_file = ro_subdir / "artifact.txt"
    ro_file.write_text("stale", encoding="utf-8")
    (owned_source / "escape-link").symlink_to(outside)

    owned_trusted = ws / ".ppu-recipe-trusted-45926894412-1"
    owned_trusted.mkdir()
    (owned_trusted / "marker.txt").write_text("trusted", encoding="utf-8")

    sibling = ws / ".ppu-recipe-source-99999999999-1"
    sibling.mkdir()
    (sibling / "active.txt").write_text("active", encoding="utf-8")

    keep_me = ws / "keep-me"
    keep_me.mkdir()
    (keep_me / "data.txt").write_text("preserve", encoding="utf-8")

    dot_git = ws / ".git"
    dot_git.mkdir()
    (dot_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    ro_file.chmod(0o444)
    ro_subdir.chmod(0o555)
    try:
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cleanup["run"]],
            env={
                **os.environ,
                "GITHUB_WORKSPACE": str(ws),
                "SOURCE_REL": owned_source.name,
                "TRUSTED_REL": owned_trusted.name,
            },
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0
        assert not owned_source.exists()
        assert not owned_trusted.exists()
        assert outside.read_text(encoding="utf-8") == "keep"
        assert (sibling / "active.txt").read_text(encoding="utf-8") == "active"
        assert (keep_me / "data.txt").read_text(encoding="utf-8") == "preserve"
        assert dot_git.is_dir()

        # Re-running when directories are already absent must succeed cleanly.
        subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cleanup["run"]],
            env={
                **os.environ,
                "GITHUB_WORKSPACE": str(ws),
                "SOURCE_REL": "",
                "TRUSTED_REL": owned_trusted.name,
            },
            capture_output=True,
            text=True,
            check=True,
        )

        # Unsafe or unexpected paths must be ignored without deleting anything.
        for bad_rel in (
            "",
            "..",
            "../outside-sentinel.txt",
            ".git",
            "foo/bar",
            ".ppu-bad/nested",
        ):
            bad_res = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", cleanup["run"]],
                env={
                    **os.environ,
                    "GITHUB_WORKSPACE": str(ws),
                    "SOURCE_REL": bad_rel,
                    "TRUSTED_REL": "",
                },
                capture_output=True,
                text=True,
                check=True,
            )
            if bad_rel:
                assert "Skipping unexpected checkout path" in bad_res.stderr
            assert ws.is_dir()
            assert dot_git.is_dir()
            assert keep_me.is_dir()
            assert outside.read_text(encoding="utf-8") == "keep"
    finally:
        for path, mode in ((ro_subdir, 0o755), (ro_file, 0o644)):
            if path.exists():
                path.chmod(mode)


def test_runtime_preflight_forwards_run_all_changed_files_and_empty_matrix_guards(
    build_jobs, tmp_path
):
    step = next(
        s
        for s in build_jobs["runtime-image"]["steps"]
        if s.get("id") == "recipe_matrix"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    src_dir = tmp_path / "src"
    (src_dir / "scripts/ci").mkdir(parents=True)
    (src_dir / "scripts/ci/ppu_e2e_select.py").write_text(
        "raise SystemExit('candidate selector must never be executed')\n",
        encoding="utf-8",
    )
    trusted_dir = tmp_path / "trusted"
    (trusted_dir / "scripts/ci").mkdir(parents=True)
    shutil.copy2(
        ROOT / "scripts/ci/ppu_e2e_select.py",
        trusted_dir / "scripts/ci/ppu_e2e_select.py",
    )
    runner_tmp = tmp_path / "runner_tmp"
    runner_tmp.mkdir()
    args_file = tmp_path / "selector-args.json"
    mounted_file = tmp_path / "mounted-changed-files.txt"
    py_shim = bin_dir / "python3"
    py_shim.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "if len(sys.argv) >= 4 and sys.argv[1:3] == ['-I', '-B'] and sys.argv[3].endswith('ppu_e2e_select.py'):\n"
        "    assert sys.argv[3].startswith(str(pathlib.Path(os.environ['TRUSTED_DIR']).resolve()))\n"
        f"    open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[4:]))\n"
        "    for i, a in enumerate(sys.argv[4:]):\n"
        "        if a == '--changed-files-file' and i + 1 < len(sys.argv[4:]):\n"
        f"            open({str(mounted_file)!r}, 'w').write(pathlib.Path(sys.argv[4:][i + 1]).read_text())\n"
        '    sys.stdout.write(os.environ.get(\'MOCK_MATRIX\', \'recipe_matrix={"include":[{"key":"glm-5.3","hardware":"zhenwu_m890"}]}\\n\'))\n'
        "elif sys.argv[1:4] == ['-I', '-c', 'import yaml']:\n"
        "    pass\n"
        "else:\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    py_shim.chmod(0o755)

    # Default PR path invokes trusted selector with --repo-root and --pr-default.
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "GITHUB_OUTPUT": str(tmp_path / "out-core"),
            "RUN_ALL_TESTS": "false",
            "CHANGED_FILES_JSON": "",
        },
        check=True,
    )
    assert json.loads(args_file.read_text()) == [
        "--recipes",
        "",
        "fast_sanity",
        "--hardware",
        "all",
        "--repo-root",
        str(src_dir.resolve()),
        "--pr-default",
    ]

    # 1. RUN_ALL_TESTS=true passes --include-all without changed files.
    out_all = tmp_path / "out-all"
    res_all = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(out_all),
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
        },
        capture_output=True,
        text=True,
    )
    assert res_all.returncode == 0, res_all.stderr
    argv_all = json.loads(args_file.read_text())
    assert "--pr-default" not in argv_all
    assert "--include-all" in argv_all
    assert "--changed-files-file" not in argv_all
    assert "allow_empty=false" in out_all.read_text()

    # 1b. RUN_ALL_TESTS=true rejects an empty matrix from the candidate selector.
    out_all_empty = tmp_path / "out-all-empty"
    res_all_empty = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(out_all_empty),
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["tests/ppu/recipes/moonshotai/Kimi-K3.1.yaml"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
        capture_output=True,
        text=True,
    )
    assert res_all_empty.returncode != 0

    # 2. CHANGED_FILES_JSON (asset-only) passes --changed-files-file and authorizes empty matrix.
    out_changed = tmp_path / "out-changed"
    res_changed = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(out_changed),
            "RUN_ALL_TESTS": "false",
            "CHANGED_FILES_JSON": '["tests/ppu/policy/models/glm-5.3-decode.yaml"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
        capture_output=True,
        text=True,
    )
    assert res_changed.returncode == 0, res_changed.stderr
    argv_changed = json.loads(args_file.read_text())
    assert "--changed-files-file" in argv_changed
    assert mounted_file.read_text() == "tests/ppu/policy/models/glm-5.3-decode.yaml\n"
    assert "allow_empty=true" in out_changed.read_text()
    assert list(runner_tmp.iterdir()) == []

    # 2b. Non-asset PR rejects empty matrix even if candidate selector emits one.
    out_code_empty = tmp_path / "out-code-empty"
    res_code_empty = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(src_dir),
            "TRUSTED_DIR": str(trusted_dir),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(out_code_empty),
            "RUN_ALL_TESTS": "false",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
        capture_output=True,
        text=True,
    )
    assert res_code_empty.returncode != 0

    # 3. Legacy or hostile candidate selector in SOURCE_DIR is ignored; trusted selector receives trusted flags.
    legacy_src = tmp_path / "legacy_src"
    (legacy_src / "scripts/ci").mkdir(parents=True)
    (legacy_src / "scripts/ci/ppu_e2e_select.py").write_text(
        "raise SystemExit('candidate selector must never run')\n"
    )
    out_legacy = tmp_path / "out-legacy"
    res_legacy = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SOURCE_DIR": str(legacy_src),
            "TRUSTED_DIR": str(trusted_dir),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(out_legacy),
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
        },
        capture_output=True,
        text=True,
    )
    assert res_legacy.returncode == 0, res_legacy.stderr
    argv_legacy = json.loads(args_file.read_text())
    assert "--repo-root" in argv_legacy
    assert "--include-all" in argv_legacy
    assert "--pr-default" not in argv_legacy
    assert "--changed-files-file" not in argv_legacy

    # 4. Empty matrix skips recipe-sanity cleanly only when trusted allow_empty=true and RUN_ALL_TESTS!=true.
    empty_ctx = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "inputs.skip_device_tests": False,
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.recipe_sanity": "true",
        "needs.runtime-image.outputs.recipe_matrix": '{"include":[]}',
        "github.event_name": "workflow_dispatch",
        "needs.build.result": "success",
    }
    assert bool(expression(build_jobs["recipe-sanity"]["if"], empty_ctx)) is False
    fast_jobs = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]
    assert (
        bool(
            expression(
                fast_jobs["sanity"]["if"],
                {
                    "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
                    "inputs.pr_mode": True,
                    "inputs.recipe_matrix": '{"include":[]}',
                    "needs.prepare.result": "skipped",
                    "needs.prepare.outputs.matrix": "",
                },
            )
        )
        is False
    )
    assert (
        "--include-all"
        in next(s for s in fast_jobs["prepare"]["steps"] if s.get("id") == "select")[
            "run"
        ]
    )

    gate = build_jobs["gate"]["steps"][0]["run"].replace(
        "python3 - <<'PYTHON'", f"{sys.executable} - <<'PYTHON'"
    )
    gate_results = {
        "runtime-image": {
            "result": "success",
            "outputs": {
                "recipe_sanity": "true",
                "recipe_matrix": '{"include":[]}',
                "recipe_allow_empty": "true",
            },
        },
        "build": {"result": "success"},
        "pin-unit-tests": {"result": "success"},
        "model-tests": {"result": "skipped"},
        "recipe-sanity": {"result": "skipped"},
        "upstream-reuse": {"result": "success"},
    }
    gate_env = {
        **os.environ,
        "JOB_RESULTS": json.dumps(gate_results),
        "SKIP_PPU": "false",
        "SKIP_DEVICE_TESTS": "false",
        "RUN_ALL_TESTS": "false",
        "EXISTING_BUILD_RUN_ID": "",
        "WHEEL_SOURCE_SHA": "",
    }
    res_empty_gate = subprocess.run(
        ["bash", "-e", "-c", gate],
        env=gate_env,
        capture_output=True,
        text=True,
    )
    assert res_empty_gate.returncode == 0, res_empty_gate.stderr
    assert "no impacted fast_sanity models" in res_empty_gate.stdout

    # Unauthorized empty matrix (recipe_allow_empty=false or RUN_ALL_TESTS=true) must fail gate.
    res_unauth_gate = subprocess.run(
        ["bash", "-e", "-c", gate],
        env={**gate_env, "RUN_ALL_TESTS": "true"},
        capture_output=True,
        text=True,
    )
    assert res_unauth_gate.returncode != 0

    gate_results_no_allow = json.loads(json.dumps(gate_results))
    gate_results_no_allow["runtime-image"]["outputs"]["recipe_allow_empty"] = "false"
    res_no_allow_gate = subprocess.run(
        ["bash", "-e", "-c", gate],
        env={**gate_env, "JOB_RESULTS": json.dumps(gate_results_no_allow)},
        capture_output=True,
        text=True,
    )
    assert res_no_allow_gate.returncode != 0

    gate_results["runtime-image"]["outputs"]["recipe_matrix"] = (
        '{"include":[{"key":"glm-5.3"}]}'
    )
    res_nonempty_gate = subprocess.run(
        ["bash", "-e", "-c", gate],
        env={**gate_env, "JOB_RESULTS": json.dumps(gate_results)},
        capture_output=True,
        text=True,
    )
    assert res_nonempty_gate.returncode != 0


def _assert_python36_host_compat(source: str, *, filename: str) -> None:
    tree = ast.parse(source, filename=filename, feature_version=(3, 6))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(alias.name != "annotations" for alias in node.names), (
                f"{filename}:{node.lineno}: from __future__ import annotations is unsupported on Python 3.6"
            )
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            for sub in ast.walk(node.annotation):
                assert not isinstance(sub, ast.Subscript), (
                    f"{filename}:{node.lineno}: PEP 585 variable annotation requires Python >= 3.9"
                )
                assert not (
                    isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                ), (
                    f"{filename}:{node.lineno}: PEP 604 union annotation requires Python >= 3.10"
                )
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            posonly = getattr(node.args, "posonlyargs", [])
            assert not posonly, (
                f"{filename}:{node.lineno}: positional-only '/' requires Python >= 3.8"
            )
            annotations = [
                arg.annotation
                for arg in [
                    *posonly,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                if arg.annotation is not None
            ]
            if node.args.vararg and node.args.vararg.annotation is not None:
                annotations.append(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                annotations.append(node.args.kwarg.annotation)
            if node.returns is not None:
                annotations.append(node.returns)
            for ann in annotations:
                for sub in ast.walk(ann):
                    assert not isinstance(sub, ast.Subscript), (
                        f"{filename}:{node.lineno}: PEP 585 signature annotation requires Python >= 3.9"
                    )
                    assert not (
                        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                    ), (
                        f"{filename}:{node.lineno}: PEP 604 union annotation requires Python >= 3.10"
                    )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("isinstance", "issubclass")
            and len(node.args) >= 2
        ):
            for sub in ast.walk(node.args[1]):
                assert not (
                    isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                ), (
                    f"{filename}:{node.lineno}: PEP 604 union in {node.func.id}() requires Python >= 3.10"
                )
        if isinstance(node, ast.Attribute) and node.attr in (
            "removeprefix",
            "removesuffix",
        ):
            raise AssertionError(
                f"{filename}:{node.lineno}: str.{node.attr} requires Python >= 3.9"
            )


def test_ppu_host_python36_compatibility_for_fast_sanity_preflight_and_gate(
    build_jobs, tmp_path
):
    selector_path = ROOT / "scripts/ci/ppu_e2e_select.py"
    _assert_python36_host_compat(
        selector_path.read_text(encoding="utf-8"), filename=str(selector_path)
    )

    recipe_matrix_step = next(
        s
        for s in build_jobs["runtime-image"]["steps"]
        if s.get("id") == "recipe_matrix"
    )
    fast_publish_step = next(
        s
        for s in workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
        if s.get("id") == "publish"
    )
    heredoc_targets = [
        (
            "ppu-build-and-test.yaml::runtime-image::recipe_matrix",
            recipe_matrix_step["run"],
        ),
        ("ppu-build-and-test.yaml::gate", build_jobs["gate"]["steps"][0]["run"]),
        ("_ppu-recipe-fast-sanity.yaml::sanity::publish", fast_publish_step["run"]),
    ]
    extracted_snippets = {}
    for label, script in heredoc_targets:
        matches = list(re.finditer(r"<<'(PY|PYTHON)'\n(.*?)\n[ \t]*\1", script, re.S))
        assert matches, f"Expected inline python heredoc in {label}"
        for idx, match in enumerate(matches):
            snippet = textwrap.dedent(match.group(2))
            _assert_python36_host_compat(snippet, filename=f"{label}[{idx}]")
            extracted_snippets.setdefault(label, snippet)

    # Importing trusted ppu_e2e_select.py on the PPU host must work without PyYAML.
    import_check = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import importlib.util, sys; "
                "sys.modules['yaml'] = None; "
                "spec = importlib.util.spec_from_file_location('_trusted_select', sys.argv[1]); "
                "mod = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(mod); "
                "assert mod.is_asset_only_changed_files(['tests/ppu/policy/models/glm-5.3-decode.yaml']) is True; "
                "assert mod.is_asset_only_changed_files(['vllm_sail/platform.py']) is False"
            ),
            str(selector_path),
        ],
        capture_output=True,
        text=True,
    )
    assert import_check.returncode == 0, import_check.stderr

    # Replay the exact embedded snippet from Resolve fast sanity matrix.
    preflight_snippet = extracted_snippets[
        "ppu-build-and-test.yaml::runtime-image::recipe_matrix"
    ]
    interpreters = [sys.executable]
    py36 = shutil.which("python3.6")
    if py36:
        interpreters.append(py36)

    cases = [
        (
            '["tests/ppu/policy/models/glm-5.3-decode.yaml"]',
            "true\n",
            "tests/ppu/policy/models/glm-5.3-decode.yaml\n",
        ),
        (
            '["vllm_sail/platform.py"]',
            "false\n",
            "vllm_sail/platform.py\n",
        ),
    ]
    for interp in interpreters:
        for idx, (changed_json, expected_stdout, expected_file) in enumerate(cases):
            changed_out = tmp_path / f"changed-{Path(interp).name}-{idx}.txt"
            res = subprocess.run(
                [interp, "-I", "-", str(changed_out), str(selector_path)],
                input=preflight_snippet,
                env={**os.environ, "CHANGED_FILES_JSON": changed_json},
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, res.stderr
            assert res.stdout == expected_stdout
            assert changed_out.read_text(encoding="utf-8") == expected_file


def test_pr_device_workflows_enforce_sail_cluster_k8s_security_and_scheduling_invariants():
    ppu_ci = workflow("ppu-build-and-test.yaml")
    assert ppu_ci["jobs"]["runtime-image"]["runs-on"] == "ubuntu-latest"
    assert ppu_ci["jobs"]["gate"]["runs-on"] == "ubuntu-latest"
    ppu_ci_text = (WORKFLOWS / "ppu-build-and-test.yaml").read_text(encoding="utf-8")
    assert "8-ppu-m890p" not in ppu_ci_text

    # P1 #1: formal preflight executes trusted selector with --repo-root, never candidate selector.
    recipe_matrix_step = next(
        s
        for s in ppu_ci["jobs"]["runtime-image"]["steps"]
        if s.get("id") == "recipe_matrix"
    )
    assert (
        'trusted_select="$(realpath "${TRUSTED_DIR}/scripts/ci/ppu_e2e_select.py")"'
        in recipe_matrix_step["run"]
    )
    assert '--repo-root "${source_dir}"' in recipe_matrix_step["run"]
    assert '"${selector_path}"' not in recipe_matrix_step["run"]

    pr_device_jobs = {
        "_ppu-pin-ut.yaml": ("pin-unit-tests", "pin-ut", "cluster", None),
        "_ppu-upstream-reuse.yaml": (
            "upstream-reuse",
            "upstream-reuse",
            "cluster",
            "/nas_aisw/datasets/hf_cache:/nas_aisw/datasets/hf_cache:ro,/nas_aisw/datasets/checkpoints/LLM:/nas_aisw/datasets/checkpoints/LLM:ro",
        ),
        "_ppu-recipe-fast-sanity.yaml": (
            "sanity",
            "recipe-sanity",
            "recipe",
            "/nas_aisw/datasets:/nas_aisw/datasets:ro,/nas_aisw/vllmci_dgcache:/nas_aisw/vllmci_dgcache:rw",
        ),
        "_ppu-model-tests.yaml": (
            "e2e",
            "model-test",
            "cluster",
            "/nas_aisw/datasets:/nas_aisw/datasets:ro",
        ),
    }
    for filename, (
        job_id,
        mode,
        cluster_step_id,
        expected_vols,
    ) in pr_device_jobs.items():
        wf_text = (WORKFLOWS / filename).read_text(encoding="utf-8")
        assert "0777" not in wf_text
        assert "art_exchange" not in wf_text
        assert "/wl_nas/devops/vllm-sail-ci-" not in wf_text

        job = workflow(filename)["jobs"][job_id]
        assert job["runs-on"] == "sail-cluster", f"{filename}:{job_id}"
        assert job["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}

        steps = job["steps"]
        runtime_prep = next(s for s in steps if s.get("id") == "runtime")
        prep_script = runtime_prep["run"]
        assert "::add-mask::" in prep_script
        assert "log_dir=" in prep_script
        assert "art_nonce=" in prep_script
        assert "mktemp -d" in prep_script
        assert "GIT_CONFIG_GLOBAL" not in prep_script
        assert "GIT_CONFIG_NOSYSTEM" not in prep_script

        trusted_checkout = next(
            s for s in steps if s.get("name") == "Check out trusted K8s entrypoint"
        )
        assert trusted_checkout["uses"].startswith("actions/checkout@")
        assert trusted_checkout["with"]["ref"] == "${{ github.sha }}"
        trusted_files = ["scripts/ci/ppu_k8s_pod_entrypoint.sh"]
        if mode == "pin-ut":
            trusted_files.append("scripts/ci/ppu_recipe_retention.py")
        assert trusted_checkout["with"]["sparse-checkout"].splitlines() == trusted_files
        assert trusted_checkout["with"]["persist-credentials"] is False

        trusted_verify = next(
            s
            for s in steps
            if s.get("name") == "Verify trusted K8s entrypoint revision"
        )
        assert "github.sha" in str(trusted_verify.get("env", {}))
        assert "rev-parse HEAD" in trusted_verify["run"]
        assert '-C "$TRUSTED_DIR"' in trusted_verify["run"]

        cluster_step = next(
            s for s in steps if s.get("uses") == EXPECTED_CLUSTER_RUN_USES
        )
        assert cluster_step["id"] == cluster_step_id
        assert (
            cluster_step["env"]["SAIL_K8S_ART_NONCE"]
            == "${{ steps.runtime.outputs.art_nonce }}"
        )
        with_cfg = cluster_step["with"]
        assert with_cfg["namespace"] == "ppu-sched"
        assert with_cfg["nnodes"] == 0
        if filename == "_ppu-recipe-fast-sanity.yaml":
            assert (
                with_cfg["node_selector"]
                == "board-type=${{ inputs.hardware == 'zhenwu_810e' && 'OAM-810E' || 'ZW-M890P' }}"
            )
        else:
            assert with_cfg["node_selector"] == "board-type=ZW-M890P"
        assert with_cfg["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
        assert with_cfg["default_nas_mounts"] == "none"
        assert with_cfg.get("host_volumes") == expected_vols
        assert with_cfg["source_dir"] == "/workspace/staged"
        assert with_cfg["image"] == "${{ steps.runtime-image.outputs.image }}"
        assert int(with_cfg["timeout_minutes"]) > 0
        assert int(with_cfg["execution_timeout_minutes"]) > 0
        assert "host_network" not in with_cfg
        assert "host_ipc" not in with_cfg
        assert f'scripts/ci/ppu_k8s_pod_entrypoint.sh" {mode}' in with_cfg["command"]

        collect_step = next(
            s
            for s in steps
            if s.get("name") == "Collect and validate K8s pod artifacts"
        )
        assert (
            collect_step.get("if") == "always() && steps.runtime.outcome == 'success'"
        )
        assert "continue-on-error" not in collect_step
        assert (
            collect_step["env"]["ART_NONCE"] == "${{ steps.runtime.outputs.art_nonce }}"
        )
        assert collect_step["env"]["ARTIFACT_MODE"] == mode
        collect_script = collect_step["run"]
        assert "SAIL_K8S_ARTIFACT_BUNDLE_BEGIN" in collect_script
        assert "SAIL_K8S_ARTIFACT_BUNDLE_CHUNK" in collect_script
        assert "O_NOFOLLOW" in collect_script

        if filename == "_ppu-recipe-fast-sanity.yaml":
            host_checkout = next(
                s for s in steps if s.get("name") == "Check out trusted host CI scripts"
            )
            assert (
                host_checkout["with"]["ref"]
                == "${{ github.event_name == 'pull_request' && github.event.repository.default_branch || github.sha }}"
            )
            assert (
                "scripts/ci/ppu_recipe_retention.py"
                in host_checkout["with"]["sparse-checkout"]
            )
            assert (
                "scripts/ci/ppu_recipe_diagnostics.py"
                in host_checkout["with"]["sparse-checkout"]
            )
            retain_step = next(s for s in steps if s.get("id") == "retain")
            assert collect_step.get("id") == "collect"
            assert (
                retain_step["env"]["PPU_CI_TRUSTED_HOST_DIR"]
                == "${{ steps.runtime.outputs.trusted_host }}"
            )
            assert "PPU_CI_SOURCE_DIR" not in retain_step["env"]
            publish_step = next(s for s in steps if s.get("id") == "publish")
            assert (
                publish_step["env"]["COLLECT_OUTCOME"] == "${{ steps.collect.outcome }}"
            )
            assert (
                publish_step["env"]["PPU_CI_TRUSTED_HOST_DIR"]
                == "${{ steps.runtime.outputs.trusted_host }}"
            )
            assert "PPU_CI_SOURCE_DIR" not in publish_step["env"]

    non_pr_device_jobs = [
        ("_ppu-kernel-perf.yaml", "kernel-perf"),
        ("_ppu-ops-tests.yaml", "ops-tests"),
    ]
    for filename, job_id in non_pr_device_jobs:
        assert workflow(filename)["jobs"][job_id]["runs-on"] == "8-ppu-m890p"


@pytest.mark.parametrize(
    "wf_file,job_id,cluster_id,valid_files,missing_req_files",
    [
        (
            "_ppu-upstream-reuse.yaml",
            "upstream-reuse",
            "cluster",
            {
                "reuse/runtime-identity.json": b"{}\n",
                "reuse/pytest.log": b"1 passed\n",
                "reuse/environment.log": b"ok\n",
            },
            {
                "reuse/runtime-identity.json": b"{}\n",
            },
        ),
        (
            "_ppu-pin-ut.yaml",
            "pin-unit-tests",
            "cluster",
            {
                "pin-ut.xml": b"<testsuite/>\n",
                "pin-ut.log": b"1 passed\n",
                "environment.log": b"ok\n",
            },
            {
                "pin-ut.log": b"1 passed\n",
            },
        ),
        (
            "_ppu-model-tests.yaml",
            "e2e",
            "cluster",
            {
                "serve.log": b"E2E SMOKE PASS\n",
            },
            {},
        ),
    ],
)
def test_k8s_artifact_collectors_fail_closed_on_corrupt_symlink_and_missing_outputs(
    tmp_path, wf_file, job_id, cluster_id, valid_files, missing_req_files
):
    import base64
    import io
    import tarfile

    job = workflow(wf_file)["jobs"][job_id]
    collect = next(
        s
        for s in job["steps"]
        if s.get("name") == "Collect and validate K8s pod artifacts"
    )
    nonce = "fedcba9876543210fedcba9876543210"

    def _encode_tar(
        files: dict[str, bytes], *, symlink_member: str | None = None
    ) -> tuple[bytes, list[str]]:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, content in files.items():
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                ti.mode = 0o600
                tf.addfile(ti, io.BytesIO(content))
            if symlink_member is not None:
                ti = tarfile.TarInfo(name=symlink_member)
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                tf.addfile(ti)
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(raw).decode("ascii")
        chunks = [b64[i : i + 76] for i in range(0, len(b64), 76)]
        return raw, [
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={sha} bytes={len(raw)}",
            *[
                f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}"
                for idx, chunk in enumerate(chunks)
            ],
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}",
        ]

    def _run_case(case_name: str, monitor_lines: list[str], outcome: str = "success"):
        case_dir = tmp_path / case_name
        art_dir = case_dir / "artifacts"
        log_dir = case_dir / "logs"
        (log_dir / "job-1").mkdir(parents=True)
        (log_dir / "job-1" / "monitor.log").write_text(
            "\n".join(monitor_lines) + "\n", encoding="utf-8"
        )
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", collect["run"]],
            env={
                **os.environ,
                "TRUSTED_DIR": str(ROOT),
                "ARTIFACT_MODE": collect["env"]["ARTIFACT_MODE"],
                "ART_NONCE": nonce,
                "LOG_DIR": str(log_dir),
                "JOB_NAME": "job-1",
                "PPU_CI_ARTIFACT_DIR": str(art_dir),
                "WORKER_OUTCOME": outcome,
            },
            capture_output=True,
            text=True,
        )
        return res, art_dir

    # 1. Valid bundle restores 0600 regular files.
    _, valid_lines = _encode_tar(valid_files)
    res_ok, art_ok = _run_case("valid", ["[worker-0] hello", *valid_lines])
    assert res_ok.returncode == 0, res_ok.stderr
    for rel_name, content in valid_files.items():
        p = art_ok / rel_name
        assert p.is_file() and not p.is_symlink()
        assert p.read_bytes() == content
        assert stat.S_IMODE(p.stat().st_mode) == 0o600

    # 2. Missing bundle fails closed on success, allowed on worker failure.
    res_missing, art_missing = _run_case("missing_ok", ["[worker-0] hello"], "success")
    assert res_missing.returncode != 0
    assert list(art_missing.iterdir()) == []

    res_fail_worker, _ = _run_case("missing_fail", ["[worker-0] boom"], "failure")
    assert res_fail_worker.returncode == 0

    # 3. Truncated bundle (missing END line) fails even if worker outcome is failure.
    _, valid_for_trunc = _encode_tar(valid_files)
    res_trunc, art_trunc = _run_case("trunc", valid_for_trunc[:-1], "failure")
    assert res_trunc.returncode != 0
    assert list(art_trunc.iterdir()) == []

    # 4. Symlink inside tar fails closed and leaves zero extracted files.
    sym_name = next(iter(valid_files)) + ".sym"
    _, sym_lines = _encode_tar(valid_files, symlink_member=sym_name)
    res_sym, art_sym = _run_case("sym", sym_lines, "success")
    assert res_sym.returncode != 0
    assert not any(art_sym.rglob("*"))

    # 5. Disallowed / traversal entry fails closed.
    _, bad_name_lines = _encode_tar({**valid_files, "../evil.txt": b"x"})
    res_bad, art_bad = _run_case("bad_name", bad_name_lines, "success")
    assert res_bad.returncode != 0
    assert not any(art_bad.rglob("*"))

    # 6. Missing required artifact on successful worker fails closed.
    _, miss_req_lines = _encode_tar(missing_req_files)
    res_req, _ = _run_case("miss_req", miss_req_lines, "success")
    assert res_req.returncode != 0

    # 7. Interleaved cluster-run monitor status lines inside the bundle do not corrupt decoding.
    _, inter_lines = _encode_tar(valid_files)
    interleaved = [
        "Streaming worker-0 logs; waiting for all 1 worker pods to finish",
        "[worker-0] worker start",
        inter_lines[0],
        "30s elapsed - starting=0 running=1 succeeded=0 failed=0",
        inter_lines[1],
        "All worker pods succeeded",
        *inter_lines[2:],
    ]
    res_inter, art_inter = _run_case("interleaved_monitor", interleaved, "success")
    assert res_inter.returncode == 0, res_inter.stderr
    for rel_name, content in valid_files.items():
        assert (art_inter / rel_name).read_bytes() == content

    # 8. Interleaved stray worker-0 line between chunks does not corrupt decoding.
    stray_lines = [
        "[worker-0] worker start",
        inter_lines[0],
        "[worker-0] INFO shutdown",
        *inter_lines[1:],
    ]
    res_stray, art_stray = _run_case("interleaved_worker", stray_lines, "success")
    assert res_stray.returncode == 0, res_stray.stderr
    for rel_name, content in valid_files.items():
        assert (art_stray / rel_name).read_bytes() == content
    if wf_file in {"_ppu-model-tests.yaml", "_ppu-recipe-fast-sanity.yaml"}:
        assert "INFO shutdown" in (art_stray / "runtime.log").read_text(
            encoding="utf-8"
        )

    # 9. Chunk framing tamper / error marker fails closed with zero extracted artifacts.
    tamper_cases = {
        "wrong_seq": [
            inter_lines[0],
            inter_lines[1].replace(f" {nonce} 0 ", f" {nonce} 1 ", 1),
            *inter_lines[2:],
        ],
        "wrong_count": [
            *inter_lines[:-1],
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks=999",
        ],
        "err_marker": [
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_ERROR {nonce} oversized_structured_artifact"
        ],
    }
    for case_name, bad_lines in tamper_cases.items():
        res_bad_chunk, art_bad_chunk = _run_case(case_name, bad_lines, "success")
        assert res_bad_chunk.returncode != 0
        assert not any(art_bad_chunk.rglob("*"))

    # 10. Failed worker log group fallback decodes timestamped lines cleanly while ignoring monitor status lines.
    fallback_lines = [
        "2 pods failed; inspecting events",
        "::group::Failed worker log: job-1-worker-0",
        "2026-12-03T14:30:00.100000000Z failure preamble",
        *[
            "2026-12-03T14:30:01.000000000Z " + line[len("[worker-0] ") :]
            for line in inter_lines
        ],
        "::endgroup::",
        "All worker pods finished",
    ]
    res_fb, art_fb = _run_case("failed_fallback", fallback_lines, "failure")
    assert res_fb.returncode == 0, res_fb.stderr
    for rel_name, content in valid_files.items():
        assert (art_fb / rel_name).read_bytes() == content

    # 11. Live log reconnects (partial live follow + full replay, midline replay, and interrupted live + failed snapshot) recover valid artifacts.
    reconnected_live = [
        "[worker-0] boot",
        inter_lines[0],
        inter_lines[1],
        "[worker-0] boot",
        *inter_lines,
    ]
    res_rec, art_rec = _run_case("reconnected_live_follow", reconnected_live, "success")
    assert res_rec.returncode == 0, res_rec.stderr
    for rel_name, content in valid_files.items():
        assert (art_rec / rel_name).read_bytes() == content

    reconnected_midline = [
        inter_lines[0],
        inter_lines[1][:-10] + inter_lines[0][len("[worker-0] ") :],
        *inter_lines[1:],
    ]
    res_mid, art_mid = _run_case("reconnected_midline", reconnected_midline, "success")
    assert res_mid.returncode == 0, res_mid.stderr
    for rel_name, content in valid_files.items():
        assert (art_mid / rel_name).read_bytes() == content

    interrupted_live_plus_snap = [
        *inter_lines[:2],
        "::group::Failed worker log: job-1-worker-0",
        *[
            "2026-12-03T14:30:01.000000000Z " + line[len("[worker-0] ") :]
            for line in inter_lines
        ],
        "::endgroup::",
    ]
    res_isnap, art_isnap = _run_case(
        "interrupted_live_plus_complete_snapshot", interrupted_live_plus_snap, "failure"
    )
    assert res_isnap.returncode == 0, res_isnap.stderr
    for rel_name, content in valid_files.items():
        assert (art_isnap / rel_name).read_bytes() == content

    # 12. Conflicting valid bundles for the same nonce fail closed.
    alt_files = {k: v + b"-alt" for k, v in valid_files.items()}
    _, alt_lines = _encode_tar(alt_files)
    res_conflict, art_conflict = _run_case(
        "conflicting_bundles", [*inter_lines, *alt_lines], "success"
    )
    assert res_conflict.returncode != 0
    assert not any(art_conflict.rglob("*"))


@pytest.mark.parametrize("case", ["worker", "monitor", "setup", "unset", "symlink"])
def test_k8s_pin_ut_retains_failure_logs(tmp_path, case):
    steps = workflow("_ppu-pin-ut.yaml")["jobs"]["pin-unit-tests"]["steps"]
    retain_pos = next(
        i
        for i, step in enumerate(steps)
        if step["name"] == "Retain private pin UT failure logs"
    )
    retain = steps[retain_pos]
    assert steps[retain_pos - 1]["id"] == "collect"
    upload = steps[retain_pos + 1]
    assert upload["name"] == "Upload pin UT diagnostics"
    assert "log_dir" not in upload["with"]["path"]
    assert "always()" in retain["if"]
    assert "steps.verify-trusted.outcome == 'success'" in retain["if"]
    assert "steps.cluster.outcome == 'failure'" in retain["if"]
    assert "steps.collect.outcome == 'failure'" in retain["if"]

    artifacts = tmp_path / "artifacts"
    log_dir = tmp_path / "logs"
    setup = log_dir / "_setup"
    job_dir = log_dir / "cluster-pin-ut"
    retention_root = tmp_path / "private-retention"
    for directory in (artifacts, log_dir, setup, job_dir, retention_root):
        directory.mkdir(mode=0o700)
    message = "AssertionError: the pin UT pod requires a PPU driver/device\n"
    setup_log = setup / "setup-101-2.log"
    setup_log.write_text("setup finished\n", encoding="utf-8")
    expected_logs = {setup_log.name: setup_log.read_text()}
    monitor = job_dir / "monitor.log"
    if case == "worker":
        (artifacts / "environment.log").write_text(message, encoding="utf-8")
        (artifacts / "pin-ut.xml").write_text("<testsuite/>", encoding="utf-8")
        monitor.write_text("[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK\n")
        expected_logs["environment.log"] = message
    elif case == "monitor":
        expected_logs[monitor.name] = (
            "worker failed before results could be produced\nretry \n"
        )
        monitor.write_text(
            "worker failed before results could be produced\n"
            "[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK 0123456789abcdef 0 ZGF0YQ==\n"
            "retry SAIL_K8S_ARTIFACT_BUNDLE_CHUNK 0123456789abcdef 1 ZGF0YQ==\n"
        )
    elif case == "symlink":
        monitor.symlink_to(setup_log)
    for name in ("submit.log", "unlisted.log"):
        (job_dir / name).write_text("private cluster log\n")
    if case != "setup":
        expected_logs["submit.log"] = "private cluster log\n"
    else:
        shutil.rmtree(job_dir)
        (setup / "cleanup.log").write_text("cleanup after failed setup\n")
        expected_logs["cleanup.log"] = "cleanup after failed setup\n"

    outputs = tmp_path / "github-output"
    env = {
        **os.environ,
        "TRUSTED_DIR": str(ROOT),
        "PPU_CI_SOURCE_SHA": "a" * 40,
        "PPU_CI_ARTIFACT_DIR": str(artifacts),
        "LOG_DIR": str(log_dir),
        "JOB_NAME": job_dir.name if case not in ("setup", "monitor") else "",
        "PPU_CI_PRIVATE_RESULTS_ROOT": "" if case == "unset" else str(retention_root),
        "TIER": retain["env"]["TIER"],
        "MODEL_KEY": retain["env"]["MODEL_KEY"],
        "RUNNER_TEMP": str(tmp_path / "runner-temp"),
        "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
        "GITHUB_RUN_ID": "101",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(outputs),
    }
    result = subprocess.run(
        ["bash", "-e", "-c", retain["run"]], env=env, capture_output=True, text=True
    )
    status = {"symlink": "failed", "unset": "not_configured"}.get(case, "retained")
    assert result.returncode == (1 if status == "failed" else 0), result.stderr
    assert outputs.read_text() == f"retention={status}\n"
    assert str(retention_root) not in result.stdout + result.stderr
    assert message.strip() not in result.stdout + result.stderr

    destination = retention_root / "vllm-sail" / "101-2" / "pin_ut" / "main-verified"
    if status != "retained":
        assert not destination.exists()
        return
    assert {path.name for path in destination.iterdir()} == {
        *expected_logs,
        "index.json",
    }
    index = json.loads((destination / "index.json").read_text())
    assert index["files"] == {
        name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in expected_logs.items()
    }
    for name, value in expected_logs.items():
        assert (destination / name).read_text() == value
        assert stat.S_IMODE((destination / name).stat().st_mode) == 0o600
    assert stat.S_IMODE(destination.stat().st_mode) == 0o700


def test_k8s_pin_ut_large_junit_xml_round_trips_with_interleaved_monitor_status(
    tmp_path,
):
    import xml.etree.ElementTree as ET

    entrypoint = ROOT / "scripts" / "ci" / "ppu_k8s_pod_entrypoint.sh"
    staged = tmp_path / "staged"
    container_root = tmp_path / "container_root"
    src = staged / ".ppu-test-source-100-1"
    (src / ".github").mkdir(parents=True)
    (src / ".github" / "vllm-main-verified.commit").write_text(
        ("1" * 40) + "\n", encoding="utf-8"
    )
    (src / "scripts" / "ci").mkdir(parents=True)
    wheels = staged / ".ppu-test-wheels-100-1"
    wheels.mkdir(parents=True)
    upstream = staged / ".ppu-test-upstream-100-1"
    (upstream / "vllm").mkdir(parents=True)
    (upstream / "vllm" / "__init__.py").write_text("", encoding="utf-8")

    row = '<testcase classname="suite" name="case_' + ("y" * 180) + '"/>\n'
    repeat = (4_200_000 // len(row)) + 10
    xml_body = (
        f'<testsuite tests="{repeat}">\n' + (row * repeat) + "</testsuite>\n"
    ).encode("utf-8")
    assert len(xml_body) > 4 * 1024 * 1024
    raw_xml = tmp_path / "pin-ut.xml"
    raw_xml.write_bytes(xml_body)

    inner = src / "scripts" / "ci" / "ppu_pin_ut.sh"
    inner.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'cp "{raw_xml}" "${{UT_RESULTS_DIR}}/pin-ut.xml"\n'
        'printf "pin-ut ok\\n" > "${UT_RESULTS_DIR}/pin-ut.log"\n'
        'printf "env ok\\n" > "${UT_RESULTS_DIR}/environment.log"\n',
        encoding="utf-8",
    )
    inner.chmod(0o755)

    nonce = "0123456789abcdef0123456789abcdef"
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    }
    res = subprocess.run(
        ["bash", str(entrypoint), "pin-ut"],
        env={
            **clean_env,
            "SOURCE_DIR": str(staged),
            "SAIL_K8S_CONTAINER_ROOT": str(container_root),
            "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
            "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
            "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
            "SAIL_K8S_ART_NONCE": nonce,
            "PPU_CI_SOURCE_SHA": "2" * 40,
            "PPU_CI_DEVICE_COUNT": "1",
            "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
            "NVIDIA_VISIBLE_DEVICES": "0",
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    monitor_lines = []
    for idx, line in enumerate(res.stdout.splitlines()):
        monitor_lines.append(f"[worker-0] {line}")
        if idx > 0 and idx % 20 == 0:
            monitor_lines.append(
                f"{idx}s elapsed - starting=0 running=1 succeeded=0 failed=0"
            )
    monitor_lines.append("All worker pods succeeded")

    log_dir = tmp_path / "logs"
    art_dir = tmp_path / "artifacts"
    (log_dir / "job-1").mkdir(parents=True)
    (log_dir / "job-1" / "monitor.log").write_text(
        "\n".join(monitor_lines) + "\n", encoding="utf-8"
    )

    collect = next(
        s
        for s in workflow("_ppu-pin-ut.yaml")["jobs"]["pin-unit-tests"]["steps"]
        if s.get("name") == "Collect and validate K8s pod artifacts"
    )
    col_res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", collect["run"]],
        env={
            **os.environ,
            "ARTIFACT_MODE": "pin-ut",
            "ART_NONCE": nonce,
            "LOG_DIR": str(log_dir),
            "JOB_NAME": "job-1",
            "PPU_CI_ARTIFACT_DIR": str(art_dir),
            "WORKER_OUTCOME": "success",
        },
        capture_output=True,
        text=True,
    )
    assert col_res.returncode == 0, col_res.stderr
    restored = (art_dir / "pin-ut.xml").read_bytes()
    assert restored == xml_body
    assert ET.fromstring(restored.decode("utf-8")).tag == "testsuite"


def test_e2e_select_repo_root_rejects_symlinks_and_escapes(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))
    try:
        import ppu_e2e_select as select
    finally:
        sys.path.pop(0)

    outside = tmp_path / "outside.yaml"
    outside.write_text("schema_version: ppu-serving/v1\n", encoding="utf-8")
    fake_repo = tmp_path / "repo"
    (fake_repo / "tests/ppu/policy/models").mkdir(parents=True)
    (fake_repo / "tests/ppu/recipes").mkdir(parents=True)
    pol = fake_repo / "tests/ppu/policy/models/demo.yaml"
    pol.write_text(
        "schema_version: ppu-test-policy/v1\n"
        "model_id: Qwen/Qwen3-0.6B\n"
        "hardware: zhenwu_m890\n"
        "recipe: tests/ppu/recipes/escape.yaml\n"
        "tiers:\n  fast_sanity:\n    pr_default: true\n",
        encoding="utf-8",
    )
    (fake_repo / "tests/ppu/recipes/escape.yaml").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink not allowed"):
        select.build_recipe_matrix(
            "", tier="fast_sanity", pr_default=True, repo_root=fake_repo
        )

    (fake_repo / "tests/ppu/recipes/escape.yaml").unlink()
    pol.write_text(
        "schema_version: ppu-test-policy/v1\n"
        "model_id: Qwen/Qwen3-0.6B\n"
        "hardware: zhenwu_m890\n"
        "recipe: ../../../outside.yaml\n"
        "tiers:\n  fast_sanity:\n    pr_default: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="relative without '\\.\\.'"):
        select.build_recipe_matrix(
            "", tier="fast_sanity", pr_default=True, repo_root=fake_repo
        )


def test_recipe_fast_sanity_publish_fails_closed_when_artifact_collection_fails(
    tmp_path,
):
    import base64
    import io
    import tarfile

    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    collect = next(s for s in steps if s.get("id") == "collect")
    retain = next(s for s in steps if s.get("id") == "retain")
    publish = next(s for s in steps if s.get("id") == "publish")
    nonce = "1234567890abcdef1234567890abcdef"

    def _encode_bundle() -> list[str]:
        files = {
            "results/summary.json": b'{"timings":{"eval_s":1.5}}\n',
            "provenance.json": b"{}\n",
        }
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, content in files.items():
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                ti.mode = 0o600
                tf.addfile(ti, io.BytesIO(content))
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(raw).decode("ascii")
        chunks = [b64[i : i + 76] for i in range(0, len(b64), 76)]
        return [
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={sha} bytes={len(raw)}",
            *[
                f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}"
                for idx, chunk in enumerate(chunks)
            ],
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}",
        ]

    valid_bundle = _encode_bundle()
    cases = [
        ("clean", "success", valid_bundle, 0, "pass", "not_applicable"),
        (
            "no_bundle",
            "success",
            ["[worker-0] process exited"],
            1,
            "fail",
            "artifact_collection_failed",
        ),
        (
            "incomplete_bundle",
            "success",
            valid_bundle[:-1],
            1,
            "fail",
            "artifact_collection_failed",
        ),
        (
            "worker_failed_without_bundle",
            "failure",
            ["[worker-0] process failed"],
            0,
            "fail",
            "unknown",
        ),
        (
            "pod_failed_before_worker_output",
            "failure",
            ["Cluster pod failed before streaming logs"],
            0,
            "fail",
            "runtime_setup_failed",
        ),
        (
            "worker_failed_truncated_bundle",
            "failure",
            valid_bundle[:-1],
            1,
            "fail",
            "artifact_collection_failed",
        ),
    ]

    for (
        case_name,
        worker_outcome,
        monitor_lines,
        exp_collect_rc,
        exp_status,
        exp_reason,
    ) in cases:
        case_dir = tmp_path / case_name
        logs = case_dir / "logs" / "job-1"
        logs.mkdir(parents=True)
        (logs / "monitor.log").write_text(
            "\n".join(monitor_lines) + "\n", encoding="utf-8"
        )
        art_dir = case_dir / "art"
        pub_dir = case_dir / "public"
        pub_dir.mkdir(parents=True)
        gout = case_dir / "github_output"
        ssum = case_dir / "github_summary"

        collect_res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", collect["run"]],
            env={
                **os.environ,
                "TRUSTED_DIR": str(ROOT),
                "ARTIFACT_MODE": collect["env"]["ARTIFACT_MODE"],
                "ART_NONCE": nonce,
                "LOG_DIR": str(logs.parent),
                "JOB_NAME": "job-1",
                "PPU_CI_ARTIFACT_DIR": str(art_dir),
                "WORKER_OUTCOME": worker_outcome,
            },
            capture_output=True,
            text=True,
        )
        assert collect_res.returncode == exp_collect_rc, (case_name, collect_res.stderr)
        collect_outcome = "success" if collect_res.returncode == 0 else "failure"

        base_env = {
            **os.environ,
            "PPU_CI_PRIVATE_RESULTS_ROOT": "",
            "PPU_CI_TRUSTED_HOST_DIR": str(ROOT),
            "PPU_CI_SOURCE_SHA": "a" * 40,
            "PPU_CI_ARTIFACT_DIR": str(art_dir),
            "TIER": "fast_sanity",
            "MODEL_KEY": "test-model",
            "RECIPE_OUTCOME": worker_outcome,
            "COLLECT_OUTCOME": collect_outcome,
            "GITHUB_OUTPUT": str(gout),
            "PRIVATE_DIR": str(art_dir),
            "PUBLIC_DIR": str(pub_dir),
            "GITHUB_STEP_SUMMARY": str(ssum),
            "CLUSTER_QUEUE_S": "4",
        }
        retain_res = subprocess.run(
            ["bash", "-e", "-c", retain["run"]],
            env=base_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert retain_res.returncode == 0
        retention_val = gout.read_text(encoding="utf-8").strip().split("=", 1)[1]
        assert retention_val == "not_configured"

        publish_res = subprocess.run(
            ["bash", "-e", "-c", publish["run"]],
            env={
                **base_env,
                "RETENTION_OUTCOME": "success",
                "RETENTION": retention_val,
            },
            capture_output=True,
            text=True,
            check=True,
        )
        summary_json = json.loads(
            (pub_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary_json["status"] == exp_status, case_name
        assert summary_json["retention"] == "not_configured", case_name
        assert summary_json["failure_reason"] == exp_reason, case_name
        summary_md = ssum.read_text(encoding="utf-8")
        assert f"Recipe sanity: {exp_status}\n" in summary_md
        assert f"failure_reason: {exp_reason}\n" in summary_md
        assert f"Recipe sanity: {exp_status}" in publish_res.stdout


def test_recipe_fast_sanity_collector_distinguishes_image_digest_and_config_id(
    tmp_path,
):
    import base64
    import io
    import tarfile

    collect = next(
        s
        for s in workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
        if s.get("id") == "collect"
    )
    nonce = "abcdef0123456789abcdef0123456789"
    manifest_sha = "sha256:" + ("1" * 64)
    config_sha = "sha256:" + ("2" * 64)

    def _run_with_image_id(case_name: str, image_id_raw: str) -> Path:
        case_dir = tmp_path / case_name
        logs = case_dir / "logs" / "job-1"
        logs.mkdir(parents=True)
        files = {
            "results/summary.json": b"{}\n",
            "provenance.json": b"{}\n",
            "runtime-fingerprint.json": b'{"runtime_image_id":null,"runtime_image_digest":null}\n',
        }
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, content in files.items():
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                ti.mode = 0o600
                tf.addfile(ti, io.BytesIO(content))
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(raw).decode("ascii")
        chunks = [b64[i : i + 76] for i in range(0, len(b64), 76)]
        lines = [
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={sha} bytes={len(raw)}",
            *[
                f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}"
                for idx, chunk in enumerate(chunks)
            ],
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}",
        ]
        (logs / "monitor.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (logs / "pod-status.json").write_text(
            json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {"name": "worker", "imageID": image_id_raw}
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        art_dir = case_dir / "art"
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", collect["run"]],
            env={
                **os.environ,
                "TRUSTED_DIR": str(ROOT),
                "ARTIFACT_MODE": collect["env"]["ARTIFACT_MODE"],
                "ART_NONCE": nonce,
                "LOG_DIR": str(logs.parent),
                "JOB_NAME": "job-1",
                "PPU_CI_ARTIFACT_DIR": str(art_dir),
                "WORKER_OUTCOME": "success",
            },
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        return art_dir

    art_pullable = _run_with_image_id(
        "pullable", f"example.invalid/model@{manifest_sha}"
    )
    assert (art_pullable / "runtime-image-digest.txt").read_text(
        encoding="utf-8"
    ).strip() == f"@{manifest_sha}"
    assert not (art_pullable / "runtime-image-id.txt").exists()
    fp_pullable = json.loads(
        (art_pullable / "runtime-fingerprint.json").read_text(encoding="utf-8")
    )
    prov_pullable = json.loads(
        (art_pullable / "provenance.json").read_text(encoding="utf-8")
    )
    assert fp_pullable["runtime_image_digest"] == f"@{manifest_sha}"
    assert fp_pullable["runtime_image_id"] is None
    assert prov_pullable["runtime_image_digest"] == f"@{manifest_sha}"
    assert "runtime_image_id" not in prov_pullable

    for label, image_id_input in (
        ("id_only", config_sha),
        ("docker_id", f"docker://{config_sha}"),
    ):
        art_id = _run_with_image_id(label, image_id_input)
        assert (art_id / "runtime-image-id.txt").read_text(
            encoding="utf-8"
        ).strip() == config_sha
        assert not (art_id / "runtime-image-digest.txt").exists()
        fp_id = json.loads(
            (art_id / "runtime-fingerprint.json").read_text(encoding="utf-8")
        )
        prov_id = json.loads((art_id / "provenance.json").read_text(encoding="utf-8"))
        assert fp_id["runtime_image_id"] == config_sha
        assert fp_id["runtime_image_digest"] is None
        assert prov_id["runtime_image_id"] == config_sha
        assert "runtime_image_digest" not in prov_id


def test_nightly_image_repo_neutralization_and_skipped_worker_retention(tmp_path):
    sanity_steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    tools = next(s for s in sanity_steps if s.get("id") == "tools")
    runtime_image = next(s for s in sanity_steps if s.get("id") == "runtime-image")
    retain = next(s for s in sanity_steps if s.get("id") == "retain")
    publish = next(s for s in sanity_steps if s.get("id") == "publish")
    candidate = next(s for s in sanity_steps if s.get("id") == "candidate")
    enforce = next(
        s for s in sanity_steps if s.get("name") == "Enforce model sanity verdict"
    )
    resolve_step = next(
        s
        for s in workflow("ppu-accuracy-nightly.yaml")["jobs"]["resolve-image"]["steps"]
        if s.get("id") == "resolve"
    )

    assert tools["with"]["update-environment"] is False
    assert candidate["env"]["PYTHON_BIN"] == "${{ steps.tools.outputs.python-path }}"

    for step in (runtime_image, resolve_step):
        assert step["env"]["PPU_CI_RUNTIME_IMAGE_REPO"] == ""
        assert step["env"]["PPU_CI_RUNTIME_IMAGE_REPO_V034"] == ""

    base_ctx = {
        "steps.runtime.outcome": "success",
        "steps.verify-trusted.outcome": "success",
        "steps.tools.outcome": "success",
        "steps.collect.outcome": "success",
    }
    assert (
        expression(retain["if"], {**base_ctx, "steps.recipe.outcome": "skipped"})
        is False
    )
    for recipe_outcome in ("success", "failure", "cancelled"):
        assert (
            expression(
                retain["if"], {**base_ctx, "steps.recipe.outcome": recipe_outcome}
            )
            is True
        )
    assert (
        expression(
            retain["if"],
            {
                **base_ctx,
                "steps.recipe.outcome": "skipped",
                "steps.collect.outcome": "failure",
            },
        )
        is True
    )

    private_dir = tmp_path / "private"
    public_dir = tmp_path / "public"
    private_dir.mkdir()
    public_dir.mkdir()
    summary_md = tmp_path / "summary.md"
    pub = subprocess.run(
        ["bash", "-e", "-c", publish["run"]],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "skipped",
            "RETENTION_OUTCOME": "skipped",
            "RETENTION": "",
            "MODEL_KEY": "glm-5.3-flash",
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(public_dir),
            "GITHUB_STEP_SUMMARY": str(summary_md),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Recipe sanity: not_run\nretention: not_configured\n" in pub.stdout
    published = json.loads((public_dir / "summary.json").read_text(encoding="utf-8"))
    assert published["status"] == "not_run"
    assert published["retention"] == "not_configured"
    assert (
        expression(
            enforce["if"],
            {
                "steps.publish.outcome": "success",
                "steps.publish.outputs.status": "not_run",
            },
        )
        is True
    )


def test_nightly_recipe_runtime_step_masks_all_private_directories(tmp_path):
    steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    runtime = next(s for s in steps if s.get("id") == "runtime")
    ws = tmp_path / "workspace"
    runner_tmp = tmp_path / "runner-temp"
    gh_out = tmp_path / "github-output"
    ws.mkdir()
    runner_tmp.mkdir()
    gh_out.write_text("", encoding="utf-8")
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", runtime["run"]],
        env={
            **os.environ,
            "GITHUB_WORKSPACE": str(ws),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(gh_out),
            "GITHUB_RUN_ID": "91234",
            "GITHUB_RUN_ATTEMPT": "2",
            "BUILD_RUN_ID": "91234",
            "PR_MODE": "false",
            "SKIP_WHEEL_BUILD": "false",
            "READY_EPOCH": "0",
            "TMPDIR": str(runner_tmp),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    outputs = dict(
        line.split("=", 1)
        for line in gh_out.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    masked = {
        line.removeprefix("::add-mask::")
        for line in res.stdout.splitlines()
        if line.startswith("::add-mask::")
    }
    for key in (
        "log_dir",
        "art_nonce",
        "artifacts",
        "public",
        "source",
        "trusted",
        "wheels",
    ):
        assert outputs[key] in masked, f"missing ::add-mask:: for {key}"

    # Failure counterexample: wheels mask must be emitted BEFORE mkdir -p "$wheels"
    # so a mkdir failure cannot leak the unmasked private directory path to stderr.
    blocked_ws = tmp_path / "blocked-workspace"
    blocked_ws.mkdir()
    blocked_wheels = blocked_ws / ".ppu-recipe-wheels-91234-2"
    blocked_wheels.write_text("file blocking mkdir -p", encoding="utf-8")
    gh_out_fail = tmp_path / "github-output-fail"
    gh_out_fail.write_text("", encoding="utf-8")
    fail_res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", runtime["run"]],
        env={
            **os.environ,
            "GITHUB_WORKSPACE": str(blocked_ws),
            "RUNNER_TEMP": str(runner_tmp),
            "GITHUB_OUTPUT": str(gh_out_fail),
            "GITHUB_RUN_ID": "91234",
            "GITHUB_RUN_ATTEMPT": "2",
            "BUILD_RUN_ID": "91234",
            "PR_MODE": "false",
            "SKIP_WHEEL_BUILD": "false",
            "READY_EPOCH": "0",
            "TMPDIR": str(runner_tmp),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_res.returncode != 0
    fail_masked = {
        line.removeprefix("::add-mask::")
        for line in fail_res.stdout.splitlines()
        if line.startswith("::add-mask::")
    }
    assert str(blocked_wheels) in fail_masked
    assert str(blocked_wheels) in fail_res.stderr
