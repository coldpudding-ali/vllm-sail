# SPDX-License-Identifier: Apache-2.0
import ast
import base64
import hashlib
import io
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import textwrap
import time
import types
from contextlib import suppress
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
NIGHTLY_BOT = "t-head-pr-security-bot[bot]"
NIGHTLY_BOT_ID = "339566145"
NIGHTLY_ACTORS = {
    "github.actor_id": NIGHTLY_BOT_ID,
    "github.actor": NIGHTLY_BOT,
    "github.triggering_actor": NIGHTLY_BOT,
}
CPU_UT_IMAGE_ACTION = "./.github/actions/build-cpu-ut-image"
DEFAULT_BRANCH = "${{ github.event.repository.default_branch }}"
EXPECTED_SHA = "${{ inputs.pr_head_sha || github.sha }}"
DEFAULT_REF_GUARD = (
    "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
)
EXPECTED_CLUSTER_RUN_USES = (
    "t-head/ci-infra/cluster-run@3661b2f715e378431ea06f2124fb0e78b4c1c20b"
)


def workflow(name):
    path = WORKFLOWS / name
    assert path.is_file(), f"Missing workflow: {name}"
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.y*ml")), ids=lambda p: p.name)
def test_workflows_use_english_text(path):
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        assert not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", line), (
            f"{path.name}:{line_number}: translate workflow text to English: {line}"
        )


def test_ci_assets_have_no_legacy_device_namespace():
    legacy = re.compile(r"ppu[-_]dev" + r"ice[-_]")
    violations = []
    for directory in (WORKFLOWS, ROOT / "scripts/ci"):
        for path in sorted(directory.iterdir()):
            if path.is_file() and (
                legacy.search(path.name) or legacy.search(path.read_text())
            ):
                violations.append(str(path.relative_to(ROOT)))
    assert not violations, violations


@pytest.mark.parametrize(
    "relative_path",
    [".github/workflows/ppu-diagnostics.yaml", "scripts/ci/ppu_ops_probe.py"],
)
def test_standalone_diagnostic_assets_are_removed(relative_path):
    assert not (ROOT / relative_path).exists(), relative_path


def find_step(steps, **fields):
    for step in steps:
        if all(step.get(key) == value for key, value in fields.items()):
            return step
    pytest.fail(f"Missing workflow step matching {fields}")


def run_shell(script, *, env=None, output=None, strict=False, cwd=None, check=False):
    """Run a workflow snippet with a resolved environment and a fresh output path."""
    env = dict(os.environ if env is None else env)
    if output is not None:
        env["GITHUB_OUTPUT"] = str(output)
    options = ["-euo", "pipefail"] if strict else ["-e"]
    return subprocess.run(
        ["bash", *options, "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def read_github_file(path):
    """Read single-line entries from a GITHUB_OUTPUT or GITHUB_ENV file."""
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def fake_ci_checkout(path, scripts=None):
    ci_dir = path / "scripts/ci"
    ci_dir.mkdir(parents=True)
    for helper in ("ppu_ci_pyyaml.sh", "ppu_ci_plan.py"):
        shutil.copy2(ROOT / "scripts/ci" / helper, ci_dir)
    for name, text in (scripts or {}).items():
        (ci_dir / name).write_text(text, encoding="utf-8")
    return path


def write_monitor_log(log_dir, lines):
    monitor = log_dir / "job-1/monitor.log"
    monitor.parent.mkdir(parents=True)
    monitor.write_text("\n".join(lines) + "\n", encoding="utf-8")


def encode_artifact_bundle(files, nonce, *, symlink_member=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name=name)
            member.size = len(content)
            member.mode = 0o600
            archive.addfile(member, io.BytesIO(content))
        if symlink_member is not None:
            member = tarfile.TarInfo(name=symlink_member)
            member.type = tarfile.SYMTYPE
            member.linkname = "/etc/passwd"
            archive.addfile(member)
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    chunks = [b64[i : i + 76] for i in range(0, len(b64), 76)]
    return raw, [
        f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={digest} bytes={len(raw)}",
        *[
            f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}"
            for idx, chunk in enumerate(chunks)
        ],
        f"[worker-0] SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}",
    ]


def checkouts(job):
    return [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    ]


@pytest.mark.parametrize("recipe_root", ["recipes/models", "tests/ppu/recipes"])
def test_fast_sanity_preflight_resolves_both_recipe_layouts(tmp_path, recipe_root):
    runtime = workflow("ppu-build-and-test.yaml")["jobs"]["runtime-image"]
    steps = {step.get("id"): step for step in runtime["steps"]}
    candidate = tmp_path / "candidate"
    ci_dir = candidate / "scripts/ci"
    shutil.copytree(ROOT / "scripts/ci", ci_dir)
    candidate_selector = ci_dir / "ppu_e2e_select.py"
    candidate_selector.write_text(
        'raise SystemExit("candidate selector executed")\n'
        + candidate_selector.read_text()
    )

    model_path = "Qwen/Qwen3.8-27B.yaml"
    recipe_path = f"{recipe_root}/{model_path}"
    recipe = candidate / recipe_path
    recipe.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "recipes/models" / model_path, recipe)
    policy_path = "tests/ppu/policy/models/qwen3.8-27b.yaml"
    policy = candidate / policy_path
    policy.parent.mkdir(parents=True)
    policy.write_text(
        (ROOT / policy_path)
        .read_text()
        .replace(f"recipes/models/{model_path}", recipe_path)
    )

    output = tmp_path / "github-output"
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path),
        "SOURCE_DIR": str(candidate),
        "TRUSTED_DIR": str(ROOT),
        "RUN_ALL_TESTS": "false",
        "CHANGED_FILES_JSON": json.dumps([recipe_path]),
    }
    subprocess.run(["bash", "-e", "-c", steps["recipe"]["run"]], env=env, check=True)
    assert output.read_text() == "supported=true\n"
    subprocess.run(
        ["bash", "-e", "-c", steps["recipe_matrix"]["run"]], env=env, check=True
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["allow_empty"] == "true"
    entries = json.loads(values["recipe_matrix"])["include"]
    assert [entry["key"] for entry in entries] == ["qwen3.8-27b"]
    assert entries[0]["recipe_path"] == recipe_path


def _assert_cluster_runner_container(job):
    assert job["runs-on"] == "sail-cluster"
    assert job["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}
    assert job["defaults"] == {"run": {"shell": "bash"}}


@pytest.mark.parametrize(
    "name,job_id,ref",
    [
        ("run-ci-command.yml", "command", DEFAULT_BRANCH),
        ("ppu-pr-ci.yaml", "validate", "${{ github.sha }}"),
        ("ppu-pr-ci.yaml", "report", "${{ github.sha }}"),
        ("ppu-pr-nightly.yaml", "validate", "${{ github.sha }}"),
        ("ppu-pr-nightly.yaml", "report", "${{ github.sha }}"),
        ("ppu-preview-report.yaml", "preview", "${{ github.sha }}"),
    ],
)
def test_control_jobs_only_execute_trusted_code(name, job_id, ref):
    job = workflow(name)["jobs"][job_id]
    _assert_cluster_runner_container(job)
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
        if name in {"run-ci-command.yml", "ppu-pr-nightly.yaml"}
        else "scripts.ci.ppu_ci_command"
    )
    assert f"python3 -m {module} {job_id}" in run_steps
    if name == "ppu-pr-ci.yaml":
        assert DEFAULT_REF_GUARD in job.get("if", checkout.get("if", "")) or (
            job_id == "report"
            and all(DEFAULT_REF_GUARD in step.get("if", "") for step in job["steps"])
        )


def _resolve_job_runner_labels(job: dict) -> list[str]:
    if "runs-on" not in job:
        return []
    raw_runs_on = job["runs-on"]
    raw_labels: list[object]
    if isinstance(raw_runs_on, dict):
        raw_labels = list(raw_runs_on.get("labels") or [])
    elif isinstance(raw_runs_on, list):
        raw_labels = list(raw_runs_on)
    else:
        raw_labels = [raw_runs_on]

    matrix = job.get("strategy", {}).get("matrix", {})
    matrix_vars: dict[str, list[object]] = {}
    if isinstance(matrix, dict):
        for key, value in matrix.items():
            if key in {"include", "exclude"}:
                continue
            if isinstance(value, list):
                matrix_vars.setdefault(key, []).extend(value)
        for row in matrix.get("include") or []:
            if isinstance(row, dict):
                for key, value in row.items():
                    matrix_vars.setdefault(key, []).append(value)

    resolved: list[str] = []
    for entry in raw_labels:
        assert isinstance(entry, str), f"unsupported runs-on entry: {entry!r}"
        expr = re.fullmatch(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}", entry.strip())
        if expr is not None:
            key = expr.group(1)
            values = matrix_vars.get(key)
            assert values, f"unresolvable matrix runner expression: {entry}"
            for value in values:
                assert isinstance(value, str) and "${{" not in value, (
                    f"invalid matrix runner value: {value!r}"
                )
                resolved.append(value)
            continue
        assert "${{" not in entry, f"unresolvable dynamic runs-on expression: {entry}"
        resolved.append(entry)
    return resolved


def _assert_job_runner_policy(job: dict, job_id: str, *, allow_hosted: bool) -> None:
    labels = _resolve_job_runner_labels(job)
    if not allow_hosted:
        assert not {"ubuntu-latest", "ubuntu-24.04"}.intersection(labels), job_id
    if "ubuntu-slim" in labels:
        assert 0 < job.get("timeout-minutes", 0) <= 15, job_id
        assert not any(
            step.get("uses", "").startswith("actions/setup-python@")
            for step in job["steps"]
        ), job_id


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.y*ml")), ids=lambda p: p.name)
def test_workflow_runner_policy(path):
    for job_id, job in workflow(path.name)["jobs"].items():
        _assert_job_runner_policy(
            job,
            job_id,
            allow_hosted=(
                path.name
                in {"ut.yaml", "build-cpu-ut-image.yaml", "publish-public-wiki.yaml"}
            ),
        )


def test_workflow_runner_policy_rejects_matrix_runner_bypasses():
    valid_slim = {
        "runs-on": "${{ matrix.runner }}",
        "timeout-minutes": 15,
        "strategy": {"matrix": {"runner": ["ubuntu-slim", "sail-cluster"]}},
        "steps": [{"run": "python3 --version"}],
    }
    _assert_job_runner_policy(valid_slim, "valid", allow_hosted=False)

    hosted_matrix = {
        **valid_slim,
        "strategy": {"matrix": {"runner": ["sail-cluster", "ubuntu-latest"]}},
    }
    with pytest.raises(AssertionError, match="hosted_matrix"):
        _assert_job_runner_policy(hosted_matrix, "hosted_matrix", allow_hosted=False)

    hosted_2404_matrix = {
        **valid_slim,
        "strategy": {"matrix": {"runner": ["ubuntu-24.04"]}},
    }
    with pytest.raises(AssertionError, match="hosted_2404"):
        _assert_job_runner_policy(hosted_2404_matrix, "hosted_2404", allow_hosted=False)

    over_timeout_slim = {
        **valid_slim,
        "timeout-minutes": 16,
        "strategy": {"matrix": {"runner": ["ubuntu-slim"]}},
    }
    with pytest.raises(AssertionError, match="over_timeout"):
        _assert_job_runner_policy(over_timeout_slim, "over_timeout", allow_hosted=False)

    setup_python_slim = {
        **valid_slim,
        "strategy": {"matrix": {"runner": ["ubuntu-slim"]}},
        "steps": [{"uses": "actions/setup-python@v5"}],
    }
    with pytest.raises(AssertionError, match="setup_py_slim"):
        _assert_job_runner_policy(
            setup_python_slim, "setup_py_slim", allow_hosted=False
        )

    unresolvable_dynamic = {
        "runs-on": "${{ inputs.runner }}",
        "timeout-minutes": 10,
        "steps": [{"run": "true"}],
    }
    with pytest.raises(AssertionError, match="unresolvable dynamic runs-on"):
        _assert_job_runner_policy(
            unresolvable_dynamic, "dynamic_expr", allow_hosted=False
        )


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
    assert fallback["env"] == {
        "PR_NUMBER": "${{ github.event.issue.number }}",
        "COMMENT_ID": "${{ github.event.comment.id }}",
        "COMMENT_LOGIN": "${{ github.event.comment.user.login }}",
    }
    assert "context.payload" not in fallback["with"]["script"]
    assert "context.issue" not in fallback["with"]["script"]
    assert "ppu-ci-command:" in fallback["with"]["script"]
    assert "context.runId" in fallback["with"]["script"]


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.y*ml")), ids=lambda p: p.name)
def test_workflows_avoid_pull_request_target(path):
    config = workflow(path.name)
    # PyYAML treats an unquoted 'on' as True.
    triggers = config["on"] if "on" in config else config[True]
    assert "pull_request_target" not in triggers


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
    for job_id in ("validate", "report"):
        assert config["jobs"][job_id]["concurrency"] == {
            "group": "ppu-ci-command-${{ inputs.pr_number }}",
            "cancel-in-progress": False,
            "queue": "max",
        }
    for job_id in ("cpu", "ppu"):
        assert "concurrency" not in config["jobs"][job_id]


@pytest.mark.parametrize("name", ["ppu-pr-ci.yaml", "ppu-pr-nightly.yaml"])
def test_pr_image_selection_follows_authorization_on_the_trusted_checkout(name):
    config = workflow(name)
    assert "image_digest" not in config[True]["workflow_dispatch"]["inputs"]
    jobs = config["jobs"]
    validate = jobs["validate"]
    assert validate["steps"][1]["run"].endswith(" validate")
    if name == "ppu-pr-nightly.yaml":
        job = jobs["select"]
        assert job["needs"] == "validate"
        checkout, image, candidate = job["steps"][:3]
        assert checkout["with"]["sparse-checkout"].splitlines() == [
            "scripts/ci",
            "tests/ppu/policy/models",
        ]
        assert candidate["with"]["ref"] == "${{ inputs.head_sha }}"
    else:
        job = validate
        checkout, _, image = job["steps"]
    assert job["outputs"]["image_digest"] == "${{ steps.image.outputs.image_digest }}"
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert image["id"] == "image"
    assert image["env"]["PPU_CI_MANIFEST_PULL_AUTH"] == (
        "${{ secrets.PPU_CI_MANIFEST_PULL_AUTH }}"
    )
    assert all(
        "PPU_CI_MANIFEST_PULL_AUTH" not in step.get("env", {})
        for other in jobs.values()
        for step in other.get("steps", [])
        if step is not image
    )
    assert image["run"] == "python3 -m scripts.ci.ppu_pr_image"
    assert image["env"]["HEAD_SHA"] == "${{ inputs.head_sha }}"
    assert image["env"]["PR_NUMBER"] == "${{ inputs.pr_number }}"


def test_executor_separates_read_only_pr_execution_and_always_reporting():
    jobs = workflow("ppu-pr-ci.yaml")["jobs"]
    cpu = jobs["cpu"]
    assert cpu["needs"] == "validate"
    assert cpu["if"] == "needs.validate.outputs.run_cpu == 'true'"
    assert cpu["uses"] == "./.github/workflows/ut.yaml"
    assert cpu["permissions"] == {"contents": "read"}
    assert cpu["with"] == {
        "pr_head_sha": "${{ inputs.head_sha }}",
        "pr_number": "${{ inputs.pr_number }}",
        "pr_head_ref": "${{ needs.validate.outputs.pr_head_ref }}",
    }
    assert "secrets" not in cpu
    ppu = jobs["ppu"]
    assert ppu["needs"] == "validate"
    assert ppu["uses"] == "./.github/workflows/ppu-build-and-test.yaml"
    assert ppu["permissions"] == {"contents": "read", "actions": "read"}
    assert "secrets" not in ppu
    assert ppu["with"] == {
        "pr_head_sha": "${{ inputs.head_sha }}",
        "image_digest": "${{ needs.validate.outputs.image_digest }}",
        "skip_ppu": "${{ needs.validate.outputs.skip_ppu == 'true' }}",
        "existing_build_run_id": "${{ needs.validate.outputs.existing_build_run_id }}",
        "resolve_native_donors": True,
        "wheel_source_sha": "${{ needs.validate.outputs.wheel_source_sha }}",
        "run_all_tests": "${{ needs.validate.outputs.run_all_tests == 'true' }}",
        "changed_files": "${{ needs.validate.outputs.changed_files }}",
        "upstream_reuse_only": "${{ needs.validate.outputs.upstream_reuse_only == 'true' }}",
        "preview_lanes": "${{ needs.validate.outputs.preview_lanes }}",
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
    assert step["env"]["INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    assert step["env"]["DEFAULT_BRANCH"] == DEFAULT_BRANCH
    assert "continue-on-error" not in step
    assert validate["outputs"] == {
        key: "${{ steps." + step["id"] + ".outputs." + key + " }}"
        for key in (
            "pr_head_ref",
            "run_cpu",
            "skip_ppu",
            "existing_build_run_id",
            "wheel_source_sha",
            "run_all_tests",
            "changed_files",
            "upstream_reuse_only",
            "preview_lanes",
        )
    } | {"image_digest": "${{ steps.image.outputs.image_digest }}"}
    report = jobs["report"]
    assert report["if"] == "always()"
    assert report["needs"] == ["validate", "cpu", "ppu"]
    assert all("always()" in step["if"] for step in report["steps"])
    step = next(step for step in report["steps"] if "run" in step)
    assert step["env"]["NEEDS"] == "${{ toJSON(needs) }}"
    assert step["env"]["INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    assert step["env"]["DEFAULT_BRANCH"] == DEFAULT_BRANCH
    assert "continue-on-error" not in step
    assert step["run"] == "python3 -m scripts.ci.ppu_ci_command report"


@pytest.mark.parametrize(
    "name",
    [
        "ppu-build-and-test.yaml",
        "_ppu-build.yaml",
        "_ppu-pin-ut.yaml",
        "_ppu-model-tests.yaml",
        "_ppu-upstream-reuse.yaml",
        "ppu-debug.yaml",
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
        ("_ppu-upstream-reuse.yaml", ["plan", "cpu", "upstream-reuse"]),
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
            step
            for step in checkouts(job)
            if step.get("id") not in {"donor-checkout", "bootstrap-checkout"}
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
        if job_id in {"pin-unit-tests", "upstream-reuse"}:
            upstream = find_step(
                checkouts(job), name="Check out pinned upstream source"
            )
            assert upstream["with"] == {
                "repository": "vllm-project/vllm",
                "ref": "${{ steps.upstream.outputs.ref }}",
                "path": "${{ steps.runtime.outputs.upstream_rel }}",
                "persist-credentials": False,
            }
            verify = job["steps"][job["steps"].index(upstream) + 1]
            assert verify["env"]["EXPECTED_SHA"] == upstream["with"]["ref"]
            assert (
                verify["env"]["UPSTREAM_DIR"] == "${{ steps.runtime.outputs.upstream }}"
            )
            assert 'rev-parse HEAD)" = "$EXPECTED_SHA"' in verify["run"]


@pytest.mark.parametrize(
    "name,job_id",
    [
        ("_ppu-build.yaml", "build"),
        ("_ppu-pin-ut.yaml", "pin-unit-tests"),
        ("_ppu-model-tests.yaml", "prepare"),
        ("_ppu-model-tests.yaml", "e2e"),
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


def _different_owner_env(cwd, *git_options):
    env = {
        **os.environ,
        "LC_ALL": "C",
        "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "",
    }
    untrusted = subprocess.run(
        ["git", *git_options, "rev-parse", "HEAD"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert untrusted.returncode != 0
    assert "dubious ownership" in untrusted.stderr
    return env


def test_pr_nightly_candidate_sha_check_allows_different_owner_and_rejects_wrong_sha(
    tmp_path,
):
    candidate = tmp_path / "candidate"
    subprocess.run(["git", "init", "-q", str(candidate)], check=True)
    sha = "a" * 40
    (candidate / ".git" / "HEAD").write_text(sha + "\n")
    env = _different_owner_env(tmp_path, "-C", "candidate")

    steps = workflow("ppu-pr-nightly.yaml")["jobs"]["select"]["steps"]
    run = next(step["run"] for step in steps if step.get("id") == "select")
    verify = run[: run.index("python3 -m scripts.ci.ppu_pr_nightly")]
    assert "safe.directory" in verify
    for expected, returncode in ((sha, 0), ("b" * 40, 1)):
        result = subprocess.run(
            ["bash", "-e", "-c", verify],
            cwd=tmp_path,
            env={**env, "HEAD_SHA": expected},
            capture_output=True,
            text=True,
        )
        assert result.returncode == returncode, result.stderr
        assert not result.stderr


def test_recipe_validate_changed_model_paths_allows_different_owner(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("commit", "--allow-empty", "--no-gpg-sign", "-qm", "base")
    base_sha = git("rev-parse", "HEAD")
    recipe_path = "recipes/models/demo.yaml"
    (repo / recipe_path).parent.mkdir(parents=True)
    (repo / recipe_path).write_text("name: demo\n")
    git("add", recipe_path)
    git("commit", "--no-gpg-sign", "-qm", "add demo recipe")

    env = {**_different_owner_env(repo), "BASE_SHA": base_sha}
    untrusted = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            f"{base_sha}...HEAD",
            "--",
            "recipes/models",
            "tests/ppu/policy",
            "tests/e2e/models",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert untrusted.returncode != 0
    # Some Git versions treat an untrusted repo as absent and fall back to --no-index.
    assert (
        "dubious ownership" in untrusted.stderr
        or "not a git repository" in untrusted.stderr.lower()
        or "--no-index" in untrusted.stderr.lower()
    )

    steps = workflow("recipe-validate.yaml")["jobs"]["validate"]["steps"]
    run = next(
        step["run"] for step in steps if "ppu_recipe.py diff" in step.get("run", "")
    )
    block = re.search(r'^repo_dir=.*?^changed_model_paths=.*?\)"$', run, re.M | re.S)
    assert block is not None
    assert "safe.directory" in block[0]
    command = block[0] + '\nprintf "%s\\n" "$changed_model_paths"'
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", command],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{recipe_path}\n"


def test_pr_pipeline_structure():
    config = workflow("ppu-build-and-test.yaml")
    assert set(config[True]) == {"workflow_call", "pull_request"}
    call = config[True]["workflow_call"]
    assert "secrets" not in call
    inputs = call["inputs"]
    assert inputs["pr_head_sha"]["type"] == "string"
    assert inputs["pr_head_sha"]["required"] is True
    assert not {"runtime_version", "skip_device_tests"} & inputs.keys()
    for flag in ("skip_ppu", "resolve_native_donors", "upstream_reuse_only"):
        assert inputs[flag]["type"] == "boolean"
        assert inputs[flag]["default"] is False
    assert inputs["existing_build_run_id"]["default"] == ""
    assert inputs["preview_lanes"]["type"] == "string"
    assert inputs["preview_lanes"]["default"] == ""
    jobs = config["jobs"]
    assert all("secrets" not in job for job in jobs.values())
    runtime = jobs["runtime-image"]
    assert "!inputs.skip_ppu" in runtime["if"]
    resolve = next(step for step in runtime["steps"] if step.get("id") == "image")
    assert "ppu_ci_images.py" in resolve["run"]
    assert "PPU_CI_RUNTIME_IMAGE" not in resolve.get("env", {})
    # Preflight probes determine which device lanes are applicable.
    outputs = runtime["outputs"]
    assert outputs["upstream_reuse"] == "${{ steps.reuse.outputs.supported }}"
    assert outputs["recipe_sanity"] == "${{ steps.recipe.outputs.supported }}"
    assert (
        outputs["recipe_allow_empty"]
        == "${{ steps.recipe_matrix.outputs.allow_empty }}"
    )
    assert (
        outputs["recipe_matrix"] == "${{ steps.recipe_matrix.outputs.recipe_matrix }}"
    )
    assert outputs["recipe_lanes"] == "${{ steps.recipe_matrix.outputs.recipe_lanes }}"
    assert outputs["ready_epoch"] == "${{ steps.ready.outputs.ready_epoch }}"
    assert jobs["build"]["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert jobs["build"]["with"]["pr_head_sha"] == EXPECTED_SHA
    assert set(jobs["gate"]["needs"]) == jobs.keys() - {"gate"}
    assert "always()" in jobs["gate"]["if"]
    gate = jobs["gate"]["steps"][0]
    assert gate["env"] == {
        "JOB_RESULTS": "${{ toJSON(needs) }}",
        "SKIP_PPU": "${{ inputs.skip_ppu }}",
        "UPSTREAM_REUSE_ONLY": "${{ inputs.upstream_reuse_only || needs.runtime-image.outputs.preview_reuse_only == 'true' }}",
        "PREVIEW_LANES": "${{ inputs.preview_lanes || '' }}",
        "RUN_ALL_TESTS": "${{ inputs.run_all_tests || '' }}",
        "EXISTING_BUILD_RUN_ID": "${{ inputs.existing_build_run_id || '' }}",
        "WHEEL_SOURCE_SHA": "${{ inputs.wheel_source_sha || '' }}",
    }
    for job_id, target in (
        ("pin-unit-tests", "_ppu-pin-ut.yaml"),
        ("model-tests", "_ppu-model-tests.yaml"),
        ("recipe-sanity", "_ppu-recipe-fast-sanity.yaml"),
        ("upstream-reuse", "_ppu-upstream-reuse.yaml"),
    ):
        job = jobs[job_id]
        assert job["uses"] == f"./.github/workflows/{target}"
        assert set(job["needs"]) == {"runtime-image", "build"}
        assert "!cancelled()" in job["if"]
        forwarded = job["with"]
        assert forwarded["pr_mode"] is True
        assert forwarded["image_digest"] == "${{ inputs.image_digest || '' }}"
        assert forwarded["pr_head_sha"] == EXPECTED_SHA
        assert forwarded["wheel_source_sha"] == "${{ inputs.wheel_source_sha || '' }}"
        assert forwarded["build_run_id"] == (
            "${{ inputs.existing_build_run_id || github.run_id }}"
        )

    recipe = jobs["recipe-sanity"]
    assert recipe["strategy"]["matrix"] == (
        "${{ fromJson(needs.runtime-image.outputs.recipe_lanes || '{\"include\":[]}') }}"
    )
    assert recipe["with"]["hardware"] == "${{ matrix.hardware }}"
    assert recipe["with"]["recipe_matrix"] == "${{ matrix.models }}"
    assert recipe["with"]["ready_epoch"] == (
        "${{ needs.build.outputs.ready_epoch || needs.runtime-image.outputs.ready_epoch || '' }}"
    )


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
            "EXISTING_BUILD_RUN_ID": "",
            "WHEEL_SOURCE_SHA": "",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "PPU CI skipped: no PPU-impacting changes" in result.stdout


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


def _gate_code(build_jobs):
    script = build_jobs["gate"]["steps"][0]["run"]
    script = script.removeprefix("python3 - <<'PYTHON'\n").removesuffix("PYTHON\n")
    return compile(script, "ppu-ci-gate", "exec")


@pytest.mark.parametrize("recipe", ["true", "false"])
@pytest.mark.parametrize(
    "lanes",
    ["pin", "models", "upstream", "pin models", "pin upstream", "models upstream"],
)
def test_partial_preview_reuse_runs_only_missing_lanes(
    build_jobs, monkeypatch, recipe, lanes
):
    context = {
        "github.event_name": "workflow_dispatch",
        "inputs.preview_lanes": lanes,
        "inputs.skip_ppu": False,
        "needs.runtime-image.result": "success",
        "needs.runtime-image.outputs.upstream_reuse": "true",
        "needs.runtime-image.outputs.recipe_sanity": recipe,
        "needs.build.result": "success",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    preview = {
        **context,
        "github.event_name": "pull_request",
        "github.event.pull_request.labels.*.name": ["ci-preview"],
    }
    code = _gate_code(build_jobs)
    for key, value in build_jobs["gate"]["steps"][0]["env"].items():
        if key != "JOB_RESULTS":
            resolved = expression(value, context)
            monkeypatch.setenv(
                key, str(resolved).lower() if isinstance(resolved, bool) else resolved
            )
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    results = {
        "runtime-image": {"result": "success", "outputs": {"recipe_sanity": recipe}},
        "build": {"result": "success"},
    }
    selected = {
        "pin-unit-tests": "pin",
        "recipe-sanity" if recipe == "true" else "model-tests": "models",
        "upstream-reuse": "upstream",
    }
    for job in ("pin-unit-tests", "model-tests", "recipe-sanity", "upstream-reuse"):
        run = job in selected and selected[job] not in lanes.split()
        assert expression(build_jobs[job]["if"], context) is run
        assert expression(build_jobs[job]["if"], preview) is (job in selected)
        results[job] = {"result": "success" if run else "skipped"}
    monkeypatch.setenv("JOB_RESULTS", json.dumps(results))
    exec(code, {})
    for job in selected:
        wrong = "success" if results[job]["result"] == "skipped" else "skipped"
        monkeypatch.setenv(
            "JOB_RESULTS", json.dumps({**results, job: {"result": wrong}})
        )
        with pytest.raises(SystemExit, match=job):
            exec(code, {})


@pytest.mark.parametrize(
    "override,reason",
    [
        ({"GITHUB_EVENT_NAME": "pull_request"}, "Only formal PR CI"),
        ({"SKIP_PPU": "true"}, "Cannot combine"),
        ({"UPSTREAM_REUSE_ONLY": "true"}, "Cannot combine"),
        ({"PREVIEW_LANES": "pin models upstream"}, "partial set"),
        ({"PREVIEW_LANES": "pin pin"}, "partial set"),
        ({"PREVIEW_LANES": "upstream pin"}, "partial set"),
        ({"PREVIEW_LANES": "unknown"}, "partial set"),
    ],
)
def test_gate_rejects_unverified_preview_skips(
    build_jobs, monkeypatch, override, reason
):
    env = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "PREVIEW_LANES": "pin",
        "SKIP_PPU": "false",
        "UPSTREAM_REUSE_ONLY": "false",
        "JOB_RESULTS": "{}",
    }
    for key, value in {**env, **override}.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit, match=reason):
        exec(_gate_code(build_jobs), {})


def test_gate_rejects_skipped_device_tests_after_successful_build():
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
        "EXISTING_BUILD_RUN_ID": "",
        "WHEEL_SOURCE_SHA": "",
    }
    result = subprocess.run(
        ["bash", "-e", "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "pin-unit-tests did not succeed: skipped" in result.stderr


@pytest.mark.parametrize(
    "filename", ["ppu-accuracy-nightly.yaml", "ppu-pr-nightly.yaml"]
)
def test_ppu_nightly_workflows_disable_cache(filename):
    assert workflow(filename)["cache-mode"] == "none"


def test_debug_structure():
    config = workflow("ppu-debug.yaml")
    assert set(config[True]) == {"workflow_dispatch"}
    inputs = config[True]["workflow_dispatch"]["inputs"]
    assert inputs["build_run_id"]["required"] is True
    assert inputs["wheel_source_sha"]["required"] is True
    for job_id, target in (
        ("pin-unit-tests", "_ppu-pin-ut.yaml"),
        ("model-tests", "_ppu-model-tests.yaml"),
    ):
        job = config["jobs"][job_id]
        assert job["uses"] == f"./.github/workflows/{target}"
        forwarded = job["with"]
        assert forwarded["pr_mode"] is False
        assert forwarded["build_run_id"] == "${{ inputs.build_run_id }}"
        assert forwarded["wheel_source_sha"] == "${{ inputs.wheel_source_sha }}"


def test_build_leaf_preserves_retry_identity_and_image_output():
    config = workflow("_ppu-build.yaml")
    assert set(config[True]) == {"workflow_call"}
    call = config[True]["workflow_call"]
    for override in ("build_image", "vllm_ref"):
        assert call["inputs"][override]["default"] == ""
    assert call["inputs"]["resolve_native_donors"]["default"] is False
    assert call["inputs"]["diagnostics_mode"]["default"] == "public"
    assert not call["inputs"]["diagnostics_mode"].get("required", False)
    assert call["outputs"]["image"]["value"] == "${{ jobs.build.outputs.image }}"
    assert (
        call["outputs"]["ready_epoch"]["value"]
        == "${{ jobs.build.outputs.ready_epoch }}"
    )
    build = config["jobs"]["build"]
    # The controller identifies successful wheel builds by the leaf job name on retry.
    assert build["name"] == "PPU wheel build"
    assert build["outputs"]["image"] == "${{ steps.image.outputs.image }}"
    assert build["outputs"]["ready_epoch"] == "${{ steps.ready.outputs.ready_epoch }}"
    for key in ("repo", "commit", "branch", "tag"):
        assert build["outputs"][key] == f"${{{{ steps.source.outputs.{key} }}}}"
        assert call["outputs"][key]["value"] == f"${{{{ jobs.build.outputs.{key} }}}}"
    assert "if" not in build
    package = next(
        step for step in build["steps"] if "build_ppu_wheels.sh" in step.get("run", "")
    )
    assert (
        package["env"]["VLLM_SAIL_SANITIZE_PUBLIC_BUILD"]
        == "${{ inputs.diagnostics_mode == 'public' && '1' || '0' }}"
    )
    diagnostics = [
        step
        for step in build["steps"]
        if step.get("uses") == "actions/upload-artifact@v4"
        and step["with"]["name"] == "ppu-build-diagnostics-${{ github.run_id }}"
    ]
    (pub_diag,) = (
        s for s in diagnostics if "inputs.diagnostics_mode == 'public'" in s["if"]
    )
    (raw_diag,) = (s for s in diagnostics if s is not pub_diag)
    assert all("always()" in s["if"] for s in diagnostics)
    assert "inputs.diagnostics_mode != 'public'" in raw_diag["if"]
    assert "steps.sanitize_diagnostics.outcome == 'success'" in pub_diag["if"]
    assert pub_diag["with"]["path"] == "artifacts/build-manifest.txt"
    image_id = next(
        step for step in build["steps"] if step.get("id") == "build-image-id"
    )
    assert image_id["env"] == {"CONTAINER_ID": "${{ job.container.id }}"}
    assert image_id["continue-on-error"] is True
    assert build["steps"].index(image_id) < build["steps"].index(checkouts(build)[0])
    role = next(step for step in build["steps"] if step.get("id") == "donor-checkout")
    assert "if" not in role and "continue-on-error" not in role
    assert role["with"]["path"] == "trusted"
    assert role["with"]["ref"] == (
        "${{ github.event_name == 'pull_request' && format('refs/heads/{0}', github.event.repository.default_branch) || github.sha }}"
    )
    assert role["with"]["persist-credentials"] is False
    select = next(step for step in build["steps"] if step.get("id") == "donors")
    assert select["if"] == "inputs.resolve_native_donors"
    assert select["continue-on-error"] is True
    verify = find_step(build["steps"], id="trusted")
    assert verify["working-directory"] == select["working-directory"] == "trusted"
    assert "rev-parse HEAD" in verify["run"]
    assert "steps.donor-checkout.outputs.commit" in verify["env"]["EXPECTED_SHA"]
    assert select["run"] == "python3 -m scripts.ci.ppu_wheel_donors"
    candidate = find_step(build["steps"], name="Check out vLLM SAIL")
    assert candidate["with"]["path"] == package["working-directory"] == "candidate"
    assert build["steps"].index(verify) < build["steps"].index(select)
    assert build["steps"].index(select) < build["steps"].index(candidate)
    assert (
        'bash ../trusted/scripts/ci/build_ppu_wheels.sh --source-dir "$PWD"'
        in package["run"]
    )
    assert (
        package["env"]["EXPECTED_SAIL_COMMIT"] == "${{ steps.source.outputs.commit }}"
    )
    for step in build["steps"]:
        assert "${{" not in step.get("run", "")
        assert "${{" not in step.get("with", {}).get("script", "")
    assert select["env"]["CANDIDATE_SHA"] == "${{ inputs.pr_head_sha || github.sha }}"
    assert select["env"]["DEFAULT_BRANCH"] == DEFAULT_BRANCH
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
    assert (
        package["env"]["VLLM_SAIL_BUILD_IMAGE_ID"]
        == "${{ steps.build-image-id.outputs.image_id }}"
    )
    assert (
        package["env"]["VLLM_SAIL_NATIVE_REUSE_ROOT"]
        == "${{ runner.temp }}/ppu-native-donors"
    )
    for slot in (1, 2, 3, "upstream"):
        assert package["env"][f"SOURCE_{str(slot).upper()}"] == (
            f"${{{{ steps.donor-{slot}.outcome == 'success' && steps.donors.outputs.source_{slot} || '' }}}}"
        )


def test_fast_sanity_only_trusted_probe_sees_dataset_root():
    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    probe = find_step(steps, id="mount-probe")
    mounts = find_step(steps, id="mounts")
    worker = find_step(steps, id="recipe")
    assert probe["if"] == "inputs.pr_mode"
    assert probe["uses"] == worker["uses"] == EXPECTED_CLUSTER_RUN_USES
    assert probe["with"]["default_nas_mounts"] == "none"
    assert probe["with"]["host_volumes"] == "/nas_aisw/datasets:/nas_aisw/datasets:ro"
    assert probe["with"]["log_dir"] == "${{ steps.runtime.outputs.mount_log_dir }}"
    assert probe["with"]["command"].strip().endswith(" recipe-mount-probe")
    assert probe["env"]["TIER"] == worker["env"]["TIER"] == "fast_sanity"
    assert (
        probe["env"]["MODEL_ID"]
        == mounts["env"]["MODEL_ID"]
        == worker["env"]["MODEL_ID"]
    )
    assert (
        probe["env"]["SAIL_K8S_TRUSTED_REL"]
        == worker["env"]["SAIL_K8S_TRUSTED_REL"]
        == "${{ steps.runtime.outputs.trusted_host_rel }}"
    )
    before = steps[: steps.index(probe)]
    assert find_step(before, id="verify-trusted")
    assert [s["id"] for s in checkouts({"steps": before})] == ["host-checkout"]
    assert steps.index(probe) < steps.index(mounts) < steps.index(worker)
    for name in ("Check out vLLM SAIL", "Download CI-built wheels"):
        assert steps.index(find_step(steps, name=name)) > steps.index(mounts)
    assert mounts["env"]["PR_CANDIDATE"] == "${{ inputs.pr_mode }}"
    assert (
        mounts["env"]["MOUNT_JOB_NAME"] == "${{ steps.mount-probe.outputs.job_name }}"
    )
    assert mounts["run"].endswith(" recipe-fast-mounts")
    assert worker["with"]["host_volumes"] == "${{ steps.mounts.outputs.volumes }}"


def test_mount_probe_public_reason_allowlist(tmp_path):
    from scripts.ci import ppu_recipe_diagnostics as diagnostics

    messages = {
        "HF cache or GSM8K directory is unavailable in the mount probe": "cache_unavailable",
        "Mount probe found a missing or empty HF cache ref": "ref_missing",
        "Mount probe found an unsupported revision in the HF cache": "ref_unsupported",
        "Mount probe found an unavailable snapshot in the HF cache": "snapshot_missing",
        "Mount probe refused an aliased model cache": "cache_aliased",
        "Snapshot points outside the selected model cache": "snapshot_out_of_scope",
        "Resolved snapshot is not a permitted checkpoint mount": "target_out_of_scope",
        "Cannot resolve scoped 810E checkpoint in the mount probe": "catalog_unresolved",
        "Invalid mount probe input": "invalid_input",
    }
    assert diagnostics.MOUNT_PROBE_FAILURE_REASONS == {
        f"mount_probe_{suffix}" for suffix in (*messages.values(), "failed")
    }
    entrypoint = (ROOT / "scripts/ci/ppu_k8s_pod_entrypoint.sh").read_text()
    job = tmp_path / "job-1"
    job.mkdir()
    (tmp_path / "_setup").mkdir()
    log = job / "monitor.log"
    for message, suffix in messages.items():
        assert f"echo '{message}' >&2" in entrypoint
        for prefix in ("", "[worker-0] ", "2026-12-26T18:14:11.824Z "):
            log.write_bytes(f"private {tmp_path}\n{prefix}{message}\r\n".encode())
            reason = diagnostics.mount_probe_failure_reason(tmp_path, "")
            assert reason == f"mount_probe_{suffix}"
    result = run_shell(
        'python3 -I "$DIAGNOSTICS" --mount-probe',
        env={
            **os.environ,
            "DIAGNOSTICS": diagnostics.__file__,
            "MOUNT_LOG_DIR": str(tmp_path),
            "MOUNT_JOB_NAME": job.name,
        },
        check=True,
    )
    assert result.stdout == "mount_probe_invalid_input\n" and not result.stderr


def test_mount_probe_rejects_unsafe_logs_and_partial_lines(tmp_path):
    from scripts.ci.ppu_recipe_diagnostics import (
        LOG_TAIL_LIMIT,
        mount_probe_failure_reason,
    )

    root = tmp_path / "logs"
    job = root / "job-1"
    job.mkdir(parents=True)
    log = job / "monitor.log"
    message = "Invalid mount probe input"
    fallback = "mount_probe_failed"
    assert mount_probe_failure_reason(root, "") == fallback
    for line in (f"{message} {tmp_path}", f"prefix {message}", "unknown", ""):
        log.write_text(f"[worker-0] {line}\n")
        assert mount_probe_failure_reason(root, job.name) == fallback
    log.write_text(f"{message}\nprivate" + f"{message}\n".ljust(LOG_TAIL_LIMIT))
    assert mount_probe_failure_reason(root, job.name) == fallback
    log.write_text("x" * LOG_TAIL_LIMIT + f"\n{message}\n")
    assert mount_probe_failure_reason(root, job.name) == "mount_probe_invalid_input"
    (root / "job-2").mkdir()
    assert mount_probe_failure_reason(root, "") == fallback
    assert mount_probe_failure_reason(root, "../logs/job-1") == fallback
    (root / "alias").symlink_to(job)
    assert mount_probe_failure_reason(root, "alias") == fallback
    (tmp_path / "alias").symlink_to(root)
    assert mount_probe_failure_reason(tmp_path / "alias", job.name) == fallback
    target = log.rename(tmp_path / "private")
    log.symlink_to(target)
    assert mount_probe_failure_reason(root, job.name) == fallback
    log.unlink()
    log.mkdir()
    assert mount_probe_failure_reason(root, job.name) == fallback


@pytest.mark.parametrize(
    "probe,mounts,worker,job_name,status,reason",
    [
        (
            "failure",
            "skipped",
            "skipped",
            "probe-job",
            "fail",
            "mount_probe_ref_missing",
        ),
        ("failure", "skipped", "skipped", "", "fail", "mount_probe_ref_missing"),
        ("success", "failure", "skipped", "probe-job", "fail", "mount_receipt_invalid"),
        ("cancelled", "skipped", "skipped", "", "cancelled", "not_applicable"),
        ("success", "success", "failure", "probe-job", "fail", "runtime_setup_failed"),
        ("skipped", "success", "failure", "", "fail", "runtime_setup_failed"),
        ("success", "success", "skipped", "probe-job", "not_run", "not_applicable"),
        ("skipped", "skipped", "skipped", "", "not_run", "not_applicable"),
    ],
)
def test_fast_sanity_retains_only_the_failed_job_logs(
    tmp_path, probe, mounts, worker, job_name, status, reason
):
    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    retain = find_step(steps, id="retain")
    collect = find_step(steps, id="collect")
    publish = find_step(steps, id="publish")
    archive = tmp_path / "archive"
    archive.mkdir(mode=0o700)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(mode=0o700)
    context = {
        "steps.runtime.outcome": "success",
        "steps.verify-trusted.outcome": "success",
        "steps.mount-probe.outcome": probe,
        "steps.mounts.outcome": mounts,
        "steps.recipe.outcome": worker,
        "steps.collect.outcome": "success",
        "steps.runtime.outputs.trusted_host": str(ROOT),
        "steps.runtime.outputs.artifacts": str(artifacts),
        "steps.runtime.outputs.public": str(tmp_path),
        "steps.runtime.outputs.mount_log_dir": str(tmp_path / "probe"),
        "steps.runtime.outputs.log_dir": str(tmp_path / "worker"),
        "steps.mount-probe.outputs.job_name": job_name,
        "steps.recipe.outputs.job_name": "" if worker == "skipped" else "worker-job",
        "inputs.pr_head_sha": "a" * 40,
        "matrix.model.key": "deepseek-v4-flash-810e",
    }
    summary = tmp_path / "step-summary"

    def step_env(step):
        env = {
            **os.environ,
            "GITHUB_RUN_ID": "101",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_STEP_SUMMARY": str(summary),
            "RUNNER_TEMP": str(tmp_path / "runner-temp"),
            "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
            "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
        }
        for key, value in step["env"].items():
            if value.startswith("${{"):
                value = expression(value, context)
                value = str(value).lower() if isinstance(value, bool) else value or ""
            env[key] = value
        return env

    for name in ("probe", "worker"):
        log_dir = tmp_path / name
        log_dir.mkdir(mode=0o700)
        job = log_dir / f"{name}-job"
        job.mkdir(mode=0o700)
        (job / "monitor.log").write_text(
            f"{name} diagnostic {tmp_path}\n"
            "[worker-0] Mount probe found a missing or empty HF cache ref\n"
        )
    # Collection must never try to recover candidate artifacts from the probe.
    assert expression(collect["env"]["LOG_DIR"], context) == str(tmp_path / "worker")
    assert not expression(
        retain["if"], {**context, "steps.verify-trusted.outcome": "failure"}
    )
    assert expression(retain["if"], context) == (status != "not_run")
    if status != "not_run":
        output = tmp_path / "output"
        result = run_shell(
            retain["run"], env=step_env(retain), output=output, strict=True, check=True
        )
        assert not result.stdout and not result.stderr
        assert read_github_file(output) == {"retention": "retained"}
        retained = (
            archive / "vllm/logs/vllm-sail/101-1/fast_sanity/deepseek-v4-flash-810e"
        )
        expected = "probe" if worker == "skipped" else "worker"
        assert (
            (retained / "monitor.log").read_text().startswith(f"{expected} diagnostic")
        )
        context["steps.retain.outcome"] = "success"
        context["steps.retain.outputs.retention"] = "retained"
    else:
        context["steps.retain.outcome"] = "skipped"
    result = run_shell(publish["run"], env=step_env(publish), strict=True, check=True)
    public = (tmp_path / "summary.json").read_text()
    report = json.loads(public)
    assert report["status"] == status
    assert report["failure_reason"] == reason
    assert report["retention"] == (
        "not_configured" if status == "not_run" else "retained"
    )
    assert f"failure_reason: {reason}\n" in result.stdout == summary.read_text()
    assert not result.stderr
    assert str(tmp_path) not in result.stdout + public


@pytest.mark.parametrize("probe", [True, False])
def test_fast_sanity_clamps_diagnostics_before_publication(tmp_path, probe):
    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    publish = find_step(steps, id="publish")
    diagnostics = (ROOT / "scripts/ci/ppu_recipe_diagnostics.py").read_text()
    host = fake_ci_checkout(
        tmp_path / "trusted",
        {
            "ppu_recipe_diagnostics.py": diagnostics
            + "\nprint('private diagnostic', file=sys.stderr)\n"
            + "print('private diagnostic')\n"
            + "def mount_probe_failure_reason(*args): return 'mount_probe_raw /private'\n"
            + "def failure_reason(*args): return 'mount_probe_ref_missing'\n"
        },
    )
    summary = tmp_path / "step-summary"
    result = run_shell(
        publish["run"],
        env={
            **os.environ,
            "TRUSTED_HOST_DIR": str(host),
            "MOUNT_PROBE_OUTCOME": "failure" if probe else "success",
            "MOUNT_LOG_DIR": str(tmp_path),
            "RECIPE_OUTCOME": "skipped" if probe else "failure",
            "RETENTION_OUTCOME": "failure",
            "RETENTION": "failed",
            "TIER": "fast_sanity",
            "PRIVATE_DIR": str(tmp_path / "private"),
            "PUBLIC_DIR": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        check=True,
    )
    public = (tmp_path / "summary.json").read_text()
    expected = "mount_probe_failed" if probe else "unknown"
    assert json.loads(public)["failure_reason"] == expected
    assert f"failure_reason: {expected}\n" in result.stdout == summary.read_text()
    assert not result.stderr and "private" not in result.stdout + public


def test_pr_pipeline_is_the_only_ppu_pull_request_route():
    for path in WORKFLOWS.glob("*.y*ml"):
        triggers = workflow(path.name)[True]
        if path.name == "ppu-build-and-test.yaml":
            assert set(triggers) == {"workflow_call", "pull_request"}
        elif path.name.startswith(("_ppu-", "ppu-")):
            assert "pull_request" not in triggers, path.name


def test_preview_report_only_consumes_default_branch_code_and_run_metadata():
    config = workflow("ppu-preview-report.yaml")
    assert config[True] == {
        "workflow_run": {
            "workflows": [workflow("ppu-build-and-test.yaml")["name"]],
            "types": ["in_progress", "completed"],
        },
    }
    assert config["permissions"] == {}
    assert config["cache-mode"] == "none"
    resolve = config["jobs"]["resolve-pr"]
    assert DEFAULT_REF_GUARD in resolve["if"]
    assert "github.event.workflow_run.event == 'pull_request'" in resolve["if"]
    assert resolve["permissions"] == {}
    assert resolve["outputs"] == {"pr_number": "${{ steps.resolve.outputs.pr_number }}"}
    (step,) = resolve["steps"]
    assert step["id"] == "resolve" and step["shell"] == "bash"
    assert step["env"] == {
        "PREVIEW_TITLE": "${{ github.event.workflow_run.display_title }}"
    }
    assert "${{" not in step["run"]
    job = config["jobs"]["preview"]
    assert job["needs"] == "resolve-pr"
    assert DEFAULT_REF_GUARD in job["if"]
    assert "!cancelled()" in job["if"]
    assert job["permissions"] == {
        "contents": "read",
        "actions": "read",
        "pull-requests": "read",
        "statuses": "write",
    }
    assert len(job["steps"]) == 2
    assert job["concurrency"] == {
        "group": "ppu-ci-command-${{ needs.resolve-pr.outputs.pr_number }}",
        "cancel-in-progress": False,
        "queue": "max",
    }


@pytest.mark.parametrize(
    "title,expected",
    [
        (f"PPU preview PR #73 @ {'a' * 40} (pr)", "73"),
        (f"PPU preview PR #8 @ {'9' * 40} (all)", "8"),
        ("PPU full suite request PR #73", "73"),
        ("PPU full suite request PR #73\npr_number=8", ""),
        (f"PPU preview PR #01 @ {'a' * 40} (pr)", ""),
        (f"PPU preview PR #7 @ {'a' * 39} (pr)", ""),
        (f"PPU preview PR #7 @ {'a' * 40} (other)", ""),
        (f"PPU preview PR #7 @ {'a' * 40} (all)\npr_number=8", ""),
        (f"PPU preview PR #$(echo 7) @ {'a' * 40} (pr)", ""),
    ],
)
def test_preview_report_locks_the_pr_named_in_the_run_even_for_forks(
    tmp_path, title, expected
):
    jobs = workflow("ppu-preview-report.yaml")["jobs"]
    ctx = {
        "github.ref": "refs/heads/main",
        "github.event.repository.default_branch": "main",
        "github.event_name": "workflow_run",
        "github.event.action": "completed",
        "github.event.workflow_run.event": "pull_request",
        "github.event.workflow_run.path": ".github/workflows/ppu-build-and-test.yaml",
        "github.event.workflow_run.pull_requests": [],
        "github.event.workflow_run.display_title": title,
    }
    assert expression(jobs["resolve-pr"]["if"], ctx)
    step = jobs["resolve-pr"]["steps"][0]
    output = tmp_path / "output"
    output.touch()
    env = {k: expression(v, ctx) for k, v in step["env"].items()}
    run_shell(step["run"], env=env, output=output, strict=True, check=True)
    assert output.read_text() == (f"pr_number={expected}\n" if expected else "")
    ctx["needs.resolve-pr.result"] = "success"
    ctx["needs.resolve-pr.outputs.pr_number"] = read_github_file(output).get(
        "pr_number", ""
    )
    assert bool(expression(jobs["preview"]["if"], ctx)) == bool(expected)
    key = jobs["preview"]["concurrency"]["group"].removeprefix("ppu-ci-command-")
    assert expression(key, ctx) == expected


@pytest.mark.parametrize("action", ["in_progress", "completed"])
def test_preview_report_filters_unrelated_runs_before_allocating_runners(action):
    guard = workflow("ppu-preview-report.yaml")["jobs"]["resolve-pr"]["if"]
    ctx = {
        "github.ref": "refs/heads/main",
        "github.event.repository.default_branch": "main",
        "github.event.action": action,
        "github.event.workflow_run.event": "pull_request",
        "github.event.workflow_run.path": ".github/workflows/ppu-build-and-test.yaml",
        "github.event.workflow_run.display_title": f"PPU preview PR #7 @ {'a' * 40} (pr)",
    }
    assert expression(guard, ctx)
    for key, value in (
        ("github.ref", "refs/heads/other"),
        ("github.event.workflow_run.event", "workflow_dispatch"),
        ("github.event.workflow_run.path", ".github/workflows/other.yaml"),
        ("github.event.workflow_run.display_title", "PPU build and test"),
    ):
        assert not expression(guard, {**ctx, key: value})
    ctx["github.event.workflow_run.display_title"] = "PPU full suite request PR #7"
    assert expression(guard, ctx) == (action == "completed")


def test_preview_route_listens_for_ci_changes_and_label_transitions():
    assert workflow("ppu-build-and-test.yaml")[True]["pull_request"] == {
        "branches": ["main"],
        "types": [
            "synchronize",
            "reopened",
            "ready_for_review",
            "labeled",
            "unlabeled",
        ],
        "paths": [
            ".github/workflows/**",
            "scripts/ci/**",
            "tests/upstream_reuse/modules/*.json",
        ],
    }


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


@pytest.mark.parametrize(
    "action,number,label,labels,draft,pr_group,run_jobs",
    [
        (None, 0, None, [], False, False, True),  # Formal call, not a PR event.
        ("synchronize", 49, None, ["ci-preview"], False, True, True),
        ("synchronize", 50, None, ["ci-preview"], False, True, True),
        ("ready_for_review", 49, None, ["ci-preview"], False, True, True),
        ("reopened", 49, None, ["ci-preview"], False, True, True),
        ("synchronize", 49, None, [], False, True, False),
        ("synchronize", 49, None, ["ready"], False, True, False),
        ("synchronize", 49, None, ["ready-run-all-tests"], False, True, False),
        ("synchronize", 49, None, ["ci-preview"], True, True, False),
        ("labeled", 49, "ci-preview", ["ci-preview"], False, True, True),
        (
            "labeled",
            49,
            "ci-preview",
            ["ci-preview", "ready-run-all-tests"],
            False,
            True,
            True,
        ),
        ("labeled", 49, "ready", ["ci-preview", "ready"], False, False, False),
        (
            "labeled",
            49,
            "ready-run-all-tests",
            ["ci-preview", "ready-run-all-tests"],
            False,
            False,
            False,
        ),
        ("unlabeled", 49, "ready", ["ci-preview"], False, False, False),
        ("unlabeled", 49, "ci-preview", [], False, True, False),
    ],
)
def test_preview_concurrency_and_job_guards(
    action, number, label, labels, draft, pr_group, run_jobs
):
    config = workflow("ppu-build-and-test.yaml")
    concurrency = config["concurrency"]
    run_id = "900"
    context = {
        "github.event_name": "pull_request" if action else "workflow_dispatch",
        "github.event.action": action,
        "github.event.label.name": label,
        "github.event.pull_request.number": number,
        "github.event.pull_request.draft": draft,
        "github.event.pull_request.labels.*.name": labels,
        "github.run_id": run_id,
        "inputs.existing_build_run_id": "",
        "inputs.wheel_source_sha": "",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
        "needs.runtime-image.outputs.upstream_reuse": "true",
        "needs.runtime-image.outputs.recipe_matrix": '{"include":[{}]}',
    }
    group = re.sub(
        r"\$\{\{.*?\}\}",
        lambda match: str(expression(match[0], context)),
        concurrency["group"],
    )
    assert group == f"ppu-build-and-test-{number if pr_group else run_id}"
    assert expression(concurrency["cancel-in-progress"], context) is pr_group
    title = expression(config["run-name"], {**context, "github.sha": "a" * 40})
    if action and run_jobs:
        scope = "all" if "ready-run-all-tests" in labels else "pr"
        assert title == f"PPU preview PR #{number} @ {'a' * 40} ({scope})"
    elif action == "labeled" and label == "ready-run-all-tests":
        assert title == f"PPU full suite request PR #{number}"
    else:
        assert title == "PPU build and test"

    # Make each job otherwise eligible so a missing preview guard is observable
    # even when a predecessor would normally be skipped.
    results = ("success",) if run_jobs else ("success", "skipped")
    for result in results:
        context["needs.runtime-image.result"] = result
        context["needs.build.result"] = result
        for job_id, job in config["jobs"].items():
            context["needs.runtime-image.outputs.recipe_sanity"] = (
                "false" if job_id == "model-tests" else "true"
            )
            assert expression(job["if"], context) is run_jobs, job_id


@pytest.mark.parametrize(
    "caller_id,leaf_name,job_ids",
    [
        ("build", "_ppu-build.yaml", ["build"]),
        ("pin-unit-tests", "_ppu-pin-ut.yaml", ["pin-unit-tests"]),
        ("model-tests", "_ppu-model-tests.yaml", ["prepare", "e2e"]),
        ("recipe-sanity", "_ppu-recipe-fast-sanity.yaml", ["prepare", "sanity"]),
        (
            "upstream-reuse",
            "_ppu-upstream-reuse.yaml",
            ["plan", "cpu", "upstream-reuse"],
        ),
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
            step
            for step in checkouts(job)
            if step.get("id")
            not in {"donor-checkout", "bootstrap-checkout", "host-checkout"}
        )
        assert expression(checkout["with"]["ref"], context) == merge_sha
        verify = job["steps"][job["steps"].index(checkout) + 1]
        assert expression(verify["env"]["EXPECTED_SHA"], context) == merge_sha


@pytest.mark.parametrize(
    "target,expected",
    [
        ("both", (True, True)),
        ("pin-ut", (True, False)),
        ("model-tests", (False, True)),
    ],
)
def test_debug_targets_select_requested_consumers(target, expected):
    jobs = workflow("ppu-debug.yaml")["jobs"]
    context = {"inputs.target": target}
    assert (
        tuple(
            bool(expression(jobs[job_id]["if"], context))
            for job_id in ("pin-unit-tests", "model-tests")
        )
        == expected
    )


def test_pr_wheel_verification_fails_closed():
    pin_script = (ROOT / "scripts/ci/ppu_pin_ut.sh").read_text()
    model_script = (ROOT / "scripts/ci/ppu_e2e_smoke.sh").read_text()
    for script in (pin_script, model_script):
        assert '--vllm-commit "${EXPECTED_VLLM_COMMIT}"' in script
        assert '--sail-commit "${EXPECTED_SAIL_COMMIT}"' in script
    assert "PPU PIN UT SKIP" not in pin_script
    assert "PPU PIN UT UNVERIFIED" in pin_script
    assert "PPU E2E SMOKE UNVERIFIED" in model_script


def test_cpu_ut_base_image_dockerfile_and_builder_workflow_contracts():
    dockerfile = (ROOT / "docker/cpu-ut.Dockerfile").read_text()
    assert dockerfile.splitlines()[0] == "FROM ghcr.io/actions/actions-runner:latest"
    assert dockerfile.splitlines()[-1] == "USER runner"
    for package in ("torch", "vllm"):
        assert f'assert importlib.util.find_spec("{package}") is None' in dockerfile

    config = workflow("build-cpu-ut-image.yaml")
    assert config["permissions"] == {"contents": "read"}
    jobs = config["jobs"]
    policy = jobs["policy"]
    assert policy["permissions"] == {}
    assert not checkouts(policy)
    assert policy["outputs"]["should_push"] == "${{ steps.policy.outputs.should_push }}"
    assert find_step(policy["steps"], id="policy")["env"]["DISPATCH_PUSH"] == (
        "${{ inputs.push }}"
    )

    dry_run, publish = jobs["build-dry-run"], jobs["build-and-push"]
    for job, push in ((dry_run, "false"), (publish, "true")):
        assert job["needs"] == "policy"
        assert job["runs-on"] == "ubuntu-latest"
        (checkout,) = checkouts(job)
        assert checkout["with"]["persist-credentials"] is False
        assert find_step(job["steps"], uses=CPU_UT_IMAGE_ACTION)["with"]["push"] == push
    assert dry_run["if"] == "needs.policy.outputs.should_push != 'true'"
    assert publish["if"] == "needs.policy.outputs.should_push == 'true'"
    assert dry_run["permissions"] == {"contents": "read"}
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert not any(
        step.get("uses", "").startswith("docker/login-action@")
        for step in dry_run["steps"]
    )


@pytest.mark.parametrize(
    "event,repo,ref,dispatch_push,expected",
    [
        ("push", "vllm-project/vllm-sail", "refs/heads/main", "", "true"),
        ("schedule", "vllm-project/vllm-sail", "refs/heads/main", "", "true"),
        (
            "workflow_dispatch",
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "true",
            "true",
        ),
        (
            "workflow_dispatch",
            "vllm-project/vllm-sail",
            "refs/heads/main",
            "false",
            "false",
        ),
        (
            "workflow_dispatch",
            "vllm-project/vllm-sail",
            "refs/heads/Main",
            "true",
            "false",
        ),
        ("push", "VLLM-Project/vllm-sail", "refs/heads/main", "", "false"),
        ("pull_request", "vllm-project/vllm-sail", "refs/heads/main", "", "false"),
        ("push", "fork/vllm-sail", "refs/heads/main", "", "false"),
        (
            "workflow_dispatch",
            "vllm-project/vllm-sail",
            "refs/heads/topic",
            "true",
            "false",
        ),
    ],
)
def test_cpu_ut_base_image_publish_policy(
    tmp_path, event, repo, ref, dispatch_push, expected
):
    jobs = workflow("build-cpu-ut-image.yaml")["jobs"]
    (step,) = jobs["policy"]["steps"]
    output = tmp_path / "github-output"
    subprocess.run(
        [step["shell"], "-c", step["run"]],
        cwd=tmp_path,
        env={
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REPOSITORY": repo,
            "GITHUB_REF": ref,
            "DISPATCH_PUSH": dispatch_push,
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    key, should_push = output.read_text().rstrip("\n").split("=", 1)
    assert key == "should_push"
    assert should_push == expected
    ctx = {"needs.policy.outputs.should_push": should_push}
    dry_run = expression(jobs["build-dry-run"]["if"], ctx)
    publish = expression(jobs["build-and-push"]["if"], ctx)
    assert dry_run ^ publish
    assert publish is (expected == "true")


def test_cpu_ut_base_image_composite_builds_and_summarizes_meta_tags(tmp_path):
    action = yaml.safe_load((ROOT / CPU_UT_IMAGE_ACTION / "action.yml").read_text())
    assert action["inputs"]["push"]["default"] == "false"
    assert action["runs"]["using"] == "composite"
    meta, buildx, build, summary = action["runs"]["steps"]
    assert meta["id"] == "meta"
    assert buildx["uses"] == "docker/setup-buildx-action@v3"
    assert build["uses"] == "docker/build-push-action@v6"
    assert build["with"]["file"] == "docker/cpu-ut.Dockerfile"
    assert build["with"]["push"] == "${{ inputs.push == 'true' }}"
    assert build["with"]["tags"] == "${{ steps.meta.outputs.tags }}"
    assert summary["env"]["TAGS"] == build["with"]["tags"]

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    sha = "a" * 40
    (tmp_path / ".git/HEAD").write_text(sha + "\n")
    (tmp_path / "requirements").mkdir()
    requirements = b"pytest\n"
    (tmp_path / "requirements/dev.txt").write_bytes(requirements)
    output = tmp_path / "github-output"
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", meta["run"]],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    dev_hash = hashlib.sha256(requirements).hexdigest()[:12]
    image = "ghcr.io/vllm-project/vllm-sail/cpu-ut"
    assert output.read_text().splitlines() == [
        f"short_sha={sha[:12]}",
        f"dev_hash={dev_hash}",
        "tags<<EOF",
        f"{image}:latest",
        f"{image}:sha-{sha[:12]}",
        f"{image}:dev-{dev_hash}",
        "EOF",
    ]


def test_cpu_coverage_upload_is_tokenless_and_skips_pushes():
    for name in ("ut-compat.yaml", "ut-main.yaml"):
        assert not (WORKFLOWS / name).exists()

    jobs = workflow("ut.yaml")["jobs"]
    assert all("permissions" not in job for job in jobs.values())
    steps = [step for job in jobs.values() for step in job["steps"]]
    assert not any(step.get("uses") == "actions/upload-artifact@v4" for step in steps)
    (upload,) = [
        step for step in steps if step.get("uses") == "codecov/codecov-action@v5"
    ]
    assert "token" not in upload["with"]
    assert "use_oidc" not in upload["with"]
    for event in ("pull_request", "workflow_dispatch", "push"):
        context = {"github.event_name": event}
        assert expression(upload["if"], context) == (event != "push")
    assert jobs["cpu-ut-gate"]["if"] == "always()"


def test_bare_cpu_ut_runs_on_pr_and_gates_with_aggregator(tmp_path):
    config = workflow("ut.yaml")
    triggers = config[True]
    assert set(triggers) == {
        "pull_request",
        "push",
        "workflow_call",
        "workflow_dispatch",
    }
    for event in ("pull_request", "push"):
        assert triggers[event] == {"branches": ["main", "master"]}
    assert "secrets" not in triggers["workflow_call"]
    assert set(triggers["workflow_call"]["inputs"]) == {
        "pr_head_sha",
        "pr_number",
        "pr_head_ref",
    }
    assert triggers["workflow_call"]["inputs"]["pr_head_sha"]["default"] == ""
    assert config["permissions"] == {"contents": "read"}
    cpu = config["jobs"]["cpu-unit-tests"]
    assert cpu["name"] == "CPU UT (Python 3.12)"
    assert cpu["runs-on"] == "sail-cluster"
    assert cpu["container"] == {"image": "ghcr.io/vllm-project/vllm-sail/cpu-ut:latest"}
    assert cpu["defaults"] == {"run": {"shell": "bash"}}
    assert "strategy" not in cpu
    assert "secrets" not in cpu
    assert checkouts(cpu) == [
        {
            "uses": "actions/checkout@v4",
            "with": {
                "ref": "${{ inputs.pr_head_sha }}",
                "persist-credentials": False,
            },
        }
    ]
    assert not any(
        s.get("uses", "").startswith("actions/setup-python@") for s in cpu["steps"]
    )
    assert not any("apt-get" in s.get("run", "") for s in cpu["steps"])
    activate = next(s for s in cpu["steps"] if "venv_bin=" in s.get("run", ""))
    assert 'venv_bin="/opt/cpu-ut/venv/3.12/bin"' in activate["run"]
    assert 'test -x "$venv_bin/python"' in activate["run"]
    assert 'printf \'%s\\n\' "$venv_bin" >> "$GITHUB_PATH"' in activate["run"]
    assert "pytest-xdist" in (ROOT / "requirements/dev.txt").read_text().splitlines()
    install_runs = [s["run"] for s in cpu["steps"] if "pip install" in s.get("run", "")]
    assert len(install_runs) == 1
    install_run = install_runs[0]
    assert 'req_file = Path("requirements/dev.txt")' in install_run
    assert 'overlay="$(mktemp -d ' in install_run
    assert 'python -m venv "$overlay"' in install_run
    assert 'printf \'%s\\n\' "$overlay/bin" >> "$GITHUB_PATH"' in install_run
    assert (
        "env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY -u PIP_PROXY "
        '"$pip_python" -m pip install --no-cache-dir -r requirements/dev.txt || '
        '"$pip_python" -m pip install --no-cache-dir -r requirements/dev.txt'
        in " ".join(install_run.replace("\\\n", " ").split())
    )
    require = next(
        s for s in cpu["steps"] if "importlib.util.find_spec" in s.get("run", "")
    )
    assert 'for tool in ("cmake", "c++", "make"):' in require["run"]
    assert "sys.version_info[:2] == (3, 12)" in require["run"]
    assert 'env={"PATH": os.defpath}' in require["run"]
    for package in ("torch", "vllm"):
        assert f'assert importlib.util.find_spec("{package}") is None' in require["run"]
    (cov_step,) = [step for step in cpu["steps"] if "pytest" in step.get("run", "")]
    assert "if" not in cov_step
    cov_header, wrapper = cov_step["run"].split("\n", 1)
    assert cov_header.endswith(" <<'PY'")
    tokens = shlex.split(cov_header.removesuffix(" <<'PY'"))
    assert tokens == [
        "python",
        "-",
        "-m",
        "pytest",
        "tests/ut",
        "-q",
        "-rs",
        "-m",
        "not upstream_source and not requires_runtime and not ppu and not cap80 and not cap89",
        "-n",
        "6",
        "--dist",
        "worksteal",
        "--cov=vllm_sail",
        "--cov-branch",
        "--cov-report=term-missing",
        "--cov-report=xml",
    ]
    assert wrapper.endswith("\nPY\n")
    wrapper_body = wrapper.removesuffix("PY\n")
    assert "libc.prctl(36, 1, 0, 0, 0)" in wrapper_body
    assert "os.waitpid(-1, 0)" in wrapper_body
    assert "WNOHANG" not in wrapper_body
    assert "proc.poll()" not in wrapper_body
    assert "signal.SIG_DFL" in wrapper_body
    assert "128 + sig" in wrapper_body
    for exit_code in (0, 7):
        result = subprocess.run(
            [sys.executable, "-", "-c", f"import sys; sys.exit({exit_code})"],
            input=wrapper_body,
            text=True,
            timeout=10,
        )
        assert result.returncode == exit_code

    sleeper = (
        "import pathlib, signal, sys, time; "
        "signal.signal(signal.SIGINT, signal.SIG_DFL); "
        "pathlib.Path(sys.argv[1]).touch(); time.sleep(30)"
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        ready = tmp_path / f"ready-{sig.name}"
        with subprocess.Popen(
            [sys.executable, "-", "-c", sleeper, ready],
            stdin=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as launcher:
            try:
                launcher.stdin.write(wrapper_body)
                launcher.stdin.close()
                deadline = time.monotonic() + 5
                while not ready.exists():
                    assert launcher.poll() is None, "launcher exited before readiness"
                    assert time.monotonic() < deadline, "child did not become ready"
                    time.sleep(0.01)
                launcher.send_signal(sig)
                assert launcher.wait(timeout=5) == -sig
                # A launcher killed without forwarding would leave its child alive.
                with pytest.raises(ProcessLookupError):
                    os.killpg(launcher.pid, 0)
            except BaseException:
                with suppress(ProcessLookupError):
                    os.killpg(launcher.pid, signal.SIGKILL)
                raise

    wrapper_path = tmp_path / "wrapper.py"
    wrapper_path.write_text(wrapper_body)
    bash_result = subprocess.run(
        [
            "bash",
            "-c",
            """
            "$1" - -c "$2" bash-ready < wrapper.py &
            launcher=$!
            while [[ ! -f bash-ready ]]; do
                kill -0 "$launcher" || exit 1
                sleep 0.01
            done
            kill -TERM "$launcher"
            wait "$launcher"
            """,
            "bash",
            sys.executable,
            sleeper,
        ],
        cwd=tmp_path,
        timeout=10,
    )
    assert bash_result.returncode == 143

    # Give the wrapper a second child that outlives its immediate command.
    driver = tmp_path / "reap_driver.py"
    driver.write_text(
        textwrap.dedent("""\
            import pathlib
            import subprocess
            import sys

            python, pid_file, done_file, wrapper_path = sys.argv[1:]
            worker = subprocess.Popen([
                python, "-c", "import pathlib, sys, time; time.sleep(0.35); "
                "pathlib.Path(sys.argv[1]).write_text('done')", done_file,
            ])
            pathlib.Path(pid_file).write_text(str(worker.pid))
            sys.argv = ["-", "-c", "import sys; sys.exit(0)"]
            exec(compile(pathlib.Path(wrapper_path).read_text(), wrapper_path, "exec"),
                 {"__name__": "__main__"})
            """)
    )
    pid_file = tmp_path / "worker.pid"
    done_file = tmp_path / "worker.done"
    subprocess.run(
        [sys.executable, driver, sys.executable, pid_file, done_file, wrapper_path],
        timeout=5,
        check=True,
    )
    assert done_file.read_text() == "done"
    worker_pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(worker_pid, 0)

    coverage = next(
        step for step in cpu["steps"] if step.get("uses") == "codecov/codecov-action@v5"
    )
    assert coverage["with"] == {
        "files": "coverage.xml",
        "override_commit": "${{ inputs.pr_head_sha }}",
        "override_branch": "${{ inputs.pr_head_ref }}",
        "override_pr": "${{ inputs.pr_number }}",
        "flags": "cpu-ut",
        "fail_ci_if_error": False,
    }

    gate = config["jobs"]["cpu-ut-gate"]
    assert gate["name"] == "CPU UT"
    assert gate["needs"] == ["cpu-unit-tests"]
    assert gate["if"] == "always()"
    _assert_cluster_runner_container(gate)
    step = gate["steps"][0]
    assert step["env"]["CPU_RESULT"] == "${{ needs.cpu-unit-tests.result }}"
    for result in ("success", "failure", "cancelled", "skipped", ""):
        process = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", step["run"]],
            env={**os.environ, "CPU_RESULT": result},
        )
        assert (process.returncode == 0) == (result == "success"), result


def test_ut_install_step_bypasses_all_proxy_vars_before_fallback(tmp_path):
    pytest.importorskip("pip")
    job = workflow("ut.yaml")["jobs"]["cpu-unit-tests"]
    script = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Install CPU-only test tooling"
    )
    keys = (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "PIP_PROXY",
    )
    proxy_env = {key: f"http://proxy.invalid:{i}" for i, key in enumerate(keys, 8000)}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent("""\
            import json
            import os
            import sys
            from pathlib import Path
            from pip._internal.network.session import PipSession

            if sys.argv[1:2] == ["-"]:
                sys.exit(0 if os.environ.get("REQ_SATISFIED") == "1" else 1)
            if sys.argv[1:2] == ["-c"]:
                print(os.environ["SITE_DIR"])
                sys.exit(0)
            env = {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")}
            with PipSession() as session:
                settings = session.merge_environment_settings(
                    os.environ["PIP_INDEX_URL"], {}, None, None, None
                )
            log = Path(os.environ["CALL_LOG"])
            rc = json.loads(os.environ["EXIT_CODES"])[1 if log.exists() else 0]
            with log.open("a") as out:
                print(json.dumps({"env": env, "proxies": settings["proxies"]}), file=out)
            sys.exit(rc)
            """)
    )
    python.chmod(0o755)

    # Fast-path when preinstalled venv satisfies requirements/dev.txt: zero pip calls.
    fast_log = tmp_path / "calls-fast.jsonl"
    fast = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={
            **proxy_env,
            "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
            "PIP_INDEX_URL": job["env"]["PIP_INDEX_URL"],
            "CALL_LOG": str(fast_log),
            "EXIT_CODES": "[0]",
            "SITE_DIR": str(site_dir),
            "REQ_SATISFIED": "1",
        },
        capture_output=True,
        text=True,
    )
    assert fast.returncode == 0
    assert "already satisfies requirements/dev.txt" in fast.stdout
    assert not fast_log.exists()

    # Fallback when requirements/dev.txt is missing or unsatisfied: bypass proxy first.
    for exit_codes in [(0,), (1, 0), (7, 7)]:
        log = tmp_path / f"calls-{exit_codes[0]}.jsonl"
        result = subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            env={
                **proxy_env,
                "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
                "PIP_INDEX_URL": job["env"]["PIP_INDEX_URL"],
                "CALL_LOG": str(log),
                "EXIT_CODES": json.dumps(exit_codes),
                "SITE_DIR": str(site_dir),
                "REQ_SATISFIED": "0",
            },
        )
        assert result.returncode == exit_codes[-1]
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(calls) == len(exit_codes)
        assert calls[0] == {"env": {}, "proxies": {}}
        if len(calls) == 2:
            assert calls[1]["env"] == proxy_env
            assert calls[1]["proxies"]["https"] == proxy_env["https_proxy"]


@pytest.mark.parametrize(
    ("req_text", "expected_rc"),
    [
        ("pytest>=0 # spaced inline comment\n", 0),
        ("# leading comment\npytest>=0\n", 0),
        ("pytest<0\n", 1),
        ('pytest<0; python_version == "${MATRIX_PYTHON}"\n', 1),
        ("pytest>=0#unspaced-comment\n", 1),
        ("pytest>=0 \\\n", 1),
    ],
)
def test_ut_fast_path_checker_fails_closed_on_pip_edge_cases(
    tmp_path, req_text, expected_rc
):
    pytest.importorskip("packaging")
    job = workflow("ut.yaml")["jobs"]["cpu-unit-tests"]
    script = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Install CPU-only test tooling"
    )
    checker = textwrap.dedent(
        script.split("if python - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    )
    req_dir = tmp_path / "requirements"
    req_dir.mkdir()
    (req_dir / "dev.txt").write_text(req_text, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", checker],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected_rc, result.stderr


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


def test_recipe_concurrency_is_bounded_and_isolates_runs_hardware_and_tiers():
    concurrency = workflow("_ppu-recipe-model-sanity.yaml")["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    models = ",".join(f"model-{i}-flash-dp-ep" for i in range(21))

    def group(run_id="101", hardware="zhenwu_m890", light_perf=False):
        context = {
            "github.ref": "refs/heads/main",
            "github.run_id": run_id,
            "inputs.models": models,
            "inputs.hardware": hardware,
            "inputs.light_perf": light_perf,
        }
        return re.sub(
            r"\$\{\{.*?\}\}",
            lambda match: str(expression(match[0], context)),
            concurrency["group"],
        )

    groups = {
        group(),
        group(run_id="102"),
        group(hardware="zhenwu_810e"),
        group(light_perf=True),
    }
    assert all(len(name) < 400 for name in groups)
    assert len(groups) == 4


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


def test_gate_executes_fail_closed_truth_table(build_jobs):
    step = build_jobs["gate"]["steps"][0]
    code = _gate_code(build_jobs)
    jobs = ("build", "pin-unit-tests", "recipe-sanity", "upstream-reuse")
    outcomes = ("success", "failure", "cancelled", "skipped")
    reuse_inputs = [("", ""), ("123", "a" * 40), ("999", ""), ("", "a" * 40)]
    saved_env = {
        key: os.environ.get(key) for key in step["env"].keys() | {"JOB_RESULTS"}
    }
    try:
        for (run_id, source), upstream_reuse_only in itertools.product(
            reuse_inputs, (False, True)
        ):
            context = {
                "inputs.skip_ppu": False,
                "inputs.upstream_reuse_only": upstream_reuse_only,
                "inputs.existing_build_run_id": run_id,
                "inputs.wheel_source_sha": source,
                "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
            }
            for key, value in step["env"].items():
                if key != "JOB_RESULTS":
                    resolved = expression(value, context)
                    if isinstance(resolved, bool):
                        resolved = str(resolved).lower()
                    os.environ[key] = resolved
            other_lanes = "skipped" if upstream_reuse_only else "success"
            for states in itertools.product(outcomes, repeat=4):
                results = {
                    "runtime-image": {"result": "success"},
                    "model-tests": {"result": "skipped"},
                }
                for job, state in zip(jobs, states, strict=True):
                    results[job] = {"result": state}
                os.environ["JOB_RESULTS"] = json.dumps(results)
                try:
                    exec(code, {})
                except SystemExit as error:
                    passed = False
                    exit_code = error.code
                else:
                    passed = True
                expected = (
                    states[0] == "success"
                    or (states[0] == "skipped" and bool(run_id) and bool(source))
                ) and states[1:] == (other_lanes, other_lanes, "success")
                case = (states, run_id, source, upstream_reuse_only, passed, expected)
                if not passed:
                    assert exit_code, case
                assert passed is expected, case
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.mark.parametrize("present", [True, False])
def test_runtime_preflight_detects_the_upstream_reuse_entry_script(
    build_jobs, tmp_path, present
):
    step = find_step(build_jobs["runtime-image"]["steps"], id="reuse")
    assert step["env"] == {"SOURCE_DIR": "${{ steps.workspace.outputs.source }}"}
    if present:
        fake_ci_checkout(tmp_path, {"ppu_upstream_reuse.sh": ""})
    output = tmp_path / "github-output"
    result = run_shell(
        step["run"], env={**os.environ, "SOURCE_DIR": str(tmp_path)}, output=output
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == f"supported={str(present).lower()}\n"


def test_missing_launcher_cannot_silently_disable_module_execution(
    build_jobs, tmp_path
):
    step = find_step(build_jobs["runtime-image"]["steps"], id="reuse")
    (tmp_path / "tests/upstream_reuse/modules").mkdir(parents=True)
    result = run_shell(
        step["run"],
        env=dict(os.environ, SOURCE_DIR=str(tmp_path)),
        output=tmp_path / "output",
    )
    assert result.returncode and "require a regular launcher" in result.stdout


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "scripts/ci/ppu_e2e_recipe_sanity.sh",
        "scripts/ci/ppu_recipe.py",
        "scripts/ci/ppu_recipe_runner.py",
        "scripts/ci/ppu_recipe_retention.py",
        "scripts/ci/ppu_e2e_select.py",
        "recipes/models",
        "tests/ppu/policy/models",
        "selector dispatch",
    ],
)
def test_recipe_capability_probes_candidate_checkout(build_jobs, tmp_path, missing):
    step = find_step(build_jobs["runtime-image"]["steps"], id="recipe")
    assert step["env"] == {"SOURCE_DIR": "${{ steps.workspace.outputs.source }}"}
    for directory in ("scripts/ci", "recipes/models", "tests/ppu/policy/models"):
        if directory != missing:
            (tmp_path / directory).mkdir(parents=True)
    for script in (
        "ppu_e2e_recipe_sanity.sh",
        "ppu_recipe.py",
        "ppu_recipe_runner.py",
        "ppu_recipe_retention.py",
        "ppu_e2e_select.py",
    ):
        relative = Path("scripts/ci") / script
        if str(relative) == missing:
            continue
        candidate = (ROOT / relative).read_text()
        if script == "ppu_e2e_select.py" and missing == "selector dispatch":
            candidate = '# A future version may support "--recipes"\n'
        (tmp_path / relative).write_text(candidate)

    output = tmp_path / "github-output"
    result = run_shell(
        step["run"], env={**os.environ, "SOURCE_DIR": str(tmp_path)}, output=output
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
        ("workflow_dispatch", "light_perf:minimax-m3.1-flash", "true", None, ""),
        ("workflow_dispatch", " light_perf:deepseek-v4.1-flash ", "true", None, ""),
        ("workflow_dispatch", "light_perf:glm-5.3-flash", "true", None, ""),
        (
            "workflow_dispatch",
            "light_perf:typo",
            "true",
            None,
            "unknown recipe policy key",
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
    selector = find_step(jobs["select"]["steps"], id="select")
    output = tmp_path / "github-output"
    assert selector["env"]["SCHEDULED_RECIPE_ENABLED"] == (
        "${{ github.event_name == 'schedule' && vars.PPU_RECIPE_PUBLIC_ENABLED == 'true' }}"
    )
    assert (
        "vars.PPU_RECIPE_PUBLIC_ENABLED == 'true'" in jobs["recipe-model-sanity"]["if"]
    )
    recipe_enabled = enabled.lower() == "true"
    scheduled_recipe_enabled = event == "schedule" and recipe_enabled
    script = selector["run"].replace("python3 -", f'"{sys.executable}" -', 1)
    result = run_shell(
        script,
        cwd=ROOT,
        output=output,
        env={
            **os.environ,
            "MODELS": models,
            "RECIPE_PUBLIC_ENABLED": enabled,
            "SCHEDULED_RECIPE_ENABLED": str(scheduled_recipe_enabled).lower(),
            "SCHEDULED_LIGHT_PERF_ENABLED": selector["env"][
                "SCHEDULED_LIGHT_PERF_ENABLED"
            ],
        },
    )
    assert jobs["build"]["needs"] == "select"
    if error:
        assert result.returncode != 0 and error in result.stderr
        assert not output.exists()
        assert not expression(
            jobs["notify-summary"]["if"],
            {
                "github.repository": "vllm-project/vllm-sail",
                "github.ref": "refs/heads/main",
                "github.event_name": event,
                "inputs.models": models,
                **(NIGHTLY_ACTORS if event == "workflow_dispatch" else {}),
                "needs.select.result": "failure",
                "needs.select.outputs.full_run": "true",
            },
        )
        return
    assert result.returncode == 0, result.stderr
    values = read_github_file(output)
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
        "needs.select.outputs.light_perf_models": values.get("light_perf_models", ""),
    }
    context.update(
        {
            "inputs.models": models,
            **(NIGHTLY_ACTORS if event == "workflow_dispatch" else {}),
            "needs.select.outputs.full_run": values.get("full_run", ""),
        }
    )
    full_selection = recipe_slugs == ""
    assert values["full_run"] == str(full_selection).lower()
    assert bool(expression(jobs["notify-summary"]["if"], context)) == (
        event == "workflow_dispatch" and full_selection
    )
    assert "accuracy" not in jobs
    light_perf = jobs["recipe-light-perf"]
    assert (
        light_perf["with"]["models"] == "${{ needs.select.outputs.light_perf_models }}"
    )
    selected_perf = models.strip().removeprefix("light_perf:")
    expect_light_perf = full_selection or models.strip().startswith("light_perf:")
    assert bool(expression(light_perf["if"], context)) == expect_light_perf
    assert (
        bool(expression(light_perf["if"], {**context, "inputs.notify": False}))
        == expect_light_perf
    )
    policies, keys = [], []
    if expect_light_perf:
        for path in sorted((ROOT / "tests/ppu/policy/models").glob("*.yaml")):
            if not full_selection and path.stem != selected_perf:
                continue
            policy = yaml.safe_load(path.read_text())
            perf = policy["tiers"].get("light_perf")
            if not perf or policy["hardware"] != "zhenwu_m890":
                continue
            policies.append(path.stem)
            presets = perf["presets"]
            if perf.get("group_by_topology"):
                presets = dict.fromkeys(name.partition("_")[0] for name in presets)
            keys.extend(
                f"{path.stem}-{name.lower().replace('_', '-')}" for name in presets
            )
        assert policies
    assert values.get("light_perf_models", "") == ",".join(policies)
    assert values.get("light_perf_keys", "") == ",".join(keys)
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
    assert (
        recipe["with"]["nightly_matrix"] == "${{ needs.select.outputs.recipe_matrix }}"
    )

    lane_810e = jobs["recipe-model-sanity-810e"]
    assert lane_810e["uses"] == recipe["uses"]
    assert lane_810e["secrets"] == recipe["secrets"]
    assert lane_810e["needs"] == ["build", "select", "resolve-image"]
    assert "selected_matrix" not in lane_810e["with"]
    assert lane_810e["with"] == {
        **recipe["with"],
        "hardware": "zhenwu_810e",
        "models": "${{ needs.select.outputs.recipe_810e_models }}",
        "nightly_matrix": "${{ needs.select.outputs.recipe_810e_matrix }}",
    }
    assert "recipe-model-sanity-810e" in jobs["notify-summary"]["needs"]
    assert values.get("recipe_models", "") == (recipe_slugs or "")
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
            "NIGHTLY_MATRIX": payload,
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


@pytest.mark.parametrize(
    "hardware,board", [("zhenwu_m890", "ZW-M890P"), ("zhenwu_810e", "OAM-810E")]
)
def test_pr_nightly_routes_probe_and_evaluation_to_the_policy_board(hardware, board):
    job = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    for step_id in ("mount-probe", "recipe"):
        step = find_step(job["steps"], id=step_id)
        selector = step["with"]["node_selector"].removeprefix("board-type=")
        assert expression(selector, {"inputs.hardware": hardware}) == board
        assert step["env"]["PPU_CI_RECIPE_HARDWARE"] == "${{ inputs.hardware }}"


def test_pr_nightly_allows_time_for_the_mount_probe():
    job = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    probe = next(step for step in job["steps"] if step.get("id") == "mount-probe")
    scheduled_budget = expression(
        job["timeout-minutes"], {"inputs.selected_matrix": ""}
    )
    pr_budget = expression(job["timeout-minutes"], {"inputs.selected_matrix": "matrix"})
    assert scheduled_budget == 350
    assert pr_budget >= scheduled_budget + probe["with"]["timeout_minutes"]
    assert "execution_timeout_minutes" not in probe["with"]


@pytest.mark.parametrize("disabled", ["false", "true"])
@pytest.mark.parametrize("selection", ["success", "failure", "skipped"])
def test_scheduled_nightly_never_notifies(disabled, selection):
    notify = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]
    context = {
        "github.repository": "vllm-project/vllm-sail",
        "github.ref": "refs/heads/main",
        "github.event_name": "schedule",
        "github.actor": "maintainer",
        "github.triggering_actor": "maintainer",
        "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": disabled,
        "needs.select.result": selection,
        "needs.select.outputs.full_run": "true",
    }
    assert not expression(notify["if"], context)


@pytest.mark.parametrize(
    "repository,ref,expected",
    [
        ("vllm-project/vllm-sail", "refs/heads/main", True),
        ("vllm-project/vllm-sail", "refs/heads/releases/v0.34.0", True),
        ("vllm-project/vllm-sail", "refs/heads/releases/v0.35.0", True),
        ("vllm-project/vllm-sail", "refs/heads/ci/test", False),
        ("vllm-project/vllm-sail", "refs/heads/feat/test", False),
        ("vllm-project/vllm-sail", "refs/heads/releases-preview", False),
        ("vllm-project/vllm-sail", "refs/tags/v1.0.0", False),
        ("someone/vllm-sail", "refs/heads/main", False),
        ("someone/vllm-sail", "refs/heads/releases/v0.34.0", False),
    ],
)
def test_accuracy_nightly_notification_requires_official_repo_and_branch(
    repository, ref, expected
):
    notify = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]
    context = {
        **NIGHTLY_ACTORS,
        "github.repository": repository,
        "github.ref": ref,
        "github.event_name": "workflow_dispatch",
        "needs.select.result": "success",
        "needs.select.outputs.full_run": "true",
    }
    assert bool(expression(notify["if"], context)) == expected


@pytest.mark.parametrize("notify_input", [None, False, True])
@pytest.mark.parametrize(
    "actor_id,actor,triggering_actor,expected",
    [
        (NIGHTLY_BOT_ID, NIGHTLY_BOT, NIGHTLY_BOT, True),
        (NIGHTLY_BOT_ID, NIGHTLY_BOT, "human", False),
        ("1", "human", NIGHTLY_BOT, False),
        ("1", "human", "human", False),
        ("2", "github-actions[bot]", "github-actions[bot]", False),
        (NIGHTLY_BOT_ID, NIGHTLY_BOT, None, False),
        ("3", NIGHTLY_BOT, NIGHTLY_BOT, False),
        (None, NIGHTLY_BOT, NIGHTLY_BOT, False),
    ],
)
def test_nightly_notification_requires_bot_even_on_reruns(
    notify_input, actor_id, actor, triggering_actor, expected
):
    condition = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]["if"]
    context = {
        "github.repository": "vllm-project/vllm-sail",
        "github.ref": "refs/heads/main",
        "github.actor_id": actor_id,
        "github.actor": actor,
        "github.triggering_actor": triggering_actor,
        "github.event_name": "workflow_dispatch",
        "needs.select.result": "success",
        "needs.select.outputs.full_run": "true",
    }
    if notify_input is not None:
        context["inputs.notify"] = notify_input
    assert bool(expression(condition, context)) == expected
    assert not expression(condition, {**context, "needs.select.result": "failure"})
    assert not expression(
        condition, {**context, "needs.select.outputs.full_run": "false"}
    )
    del context["needs.select.outputs.full_run"]
    assert not expression(condition, context)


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
    configured = find_step(steps, id="configured")
    output = tmp_path / "github_output.txt"
    result = run_shell(
        configured["run"],
        output=output,
        env={
            **os.environ,
            "GITHUB_REPOSITORY": repository,
            "GITHUB_REF": ref,
            "GITHUB_ACTOR": NIGHTLY_BOT,
            "GITHUB_TRIGGERING_ACTOR": NIGHTLY_BOT,
            "PPU_CI_NOTIFY_WEBHOOK_URL": webhook,
            "PPU_CI_NOTIFY_TARGETS_JSON": targets_json,
        },
        check=True,
    )
    assert result.returncode == 0
    published = read_github_file(output) if output.exists() else {}
    assert (published.get("enabled") == "true") is expected


@pytest.mark.parametrize(
    "actor,trigger",
    [("human", "human"), (NIGHTLY_BOT, "human"), (NIGHTLY_BOT.upper(), NIGHTLY_BOT)],
)
def test_nightly_configuration_rejects_unexpected_logins(tmp_path, actor, trigger):
    steps = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]["steps"]
    output = tmp_path / "output"
    run_shell(
        find_step(steps, id="configured")["run"],
        output=output,
        env={
            **os.environ,
            "GITHUB_REPOSITORY": "vllm-project/vllm-sail",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_ACTOR": actor,
            "GITHUB_TRIGGERING_ACTOR": trigger,
            "PPU_CI_NOTIFY_WEBHOOK_URL": "https://example.invalid",
        },
        check=True,
    )
    assert not output.exists()


def test_accuracy_nightly_notification_passes_targets_json_secret():
    steps = workflow("ppu-accuracy-nightly.yaml")["jobs"]["notify-summary"]["steps"]
    configured = find_step(steps, id="configured")
    ensure = find_step(steps, name="Ensure gh CLI")
    assert ensure["if"] == "steps.configured.outputs.enabled == 'true'"
    assert not ensure.get("env")
    send = find_step(steps, name="Send one Markdown notification")
    assert (
        send["env"]["NOTIFY_NIGHTLY_VERSION"] == "${{ needs.select.outputs.version }}"
    )
    assert (
        configured["env"]["PPU_CI_NOTIFY_TARGETS_JSON"]
        == "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}"
    )
    assert (
        send["env"]["PPU_CI_NOTIFY_TARGETS_JSON"]
        == "${{ secrets.PPU_CI_NOTIFY_TARGETS_JSON }}"
    )


@pytest.mark.parametrize(
    "select_result,skip_build,build_result,should_build,should_test,needs_wheels",
    [
        ("success", False, "success", True, True, True),
        ("success", False, "failure", True, False, False),
        ("success", False, "skipped", True, False, False),
        ("success", True, "skipped", False, True, False),
        ("failure", False, "skipped", False, False, False),
        ("skipped", False, "skipped", False, False, False),
    ],
)
def test_accuracy_nightly_direct_wheel_build_contract(
    select_result, skip_build, build_result, should_build, should_test, needs_wheels
):
    jobs = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    build = jobs["build"]
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert build["needs"] == "select"
    assert build["permissions"] == {"contents": "read", "actions": "read"}
    assert "secrets" not in build
    assert build["with"] == {"pr_head_sha": "${{ needs.select.outputs.target_sha }}"}

    target_sha = "a" * 40
    run_id = "12345"
    context = {
        "github.run_id": run_id,
        "inputs.skip_wheel_build": skip_build,
        "needs.select.result": select_result,
        "needs.select.outputs.target_sha": target_sha,
        "needs.select.outputs.run_recipe": "true",
        "needs.select.outputs.run_recipe_810e": "true",
        "needs.select.outputs.run_reuse": "true",
        "needs.select.outputs.light_perf_models": "glm-5.3",
        "needs.build.result": build_result,
        "needs.resolve-image.result": "skipped",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    assert bool(expression(build["if"], context)) is should_build
    for name in ("recipe-model-sanity", "recipe-model-sanity-810e"):
        job = jobs[name]
        assert bool(expression(job["if"], context)) is should_test
        assert expression(job["with"]["wheel_source_sha"], context) == (
            "" if skip_build else target_sha
        )
        assert expression(job["with"]["build_run_id"], context) == (
            "" if skip_build else run_id
        )
    for name in ("recipe-light-perf", "upstream-reuse"):
        job = jobs[name]
        assert bool(expression(job["if"], context)) is needs_wheels
        assert expression(job["with"]["wheel_source_sha"], context) == target_sha
        assert expression(job["with"]["build_run_id"], context) == run_id
    assert jobs["upstream-reuse"]["with"]["ready_epoch"] == (
        "${{ needs.build.outputs.ready_epoch }}"
    )
    assert "build" in jobs["notify-summary"]["needs"]
    notify = find_step(
        jobs["notify-summary"]["steps"], name="Send one Markdown notification"
    )
    assert notify["env"]["NOTIFY_BUILD_RESULT"] == "${{ needs.build.result }}"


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
        "capture_baseline",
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
    selector = find_step(jobs["select"]["steps"], id="select")
    output = tmp_path / "prebuilt-output"
    script = selector["run"].replace("python3 -", f'"{sys.executable}" -', 1)
    run_shell(
        script,
        cwd=ROOT,
        output=output,
        env={
            **os.environ,
            "MODELS": models,
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": "false",
            "SKIP_WHEEL_BUILD": "true",
        },
        check=True,
    )
    values = read_github_file(output)
    assert "matrix" not in values
    assert values["recipe_models"] == ""
    assert values["run_recipe"] == "true"
    assert values["run_recipe_810e"] == "true"
    assert len(json.loads(values["recipe_810e_matrix"])["include"]) == 8
    assert values["full_run"] == "true"
    assert len(values["target_sha"]) == 40
    prebuilt_ctx = {
        **NIGHTLY_ACTORS,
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
        is True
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
        and step.get("id") != "bootstrap-checkout"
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

    # Validate runtime image config using the trusted workflow checkout.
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
    resolve_step = find_step(
        runtime_steps, name="Validate trusted PPU runtime image config"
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

    pin_step = find_step(resolve_job["steps"], id="resolve")
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_VERSION"]
        == "${{ needs.select.outputs.version }}"
    )
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_IMAGE_DIGEST"] == "${{ inputs.image_digest }}"
    )
    assert "--resolve-image --github-output" in pin_step["run"]
    assert 'python3 -I "${TRUSTED_DIR}/scripts/ci/ppu_ci_images.py"' in pin_step["run"]
    assert "docker" not in pin_step["run"]
    assert not any("cluster-run" in s.get("uses", "") for s in resolve_job["steps"])
    fake_trusted = fake_ci_checkout(tmp_path / "trusted")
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
    proc = run_shell(
        pin_step["run"],
        strict=True,
        output=gh_out,
        env={
            **os.environ,
            "TRUSTED_DIR": str(fake_trusted),
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1",
            "RUNNER_TEMP": str(runner_tmp),
        },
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

    def check_route(context, version):
        step = find_step(select_steps, id="version")
        assert step["env"]["TARGET_REF"] == "${{ inputs.target_ref }}"
        result = run_shell(
            step["run"],
            env={
                **os.environ,
                "TARGET_REF": context.get("inputs.target_ref", ""),
                "GITHUB_REF": context["github.ref"],
                "GITHUB_STEP_SUMMARY": os.devnull,
            },
            output="/dev/stdout",
            strict=True,
            check=True,
        )
        assert result.stdout == f"version={version}\n"
        queue = "main" if version == "main" else f"refs/heads/releases/{version}"
        assert expression(group_expr, context) == f"accuracy-nightly-{queue}"

    for ref, version in (
        ("refs/heads/main", "main"),
        ("refs/heads/releases/v0.34.0", "v0.34.0"),
        ("refs/heads/releases/v0.35.0", "v0.35.0"),
        ("refs/heads/releases/v12.100.3", "v12.100.3"),
    ):
        for event in ("workflow_dispatch", "schedule"):
            context = {
                "github.event_name": event,
                "github.ref": ref,
                "github.run_id": 42,
                "github.run_attempt": "1",
                "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
            }
            check_route(context, version)
            dispatch = jobs["dispatch-release"]
            assert "-f notify=" not in dispatch["steps"][0]["run"]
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
                check_route(context, version)
            assert not expression(dispatch["if"], context)
    for workflow_ref, target, version in (
        ("refs/heads/main", "releases/v0.34.0", "v0.34.0"),
        ("refs/heads/main", "refs/heads/releases/v0.34.0", "v0.34.0"),
        ("refs/heads/releases/v0.34.0", "main", "main"),
        ("refs/heads/releases/v0.34.0", "refs/heads/main", "main"),
        ("refs/heads/releases/v0.34.0", "v0.34.0", "v0.34.0"),
        ("refs/heads/releases/v0.34.0", "a" * 40, "v0.34.0"),
        ("refs/heads/releases/v0.35.0", "b" * 40, "v0.35.0"),
        ("refs/heads/releases/v0.36.0", "refs/tags/v0.35.0", "v0.36.0"),
        ("refs/heads/releases/v0.35.0", "releases/v0.36.0", "v0.36.0"),
        ("refs/heads/main", "refs/heads/releases/v0.36.0", "v0.36.0"),
        ("refs/heads/main", "a" * 40, "main"),
    ):
        override_ctx = {
            "github.event_name": "workflow_dispatch",
            "github.ref": workflow_ref,
            "inputs.target_ref": target,
            "vars.PPU_NIGHTLY_SCHEDULE_DISABLED": "",
        }
        check_route(override_ctx, version)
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
    check_route(release_dev_ctx, "v0.35.0")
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
        == "accuracy-nightly-refs/heads/releases/v0.34.0"
    )
    for target, expected_group in (
        ("releases/v0.34.0", "accuracy-nightly-refs/heads/releases/v0.34.0"),
        ("main", "accuracy-nightly-main"),
    ):
        dev_override_ctx = {**dev_ctx, "inputs.target_ref": target}
        assert expression(group_expr, dev_override_ctx) == expected_group
    assert dispatch["permissions"] == {"actions": "write"}
    for consumer in (
        "recipe-light-perf",
        "recipe-model-sanity",
        "recipe-model-sanity-810e",
    ):
        assert (
            jobs[consumer]["with"]["runtime_version"]
            == "${{ needs.select.outputs.version }}"
        )
    assert (
        pin_step["env"]["PPU_CI_RUNTIME_VERSION"]
        == "${{ needs.select.outputs.version }}"
    )


def test_nightly_release_fanout_validates_before_dispatch():
    step = workflow("ppu-accuracy-nightly.yaml")["jobs"]["dispatch-release"]["steps"][0]
    branches = step["env"]["RELEASE_BRANCHES"]

    def dispatch(value):
        return run_shell(
            'gh() { echo "$*"; }\n' + step["run"],
            env={
                **os.environ,
                "RELEASE_BRANCHES": expression(
                    branches, {"vars.PPU_NIGHTLY_RELEASE_BRANCHES": value}
                ),
                "GITHUB_REPOSITORY": "org/repo",
                "MODELS": "recipe:all",
            },
            strict=True,
        )

    prefix = "workflow run ppu-accuracy-nightly.yaml --repo org/repo --ref releases/"
    assert dispatch("").stdout == f"{prefix}v0.34.0 -f models=recipe:all\n"
    result = dispatch("releases/v0.36.0, releases/v0.35.0\nreleases/v0.36.0")
    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        f"{prefix}v0.{minor}.0 -f models=recipe:all" for minor in (36, 35)
    ]
    for invalid in (
        "main",
        "releases/v0.36.0-rc",
        "--help",
        "$(id)",
        "releases/v1x2x3",
    ):
        result = dispatch(f"releases/v0.34.0,{invalid}")
        assert result.returncode and not result.stdout


def test_nightly_model_timeouts_and_legacy_schedules(tmp_path):
    jobs = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    (tmp_path / ".ppu-bootstrap").symlink_to(ROOT, target_is_directory=True)
    output = tmp_path / "schedules"
    run_shell(
        find_step(jobs["select"]["steps"], id="schedules")["run"].replace(
            "python3 -I", f'"{sys.executable}" -I', 1
        ),
        cwd=tmp_path,
        output=output,
        check=True,
    )
    overrides = json.loads(read_github_file(output)["overrides"])
    leaf = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    worker = find_step(leaf["steps"], id="recipe")
    for row, light_perf, expected in (
        ({}, False, (210, 120, 110)),
        ({}, True, (210, 120, "")),
        (overrides["minimax-m3-810e"], False, (120, 210, 195)),
        (overrides["minimax-m3.1-flash-810e"], False, (120, 210, 195)),
    ):
        context = {f"matrix.model.{key}": value for key, value in row.items()}
        context["inputs.light_perf"] = light_perf
        assert (
            expression(worker["with"]["timeout_minutes"], context),
            expression(worker["with"]["execution_timeout_minutes"], context),
            expression(worker["env"]["SAIL_K8S_RECIPE_TIMEOUT_MINUTES"], context),
        ) == expected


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
                "sdk_sha256": "1" * 64,
                "torch_sha256": "2" * 64,
                "versions": {
                    "vllm": "0.10.2+sail",
                    "vllm_sail": "0.34.0.dev1",
                    "torch": "2.13.0",
                    "pla": "2.2.2+eda543",
                    "acext": "0.4.1",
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


@pytest.fixture(scope="module")
def recipe_retention_workflows():
    return {
        "fast_sanity": workflow("_ppu-recipe-fast-sanity.yaml"),
        "model_sanity": workflow("_ppu-recipe-model-sanity.yaml"),
    }


def test_recipe_retention_workflow_contracts(recipe_retention_workflows):
    for tier, config in recipe_retention_workflows.items():
        steps = config["jobs"]["sanity"]["steps"]
        runtime, collect, retain, publish = (
            find_step(steps, id=step_id)
            for step_id in ("recipe", "collect", "retain", "publish")
        )
        upload = find_step(steps, uses="actions/upload-artifact@v4")
        assert (
            upload["with"]["path"] == "${{ steps.runtime.outputs.public }}/summary.json"
        )
        assert steps.index(runtime) < steps.index(collect) < steps.index(retain)
        assert steps.index(retain) < steps.index(publish)
        assert "steps.runtime.outcome == 'success'" in retain["if"]
        if tier == "model_sanity":
            assert "steps.verify-trusted.outcome == 'success'" in retain["if"]
            assert "steps.tools.outcome == 'success'" in retain["if"]
            light_perf = config[True]["workflow_call"]["inputs"]["light_perf"]
            assert light_perf["type"] == "boolean"
            assert light_perf["default"] is False
            for enabled, expected in ((False, tier), (True, "light_perf")):
                context = {"inputs.light_perf": enabled}
                assert expression(retain["env"]["TIER"], context) == expected
        else:
            assert retain["env"]["TIER"] == tier
        assert all(
            "PPU_CI_PRIVATE_RESULTS_ROOT" not in step.get("env", {}) for step in steps
        )
        assert (
            not {"PPU_CI_HF_HOME", "GSM8K_DATASET_PATH", "PPU_CI_DG_CACHE_DIR"}
            & runtime["env"].keys()
        )
        assert runtime["uses"] == EXPECTED_CLUSTER_RUN_USES


def test_light_perf_skips_host_python_setup_and_publishes_grouped_results():
    steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    tools = find_step(steps, id="tools")
    recipe = find_step(steps, id="recipe")
    publish = find_step(steps, id="publish-light-perf")
    assert "matrix.model.presets" in recipe["env"]["PPU_LIGHT_PERF_PRESETS"]
    assert "matrix.model.preset_cases" in publish["env"]["PPU_LIGHT_PERF_PRESET_CASES"]
    for light in (True, False):
        context = {
            "inputs.light_perf": light,
            "steps.runtime.outcome": "success",
            "steps.verify-trusted.outcome": "success",
            "steps.tools.outcome": "skipped",
            "steps.recipe.outcome": "success",
            "steps.collect.outcome": "success",
        }
        assert bool(expression(tools["if"], context)) != light
        for step_id in ("collect", "retain", "publish-light-perf"):
            step = find_step(steps, id=step_id)
            assert bool(expression(step["if"], context)) == light
            assert not expression(
                step["if"], {**context, "steps.verify-trusted.outcome": "failure"}
            )


def test_light_perf_artifact_upload_precedes_failed_verdict():
    steps = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]["steps"]
    publish = find_step(steps, id="publish-light-perf")
    upload = next(
        step
        for step in steps
        if step.get("uses") == "actions/upload-artifact@v4"
        and "steps.publish-light-perf.outcome" in step.get("if", "")
    )
    gate = next(
        step
        for step in steps
        if "steps.publish-light-perf.outputs.status" in step.get("if", "")
    )
    assert steps.index(publish) < steps.index(upload) < steps.index(gate)
    assert gate["run"] == "exit 1"
    context = {"steps.publish-light-perf.outcome": "success"}
    for status in ("pass", "fail"):
        context["steps.publish-light-perf.outputs.status"] = status
        assert expression(upload["if"], context)
        assert expression(gate["if"], context) == (status == "fail")


@pytest.mark.parametrize(
    "layout, symlink, vllm_mode, logs_mode",
    [
        ("shared", None, 0o755, 0o755),
        ("shared", "vllm", 0o755, 0o755),
        ("shared", "logs", 0o755, 0o755),
        ("shared", None, 0o775, 0o755),
        ("shared", None, 0o777, 0o755),
        ("shared", None, 0o755, 0o775),
        ("shared", None, 0o755, 0o777),
        ("legacy", None, 0o755, 0o755),
        ("legacy", "vllm", 0o755, 0o755),
        ("legacy", "logs", 0o755, 0o755),
        ("legacy", None, 0o775, 0o755),
        ("legacy", None, 0o777, 0o755),
        ("legacy", None, 0o755, 0o775),
        ("legacy", None, 0o755, 0o777),
        ("aliased-legacy", None, 0o775, 0o755),
        ("parent-segment", None, 0o755, 0o755),
    ],
    ids=lambda value: oct(value) if isinstance(value, int) else None,
)
def test_recipe_retention_archive_layout(
    tmp_path, layout, symlink, vllm_mode, logs_mode
):
    from scripts.ci.ppu_recipe_retention import retain

    root = tmp_path / "archive"
    root.mkdir(mode=0o700)
    logs = root / "vllm" / "logs"
    logs.mkdir(parents=True)
    logs.parent.chmod(vllm_mode)
    logs.chmod(logs_mode)
    if symlink:
        component = logs.parent if symlink == "vllm" else logs
        redirected = tmp_path / "redirected"
        redirected.mkdir()
        # Preserve the resolved legacy suffix when vllm is a symlink.
        target = component.rename(redirected / component.name)
        component.symlink_to(target, target_is_directory=True)

    configured_root = root
    if layout == "legacy":
        configured_root = logs
    elif layout == "aliased-legacy":
        alias = tmp_path / "alias"
        alias.symlink_to(logs.parent, target_is_directory=True)
        configured_root = alias / "logs"
    elif layout == "parent-segment":
        configured_root = logs.parent / ".."

    (tmp_path / "launcher.log").write_text("synthetic log\n")
    env = {
        "PPU_CI_PRIVATE_RESULTS_ROOT": str(configured_root),
        "PPU_CI_SOURCE_SHA": "a" * 40,
        "PPU_CI_ARTIFACT_DIR": str(tmp_path),
        "TIER": "fast_sanity",
        "MODEL_KEY": "test-model",
        "GITHUB_RUN_ID": "101",
        "GITHUB_RUN_ATTEMPT": "2",
        "RUNNER_TEMP": str(tmp_path / "runner-temp"),
        "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
        "RECIPE_OUTCOME": "failure",
    }
    leaf = logs / "vllm-sail"
    error = None
    if layout == "parent-segment":
        error = "expected an absolute retention root"
    elif symlink or (vllm_mode, logs_mode) != (0o755, 0o755):
        error = "unexpected retention directory type or mode"
    if error is None:
        if layout == "legacy":
            leaf.mkdir(mode=0o700)
        retain(env)
        destination = leaf / "101-2/fast_sanity/test-model"
        assert (destination / "launcher.log").read_text() == "synthetic log\n"
    else:
        with pytest.raises(ValueError, match=f"^{error}$"):
            retain(env)
        assert not leaf.exists()
    assert not (logs / "vllm").exists()


@pytest.mark.parametrize("tier", ["fast_sanity", "model_sanity"])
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
    recipe_retention_workflows, tmp_path, tier, exit_code, status, retention_case
):
    steps = recipe_retention_workflows[tier]["jobs"]["sanity"]["steps"]
    collect, retain, publish = (
        find_step(steps, id=step_id) for step_id in ("collect", "retain", "publish")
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
    prefix_dirs = (retention_root / "vllm", retention_root / "vllm" / "logs")
    subtree = prefix_dirs[-1] / "vllm-sail"
    if retention_case in {"shared_root", "public_subtree"}:
        for directory in prefix_dirs:
            directory.mkdir()
            directory.chmod(0o755)
        subtree.mkdir()
        subtree.chmod(0o700 if retention_case == "shared_root" else 0o755)
    attempt_dir = subtree / "101-2" / tier
    retained_dir = attempt_dir / "glm-5.3"
    if retention_case == "retry":
        for directory in (
            *prefix_dirs,
            subtree,
            attempt_dir.parent,
            attempt_dir,
            retained_dir,
        ):
            directory.mkdir(mode=0o700)
        index = retained_dir / "index.json"
        index.write_text("original index")
        index.chmod(0o600)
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

    files_to_pack = {
        "results/summary.json": (json.dumps(private_summary) + "\n").encode("utf-8"),
        "provenance.json": b"private provenance",
        "runtime-fingerprint.json": b"{}",
    }
    nonce = "0123456789abcdef0123456789abcdef"
    _, bundle_lines = encode_artifact_bundle(files_to_pack, nonce)

    k8s_log_dir = tmp_path / "k8s_logs"
    write_monitor_log(k8s_log_dir, [f"[worker-0] {retention_root}", *bundle_lines])
    (k8s_log_dir / "_setup").mkdir(parents=True)
    (k8s_log_dir / "_setup" / "setup-101-2.log").write_text(
        "synthetic-private-stdout\n", encoding="utf-8"
    )
    (k8s_log_dir / "job-1" / "stage.log").write_text(
        "synthetic-private-stderr\n", encoding="utf-8"
    )
    collect_result = run_shell(
        collect["run"],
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
    retain_result = run_shell(
        retain["run"],
        output=outputs,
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
        },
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
        for name, source in retained_sources.items():
            assert (retained_dir / name).read_bytes() == source.read_bytes()
    elif retention_case == "retry":
        assert (retained_dir / "index.json").read_text() == "original index"
    else:
        assert not retained_dir.exists()
    if expected_retention == "retained" or retention_case == "retry":
        for entry in retention_root.rglob("*"):
            expected_mode = 0o700 if entry.is_dir() else 0o600
            if retention_case == "shared_root" and entry in prefix_dirs:
                expected_mode = 0o755
            assert stat.S_IMODE(entry.stat().st_mode) == expected_mode
    assert not list(retention_root.rglob(".staging-*"))
    if expected_retention == "not_configured":
        assert (
            retain_result.stdout
            == "::warning::private results retention not configured\n"
        )
    else:
        assert retain_result.stdout == ""

    publish_result = run_shell(
        publish["run"],
        env={
            **os.environ,
            "RECIPE_OUTCOME": "failure" if exit_code else "success",
            "RETENTION_OUTCOME": "failure" if retain_result.returncode else "success",
            "RETENTION": retention,
            "MODEL_KEY": "glm-5.3",
            "TIER": tier,
            "TRUSTED_CI_DIR": str(ROOT),
            "PPU_CI_SOURCE_DIR": str(ROOT),
            "TRUSTED_HOST_DIR": str(ROOT),
            "PRIVATE_DIR": str(private_dir),
            "PUBLIC_DIR": str(public_dir),
            "GITHUB_STEP_SUMMARY": str(job_summary),
        },
        check=True,
    )
    if expected_error:
        status = "fail"
    public_summary = (public_dir / "summary.json").read_text()
    if exit_code:
        reason = {
            "model_sanity": "micro_e2e_failed",
            "fast_sanity": "chat_probe_failed",
        }[tier]
    else:
        reason = "private_retention_failed" if expected_error else "not_applicable"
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
    destination = (
        retention_root / "vllm" / "logs" / "vllm-sail" / "101-2" / tier / "test-model"
    )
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
            "TRUSTED_CI_DIR": str(ROOT),
            "TRUSTED_HOST_DIR": str(ROOT),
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
            "TRUSTED_CI_DIR": str(ROOT),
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


@pytest.mark.parametrize(
    "changed,shortcut,run_all,preview,scope",
    [
        ('["tests/upstream_reuse/modules/kv_cache.json"]', True, False, "", "changed"),
        ('["src.py"]', False, False, "", "pr"),
        ('["src.py"]', False, True, "", "all"),
        ("", False, False, "", "all"),
        ("", False, False, '["scripts/ci/ppu_reuse_runner.py"]', "pr"),
    ],
)
def test_reuse_scope_and_diff_are_forwarded(changed, shortcut, run_all, preview, scope):
    call = workflow("ppu-build-and-test.yaml")["jobs"]["upstream-reuse"]["with"]
    ctx = {
        "inputs.changed_files": changed,
        "inputs.upstream_reuse_only": shortcut,
        "inputs.run_all_tests": run_all,
        "needs.runtime-image.outputs.preview_files": preview,
    }
    assert expression(call["scope"], ctx) == scope
    assert expression(call["changed_files"], ctx) == (changed or preview or "[]")
    assert (
        expression(
            call["ready_epoch"],
            {
                "needs.build.outputs.ready_epoch": "1",
                "needs.runtime-image.outputs.ready_epoch": "2",
            },
        )
        == "1"
    )
    assert (
        expression(
            call["ready_epoch"], {"needs.runtime-image.outputs.ready_epoch": "2"}
        )
        == "2"
    )


def test_reuse_only_executing_jobs_stamp_the_retry_budget(tmp_path):
    jobs = workflow("_ppu-upstream-reuse.yaml")["jobs"]
    for lane in ("cpu", "upstream-reuse"):
        steps = jobs[lane]["steps"]
        record = find_step(steps, id="execution")
        assert record["env"]["START"] == "${{ steps.budget.outputs.start }}"
        assert (
            record["env"]["RESULTS"] == "${{ steps.runtime.outputs.artifacts }}/reuse"
        )
        assert steps.index(record) < steps.index(
            find_step(steps, uses="actions/upload-artifact@v4")
        )
        results = tmp_path / lane
        results.mkdir()
        run_shell(
            record["run"],
            env=dict(
                os.environ, RESULTS=str(results), START="3700", GITHUB_RUN_ATTEMPT="2"
            ),
            strict=True,
            check=True,
        )
        assert json.loads((results / "attempt.json").read_text()) == {
            "attempt": 2,
            "budget_start": 3700,
        }
    summary = jobs["summarize"]["steps"]
    assert all(step.get("id") != "execution" for step in summary)
    budget = find_step(summary, id="budget")
    assert budget == find_step(jobs["cpu"]["steps"], id="budget")
    check = find_step(summary, name="Validate results against the original plan")
    assert summary.index(budget) < summary.index(check)
    assert check["env"]["READY"] == "${{ inputs.ready_epoch }}"
    assert check["env"]["ATTEMPT_START"] == "${{ steps.budget.outputs.start }}"
    assert '--run-attempt "$GITHUB_RUN_ATTEMPT"' in check["run"]
    assert '--attempt-start "$ATTEMPT_START"' in check["run"]


def test_reuse_checks_planned_job_results():
    jobs = workflow("_ppu-upstream-reuse.yaml")["jobs"]
    assert set(jobs["summarize"]["needs"]) == set(jobs) - {"summarize"}
    assert jobs["summarize"]["if"] == "always()"
    assert jobs["cpu"]["runs-on"] == "sail-cluster"
    assert jobs["cpu"]["container"]["image"] == "${{ needs.plan.outputs.image }}"
    cpu = find_step(
        jobs["cpu"]["steps"], name="Run CPU shards with no visible accelerators"
    )
    assert cpu["env"]["REUSE_CARDS"] == "0"
    assert cpu["env"]["REUSE_SHARD"] == "cpu"
    for lane, output in (("cpu", "has_cpu"), ("upstream-reuse", "has_ppu")):
        job = jobs[lane]
        assert job["needs"] == "plan"
        for expected in ("true", "false"):
            assert expression(
                job["if"], {"needs.plan.outputs." + output: expected}
            ) is (expected == "true")
    guard = find_step(
        jobs["summarize"]["steps"], name="Require all and only the planned jobs"
    )
    assert guard["if"] == "always()"
    for plan, has_cpu, has_ppu, cpu, ppu, ok in [
        ("success", "true", "true", "success", "success", True),
        ("success", "false", "false", "skipped", "skipped", True),
        ("success", "true", "false", "success", "skipped", True),
        ("success", "false", "true", "skipped", "success", True),
        ("success", "true", "false", "skipped", "skipped", False),
        ("success", "true", "true", "success", "cancelled", False),
        ("success", "true", "true", "failure", "success", False),
        ("success", "true", "true", "success", "skipped", False),
        ("success", "true", "true", "success", "failure", False),
        ("success", "false", "true", "success", "success", False),
        ("failure", "false", "false", "skipped", "skipped", False),
        ("success", "", "", "skipped", "skipped", False),
    ]:
        result = subprocess.run(
            ["bash", "-euc", guard["run"]],
            capture_output=True,
            env=dict(
                os.environ,
                PLAN_RESULT=plan,
                HAS_CPU=has_cpu,
                HAS_PPU=has_ppu,
                CPU_RESULT=cpu,
                PPU_RESULT=ppu,
            ),
        )
        assert (result.returncode == 0) is ok


@pytest.mark.parametrize(
    "models,scheduled,skip,override,expected",
    [
        ("upstream_reuse", False, False, "", True),
        ("upstream_reuse", False, True, "", None),
        ("upstream_reuse", False, False, "some-tag", None),
        ("recipe:all", False, False, "", False),
        ("", True, False, "", True),
    ],
)
def test_nightly_reuse_selection(tmp_path, models, scheduled, skip, override, expected):
    jobs = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    step = find_step(jobs["select"]["steps"], id="select")
    output = tmp_path / "output"
    result = run_shell(
        step["run"].replace("python3 -", f'"{sys.executable}" -', 1),
        cwd=ROOT,
        output=output,
        env={
            **os.environ,
            "MODELS": models,
            "SCHEDULED_REUSE": str(scheduled).lower(),
            "GITHUB_ACTOR": "maintainer",
            "SKIP_WHEEL_BUILD": str(skip).lower(),
            "IMAGE_OVERRIDE": override,
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": str(scheduled).lower(),
            "SCHEDULED_LIGHT_PERF_ENABLED": "false",
        },
    )
    if expected is None:
        assert result.returncode != 0 and "Upstream reuse requires" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    info = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert info["run_reuse"] == str(expected).lower()
    if models == "upstream_reuse":
        assert (
            info["run_recipe"] == info["run_recipe_810e"] == info["full_run"] == "false"
        )
        assert not info["light_perf_models"]
    for ref, enabled in [("main", True), ("releases/v0.34.0", False)]:
        assert (
            expression(
                step["env"]["SCHEDULED_REUSE"],
                {"github.event_name": "schedule", "github.ref": "refs/heads/" + ref},
            )
            is enabled
        )
    job = jobs["upstream-reuse"]
    assert (
        job["with"]["pr_head_sha"]
        == job["with"]["wheel_source_sha"]
        == "${{ needs.select.outputs.target_sha }}"
    )
    assert (
        job["with"]["scope"] == "all"
        and job["with"]["build_run_id"] == "${{ github.run_id }}"
    )
    assert "upstream-reuse" in jobs["notify-summary"]["needs"]
    assert (
        expression(
            job["if"],
            {
                "needs.select.result": "success",
                "needs.build.result": "success",
                "needs.select.outputs.run_reuse": info["run_reuse"],
                "inputs.skip_wheel_build": skip,
            },
        )
        is expected
    )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, True),
        ({"TARGET_REF": ""}, True),
        ({"TARGET_REF": "refs/heads/main"}, True),
        ({"IMAGE_OVERRIDE": ""}, True),
        ({"GITHUB_ACTOR": "maintainer"}, False),
        ({"GITHUB_EVENT_NAME": "push"}, False),
        ({"GITHUB_REF": "refs/heads/releases/v0.34.0"}, False),
        ({"GITHUB_REF": "refs/heads/topic"}, False),
        ({"TARGET_REF": "releases/v0.34.0"}, False),
        ({"TARGET_REF": "a" * 40}, False),
        ({"SKIP_WHEEL_BUILD": "true"}, False),
        ({"MODELS": "recipe:glm-5.3"}, False),
        ({"MODELS": ""}, False),
    ],
)
def test_nightly_bot_recipe_dispatch_reuse(tmp_path, overrides, expected):
    jobs = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    step = find_step(jobs["select"]["steps"], id="select")
    env = {
        **os.environ,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_ACTOR": "nightly-scheduler[bot]",
        "GITHUB_REF": "refs/heads/main",
        "TARGET_REF": "main",
        "MODELS": "recipe:all",
        "IMAGE_OVERRIDE": "nightly-image",
        "SKIP_WHEEL_BUILD": "false",
        "RECIPE_PUBLIC_ENABLED": "true",
        "SCHEDULED_RECIPE_ENABLED": "false",
        "SCHEDULED_REUSE": "false",
        **overrides,
    }
    output = tmp_path / "output"
    run_shell(
        step["run"].replace("python3 -", f'"{sys.executable}" -', 1),
        cwd=ROOT,
        output=output,
        env=env,
        check=True,
    )
    values = read_github_file(output)
    assert values["run_reuse"] == str(expected).lower()
    assert values["run_recipe"] == "true"
    if env["MODELS"] == "recipe:all":
        assert values["run_recipe_810e"] == "true"
    assert step["env"]["TARGET_REF"] == "${{ inputs.target_ref }}"
    assert "image_tag" not in jobs["upstream-reuse"]["with"]
    assert "image_digest" not in jobs["upstream-reuse"]["with"]


def test_upstream_reuse_only_runs_in_the_authorized_pipeline_and_nightly():
    texts = {path.name: path.read_text() for path in WORKFLOWS.glob("*.y*ml")}
    callers = {
        name for name, text in texts.items() if "_ppu-upstream-reuse.yaml" in text
    }
    assert callers == {"ppu-build-and-test.yaml", "ppu-accuracy-nightly.yaml"}
    runners = {
        name
        for name, text in texts.items()
        if re.search(
            r"\b(?:pytest|bash|python3?)\s+.*(?:tests/upstream_reuse|ppu_upstream_reuse\.(?:py|sh))",
            text,
        )
        or 'ppu_k8s_pod_entrypoint.sh" upstream-reuse' in text
    }
    assert runners == {"_ppu-upstream-reuse.yaml"}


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
    assert "ppu_ci_wheel_requirements transformers ''" in text
    assert "ppu_ci_install" not in text
    assert "PIP_INDEX_URL" not in text
    assert text.count("python -m pip install") == 1
    assert "requirements/dev.txt" not in text
    assert "current_platform.is_ppu()" in text
    assert "VLLM_TARGET_DEVICE=cpu" in text
    assert "torch.cuda.is_available()" in text
    assert "assert count == expected" in text
    assert "capability == (8, 9)" in text
    assert 'assert "890" in name.upper()' in text
    assert 'cd "${WORK_DIR}"' in text
    assert "cp -a /upstream" not in text and "PYTHONPATH=" not in text
    assert "ppu_upstream_reuse.py" in text
    assert "run --plan" in text and "--shard" in text
    assert "for index in range(count)" in text


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, None),
        ({"count": 2, "expected": 2, "numba_version": "0.68.0"}, None),
        ({"count": 0, "expected": 0, "is_ppu": False, "available": False}, None),
        ({"count": 0, "expected": 0}, "namespace"),
        ({"count": 2, "expected": 2, "bad_index": 1}, "non-M890"),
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
    import importlib.metadata

    def version(name):
        assert name == "numba"
        if "numba_version" not in change:
            raise importlib.metadata.PackageNotFoundError(name)
        return change["numba_version"]

    monkeypatch.setattr(importlib.metadata, "version", version)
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
        is_cpu=lambda: not values["is_ppu"],
        get_device_capability=lambda _: values["platform_capability"],
    )
    if values.get("expected") == 0:
        # No general plugins are loaded for the upstream CPU target.
        del platform.is_ppu
    torch = types.SimpleNamespace(
        __file__="/site-packages/torch/__init__.py",
        __version__="2.13+sail",
        cuda=types.SimpleNamespace(
            is_available=lambda: values["available"],
            device_count=lambda: values["count"],
            get_device_name=lambda i: (
                "other" if i == values.get("bad_index") else values["name"]
            ),
            get_device_capability=lambda _: values["capability"],
        ),
    )
    modules = {
        "numba": None,  # An optional package must not be imported by preflight.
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
        "REUSE_CARDS": str(values.get("expected", 1)),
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
        assert identity["is_ppu"] == values["is_ppu"]
        assert identity["device_count"] == values["count"]
        assert (
            identity["devices"]
            == [{"name": "ZW-M890P", "capability": [8, 9]}] * values["count"]
        )
        assert identity["numba_version"] == change.get("numba_version")
        assert identity["torchvision_version"] == "0.28.0"
        assert identity["hf_home"] == "/nas_aisw/datasets/hf_cache"
        assert identity["hf_hub_cache"] == "/nas_aisw/datasets/hf_cache/hub"
        assert identity["checkpoint_root"] == "/nas_aisw/datasets/checkpoints/LLM"
        assert identity["810e"] == "skipped: runner unavailable"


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
        (b"", {"run_all": "true"}),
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


def test_preview_module_diff_matches_dispatch_and_gate(build_jobs, tmp_path):
    runtime = build_jobs["runtime-image"]
    step = next(s for s in runtime["steps"] if s.get("id") == "preview_files")
    assert (
        runtime["outputs"]["preview_reuse_only"]
        == "${{ steps.preview_files.outputs.reuse_only }}"
    )
    repo = tmp_path / "preview"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Tester")
    git("config", "user.email", "tester@example.com")
    for directory in (
        "scripts/ci",
        ".github/workflows",
        "tests/upstream_reuse/modules",
    ):
        shutil.copytree(ROOT / directory, repo / directory)
    pin = ".github/vllm-main-verified.commit"
    shutil.copyfile(ROOT / pin, repo / pin)
    git("add", ".")
    git("commit", "--no-gpg-sign", "-qm", "Base")

    def probe(base, head):
        output = tmp_path / "output"
        output.write_text("")
        subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                step["run"].replace("python3 -I", f'"{sys.executable}" -I', 1),
            ],
            env={
                **os.environ,
                "SOURCE_DIR": str(repo),
                "BASE_SHA": base,
                "GITHUB_SHA": head,
                "GITHUB_OUTPUT": str(output),
            },
            check=True,
        )
        return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def commit():
        base = git("rev-parse", "HEAD")
        git("add", "-A")
        git("commit", "--no-gpg-sign", "-qm", "Proposed changes")
        return base, git("rev-parse", "HEAD")

    path = "tests/upstream_reuse/modules/kv_cache.json"
    renamed = path.replace("kv_cache", "new_cache")
    (repo / path).write_text("{}")
    base, head = commit()
    values = probe(base, head)
    assert values == {"reuse_only": "true", "changed_files": json.dumps([path])}
    assert probe(head, head) == {"run_all": "true"}
    assert "reuse_only" not in probe(base, base)
    assert "reuse_only" not in probe("", head)
    context = {
        "github.event_name": "pull_request",
        "github.event.action": "synchronize",
        "github.event.pull_request.draft": False,
        "github.event.pull_request.labels.*.name": ["ci-preview"],
        "needs.runtime-image.outputs.preview_reuse_only": values["reuse_only"],
        "needs.runtime-image.outputs.preview_files": values["changed_files"],
        "needs.runtime-image.outputs.upstream_reuse": "true",
        "needs.runtime-image.result": "success",
        "needs.build.result": "success",
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "true",
    }
    for job_id in ("pin-unit-tests", "model-tests", "recipe-sanity"):
        context["needs.runtime-image.outputs.recipe_sanity"] = (
            "false" if job_id == "model-tests" else "true"
        )
        assert not expression(build_jobs[job_id]["if"], context)
    for job_id in ("runtime-image", "build", "upstream-reuse", "gate"):
        assert expression(build_jobs[job_id]["if"], context)
    assert expression(
        build_jobs["gate"]["steps"][0]["env"]["UPSTREAM_REUSE_ONLY"], context
    )
    call = build_jobs["upstream-reuse"]["with"]
    assert expression(call["scope"], context) == "changed"
    assert expression(call["changed_files"], context) == values["changed_files"]
    (repo / path).rename(repo / renamed)
    changes = probe(*commit())
    assert changes.get("reuse_only") == "true"
    assert json.loads(changes["changed_files"]) == [path, renamed]
    (repo / renamed).unlink()
    assert probe(*commit()) == {
        "reuse_only": "true",
        "changed_files": json.dumps([renamed]),
    }
    (repo / path).write_text("{}")
    (repo / pin).unlink()
    assert "reuse_only" not in probe(*commit())
    (repo / path).write_text("{ }")
    assert "reuse_only" not in probe(*commit())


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


def test_selector_bootstrap_uses_workflow_revision():
    helper = "scripts/ci/ppu_ci_pyyaml.sh"
    for filename, job in (
        ("_ppu-recipe-fast-sanity.yaml", "prepare"),
        ("_ppu-recipe-model-sanity.yaml", "prepare"),
        ("ppu-accuracy-nightly.yaml", "select"),
    ):
        steps = workflow(filename)["jobs"][job]["steps"]
        checkout = find_step(steps, id="bootstrap-checkout")
        assert checkout["with"]["ref"] == "${{ github.sha }}"
        assert checkout["with"]["persist-credentials"] is False
        files = checkout["with"]["sparse-checkout"].splitlines()
        assert helper in files
        if filename == "ppu-accuracy-nightly.yaml":
            assert "scripts/ci/ppu_recipe.py" in files
            assert "tests/ppu/policy/models" in files
        install = find_step(steps, name="Install Recipe selector dependency")
        assert install["run"] == f"bash {checkout['with']['path']}/{helper}"
        assert install.get("if") == checkout.get("if")
        assert (
            steps.index(checkout)
            < steps.index(install)
            < steps.index(find_step(steps, name="Check out vLLM SAIL"))
        )
    for filename in (
        "ppu-build-and-test.yaml",
        "ppu-pr-nightly.yaml",
        "recipe-validate.yaml",
    ):
        assert helper in (WORKFLOWS / filename).read_text()


def test_selector_bootstrap_prefers_venv_and_rechecks_isolated_import(tmp_path):
    script = ROOT / "scripts/ci/ppu_ci_pyyaml.sh"
    venv = tmp_path / "venv"
    python = tmp_path / "python3"
    python.write_text(
        """#!/bin/bash
set -eu
[[ "$PWD" = / ]]
case "$*" in
    "-I -c import yaml") [[ "$0" == "$VENV/bin/python" && -f "$VENV/installed" ]] ;;
    "-I -m venv $VENV") mkdir -p "$VENV/bin"; cp "$0" "$VENV/bin/python" ;;
    "-I -m pip install --quiet --no-cache-dir PyYAML==6.0.3") touch "$VENV/installed" ;;
    *) exit 2 ;;
esac
"""
    )
    python.chmod(0o755)
    env = dict(os.environ, VENV=str(venv), PATH=f"{tmp_path}:{os.environ['PATH']}")
    result = subprocess.check_output(["bash", script, venv], env=env, text=True)
    assert result.strip() == str(venv / "bin/python")
    assert (venv / "installed").exists()


def test_runtime_preflight_resolves_fast_sanity_matrix_in_isolated_container(
    build_jobs, tmp_path
):
    step = find_step(build_jobs["runtime-image"]["steps"], id="recipe_matrix")
    base_ctx = {
        "vars.PPU_RECIPE_PUBLIC_ENABLED": "",
        "steps.recipe.outputs.supported": "true",
    }
    assert bool(expression(step["if"], base_ctx)) is True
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
    src_dir = fake_ci_checkout(
        tmp_path / "src",
        {
            "ppu_e2e_select.py": "raise SystemExit('candidate selector must not be executed')\n"
        },
    )
    trusted_dir = fake_ci_checkout(tmp_path / "trusted")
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
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(src_dir),
        "TRUSTED_DIR": str(trusted_dir),
    }
    res = run_shell(
        step["run"], env={**env, "FAKE_SELECTOR_OUT": valid}, output=output, strict=True
    )
    assert res.returncode == 0, res.stderr
    values = read_github_file(output)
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
        res_bad = run_shell(
            step["run"],
            env={**env, "FAKE_SELECTOR_OUT": bad},
            output=bad_out,
            strict=True,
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
    assert worker["env"]["TIER"] == "fast_sanity"
    assert worker["env"]["PPU_CI_RECIPE_HARDWARE"] == "${{ inputs.hardware }}"
    assert sanity["timeout-minutes"] == 120
    assert (
        int(worker["with"]["timeout_minutes"])
        + int(worker["with"]["execution_timeout_minutes"])
        < sanity["timeout-minutes"]
    )
    assert "${{ inputs.hardware }}" in wf["concurrency"]["group"]
    for hardware, board in (
        ("zhenwu_m890", "ZW-M890P"),
        ("zhenwu_810e", "OAM-810E"),
    ):
        selector = worker["with"]["node_selector"].removeprefix("board-type=")
        assert expression(selector, {"inputs.hardware": hardware}) == board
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
        "recipes/models/Qwen/Qwen3.8-27B.yaml",
        "tests/e2e/models/test_dummy.py",
        "scripts/ci/ppu_recipe.py",
        "scripts/ci/ppu_e2e_select.py",
        "scripts/ci/public_docs.py",
        "tools/render_env_docs.py",
        "vllm_sail/envs.py",
    ):
        assert _matches_pr_paths(should_match), should_match
    for should_skip in ("README.md", "vllm_sail/platform.py"):
        assert not _matches_pr_paths(should_skip), should_skip

    job = cfg["jobs"]["validate"]
    _assert_cluster_runner_container(job)
    assert job["timeout-minutes"] <= 15
    assert not any(
        step.get("uses", "").startswith("actions/setup-python@")
        for step in job["steps"]
    )
    checkout = checkouts(job)[0]
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False

    step = next(s for s in job["steps"] if "ppu_recipe.py diff" in s.get("run", ""))
    assert "ppu_recipe.py validate --all --vllm-parser skip" in step["run"]
    assert '--output "$RUNNER_TEMP/public-docs/resolved-command-diff.md"' in step["run"]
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
    shutil.copytree(ROOT / "recipes", repo / "recipes")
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
            "RUNNER_TEMP": str(tmp_path),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "::notice title=Model Recipe Sign-off Checklist::" in res.stdout
    assert "Model Recipe Sign-off Reminder" in summary_file.read_text()

    # Ordinary non-recipe YAML passes with an empty resolved command diff.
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
            "RUNNER_TEMP": str(tmp_path),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert ordinary_res.returncode == 0, ordinary_res.stderr
    assert not ordinary_summary.exists()
    assert (tmp_path / "public-docs/resolved-command-diff.md").read_text() == ""

    # Counterexample: stray ppu-serving/v1 YAML copied under configs/ fails the workflow step.
    shutil.copy2(
        repo / "recipes/models/Qwen/Qwen3.8-27B.yaml",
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
            "RUNNER_TEMP": str(tmp_path),
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert stray_res.returncode != 0
    assert (
        "stray 'ppu-serving/v1' recipe file(s) outside recipes/models/*.yaml: "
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
        ("_ppu-model-tests.yaml", "e2e"): (
            "runtime",
            ("source_rel", "trusted_rel", "trusted_host_rel"),
        ),
        ("_ppu-pin-ut.yaml", "pin-unit-tests"): (
            "runtime",
            ("source_rel", "trusted_rel", "trusted_host_rel", "upstream_rel"),
        ),
        ("_ppu-recipe-fast-sanity.yaml", "sanity"): (
            "runtime",
            ("trusted_host_rel", "source_rel"),
        ),
        ("_ppu-recipe-model-sanity.yaml", "sanity"): (
            "runtime",
            ("trusted_rel", "source_rel"),
        ),
        ("_ppu-upstream-reuse.yaml", "plan"): (
            "runtime",
            ("source_rel", "trusted_rel", "upstream_rel", "trusted_host_rel"),
        ),
        ("_ppu-upstream-reuse.yaml", "cpu"): (
            "runtime",
            ("source_rel", "upstream_rel"),
        ),
        ("_ppu-upstream-reuse.yaml", "summarize"): (
            "runtime",
            ("trusted_rel",),
        ),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"): (
            "runtime",
            ("source_rel", "trusted_rel", "trusted_host_rel", "upstream_rel"),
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
        ("upstream-canary.yaml", "ppu-probe-smoke"): (
            "runtime",
            ("source_rel", "trusted_rel"),
        ),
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
    for rel in ("source", "trusted", "wheels", "upstream", "cursor"):
        assert (
            canary_cleanup["env"][f"{rel.upper()}_REL"]
            == f"${{{{ steps.runtime.outputs.{rel}_rel }}}}"
        )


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
    step = find_step(build_jobs["runtime-image"]["steps"], id="recipe_matrix")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    src_dir = fake_ci_checkout(
        tmp_path / "src",
        {
            "ppu_e2e_select.py": "raise SystemExit('candidate selector must never be executed')\n"
        },
    )
    trusted_dir = fake_ci_checkout(tmp_path / "trusted")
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

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(src_dir),
        "TRUSTED_DIR": str(trusted_dir),
    }
    # Default PR path invokes trusted selector with --repo-root and --pr-default.
    run_shell(
        step["run"],
        env={**env, "RUN_ALL_TESTS": "false", "CHANGED_FILES_JSON": ""},
        output=tmp_path / "out-core",
        strict=True,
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

    env["RUNNER_TEMP"] = str(runner_tmp)
    # 1. RUN_ALL_TESTS=true passes --include-all without changed files.
    out_all = tmp_path / "out-all"
    res_all = run_shell(
        step["run"],
        output=out_all,
        strict=True,
        env={
            **env,
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
        },
    )
    assert res_all.returncode == 0, res_all.stderr
    argv_all = json.loads(args_file.read_text())
    assert "--pr-default" not in argv_all
    assert "--include-all" in argv_all
    assert "--changed-files-file" not in argv_all
    assert "allow_empty=false" in out_all.read_text()

    # 1b. RUN_ALL_TESTS=true rejects an empty matrix from the candidate selector.
    res_all_empty = run_shell(
        step["run"],
        output=tmp_path / "out-all-empty",
        strict=True,
        env={
            **env,
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["recipes/models/moonshotai/Kimi-K3.1-Pro.yaml"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
    )
    assert res_all_empty.returncode != 0

    # 2. CHANGED_FILES_JSON (asset-only) passes --changed-files-file and authorizes empty matrix.
    out_changed = tmp_path / "out-changed"
    res_changed = run_shell(
        step["run"],
        output=out_changed,
        strict=True,
        env={
            **env,
            "RUN_ALL_TESTS": "false",
            "CHANGED_FILES_JSON": '["tests/ppu/policy/models/glm-5.3-decode.yaml"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
    )
    assert res_changed.returncode == 0, res_changed.stderr
    argv_changed = json.loads(args_file.read_text())
    assert "--changed-files-file" in argv_changed
    assert mounted_file.read_text() == "tests/ppu/policy/models/glm-5.3-decode.yaml\n"
    assert "allow_empty=true" in out_changed.read_text()
    assert list(runner_tmp.iterdir()) == []

    # 2b. Non-asset PR rejects empty matrix even if candidate selector emits one.
    res_code_empty = run_shell(
        step["run"],
        output=tmp_path / "out-code-empty",
        strict=True,
        env={
            **env,
            "RUN_ALL_TESTS": "false",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
            "MOCK_MATRIX": 'recipe_matrix={"include":[]}\n',
        },
    )
    assert res_code_empty.returncode != 0

    # 3. Legacy or hostile candidate selector in SOURCE_DIR is ignored; trusted selector receives trusted flags.
    legacy_src = fake_ci_checkout(
        tmp_path / "legacy_src",
        {
            "ppu_e2e_select.py": "raise SystemExit('candidate selector must never run')\n"
        },
    )
    res_legacy = run_shell(
        step["run"],
        output=tmp_path / "out-legacy",
        strict=True,
        env={
            **env,
            "SOURCE_DIR": str(legacy_src),
            "RUN_ALL_TESTS": "true",
            "CHANGED_FILES_JSON": '["vllm_sail/platform.py"]',
        },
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
    _assert_cluster_runner_container(ppu_ci["jobs"]["runtime-image"])
    _assert_cluster_runner_container(ppu_ci["jobs"]["gate"])
    assert workflow("_ppu-build.yaml")["jobs"]["build"]["runs-on"] == "sail-cluster"
    for prep_wf in (
        "_ppu-model-tests.yaml",
        "_ppu-recipe-fast-sanity.yaml",
        "_ppu-recipe-model-sanity.yaml",
    ):
        _assert_cluster_runner_container(workflow(prep_wf)["jobs"]["prepare"])
    model_sanity = workflow("_ppu-recipe-model-sanity.yaml")["jobs"]["sanity"]
    assert model_sanity["runs-on"] == "sail-cluster"
    assert model_sanity["container"] == {
        "image": "ghcr.io/actions/actions-runner:latest"
    }
    wheel_ctx = {"inputs.build_run_id": "555", "github.run_id": "901"}
    for leaf_wf, leaf_job_id in (
        ("_ppu-pin-ut.yaml", "pin-unit-tests"),
        ("_ppu-model-tests.yaml", "e2e"),
        ("_ppu-recipe-fast-sanity.yaml", "sanity"),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"),
        ("_ppu-recipe-model-sanity.yaml", "sanity"),
    ):
        download = find_step(
            workflow(leaf_wf)["jobs"][leaf_job_id]["steps"],
            uses="actions/download-artifact@v4",
        )
        assert download["with"]["run-id"] == "${{ inputs.build_run_id }}"
        assert download["with"]["name"] == "ppu-wheels-${{ inputs.build_run_id }}"
        assert expression(download["with"]["run-id"], wheel_ctx) == "555"
        rendered_name = re.sub(
            r"\$\{\{.*?\}\}",
            lambda match: str(expression(match[0], wheel_ctx)),
            download["with"]["name"],
        )
        assert rendered_name == "ppu-wheels-555"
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
            "${{ steps.mounts.outputs.volumes }}",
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

        fast = mode == "recipe-sanity"
        trusted_checkout = find_step(
            steps,
            name="Check out trusted host CI scripts"
            if fast
            else "Check out trusted K8s entrypoint",
        )
        assert trusted_checkout["uses"].startswith("actions/checkout@")
        if not fast:
            assert trusted_checkout["with"]["ref"] == "${{ github.sha }}"
        assert trusted_checkout["with"]["sparse-checkout"] == "scripts/ci"
        assert trusted_checkout["with"]["persist-credentials"] is False

        trusted_verify = find_step(
            steps,
            name="Verify trusted host CI scripts revision"
            if fast
            else "Verify trusted K8s entrypoint revision",
        )
        assert "github.sha" in str(trusted_verify.get("env", {}))
        assert "rev-parse HEAD" in trusted_verify["run"]
        directory = "TRUSTED_HOST_DIR" if fast else "TRUSTED_DIR"
        assert f'-C "${directory}"' in trusted_verify["run"]

        cluster_step = find_step(steps, id=cluster_step_id)
        assert cluster_step["uses"] == EXPECTED_CLUSTER_RUN_USES
        assert cluster_step["id"] == cluster_step_id
        assert (
            cluster_step["env"]["SAIL_K8S_ART_NONCE"]
            == "${{ steps.runtime.outputs.art_nonce }}"
        )
        if mode in {"pin-ut", "model-test", "upstream-reuse"}:
            env = cluster_step["env"]
            assert env["PPU_CI_REQUIRE_PR_ARTIFACT"] == "${{ inputs.pr_mode }}"
            assert env["PPU_CI_SOURCE_SHA"] == EXPECTED_SHA
            assert env["PPU_CI_WHEEL_SOURCE_SHA"] == (
                "${{ inputs.wheel_source_sha || inputs.pr_head_sha || github.sha }}"
            )
            if mode in {"pin-ut", "upstream-reuse"}:
                assert env["SAIL_K8S_UPSTREAM_REL"] == (
                    "${{ steps.runtime.outputs.upstream_rel }}"
                )
            if mode == "upstream-reuse":
                assert not any("TOKEN" in key or "IMAGE" in key for key in env)
        with_cfg = cluster_step["with"]
        assert with_cfg["namespace"] == "ppu-sched"
        if mode == "upstream-reuse":
            assert (
                with_cfg["nproc_per_node"]
                == env["PPU_CI_DEVICE_COUNT"]
                == "${{ matrix.cards_per_node }}"
            )
            assert env["REUSE_SHARD"] == "${{ matrix.id }}"
            for nodes in (1, 2, 4):
                assert int(expression(with_cfg["nnodes"], {"matrix.nodes": nodes})) == (
                    0 if nodes == 1 else nodes
                )
            assert with_cfg["image"] == "${{ needs.plan.outputs.image }}"
            assert "REUSE_PLAN" in with_cfg["command"]
            assert job["strategy"]["fail-fast"] is False
        else:
            assert with_cfg["nnodes"] == 0
            assert with_cfg["image"] == "${{ steps.runtime-image.outputs.image }}"
            assert int(with_cfg["execution_timeout_minutes"]) > 0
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
        timeout = with_cfg["timeout_minutes"]
        if mode == "upstream-reuse":
            timeout = expression(timeout, {"inputs.pr_mode": True})
        assert int(timeout) > 0
        assert "host_network" not in with_cfg
        assert "host_ipc" not in with_cfg
        assert f'scripts/ci/ppu_k8s_pod_entrypoint.sh" {mode}' in with_cfg["command"]

        collect_step = next(
            s
            for s in steps
            if s.get("name") == "Collect and validate K8s pod artifacts"
        )
        assert (
            collect_step.get("if")
            == "always() && steps.runtime.outcome == 'success' && steps.verify-trusted.outcome == 'success'"
        )
        assert "continue-on-error" not in collect_step
        assert (
            collect_step["env"]["ART_NONCE"] == "${{ steps.runtime.outputs.art_nonce }}"
        )
        assert collect_step["env"]["ARTIFACT_MODE"] == mode
        collect_script = collect_step["run"]
        assert (
            collect_step["env"]["TRUSTED_DIR"]
            == "${{ steps.runtime.outputs.trusted_host }}"
        )
        assert (
            collect_script.strip()
            == 'python3 -I "$TRUSTED_DIR/scripts/ci/ppu_k8s_recipe_collect.py"'
        )
        collector = (ROOT / "scripts/ci/ppu_k8s_recipe_collect.py").read_text()
        assert "SAIL_K8S_ARTIFACT_BUNDLE_BEGIN" in collector
        assert "SAIL_K8S_ARTIFACT_BUNDLE_CHUNK" in collector
        assert "O_NOFOLLOW" in collector

        if filename == "_ppu-recipe-fast-sanity.yaml":
            host_checkout = next(
                s for s in steps if s.get("name") == "Check out trusted host CI scripts"
            )
            assert (
                host_checkout["with"]["ref"]
                == "${{ github.event_name == 'pull_request' && format('refs/heads/{0}', github.event.repository.default_branch) || github.sha }}"
            )
            assert host_checkout["with"]["sparse-checkout"] == "scripts/ci"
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
            trusted = publish_step["env"]["TRUSTED_HOST_DIR"]
            for result in ("success", "skipped", "failure"):
                context = {
                    "steps.verify-trusted.outcome": result,
                    "steps.runtime.outputs.trusted_host": "verified",
                }
                assert expression(trusted, context) == (
                    "verified" if result == "success" else ""
                )
            assert "PPU_CI_SOURCE_DIR" not in publish_step["env"]


@pytest.mark.parametrize(
    "name,job_id",
    [
        ("_ppu-pin-ut.yaml", "pin-unit-tests"),
        ("_ppu-model-tests.yaml", "e2e"),
        ("_ppu-recipe-fast-sanity.yaml", "sanity"),
        ("_ppu-upstream-reuse.yaml", "plan"),
        ("_ppu-upstream-reuse.yaml", "upstream-reuse"),
    ],
)
@pytest.mark.parametrize("event", ["pull_request", "workflow_dispatch"])
def test_k8s_host_helpers_use_isolated_trusted_checkout(tmp_path, name, job_id, event):
    job = workflow(name)["jobs"][job_id]
    steps = job["steps"]
    runtime = find_step(steps, id="runtime")
    output = tmp_path / "paths"
    run_shell(
        runtime["run"],
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_RUN_ID": "101",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_WORKSPACE": str(tmp_path),
            "RUNNER_TEMP": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PR_MODE": "true",
            "READY_EPOCH": "",
        },
        output=output,
        strict=True,
        check=True,
    )
    paths = read_github_file(output)
    preview = event == "pull_request"
    host = Path(paths["trusted_host"])
    if preview or name == "_ppu-recipe-fast-sanity.yaml":
        assert host == tmp_path / paths["trusted_host_rel"]
        assert host != Path(paths["source"])
        if name != "_ppu-recipe-fast-sanity.yaml":
            assert host != Path(paths["trusted"])
        checkout = next(
            s
            for s in checkouts(job)
            if s["with"].get("path") == "${{ steps.runtime.outputs.trusted_host_rel }}"
        )
        assert checkout["uses"] == (
            "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683"
        )
        if name != "_ppu-recipe-fast-sanity.yaml":
            assert checkout["if"] == "github.event_name == 'pull_request'"
            assert (
                checkout["with"]["ref"]
                == "refs/heads/${{ github.event.repository.default_branch }}"
            )
    else:
        assert host == Path(paths["trusted"])
        checkout = next(
            s
            for s in checkouts(job)
            if s["with"].get("path") == "${{ steps.runtime.outputs.trusted_rel }}"
        )
        assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout"] == "scripts/ci"
    if job_id == "upstream-reuse":
        return
    image = find_step(steps, id="runtime-image")
    ci = host / "scripts/ci"
    ci.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/ppu_ci_images.py", ci)
    repo = "registry.example:5050/test/image"
    (ci / "ppu_ci_images.json").write_text(
        json.dumps({"schema": 1, "runtime_image": repo + ":v0.34.0"})
    )
    digest = "" if preview else "sha256:" + "b" * 64
    env_file = tmp_path / "env"
    out_file = tmp_path / "out"
    result = run_shell(
        image["run"],
        env={
            **os.environ,
            "TRUSTED_DIR": str(host),
            "PR_IMAGE_DIGEST": digest,
            "GITHUB_ENV": str(env_file),
            "PPU_CI_RUNTIME_IMAGE_TAG": "ignored",
            "PPU_CI_RUNTIME_IMAGE_REPO": "untrusted.example/other",
        },
        output=out_file,
        strict=True,
        check=True,
    )
    expected = repo + (("@" + digest) if digest else ":v0.34.0")
    assert read_github_file(out_file) == {"image": expected}
    assert read_github_file(env_file) == {"PPU_CI_RUNTIME_IMAGE": expected}
    assert not result.stdout and not result.stderr


def test_no_bare_metal_workflow_or_scheduler_remains():
    for path in WORKFLOWS.glob("*.y*ml"):
        text = path.read_text()
        assert "8-ppu-m890p" not in text, path.name
        assert "ppu-scheduler-action" not in text, path.name
    labels = yaml.safe_load((WORKFLOWS.parent / "actionlint.yaml").read_text())[
        "self-hosted-runner"
    ]["labels"]
    assert "sail-cluster" in labels
    assert "8-ppu-m890p" not in labels


@pytest.mark.parametrize(
    "wf_file,job_id,collect_by,valid_files,missing_req_files",
    [
        (
            "_ppu-upstream-reuse.yaml",
            "upstream-reuse",
            {"name": "Collect and validate K8s pod artifacts"},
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
            {"id": "collect"},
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
            {"name": "Collect and validate K8s pod artifacts"},
            {
                "serve.log": b"E2E SMOKE PASS\n",
            },
            {},
        ),
        (
            "_ppu-recipe-fast-sanity.yaml",
            "sanity",
            {"id": "collect"},
            {"results/summary.json": b"{}", "provenance.json": b"{}"},
            {"provenance.json": b"{}"},
        ),
        (
            "_ppu-recipe-model-sanity.yaml",
            "sanity",
            {"id": "collect"},
            {
                "results/summary.json": b"{}",
                "provenance.json": b"{}",
                "runtime-fingerprint.json": b"{}",
                "results/gsm8k.pending-review.json": b"{}",
            },
            {"results/summary.json": b"{}", "provenance.json": b"{}"},
        ),
        (
            "upstream-canary.yaml",
            "ppu-probe-smoke",
            {"id": "collect"},
            {"results/summary.json": b"{}\n", "provenance.json": b"{}\n"},
            {"results/summary.json": b"{}\n"},
        ),
        (
            "upstream-canary.yaml",
            "ppu-probe-smoke",
            {"id": "collect-bisect"},
            {
                "bisect-result.json": (
                    b"{\n"
                    b'  "bisect_status": "converged",\n'
                    b'  "first_failing_sha": "",\n'
                    b'  "history": [],\n'
                    b'  "is_public_plugin_interface": false,\n'
                    b'  "last_good_sha": "",\n'
                    b'  "probe_steps_on_range": 0,\n'
                    b'  "stage": "ppu_probe_smoke",\n'
                    b'  "steps_executed": 0,\n'
                    b'  "target_signature": "unspecified"\n'
                    b"}\n"
                )
            },
            {},
        ),
    ],
)
def test_k8s_artifact_collectors_fail_closed_on_corrupt_symlink_and_missing_outputs(
    tmp_path, wf_file, job_id, collect_by, valid_files, missing_req_files
):
    job = workflow(wf_file)["jobs"][job_id]
    collect = find_step(job["steps"], **collect_by)
    bisect = collect_by.get("id") == "collect-bisect"
    nonce = "fedcba9876543210fedcba9876543210"

    def _encode_tar(
        files: dict[str, bytes], *, symlink_member: str | None = None
    ) -> tuple[bytes, list[str]]:
        return encode_artifact_bundle(files, nonce, symlink_member=symlink_member)

    def _run_case(case_name: str, monitor_lines: list[str], outcome: str = "success"):
        case_dir = tmp_path / case_name
        art_dir = case_dir / "artifacts"
        log_dir = case_dir / "logs"
        write_monitor_log(log_dir, monitor_lines)
        res = run_shell(
            collect["run"],
            strict=True,
            env={
                **os.environ,
                "TRUSTED_DIR": str(ROOT),
                "ARTIFACT_MODE": collect["env"]["ARTIFACT_MODE"],
                "TIER": "model_sanity"
                if wf_file == "_ppu-recipe-model-sanity.yaml"
                else "fast_sanity",
                "OCCUPIED_HOURS": "1.75",
                "ART_NONCE": nonce,
                "LOG_DIR": str(log_dir),
                "JOB_NAME": "job-1",
                "PPU_CI_ARTIFACT_DIR": str(art_dir),
                "WORKER_OUTCOME": outcome,
            },
        )
        return res, art_dir

    # 1. Valid bundle restores 0600 regular files.
    raw, valid_lines = _encode_tar(valid_files)
    res_ok, art_ok = _run_case("valid", ["[worker-0] hello", *valid_lines])
    assert res_ok.returncode == 0, res_ok.stderr
    for rel_name, content in valid_files.items():
        p = art_ok / rel_name
        assert p.is_file() and not p.is_symlink()
        assert p.read_bytes() == content
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    expected = set(valid_files)
    if wf_file == "_ppu-upstream-reuse.yaml":
        expected.add("reuse/cluster-hours.txt")
        assert (art_ok / "reuse/cluster-hours.txt").read_bytes() == b"1.75"
    elif wf_file == "_ppu-model-tests.yaml":
        expected.add("runtime.log")
    elif not bisect and wf_file != "_ppu-pin-ut.yaml":
        expected.update({"launcher.log", "runtime.log"})
    assert {
        p.relative_to(art_ok).as_posix() for p in art_ok.rglob("*") if p.is_file()
    } == expected
    if "runtime.log" in expected:
        assert (art_ok / "runtime.log").read_bytes() == b"hello\n"

    # 2. Missing bundle fails closed on success, allowed on worker failure.
    res_missing, art_missing = _run_case("missing_ok", ["[worker-0] hello"], "success")
    assert res_missing.returncode != 0
    assert list(art_missing.iterdir()) == []

    res_fail_worker, _ = _run_case("missing_fail", ["[worker-0] boom"], "failure")
    assert (res_fail_worker.returncode == 0) == (not bisect)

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
        "wrong_sha": [
            valid_lines[0].replace(hashlib.sha256(raw).hexdigest(), "0" * 64),
            *valid_lines[1:],
        ],
        "unexpected_member": _encode_tar({**valid_files, "private.json": b"{}"})[1],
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

    archive_base = retention_root / "vllm" / "logs" / "vllm-sail"
    destination = archive_base / "101-2" / "pin_ut" / "main-verified"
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
            "TRUSTED_DIR": str(ROOT),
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
    (fake_repo / "recipes/models").mkdir(parents=True)
    pol = fake_repo / "tests/ppu/policy/models/demo.yaml"
    pol.write_text(
        "schema_version: ppu-test-policy/v1\n"
        "model_id: Qwen/Qwen3-0.6B\n"
        "hardware: zhenwu_m890\n"
        "recipe: recipes/models/escape.yaml\n"
        "tiers:\n  fast_sanity:\n    pr_default: true\n",
        encoding="utf-8",
    )
    (fake_repo / "recipes/models/escape.yaml").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink not allowed"):
        select.build_recipe_matrix(
            "", tier="fast_sanity", pr_default=True, repo_root=fake_repo
        )

    (fake_repo / "recipes/models/escape.yaml").unlink()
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
            "TRUSTED_HOST_DIR": str(ROOT),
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


@pytest.mark.parametrize(
    "status",
    [
        None,
        {"containerStatuses": None},
        {"containerStatuses": [{"name": "worker", "imageID": 42}]},
    ],
)
def test_recipe_collector_preserves_artifacts_with_malformed_pod_status(
    tmp_path, status
):
    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    collect = find_step(steps, id="collect")
    logs, artifacts = tmp_path / "logs", tmp_path / "artifacts"
    nonce = "a" * 32
    files = {"results/summary.json": b"{}\n", "provenance.json": b"{}\n"}
    write_monitor_log(logs, encode_artifact_bundle(files, nonce)[1])
    (logs / "job-1/pod-status.json").write_text(json.dumps({"status": status}))
    run_shell(
        collect["run"],
        env={
            **os.environ,
            "TRUSTED_DIR": str(ROOT),
            "ARTIFACT_MODE": collect["env"]["ARTIFACT_MODE"],
            "TIER": collect["env"]["TIER"],
            "ART_NONCE": nonce,
            "LOG_DIR": str(logs),
            "JOB_NAME": "job-1",
            "PPU_CI_ARTIFACT_DIR": str(artifacts),
            "WORKER_OUTCOME": "success",
        },
        strict=True,
        check=True,
    )
    for name, content in files.items():
        assert (artifacts / name).read_bytes() == content
    assert not list(artifacts.glob("runtime-image-*.txt"))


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


@pytest.mark.parametrize("pr_candidate", ["true", "false"])
def test_nightly_recipe_runtime_step_masks_all_private_directories(
    tmp_path, pr_candidate
):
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
            "PR_CANDIDATE": pr_candidate,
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

    assert runtime["env"]["PR_CANDIDATE"] == "${{ inputs.selected_matrix != '' }}"
    if pr_candidate == "true":
        probe_logs = Path(outputs["mount_log_dir"])
        recipe_logs = Path(outputs["log_dir"])
        assert probe_logs != recipe_logs and probe_logs.parent == recipe_logs.parent
        assert probe_logs.is_dir() and probe_logs.stat().st_mode & 0o777 == 0o700
        assert str(probe_logs) in masked
    else:
        assert "mount_log_dir" not in outputs

    # The blocking file makes mkdir exit under bash -e. The mask must already
    # have been emitted before that failure, regardless of mkdir's diagnostic.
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
            "PR_CANDIDATE": pr_candidate,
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


def test_canary_collect_bisect_rejects_non_json_and_sensitive_fields(
    tmp_path: Path,
) -> None:
    """collect-bisect must reconstruct clean public JSON and reject non-JSON or sensitive leaks."""
    import base64
    import hashlib
    import io
    import json
    import subprocess
    import tarfile

    canary = yaml.safe_load((WORKFLOWS / "upstream-canary.yaml").read_text())
    steps = {s.get("id"): s for s in canary["jobs"]["ppu-probe-smoke"]["steps"]}
    collect = steps["collect-bisect"]
    nonce = "fedcba9876543210fedcba9876543210"

    def _run_bisect_collect(
        case_name: str, payload: bytes
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo(name="bisect-result.json")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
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
        case_dir = tmp_path / case_name
        art_dir = case_dir / "artifacts"
        log_dir = case_dir / "logs"
        (log_dir / "job-1").mkdir(parents=True)
        (log_dir / "job-1" / "monitor.log").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", collect["run"]],
            env={
                **os.environ,
                "TRUSTED_DIR": str(ROOT),
                "PPU_CI_SOURCE_DIR": str(tmp_path / "untrusted"),
                "ARTIFACT_MODE": "ppu-probe-bisect",
                "ART_NONCE": nonce,
                "LOG_DIR": str(log_dir),
                "JOB_NAME": "job-1",
                "PPU_CI_ARTIFACT_DIR": str(art_dir),
                "WORKER_OUTCOME": "success",
            },
            capture_output=True,
            text=True,
        )
        return res, art_dir

    valid_payload = json.dumps(
        {
            "bisect_status": "converged",
            "first_failing_sha": "a" * 40,
            "last_good_sha": "b" * 40,
            "steps_executed": 1,
            "probe_steps_on_range": 1,
            "stage": "ppu_probe_smoke",
            "target_signature": "Qwen/Qwen3.8-27B",
            "is_public_plugin_interface": False,
            "history": [
                {
                    "sha": "b" * 40,
                    "role": "baseline_control",
                    "status": "pass",
                    "stage": "ppu_probe_smoke",
                }
            ],
        }
    ).encode("utf-8")
    res_ok, art_ok = _run_bisect_collect("valid", valid_payload)
    assert res_ok.returncode == 0, res_ok.stderr
    assert (
        json.loads((art_ok / "bisect-result.json").read_text())["bisect_status"]
        == "converged"
    )

    baseline = {
        "bisect_status": "baseline_control_failed",
        "first_failing_sha": "",
        "last_good_sha": "",
        "steps_executed": 1,
        "probe_steps_on_range": 0,
        "stage": "wheel_build",
        "target_signature": "VLLM_TARGET_DEVICE=empty",
        "is_public_plugin_interface": True,
        "history": [
            {
                "sha": "b" * 40,
                "role": "baseline_control",
                "status": "fail",
                "stage": "wheel_build",
            }
        ],
    }
    res_baseline, art_baseline = _run_bisect_collect(
        "baseline_control_failed", json.dumps(baseline).encode("utf-8")
    )
    assert res_baseline.returncode == 0, res_baseline.stderr
    collected = json.loads((art_baseline / "bisect-result.json").read_text())
    assert collected["target_signature"] == "VLLM_TARGET_DEVICE=empty"
    assert collected["bisect_status"] == "baseline_control_failed"

    # Counterexample 1: non-JSON bytes
    res_non_json, art_non_json = _run_bisect_collect("non_json", b"not-json-{")
    assert res_non_json.returncode != 0
    assert not (art_non_json / "bisect-result.json").exists()

    # Counterexample 2: unexpected diagnostic field with private NAS path
    leaked_obj = json.loads(valid_payload)
    marker = "secret_key_marker_xyz_98765"
    leaked_obj[marker] = "/nas_aisw/datasets/secret/model"
    res_leak, art_leak = _run_bisect_collect(
        "diagnostic_leak", json.dumps(leaked_obj).encode("utf-8")
    )
    assert res_leak.returncode != 0
    assert not (art_leak / "bisect-result.json").exists()
    assert (
        "Unexpected top-level key(s) in bisect-result.json (count=1)" in res_leak.stderr
    )
    assert marker not in res_leak.stdout
    assert marker not in res_leak.stderr

    for case, signature in (
        ("absolute", "/model"),
        ("traversal", "a/../model"),
        ("private_ip", "192.168.0.1"),
    ):
        res, art = _run_bisect_collect(
            case, json.dumps({**baseline, "target_signature": signature}).encode()
        )
        assert res.returncode != 0
        assert not (art / "bisect-result.json").exists()
        assert signature not in res.stdout and signature not in res.stderr


def test_reuse_cluster_dispatch_only_records_the_submission_time(tmp_path):
    job = workflow("_ppu-upstream-reuse.yaml")["jobs"]["upstream-reuse"]
    step = find_step(job["steps"], id="dispatch")
    output = tmp_path / "time"
    run_shell(
        "date() { echo 3700; }\n" + step["run"],
        output=output,
        strict=True,
        check=True,
    )
    assert read_github_file(output) == {"epoch": "3700"}
    cluster = find_step(job["steps"], id="cluster")
    assert (
        cluster["env"]["REUSE_DISPATCH_EPOCH"] == "${{ steps.dispatch.outputs.epoch }}"
    )


@pytest.mark.parametrize("pr_mode", [True, False])
def test_reuse_queue_and_setup_have_separate_timeouts(tmp_path, pr_mode):
    jobs = workflow("_ppu-upstream-reuse.yaml")["jobs"]
    cpu = find_step(
        jobs["cpu"]["steps"], name="Run CPU shards with no visible accelerators"
    )
    ppu = jobs["upstream-reuse"]
    cluster = find_step(ppu["steps"], id="cluster")
    summary = find_step(
        jobs["summarize"]["steps"], name="Validate results against the original plan"
    )
    ctx = {"inputs.pr_mode": pr_mode}
    budget = "1800" if pr_mode else "0"
    for step in (cpu, cluster):
        assert "REUSE_DEADLINE" not in step["env"]
        assert expression(step["env"]["REUSE_TEST_BUDGET"], ctx) == budget
    assert expression(summary["env"]["BUDGET"], ctx) == budget

    # cluster-run separates scheduling from execution only with an explicit
    # execution timeout. Nightly retains its combined, longer limit.
    queue = expression(cluster["with"]["timeout_minutes"], ctx)
    execution = expression(cluster["with"]["execution_timeout_minutes"], ctx)
    assert (queue, execution) == ((60, "45") if pr_mode else (100, ""))
    assert queue + int(execution or 0) < ppu["timeout-minutes"] == 120
    assert expression(jobs["cpu"]["timeout-minutes"], ctx) == (45 if pr_mode else 90)

    fake_ci_checkout(tmp_path, {"ppu_upstream_reuse.sh": 'echo "$REUSE_TEST_BUDGET"\n'})
    result = run_shell(
        cpu["run"],
        env={
            "PATH": os.environ["PATH"],
            "SOURCE": str(tmp_path),
            "REUSE_TEST_BUDGET": budget,
        },
        strict=True,
        check=True,
    )
    assert result.stdout.strip() == budget


def test_reuse_cpu_activates_the_runtime_without_a_login_shell(tmp_path):
    text = (ROOT / "scripts/ci/ppu_upstream_reuse.sh").read_text()
    block = (
        text[text.index('if [[ "${REUSE_CARDS}" == 0') :].split("\nfi", 1)[0] + "\nfi"
    )
    venv = tmp_path / ".venv"
    block = block.replace("/opt/vllm/.venv", str(venv))
    env = dict(os.environ, REUSE_CARDS="0", REUSE_RESULTS_DIR=str(tmp_path / "results"))
    assert run_shell(block, env=env, strict=True).returncode != 0
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(sys.executable)
    check = (
        block
        + '\ncommand -v python\nprintf "%s:%s" "$VLLM_TARGET_DEVICE" "$VLLM_PLUGINS"'
    )
    result = run_shell(check, env=env, strict=True, check=True)
    assert result.stdout.splitlines() == [str(venv / "bin/python"), "cpu:"]


@pytest.mark.parametrize(
    "settings,deadline,budget",
    [
        ({"REUSE_TEST_BUDGET": "1800"}, "0", "1800"),
        ({"REUSE_TEST_BUDGET": "0"}, "0", "0"),
        # A formal run still invokes the new launcher from the old workflow.
        ({"REUSE_DEADLINE": "7300"}, "7300", "0"),
        ({}, "0", "0"),
    ],
)
def test_reuse_launcher_forwards_execution_budget_and_legacy_deadline(
    tmp_path, settings, deadline, budget
):
    script = (ROOT / "scripts/ci/ppu_upstream_reuse.sh").read_text()
    # Capture the real executor invocation after the wheel and device checks.
    result = run_shell(
        'python() { printf "%s\\n" "$@"; }\n' + script[script.index("executor=") :],
        env={
            "PATH": os.environ["PATH"],
            "ROOT_DIR": str(ROOT),
            "VLLM_SOURCE_ROOT": str(tmp_path),
            "REUSE_RESULTS_DIR": str(tmp_path),
            "REUSE_PLAN": "plan.json",
            "REUSE_SHARD": "ppu-2",
            **settings,
        },
        strict=True,
        check=True,
    )
    args = result.stdout.splitlines()
    assert args[args.index("--deadline") + 1] == deadline
    assert args[args.index("--budget") + 1] == budget
