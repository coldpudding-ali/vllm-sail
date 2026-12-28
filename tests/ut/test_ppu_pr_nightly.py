# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for selection and trusted PR Nightly workflow routing."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci.ppu_ci_command import Rejected
from scripts.ci.ppu_ci_command import main as ci_main
from scripts.ci.ppu_e2e_select import build_recipe_matrix
from scripts.ci.ppu_pr_nightly import NightlyController, recipe_lanes, resolve_cases

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("case", ["glm-5.3", "deepseek-v4-flash"])
def test_resolves_a_built_in_nightly_recipe(case):
    assert resolve_cases(ROOT, case, True) == (
        [case],
        build_recipe_matrix(case, "model_sanity"),
    )


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "case_spec", ["deepseek-v4-int8-dp-ep", "glm-5.3,deepseek-v4-int8-dp-ep"]
)
def test_retired_legacy_case_never_reaches_build(case_spec, enabled):
    with pytest.raises(Rejected, match="Unknown Nightly Recipe policy|disabled"):
        resolve_cases(ROOT, case_spec, enabled)


def test_resolves_multiple_recipe_cases_in_request_order():
    recipe_cases, recipe_matrix = resolve_cases(
        ROOT, "glm-5.3, deepseek-v4-flash", True
    )
    assert recipe_cases == ["glm-5.3", "deepseek-v4-flash"]
    assert recipe_matrix == build_recipe_matrix(
        "glm-5.3,deepseek-v4-flash", "model_sanity"
    )


def test_all_selects_only_m890_even_when_810e_policies_are_available():
    recipe_cases, recipe_matrix = resolve_cases(ROOT, "all", True)
    expected_recipe = build_recipe_matrix("", "model_sanity", hardware="zhenwu_m890")
    assert recipe_matrix == expected_recipe
    assert recipe_cases == [row["key"] for row in expected_recipe["include"]]
    assert {row["hardware"] for row in recipe_matrix["include"]} == {"zhenwu_m890"}


def test_resolves_all_cases_rejected_when_recipes_disabled():
    with pytest.raises(Rejected, match="disabled"):
        resolve_cases(ROOT, "all", False)


@pytest.mark.parametrize(
    "case,enabled,error",
    [
        ("glm-5.3", False, "disabled"),
        ("qwen3.8-27b", True, "selection failed"),
        ("unknown-case", True, "Unknown"),
        ("glm-5.3,unknown-case", True, "Unknown"),
        ("all,glm-5.3", True, "Cannot combine"),
        ("glm-5.3,glm-5.3", True, "Duplicate"),
        ("glm-5.3,", True, "Use `/ci run nightly"),
    ],
)
def test_invalid_or_disabled_case_never_reaches_build(case, enabled, error):
    with pytest.raises(Rejected, match=error):
        resolve_cases(ROOT, case, enabled)


def test_trusted_selector_accepts_only_retired_metadata_on_older_candidates(tmp_path):
    policy = Path("tests/ppu/policy/models/glm-5.3.yaml")
    doc = yaml.safe_load((ROOT / policy).read_text())
    for path in (doc["recipe"], "tests/ppu/policy/datasets/gsm8k.yaml"):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, target)
    path = tmp_path / policy
    path.parent.mkdir(parents=True)
    doc["replaces_legacy_cases"] = ["glm-5.3-mxfp4-tp4"]
    path.write_text(yaml.safe_dump(doc))

    expected = resolve_cases(ROOT, "glm-5.3", True)
    assert resolve_cases(tmp_path, "glm-5.3", True) == expected
    assert resolve_cases(tmp_path, "all", True) == expected
    assert yaml.safe_load(path.read_text()) == doc

    doc["unknown_policy_key"] = True
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(Rejected, match="Recipe policy selection failed"):
        resolve_cases(tmp_path, "glm-5.3", True)


def test_trusted_selector_reads_new_policies_without_executing_candidate_code(tmp_path):
    selector_dir = tmp_path / "scripts/ci"
    selector_dir.mkdir(parents=True)
    for filename in ("ppu_e2e_select.py", "ppu_recipe.py"):
        (selector_dir / filename).write_text('raise SystemExit("untrusted code")\n')
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    shutil.copytree(ROOT / "recipes", tmp_path / "recipes")
    policy_dir = tmp_path / "tests/ppu/policy/models"
    shutil.copy(policy_dir / "glm-5.3.yaml", policy_dir / "new-pr-policy.yaml")
    recipe_cases, matrix = resolve_cases(tmp_path, "new-pr-policy", True)
    assert recipe_cases == ["new-pr-policy"]
    assert [row["key"] for row in matrix["include"]] == ["new-pr-policy"]
    assert not (selector_dir / "ppu_e2e_models.json").exists()
    with pytest.raises(Rejected, match="Unknown"):
        resolve_cases(tmp_path, "new-pr-case", True)
    shutil.copy(policy_dir / "glm-5.3.yaml", policy_dir / "new-pr-case.yaml")
    recipe_cases, matrix = resolve_cases(tmp_path, "new-pr-policy,new-pr-case", True)
    assert recipe_cases == ["new-pr-policy", "new-pr-case"]
    assert [row["key"] for row in matrix["include"]] == recipe_cases
    assert "new-pr-policy" in resolve_cases(tmp_path, "all", True)[0]
    shutil.copy(policy_dir / "qwen3.8-27b-810e.yaml", policy_dir / "new-board.yaml")
    _, matrix = resolve_cases(tmp_path, "new-board", True)
    assert recipe_lanes(matrix)["include"][0]["hardware"] == "zhenwu_810e"
    assert "new-board" not in resolve_cases(tmp_path, "all", True)[0]


@pytest.mark.parametrize(
    "selected",
    [
        [],
        [{"key": "glm-5.3"}],
        [{"key": "deepseek-v4-flash"}, {"key": "glm-5.3"}],
        [{"key": "glm-5.3"}, {"key": "glm-5.3"}],
        [{"key": "glm-5.3"}, {"key": "deepseek-v4-flash"}, {"key": "extra"}],
        [{"key": "glm-5.3"}, None],
    ],
)
def test_explicit_selection_requires_exact_candidate_matrix(monkeypatch, selected):
    monkeypatch.setattr(
        "scripts.ci.ppu_pr_nightly._run_trusted_recipe_select",
        lambda source, models: selected,
    )
    with pytest.raises(Rejected, match="Expected exact Recipe model sanity cases"):
        resolve_cases(ROOT, "glm-5.3,deepseek-v4-flash", True)


@pytest.mark.parametrize(
    "selected,error",
    [
        ([], "No Recipe"),
        ([None], "Malformed"),
        ([{}], "Invalid"),
        ([{"key": "../escape"}], "Invalid"),
        ([{"key": "missing-policy"}], "Invalid"),
        ([{"key": "glm-5.3", "hardware": "zhenwu_m890"}] * 2, "Invalid"),
        ([{"key": "qwen3.8-27b-810e", "hardware": "zhenwu_810e"}], "M890"),
    ],
)
def test_all_selection_rejects_invalid_candidate_matrix(monkeypatch, selected, error):
    monkeypatch.setattr(
        "scripts.ci.ppu_pr_nightly._run_trusted_recipe_select",
        lambda source, models: selected,
    )
    with pytest.raises(Rejected, match=error):
        resolve_cases(ROOT, "all", True)


@pytest.mark.parametrize("case_spec", ["glm-5.3", "all"])
@pytest.mark.parametrize(
    "output,exit_code", [("not-json", 0), ("{}", 0), ('{"include": []}', 1)]
)
def test_trusted_selector_failure_has_no_legacy_fallback(
    monkeypatch, tmp_path, case_spec, output, exit_code
):
    def run(args, **kwargs):
        assert args[1:4] == ["-I", "-B", str(ROOT / "scripts/ci/ppu_e2e_select.py")]
        assert args[args.index("--repo-root") + 1] == str(tmp_path)
        return subprocess.CompletedProcess(args, exit_code, stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    policy = tmp_path / "tests/ppu/policy/models/glm-5.3.yaml"
    policy.parent.mkdir(parents=True)
    policy.write_text("{}\n")
    with pytest.raises(Rejected, match="Recipe policy selection failed"):
        resolve_cases(tmp_path, case_spec, True)


@pytest.mark.parametrize(
    "spec,boards",
    [
        ("all", ["zhenwu_m890"]),
        ("glm-5.3", ["zhenwu_m890"]),
        ("qwen3.8-27b-810e", ["zhenwu_810e"]),
        (
            "qwen3.8-27b-810e,glm-5.3,deepseek-v4-flash-810e",
            ["zhenwu_m890", "zhenwu_810e"],
        ),
    ],
)
def test_select_cli_groups_exact_matrices_and_keeps_report_order(spec, boards):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.ci.ppu_pr_nightly",
            "select",
            str(ROOT),
            spec,
            "true",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in result.stdout.splitlines())
    assert set(outputs) == {"recipe_models", "recipe_lanes"}
    lanes = json.loads(outputs["recipe_lanes"])["include"]
    assert [lane["hardware"] for lane in lanes] == boards
    expected = build_recipe_matrix(
        "" if spec == "all" else spec,
        "model_sanity",
        hardware="zhenwu_m890" if spec == "all" else None,
    )["include"]
    assert outputs["recipe_models"].split(",") == [row["key"] for row in expected]
    for lane in lanes:
        rows = [row for row in expected if row["hardware"] == lane["hardware"]]
        assert lane["models"].split(",") == [row["key"] for row in rows]
        assert json.loads(lane["selected_matrix"]) == {"include": rows}


def test_pr_nightly_rejects_unsupported_hardware():
    with pytest.raises(Rejected, match="Unsupported Nightly hardware"):
        recipe_lanes({"include": [{"key": "new-model", "hardware": "unknown"}]})


@pytest.mark.parametrize(
    "scope",
    [
        "single",
        "multiple",
        "extra",
        "wrong_order",
        "duplicate",
        "scheduled",
        "810e",
        "wrong_board",
    ],
)
def test_device_matrix_uses_the_exact_selected_cases(tmp_path, scope):
    two_models = "glm-5.3,deepseek-v4-flash"
    two_cases = build_recipe_matrix(two_models, "model_sanity")
    _, single_case = resolve_cases(ROOT, "glm-5.3", True)
    swapped = build_recipe_matrix("deepseek-v4-flash,glm-5.3", "model_sanity")
    board_case = "deepseek-v4-flash-810e"
    board_matrix = build_recipe_matrix(
        board_case, "model_sanity", hardware="zhenwu_810e"
    )
    values = {
        "810e": (board_case, json.dumps(board_matrix), board_matrix),
        "wrong_board": (board_case, json.dumps(board_matrix), None),
        "single": ("glm-5.3", json.dumps(single_case), single_case),
        "multiple": (two_models, json.dumps(two_cases), two_cases),
        "extra": ("glm-5.3", json.dumps(two_cases), None),
        "wrong_order": (two_models, json.dumps(swapped), None),
        "duplicate": ("glm-5.3,glm-5.3", json.dumps(single_case), None),
        "scheduled": ("", "", two_cases),
    }
    requested_models, selected_matrix, expected = values[scope]
    output = tmp_path / "github-output"
    selector = tmp_path / "scripts/ci/ppu_e2e_select.py"
    selector.parent.mkdir(parents=True)
    selector.write_text(f"print({('recipe_matrix=' + json.dumps(two_cases))!r})\n")
    recipe = yaml.safe_load(
        (ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml").read_text()
    )
    step = next(
        step
        for step in recipe["jobs"]["prepare"]["steps"]
        if step.get("id") == "select"
    )
    env = {
        **os.environ,
        "MODELS": requested_models,
        "HARDWARE": "zhenwu_810e" if scope == "810e" else "zhenwu_m890",
        "TIER": "model_sanity",
        "PR_MODE": "false",
        "GITHUB_RUN_ID": "10",
        "BUILD_RUN_ID": "10",
        "GITHUB_OUTPUT": str(output),
        "SELECTED_MATRIX": selected_matrix,
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    if expected is None:
        assert result.returncode != 0
        assert output.read_text() == ""
        return
    assert result.returncode == 0, result.stderr
    line = output.read_text().splitlines()[0]
    assert json.loads(line.removeprefix("recipe_matrix=")) == expected


def test_pr_nightly_workflow_pins_same_head_recipe_only_and_keeps_ci_status_separate():
    workflows = ROOT / ".github/workflows"
    workflow = yaml.safe_load((workflows / "ppu-pr-nightly.yaml").read_text())
    assert set(workflow[True]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {}
    assert workflow["concurrency"]["queue"] == "max"
    jobs = workflow["jobs"]
    assert set(jobs) == {"validate", "select", "build", "recipe", "report"}
    assert jobs["validate"]["steps"][0]["with"]["ref"] == "${{ github.sha }}"
    assert "default_branch" in jobs["validate"]["if"]
    validate_step = next(step for step in jobs["validate"]["steps"] if "run" in step)
    assert validate_step["env"]["INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    assert (
        validate_step["env"]["DEFAULT_BRANCH"]
        == "${{ github.event.repository.default_branch }}"
    )
    assert jobs["select"]["needs"] == "validate"
    assert jobs["select"]["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
    }
    assert jobs["select"]["outputs"] == {
        "image_digest": "${{ steps.image.outputs.image_digest }}",
        "image_outcome": "${{ steps.image.outcome }}",
        "recipe_models": "${{ steps.select.outputs.recipe_models }}",
        "recipe_lanes": "${{ steps.select.outputs.recipe_lanes }}",
    }
    assert jobs["select"]["steps"][2]["with"] == {
        "ref": "${{ inputs.head_sha }}",
        "path": "candidate",
        "persist-credentials": False,
    }
    assert jobs["build"]["needs"] == "select"
    assert jobs["build"]["with"]["pr_head_sha"] == "${{ inputs.head_sha }}"
    assert jobs["recipe"]["needs"] == ["select", "build"]
    assert "!cancelled()" in jobs["recipe"]["if"]
    assert "needs.select.result == 'success'" in jobs["recipe"]["if"]
    assert "needs.build.result == 'success'" in jobs["recipe"]["if"]
    assert "needs.select.outputs.recipe_models != ''" in jobs["recipe"]["if"]
    assert "needs.select.outputs.recipe_lanes != ''" in jobs["recipe"]["if"]
    assert jobs["recipe"]["uses"] == "./.github/workflows/_ppu-recipe-model-sanity.yaml"
    assert jobs["recipe"]["strategy"] == {
        "fail-fast": False,
        "matrix": "${{ fromJSON(needs.select.outputs.recipe_lanes) }}",
    }
    assert jobs["recipe"]["with"] == {
        "pr_mode": False,
        "image_digest": "${{ needs.select.outputs.image_digest }}",
        "pr_head_sha": "${{ inputs.head_sha }}",
        "wheel_source_sha": "${{ inputs.head_sha }}",
        "build_run_id": "${{ github.run_id }}",
        "hardware": "${{ matrix.hardware }}",
        "models": "${{ matrix.models }}",
        "selected_matrix": "${{ matrix.selected_matrix }}",
    }
    assert jobs["report"]["needs"] == ["validate", "select", "build", "recipe"]
    assert "needs.validate.result == 'success'" in jobs["report"]["if"]
    assert jobs["report"]["steps"][0]["with"]["ref"] == "${{ github.sha }}"
    report_step = next(step for step in jobs["report"]["steps"] if "run" in step)
    assert report_step["env"]["INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    assert (
        report_step["env"]["DEFAULT_BRANCH"]
        == "${{ github.event.repository.default_branch }}"
    )
    downloads = [
        step
        for step in jobs["report"]["steps"]
        if step.get("uses") == "actions/download-artifact@v4"
    ]
    assert {step["with"]["pattern"] for step in downloads} == {
        "ppu-recipe-model_sanity-*-${{ github.run_id }}-*",
    }
    assert len(downloads) == 1
    assert downloads[0]["with"]["path"] == "${{ runner.temp }}/nightly-case-summaries"
    assert downloads[0]["if"] == (
        "needs.select.outputs.recipe_models != '' && needs.build.result == 'success'"
    )
    assert jobs["recipe"]["permissions"] == {"contents": "read", "actions": "read"}
    assert jobs["report"]["permissions"] == {
        "contents": "read",
        "actions": "read",
        "issues": "write",
        "pull-requests": "write",
    }
    for job in jobs.values():
        for step in job.get("steps", []):
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
    assert all("statuses" not in job.get("permissions", {}) for job in jobs.values())
    assert all("secrets" not in job for job in jobs.values())

    command = yaml.safe_load((workflows / "run-ci-command.yml").read_text())
    assert any(
        step.get("run") == "python3 -m scripts.ci.ppu_pr_nightly command"
        for step in command["jobs"]["command"]["steps"]
    )


def test_pr_nightly_resolves_nas_mounts_before_staging_candidate_code():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml").read_text()
    )
    steps = workflow["jobs"]["sanity"]["steps"]
    by_id = {step.get("id"): step for step in steps}
    verify, image, probe, mounts, recipe = (
        by_id[key]
        for key in (
            "verify-trusted",
            "runtime-image",
            "mount-probe",
            "mounts",
            "recipe",
        )
    )
    source = next(step for step in steps if step["name"] == "Check out vLLM SAIL")
    assert steps.index(verify) < steps.index(image) < steps.index(probe)
    assert steps.index(probe) < steps.index(mounts) < steps.index(source)
    assert probe["if"] == "inputs.selected_matrix != ''"
    assert probe["with"]["default_nas_mounts"] == "none"
    assert probe["with"]["host_volumes"] == "/nas_aisw/datasets:/nas_aisw/datasets:ro"
    assert probe["with"]["log_dir"] == mounts["env"]["MOUNT_LOG_DIR"]
    assert probe["with"]["log_dir"] == "${{ steps.runtime.outputs.mount_log_dir }}"
    assert recipe["with"]["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
    for step_id in ("collect", "retain"):
        assert by_id[step_id]["env"]["LOG_DIR"] == recipe["with"]["log_dir"]
    assert recipe["with"]["default_nas_mounts"] == "none"
    assert recipe["with"]["host_volumes"] == "${{ steps.mounts.outputs.volumes }}"
    assert probe["with"]["image"] == recipe["with"]["image"]


def test_recipe_sanity_isolates_actions_env_and_sanitizes_diagnostics(tmp_path):
    recipe = yaml.safe_load(
        (ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml").read_text()
    )
    steps = recipe["jobs"]["sanity"]["steps"]
    checkouts = [
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert len(checkouts) == 2
    assert checkouts[0]["with"]["ref"] == "${{ github.sha }}"
    assert checkouts[0]["with"]["sparse-checkout"] == "scripts/ci"
    assert checkouts[0]["with"]["persist-credentials"] is False

    runtime_step = next(step for step in steps if step.get("id") == "recipe")
    retain_step = next(step for step in steps if step.get("id") == "retain")
    publish_step = next(step for step in steps if step.get("id") == "publish")
    for step in (retain_step, publish_step):
        assert step["env"]["TRUSTED_CI_DIR"] == "${{ steps.runtime.outputs.trusted }}"
    assert (
        runtime_step["env"]["SAIL_K8S_TRUSTED_REL"]
        == "${{ steps.runtime.outputs.trusted_rel }}"
    )
    assert (
        runtime_step["with"]["command"]
        == 'bash "${SOURCE_DIR}/${SAIL_K8S_TRUSTED_REL}/scripts/ci/ppu_k8s_pod_entrypoint.sh" recipe-sanity\n'
    )
    assert "secrets." not in str(runtime_step)
    assert not any(
        key.startswith(("ACTIONS_", "GITHUB_", "RUNNER_"))
        for key in runtime_step["env"]
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    candidate_dir = tmp_path / "candidate"

    # 2. Verify publish step allowlists diagnostics output before stdout,
    #    summary.json, and GITHUB_STEP_SUMMARY (adversarial + normal control).
    for raw_diag, expected_reason in (
        ("SYNTHETIC_TOKEN /private/model.log", "unknown"),
        ("gsm8k_gate_failed", "gsm8k_gate_failed"),
        ("private_retention_failed", "unknown"),
        ("light_perf_measurement_failed", "unknown"),
    ):
        diag_dir = tmp_path / f"diag-{raw_diag.split()[0]}"
        (diag_dir / "scripts/ci").mkdir(parents=True)
        (diag_dir / "scripts/ci/ppu_recipe_diagnostics.py").write_text(
            (ROOT / "scripts/ci/ppu_recipe_diagnostics.py").read_text()
            + "\nprint('SYNTHETIC_TOKEN /private/model.log')\n"
            + f"def failure_reason(source, tier): return {raw_diag!r}\n"
        )
        public_dir = diag_dir / "public"
        public_dir.mkdir()
        step_summary = diag_dir / "summary.md"
        pub = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", publish_step["run"]],
            env={
                **os.environ,
                "RECIPE_OUTCOME": "failure",
                "RETENTION_OUTCOME": "success",
                "RETENTION": "retained",
                "TRUSTED_CI_DIR": str(diag_dir),
                "PPU_CI_SOURCE_DIR": str(candidate_dir),
                "MODEL_KEY": "glm-5.3",
                "PRIVATE_DIR": str(artifacts),
                "PUBLIC_DIR": str(public_dir),
                "TIER": "model_sanity",
                "GITHUB_STEP_SUMMARY": str(step_summary),
            },
            capture_output=True,
            text=True,
        )
        assert pub.returncode == 0, pub.stderr
        public_json = (public_dir / "summary.json").read_text()
        summary_md = step_summary.read_text()
        assert json.loads(public_json)["failure_reason"] == expected_reason
        assert f"failure_reason: {expected_reason}" in pub.stdout
        assert f"**Recipe failure reason:** {expected_reason}" in summary_md
        assert "SYNTHETIC_TOKEN" not in (
            pub.stdout + pub.stderr + public_json + summary_md
        )
        assert "/private/model.log" not in (
            pub.stdout + pub.stderr + public_json + summary_md
        )


def test_resolves_qwen38_flash_next_recipes_and_rejects_retired_legacy() -> None:
    recipe_cases, recipe_matrix = resolve_cases(
        ROOT, "qwen3.8-flash-next,qwen3.8-flash-next-dp8-ep", True
    )
    assert recipe_cases == ["qwen3.8-flash-next", "qwen3.8-flash-next-dp8-ep"]
    assert recipe_matrix == build_recipe_matrix(
        "qwen3.8-flash-next,qwen3.8-flash-next-dp8-ep", "model_sanity"
    )
    for recipe_enabled in (True, False):
        with pytest.raises(Rejected, match="Unknown Nightly Recipe policy|disabled"):
            resolve_cases(ROOT, "qwen3.8-flash-next-dp-ep", recipe_enabled)


def test_pr_nightly_cli_validate_and_report_work_without_event_file(tmp_path):
    from tests.ut.test_ppu_ci_command import (
        ENV,
        PR,
        SHA,
        FakeGitHub,
        permission,
    )
    from tests.ut.test_ppu_ci_command import (
        ROOT as REPO_ROOT,
    )

    inputs = {
        "pr_number": "7",
        "head_sha": SHA,
        "requester": "author",
        "comment_id": "42",
        "case_id": "glm-5.3",
    }
    gh = FakeGitHub()
    gh.add("GET", REPO_ROOT + "/pulls/7", PR)
    permission(gh, value="write")
    gh.add(
        "GET",
        REPO_ROOT + "/issues/comments/42",
        {
            "id": 42,
            "issue_url": f"https://api.github.example{REPO_ROOT}/issues/7",
            "user": {"login": "author", "type": "User"},
            "body": "/ci run nightly glm-5.3",
        },
    )
    env = {
        **ENV,
        "GITHUB_API_URL": "https://api.github.example",
        "GITHUB_EVENT_PATH": str(tmp_path / "missing-event.json"),
        "INPUTS_JSON": json.dumps(inputs),
        "DEFAULT_BRANCH": "main",
    }
    assert (
        ci_main(
            ["validate"],
            env=env,
            github=gh,
            sleep=lambda _: None,
            controller=NightlyController,
        )
        == 0
    )

    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "status": "pass",
                "gsm8k": {"score": 0.97, "samples": 1319},
                "micro_e2e": "pass",
            }
        )
    )
    report_gh = FakeGitHub()
    report_gh.page("/issues/7/comments", [])
    report_gh.add("POST", REPO_ROOT + "/issues/7/comments", {})
    report_env = {
        **env,
        "SUMMARY_PATH": str(summary),
        "NEEDS": json.dumps(
            {
                "select": {
                    "result": "success",
                    "outputs": {"recipe_models": "glm-5.3"},
                },
                "build": {"result": "success"},
                "recipe": {"result": "success"},
            }
        ),
    }
    assert (
        ci_main(
            ["report"],
            env=report_env,
            github=report_gh,
            sleep=lambda _: None,
            controller=NightlyController,
        )
        == 0
    )
    assert len(report_gh.writes("/issues/7/comments")) == 1
    with pytest.raises(FileNotFoundError):
        ci_main(
            ["command"],
            env=env,
            github=FakeGitHub(),
            sleep=lambda _: None,
            controller=NightlyController,
        )
