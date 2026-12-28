# SPDX-License-Identifier: Apache-2.0
"""Isolated PR × upstream checks never publish formal CI or promote a pin."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.ci.ppu_ci_command import Rejected
from scripts.ci.ppu_pr_canary import SMOKE_JOB, WORKFLOW, CanaryController
from tests.ut.test_ppu_ci_command import (
    BOT,
    COMMENTS,
    INPUTS,
    OLD,
    PR,
    ROOT,
    SHA,
    USER,
    http_error,
    make_controller,
    nightly_setup,
    permission,
    reactions,
    reply,
    states,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((REPO / ".github/workflows" / WORKFLOW).read_text())
JOBS = CONFIG["jobs"]
REQUEST = f"/ci canary --upstream-sha {OLD}"
TARGET = {**PR, "base": {**PR["base"], "ref": "main"}}
DISPATCH = f"/actions/workflows/{WORKFLOW}/dispatches"


@pytest.mark.parametrize("mode", ["full", "cpu"])
def test_dispatch_and_validate(mode):
    body = REQUEST + (" --cpu-only" if mode == "cpu" else "")
    controller, gh, _ = nightly_setup(body)
    gh.add("GET", ROOT + "/pulls/7", TARGET).add("POST", ROOT + DISPATCH, None)
    controller.command()
    assert reactions(gh) == ["eyes", "rocket"]
    assert not states(gh)
    inputs = {**INPUTS, "mode": mode, "upstream_sha": OLD}
    assert gh.writes(DISPATCH)[0][2] == {"ref": "main", "inputs": inputs}
    assert set(inputs) == set(CONFIG[True]["workflow_dispatch"]["inputs"])
    executor, _ = setup_executor(mode)
    executor.validate()


def test_dispatch_http_error_returns_safe_rejection():
    controller, gh, _ = nightly_setup(REQUEST)
    gh.add("GET", ROOT + "/pulls/7", TARGET).add(
        "POST", ROOT + DISPATCH, http_error(422)
    )
    controller.command()
    assert len(gh.writes(DISPATCH)) == 1
    assert reactions(gh) == ["eyes", "-1"]
    assert reply(gh).splitlines()[1:] == ["PR Canary dispatch failed (HTTP 422)."]
    assert not states(gh)


@pytest.mark.parametrize(
    "body, access, pr",
    [
        (REQUEST, "read", TARGET),
        (REQUEST, "write", PR),
        (REQUEST, "admin", {**TARGET, "state": "closed"}),
        (REQUEST[:-1], "write", TARGET),
        (REQUEST + " --cpu-only\n/ci run", "write", TARGET),
        ("/ci canary --upstream-sha main", "write", TARGET),
    ],
)
def test_reject_invalid_command(body, access, pr):
    controller, gh, _ = nightly_setup(body, access)
    gh.add("GET", ROOT + "/pulls/7", pr)
    controller.command()
    assert reactions(gh) == ["eyes", "-1"]
    assert not gh.writes(DISPATCH) and not states(gh)


def setup_executor(mode="full", smoke="success", jobs=None):
    needs = {
        "build": {"result": "success"},
        "cpu": {"result": "success", "outputs": {"contracts": "pass", "drift": "pass"}},
        "smoke": {"result": smoke},
    }
    base, gh, _ = make_controller(
        {"inputs": {**INPUTS, "mode": mode, "upstream_sha": OLD}},
        {"DEFAULT_BRANCH": "main", "NEEDS": json.dumps(needs)},
    )
    permission(gh, value="write")
    gh.add("GET", ROOT + "/pulls/7", TARGET)
    gh.add(
        "GET",
        ROOT + "/issues/comments/42",
        {
            "user": USER,
            "issue_url": f"https://api.github.com{ROOT}/issues/7",
            "body": REQUEST + (" --cpu-only" if mode == "cpu" else ""),
        },
    )
    gh.page(COMMENTS, []).add("POST", ROOT + COMMENTS, None)
    if jobs is not None:
        gh.page("/actions/runs/900/jobs", jobs, "jobs", filter="latest")
    return CanaryController(gh, base.event, base.env), gh


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "cpu"},
        {"mode": "arbitrary"},
        {"upstream_sha": SHA},
        {"head_sha": OLD},
        {"requester": "@author"},
        {"upstream_sha": "main"},
        {"force": "true"},
    ],
)
def test_executor_rejects_input_substitution(change):
    control, _ = setup_executor()
    control.event["inputs"].update(change)
    with pytest.raises(Rejected):
        control.validate()


@pytest.mark.parametrize(
    "user, number",
    [({**USER, "login": "other"}, 7), ({**USER, "type": "Bot"}, 7), (USER, 8)],
)
def test_executor_rejects_mismatched_comment(user, number):
    control, gh = setup_executor()
    gh.add(
        "GET",
        ROOT + "/issues/comments/42",
        {
            "user": user,
            "body": REQUEST,
            "issue_url": f"https://api.github.com{ROOT}/issues/{number}",
        },
    )
    with pytest.raises(Rejected, match="request comment"):
        control.validate()


def test_executor_rechecks_permissions():
    control, gh = setup_executor()
    permission(gh, value="read")
    with pytest.raises(Rejected, match="write permission"):
        control.validate()


def test_successful_report_for_exact_pair():
    control, gh = setup_executor(
        jobs=[{"name": "smoke / " + SMOKE_JOB, "conclusion": "success"}]
    )
    control.report()
    assert all(s in reply(gh) for s in ("Passed", SHA, OLD, "PPU smoke `success`"))
    assert not states(gh)


@pytest.mark.parametrize("job, label", [("build", "Build"), ("smoke", "PPU smoke")])
@pytest.mark.parametrize("result", ["failure", "skipped", "cancelled"])
def test_report_requires_successful_build_and_smoke(job, label, result):
    # Keep the other results green so each check independently gates the verdict.
    control, gh = setup_executor(jobs=[{"name": SMOKE_JOB, "conclusion": "success"}])
    needs = json.loads(control.env["NEEDS"])
    needs[job]["result"] = result
    control.env["NEEDS"] = json.dumps(needs)
    with pytest.raises(Rejected, match="Incomplete"):
        control.report()
    assert f"{label} `{result}`" in reply(gh)
    assert not states(gh)


@pytest.mark.parametrize(
    "jobs",
    [
        [],
        [{"name": SMOKE_JOB, "conclusion": "skipped"}],
        [{"name": SMOKE_JOB, "conclusion": "failure"}],
    ],
)
def test_green_wrapper_without_real_smoke_fails(jobs):
    control, gh = setup_executor(jobs=jobs)
    with pytest.raises(Rejected, match="Incomplete"):
        control.report()
    assert "unverified" in reply(gh)


@pytest.mark.parametrize(
    "change", [{"head": {"sha": OLD}}, {"state": "closed"}, {"base": PR["base"]}]
)
def test_cpu_only_and_stale_retry(change):
    control, gh = setup_executor("cpu", "skipped")
    control.report()
    assert "Passed" in reply(gh) and "not requested" in reply(gh)
    gh.page(COMMENTS, [{"id": 45, "user": BOT, "body": reply(gh)}])
    gh.add("PATCH", ROOT + "/issues/comments/45", None)
    gh.add("GET", ROOT + "/pulls/7", {**TARGET, **change})
    with pytest.raises(Rejected, match="Outdated"):
        control.report()
    assert "Outdated" in gh.writes("/issues/comments/45")[0][2]["body"]


def test_report_whitelists_untrusted_outputs():
    control, gh = setup_executor("cpu", "skipped")
    needs = json.loads(control.env["NEEDS"])
    needs["cpu"]["outputs"]["drift"] = "@someone"
    control.env["NEEDS"] = json.dumps(needs)
    with pytest.raises(Rejected, match="Incomplete"):
        control.report()
    assert "@someone" not in reply(gh) and "not_run" in reply(gh)


def test_isolation_and_smoke_policy():
    assert set(CONFIG[True]) == {"workflow_dispatch"}
    assert CONFIG["permissions"] == {} and CONFIG["cache-mode"] == "none"
    assert set(JOBS) == {"validate", "build", "cpu", "smoke", "report"}
    assert "default_branch" in JOBS["validate"]["if"]
    assert JOBS["build"]["needs"] == "validate" and JOBS["cpu"]["needs"] == "build"
    for name in ("build", "cpu", "smoke"):
        assert set(JOBS[name]["permissions"].values()) == {"read"}
        assert "secrets" not in JOBS[name]
    for name in ("build", "smoke"):
        inputs = JOBS[name]["with"]
        assert inputs["pr_head_sha"] == "${{ inputs.head_sha }}"
        assert inputs["vllm_ref"] == "${{ inputs.upstream_sha }}"
    smoke = JOBS["smoke"]
    assert smoke["if"] == "inputs.mode == 'full' && needs.cpu.result == 'success'"
    assert smoke["with"]["pr_mode"] is True
    assert smoke["with"]["build_run_id"] == "${{ github.run_id }}"
    (model,) = json.loads(smoke["with"]["recipe_matrix"])["include"]
    policy = yaml.safe_load((REPO / model["policy_path"]).read_text())
    assert SMOKE_JOB == "Fast sanity " + model["key"]
    assert model["ppu_count"] == 1 and model["model_id"] == policy["model_id"]
    assert model["recipe_path"] == policy["recipe"]
    assert "needs.validate.result == 'success'" in JOBS["report"]["if"]
    assert JOBS["report"]["steps"][0]["with"]["ref"] == "${{ github.sha }}"


def test_cache_guard_and_pr_comment_permissions():
    steps = JOBS["cpu"]["steps"]
    guard = next(s for s in steps if s.get("name") == "Require disabled cache access")
    assert guard["uses"] == "actions/github-script@v7"
    assert "process.env.ACTIONS_CACHE_MODE !== 'none'" in guard["with"]["script"]
    assert "core.setFailed" in guard["with"]["script"]
    assert "if" not in guard and not guard.get("continue-on-error")
    assert steps.index(guard) < next(
        i for i, s in enumerate(steps) if "checkout" in s.get("uses", "")
    )
    assert JOBS["report"]["permissions"] == {
        "contents": "read",
        "actions": "read",
        "issues": "write",
        "pull-requests": "write",
    }


def test_cpu_isolates_git_before_both_checkouts(tmp_path):
    steps = JOBS["cpu"]["steps"]
    setup = steps[0]
    assert "run" in setup and "if" not in setup
    env_file = tmp_path / "github-env"
    env = dict(os.environ, RUNNER_TEMP=str(tmp_path), GITHUB_ENV=str(env_file))
    subprocess.run(
        ["bash", "-e", "-c", setup["run"]], cwd=tmp_path, env=env, check=True
    )
    exported = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert exported["GIT_CONFIG_NOSYSTEM"] == "1"
    config = Path(exported["GIT_CONFIG_GLOBAL"])
    assert config.parent == tmp_path and config.read_bytes() == b""
    subprocess.run(
        ["git", "config", "--global", "--add", "safe.directory", str(tmp_path)],
        cwd=tmp_path,
        env={**env, **exported},
        check=True,
    )
    assert str(tmp_path) in config.read_text()
    checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    assert [s["with"]["path"] for s in checkouts] == ["trusted", "candidate"]
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False
        assert exported.keys().isdisjoint(step.get("env", {}))


@pytest.mark.parametrize(
    "drift, rc, expected",
    [("pass", 0, 0), ("fail", 0, 1), ("not_run", 0, 1), ("pass", 1, 1)],
)
def test_cpu_step_requires_both_checks_and_exit_code(tmp_path, drift, rc, expected):
    pin = tmp_path / "trusted/.github/vllm-main-verified.commit"
    pin.parent.mkdir(parents=True)
    pin.write_text(SHA)
    # Run the real workflow shell and result parser without the SDK or network.
    stubs = r"""
    git() {
      case "$*" in
        *trusted*rev-parse*) echo "$GITHUB_SHA";;
        *candidate*rev-parse*) echo "$HEAD_SHA";;
        *rev-parse*) echo "$TARGET_SHA";;
      esac
    }
    python3() {
      case "$1 $2" in
        "-I -") command python3 "$@";;
        *" verify") [[ "$*" == *"--sail-commit $HEAD_SHA --vllm-commit $TARGET_SHA"* ]];;
        *" cpu-check")
          [[ "$*" == *"--sail-root $PWD/candidate --target-sha $TARGET_SHA"* ]] || exit 2
          [[ "$*" == *"--verified-pin-file $PWD/trusted/.github/vllm-main-verified.commit"* ]] || exit 2
          [[ "$*" == *"--acceptance-file $PWD/candidate/scripts/ci/patch_drift_acceptance.json"* ]] || exit 2
          echo "$DATA" > "${!#}"
          return "$RC";;
        *" install-cpu-deps"|"-m pip") return 0;;
        *) exit 2;;
      esac
    }
    """
    data = {
        "status": "pass",
        "patch_checks": {
            "patch_contracts": {"status": "pass"},
            "patch_drift": {"status": drift},
        },
    }
    env = dict(
        os.environ,
        HEAD_SHA=SHA,
        TARGET_SHA=OLD,
        GITHUB_SHA="c" * 40,
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        GITHUB_OUTPUT=str(tmp_path / "outputs"),
        PPU_SDK=str(tmp_path / "no-sdk"),
        SAIL_PIP_INDEX_URL="unused",
        DATA=json.dumps(data),
        RC=str(rc),
    )
    env.pop("ACTIONS_CACHE_MODE", None)
    step = JOBS["cpu"]["steps"][-1]
    result = subprocess.run(["bash", "-c", stubs + step["run"]], cwd=tmp_path, env=env)
    assert result.returncode == expected
    assert (tmp_path / "outputs").read_text().splitlines() == [
        "contracts=pass",
        f"drift={drift}",
    ]
