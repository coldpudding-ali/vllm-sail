# SPDX-License-Identifier: Apache-2.0
"""Shared PR test selection and default-branch verification of PPU previews."""

import json
import re
from typing import NamedTuple

MAX_CHANGED_FILES_JSON_BYTES = 32 * 1024
REUSE_LAUNCHERS = ".github/vllm-main-verified.commit .github/workflows/_ppu-upstream-reuse.yaml .github/workflows/ppu-build-and-test.yaml .github/workflows/ppu-pr-ci.yaml scripts/ci/ppu_ci_command.py scripts/ci/ppu_ci_plan.py scripts/ci/ppu_ci_deps.sh scripts/ci/ppu_build_image.json scripts/ci/ppu_ci_images.json scripts/ci/ppu_ci_images.py scripts/ci/ppu_image_stack.py scripts/ci/ppu_k8s_pod_entrypoint.sh scripts/ci/ppu_k8s_recipe_collect.py scripts/ci/ppu_reuse_pytest.py scripts/ci/ppu_reuse_runner.py scripts/ci/ppu_upstream_reuse.py scripts/ci/ppu_upstream_reuse.sh scripts/ci/ppu_wheel_manifest.py".split()
REUSE_MODULE = re.compile(r"tests/upstream_reuse/modules/[a-z][a-z0-9_]*\.json")
SKIP_PPU_PREFIXES = tuple(
    "docs/ .github/ISSUE_TEMPLATE/ LICENSES/ .agents/ tests/ut/fixtures/".split()
)
SKIP_PPU_FILES = {
    "tests/ut/test_ppu_pin_operator.py",
    *".github/CODEOWNERS .github/SECURITY.md .github/pull_request_template.md .github/release.yml .github/workflows/publish-public-wiki.yaml .github/workflows/recipe-validate.yaml .github/workflows/ut.yaml .gitignore .pre-commit-config.yaml AGENTS.md CODEOWNERS CONTRIBUTING.md LICENSE README.md SECURITY.md THIRD_PARTY_NOTICES.md benchmarks/README.md benchmarks/kernels/fusedmoe_tuning_tools/README.md codecov.yml".split(),
    *"scripts/ci/ppu_notify_nightly.py scripts/ci/ppu_notify_summary.py scripts/ci/public_docs.py tests/e2e/models/_golden/.gitignore tests/e2e/models/_golden/.gitkeep tests/e2e/models/_golden/README.md tests/e2e/models/_reports/.gitignore tests/e2e/perf/baselines/.gitignore tests/e2e/perf/baselines/.gitkeep tests/e2e/perf/baselines/README.md tests/ppu/AUTHORING.md tests/ppu/README.md tests/upstream_reuse/README.md tools/render_env_docs.py vllm_sail/patch/README.md".split(),
    *"tests/ut/test_build_gate.py tests/ut/test_build_ppu_pipeline.py tests/ut/test_e2e_ppu_pipeline.py tests/ut/test_envs.py tests/ut/test_gsm8k_readiness.py tests/ut/test_maintenance_tools.py tests/ut/test_model_checkpoint_resolution.py tests/ut/test_model_generation_sanity.py tests/ut/test_model_golden_identity.py tests/ut/test_model_sanity_runner.py tests/ut/test_nightly_wheels_workflow.py tests/ut/test_perf_baseline_cv.py tests/ut/test_ppu_ci_command.py tests/ut/test_ppu_ci_workflows.py tests/ut/test_ppu_notify_summary.py tests/ut/test_ppu_ops_pipeline.py tests/ut/test_ppu_ops_runner.py tests/ut/test_ppu_ops_select.py tests/ut/test_ppu_pr_nightly.py tests/ut/test_ppu_recipe_provenance.py tests/ut/test_ppu_sanity.py tests/ut/test_ppu_wheel_manifest.py tests/ut/test_public_docs.py tests/ut/test_pytest_collection.py tests/ut/test_upgrade_sampling.py tests/ut/test_upstream_post_merge.py tests/ut/test_ppu_upstream_reuse.py".split(),
}

WORKFLOW = "ppu-build-and-test.yaml"
TITLE = re.compile(r"PPU preview PR #([1-9][0-9]*) @ ([0-9a-f]{40}) \((pr|all)\)")
LANES = ("pin", "models", "upstream")
ACTIVE = {"requested", "queued", "in_progress", "waiting", "pending"}
FULL_REQUIRED = "Preview requires all tests. Use /ci run."

# These files are loaded from the workflow revision, which differs between
# preview and dispatch. Changes confined to one lane invalidate just that lane.
LANE_INPUTS = {
    "pin": {".github/workflows/_ppu-pin-ut.yaml"},
    "models": {
        ".github/workflows/_ppu-model-tests.yaml",
        ".github/workflows/_ppu-recipe-fast-sanity.yaml",
        "scripts/ci/ppu_e2e_select.py",
        "scripts/ci/ppu_recipe.py",
    },
    "upstream": {
        ".github/workflows/_ppu-upstream-reuse.yaml",
        "scripts/ci/ppu_reuse_runner.py",
        "scripts/ci/ppu_upstream_reuse.py",
    },
}
# Both routes execute these from the source under test. Treat unknown CI
# scripts as shared control code until their checkout provenance is known.
SOURCE_SCRIPTS = {
    "scripts/ci/ppu_ci_deps.sh",
    "scripts/ci/ppu_e2e_recipe_sanity.sh",
    "scripts/ci/ppu_pin_ut.sh",
    "scripts/ci/ppu_pin_operator.json",
    "scripts/ci/ppu_pin_operator.py",
    "scripts/ci/ppu_reuse_pytest.py",
    "scripts/ci/ppu_upstream_reuse.sh",
}


def all_tests(pr):
    return any(
        label.get("name") == "ready-run-all-tests"
        for label in pr.get("labels") or []
        if isinstance(label, dict)
    )


def skip_ppu(paths):
    return paths is not None and all(
        path in SKIP_PPU_FILES or path.startswith(SKIP_PPU_PREFIXES) for path in paths
    )


def changed_files_json(paths):
    payload = json.dumps(paths, separators=(",", ":")) if paths else ""
    return (
        payload if len(payload.encode("utf-8")) <= MAX_CHANGED_FILES_JSON_BYTES else ""
    )


def module_only(paths):
    return all(REUSE_MODULE.fullmatch(path) for path in paths)


def trusted_reuse_launchers(control, head):
    source = control.tree_entries(head)
    trusted = control.tree_entries(control.env["GITHUB_SHA"])
    return all(
        source[p] == trusted[p] and source[p][0] in ("100644", "100755")
        for p in REUSE_LAUNCHERS
    )


def equivalent_lanes(paths):
    shared = {
        f".github/workflows/{WORKFLOW}",
        ".github/workflows/_ppu-build.yaml",
        ".github/workflows/ppu-pr-ci.yaml",
        "scripts/__init__.py",
    }
    unknown = paths.difference(SOURCE_SCRIPTS, *LANE_INPUTS.values())
    if paths & shared or any(
        p.startswith(("scripts/ci/", ".github/actions/")) for p in unknown
    ):
        return ()
    return tuple(lane for lane in LANES if not paths & LANE_INPUTS[lane])


# The standalone selector also imports this module on Python 3.6 hosts.
class Preview(NamedTuple):
    run: dict
    lanes: tuple
    url: str
    scope: str

    @property
    def passed(self):
        return self.run["status"] == "completed" and self.run["conclusion"] == "success"


def matching_runs(control, pr):
    """Yield previews newest first. A deleted fork cannot establish identity."""
    head = pr["head"]["sha"]
    source = (pr["head"].get("repo") or {}).get("full_name")
    if not source:
        return
    runs = control.pages(
        f"/actions/workflows/{WORKFLOW}/runs",
        "workflow_runs",
        event="pull_request",
        head_sha=head,
        limit=10,
    )
    for run in runs:
        match = TITLE.fullmatch(run.get("display_title") or "")
        if (
            match
            and int(match[1]) == pr["number"]
            and run["head_sha"] == head
            and run["event"] == "pull_request"
            and run["path"] == f".github/workflows/{WORKFLOW}"
            and run["repository"]["full_name"] == control.repo
            and run["head_branch"] == pr["head"]["ref"]
        ):
            repository = (run.get("head_repository") or {}).get("full_name")
            if not repository:
                # Never fall through to an older success for an unverifiable run.
                return
            if repository == source:
                yield run


def latest(control, pr):
    return next(matching_runs(control, pr), None)


def attempt_url(control, run):
    return f"{control.url}/actions/runs/{run['id']}/attempts/{run['run_attempt']}"


def gate_passed(control, run):
    # A workflow can be green with skipped jobs. Require the actual gate step
    # from this attempt, including after GitHub's Re-run failed jobs.
    jobs = control.pages(
        f"/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs", "jobs"
    )
    gates = [job for job in jobs if job["name"] == "PPU CI gate"]
    return (
        len(gates) == 1
        and gates[0]["conclusion"] == "success"
        and any(
            step["name"] == "Require every PPU stage to succeed"
            and step["conclusion"] == "success"
            for step in gates[0]["steps"]
        )
    )


def same_attempt(run, other):
    return other is not None and all(
        run[key] == other[key]
        for key in ("id", "run_attempt", "head_sha", "conclusion")
    )


def lookup(control, pr, trigger=None):
    labels = {label["name"] for label in pr.get("labels", [])}
    if (
        "ci-preview" not in labels
        or pr["state"] != "open"
        or pr["draft"]
        or pr["base"]["repo"]["full_name"] != control.repo
        or pr["base"]["ref"] != "main"
        or control.default_branch != "main"
        or pr["base"]["sha"] != control.env["GITHUB_SHA"]
    ):
        return None
    run = latest(control, pr)
    if not run or (trigger and not same_attempt(run, trigger)):
        return None
    _, merge, scope = TITLE.fullmatch(run["display_title"]).groups()
    if "ready-run-all-tests" in labels and scope != "all":
        return None

    # The run title is PR-controlled. Bind it to GitHub's actual local
    # reusable workflow refs and verify both parents and the full source tree.
    refs = run.get("referenced_workflows")
    if not refs or any(
        ref.get("sha") != merge or ref.get("ref") != f"refs/pull/{pr['number']}/merge"
        for ref in refs
    ):
        return None
    base, head = pr["base"]["sha"], pr["head"]["sha"]
    commit = control.api("GET", f"/git/commits/{merge}")
    if [p["sha"] for p in commit["parents"]] != [base, head]:
        return None
    if (
        commit["tree"]["sha"]
        != control.api("GET", f"/git/commits/{head}")["tree"]["sha"]
    ):
        return None

    # Compare the complete merge delta with the paths the formal command
    # would select. This also checks both sides of renames and mode changes.
    paths = control.changed_paths(pr, head)
    if not changed_files_json(paths) or (not all_tests(pr) and skip_ppu(paths)):
        return None
    left, right = control.tree_entries(base), control.tree_entries(head)
    changed = {p for p in left.keys() | right.keys() if left.get(p) != right.get(p)}
    if changed != set(paths):
        return None
    lanes = equivalent_lanes(changed)
    if not lanes:
        return None
    if (
        scope != "all"
        and module_only(paths)
        and not trusted_reuse_launchers(control, head)
    ):
        return None
    if run["conclusion"] == "success" and not gate_passed(control, run):
        return None
    # Revalidate both partial and complete credit after reading the gate.
    current = control.api("GET", f"/pulls/{pr['number']}")
    if any(current[k] != pr[k] for k in ("state", "draft", "labels")) or any(
        current[k][field] != pr[k][field]
        for k in ("head", "base")
        for field in ("sha", "ref")
    ):
        return None
    if not same_attempt(run, latest(control, current)):
        return None
    return Preview(run, lanes, attempt_url(control, run), scope)


def current_status(control, head):
    return next(
        (
            s
            for s in control.pages(f"/commits/{head}/statuses")
            if s["context"] == "PPU CI"
        ),
        None,
    )


def publish(control, pr, preview):
    """Never supersede a formal dispatch, including a failed or queued one."""
    if preview.lanes != LANES:
        return False
    head = pr["head"]["sha"]
    result = preview.run["conclusion"]
    if preview.run["status"] in ACTIVE:
        state, result = "pending", "running"
    elif preview.run["status"] == "completed" and result in {
        "success",
        "failure",
        "cancelled",
        "timed_out",
    }:
        state = "success" if preview.passed else "failure"
    else:
        return False
    description = (
        f"Preview {preview.scope} {result} (attempt {preview.run['run_attempt']})"
    )
    previous = current_status(control, head)
    if previous:
        prior = previous.get("description") or ""
        if prior == FULL_REQUIRED:
            if preview.scope != "all":
                return False
        elif not prior.startswith(("Preview pr ", "Preview all ")):
            return False
        if previous.get("target_url") == preview.url and previous["state"] == state:
            return True
    control.status(head, state, description, target_url=preview.url)
    return True


def before_dispatch(control, pr):
    preview = lookup(control, pr)
    if not preview:
        return None
    if preview.run["status"] in ACTIVE:
        if preview.lanes == LANES:
            return f"PPU preview already running: {preview.url}. Its result will be checked for PPU CI."
        return f"PPU preview running: {preview.url}. Use `/ci run` after it finishes to test only the remaining lanes."
    if preview.passed and publish(control, pr, preview):
        return f"PPU CI passed using preview: {preview.url}"
    return None


def partial_lanes(control, pr):
    preview = lookup(control, pr)
    if preview and preview.passed and preview.lanes != LANES:
        lanes = " ".join(preview.lanes)
        print(f"Reusing {lanes} from {preview.url}")
        return lanes
    return ""


def retire_unverified(control, number, trigger):
    """Only the latest completed preview may retire credit on its own head."""
    if trigger["status"] != "completed":
        return
    pr = control.api("GET", f"/pulls/{number}")
    head = pr["head"]["sha"]
    if (
        pr["state"] != "open"
        or pr["base"]["ref"] != "main"
        or pr["base"]["repo"]["full_name"] != control.repo
        or head != trigger["head_sha"]
    ):
        return
    runs = matching_runs(control, pr)
    current = next(runs, None)
    if not same_attempt(trigger, current) or current["status"] != "completed":
        return
    status = current_status(control, head)
    if not status or not (status.get("description") or "").startswith(
        ("Preview pr ", "Preview all ")
    ):
        return
    url = attempt_url(control, current)
    target = status.get("target_url") or ""
    if status["state"] == "pending":
        # A pending status belongs to one exact attempt.
        if target != url:
            return
    elif status["state"] == "success":
        # A failed rerun or a new preview on the same head must also revoke
        # older green credit. Verify its owner, including for relabeled PRs.
        owner = re.fullmatch(
            re.escape(control.url)
            + r"/actions/runs/([1-9][0-9]*)/attempts/([1-9][0-9]*)",
            target,
        )
        if not owner:
            return
        run_id, attempt = map(int, owner.groups())
        if run_id != current["id"]:
            current = next((run for run in runs if run["id"] == run_id), None)
        if not current or attempt > current["run_attempt"]:
            return
    else:
        return
    scope = TITLE.fullmatch(trigger["display_title"])[3]
    control.status(
        head,
        "error",
        f"Preview {scope} could not be verified. Use /ci run.",
        target_url=url,
    )


def report(control):
    trigger = control.event["workflow_run"]
    if (
        trigger["event"] != "pull_request"
        or trigger["path"] != f".github/workflows/{WORKFLOW}"
    ):
        return
    title = trigger.get("display_title") or ""
    # The PR controls the title. Only a live label on the same PR head
    # can revoke narrower credit. This path can never grant credit.
    request = re.fullmatch(r"PPU full suite request PR #([1-9][0-9]*)", title)
    if request:
        pr = control.api("GET", f"/pulls/{request[1]}")
        head = pr["head"]["sha"]
        source = (pr["head"].get("repo") or {}).get("full_name")
        if (
            trigger["status"] == "completed"
            and trigger["repository"]["full_name"] == control.repo
            and pr["state"] == "open"
            and pr["base"]["ref"] == "main"
            and pr["base"]["repo"]["full_name"] == control.repo
            and trigger["head_sha"] == head
            and trigger["head_branch"] == pr["head"]["ref"]
            and source
            and (trigger.get("head_repository") or {}).get("full_name") == source
            and all_tests(pr)
        ):
            status = current_status(control, head)
            if status and (status.get("description") or "").startswith("Preview pr "):
                control.status(head, "pending", FULL_REQUIRED)
        return
    match = TITLE.fullmatch(title)
    if not match:
        return
    pr = control.api("GET", f"/pulls/{match[1]}")
    try:
        preview = lookup(control, pr, trigger)
    except (OSError, ValueError):
        # A missing merge commit or unavailable gate must not strand a status.
        retire_unverified(control, match[1], trigger)
        raise
    if not preview or not publish(control, pr, preview):
        retire_unverified(control, match[1], trigger)
        print("Preview cannot replace PPU CI. Use /ci run for any remaining checks.")
    else:
        print(f"Reported {preview.url} on {pr['head']['sha']}")
