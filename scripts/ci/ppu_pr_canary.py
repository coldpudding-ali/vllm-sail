# SPDX-License-Identifier: Apache-2.0
"""Dispatch and report an isolated upstream probe against one immutable PR head."""

import json
import re
import urllib.error

from scripts.ci.ppu_ci_command import Controller, Rejected, main

WORKFLOW = "ppu-pr-canary.yaml"
COMMAND = "/ci canary"
USAGE = "`/ci canary --upstream-sha <40-hex-sha> [--cpu-only]`"
REQUEST = re.compile(r"/ci canary --upstream-sha ([0-9a-f]{40})( --cpu-only)?")
SMOKE_JOB = "Fast sanity qwen3.8-27b-tp1"


def _authorize(controller, pr, login):
    if (
        pr["state"] != "open"
        or pr["base"]["repo"]["full_name"] != controller.repo
        or pr["base"]["ref"] != controller.default_branch
    ):
        raise Rejected("PR Canary requires an open PR targeting the default branch.")
    if not controller.can_write(login):
        raise Rejected("Repository write permission is required for PR Canary.")


def dispatch(controller, action, pr, login, cid):
    match = REQUEST.fullmatch(action)
    if not match:
        raise Rejected(f"Use {USAGE}.")
    _authorize(controller, pr, login)
    mode = "cpu" if match[2] else "full"
    inputs = {
        "pr_number": str(pr["number"]),
        "head_sha": pr["head"]["sha"],
        "requester": login,
        "comment_id": str(cid),
        "upstream_sha": match[1],
        "mode": mode,
    }
    try:
        controller.api(
            "POST",
            f"/actions/workflows/{WORKFLOW}/dispatches",
            {"ref": controller.default_branch, "inputs": inputs},
        )
    except urllib.error.HTTPError as exc:
        raise Rejected(f"PR Canary dispatch failed (HTTP {exc.code}).") from exc
    return (
        f"PR Canary ({mode}) requested for SAIL `{inputs['head_sha']}` "
        f"and vLLM `{match[1]}`. [Actions]({controller.url}/actions/workflows/{WORKFLOW})"
    )


class CanaryController(Controller):
    def inputs(self):
        return super().inputs(upstream_sha=r"[0-9a-f]{40}", mode="cpu|full")

    def validate(self):
        inputs = self.inputs()
        number, login = inputs["pr_number"], inputs["requester"]
        pr = self.api("GET", f"/pulls/{number}")
        _authorize(self, pr, login)
        if pr["head"]["sha"] != inputs["head_sha"]:
            raise Rejected("PR head changed. Request a new PR Canary.")
        comment = self.api("GET", f"/issues/comments/{inputs['comment_id']}")
        author = comment.get("user") or {}
        api = self.env.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
        expected = f"{COMMAND} --upstream-sha {inputs['upstream_sha']}"
        if inputs["mode"] == "cpu":
            expected += " --cpu-only"
        if (
            comment.get("issue_url") != f"{api}{self.root}/issues/{number}"
            or author.get("type") != "User"
            or author.get("login", "").lower() != login.lower()
            or (comment.get("body") or "").strip() != expected
        ):
            raise Rejected("No matching PR Canary request comment.")

    def report(self):
        # Use the trusted job results and only fixed status values from the PR.
        inputs = self.inputs()
        needs = json.loads(self.env["NEEDS"])
        results = {name: needs[name]["result"] for name in ("build", "cpu", "smoke")}
        if any(
            r not in ("success", "failure", "cancelled", "skipped")
            for r in results.values()
        ):
            raise Rejected("Invalid PR Canary job result.")
        checks = needs["cpu"].get("outputs", {})

        def status(key):
            value = checks.get(key)
            return value if value in ("pass", "fail", "infra_error") else "not_run"

        contract, drift = status("contracts"), status("drift")
        full = inputs["mode"] == "full"
        passed = (
            results["build"] == results["cpu"] == "success"
            and contract == drift == "pass"
        )
        smoke = results["smoke"] if full else "not requested"
        if smoke == "success":
            # A reusable workflow can have no runnable matrix jobs.
            if not any(
                job["name"].rsplit("/", 1)[-1].strip() == SMOKE_JOB
                and job.get("conclusion") == "success"
                for job in self.pages(
                    f"/actions/runs/{self.env['GITHUB_RUN_ID']}/jobs",
                    "jobs",
                    filter="latest",
                )
            ):
                smoke = "unverified"
        passed = passed and (not full or smoke == "success")
        number = inputs["pr_number"]
        current = self.api("GET", f"/pulls/{number}")
        stale = (
            current["head"]["sha"] != inputs["head_sha"]
            or current["state"] != "open"
            or current["base"]["ref"] != self.default_branch
        )
        verdict = (
            "Outdated" if stale else "Passed" if passed else "Incomplete or failed"
        )
        tag = f"<!-- ppu-pr-canary:{inputs['comment_id']} -->"
        text = (
            f"{tag}\n**PR Canary ({inputs['mode']}) · {verdict}**\n\n"
            f"- SAIL `{inputs['head_sha']}` × vLLM `{inputs['upstream_sha']}`\n"
            f"- Build `{results['build']}` · CPU `{results['cpu']}` · "
            f"Contract `{contract}` · Drift `{drift}` · PPU smoke `{smoke}`\n"
            f"- [Isolated run]({self.execution_url}) using the PR's proposed drift policy. "
            "No verified pin or canary history was updated."
        )
        existing = self.find_comment(number, tag)
        if existing:
            self.api("PATCH", f"/issues/comments/{existing['id']}", {"body": text})
        else:
            self.api("POST", f"/issues/{number}/comments", {"body": text})
        if stale or not passed:
            raise Rejected(verdict)


if __name__ == "__main__":
    raise SystemExit(main(controller=CanaryController))
