# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only PPU CI control plane; executor runs are the sole run database."""

import argparse
import gzip
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import cached_property

COMMANDS = ("/ci run", "/ci run --allow-stale", "/ci retry", "/ci cancel")
HELP = "Commands: " + ", ".join(f"`{command}`" for command in COMMANDS)
READY = {"ready", "ready-run-all-tests"}
MAX_CHANGED_FILES_JSON_BYTES = 32 * 1024
WRITE = {"write", "maintain", "admin"}
WORKFLOW = "ppu-pr-ci.yaml"
TREE_MODES = "100644:blob 100755:blob 120000:blob 040000:tree 160000:commit".split()
REUSE_LAUNCHERS = ".github/vllm-main-verified.commit .github/workflows/_ppu-upstream-reuse.yaml .github/workflows/ppu-build-and-test.yaml .github/workflows/ppu-pr-ci.yaml scripts/ci/ppu_ci_command.py scripts/ci/ppu_ci_deps.sh scripts/ci/ppu_ci_images.json scripts/ci/ppu_ci_images.py scripts/ci/ppu_image_stack.py scripts/ci/ppu_k8s_pod_entrypoint.sh scripts/ci/ppu_reuse_pytest.py scripts/ci/ppu_reuse_runner.py scripts/ci/ppu_runtime_container.sh scripts/ci/ppu_upstream_reuse.py scripts/ci/ppu_upstream_reuse.sh scripts/ci/ppu_wheel_manifest.py".split()
REUSE_MODULE = re.compile(r"tests/upstream_reuse/modules/[a-z][a-z0-9_]*\.json")
CI_REUSE_FILES = set(
    f".github/workflows/{WORKFLOW} .github/workflows/ppu-build-and-test.yaml .github/workflows/ut.yaml .github/workflows/_ppu-build.yaml .github/workflows/_ppu-pin-ut.yaml .github/workflows/_ppu-model-tests.yaml .github/workflows/_ppu-recipe-fast-sanity.yaml .github/workflows/_ppu-upstream-reuse.yaml scripts/ci/ppu_ci_command.py scripts/ci/ppu_wheel_donors.py scripts/ci/ppu_ci_images.json scripts/ci/ppu_ci_images.py scripts/ci/ppu_native_fingerprint_compat.json scripts/ci/ppu_e2e_recipe_sanity.sh scripts/ci/ppu_recipe_810e_checkpoints.json scripts/ci/ppu_recipe.py scripts/ci/ppu_recipe_runner.py scripts/ci/ppu_k8s_pod_entrypoint.sh scripts/ci/ppu_runtime_container.sh scripts/ci/ppu_runtime_image.sh scripts/ci/ppu_image_stack.py scripts/ci/ppu_wheel_manifest.py scripts/ci/ppu_ci_deps.sh requirements/dev.txt requirements/ppu.txt setup.py tests/conftest.py tests/__init__.py pyproject.toml".split()
).union(REUSE_LAUNCHERS)
CI_REUSE_PREFIXES = ("tests/upstream_reuse/", "tests/support/")
SKIP_PPU_PREFIXES = tuple(
    "docs/ .github/ISSUE_TEMPLATE/ LICENSES/ .agents/ tests/ut/fixtures/".split()
)
SKIP_PPU_FILES = {
    *".github/CODEOWNERS .github/SECURITY.md .github/pull_request_template.md .github/release.yml .github/workflows/notify-ci-authorized.yml .github/workflows/publish-public-wiki.yaml .github/workflows/recipe-validate.yaml .github/workflows/ut.yaml .gitignore .pre-commit-config.yaml AGENTS.md CODEOWNERS CONTRIBUTING.md LICENSE README.md SECURITY.md THIRD_PARTY_NOTICES.md benchmarks/README.md benchmarks/kernels/fusedmoe_tuning_tools/README.md codecov.yml".split(),
    *"scripts/ci/ppu_notify_nightly.py scripts/ci/ppu_notify_summary.py scripts/ci/public_docs.py tests/e2e/models/_golden/.gitignore tests/e2e/models/_golden/.gitkeep tests/e2e/models/_golden/README.md tests/e2e/models/_reports/.gitignore tests/e2e/perf/baselines/.gitignore tests/e2e/perf/baselines/.gitkeep tests/e2e/perf/baselines/README.md tests/ppu/AUTHORING.md tests/ppu/README.md tests/upstream_reuse/README.md tools/render_env_docs.py vllm_sail/patch/README.md".split(),
    *"tests/ut/test_build_gate.py tests/ut/test_build_ppu_pipeline.py tests/ut/test_e2e_ppu_pipeline.py tests/ut/test_envs.py tests/ut/test_gsm8k_readiness.py tests/ut/test_maintenance_tools.py tests/ut/test_model_checkpoint_resolution.py tests/ut/test_model_generation_sanity.py tests/ut/test_model_golden_identity.py tests/ut/test_model_sanity_runner.py tests/ut/test_nightly_wheels_workflow.py tests/ut/test_perf_baseline_cv.py tests/ut/test_ppu_ci_command.py tests/ut/test_ppu_ci_workflows.py tests/ut/test_ppu_notify_summary.py tests/ut/test_ppu_ops_pipeline.py tests/ut/test_ppu_ops_runner.py tests/ut/test_ppu_ops_select.py tests/ut/test_ppu_pr_nightly.py tests/ut/test_ppu_recipe_provenance.py tests/ut/test_ppu_runtime_container.py tests/ut/test_ppu_sanity.py tests/ut/test_ppu_wheel_manifest.py tests/ut/test_public_docs.py tests/ut/test_pytest_collection.py tests/ut/test_upgrade_sampling.py tests/ut/test_upstream_post_merge.py tests/ut/test_ppu_upstream_reuse.py".split(),
}
LOGIN = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?"
TITLE = re.compile(
    rf"PPU PR #([1-9][0-9]*) @ ([0-9a-f]{{40}}) by ({LOGIN}) \(comment ([1-9][0-9]*)\)"
)


def bot_owned(item):
    user = item.get("user") or {}
    return user.get("type") == "Bot" and user.get("login") == "github-actions[bot]"


def marker(comment_id):
    return f"<!-- ppu-ci-command:{comment_id} -->"


def valid_repo_path(path):
    parts = path.split("/") if isinstance(path, str) else ()
    return (
        bool(parts)
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in path)
        and not set(parts) & {"", ".", ".."}
    )


def best_effort(operation):
    try:
        return operation()
    except Exception as exc:
        print(f"Best-effort GitHub operation failed: {exc}", file=sys.stderr)


class Rejected(ValueError):
    """An expected refusal that should be explained to the requester."""


def parse_command(event):
    comment = event.get("comment", {})
    if (
        event.get("action") != "created"
        or "pull_request" not in event.get("issue", {})
        or comment.get("user", {}).get("type") != "User"
    ):
        return None
    body = comment.get("body", "").strip()
    if not body or body.split()[0] != "/ci":
        return None
    if body not in COMMANDS:
        raise Rejected(HELP)
    return body


class GitHub:
    """REST/GraphQL JSON transport. HTTP failures retain their status code."""

    def __init__(self, token, api_url="https://api.github.com", *, sleep=time.sleep):
        self.token, self.api_url, self.sleep = token, api_url.rstrip("/"), sleep

    def request(self, method, path, data=None, params=None):
        base = self.api_url.removesuffix("/v3") if path == "/graphql" else self.api_url
        url = base + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
        payload = json.dumps(data).encode() if data is not None else None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "Accept-Encoding": "gzip",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        attempts = 3 if method == "GET" else 1
        for attempt in range(attempts):
            req = urllib.request.Request(url, payload, headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    body, hdrs = response.read(), getattr(response, "headers", None)
                    enc = hdrs.get("Content-Encoding", "") if hdrs is not None else ""
                if body and "gzip" in enc.lower():
                    body = gzip.decompress(body)
                return json.loads(body) if body else None
            except urllib.error.HTTPError:
                raise
            except (http.client.HTTPException, OSError, EOFError):
                if attempt + 1 == attempts:
                    raise
                self.sleep(0.5 * (attempt + 1))

    def graphql(self, query, variables):
        res = self.request("POST", "/graphql", {"query": query, "variables": variables})
        if res.get("errors"):
            raise RuntimeError("GitHub GraphQL request failed")
        return res["data"]


class Controller:
    """Inject request/GraphQL client, event, environment and sleep for CPU tests."""

    command_help = HELP

    def __init__(self, github, event, env=None, sleep=time.sleep):
        self.gh, self.event, self.sleep = github, event, sleep
        self.env = os.environ if env is None else env
        self.repo = self.env["GITHUB_REPOSITORY"]
        server = self.env.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
        self.root, self.url = f"/repos/{self.repo}", f"{server}/{self.repo}"
        self._trees, self._path_cache = {}, {}
        raw_trusted = self.env.get("CI_TRUSTED_USERS", "").lower()
        self.trusted = set(re.split(r"[,\s]+", raw_trusted))

    def api(self, method, path, data=None, params=None):
        return self.gh.request(method, self.root + path, data, params)

    def pages(self, path, key=None, limit=None, *, page_size=100, **params):
        page = 1
        while limit is None or page <= limit:
            result = self.api(
                "GET", path, params={**params, "per_page": page_size, "page": page}
            )
            items = result[key] if key else result
            yield from items
            if len(items) < page_size:
                break
            page += 1

    def can_write(self, login):
        try:
            result = self.api(
                "GET", f"/collaborators/{urllib.parse.quote(login, safe='')}/permission"
            )
            return result.get("permission") in WRITE
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            return False

    def authorize(self, pr, login):
        if pr["state"] != "open" or pr["base"]["repo"]["full_name"] != self.repo:
            raise Rejected("PR must be open and target this repository.")
        writer = self.can_write(login)
        if writer or login.lower() in self.trusted:
            return writer
        if login.lower() != pr["user"]["login"].lower() or pr.get("draft"):
            raise Rejected(
                "Only maintainers, trusted users, or an authorized non-draft PR author may run CI."
            )
        if READY.intersection(label["name"] for label in pr.get("labels", [])):
            return False
        owner, name = self.repo.split("/")
        result = self.gh.graphql(
            "query($owner:String!,$name:String!,$number:Int!){repository(owner:$owner,name:$name){pullRequest(number:$number){reviewDecision}}}",
            {"owner": owner, "name": name, "number": pr["number"]},
        )
        decision = ((result.get("repository") or {}).get("pullRequest") or {}).get(
            "reviewDecision"
        )
        if decision == "APPROVED":
            latest, states = {}, {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}
            reviews = self.pages(f"/pulls/{pr['number']}/reviews")
            for review in sorted(
                reviews, key=lambda r: (r.get("submitted_at") or "", r["id"])
            ):
                if review.get("user") and review["state"] in states:
                    latest[review["user"]["login"].lower()] = review["state"]
            for reviewer, state in latest.items():
                if state == "APPROVED" and (
                    reviewer in self.trusted or self.can_write(reviewer)
                ):
                    return False
        raise Rejected(
            "PR author needs ready/ready-run-all-tests or approval from a trusted reviewer."
        )

    @cached_property
    def default_branch(self):
        repo = self.event.get("repository")
        return (
            (repo.get("default_branch") if isinstance(repo, dict) else None)
            or self.env.get("DEFAULT_BRANCH", "").strip()
            or self.api("GET", "")["default_branch"]
        )

    @property
    def execution_url(self):
        return f"{self.url}/actions/runs/{self.env['GITHUB_RUN_ID']}/attempts/{self.env.get('GITHUB_RUN_ATTEMPT', '1')}"

    def tree_entries(self, sha):
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Invalid commit SHA for tree lookup")
        if sha not in self._trees:
            data = self.api("GET", f"/git/trees/{sha}", params={"recursive": 1})
            entries = data.get("tree") if isinstance(data, dict) else None
            if not isinstance(entries, list) or data.get("truncated") is not False:
                raise ValueError("Incomplete Git tree")
            tree, seen = {}, set()
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError("Malformed Git tree entry")
                path, kind = entry.get("path"), entry.get("type")
                value = (entry.get("mode"), kind, entry.get("sha"))
                if (
                    not valid_repo_path(path)
                    or path in seen
                    or not all(isinstance(item, str) for item in value)
                    or f"{value[0]}:{kind}" not in TREE_MODES
                    or not re.fullmatch(r"[0-9a-f]{40}", value[2])
                ):
                    raise ValueError("Malformed Git tree entry")
                seen.add(path)
                if kind != "tree":
                    tree[path] = value
            self._trees[sha] = tree
        return self._trees[sha]

    def trees_match(self, left, right, predicate):
        left, right = self.tree_entries(left), self.tree_entries(right)
        return all(
            left.get(path) == right.get(path)
            for path in left.keys() | right.keys()
            if predicate(path)
        )

    def changed_paths(self, pr, head_sha):
        key = (pr["number"], head_sha)
        if key not in self._path_cache:

            def load():
                changed = pr.get("changed_files")
                if type(changed) is not int or not 0 < changed <= 300:
                    return None
                files = list(self.pages(f"/pulls/{pr['number']}/files", limit=3))
                if len(files) != changed:
                    return None
                paths = []
                for file in files:
                    names = [file.get("filename")]
                    if file.get("status") == "renamed" or "previous_filename" in file:
                        names.append(file.get("previous_filename"))
                    if not all(valid_repo_path(path) for path in names):
                        return None
                    paths.extend(names)
                current = self.api("GET", f"/pulls/{pr['number']}")
                if current["head"]["sha"] != head_sha or any(
                    current["base"].get(key) != pr["base"].get(key)
                    for key in ("ref", "sha")
                ):
                    return None
                return paths

            self._path_cache[key] = best_effort(load)
        return self._path_cache[key]

    def reusable_wheels(self, sha):
        no_wheel = tuple(
            "docs/ tests/ benchmarks/ .github/workflows/ scripts/ tools/".split()
        )
        wheel_ignored = set(
            "AGENTS.md CONTRIBUTING.md .gitignore .pre-commit-config.yaml".split()
        )
        rebuild_prefixes = ("cmake/", "csrc/")
        rebuild_files = set(
            ".github/vllm-main-verified.commit .github/workflows/_ppu-build.yaml CMakeLists.txt pyproject.toml requirements/build.txt setup.py scripts/ci/build_ppu_wheels.sh scripts/ci/ppu_image_stack.py scripts/ci/ppu_wheel_manifest.py scripts/ci/ppu_native_fingerprint_compat.json vllm_sail/native/manifest.py vllm_sail/native/plugin_manifest.py vllm_sail/native/resources.py vllm_sail/native/toolchain.py".split()
        )

        def native_input(path):
            return path in rebuild_files or path.startswith(rebuild_prefixes)

        def wheel_output_relevant(path):
            ignored = path in wheel_ignored or path.startswith(no_wheel)
            return not ignored or native_input(path)

        for run in self.find_runs()[:20]:
            if (
                run.get("status") != "completed"
                or run.get("conclusion") != "success"
                or not re.fullmatch(r"[0-9a-f]{40}", run.get("head_sha") or "")
                or not 0 < run["id"] < int(self.env["GITHUB_RUN_ID"])
            ):
                continue
            if not any(
                a["name"] == f"ppu-wheels-{run['id']}" and a.get("expired") is False
                for a in self.pages(f"/actions/runs/{run['id']}/artifacts", "artifacts")
            ):
                continue
            source = TITLE.fullmatch(run["display_title"])[2]
            source_matches = self.trees_match(source, sha, wheel_output_relevant)
            if source_matches and self.trees_match(
                run["head_sha"],
                self.env["GITHUB_SHA"],
                lambda path: (
                    path in CI_REUSE_FILES or path.startswith(CI_REUSE_PREFIXES)
                ),
            ):
                return "full", str(run["id"]), source
        return "none", "", ""

    def find_runs(self, pr=None, head_sha=None, *, limit=10, page_size=100):
        query = (
            {"created": ">=" + pr["created_at"][:10]} if pr else {"status": "success"}
        )
        found = []
        for run in self.pages(
            f"/actions/workflows/{WORKFLOW}/runs",
            "workflow_runs",
            limit=limit,
            page_size=page_size,
            event="workflow_dispatch",
            **query,
        ):
            title = TITLE.fullmatch(run.get("display_title", ""))
            if (
                title
                and (pr is None or int(title[1]) == pr["number"])
                and (head_sha is None or title[2] == head_sha)
                and run.get("event") == "workflow_dispatch"
                and run.get("path") == f".github/workflows/{WORKFLOW}"
                and run.get("head_branch") == self.default_branch
                and run.get("repository", {}).get("full_name") == self.repo
            ):
                found.append(run)
        return sorted(found, key=lambda run: run["id"], reverse=True)

    def find_comment(self, number, tag):
        for comment in self.pages(f"/issues/{number}/comments"):
            if bot_owned(comment) and tag in (comment.get("body") or ""):
                return comment

    def reply(self, number, comment_id, text):
        body = f"{marker(comment_id)}\n{text}"
        self.api("POST", f"/issues/{number}/comments", {"body": body})

    def react(self, comment_id, content):
        path = f"/issues/comments/{comment_id}/reactions"
        best_effort(lambda: self.api("POST", path, {"content": content}))

    def status(self, sha, state, description):
        desc, url = description[:140], self.execution_url
        payload = dict(state=state, context="PPU CI", description=desc, target_url=url)
        self.api("POST", f"/statuses/{sha}", payload)

    def launch(self, sha, description, path, data=None, fallback=None):
        self.status(sha, "pending", description)
        try:
            try:
                self.api("POST", path, data)
            except urllib.error.HTTPError as exc:
                if not fallback or not 400 <= exc.code < 500:
                    raise
                self.api("POST", fallback)
        except Exception as exc:
            self.status(sha, "error", "CI request failed")
            if isinstance(exc, urllib.error.HTTPError):
                raise Rejected(f"CI request failed (HTTP {exc.code}).") from exc
            raise

    def command(self, parse=parse_command):
        try:
            action = parse(self.event)
        except Rejected:
            action = "help"
        if action is None:
            return
        number, comment = self.event["issue"]["number"], self.event["comment"]
        cid, login = comment["id"], comment["user"]["login"]
        try:
            path = f"/issues/comments/{cid}/reactions"
            reactions = best_effort(lambda: list(self.pages(path))) or []
            if any(
                bot_owned(r) and r["content"] in {"rocket", "-1"} for r in reactions
            ) or self.find_comment(number, marker(cid)):
                return
            self.react(cid, "eyes")
            reaction = "rocket"
            try:
                if action == "help":
                    raise Rejected(self.command_help)
                pr = self.api("GET", f"/pulls/{number}")
                text = self.execute(action, pr, login, cid)
            except Rejected as exc:
                text, reaction = str(exc), "-1"
            self.reply(number, cid, text)
            self.react(cid, reaction)
        except Exception:
            self.react(cid, "confused")
            raise

    def execute(self, action, pr, login, cid):
        self.authorize(pr, login)
        if action == "/ci cancel":
            return self.cancel(pr, login)
        if action == "/ci retry":
            return self.retry(pr, login)
        return self.run(pr, login, cid, action.endswith("--allow-stale"))

    def run(self, pr, login, cid, allow_stale):
        sha, all_runs = pr["head"]["sha"], self.find_runs(pr)
        runs = [r for r in all_runs if TITLE.fullmatch(r["display_title"])[2] == sha]
        active = next((r for r in runs if r["status"] != "completed"), None)
        if active:
            return f"PPU CI already running: {active['html_url']}"
        completed = next((r for r in runs if r["status"] == "completed"), None)
        base = urllib.parse.quote(pr["base"]["ref"], safe="")
        behind = self.api("GET", f"/compare/{base}...{sha}")["behind_by"]
        if behind and not allow_stale:
            raise Rejected(
                f"PR is {behind} commits behind base. Rebase or use `/ci run --allow-stale`."
            )
        fresh = self.api("GET", f"/pulls/{pr['number']}")
        if fresh["head"]["sha"] != sha:
            raise Rejected("PR head changed; use /ci run again.")
        writer = self.authorize(fresh, login)
        if completed and not writer:
            raise Rejected(
                f"Already tested: {completed['html_url']}. Use `/ci retry` for failed "
                "jobs or push a new commit; write permission is required to dispatch again."
            )
        keys = ("pr_number", "head_sha", "requester", "comment_id")
        inp = dict(zip(keys, map(str, (pr["number"], sha, login, cid)), strict=True))
        self.launch(
            sha,
            f"Queued by @{login}",
            f"/actions/workflows/{WORKFLOW}/dispatches",
            {"ref": self.default_branch, "inputs": inp},
        )
        done, need_cancel, need_st = set(), {}, set()
        sup_msg = f"Cancelled (superseded by {sha[:12]})"

        def supersede(items):
            for old in items:
                rid, old_sha = old["id"], TITLE.fullmatch(old["display_title"])[2]
                if old_sha == sha or rid in done:
                    continue
                if old["status"] == "completed":
                    done.add(rid)
                    need_cancel.pop(rid, None)
                else:
                    need_cancel[rid] = old_sha
            for rid, old_sha in list(need_cancel.items()):
                try:
                    self.api("POST", f"/actions/runs/{rid}/cancel")
                    need_st.add(old_sha)
                except Exception as exc:
                    if getattr(exc, "code", None) != 409:
                        continue
                done.add(rid)
                need_cancel.pop(rid)
            for s in list(need_st):
                if best_effort(lambda x=s: (self.status(x, "error", sup_msg), True)[1]):
                    need_st.discard(s)
            return bool(need_cancel or need_st)

        pending_sup = supersede(all_runs)
        warning = f"Warning: running {behind} commits behind base. " if behind else ""
        queued_url, deadline = None, time.monotonic() + 30
        for _ in range(10):
            if time.monotonic() + 3 > deadline:
                break
            self.sleep(3)
            polled = best_effort(lambda: self.find_runs(pr)) or []
            pending_sup = supersede(polled)
            for run in polled:
                m = TITLE.fullmatch(run["display_title"])
                if (m[2], m[4]) == (sha, str(cid)):
                    queued_url = run["html_url"]
            if queued_url and not pending_sup:
                break
        return (
            warning + f"PPU CI queued for {sha[:12]}: {queued_url}"
            if queued_url
            else warning
            + f"Dispatch accepted; run link pending: {self.url}/actions/workflows/{WORKFLOW}"
        )

    def cancel(self, pr, login):
        links = []
        for run in self.find_runs(pr):
            if run["status"] != "completed":
                self.api("POST", f"/actions/runs/{run['id']}/cancel")
                sha = TITLE.fullmatch(run["display_title"])[2]
                self.status(sha, "error", f"Cancelled by @{login}")
                links.append(run["html_url"])
        return (
            f"Cancellation requested for {len(links)} runs: " + " ".join(links)
            if links
            else "No active PPU CI runs (none to cancel)."
        )

    def retry(self, pr, login):
        runs = self.find_runs(pr, pr["head"]["sha"])
        if not runs:
            raise Rejected("No run for this head; use /ci run.")
        run = runs[0]
        if run["status"] != "completed":
            return f"PPU CI already running: {run['html_url']}"
        if run["conclusion"] == "success":
            return f"Nothing to rerun: {run['html_url']}"
        path = f"/actions/runs/{run['id']}"
        jobs = self.pages(path + "/jobs", "jobs", filter="latest")
        built = any(
            j["name"].rsplit("/", 1)[-1].strip() == "PPU wheel build"
            and j["conclusion"] == "success"
            for j in jobs
        )
        if built and not any(
            a["name"] == f"ppu-wheels-{run['id']}" and not a.get("expired", True)
            for a in self.pages(path + "/artifacts", "artifacts")
        ):
            raise Rejected("Wheel artifact missing or expired; use /ci run.")
        # Native retry can reuse successful validate; report depends on failed ppu.
        self.launch(
            pr["head"]["sha"],
            f"Retry requested by @{login}",
            path + "/rerun-failed-jobs",
            fallback=path + "/rerun",
        )
        return f"PPU CI retry requested: {run['html_url']}/attempts/{run['run_attempt'] + 1}"

    def notify(self):
        pr = self.event.get("pull_request", {})
        if (
            self.event.get("action") != "labeled"
            or self.event.get("label", {}).get("name") not in READY
            or pr.get("state") != "open"
            or pr.get("draft")
        ):
            return
        login, tag = pr["user"]["login"], "<!-- ppu-ci-authorized -->"
        if login.lower() in self.trusted or self.can_write(login):
            return
        if self.find_comment(pr["number"], tag):
            return
        body = f"{tag}\n@{login}: {HELP}. New commits require `/ci run`. `--allow-stale` permits running behind the base branch. CI selects the required test lanes from the PR diff."
        self.api("POST", f"/issues/{pr['number']}/comments", {"body": body})

    def inputs(self, **extra_patterns):
        inputs = self.event.get("inputs", {})
        base = dict(pr_number=r"[1-9][0-9]*", head_sha=r"[0-9a-f]{40}", requester=LOGIN)
        patterns = {**base, "comment_id": r"[1-9][0-9]*", **extra_patterns}
        for key, pattern in patterns.items():
            value = inputs.get(key)
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise Rejected(f"Invalid input: {key}")
        if inputs.keys() - patterns.keys():
            raise Rejected("Unexpected executor inputs")
        return inputs

    def validate(self):
        inputs = self.inputs()
        h, pr = inputs["head_sha"], self.api("GET", f"/pulls/{inputs['pr_number']}")
        if pr["head"]["sha"] != h:
            raise Rejected("PR head changed; use /ci run again.")
        self.authorize(pr, inputs["requester"])
        attempt = self.env.get("GITHUB_RUN_ATTEMPT", "1")
        self.status(h, "pending", f"Running (attempt {attempt})")
        labels = [x.get("name") for x in pr.get("labels") or () if isinstance(x, dict)]
        paths = None if "ready-run-all-tests" in labels else self.changed_paths(pr, h)
        skip = paths is not None and all(
            path in SKIP_PPU_FILES or path.startswith(SKIP_PPU_PREFIXES)
            for path in paths
        )
        cjson = json.dumps(paths, separators=(",", ":")) if paths and not skip else ""
        if len(cjson.encode("utf-8")) > MAX_CHANGED_FILES_JSON_BYTES:
            cjson = ""
        run_all = not skip and not cjson

        def trusted_reuse_launchers():
            source = self.tree_entries(h)
            trusted = self.tree_entries(self.env["GITHUB_SHA"])
            return all(
                source[p] == trusted[p] and source[p][0] in ("100644", "100755")
                for p in REUSE_LAUNCHERS
            )

        upstream_reuse_only = bool(
            cjson
            and pr["base"]["ref"] == self.default_branch
            and all(REUSE_MODULE.fullmatch(path) for path in paths)
            and best_effort(trusted_reuse_launchers)
        )
        reused = None if skip else best_effort(lambda: self.reusable_wheels(h))
        mode, build, source = ("skip", "", "") if skip else (reused or ("none", "", ""))
        print(f"Wheel reuse: mode={mode}, run={build}, source={source}")
        existing = build if mode == "full" else ""
        run_cpu = pr["base"]["ref"] not in {"main", "master"}
        with open(self.env["GITHUB_OUTPUT"], "a") as out:
            out.write(
                f"pr_head_ref={pr['head']['ref']}\nrun_cpu={str(run_cpu).lower()}\n"
                f"skip_ppu={str(skip).lower()}\nexisting_build_run_id={existing}\n"
                f"wheel_source_sha={source}\nrun_all_tests={str(run_all).lower()}\n"
                f"changed_files={cjson}\nupstream_reuse_only={str(upstream_reuse_only).lower()}\n"
            )

    def report(self):
        inputs, needs = self.inputs(), json.loads(self.env["NEEDS"])
        outputs = needs.get("validate", {}).get("outputs", {})
        reuse_only = outputs.get("upstream_reuse_only") == "true"
        cpu_expected = "success" if outputs.get("run_cpu") == "true" else "skipped"
        expected = {"validate": "success", "cpu": cpu_expected, "ppu": "success"}
        results = {stage: needs.get(stage, {}).get("result") for stage in expected}
        state, description = "success", "Passed"
        if "cancelled" in results.values():
            state, description = "error", "Cancelled"
        elif results != expected:
            stage = next(s for s, r in results.items() if r != expected[s])
            state, description = "failure", f"{stage} failed"
        elif reuse_only:
            description = "Passed (upstream reuse only)"
        elif outputs.get("skip_ppu") == "true":
            description = "Passed (PPU skipped: no PPU-impacting changes)"
        description += f" (attempt {self.env.get('GITHUB_RUN_ATTEMPT', '1')})"
        self.status(inputs["head_sha"], state, description)

        def comment():
            number, cid = inputs["pr_number"], inputs["comment_id"]
            previous = self.find_comment(number, marker(cid))
            text = f"PPU CI: {description}: {self.execution_url}"
            if previous:
                body = {"body": f"{marker(cid)}\n{text}"}
                self.api("PATCH", f"/issues/comments/{previous['id']}", body)
            else:
                self.reply(number, cid, text)

        best_effort(comment)


def load_event(mode, env):
    try:
        with open(env.get("GITHUB_EVENT_PATH") or "") as stream:
            event = json.load(stream)
    except FileNotFoundError:
        raw = env.get("INPUTS_JSON") if mode in {"validate", "report"} else None
        if not raw:
            raise
        inputs = json.loads(raw)
        if not isinstance(inputs, dict):
            raise Rejected("Invalid executor inputs") from None
        event = {"inputs": inputs}
    if not isinstance(event, dict):
        raise ValueError("Invalid event payload")
    return event


def main(argv=None, env=None, github=None, sleep=time.sleep, *, controller=Controller):
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("command", "notify", "validate", "report"))
    mode = parser.parse_args(argv).mode
    try:
        event = load_event(mode, env)
        api_url = env.get("GITHUB_API_URL", "https://api.github.com")
        github = github or GitHub(env["GITHUB_TOKEN"], api_url)
        getattr(controller(github, event, env, sleep), mode)()
    except Exception as exc:
        if mode != "validate":
            raise
        message = f"PPU CI validation failed: {exc}\n"
        print(message, file=sys.stderr)
        if env.get("GITHUB_STEP_SUMMARY"):
            with open(env["GITHUB_STEP_SUMMARY"], "a") as stream:
                stream.write(message)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
