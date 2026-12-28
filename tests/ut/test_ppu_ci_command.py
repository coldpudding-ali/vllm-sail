# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for the PPU command control plane."""

import copy
import gzip
import http.client
import importlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest
import yaml

from scripts.ci.ppu_wheel_donors import select_donors

REPO = "t-head/vllm-sail"
ROOT = f"/repos/{REPO}"
SHA = "a" * 40
OLD = "b" * 40
BLOB = "1" * 40
CHANGED = "2" * 40
BOT = {"login": "github-actions[bot]", "type": "Bot"}
USER = {"login": "author", "type": "User"}
ENV = {
    "GITHUB_REPOSITORY": REPO,
    "GITHUB_SERVER_URL": "https://github.example",
    "GITHUB_RUN_ID": "900",
    "GITHUB_RUN_ATTEMPT": "2",
    "GITHUB_SHA": "c" * 40,
    "CI_TRUSTED_USERS": "Trusted, OTHER\nthird",
}
PR = {
    "number": 7,
    "created_at": "2026-10-01T12:34:56Z",
    "state": "open",
    "draft": False,
    "user": USER,
    "head": {"sha": SHA, "ref": "feature/ci"},
    "base": {"ref": "release/next", "repo": {"full_name": REPO}},
    "changed_files": 1,
    "labels": [{"name": "ready"}],
}
EVENT = {
    "action": "created",
    "repository": {"default_branch": "main"},
    "issue": {"number": 7, "pull_request": {}},
    "comment": {"id": 42, "body": "/ci run", "user": USER},
}


def module():
    return importlib.import_module("scripts.ci.ppu_ci_command")


@pytest.fixture(autouse=True)
def github_output(tmp_path, monkeypatch):
    output = tmp_path / "github-output"
    monkeypatch.setitem(ENV, "GITHUB_OUTPUT", str(output))
    return output


def http_error(code):
    return HTTPError("https://github.example", code, "test rejection", {}, None)


class FakeGitHub:
    """Predetermined route responses; unexpected requests fail the test."""

    def __init__(self):
        self.calls = []
        self.routes = {}

    def add(self, method, path, *responses, params=None):
        key = (method, path, tuple(sorted((params or {}).items())))
        self.routes[key] = list(responses)
        return self

    def request(self, method, path, data=None, params=None):
        self.calls.append((method, path, copy.deepcopy(data), params or {}))
        key = (method, path, tuple(sorted((params or {}).items())))
        assert key in self.routes, f"Unexpected request: {self.calls[-1]}"
        responses = self.routes[key]
        response = responses.pop(0) if len(responses) > 1 else responses[0]
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response)

    def graphql(self, query, variables):
        return module().GitHub.graphql(self, query, variables)

    def page(self, path, response, key=None, page=1, **params):
        return self.add(
            "GET",
            ROOT + path,
            {key: response} if key else response,
            params={"per_page": 100, "page": page, **params},
        )

    def writes(self, ending):
        return [c for c in self.calls if c[0] != "GET" and c[1].endswith(ending)]


def make_controller(event=None, env=None):
    gh = FakeGitHub()
    sleeps = []
    control = module().Controller(
        gh, copy.deepcopy(event or EVENT), {**ENV, **(env or {})}, sleeps.append
    )
    return control, gh, sleeps


def permission(gh, login="author", value="read"):
    gh.add("GET", ROOT + f"/collaborators/{login}/permission", {"permission": value})


def review(ident, login, state):
    return {"id": ident, "user": {"login": login}, "state": state}


def comment_event(body, login="author"):
    return {
        **EVENT,
        "comment": {**EVENT["comment"], "body": body, "user": {**USER, "login": login}},
    }


@pytest.mark.parametrize(
    "body",
    [
        "/ci run",
        "/ci run --allow-stale",
        "/ci retry",
        "/ci cancel",
        " \n/ci run\t ",
    ],
)
def test_exact_commands(body):
    assert module().parse_command(comment_event(body)) == body.strip()


@pytest.mark.parametrize(
    "body",
    [
        "/ci",
        "/ci RUN",
        "/ci run extra",
        "/ci  run",
        "/ci\trun",
        "/ci run\n/ci cancel",
        "/ci\nrun",
        "/ci retry --allow-stale",
    ],
)
def test_malformed_commands_request_help(body):
    with pytest.raises(module().Rejected) as exc:
        module().parse_command(comment_event(body))
    for command in ("/ci run", "/ci run --allow-stale", "/ci retry", "/ci cancel"):
        assert command in str(exc.value)


@pytest.mark.parametrize(
    "change",
    [
        {"comment": {**EVENT["comment"], "body": "hello /ci run"}},
        {"comment": {**EVENT["comment"], "body": "/circuit"}},
        {"comment": {**EVENT["comment"], "body": ""}},
        {"comment": {**EVENT["comment"], "user": BOT}},
        {"action": "edited"},
        {"issue": {"number": 7}},
    ],
)
def test_ignore_noncommands_and_ineligible_events(change):
    assert module().parse_command({**EVENT, **change}) is None


@pytest.mark.parametrize("value", ["write", "maintain", "admin"])
def test_live_write_permission_allows_drafts(value):
    control, gh, _ = make_controller()
    permission(gh, value=value)
    assert control.authorize({**PR, "draft": True}, "author") is True


@pytest.mark.parametrize("login", ["trusted", "OTHER", "ThIrD"])
def test_trusted_list_is_case_insensitive_but_not_write(login):
    control, gh, _ = make_controller()
    permission(gh, login)
    assert control.authorize({**PR, "draft": True}, login) is False


@pytest.mark.parametrize("label", ["ready", "ready-run-all-tests"])
def test_author_with_ready_label(label):
    control, gh, _ = make_controller()
    permission(gh)
    assert control.authorize({**PR, "labels": [{"name": label}]}, "author") is False


@pytest.mark.parametrize(
    "change,login",
    [
        ({"state": "closed"}, "trusted"),
        ({"base": {"repo": {"full_name": "foreign/repo"}}}, "trusted"),
        ({"draft": True}, "author"),
        ({}, "outsider"),
    ],
)
def test_authorization_universal_and_delegation_guards(change, login):
    control, gh, _ = make_controller()
    permission(gh, login)
    with pytest.raises(module().Rejected):
        control.authorize({**PR, **change}, login)


@pytest.mark.parametrize(
    "aggregate,reviews,allowed",
    [
        ("APPROVED", [review(1, "trusted", "APPROVED")], True),
        (
            "APPROVED",
            [review(1, "trusted", "APPROVED"), review(2, "TRUSTED", "COMMENTED")],
            True,
        ),
        ("APPROVED", [review(1, "writer", "APPROVED")], True),
        ("APPROVED", [review(1, "outsider", "APPROVED")], False),
        (
            "APPROVED",
            [
                review(1, "trusted", "APPROVED"),
                review(2, "TRUSTED", "CHANGES_REQUESTED"),
            ],
            False,
        ),
        (
            "APPROVED",
            [review(2, "trusted", "DISMISSED"), review(1, "TRUSTED", "APPROVED")],
            False,
        ),
        (None, [review(1, "trusted", "APPROVED")], False),
        ("CHANGES_REQUESTED", [review(1, "trusted", "APPROVED")], False),
    ],
)
def test_aggregate_and_latest_meaningful_trusted_review(aggregate, reviews, allowed):
    control, gh, _ = make_controller()
    for login in ("author", "trusted", "writer", "outsider"):
        permission(gh, login, "write" if login == "writer" else "read")
    gh.add(
        "POST",
        "/graphql",
        {"data": {"repository": {"pullRequest": {"reviewDecision": aggregate}}}},
    )
    gh.page("/pulls/7/reviews", reviews)
    pr = {**PR, "labels": []}
    if allowed:
        assert control.authorize(pr, "author") is False
    else:
        with pytest.raises(module().Rejected):
            control.authorize(pr, "author")
    call = gh.writes("/graphql")[0]
    assert call[2]["variables"] == {"owner": "t-head", "name": "vllm-sail", "number": 7}


def test_permission_404_means_none_other_errors_propagate():
    control, gh, _ = make_controller()
    path = ROOT + "/collaborators/author/permission"
    gh.add("GET", path, http_error(404), http_error(403))
    assert control.authorize(PR, "author") is False
    with pytest.raises(HTTPError, match="403"):
        control.authorize(PR, "author")


@pytest.mark.parametrize(
    "api,url",
    [
        ("https://api.github.com", "https://api.github.com/graphql"),
        ("https://enterprise.example/api/v3", "https://enterprise.example/api/graphql"),
    ],
)
def test_stdlib_rest_graphql_transport(monkeypatch, api, url):
    seen = []

    def open_request(request, timeout):
        seen.append((request, timeout))
        return io.BytesIO(b'{"data":{"ok":true}}')

    monkeypatch.setattr("urllib.request.urlopen", open_request)
    gh = module().GitHub("secret", api)
    assert gh.graphql("query", {"x": 1}) == {"ok": True}
    request, timeout = seen[0]
    assert request.full_url == url
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer secret"
    assert timeout > 0
    assert json.loads(request.data) == {"query": "query", "variables": {"x": 1}}
    gh.request("GET", ROOT + "/test", params={"created": ">=2026-10-01", "page": 2})
    assert "created=%3E%3D2026-10-01&page=2" in seen[-1][0].full_url


def test_graphql_errors_fail_closed():
    gh = FakeGitHub().add("POST", "/graphql", {"errors": [{"message": "denied"}]})
    with pytest.raises(RuntimeError):
        gh.graphql("query", {})


RUNS = "/actions/workflows/ppu-pr-ci.yaml/runs"
DISPATCH = "/actions/workflows/ppu-pr-ci.yaml/dispatches"
REACTIONS = "/issues/comments/42/reactions"
COMMENTS = "/issues/7/comments"
MARKER = "<!-- ppu-ci-command:42 -->"


def run(ident=100, sha=SHA, status="completed", conclusion="failure", **extra):
    return {
        "id": ident,
        "display_title": f"PPU PR #7 @ {sha} by author (comment 42)",
        "head_sha": "c" * 40,
        "head_branch": "main",
        "path": ".github/workflows/ppu-pr-ci.yaml",
        "repository": {"full_name": REPO},
        "event": "workflow_dispatch",
        "status": status,
        "conclusion": conclusion,
        "run_attempt": 2,
        "html_url": f"https://github.example/{REPO}/actions/runs/{ident}",
        **extra,
    }


def runs(gh, *responses, page=1):
    gh.add(
        "GET",
        ROOT + RUNS,
        *({"workflow_runs": r} for r in responses),
        params={
            "event": "workflow_dispatch",
            "created": ">=2026-10-01",
            "per_page": 100,
            "page": page,
        },
    )


def command_setup(body="/ci run", login="author", value="read", existing=None):
    control, gh, sleeps = make_controller(comment_event(body, login))
    gh.page(REACTIONS, []).page(COMMENTS, [])
    gh.add("POST", ROOT + REACTIONS, {})
    gh.add("POST", ROOT + COMMENTS, {"id": 60})
    gh.add("GET", ROOT + "/pulls/7", PR)
    permission(gh, login, value)
    runs(gh, existing or [])
    gh.add("GET", ROOT + f"/compare/release%2Fnext...{SHA}", {"behind_by": 0})
    gh.add("POST", ROOT + f"/statuses/{SHA}", {})
    gh.add("POST", ROOT + DISPATCH, None)
    return control, gh, sleeps


def reply(gh):
    return gh.writes(COMMENTS)[-1][2]["body"]


def states(gh):
    return [c[2]["state"] for c in gh.writes(f"/statuses/{SHA}")]


def reactions(gh):
    return [c[2]["content"] for c in gh.writes(REACTIONS)]


@pytest.mark.parametrize(
    "extra",
    [
        {"display_title": f"PPU PR #8 @ {SHA} by author (comment 42)"},
        {"display_title": f"PPU PR #7 @ {SHA.upper()} by author (comment 42)"},
        {"display_title": f"PPU PR #7 @ {SHA} by author (comment 42) suffix"},
        {"display_title": "ppu / arbitrary"},
        {"path": ".github/workflows/evil.yaml"},
        {"head_branch": "feature"},
        {"repository": {"full_name": "fork/repo"}},
    ],
)
def test_run_discovery_filters_title_path_branch_repository(extra):
    control, gh, _ = make_controller()
    runs(gh, [run(200, **extra), run(99), run(101), run(105, sha=OLD)])
    assert [r["id"] for r in control.find_runs(PR, SHA)] == [101, 99]
    assert [r["id"] for r in control.find_runs(PR)] == [105, 101, 99]
    assert all(c[1] == ROOT + RUNS for c in gh.calls)


def test_find_runs_paginates_at_most_ten_pages_and_defaults_via_repository():
    control, gh, _ = make_controller({**EVENT, "repository": {}})
    gh.add("GET", ROOT, {"default_branch": "main"})
    for page in range(1, 11):
        runs(gh, [run(page * 100 + i) for i in range(100)], page=page)
    result = control.find_runs(PR, SHA)
    assert len(result) == 1000
    assert result[0]["id"] == 1099
    assert len([c for c in gh.calls if c[1] == ROOT + RUNS]) == 10


@pytest.mark.parametrize(
    "user,content,terminal",
    [
        (BOT, "rocket", True),
        (BOT, "-1", True),
        (BOT, "eyes", False),
        (BOT, "confused", False),
        (USER, "rocket", False),
        (USER, "-1", False),
        ({"login": "github-actions[bot]", "type": "User"}, "rocket", False),
        ({"login": "other[bot]", "type": "Bot"}, "rocket", False),
    ],
)
def test_terminal_reactions_must_be_owned_by_actions_bot(user, content, terminal):
    control, gh, _ = command_setup("/ci cancel")
    gh.page(REACTIONS, [{"user": user, "content": content}])
    control.command()
    assert bool(gh.writes(COMMENTS)) is not terminal
    assert not states(gh)


@pytest.mark.parametrize(
    "user,terminal",
    [
        (BOT, True),
        (USER, False),
        ({"login": "github-actions[bot]", "type": "User"}, False),
        ({"login": "someone[bot]", "type": "Bot"}, False),
    ],
)
def test_command_marker_is_not_user_forgeable(user, terminal):
    control, gh, _ = command_setup("/ci cancel")
    gh.page(COMMENTS, [{"user": user, "body": MARKER, "id": 66}])
    control.command()
    assert bool(gh.writes(COMMENTS)) is not terminal


def test_paginated_terminal_marker_and_reaction():
    for path, entry in (
        (COMMENTS, {"user": BOT, "body": MARKER, "id": 66}),
        (REACTIONS, {"user": BOT, "content": "rocket"}),
    ):
        control, gh, _ = command_setup()
        gh.page(path, [{"user": USER, "body": "hello", "content": "eyes"}] * 100)
        gh.page(path, [entry], page=2)
        control.command()
        assert not gh.writes(COMMENTS)


def test_malformed_untrusted_comment_gets_marked_help_without_authorizing():
    control, gh, _ = command_setup("/ci launch", "outsider")
    control.command()
    assert MARKER in reply(gh)
    assert "/ci run --allow-stale" in reply(gh)
    assert reactions(gh) == ["eyes", "-1"]
    assert not any("/collaborators/" in c[1] for c in gh.calls)


def test_untrusted_command_denial_explains_authorization():
    control, gh, _ = command_setup("/ci run", "outsider")
    control.command()
    assert "authorized" in reply(gh)
    assert MARKER in reply(gh)
    assert reactions(gh) == ["eyes", "-1"]


def test_unrelated_comment_does_not_call_github():
    control, gh, _ = command_setup("hello")
    control.command()
    assert gh.calls == []


@pytest.mark.parametrize(
    "status", ["queued", "in_progress", "pending", "waiting", "requested"]
)
def test_run_already_active(status):
    control, gh, _ = command_setup(existing=[run(status=status, conclusion=None)])
    control.command()
    assert "already running" in reply(gh).lower()
    assert run()["html_url"] in reply(gh)
    assert not states(gh) and not gh.writes(DISPATCH)


@pytest.mark.parametrize("login", ["author", "trusted"])
def test_completed_run_blocks_nonwriters_including_trusted_list(login):
    control, gh, _ = command_setup(login=login, existing=[run()])
    control.command()
    assert "already tested" in reply(gh).lower()
    assert run()["html_url"] in reply(gh)
    assert "/ci retry" in reply(gh)
    assert "new commit" in reply(gh)
    assert reactions(gh) == ["eyes", "-1"]
    assert not gh.writes(DISPATCH)
    assert len([c for c in gh.calls if c[1] == ROOT + "/pulls/7"]) == 2


def test_newly_granted_write_permission_can_retest_completed_head():
    control, gh, _ = command_setup(existing=[run()])
    gh.add(
        "GET",
        ROOT + "/collaborators/author/permission",
        {"permission": "read"},
        {"permission": "write"},
    )
    control.command()
    assert gh.writes(DISPATCH)
    assert states(gh) == ["pending"]
    assert reactions(gh)[-1] == "rocket"


def test_successful_dispatch_uses_default_ref_and_exact_inputs():
    control, gh, _ = command_setup(login="maintainer", value="write", existing=[run()])
    control.command()
    dispatch = gh.writes(DISPATCH)[0]
    assert dispatch[2] == {
        "ref": "main",
        "inputs": {
            "pr_number": "7",
            "head_sha": SHA,
            "requester": "maintainer",
            "comment_id": "42",
        },
    }
    status = gh.writes(f"/statuses/{SHA}")[0][2]
    assert status == {
        "state": "pending",
        "context": "PPU CI",
        "description": "Queued by @maintainer",
        "target_url": f"https://github.example/{REPO}/actions/runs/900/attempts/2",
    }
    assert gh.calls.index(gh.writes(f"/statuses/{SHA}")[0]) < gh.calls.index(dispatch)
    assert "PPU CI queued for " + SHA[:12] in reply(gh)
    assert run()["html_url"] in reply(gh)
    assert reactions(gh) == ["eyes", "rocket"]


def test_dispatch_poll_requires_exact_comment_id_and_accepts_timeout():
    control, gh, sleeps = command_setup()
    foreign = run(display_title=f"PPU PR #7 @ {SHA} by author (comment 43)")
    runs(gh, [], [foreign])
    control.command()
    assert "accepted" in reply(gh).lower()
    assert "/actions/workflows/ppu-pr-ci.yaml" in reply(gh)
    assert "pending" in reply(gh).lower()
    assert sum(sleeps) == 30 and set(sleeps) == {3}
    assert reactions(gh)[-1] == "rocket"
    assert states(gh) == ["pending"]


def test_dispatch_poll_finds_run_after_delayed_visibility():
    control, gh, sleeps = command_setup()
    runs(gh, [], [], [run(status="queued")])
    control.command()
    assert "queued for " + SHA[:12] in reply(gh)
    assert run()["html_url"] in reply(gh)
    assert sum(sleeps) <= 30


@pytest.mark.parametrize("allow", [False, True])
def test_stale_head_requires_explicit_override_and_warns(allow):
    body = "/ci run --allow-stale" if allow else "/ci run"
    control, gh, _ = command_setup(body)
    gh.add("GET", ROOT + f"/compare/release%2Fnext...{SHA}", {"behind_by": 3})
    control.command()
    assert bool(gh.writes(DISPATCH)) is allow
    assert "behind" in reply(gh).lower()
    assert "--allow-stale" in reply(gh) if not allow else "warning" in reply(gh).lower()


@pytest.mark.parametrize(
    "change",
    [
        {"head": {"sha": OLD}},
        {"state": "closed"},
        {"base": {"repo": {"full_name": "other/repo"}}},
        {"draft": True},
    ],
)
def test_dispatch_rechecks_head_and_live_authorization(change):
    control, gh, _ = command_setup()
    gh.add("GET", ROOT + "/pulls/7", PR, {**PR, **change})
    control.command()
    assert not gh.writes(DISPATCH) and not states(gh)
    assert reactions(gh)[-1] == "-1"


@pytest.mark.parametrize("code", [403, 422, 500])
def test_dispatch_http_failure_clears_pending_and_replies(code):
    control, gh, _ = command_setup()
    gh.add("POST", ROOT + DISPATCH, http_error(code))
    control.command()
    assert states(gh) == ["pending", "error"]
    assert "failed" in reply(gh).lower()
    assert reactions(gh)[-1] == "-1"


def test_unexpected_exception_reacts_confused_and_propagates():
    control, gh, _ = command_setup()
    gh.add("GET", ROOT + "/pulls/7", RuntimeError("unavailable"))
    with pytest.raises(RuntimeError, match="unavailable"):
        control.command()
    assert reactions(gh) == ["eyes", "confused"]
    assert not gh.writes(COMMENTS)


def test_reaction_api_failures_are_best_effort():
    control, gh, _ = command_setup("/ci cancel")
    gh.add(
        "GET", ROOT + REACTIONS, http_error(403), params={"per_page": 100, "page": 1}
    )
    gh.add("POST", ROOT + REACTIONS, http_error(403))
    control.command()
    assert "none" in reply(gh).lower()


@pytest.mark.parametrize(
    "status", ["queued", "in_progress", "pending", "waiting", "requested"]
)
def test_cancel_all_active_heads_writes_terminal_status_on_each_title_sha(status):
    control, gh, _ = command_setup(
        "/ci cancel",
        login="maintainer",
        value="write",
        existing=[
            run(101, status=status, conclusion=None),
            run(102, sha=OLD, status=status, conclusion=None),
            run(103),
        ],
    )
    gh.add("POST", ROOT + f"/statuses/{OLD}", {})
    for ident in (101, 102):
        gh.add("POST", ROOT + f"/actions/runs/{ident}/cancel", None)
    control.command()
    assert len(gh.writes("/cancel")) == 2
    assert "2" in reply(gh)
    assert run(101)["html_url"] in reply(gh) and run(102)["html_url"] in reply(gh)
    statuses = [c for c in gh.calls if "/statuses/" in c[1]]
    assert {c[1] for c in statuses} == {
        ROOT + f"/statuses/{SHA}",
        ROOT + f"/statuses/{OLD}",
    }
    assert len(statuses) == 2
    for ident, sha in ((101, SHA), (102, OLD)):
        status = gh.writes(f"/statuses/{sha}")[0]
        assert status[2] == {
            "state": "error",
            "context": "PPU CI",
            "description": "Cancelled by @maintainer",
            "target_url": control.execution_url,
        }
        cancel = gh.writes(f"/actions/runs/{ident}/cancel")[0]
        assert gh.calls.index(cancel) < gh.calls.index(status)


@pytest.mark.parametrize("code", [403, 409, 500])
def test_rejected_cancellation_does_not_write_cancelled_status(code):
    control, gh, _ = command_setup("/ci cancel", existing=[run(status="queued")])
    gh.add("POST", ROOT + "/actions/runs/100/cancel", http_error(code))
    with pytest.raises(HTTPError):
        control.command()
    assert not states(gh)
    assert reactions(gh)[-1] == "confused"


def test_cancellation_status_failure_is_not_reported_as_success():
    control, gh, _ = command_setup("/ci cancel", existing=[run(status="queued")])
    gh.add("POST", ROOT + "/actions/runs/100/cancel", None)
    gh.add("POST", ROOT + f"/statuses/{SHA}", http_error(403))
    with pytest.raises(HTTPError):
        control.command()
    assert states(gh) == ["error"]
    assert not gh.writes(COMMENTS)
    assert reactions(gh)[-1] == "confused"


def retry_setup(existing=None, jobs=None, artifacts=None):
    control, gh, sleeps = command_setup("/ci retry", existing=existing or [run()])
    gh.page("/actions/runs/100/jobs", jobs or [], "jobs", filter="latest")
    gh.page("/actions/runs/100/artifacts", artifacts or [], "artifacts")
    gh.add("POST", ROOT + "/actions/runs/100/rerun-failed-jobs", None)
    gh.add("POST", ROOT + "/actions/runs/100/rerun", None)
    return control, gh, sleeps


@pytest.mark.parametrize(
    "existing,hint",
    [
        ([], "/ci run"),
        ([run(sha=OLD)], "/ci run"),
        ([run(conclusion="success")], "nothing to rerun"),
    ],
)
def test_retry_absent_or_successful_current_head(existing, hint):
    control, gh, _ = command_setup("/ci retry", existing=existing)
    control.command()
    assert hint in reply(gh).lower()
    assert not states(gh)
    assert not gh.writes(DISPATCH)


@pytest.mark.parametrize(
    "status", ["queued", "in_progress", "pending", "waiting", "requested"]
)
def test_retry_active_run_does_not_rerun_or_change_status(status):
    control, gh, _ = retry_setup(existing=[run(status=status, conclusion=None)])
    control.command()
    assert "already running" in reply(gh).lower()
    assert run()["html_url"] in reply(gh)
    assert not states(gh)
    assert not gh.writes("/rerun-failed-jobs")
    assert not gh.writes("/rerun")
    assert not gh.writes(DISPATCH)


@pytest.mark.parametrize(
    "jobs,artifacts,allowed",
    [
        ([], [], True),
        ([{"name": "PPU wheel build", "conclusion": "failure"}], [], True),
        ([{"name": "PPU wheel build", "conclusion": "success"}], [], False),
        ([{"name": "ppu / PPU wheel build", "conclusion": "success"}], [], False),
        (
            [{"name": "ppu / PPU wheel build", "conclusion": "success"}],
            [{"name": "ppu-wheels-100", "expired": True}],
            False,
        ),
        (
            [{"name": "ppu / PPU wheel build", "conclusion": "success"}],
            [{"name": "ppu-wheels-100", "expired": False}],
            True,
        ),
        (
            [{"name": "PPU wheel build", "conclusion": "success"}],
            [{"name": "ppu-wheels-99", "expired": False}],
            False,
        ),
    ],
)
def test_retry_failed_run_requires_preserved_successful_build_artifact(
    jobs, artifacts, allowed
):
    control, gh, _ = retry_setup(jobs=jobs, artifacts=artifacts)
    control.command()
    assert bool(gh.writes("/rerun-failed-jobs")) is allowed
    assert not any("/compare/" in c[1] for c in gh.calls)
    if allowed:
        assert states(gh) == ["pending"]
        assert (
            gh.writes(f"/statuses/{SHA}")[0][2]["description"]
            == "Retry requested by @author"
        )
        assert run()["html_url"] + "/attempts/3" in reply(gh)
    else:
        assert "/ci run" in reply(gh)
        assert not states(gh)


@pytest.mark.parametrize(
    "code,fallback", [(400, True), (403, True), (422, True), (500, False), (503, False)]
)
def test_retry_falls_back_only_on_client_errors(code, fallback):
    control, gh, _ = retry_setup()
    gh.add("POST", ROOT + "/actions/runs/100/rerun-failed-jobs", http_error(code))
    control.command()
    assert bool(gh.writes("/rerun")) is fallback
    assert states(gh) == (["pending"] if fallback else ["pending", "error"])
    assert reactions(gh)[-1] == ("rocket" if fallback else "-1")


def test_retry_rejected_fallback_clears_pending():
    control, gh, _ = retry_setup()
    gh.add("POST", ROOT + "/actions/runs/100/rerun-failed-jobs", http_error(422))
    gh.add("POST", ROOT + "/actions/runs/100/rerun", http_error(403))
    control.command()
    assert states(gh) == ["pending", "error"]
    assert "failed" in reply(gh).lower()


def test_retry_uses_newest_run_and_paginates_jobs_and_artifacts():
    control, gh, _ = retry_setup(existing=[run(99), run(100)])
    gh.page(
        "/actions/runs/100/jobs",
        [{"name": "irrelevant", "conclusion": "success"}] * 100,
        "jobs",
        filter="latest",
    )
    gh.page(
        "/actions/runs/100/jobs",
        [{"name": "ppu / PPU wheel build", "conclusion": "success"}],
        "jobs",
        page=2,
        filter="latest",
    )
    gh.page(
        "/actions/runs/100/artifacts",
        [{"name": "wrong", "expired": False}] * 100,
        "artifacts",
    )
    gh.page(
        "/actions/runs/100/artifacts",
        [{"name": "ppu-wheels-100", "expired": False}],
        "artifacts",
        page=2,
    )
    control.command()
    assert len(gh.writes("/rerun-failed-jobs")) == 1
    assert not any("/actions/runs/99/" in c[1] for c in gh.calls)


INPUTS = {"pr_number": "7", "head_sha": SHA, "requester": "author", "comment_id": "42"}


def executor_setup(inputs=None, needs=None):
    control, gh, sleeps = make_controller(
        {"inputs": INPUTS if inputs is None else inputs},
        {
            "NEEDS": json.dumps(
                needs
                or {
                    "validate": {"result": "success"},
                    "cpu": {"result": "skipped"},
                    "ppu": {"result": "success"},
                }
            ),
        },
    )
    gh.add("GET", ROOT + "/pulls/7", PR)
    gh.page(
        "/pulls/7/files",
        [{"filename": "vllm_sail/platform.py", "status": "modified"}],
    )
    permission(gh)
    gh.add("POST", ROOT + f"/statuses/{SHA}", {})
    gh.page(COMMENTS, [])
    gh.add("POST", ROOT + COMMENTS, {})
    gh.add("GET", ROOT, {"default_branch": "main"})
    gh.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    return control, gh, sleeps


@pytest.mark.parametrize(
    "field,value",
    [
        ("pr_number", "0"),
        ("pr_number", "-1"),
        ("pr_number", 7),
        ("pr_number", "7/../../issues"),
        ("pr_number", "7\n"),
        ("head_sha", SHA.upper()),
        ("head_sha", "a" * 39),
        ("head_sha", SHA + "\n"),
        ("comment_id", "0"),
        ("comment_id", "42?evil"),
        ("requester", "../../bad"),
        ("requester", "-bad"),
        ("requester", "x" * 40),
        ("requester", "user\n"),
        ("requester", ""),
    ],
)
@pytest.mark.parametrize("mode", ["validate", "report"])
def test_executor_rejects_malformed_inputs_before_any_api(field, value, mode):
    control, gh, _ = executor_setup({**INPUTS, field: value})
    with pytest.raises(module().Rejected):
        getattr(control, mode)()
    assert gh.calls == []


def test_validate_sets_running_for_expected_sha_and_attempt():
    control, gh, _ = executor_setup()
    control.validate()
    status = gh.writes(f"/statuses/{SHA}")[0][2]
    assert status["state"] == "pending"
    assert status["context"] == "PPU CI"
    assert status["description"] == "Running (attempt 2)"
    assert status["target_url"].endswith("/900/attempts/2")
    assert all(c[0] == "GET" or "/statuses/" in c[1] for c in gh.calls)


@pytest.mark.parametrize(
    "change",
    [
        {"head": {"sha": OLD}},
        {"state": "closed"},
        {"draft": True},
        {"base": {"repo": {"full_name": "wrong/repo"}}},
        {"labels": []},
    ],
)
def test_validate_fails_for_changed_head_closed_or_revoked_authorization(change):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, **change})
    gh.add(
        "POST",
        "/graphql",
        {"data": {"repository": {"pullRequest": {"reviewDecision": None}}}},
    )
    with pytest.raises(module().Rejected):
        control.validate()
    assert not states(gh)


@pytest.mark.parametrize(
    "validate,run_cpu,cpu,ppu,state,description",
    [
        ("success", "false", "skipped", "success", "success", "Passed"),
        ("success", "true", "success", "success", "success", "Passed"),
        ("failure", "false", "skipped", "skipped", "failure", "validate failed"),
        ("skipped", "false", "skipped", "success", "failure", "validate failed"),
        ("success", "false", "skipped", "failure", "failure", "ppu failed"),
        ("success", "false", "skipped", "skipped", "failure", "ppu failed"),
        ("success", "false", "skipped", None, "failure", "ppu failed"),
        ("success", "false", "success", "success", "failure", "cpu failed"),
        ("success", "false", "failure", "success", "failure", "cpu failed"),
        ("success", "true", "failure", "success", "failure", "cpu failed"),
        ("success", "true", "skipped", "success", "failure", "cpu failed"),
        ("success", "true", None, "success", "failure", "cpu failed"),
        ("cancelled", "false", "skipped", "skipped", "error", "Cancelled"),
        ("failure", "false", "skipped", "cancelled", "error", "Cancelled"),
        ("success", "true", "cancelled", "success", "error", "Cancelled"),
    ],
)
def test_report_mapping_and_finishes_old_sha_without_reauthorization(
    validate, run_cpu, cpu, ppu, state, description
):
    control, gh, _ = executor_setup(
        needs={
            "validate": {"result": validate, "outputs": {"run_cpu": run_cpu}},
            "cpu": {"result": cpu},
            "ppu": {"result": ppu},
        }
    )
    control.report()
    status = gh.writes(f"/statuses/{SHA}")[0][2]
    assert status["state"] == state
    assert status["context"] == "PPU CI"
    assert status["description"] == f"{description} (attempt 2)"
    assert status["target_url"].endswith("/900/attempts/2")
    assert MARKER in reply(gh)
    assert status["description"] in reply(gh) and status["target_url"] in reply(gh)
    assert not any("/pulls/" in c[1] or "/collaborators/" in c[1] for c in gh.calls)


@pytest.mark.parametrize(
    "cpu,ppu,state,description",
    [
        ("skipped", "success", "success", "Passed (upstream reuse only)"),
        ("skipped", "failure", "failure", "ppu failed"),
        ("skipped", "skipped", "failure", "ppu failed"),
        ("skipped", "cancelled", "error", "Cancelled"),
        ("failure", "success", "failure", "cpu failed"),
        ("success", "success", "failure", "cpu failed"),
    ],
)
def test_report_upstream_reuse_only_requires_ppu_success(cpu, ppu, state, description):
    control, gh, _ = executor_setup(
        needs={
            "validate": {
                "result": "success",
                "outputs": {"upstream_reuse_only": "true", "run_cpu": "false"},
            },
            "cpu": {"result": cpu},
            "ppu": {"result": ppu},
        }
    )
    control.report()
    status = gh.writes(f"/statuses/{SHA}")[0][2]
    assert status["state"] == state
    assert description in status["description"]


@pytest.mark.parametrize("intervening_list_503", [False, True])
def test_run_supersedes_prior_sha_active_runs_only_after_admitted_launch(
    intervening_list_503,
):
    queued_old = run(799, sha=OLD, status="queued", conclusion=None)
    running_old = run(800, sha="d" * 40, status="in_progress", conclusion=None)
    done_old = run(798, sha="e" * 40, status="completed", conclusion="success")
    new_queued = run(901, sha=SHA, status="queued", conclusion=None)
    control, gh, _ = command_setup(existing=[running_old, queued_old, done_old])
    # 800 cancel hits two 503s before succeeding, AND status POST hits one 503 even after
    # new run 901 is visible on poll 1 and poll 2's run-list GET itself fails with 503.
    gh.add(
        "POST", ROOT + "/actions/runs/800/cancel", http_error(503), http_error(503), {}
    )
    gh.add("POST", ROOT + "/actions/runs/799/cancel", http_error(409))
    gh.add("POST", ROOT + f"/statuses/{'d' * 40}", http_error(503), {})
    snapshot = {"workflow_runs": [new_queued, running_old, queued_old]}
    gh.add(
        "GET",
        ROOT + RUNS,
        {"workflow_runs": [running_old, queued_old, done_old]},
        snapshot,
        http_error(503) if intervening_list_503 else snapshot,
        {"workflow_runs": [new_queued]},
        params={
            "event": "workflow_dispatch",
            "created": ">=2026-10-01",
            "per_page": 100,
            "page": 1,
        },
    )
    control.command()
    dispatch_idx = gh.calls.index(gh.writes(DISPATCH)[0])
    cancel_800_calls = gh.writes("/actions/runs/800/cancel")
    assert len(cancel_800_calls) == 3
    assert gh.calls.index(cancel_800_calls[0]) > dispatch_idx
    assert not gh.writes("/actions/runs/798/cancel")
    assert not gh.writes(f"/statuses/{OLD}")
    status_d_calls = gh.writes(f"/statuses/{'d' * 40}")
    assert len(status_d_calls) == 2
    sup_status = status_d_calls[-1][2]
    assert sup_status["state"] == "error"
    assert sup_status["description"] == f"Cancelled (superseded by {SHA[:12]})"
    assert f"PPU CI queued for {SHA[:12]}: {new_queued['html_url']}" in reply(gh)
    assert states(gh) == ["pending"]


def test_run_supersede_drops_pending_cancel_when_poll_observes_completion():
    running_old = run(800, sha=OLD, status="in_progress", conclusion=None)
    completed_old = run(800, sha=OLD, status="completed", conclusion="success")
    new_queued = run(901, sha=SHA, status="queued", conclusion=None)
    control, gh, sleeps = command_setup(existing=[running_old])
    gh.add("POST", ROOT + "/actions/runs/800/cancel", http_error(503))
    runs(
        gh,
        [running_old],
        [new_queued, completed_old],
    )
    control.command()
    assert len(gh.writes("/actions/runs/800/cancel")) == 1
    assert not gh.writes(f"/statuses/{OLD}")
    assert len(sleeps) == 1
    assert f"PPU CI queued for {SHA[:12]}: {new_queued['html_url']}" in reply(gh)


@pytest.mark.parametrize("failure_mode", ["behind", "launch_http_500"])
def test_rejected_or_failed_run_never_cancels_existing_prior_sha_run(failure_mode):
    running_old = run(800, sha=OLD, status="in_progress", conclusion=None)
    control, gh, _ = command_setup(existing=[running_old])
    if failure_mode == "behind":
        gh.add("GET", ROOT + f"/compare/release%2Fnext...{SHA}", {"behind_by": 2})
    else:
        gh.add("POST", ROOT + DISPATCH, http_error(500))
    control.command()
    assert not gh.writes("/actions/runs/800/cancel")
    assert not gh.writes(f"/statuses/{OLD}")
    assert states(gh) == ([] if failure_mode == "behind" else ["pending", "error"])


@pytest.mark.parametrize(
    "run_cpu,cpu,ppu,state,description",
    [
        (
            "false",
            "skipped",
            "success",
            "success",
            "Passed (PPU skipped: no PPU-impacting changes)",
        ),
        ("false", "failure", "success", "failure", "cpu failed"),
        ("false", "skipped", "failure", "failure", "ppu failed"),
        ("false", "skipped", "skipped", "failure", "ppu failed"),
        ("false", "skipped", "cancelled", "error", "Cancelled"),
        (
            "true",
            "success",
            "success",
            "success",
            "Passed (PPU skipped: no PPU-impacting changes)",
        ),
        ("true", "failure", "success", "failure", "cpu failed"),
        ("true", "skipped", "success", "failure", "cpu failed"),
        ("true", "cancelled", "success", "error", "Cancelled"),
    ],
)
def test_report_docs_only_execution_enforces_expected_cpu_and_ppu_results(
    run_cpu, cpu, ppu, state, description
):
    control, gh, _ = executor_setup(
        needs={
            "validate": {
                "result": "success",
                "outputs": {"skip_ppu": "true", "run_cpu": run_cpu},
            },
            "cpu": {"result": cpu},
            "ppu": {"result": ppu},
        }
    )
    control.report()
    status = gh.writes(f"/statuses/{SHA}")[0][2]
    assert status["state"] == state
    assert status["description"] == f"{description} (attempt 2)"
    assert status["description"] in reply(gh)


@pytest.mark.parametrize(
    "base_ref,expected_run_cpu",
    [("main", "false"), ("master", "false"), ("releases/v0.34.0", "true")],
)
def test_validate_sets_run_cpu_only_for_non_default_base_branches(
    base_ref, expected_run_cpu, github_output
):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "base": {**PR["base"], "ref": base_ref}})
    gh.page(
        "/pulls/7/files",
        [{"filename": "tests/ut/test_ppu_ci_command.py", "status": "modified"}],
    )
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "true"
    assert outputs["run_cpu"] == expected_run_cpu


@pytest.mark.parametrize("owner,patch", [(BOT, True), (USER, False)])
def test_report_updates_only_bot_owned_command_comment(owner, patch):
    control, gh, _ = executor_setup()
    gh.page(COMMENTS, [{"id": 66, "body": MARKER, "user": owner}])
    gh.add("PATCH", ROOT + "/issues/comments/66", {})
    control.report()
    assert bool(gh.writes("/issues/comments/66")) is patch
    assert bool(gh.writes(COMMENTS)) is not patch


@pytest.mark.parametrize("where", ["list", "post", "patch"])
def test_report_comment_failure_is_best_effort_after_status(where):
    control, gh, _ = executor_setup()
    if where == "list":
        gh.add(
            "GET", ROOT + COMMENTS, http_error(403), params={"per_page": 100, "page": 1}
        )
    elif where == "post":
        gh.add("POST", ROOT + COMMENTS, http_error(403))
    else:
        gh.page(COMMENTS, [{"id": 66, "body": MARKER, "user": BOT}])
        gh.add("PATCH", ROOT + "/issues/comments/66", http_error(403))
    control.report()
    assert states(gh) == ["success"]


def test_report_status_error_must_fail_job():
    control, gh, _ = executor_setup()
    gh.add("POST", ROOT + f"/statuses/{SHA}", http_error(403))
    with pytest.raises(HTTPError):
        control.report()
    assert not gh.writes(COMMENTS)


def test_cli_reads_event_inputs_and_reports_validation_failure(tmp_path):
    event_path = tmp_path / "event.json"
    summary = tmp_path / "summary.txt"
    event_path.write_text(json.dumps({"inputs": {**INPUTS, "head_sha": "bad"}}))
    env = {
        **ENV,
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    assert module().main(["validate"], env=env, github=FakeGitHub()) == 1
    assert "validation failed" in summary.read_text().lower()
    assert "head_sha" in summary.read_text()


@pytest.mark.parametrize("mode", ["validate", "report", "command", "preview"])
def test_cli_modes_use_injected_client_and_environment(tmp_path, mode):
    if mode in {"validate", "report"}:
        control, gh, _ = executor_setup()
    elif mode == "preview":
        control, gh, _, _ = preview_setup()
    else:
        control, gh, _ = make_controller({"action": "ignored"})
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(control.event))
    env = {**control.env, "GITHUB_EVENT_PATH": str(event_path)}
    assert module().main([mode], env=env, github=gh, sleep=lambda _: None) == 0


def test_cli_module_starts_without_torch_or_vllm(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    event_path = tmp_path / "event.json"
    event_path.write_text('{"action":"ignored"}')
    code = (
        "import runpy,sys; "
        "sys.modules.update({k:None for k in ('torch','vllm','vllm_sail')}); "
        "sys.argv=['ppu_ci_command','command']; "
        "runpy.run_module('scripts.ci.ppu_ci_command',run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            **ENV,
            "GITHUB_TOKEN": "fixture",
            "GITHUB_EVENT_PATH": str(event_path),
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_pr_review_latest_is_submission_time_not_review_creation_id():
    control, gh, _ = make_controller()
    permission(gh)
    gh.add(
        "POST",
        "/graphql",
        {"data": {"repository": {"pullRequest": {"reviewDecision": "APPROVED"}}}},
    )
    gh.page(
        "/pulls/7/reviews",
        [
            {
                **review(1, "trusted", "CHANGES_REQUESTED"),
                "submitted_at": "2026-10-03T12:00:00Z",
            },
            {
                **review(2, "trusted", "APPROVED"),
                "submitted_at": "2026-10-02T12:00:00Z",
            },
        ],
    )
    with pytest.raises(module().Rejected):
        control.authorize({**PR, "labels": []}, "author")


def test_dispatch_poll_stops_after_slow_lookup_and_still_accepts(monkeypatch):
    control, gh, sleeps = command_setup()
    clock = iter([0, 0, 31])
    monkeypatch.setattr(module().time, "monotonic", lambda: next(clock))
    control.command()
    assert sleeps == [3]
    assert "accepted" in reply(gh).lower()
    assert reactions(gh)[-1] == "rocket"


def test_pr_review_approval_and_comment_are_paginated():
    control, gh, _ = make_controller()
    permission(gh)
    gh.add(
        "POST",
        "/graphql",
        {"data": {"repository": {"pullRequest": {"reviewDecision": "APPROVED"}}}},
    )
    gh.page("/pulls/7/reviews", [review(i, "trusted", "COMMENTED") for i in range(100)])
    gh.page("/pulls/7/reviews", [review(101, "trusted", "APPROVED")], page=2)
    assert control.authorize({**PR, "labels": []}, "author") is False
    assert any(c[3].get("page") == 2 for c in gh.calls)


def test_permission_revoked_between_run_checks_cannot_retest_completed_head():
    control, gh, _ = command_setup(value="write", existing=[run()])
    gh.add(
        "GET",
        ROOT + "/collaborators/author/permission",
        {"permission": "write"},
        {"permission": "read"},
    )
    control.command()
    assert "write permission" in reply(gh)
    assert not gh.writes(DISPATCH)


def test_accepted_dispatch_lookup_failure_does_not_clear_pending():
    control, gh, _ = command_setup()
    gh.add(
        "GET",
        ROOT + RUNS,
        {"workflow_runs": []},
        http_error(503),
        params={
            "event": "workflow_dispatch",
            "created": ">=2026-10-01",
            "per_page": 100,
            "page": 1,
        },
    )
    control.command()
    assert "accepted" in reply(gh).lower()
    assert states(gh) == ["pending"]
    assert reactions(gh)[-1] == "rocket"


def test_dispatch_network_failure_marks_error_and_reraises():
    control, gh, _ = command_setup()
    gh.add("POST", ROOT + DISPATCH, OSError("network offline"))
    with pytest.raises(OSError, match="network offline"):
        control.command()
    assert states(gh) == ["pending", "error"]
    assert reactions(gh)[-1] == "confused"


def test_pending_status_failure_prevents_dispatch():
    control, gh, _ = command_setup()
    gh.add("POST", ROOT + f"/statuses/{SHA}", http_error(403))
    with pytest.raises(HTTPError):
        control.command()
    assert not gh.writes(DISPATCH)
    assert reactions(gh)[-1] == "confused"


def test_reply_failure_is_unexpected_and_retriable():
    control, gh, _ = command_setup("/ci cancel")
    gh.add("POST", ROOT + COMMENTS, http_error(503))
    with pytest.raises(HTTPError):
        control.command()
    assert reactions(gh) == ["eyes", "confused"]


def test_report_uses_older_input_sha_even_when_pr_has_moved():
    control, gh, _ = executor_setup({**INPUTS, "head_sha": OLD})
    gh.add("POST", ROOT + f"/statuses/{OLD}", {})
    control.report()
    assert gh.writes(f"/statuses/{OLD}")[0][2]["state"] == "success"
    assert not states(gh)


@pytest.mark.parametrize("field", list(INPUTS))
def test_missing_inputs_rejected_without_api(field):
    inputs = {k: v for k, v in INPUTS.items() if k != field}
    control, gh, _ = executor_setup(inputs)
    with pytest.raises(module().Rejected, match=field):
        control.validate()
    assert gh.calls == []


@pytest.mark.parametrize("needs", ["not json", "[]", "null", '{"ppu": null}'])
def test_report_malformed_needs_fails_without_success_status(needs):
    control, gh, _ = executor_setup()
    control.env["NEEDS"] = needs
    with pytest.raises((ValueError, AttributeError)):
        control.report()
    assert not states(gh)


def test_client_empty_response_and_http_errors(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b""))
    gh = module().GitHub("fixture")
    assert gh.request("POST", "/dispatch", {}) is None

    def fail(*args, **kwargs):
        raise http_error(500)

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(HTTPError):
        gh.request("POST", "/dispatch", {})


def test_client_requests_and_decompresses_gzip_responses(monkeypatch):
    seen = []

    class GzipResponse(io.BytesIO):
        def __init__(self, payload: bytes):
            super().__init__(gzip.compress(payload))
            self.headers = http.client.HTTPMessage()
            self.headers["Content-Encoding"] = "gzip"

    def open_request(request, timeout):
        seen.append(request)
        if request.full_url.endswith("/empty"):
            return GzipResponse(b"")
        return GzipResponse(json.dumps({"ok": True}).encode())

    monkeypatch.setattr("urllib.request.urlopen", open_request)
    gh = module().GitHub("fixture", sleep=lambda _: None)
    assert gh.request("GET", "/runs") == {"ok": True}
    assert seen[-1].get_header("Accept-encoding") == "gzip"
    assert gh.request("GET", "/empty") is None


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: http.client.IncompleteRead(b"partial", 42),
        lambda: EOFError("truncated gzip"),
        lambda: ConnectionResetError("peer reset"),
        lambda: URLError("transient error"),
    ],
)
def test_client_get_retries_transient_transport_errors(monkeypatch, exc_factory):
    calls, sleeps = 0, []

    def open_request(request, timeout):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise exc_factory()
        return io.BytesIO(b'{"recovered":true}')

    monkeypatch.setattr("urllib.request.urlopen", open_request)
    gh = module().GitHub("fixture", sleep=sleeps.append)
    assert gh.request("GET", "/runs") == {"recovered": True}
    assert calls == 3
    assert sleeps == [0.5, 1.0]


def test_client_get_raises_after_exhausting_retries(monkeypatch):
    calls, sleeps = 0, []

    def fail(request, timeout):
        nonlocal calls
        calls += 1
        raise http.client.IncompleteRead(b"part", 10)

    monkeypatch.setattr("urllib.request.urlopen", fail)
    gh = module().GitHub("fixture", sleep=sleeps.append)
    with pytest.raises(http.client.IncompleteRead):
        gh.request("GET", "/runs")
    assert calls == 3
    assert sleeps == [0.5, 1.0]


def test_client_never_retries_post_or_http_errors(monkeypatch):
    calls, sleeps = 0, []

    def fail_incomplete(request, timeout):
        nonlocal calls
        calls += 1
        raise http.client.IncompleteRead(b"part", 10)

    monkeypatch.setattr("urllib.request.urlopen", fail_incomplete)
    gh = module().GitHub("fixture", sleep=sleeps.append)
    with pytest.raises(http.client.IncompleteRead):
        gh.request("POST", "/dispatch", {})
    assert calls == 1
    assert sleeps == []

    calls = 0

    def fail_http(request, timeout):
        nonlocal calls
        calls += 1
        raise http_error(404)

    monkeypatch.setattr("urllib.request.urlopen", fail_http)
    with pytest.raises(HTTPError) as exc_info:
        gh.request("GET", "/missing")
    assert exc_info.value.code == 404
    assert calls == 1
    assert sleeps == []


def test_cli_uses_env_transport_and_propagates_report_status_error(
    tmp_path, monkeypatch
):
    control, gh, _ = executor_setup()
    path = tmp_path / "event.json"
    path.write_text(json.dumps(control.event))
    constructed = []

    def client(token, api):
        constructed.append((token, api))
        return gh

    monkeypatch.setattr(module(), "GitHub", client)
    gh.add("POST", ROOT + f"/statuses/{SHA}", http_error(403))
    env = {
        **control.env,
        "GITHUB_TOKEN": "fixture",
        "GITHUB_API_URL": "https://host/api/v3",
        "GITHUB_EVENT_PATH": str(path),
    }
    with pytest.raises(HTTPError):
        module().main(["report"], env=env)
    assert constructed == [("fixture", "https://host/api/v3")]


def test_cli_real_module_validation_exit_and_summary_without_device_imports(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    path, summary = tmp_path / "event.json", tmp_path / "summary.txt"
    path.write_text(json.dumps({"inputs": {**INPUTS, "head_sha": "bad"}}))
    code = (
        "import runpy,sys; "
        "sys.modules.update({k:None for k in ('torch','vllm','vllm_sail')}); "
        "sys.argv=['ppu_ci_command','validate']; "
        "runpy.run_module('scripts.ci.ppu_ci_command',run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            **ENV,
            "GITHUB_TOKEN": "fixture",
            "GITHUB_EVENT_PATH": str(path),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "head_sha" in summary.read_text()
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ci.ppu_ci_command", "--help"],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0 and "command,validate,report,preview" in result.stdout


def test_native_retry_can_reuse_successful_validate_and_report_new_attempt():
    jobs = [
        {"name": "validate", "conclusion": "success"},
        {"name": "ppu / PPU wheel build", "conclusion": "success"},
        {"name": "ppu / PPU operator tests", "conclusion": "failure"},
    ]
    control, gh, _ = retry_setup(
        jobs=jobs, artifacts=[{"name": "ppu-wheels-100", "expired": False}]
    )
    control.command()
    assert len(gh.writes("/rerun-failed-jobs")) == 1
    assert not gh.writes("/rerun")
    # Model reused validate success; real dependency scheduling needs remote proof.
    control.event = {"inputs": INPUTS}
    control.env.update(
        GITHUB_RUN_ID="100",
        GITHUB_RUN_ATTEMPT="3",
        NEEDS=json.dumps(
            {
                "validate": {"result": "success"},
                "cpu": {"result": "skipped"},
                "ppu": {"result": "success"},
            }
        ),
    )
    calls_before_report = len(gh.calls)
    control.report()
    assert states(gh) == ["pending", "success"]
    assert "attempt 3" in reply(gh)
    assert run()["html_url"] + "/attempts/3" in reply(gh)
    assert not any("/pulls/" in c[1] for c in gh.calls[calls_before_report:])


def test_author_association_never_grants_authority():
    control, gh, _ = command_setup(login="outsider")
    control.event["comment"]["author_association"] = "OWNER"
    control.command()
    assert reactions(gh)[-1] == "-1"
    assert not gh.writes(DISPATCH)


@pytest.mark.parametrize("filename", ["ppu_ci_command.py", "ppu_ci_plan.py"])
def test_stdlib_only_python310_syntax_and_physical_line_budget(filename):
    import ast
    import sys
    from pathlib import Path

    source = Path(module().__file__).with_name(filename).read_text()
    assert len(source.splitlines()) <= 700
    tree = ast.parse(source, feature_version=(3, 10))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] in sys.stdlib_module_names
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            if filename == "ppu_ci_command.py" and node.module == "scripts.ci":
                assert [alias.name for alias in node.names] == ["ppu_ci_plan"]
            elif (
                filename == "ppu_ci_command.py"
                and node.module == "scripts.ci.ppu_wheel_manifest"
            ):
                assert [alias.name for alias in node.names] == ["NATIVE_INPUTS"]
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names


@pytest.mark.parametrize(
    "files",
    [
        [{"filename": "docs/guide.md", "status": "modified"}],
        [{"filename": "README.md", "status": "modified"}],
        [
            {"filename": ".github/release.yml", "status": "added"},
            {
                "filename": ".agents/skills/vllm-sail-release-notes/SKILL.md",
                "status": "added",
            },
        ],
        [{"filename": "vllm_sail/patch/README.md", "status": "modified"}],
        [
            {
                "filename": ".github/workflows/publish-public-wiki.yaml",
                "status": "modified",
            },
            {"filename": "scripts/ci/public_docs.py", "status": "modified"},
            {"filename": "tests/ut/test_public_docs.py", "status": "modified"},
        ],
        [
            {"filename": "tools/render_env_docs.py", "status": "modified"},
            {
                "filename": "docs/user_guide/environment_variables.md",
                "status": "modified",
            },
        ],
        [
            {"filename": "tests/e2e/models/_golden/.gitignore", "status": "modified"},
            {"filename": "tests/e2e/models/_golden/.gitkeep", "status": "modified"},
            {"filename": "tests/e2e/models/_reports/.gitignore", "status": "modified"},
            {"filename": "tests/e2e/perf/baselines/.gitignore", "status": "modified"},
            {"filename": "tests/e2e/perf/baselines/.gitkeep", "status": "modified"},
        ],
        [
            {
                "filename": ".github/workflows/recipe-validate.yaml",
                "status": "modified",
            },
        ],
        [
            {
                "filename": "tests/ut/fixtures/evalscope_1_14_1_gsm8k_report_v2.json",
                "status": "modified",
            },
            {"filename": "tests/ut/test_model_sanity_runner.py", "status": "modified"},
        ],
        [
            {"filename": "scripts/ci/ppu_notify_summary.py", "status": "modified"},
            {"filename": "scripts/ci/ppu_notify_nightly.py", "status": "modified"},
            {"filename": "tests/ut/test_ppu_notify_summary.py", "status": "modified"},
        ],
        [{"filename": ".github/ISSUE_TEMPLATE/bug_report.yml", "status": "modified"}],
        [{"filename": ".github/CODEOWNERS", "status": "modified"}],
        [{"filename": ".github/workflows/ut.yaml", "status": "modified"}],
        [{"filename": "tests/ppu/AUTHORING.md", "status": "modified"}],
        [{"filename": "tests/ppu/README.md", "status": "modified"}],
        [{"filename": "tests/upstream_reuse/README.md", "status": "modified"}],
        [{"filename": "THIRD_PARTY_NOTICES.md", "status": "modified"}],
        [{"filename": "LICENSES/PyTorch.txt", "status": "modified"}],
        [{"filename": "tests/ut/test_ppu_ops_pipeline.py", "status": "modified"}],
        [{"filename": "tests/ut/test_ppu_ops_runner.py", "status": "modified"}],
        [{"filename": "tests/ut/test_ppu_ops_select.py", "status": "modified"}],
        [{"filename": "tests/ut/test_ppu_pin_operator.py", "status": "modified"}],
        [
            {
                "filename": ".agents/skills/vllm-main-upgrade/SKILL.md",
                "status": "modified",
            }
        ],
        [
            {
                "filename": "docs/new.md",
                "previous_filename": "docs/old.md",
                "status": "renamed",
            }
        ],
    ],
)
def test_validate_skips_ppu_for_non_executable_changes(files, github_output, capsys):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": len(files)})
    gh.page("/pulls/7/files", files)
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs == {
        "pr_head_ref": "feature/ci",
        "run_cpu": "true",
        "skip_ppu": "true",
        "existing_build_run_id": "",
        "wheel_source_sha": "",
        "run_all_tests": "false",
        "changed_files": "",
        "upstream_reuse_only": "false",
    }
    assert not any(
        c[1] == ROOT + RUNS or "/artifacts" in c[1] or "/compare/" in c[1]
        for c in gh.calls
    )
    assert "mode=skip" in capsys.readouterr().out


@pytest.mark.parametrize(
    "filename,expected_skip",
    [
        ("docs/guide.md", "true"),
        ("tests/upstream_reuse/modules/kv_cache.json", "false"),
    ],
)
def test_validate_without_github_sha_degrades_safely(
    filename, expected_skip, github_output
):
    control, gh, _ = executor_setup()
    control.env.pop("GITHUB_SHA", None)
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": 1})
    gh.page("/pulls/7/files", [{"filename": filename, "status": "modified"}])
    gh.add(
        "GET",
        ROOT + f"/git/trees/{SHA}",
        {
            "truncated": False,
            "tree": [
                {
                    "path": "scripts/ci/ppu_upstream_reuse.sh",
                    "mode": "100755",
                    "type": "blob",
                    "sha": BLOB,
                }
            ],
        },
        params={"recursive": 1},
    )
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == expected_skip
    assert outputs["upstream_reuse_only"] == "false"
    assert outputs["pr_head_ref"] == "feature/ci"


@pytest.mark.parametrize(
    "files",
    [
        [
            {"filename": "docs/guide.md", "status": "modified"},
            {"filename": "vllm_sail/platform.py", "status": "modified"},
        ],
        [{"filename": ".github/workflows/release.yaml", "status": "modified"}],
        [
            {"filename": "tools/render_env_docs.py", "status": "modified"},
            {"filename": "vllm_sail/envs.py", "status": "modified"},
        ],
        [{"filename": "tests/e2e/test_model.py", "status": "modified"}],
        [{"filename": "tests/ut/test_ppu_recipe.py", "status": "modified"}],
        [{"filename": "scripts/ci/ppu_pin_operator.py", "status": "modified"}],
        [{"filename": "scripts/ci/ppu_pin_operator.json", "status": "modified"}],
        [
            {"filename": "scripts/ci/ppu_notify_summary.py", "status": "modified"},
            {"filename": "scripts/ci/ppu_recipe_runner.py", "status": "modified"},
        ],
        [
            {
                "filename": "benchmarks/kernels/benchmark_ep_scatters.py",
                "status": "modified",
            }
        ],
        [{"filename": "MANIFEST.in", "status": "modified"}],
        [{"filename": "requirements/ppu.txt", "status": "modified"}],
        [{"filename": "docs/new.md", "status": "renamed"}],
    ],
)
def test_validate_does_not_skip_ppu_for_executable_or_incomplete_changes(
    files, github_output
):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": len(files)})
    gh.page("/pulls/7/files", files)
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"


MALFORMED_PR_FILES = [
    {"filename": "docs/../csrc/kernel.cu", "status": "modified"},
    {"filename": "docs/\x00guide.md", "status": "modified"},
    {
        "filename": "docs/new.md",
        "previous_filename": "docs/../csrc/kernel.cu",
        "status": "renamed",
    },
]


@pytest.mark.parametrize("file", MALFORMED_PR_FILES)
def test_validate_does_not_skip_for_malformed_repository_paths(file, github_output):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": 1})
    gh.page("/pulls/7/files", [file])
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"


@pytest.mark.parametrize(
    "previous",
    ["csrc/kernel.cu", None, "", "docs/../csrc/kernel.cu", "docs/\x00old.md"],
)
def test_validate_does_not_skip_for_inconsistent_rename_metadata(
    previous, github_output
):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": 1})
    gh.page(
        "/pulls/7/files",
        [
            {
                "filename": "docs/new.md",
                "previous_filename": previous,
                "status": "modified",
            }
        ],
    )
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"


@pytest.mark.parametrize(
    "changed,files",
    [
        (0, []),
        (301, []),
        (2, [{"filename": "docs/guide.md", "status": "modified"}]),
    ],
)
def test_skip_detection_fails_closed_for_incomplete_file_inventory(
    changed, files, github_output
):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": changed})
    if 0 < changed <= 300:
        gh.page("/pulls/7/files", files)
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"


def test_skip_detection_api_failure_runs_ppu_instead(github_output, capsys):
    control, gh, _ = executor_setup()
    gh.page("/pulls/7/files", http_error(503))
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"
    assert "503" in capsys.readouterr().err


@pytest.mark.parametrize("status", ["renamed", "modified"])
def test_changed_paths_are_complete_rename_aware_and_cached(status):
    control, gh, _ = make_controller()
    files = [
        {
            "filename": "docs/new.md",
            "previous_filename": "docs/old.md",
            "status": status,
        }
    ]
    gh.add("GET", ROOT + "/pulls/7", PR)
    gh.page("/pulls/7/files", files)
    expected = ["docs/new.md", "docs/old.md"]
    assert control.changed_paths(PR, SHA) == expected
    assert control.changed_paths(PR, SHA) == expected
    assert len([c for c in gh.calls if c[1].endswith("/pulls/7/files")]) == 1


@pytest.mark.parametrize("change", [{"sha": "d" * 40}, {"ref": "releases/next"}])
def test_changed_paths_rejects_base_changes_during_file_listing(change):
    control, gh, _ = make_controller()
    pr = {**PR, "base": {**PR["base"], "ref": "main", "sha": "c" * 40}}
    gh.page("/pulls/7/files", [{"filename": "docs/guide.md", "status": "modified"}])
    gh.add("GET", ROOT + "/pulls/7", {**pr, "base": {**pr["base"], **change}})
    assert control.changed_paths(pr, SHA) is None


def test_changed_paths_cache_api_failure_and_log_once(capsys):
    control, gh, _ = make_controller()
    gh.page("/pulls/7/files", http_error(503))
    assert control.changed_paths(PR, SHA) is None
    assert control.changed_paths(PR, SHA) is None
    assert len([c for c in gh.calls if c[1].endswith("/pulls/7/files")]) == 1
    assert capsys.readouterr().err.count("503") == 1


def test_changed_paths_reject_boolean_file_count_before_api_calls():
    control, gh, _ = make_controller()
    gh.add("GET", ROOT + "/pulls/7", PR)
    gh.page("/pulls/7/files", [{"filename": "docs/guide.md", "status": "modified"}])
    assert control.changed_paths({**PR, "changed_files": True}, SHA) is None
    assert gh.calls == []


# Wheel reuse is a trusted executor optimization.


def base_tree():
    entries = {path: tree_entry(path) for path in module().CI_REUSE_FILES}
    entries["csrc/kernel.cu"] = tree_entry("csrc/kernel.cu")
    return entries


def mutate_pair(donor, current, changes):
    for path, value in changes.items():
        if value is None:
            donor.setdefault(path, tree_entry(path))
            current.pop(path, None)
        else:
            current[path] = value


def reuse_setup(
    pr_files=None,
    candidates=None,
    source_changes=None,
    main_changes=None,
    trees=None,
):
    control, gh, _ = executor_setup()
    inventory = (
        pr_files
        if pr_files is not None
        else [{"filename": "tests/ut/test.py", "status": "modified"}]
    )
    if isinstance(inventory, list):
        gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": len(inventory)})
    gh.page("/pulls/7/files", inventory)
    candidates = (
        candidates if candidates is not None else [run(555, OLD, conclusion="success")]
    )
    gh.page(
        RUNS, candidates, "workflow_runs", event="workflow_dispatch", status="success"
    )
    sources, revisions = set(), set()
    for candidate in candidates:
        gh.page(
            f"/actions/runs/{candidate['id']}/artifacts",
            [{"name": f"ppu-wheels-{candidate['id']}", "expired": False}],
            "artifacts",
        )
        title = module().TITLE.fullmatch(candidate.get("display_title", ""))
        if title:
            sources.add(title[2])
        if isinstance(candidate.get("head_sha"), str):
            revisions.add(candidate["head_sha"])

    source_donor, source_current = base_tree(), base_tree()
    changes = {
        "tests/ut/test.py": tree_entry("tests/ut/test.py", oid=CHANGED),
        **(source_changes or {}),
    }
    mutate_pair(source_donor, source_current, changes)
    main_donor, main_current = base_tree(), base_tree()
    mutate_pair(main_donor, main_current, main_changes or {})
    for source in sources:
        add_tree(gh, source, tree_payload(list(source_donor.values())))
    for revision in revisions:
        add_tree(gh, revision, tree_payload(list(main_donor.values())))
    add_tree(gh, SHA, tree_payload(list(source_current.values())))
    add_tree(gh, ENV["GITHUB_SHA"], tree_payload(list(main_current.values())))
    for sha, payload in (trees or {}).items():
        add_tree(gh, sha, payload)
    return control, gh


def tree_entry(path, oid=BLOB, mode="100644", kind="blob"):
    return {"path": path, "mode": mode, "type": kind, "sha": oid}


def tree_payload(entries, truncated=False):
    return {"truncated": truncated, "tree": copy.deepcopy(entries)}


def add_tree(gh, sha, payload):
    return gh.add("GET", ROOT + f"/git/trees/{sha}", payload, params={"recursive": 1})


PREVIEW_RUNS = "/actions/workflows/ppu-build-and-test.yaml/runs"
PREVIEW_PATH = "tests/upstream_reuse/modules/quantization.json"
PREVIEW_JOBS = "/actions/runs/500/attempts/2/jobs"
PREVIEW_URL = f"https://github.example/{REPO}/actions/runs/500/attempts/2"


def preview_setup(
    *, paths=(PREVIEW_PATH,), scope="pr", status="completed", conclusion="success"
):
    control, gh, _ = command_setup(value="write")
    base = ENV["GITHUB_SHA"]
    repo = {"full_name": REPO}
    pr = {
        **PR,
        "base": {"sha": base, "ref": "main", "repo": repo},
        "head": {**PR["head"], "repo": repo},
        "labels": [{"name": "ci-preview"}],
        "changed_files": len(paths),
    }
    if scope == "all":
        pr["labels"].append({"name": "ready-run-all-tests"})
    preview = {
        "id": 500,
        "run_attempt": 2,
        "event": "pull_request",
        "head_sha": SHA,
        "head_branch": PR["head"]["ref"],
        "head_repository": repo,
        "repository": repo,
        "path": ".github/workflows/ppu-build-and-test.yaml",
        "display_title": f"PPU preview PR #7 @ {OLD} ({scope})",
        "referenced_workflows": [{"sha": OLD, "ref": "refs/pull/7/merge"}],
        "status": status,
        "conclusion": conclusion,
    }
    gh.page(
        PREVIEW_RUNS, [preview], "workflow_runs", event="pull_request", head_sha=SHA
    )
    gh.add("GET", ROOT + "/pulls/7", pr)
    gh.add("GET", ROOT + f"/compare/main...{SHA}", {"behind_by": 0})
    gh.page("/pulls/7/files", [{"filename": path} for path in paths])
    gh.add(
        "GET",
        ROOT + f"/git/commits/{OLD}",
        {"tree": {"sha": BLOB}, "parents": [{"sha": base}, {"sha": SHA}]},
    )
    gh.add("GET", ROOT + f"/git/commits/{SHA}", {"tree": {"sha": BLOB}})
    tree = base_tree()
    add_tree(gh, base, tree_payload(list(tree.values())))
    tree.update({p: tree_entry(p, CHANGED) for p in paths})
    add_tree(gh, SHA, tree_payload(list(tree.values())))
    gh.page(
        PREVIEW_JOBS,
        [
            {
                "name": "PPU CI gate",
                "conclusion": "success",
                "steps": [
                    {
                        "name": "Require every PPU stage to succeed",
                        "conclusion": "success",
                    }
                ],
            }
        ],
        "jobs",
    )
    gh.page(f"/commits/{SHA}/statuses", [])
    control.event = {**EVENT, "workflow_run": copy.deepcopy(preview)}
    return control, gh, pr, preview


@pytest.mark.parametrize("scope", ["pr", "all"])
@pytest.mark.parametrize(
    "path",
    [
        PREVIEW_PATH,
        "scripts/ci/ppu_pin_operator.py",
        "scripts/ci/ppu_pin_operator.json",
    ],
)
def test_preview_reports_on_head_and_command_reuses_success(scope, path):
    control, gh, _, preview = preview_setup(scope=scope, paths=(path,))
    # Label churn can create a newer workflow in which all jobs skipped.
    skipped = {**preview, "id": 501, "display_title": "PPU build and test"}
    gh.page(
        PREVIEW_RUNS,
        [skipped, preview],
        "workflow_runs",
        event="pull_request",
        head_sha=SHA,
    )
    control.preview()
    payload = gh.writes(f"/statuses/{SHA}")[0][2]
    assert (payload["state"], payload["context"], payload["target_url"]) == (
        "success",
        "PPU CI",
        PREVIEW_URL,
    )
    gh.page(f"/commits/{SHA}/statuses", [payload])
    control.command()
    assert PREVIEW_URL in reply(gh)
    assert states(gh) == ["success"]
    assert not gh.writes(DISPATCH)


@pytest.mark.parametrize("status", ["requested", "queued", "in_progress"])
def test_command_defers_to_matching_live_preview(status):
    control, gh, _, _ = preview_setup(status=status, conclusion=None)
    control.command()
    assert PREVIEW_URL in reply(gh)
    assert not gh.writes(DISPATCH) and not states(gh)


def test_preview_requiring_action_allows_formal_dispatch():
    control, gh, _, _ = preview_setup(conclusion="action_required")
    control.command()
    assert len(gh.writes(DISPATCH)) == 1
    assert states(gh) == ["pending"]


@pytest.mark.parametrize(
    "status,conclusion", [("in_progress", None), ("completed", "success")]
)
def test_removing_preview_label_allows_writer_to_force_formal_ci(status, conclusion):
    control, gh, pr, _ = preview_setup(status=status, conclusion=conclusion)
    pr["labels"] = []
    control.command()
    assert len(gh.writes(DISPATCH)) == 1
    assert states(gh) == ["pending"]
    assert not any(call[1] == ROOT + PREVIEW_RUNS for call in gh.calls)


@pytest.mark.parametrize("missing", ["run", "pr", "both"])
def test_missing_head_repository_never_credits_an_older_preview(missing):
    control, gh, pr, older = preview_setup()
    latest = {**older, "id": 501}
    if missing in {"run", "both"}:
        latest["head_repository"] = None
    if missing in {"pr", "both"}:
        pr["head"]["repo"] = None
    gh.page(
        PREVIEW_RUNS,
        [latest, older],
        "workflow_runs",
        event="pull_request",
        head_sha=SHA,
    )
    assert module().plan.latest(control, pr) is None
    for trigger in (latest, older):
        control.event["workflow_run"] = trigger
        control.preview()
    assert not states(gh)


@pytest.mark.parametrize("scope", ["pr", "all"])
@pytest.mark.parametrize(
    "state,description",
    [
        ("pending", "Preview requires all tests. Use /ci run."),
        ("pending", "Queued by @maintainer"),
        ("pending", "Running (attempt 1)"),
        ("success", "Passed (attempt 1)"),
        ("failure", "ppu failed (attempt 1)"),
    ],
)
def test_preview_publish_respects_status_written_after_lookup(
    scope, state, description
):
    control, gh, pr, _ = preview_setup(scope=scope)
    plan = module().plan
    preview = plan.lookup(control, pr)
    assert preview and preview.passed
    gh.page(
        f"/commits/{SHA}/statuses",
        [{"context": "PPU CI", "state": state, "description": description}],
    )
    can_replace = scope == "all" and description.startswith("Preview requires all")
    assert plan.publish(control, pr, preview) is can_replace
    assert states(gh) == (["success"] if can_replace else [])


def test_preview_start_marks_pending_and_does_not_duplicate_partial_lanes():
    control, gh, _, _ = preview_setup(status="in_progress", conclusion=None)
    control.preview()
    assert states(gh) == ["pending"]
    control, gh, _, _ = preview_setup(
        status="in_progress",
        conclusion=None,
        paths=("scripts/ci/ppu_upstream_reuse.py",),
    )
    control.command()
    assert "remaining lanes" in reply(gh) and not gh.writes(DISPATCH)


@pytest.mark.parametrize(
    "description,expected",
    [
        ("Preview pr success (attempt 2)", ["pending"]),
        ("Preview all success (attempt 1)", []),
        ("Passed (attempt 1)", []),
    ],
)
def test_late_full_suite_request_invalidates_only_narrow_previews(
    description, expected
):
    control, gh, _, _ = preview_setup(scope="all")
    control.event["workflow_run"].update(
        display_title="PPU full suite request PR #7", conclusion="skipped"
    )
    gh.page(
        f"/commits/{SHA}/statuses", [{"context": "PPU CI", "description": description}]
    )
    control.preview()
    assert states(gh) == expected


@pytest.mark.parametrize(
    "change",
    [
        "label_removed",
        "head_changed",
        "different_fork",
        "missing_fork",
        "closed",
        "active",
    ],
)
def test_full_suite_signal_requires_live_request_on_same_head(change):
    control, gh, pr, _ = preview_setup(scope="all")
    trigger = control.event["workflow_run"]
    trigger.update(display_title="PPU full suite request PR #7", conclusion="skipped")
    if change == "label_removed":
        pr["labels"] = [{"name": "ci-preview"}]
    elif change == "head_changed":
        trigger["head_sha"] = OLD
    elif change == "different_fork":
        trigger["head_repository"] = {"full_name": "other/fork"}
    elif change == "missing_fork":
        trigger["head_repository"] = pr["head"]["repo"] = None
    elif change == "closed":
        pr["state"] = "closed"
    elif change == "active":
        trigger.update(status="in_progress", conclusion=None)
    gh.page(
        f"/commits/{SHA}/statuses",
        [{"context": "PPU CI", "description": "Preview pr success (attempt 1)"}],
    )
    control.preview()
    assert not states(gh)


def test_ci_run_dispatches_after_full_suite_label_even_without_reporter(github_output):
    control, gh, pr, _ = preview_setup()
    control.preview()
    assert states(gh) == ["success"]
    pr["labels"].append({"name": "ready-run-all-tests"})
    control.command()
    (dispatch,) = gh.writes(DISPATCH)
    assert states(gh) == ["success", "pending"]
    control.event = {**EVENT, "inputs": dispatch[2]["inputs"]}
    gh.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["run_all_tests"] == "true"
    assert "preview_lanes" not in outputs


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
def test_unsuccessful_preview_does_not_dispatch_or_pass(conclusion):
    control, gh, _, _ = preview_setup(conclusion=conclusion)
    control.preview()
    assert states(gh) == ["failure"]
    assert not gh.writes(DISPATCH)


@pytest.mark.parametrize(
    "reason",
    ["label_removed", "base_moved", "missing_gate", "skipped", "action_required"],
)
def test_completed_preview_closes_its_own_unverified_pending_status(reason):
    control, gh, pr, run = preview_setup(status="in_progress", conclusion=None)
    control.preview()
    pending = gh.writes(f"/statuses/{SHA}")[0][2]
    gh.page(f"/commits/{SHA}/statuses", [pending])
    run.update(status="completed", conclusion="success")
    if reason == "label_removed":
        pr["labels"] = []
        run["conclusion"] = "cancelled"
    elif reason == "base_moved":
        pr["base"]["sha"] = control.env["GITHUB_SHA"] = "d" * 40
    elif reason == "missing_gate":
        gh.page(PREVIEW_JOBS, [], "jobs")
    else:
        run["conclusion"] = reason
    control.event["workflow_run"] = run
    control.preview()
    assert states(gh) == ["pending", "error"]
    error = gh.writes(f"/statuses/{SHA}")[-1][2]
    assert error["target_url"] == PREVIEW_URL
    assert "/ci run" in error["description"]
    gh.page(f"/commits/{SHA}/statuses", [error])
    control.preview()
    assert states(gh) == ["pending", "error"]


@pytest.mark.parametrize("rerun", [True, False])
def test_latest_unverified_preview_revokes_older_success_on_same_head(rerun):
    control, gh, pr, run = preview_setup()
    control.preview()
    gh.page(f"/commits/{SHA}/statuses", [gh.writes(f"/statuses/{SHA}")[0][2]])
    pr["base"]["sha"] = control.env["GITHUB_SHA"] = "d" * 40
    new = {**run, "conclusion": "failure"}
    new.update({"run_attempt": 3} if rerun else {"id": 501, "run_attempt": 1})
    gh.page(
        PREVIEW_RUNS,
        [new] if rerun else [new, run],
        "workflow_runs",
        event="pull_request",
        head_sha=SHA,
    )
    control.event["workflow_run"] = new
    control.preview()
    assert states(gh) == ["success", "error"]
    target = gh.writes(f"/statuses/{SHA}")[-1][2]["target_url"]
    assert target.endswith(f"/runs/{new['id']}/attempts/{new['run_attempt']}")


@pytest.mark.parametrize(
    "state,description,target",
    [
        ("pending", "Queued by @maintainer", PREVIEW_URL),
        ("success", "Passed (attempt 1)", PREVIEW_URL),
        ("pending", "Preview requires all tests. Use /ci run.", PREVIEW_URL),
        ("pending", "Preview pr running (attempt 1)", PREVIEW_URL[:-1] + "1"),
        ("pending", "Preview pr running (attempt 3)", PREVIEW_URL[:-1] + "3"),
        ("success", "Preview pr success (attempt 3)", PREVIEW_URL[:-1] + "3"),
        (
            "success",
            "Preview pr success (attempt 2)",
            PREVIEW_URL.replace("500", "501"),
        ),
        ("success", "Preview pr success (attempt 2)", "https://other.example/runs/500"),
    ],
)
def test_preview_cleanup_preserves_other_status_owners(state, description, target):
    control, gh, pr, _ = preview_setup(conclusion="cancelled")
    pr["labels"] = []
    status = dict(
        context="PPU CI", state=state, description=description, target_url=target
    )
    gh.page(f"/commits/{SHA}/statuses", [status])
    control.preview()
    assert not states(gh)


@pytest.mark.parametrize("change", ["attempt", "run", "head", "closed", "release"])
def test_obsolete_preview_completion_cannot_revoke_a_status(change):
    control, gh, pr, run = preview_setup(status="in_progress", conclusion=None)
    control.preview()
    gh.page(f"/commits/{SHA}/statuses", [gh.writes(f"/statuses/{SHA}")[0][2]])
    pr["labels"] = []
    run.update(status="completed", conclusion="cancelled")
    control.event["workflow_run"] = copy.deepcopy(run)
    if change == "attempt":
        run["run_attempt"] += 1
    elif change == "run":
        run["id"] += 1
    elif change == "head":
        pr["head"]["sha"] = OLD
    elif change == "closed":
        pr["state"] = "closed"
    else:
        pr["base"]["ref"] = "releases/next"
    control.preview()
    assert states(gh) == ["pending"]


def test_preview_gate_api_error_retires_pending_and_surfaces_failure():
    control, gh, _, _ = preview_setup()
    status = {
        "context": "PPU CI",
        "state": "pending",
        "description": "Preview pr running (attempt 2)",
        "target_url": PREVIEW_URL,
    }
    gh.page(f"/commits/{SHA}/statuses", [status])
    gh.page(PREVIEW_JOBS, http_error(404))
    with pytest.raises(HTTPError, match="404"):
        control.preview()
    assert states(gh) == ["error"]


@pytest.mark.parametrize(
    "case",
    [
        "draft",
        "closed",
        "unlabeled",
        "release",
        "all_late",
        "wrong_head",
        "wrong_base",
        "foreign",
        "different_merge",
        "wrong_event",
        "wrong_path",
        "other_pr",
        "stale_attempt",
        "newer_failed",
        "wrong_tree",
        "missing_gate",
        "skipped_gate",
        "missing_step",
        "unverified_diff",
        "different_diff",
        "formal_pending",
        "formal_failure",
        "late_push",
    ],
)
def test_preview_rejects_stale_incomplete_or_untrusted_evidence(case):
    control, gh, pr, preview = preview_setup()
    if case == "draft":
        pr["draft"] = True
    elif case == "closed":
        pr["state"] = "closed"
    elif case == "unlabeled":
        pr["labels"] = []
    elif case == "release":
        pr["base"]["ref"] = "releases/next"
    elif case == "all_late":
        pr["labels"].append({"name": "ready-run-all-tests"})
    elif case == "wrong_head":
        preview["head_sha"] = OLD
    elif case == "wrong_base":
        pr["base"]["sha"] = OLD
    elif case == "foreign":
        preview["repository"] = {"full_name": "other/repo"}
    elif case == "different_merge":
        preview["referenced_workflows"][0]["sha"] = SHA
    elif case == "wrong_event":
        preview["event"] = "workflow_dispatch"
    elif case == "wrong_path":
        preview["path"] = ".github/workflows/other.yaml"
    elif case == "other_pr":
        preview["display_title"] = preview["display_title"].replace("#7", "#9")
    elif case == "stale_attempt":
        control.event["workflow_run"]["run_attempt"] = 1
    elif case == "newer_failed":
        newer = {**preview, "id": 501, "conclusion": "failure"}
        gh.page(
            PREVIEW_RUNS,
            [newer, preview],
            "workflow_runs",
            event="pull_request",
            head_sha=SHA,
        )
    elif case == "wrong_tree":
        gh.add("GET", ROOT + f"/git/commits/{SHA}", {"tree": {"sha": CHANGED}})
    elif case == "missing_gate":
        gh.page(PREVIEW_JOBS, [], "jobs")
    elif case in {"skipped_gate", "missing_step"}:
        result = "skipped" if case == "skipped_gate" else "success"
        gh.page(
            PREVIEW_JOBS,
            [{"name": "PPU CI gate", "conclusion": result, "steps": []}],
            "jobs",
        )
    elif case == "unverified_diff":
        gh.page("/pulls/7/files", [], None)
    elif case == "different_diff":
        gh.page("/pulls/7/files", [{"filename": "other.py"}])
    elif case.startswith("formal_"):
        gh.page(
            f"/commits/{SHA}/statuses",
            [{"context": "PPU CI", "state": case[7:], "description": "Formal run"}],
        )
    elif case == "late_push":
        gh.add(
            "GET", ROOT + "/pulls/7", pr, pr, {**pr, "head": {**pr["head"], "sha": OLD}}
        )
    control.preview()
    assert not states(gh)


@pytest.mark.parametrize(
    "path,expected",
    [
        (".github/workflows/_ppu-pin-ut.yaml", "models upstream"),
        ("scripts/ci/ppu_e2e_select.py", "pin upstream"),
        (".github/workflows/_ppu-upstream-reuse.yaml", "pin models"),
        ("scripts/ci/ppu_upstream_reuse.py", "pin models"),
        (".github/workflows/ppu-build-and-test.yaml", ""),
        (".github/workflows/_ppu-build.yaml", ""),
        ("scripts/ci/ppu_k8s_pod_entrypoint.sh", ""),
        ("scripts/ci/ppu_k8s_recipe_collect.py", ""),
        ("scripts/ci/ppu_ci_images.py", ""),
        ("scripts/ci/ppu_ci_command.py", ""),
    ],
)
def test_formal_validation_credits_only_unchanged_lanes(path, expected, github_output):
    control, gh, _, _ = preview_setup(paths=(path,))
    control.preview()
    assert not states(gh)
    control.event = {**EVENT, "inputs": INPUTS}
    gh.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs.get("preview_lanes", "") == expected
    assert outputs["skip_ppu"] == outputs["upstream_reuse_only"] == "false"
    assert states(gh) == ["pending"]


INVALID_TREE_ENTRIES = [
    tree_entry("/absolute"),
    tree_entry("../outside"),
    tree_entry("dir/../outside"),
    tree_entry("./file"),
    tree_entry("dir/./file"),
    tree_entry("dir//file"),
    tree_entry("dir/"),
    tree_entry("docs/\x00guide.md"),
    tree_entry("file", mode=""),
    tree_entry("file", mode="100600"),
    tree_entry("file", mode=100644),
    tree_entry("file", mode="040000"),
    tree_entry("file", mode="160000"),
    tree_entry("submodule", mode=160000, kind="commit"),
    tree_entry("dir", mode="100644", kind="tree"),
    tree_entry("submodule", mode="100644", kind="commit"),
]


def test_ci_reuse_files_cover_controller_and_reachable_reusable_workflows():
    controller_path = Path(module().__file__).resolve()
    repo_root = controller_path.parents[2]
    pending = [f".github/workflows/{module().WORKFLOW}"]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        assert name in module().CI_REUSE_FILES
        config = yaml.safe_load((repo_root / name).read_text())
        for job in config["jobs"].values():
            uses = job.get("uses", "")
            if uses.startswith("./.github/workflows/"):
                pending.append(uses[2:])
    assert controller_path.relative_to(repo_root).as_posix() in module().CI_REUSE_FILES


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/_ppu-upstream-reuse.yaml",
        "scripts/ci/build_ppu_wheels.sh",
        "scripts/ci/ppu_k8s_dgcache.py",
        "scripts/ci/ppu_upstream_reuse.sh",
        "scripts/ci/ppu_k8s_pod_entrypoint.sh",
        "scripts/ci/ppu_image_stack.py",
        "scripts/ci/ppu_ci_deps.sh",
        "scripts/ci/ppu_upstream_reuse.py",
        "scripts/ci/ppu_reuse_pytest.py",
        "scripts/ci/ppu_reuse_runner.py",
    ],
)
def test_reuse_acceptance_inputs_are_in_the_ci_equivalence_inventory(path):
    assert path in module().CI_REUSE_FILES


@pytest.mark.parametrize(
    "path",
    ["tests/upstream_reuse/new_dependencies.py", "tests/support/new_helper.py"],
)
@pytest.mark.parametrize("deleted", [False, True])
def test_new_or_deleted_reuse_inputs_block_old_successful_ci(
    path, deleted, github_output
):
    control, gh = reuse_setup(
        pr_files=[{"filename": "csrc/kernel.cu", "status": "modified"}],
        candidates=[run(555, OLD, conclusion="success", head_sha="d" * 40)],
        main_changes={path: None if deleted else tree_entry(path, oid=CHANGED)},
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")


def test_old_success_without_upstream_reuse_job_is_not_qualified(github_output):
    path = ".github/workflows/_ppu-upstream-reuse.yaml"
    candidate = run(555, OLD, conclusion="success", head_sha="d" * 40)
    control, gh = reuse_setup(
        candidates=[candidate],
        pr_files=[{"filename": "csrc/kernel.cu", "status": "modified"}],
    )
    donor = base_tree()
    donor.pop(path)
    add_tree(gh, "d" * 40, tree_payload(list(donor.values())))
    assert validate_pair(control, gh, github_output) == reuse_result("none")


def test_tree_entries_preserve_leaf_identity_skip_directories_and_cache():
    control, gh, _ = make_controller()
    entries = [
        tree_entry("dir", mode="040000", kind="tree"),
        tree_entry("dir/file.py"),
        tree_entry("link", mode="120000"),
        tree_entry("submodule", mode="160000", kind="commit"),
    ]
    add_tree(gh, SHA, tree_payload(entries))
    expected = {
        "dir/file.py": ("100644", "blob", BLOB),
        "link": ("120000", "blob", BLOB),
        "submodule": ("160000", "commit", BLOB),
    }
    assert control.tree_entries(SHA) == expected
    assert control.tree_entries(SHA) == expected
    assert len([c for c in gh.calls if c[1].endswith(f"/git/trees/{SHA}")]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"tree": []},
        tree_payload([], truncated=True),
        {"truncated": False, "tree": {}},
        tree_payload([{}]),
        tree_payload([tree_entry("same"), tree_entry("same")]),
        tree_payload([{"path": "missing-sha", "mode": "100644", "type": "blob"}]),
        *(tree_payload([entry]) for entry in INVALID_TREE_ENTRIES),
    ],
)
def test_tree_entries_reject_incomplete_or_malformed_payloads(payload):
    control, gh, _ = make_controller()
    add_tree(gh, SHA, payload)
    with pytest.raises(ValueError):
        control.tree_entries(SHA)


def test_tree_entries_reject_non_immutable_commit_names():
    control, gh, _ = make_controller()
    with pytest.raises(ValueError):
        control.tree_entries("main")
    assert gh.calls == []


@pytest.mark.parametrize(
    "right",
    [
        [],
        [tree_entry("file"), tree_entry("added")],
        [tree_entry("file", oid=CHANGED)],
        [tree_entry("file", mode="100755")],
        [tree_entry("file", mode="120000")],
        [tree_entry("file", mode="160000", kind="commit")],
    ],
)
def test_trees_match_detects_add_delete_content_mode_symlink_and_submodule(right):
    control, gh, _ = make_controller()
    add_tree(gh, OLD, tree_payload([tree_entry("file")]))
    add_tree(gh, SHA, tree_payload(right))
    assert not control.trees_match(OLD, SHA, lambda path: True)


def validate_pair(control, gh, github_output):
    control.validate()
    assert states(gh) == ["pending"]
    assert len([c for c in gh.calls if c[1].endswith("/pulls/7/files")]) == 1
    assert not any(
        "/pulls/" in c[1] and not c[1].endswith(("/pulls/7", "/pulls/7/files"))
        for c in gh.calls
    )
    assert all(c[0] == "GET" or "/statuses/" in c[1] for c in gh.calls)
    assert github_output.exists(), "validate must emit the trusted reuse pair"
    raw = dict(line.split("=", 1) for line in github_output.read_text().splitlines())
    assert raw["run_all_tests"] in {"true", "false"}
    assert "changed_files" in raw
    return {
        k: raw[k]
        for k in (
            "pr_head_ref",
            "run_cpu",
            "skip_ppu",
            "existing_build_run_id",
            "wheel_source_sha",
        )
    }


def test_command_does_not_inspect_files_or_choose_reuse():
    control, gh, _ = command_setup(value="write", existing=[run()])
    control.command()
    assert gh.writes(DISPATCH)[0][2]["inputs"] == INPUTS
    assert not any(
        "/files" in c[1] or c[3].get("status") == "success" for c in gh.calls
    )
    assert "reused" not in reply(gh).lower()


@pytest.mark.parametrize(
    "extra",
    [
        {"skip_ppu": "true"},
        {"preview_lanes": "pin models"},
        {"existing_build_run_id": "555"},
        {"native_reuse_run_id": "555"},
        {"wheel_source_sha": OLD},
        {"unexpected": ""},
    ],
)
@pytest.mark.parametrize("mode", ["validate", "report"])
def test_executor_rejects_forged_extra_inputs_before_apis(extra, mode, github_output):
    control, gh, _ = executor_setup({**INPUTS, **extra})
    with pytest.raises(module().Rejected):
        getattr(control, mode)()
    assert gh.calls == []
    assert not github_output.exists()


def reuse_result(mode, run_id="555", source=OLD):
    return {
        "pr_head_ref": "feature/ci",
        "run_cpu": "true",
        "skip_ppu": "false",
        "existing_build_run_id": run_id if mode == "full" else "",
        "wheel_source_sha": source if mode != "none" else "",
    }


@pytest.mark.parametrize(
    "path",
    [
        "docs/guide.rst",
        "tests/ut/new_test.py",
        ".github/workflows/build-ppu-wheels.yaml",
        "scripts/ci/ppu_ci_command.py",
        "AGENTS.md",
        "CONTRIBUTING.md",
    ],
)
def test_validate_reuses_complete_wheels_for_wheel_output_ignored_changes(
    path, github_output, capsys
):
    control, gh = reuse_setup(source_changes={path: tree_entry(path, oid=CHANGED)})
    assert validate_pair(control, gh, github_output) == reuse_result("full")
    calls = [c[1] for c in gh.calls]
    assert ROOT + f"/git/trees/{OLD}" in calls
    assert ROOT + f"/compare/{OLD}...{SHA}" not in calls
    assert calls.index(ROOT + "/collaborators/author/permission") < calls.index(
        ROOT + RUNS
    )
    logs = capsys.readouterr().out
    assert "mode=full" in logs and "555" in logs and OLD in logs


@pytest.mark.parametrize(
    "path",
    [
        "scripts/ci/ppu_pin_ut.sh",
        "scripts/ci/ppu_pin_operator.json",
        "scripts/ci/ppu_pin_operator.py",
        "tests/e2e/tier_b/test_per_token_fp8_port.py",
    ],
)
def test_pin_changes_run_ppu_even_when_wheels_are_reused(path, github_output):
    control, gh = reuse_setup(
        pr_files=[{"filename": path, "status": "modified"}],
        source_changes={path: tree_entry(path, oid=CHANGED)},
    )
    assert validate_pair(control, gh, github_output) == reuse_result("full")


@pytest.mark.parametrize(
    "path", ["README.md", "LICENSE", "MANIFEST.in", "requirements/dev.txt"]
)
def test_wheel_metadata_changes_block_full_reuse(path, github_output):
    control, gh = reuse_setup(
        pr_files=[
            {"filename": "tests/ut/test.py", "status": "modified"},
            {"filename": path, "status": "modified"},
        ],
        source_changes={path: tree_entry(path, oid=CHANGED)},
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")


@pytest.mark.parametrize(
    "path,mode",
    [
        ("README.md", "none"),
        ("LICENSE", "none"),
        ("MANIFEST.in", "none"),
        ("AGENTS.md", "full"),
        ("CONTRIBUTING.md", "full"),
        ("requirements/dev.txt", "none"),
        ("requirements/ppu.txt", "none"),
        ("scripts/ci/build_ppu_wheels.sh", "none"),
        ("scripts/ci/ppu_image_stack.py", "none"),
        ("scripts/ci/ppu_wheel_manifest.py", "none"),
        ("setup.py", "none"),
        ("pyproject.toml", "none"),
        ("CMakeLists.txt", "none"),
        ("csrc/kernel.cu", "none"),
        ("vllm_sail/file.py", "none"),
        ("plugin/hooks.py", "none"),
        ("cmake/build.cmake", "none"),
        (".github/vllm-main-verified.commit", "none"),
        ("unknown/file", "none"),
        ("scripts/ci/ppu_ci_command.py.bak", "full"),
        (".github/workflows/_ppu-build.yaml", "none"),
    ],
)
@pytest.mark.parametrize("rename", [False, True])
def test_source_equivalence_selects_full_reuse(path, mode, rename, github_output):
    inventory_file = {"filename": path, "status": "modified"}
    changes = {path: tree_entry(path, oid=CHANGED)}
    if rename:
        inventory_file = {
            "filename": "docs/new",
            "previous_filename": path,
            "status": "renamed",
        }
        changes = {path: None, "docs/new": tree_entry("docs/new", oid=CHANGED)}
    control, gh = reuse_setup(
        pr_files=[
            {"filename": "tests/ut/test.py", "status": "modified"},
            inventory_file,
        ],
        source_changes=changes,
    )
    assert validate_pair(control, gh, github_output) == reuse_result(mode)


def test_validate_accepts_older_run_with_identical_ci_files(github_output):
    candidate = run(555, OLD, conclusion="success", head_sha="d" * 40)
    control, gh = reuse_setup(candidates=[candidate])
    assert validate_pair(control, gh, github_output) == reuse_result("full")


@pytest.mark.parametrize("path", sorted(module().CI_REUSE_FILES))
def test_ci_reuse_file_changes_block_full(path, github_output):
    candidate = run(555, OLD, conclusion="success", head_sha="d" * 40)
    control, gh = reuse_setup(
        pr_files=[{"filename": "csrc/kernel.cu", "status": "modified"}],
        candidates=[candidate],
        main_changes={path: tree_entry(path, oid=CHANGED)},
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")


def test_pr_file_failure_is_cached_and_does_not_block_full(github_output, capsys):
    control, gh = reuse_setup(pr_files=http_error(503))
    assert validate_pair(control, gh, github_output) == reuse_result("full")
    assert len([c for c in gh.calls if c[1].endswith("/pulls/7/files")]) == 1
    assert "503" in capsys.readouterr().err


@pytest.mark.parametrize("file", MALFORMED_PR_FILES)
def test_malformed_pr_paths_do_not_enable_full_reuse(file, github_output):
    control, gh = reuse_setup(
        pr_files=[{"filename": "vllm_sail/file.py", "status": "modified"}, file],
        source_changes={
            "vllm_sail/file.py": tree_entry("vllm_sail/file.py", oid=CHANGED)
        },
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")


@pytest.mark.parametrize(
    "previous",
    ["csrc/kernel.cu", None, "", "docs/../csrc/kernel.cu", "docs/\x00old.md"],
)
def test_inconsistent_rename_metadata_does_not_enable_full_reuse(
    previous, github_output
):
    control, gh = reuse_setup(
        pr_files=[
            {"filename": "vllm_sail/file.py", "status": "modified"},
            {
                "filename": "docs/new.md",
                "previous_filename": previous,
                "status": "modified",
            },
        ],
        source_changes={
            "vllm_sail/file.py": tree_entry("vllm_sail/file.py", oid=CHANGED)
        },
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")


def test_incomplete_pr_files_do_not_block_full(github_output):
    control, gh = reuse_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": 2})
    assert validate_pair(control, gh, github_output) == reuse_result("full")
    assert len([c for c in gh.calls if c[1].endswith("/pulls/7/files")]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        http_error(503),
        tree_payload([], truncated=True),
        {"truncated": False, "tree": {}},
        tree_payload([tree_entry("duplicate"), tree_entry("duplicate")]),
        tree_payload([{}]),
    ],
)
def test_invalid_tree_or_tree_api_failure_falls_back_to_full_build(
    payload, github_output, capsys
):
    control, gh = reuse_setup(trees={OLD: payload})
    assert validate_pair(control, gh, github_output) == reuse_result("none")
    assert "mode=none" in capsys.readouterr().out


@pytest.mark.parametrize(
    "payload",
    [
        tree_payload([], truncated=True),
        *(tree_payload([entry]) for entry in INVALID_TREE_ENTRIES),
    ],
)
def test_invalid_tree_aborts_selection_before_an_older_matching_donor(
    payload, github_output
):
    candidates = [
        run(555, OLD, conclusion="success"),
        run(554, "d" * 40, conclusion="success"),
    ]
    control, gh = reuse_setup(candidates=candidates, trees={OLD: payload})
    assert validate_pair(control, gh, github_output) == reuse_result("none")
    assert not any(c[1].endswith("/actions/runs/554/artifacts") for c in gh.calls)


def donor_steps(started, completed, *, reused=False, upstream_only=False):
    steps = [
        {"name": "Verify checked-out revision", "conclusion": "success"},
        {
            "name": "Download native wheel donor",
            "conclusion": "success" if reused else "skipped",
        },
        {"name": "Build or repackage wheels", "conclusion": "success"},
        {
            "name": "Upload wheels",
            "conclusion": "success",
            "started_at": started,
            "completed_at": completed,
        },
    ]
    if upstream_only:
        steps.insert(
            2, {"name": "Download upstream vLLM wheel donor", "conclusion": "success"}
        )
    return steps


def donor_artifact(
    gh,
    ident,
    job,
    *,
    conclusion="success",
    expired=False,
    reused=False,
    upstream_only=False,
    wrong_attempt=False,
):
    gh.page(
        f"/actions/runs/{ident}/attempts/2/jobs",
        [
            {
                "name": job,
                "conclusion": conclusion,
                "steps": donor_steps(
                    "2026-11-19T00:00:00Z",
                    "2026-11-19T00:00:03Z",
                    reused=reused,
                    upstream_only=upstream_only,
                ),
            }
        ],
        "jobs",
    )
    gh.page(
        f"/actions/runs/{ident}/artifacts",
        [
            {
                "id": 2000 + ident,
                "name": f"ppu-wheels-{ident}",
                "expired": expired,
                "created_at": (
                    "2026-11-18T23:59:59Z" if wrong_attempt else "2026-11-19T00:00:01Z"
                ),
            }
        ],
        "artifacts",
    )


@pytest.mark.parametrize(
    "nightly_result",
    [
        "success",
        "expired",
        "failed",
        "api_error",
        "wrong_attempt",
        "upstream_only",
        "upstream_only_with_history",
        "upstream_only_nightly_reused",
        "upstream_pin_mismatch",
        "upstream_sdk_mismatch",
    ],
)
def test_shared_selector_prioritizes_nightly_then_cold_history(
    nightly_result, github_output, capsys
):
    control, gh, _ = make_controller()
    newer_source = "d" * 40
    inherited_source = "e" * 40
    candidate = "f" * 40
    nightly = run(
        555,
        event="schedule",
        path=".github/workflows/nightly-wheels.yaml",
        head_sha=SHA,
        head_repository={"full_name": REPO},
        conclusion="failure",  # Independent publication can fail.
    )
    route = "/actions/workflows/nightly-wheels.yaml/runs"
    params = {
        "branch": "main",
        "event": "schedule",
        "status": "completed",
        "per_page": 5,
    }
    if nightly_result == "api_error":
        gh.add(
            "GET",
            ROOT + route,
            http_error(503),
            params={**params, "page": 1},
        )
    else:
        gh.page(
            route,
            [
                {**nightly, "id": 900},
                {**nightly, "id": 559, "event": "workflow_dispatch"},
                {
                    **nightly,
                    "id": 558,
                    "head_repository": {"full_name": "fork/vllm-sail"},
                },
                {**nightly, "id": 556, "head_sha": newer_source},
                nightly,
            ],
            "workflow_runs",
            **params,
        )
    gh.page(
        RUNS,
        [
            run(
                554,
                inherited_source,
                conclusion="success",
                head_repository={"full_name": REPO},
            ),
            run(553, OLD, conclusion="success", head_repository={"full_name": REPO}),
        ],
        "workflow_runs",
        event="workflow_dispatch",
        status="success",
        per_page=20,
    )
    base = [tree_entry("csrc/kernel.cu")]
    candidate_files = [*base, tree_entry(".github/workflows/_ppu-build.yaml")]
    if nightly_result.startswith("upstream_"):
        from scripts.ci.ppu_wheel_manifest import UPSTREAM_BUILD_INPUTS

        pin = ".github/vllm-main-verified.commit"
        extra_inputs = (
            "scripts/ci/ppu_ci_images.json",
            "scripts/ci/ppu_ci_images.py",
            *UPSTREAM_BUILD_INPUTS,
        )
        changed_input = {
            "upstream_pin_mismatch": pin,
            "upstream_sdk_mismatch": "scripts/ci/ppu_build_image.json",
        }.get(nightly_result)
        base.extend(tree_entry(path) for path in (pin, *extra_inputs))
        candidate_files = [
            tree_entry("csrc/kernel.cu", oid=CHANGED),
            *(
                tree_entry(path, oid=CHANGED if path == changed_input else BLOB)
                for path in (pin, *extra_inputs)
            ),
        ]
    add_tree(
        gh, newer_source, tree_payload([tree_entry("csrc/kernel.cu", oid=CHANGED)])
    )
    add_tree(gh, SHA, tree_payload(base))
    historical_upstream_only = nightly_result == "upstream_only_with_history"
    add_tree(
        gh, OLD, tree_payload(candidate_files if historical_upstream_only else base)
    )
    add_tree(gh, inherited_source, tree_payload(base))
    # Use the tested candidate, distinct from the workflow revision.
    add_tree(
        gh,
        candidate,
        tree_payload(candidate_files),
    )
    for ident in (553, 554):
        donor_artifact(
            gh,
            ident,
            "ppu / build / PPU wheel build",
            reused=ident == 554,
            upstream_only=historical_upstream_only and ident == 553,
        )
    donor_artifact(
        gh,
        555,
        "build / PPU wheel build",
        conclusion=nightly_result if nightly_result == "failed" else "success",
        expired=nightly_result == "expired",
        wrong_attempt=nightly_result == "wrong_attempt",
        upstream_only=nightly_result == "upstream_only_nightly_reused",
    )
    gh.add(
        "GET",
        ROOT + f"/compare/{OLD}...main",
        {"status": "ahead", "merge_base_commit": {"sha": OLD}},
    )

    select_donors(control, candidate)

    if nightly_result == "success":
        expected = {1: (555, SHA), 2: (553, OLD)}
    elif nightly_result == "upstream_only":
        expected = {"upstream": (555, SHA)}
    elif historical_upstream_only:
        expected = {1: (553, OLD), "upstream": (555, SHA)}
    elif nightly_result in {
        "upstream_pin_mismatch",
        "upstream_sdk_mismatch",
        "upstream_only_nightly_reused",
    }:
        expected = {}
    else:
        expected = {1: (553, OLD)}
    assert dict(line.split("=") for line in github_output.read_text().splitlines()) == {
        f"{key}_{slot}": str(value)
        for slot, (ident, source) in expected.items()
        for key, value in {
            "run": ident,
            "artifact": 2000 + ident,
            "source": source,
        }.items()
    }
    err = capsys.readouterr().err
    assert ("503" in err) if nightly_result == "api_error" else not err
    assert all(call[0] == "GET" for call in gh.calls)
    assert not any(f"/compare/{inherited_source}" in call[1] for call in gh.calls)


@pytest.mark.parametrize(
    "merged,equivalent,expected",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_history_requires_source_on_main_or_identical_to_merged_tree(
    merged, equivalent, expected
):
    from scripts.ci.ppu_wheel_donors import trusted_formal_source

    control, gh, _ = make_controller()
    gh.add(
        "GET",
        ROOT + f"/compare/{OLD}...main",
        {"status": "diverged", "merge_base_commit": {"sha": SHA}},
    )
    gh.add(
        "GET",
        ROOT + f"/compare/{SHA}...main",
        {"status": "ahead", "merge_base_commit": {"sha": SHA}},
    )
    gh.add(
        "GET",
        ROOT + "/pulls/7",
        {
            "merged": merged,
            "merge_commit_sha": SHA,
            "base": {"ref": "main", "repo": {"full_name": REPO}},
        },
    )
    add_tree(gh, OLD, tree_payload([tree_entry("vllm_sail/file.py")]))
    add_tree(
        gh,
        SHA,
        tree_payload(
            [
                tree_entry("vllm_sail/file.py", oid=BLOB if equivalent else CHANGED),
            ]
        ),
    )

    assert trusted_formal_source(control, 7, OLD) is expected


def test_tree_cache_is_shared_across_donors_and_current_main(github_output):
    ci_entry = f".github/workflows/{module().WORKFLOW}"
    candidates = [
        run(555, OLD, conclusion="success", head_sha="d" * 40),
        run(554, OLD, conclusion="success", head_sha=ENV["GITHUB_SHA"]),
    ]
    control, gh = reuse_setup(
        pr_files=[{"filename": "csrc/kernel.cu", "status": "modified"}],
        candidates=candidates,
        main_changes={ci_entry: tree_entry(ci_entry, oid=CHANGED)},
    )
    assert validate_pair(control, gh, github_output) == reuse_result(
        "full", run_id="554"
    )
    for sha in (OLD, SHA, ENV["GITHUB_SHA"], "d" * 40):
        assert len([c for c in gh.calls if c[1].endswith(f"/git/trees/{sha}")]) == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"head_sha": None},
        {"head_branch": "feature"},
        {"event": "pull_request"},
        {"path": ".github/workflows/other.yaml"},
        {"repository": {"full_name": "fork/repo"}},
        {"display_title": "bad"},
        {"status": "in_progress"},
        {"conclusion": "failure"},
    ],
)
def test_validate_only_reuses_successful_trusted_executors(extra, github_output):
    control, gh = reuse_setup(
        candidates=[run(555, OLD, **{"conclusion": "success", **extra})]
    )
    assert validate_pair(control, gh, github_output) == reuse_result("none")
    assert not any("/git/trees/" in c[1] or "/artifacts" in c[1] for c in gh.calls)


@pytest.mark.parametrize(
    "same_source,code_changed", [(False, False), (False, True), (True, False)]
)
def test_other_pr_needs_actual_immutable_source_equivalence(
    same_source, code_changed, github_output
):
    source = SHA if same_source else OLD
    candidate = run(
        555,
        conclusion="success",
        display_title=f"PPU PR #8 @ {source} by other (comment 43)",
    )
    changed = {"csrc/new.cu": tree_entry("csrc/new.cu", oid=CHANGED)}
    control, gh = reuse_setup(
        pr_files=[
            {"filename": "tests/ut/test.py", "status": "modified"},
            {"filename": "csrc/new.cu", "status": "modified"},
        ]
        if code_changed
        else None,
        candidates=[candidate],
        source_changes=changed if code_changed else None,
    )
    mode = "full" if same_source or not code_changed else "none"
    assert validate_pair(control, gh, github_output) == reuse_result(
        mode, source=source
    )


@pytest.mark.parametrize(
    "artifacts",
    [
        [],
        [{"name": "ppu-wheels-555", "expired": True}],
        [{"name": "ppu-wheels-554", "expired": False}],
        [{"name": "ppu-wheels-555"}],
    ],
)
def test_missing_deleted_expired_or_reuse_only_run_falls_back_to_real_producer(
    artifacts, github_output
):
    control, gh = reuse_setup(
        candidates=[
            run(555, OLD, conclusion="success"),
            run(554, OLD, conclusion="success"),
        ]
    )
    gh.page("/actions/runs/555/artifacts", artifacts, "artifacts")
    assert validate_pair(control, gh, github_output) == reuse_result(
        "full", run_id="554"
    )


def test_reuse_artifacts_are_paginated(github_output):
    control, gh = reuse_setup()
    gh.page(
        "/actions/runs/555/artifacts",
        [{"name": "irrelevant", "expired": False}] * 100,
        "artifacts",
    )
    gh.page(
        "/actions/runs/555/artifacts",
        [{"name": "ppu-wheels-555", "expired": False}],
        "artifacts",
        page=2,
    )
    assert validate_pair(control, gh, github_output)["existing_build_run_id"] == "555"
    assert any(c[1].endswith("/artifacts") and c[3]["page"] == 2 for c in gh.calls)


@pytest.mark.parametrize("stage", ["runs", "artifacts", "tree"])
def test_reuse_api_failure_logs_and_builds_not_optimistic_reuse(
    stage, github_output, capsys
):
    control, gh = reuse_setup()
    if stage == "runs":
        gh.page(RUNS, http_error(503), event="workflow_dispatch", status="success")
    elif stage == "artifacts":
        gh.page("/actions/runs/555/artifacts", http_error(503))
    else:
        add_tree(gh, OLD, http_error(503))
    assert validate_pair(control, gh, github_output) == reuse_result("none")
    logs = capsys.readouterr()
    assert "503" in logs.err
    assert "mode=none" in logs.out.lower()


def test_reuse_candidates_paginate_and_bound_expensive_selection(github_output):
    control, gh = reuse_setup()
    gh.page(
        RUNS,
        [
            run(i, OLD, conclusion="success", display_title="unrelated")
            for i in range(100)
        ],
        "workflow_runs",
        event="workflow_dispatch",
        status="success",
    )
    gh.page(
        RUNS,
        [run(555, OLD, conclusion="success")],
        "workflow_runs",
        page=2,
        event="workflow_dispatch",
        status="success",
    )
    assert validate_pair(control, gh, github_output)["existing_build_run_id"] == "555"

    github_output.unlink()
    control, gh = reuse_setup(
        candidates=[run(i, OLD, conclusion="success") for i in range(530, 551)]
    )
    for i in range(531, 551):
        gh.page(f"/actions/runs/{i}/artifacts", [], "artifacts")
    assert validate_pair(control, gh, github_output)["existing_build_run_id"] == ""
    assert len([c for c in gh.calls if c[1].endswith("/artifacts")]) == 20


def test_reuse_discovery_has_a_finite_page_budget(github_output):
    control, gh = reuse_setup(candidates=[])
    for page in range(1, 11):
        gh.page(
            RUNS,
            [run(i, display_title="unrelated") for i in range(100)],
            "workflow_runs",
            page=page,
            event="workflow_dispatch",
            status="success",
        )
    assert validate_pair(control, gh, github_output)["existing_build_run_id"] == ""
    assert len([c for c in gh.calls if c[1] == ROOT + RUNS]) <= 10


def nightly_setup(body, permission_value="write"):
    from scripts.ci.ppu_pr_nightly import WORKFLOW, NightlyController

    current, gh, sleeps = command_setup(body=body, value=permission_value)
    control = NightlyController(gh, current.event, current.env, sleeps.append)
    gh.page(
        f"/actions/workflows/{WORKFLOW}/runs",
        [],
        "workflow_runs",
    )
    path = f"/actions/workflows/{WORKFLOW}/dispatches"
    gh.add("POST", ROOT + path, None)
    return control, gh, path


@pytest.mark.parametrize(
    "body, expected_case_id",
    [
        ("/ci run nightly deepseek-v4-mxfp4-dp-ep", "deepseek-v4-mxfp4-dp-ep"),
        ("/ci run nightly qwen3.8-27b-810e", "qwen3.8-27b-810e"),
        (
            "/ci run nightly deepseek-v4-flash-810e glm-5.3",
            "deepseek-v4-flash-810e,glm-5.3",
        ),
        ("/ci run nightly all", "all"),
        (
            "/ci run nightly glm-5.3,deepseek-v4-flash",
            "glm-5.3,deepseek-v4-flash",
        ),
        (
            "/ci run nightly glm-5.3, deepseek-v4-flash",
            "glm-5.3,deepseek-v4-flash",
        ),
        (
            "/ci run nightly glm-5.3 deepseek-v4-flash",
            "glm-5.3,deepseek-v4-flash",
        ),
    ],
)
def test_nightly_command_dispatches_exact_cases_and_head_without_formal_status(
    body, expected_case_id
):
    control, gh, path = nightly_setup(body)
    control.command()
    assert gh.writes(path)[0][2] == {
        "ref": "main",
        "inputs": {**INPUTS, "case_id": expected_case_id},
    }
    assert expected_case_id in reply(gh)
    assert SHA in reply(gh)
    assert reactions(gh) == ["eyes", "rocket"]
    assert states(gh) == []


@pytest.mark.parametrize(
    "body, access, message",
    [
        ("/ci nightly", "read", "/ci run nightly <case[,case...]|all>"),
        ("/ci run nightly", "read", "List of available Nightly cases"),
        ("/ci run nightly", "read", "M890 only"),
        ("/ci run nightly", "read", "/ci run nightly qwen3.8-27b-810e"),
        ("/ci run nightly all,qwen3.8-27b-810e", "write", "Cannot combine"),
        ("/ci run nightly all,glm-5.3", "write", "Cannot combine"),
        ("/ci run nightly glm-5.3,glm-5.3", "write", "Duplicate"),
        ("/ci run nightly glm-5.3,", "write", "Use `/ci run nightly"),
        ("/ci run nightly glm-5.3\n/ci run", "write", "Use `/ci run nightly"),
        (
            "/ci run nightly " + ",".join(f"model-case-{i:02d}" for i in range(17)),
            "write",
            "Too many Nightly cases",
        ),
        ("/ci run nightly glm-5.3", "read", "write permission"),
        ("/ci run nightly all", "read", "write permission"),
    ],
)
def test_nightly_help_invalid_and_ready_author_do_not_dispatch(body, access, message):
    control, gh, path = nightly_setup(body, access)
    control.command()
    assert message in reply(gh)
    assert reactions(gh) == ["eyes", "-1"]
    assert not gh.writes(path)
    assert states(gh) == []


@pytest.mark.parametrize(
    "body, existing_case_spec",
    [
        ("/ci run nightly glm-5.3", "glm-5.3"),
        ("/ci run nightly all", "all"),
        (
            "/ci run nightly deepseek-v4-flash,glm-5.3",
            "glm-5.3,deepseek-v4-flash",
        ),
    ],
)
def test_nightly_command_reuses_active_case_for_same_head(body, existing_case_spec):
    control, gh, path = nightly_setup(body)
    flow = path.removesuffix("/dispatches")
    gh.page(
        f"{flow}/runs",
        [
            run(
                status="queued",
                display_title=f"PPU PR #7 Nightly {existing_case_spec} @ {SHA} (comment 19)",
                path=f".github/workflows/{flow.split('/')[-1]}",
            )
        ],
        "workflow_runs",
    )
    control.command()
    assert "already requested" in reply(gh)
    assert not gh.writes(path)


@pytest.mark.parametrize("last_page", [3, 11])
def test_nightly_command_finds_active_case_on_later_pages(last_page):
    control, gh, path = nightly_setup("/ci run nightly glm-5.3")
    flow = path.removesuffix("/dispatches")
    run_path = f".github/workflows/{flow.split('/')[-1]}"
    other = run(
        display_title=f"PPU PR #8 Nightly glm-5.3 @ {SHA} (comment 20)",
        path=run_path,
    )
    for page in range(1, last_page):
        gh.page(f"{flow}/runs", [other] * 100, "workflow_runs", page=page)
    active = run(
        status="queued",
        display_title=f"PPU PR #7 Nightly glm-5.3 @ {SHA} (comment 19)",
        path=run_path,
    )
    gh.page(f"{flow}/runs", [active], "workflow_runs", page=last_page)
    control.command()
    assert not gh.writes(path)
    assert "already requested" in reply(gh)


def test_nightly_dispatcher_still_routes_formal_ci_as_before():
    from scripts.ci.ppu_pr_nightly import NightlyController

    base, gh, sleeps = command_setup(value="write")
    NightlyController(gh, base.event, base.env, sleeps.append).command()
    assert gh.writes(DISPATCH)[0][2]["inputs"] == INPUTS
    assert states(gh) == ["pending"]


@pytest.mark.parametrize(
    "problem, case_id, comment_body",
    [
        ("none", "glm-5.3", "/ci run nightly glm-5.3"),
        ("none", "all", "/ci run nightly all"),
        (
            "none",
            "glm-5.3,deepseek-v4-flash",
            "/ci run nightly glm-5.3, deepseek-v4-flash",
        ),
        ("head", "glm-5.3", "/ci run nightly glm-5.3"),
        ("author", "glm-5.3", "/ci run nightly glm-5.3"),
        ("issue", "glm-5.3", "/ci run nightly glm-5.3"),
        ("command", "glm-5.3", "/ci run"),
        ("command", "glm-5.3,deepseek-v4-flash", "/ci run nightly glm-5.3"),
        ("write", "glm-5.3", "/ci run nightly glm-5.3"),
    ],
)
def test_nightly_executor_binds_writer_comment_to_current_pr_head(
    problem, case_id, comment_body
):
    from scripts.ci.ppu_pr_nightly import NightlyController

    current, gh, _ = make_controller({"inputs": {**INPUTS, "case_id": case_id}})
    pr = {**PR, "head": {**PR["head"], "sha": OLD if problem == "head" else SHA}}
    comment = {
        "issue_url": f"https://api.github.com{ROOT}/issues/{8 if problem == 'issue' else 7}",
        "user": {**USER, "login": "another" if problem == "author" else "author"},
        "body": comment_body,
    }
    gh.add("GET", ROOT + "/pulls/7", pr)
    gh.add("GET", ROOT + "/issues/comments/42", comment)
    permission(gh, value="read" if problem == "write" else "write")
    control = NightlyController(gh, current.event, current.env)
    if problem == "none":
        control.validate()
    else:
        with pytest.raises(module().Rejected):
            control.validate()
    assert all(method == "GET" for method, *_ in gh.calls)


@pytest.mark.parametrize(
    "image_outcome,expected",
    [
        ("failure", "Runtime image validation failed"),
        ("success", "Case selection failed"),
    ],
)
def test_nightly_reports_selection_failure_to_pr(image_outcome, expected):
    from scripts.ci.ppu_pr_nightly import NightlyController

    needs = {
        "select": {"result": "failure", "outputs": {"image_outcome": image_outcome}},
        "build": {"result": "skipped"},
        "recipe": {"result": "skipped"},
    }
    current, gh, _ = make_controller(
        {"inputs": {**INPUTS, "case_id": "all"}}, {"NEEDS": json.dumps(needs)}
    )
    gh.page(COMMENTS, [])
    gh.add("POST", ROOT + COMMENTS, {})
    control = NightlyController(gh, current.event, current.env)
    with pytest.raises(module().Rejected, match=expected):
        control.report()
    assert f"**{expected}**" in reply(gh)
    assert SHA in reply(gh) and control.execution_url in reply(gh)
    assert states(gh) == []


@pytest.mark.parametrize(
    "case_result,reason",
    [
        ("success", "not_applicable"),
        ("failure", "server_startup_failed"),
        ("failure", "gsm8k_gate_failed"),
        ("failure", "private_retention_failed"),
        ("failure", "CREDENTIALS_AND_PRIVATE_DATA"),
        ("skipped", "not_applicable"),
    ],
)
def test_nightly_report_keeps_case_verdict_separate_and_redacts_summary(
    tmp_path, case_result, reason
):
    from scripts.ci.ppu_pr_nightly import NightlyController

    artifact = tmp_path / "ppu-recipe-model_sanity-glm-5.3-900-2"
    artifact.mkdir()
    (artifact / "summary.json").write_text(
        json.dumps(
            {
                "status": "pass" if case_result == "success" else "fail",
                "failure_reason": reason,
                "gsm8k": {"score": 0.92, "evaluated_samples": 1319},
                "micro_e2e": "pass",
                "extra": "CREDENTIALS_AND_PRIVATE_DATA",
            }
        )
    )
    current, gh, _ = make_controller(
        {"inputs": {**INPUTS, "case_id": "glm-5.3"}},
        {
            "NEEDS": json.dumps(
                {
                    "select": {
                        "result": "success",
                        "outputs": {"recipe_models": "glm-5.3"},
                    },
                    "build": {"result": "success"},
                    "recipe": {"result": case_result},
                }
            ),
            "SUMMARY_DIR": str(tmp_path),
        },
    )
    gh.page(COMMENTS, [])
    gh.add("POST", ROOT + COMMENTS, {})
    control = NightlyController(gh, current.event, current.env)
    if case_result == "success":
        control.report()
    else:
        with pytest.raises(module().Rejected):
            control.report()
    assert ("92.00% (1319 samples)" in reply(gh)) == (case_result != "skipped")
    assert "CREDENTIALS_AND_PRIVATE_DATA" not in reply(gh)
    assert (
        "**Case did not run**" in reply(gh)
        if case_result == "skipped"
        else SHA in reply(gh)
    )
    if reason in (
        "server_startup_failed",
        "gsm8k_gate_failed",
        "private_retention_failed",
    ):
        assert f"- Failure reason: `{reason}`" in reply(gh)
    assert states(gh) == []


def test_nightly_report_summarizes_multi_case_recipe_results_in_table(tmp_path):
    from scripts.ci.ppu_pr_nightly import NightlyController

    pass_dir = tmp_path / "ppu-recipe-model_sanity-minimax-m3-900-2"
    pass_dir.mkdir()
    (pass_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "pass",
                "failure_reason": "not_applicable",
                "gsm8k": {"score": 0.91, "evaluated_samples": 1319},
                "micro_e2e": "pass",
                "extra": "PRIVATE_SECRET",
            }
        )
    )
    recipe_dir = tmp_path / "ppu-recipe-model_sanity-glm-5.3-900-2"
    recipe_dir.mkdir()
    (recipe_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "fail",
                "failure_reason": "gsm8k_gate_failed",
                "gsm8k": {"score": 0.85, "evaluated_samples": 1319},
                "micro_e2e": "pass",
                "extra": "PRIVATE_SECRET",
            }
        )
    )
    current, gh, _ = make_controller(
        {"inputs": {**INPUTS, "case_id": "all"}},
        {
            "NEEDS": json.dumps(
                {
                    "select": {
                        "result": "success",
                        "outputs": {
                            "recipe_models": "minimax-m3,glm-5.3,deepseek-v4-flash",
                        },
                    },
                    "build": {"result": "success"},
                    "recipe": {"result": "failure"},
                }
            ),
            "SUMMARY_DIR": str(tmp_path),
        },
    )
    gh.page(COMMENTS, [])
    gh.add("POST", ROOT + COMMENTS, {})
    control = NightlyController(gh, current.event, current.env)
    with pytest.raises(module().Rejected, match="Failed"):
        control.report()
    body = reply(gh)
    assert f"PR Nightly `all` at `{SHA}` — **Failed** (1/3 passed)" in body
    assert "| `minimax-m3` | recipe | pass | 91.00% (1319) | pass | — |" in body
    assert (
        "| `glm-5.3` | recipe | fail | 85.00% (1319) | pass | `gsm8k_gate_failed` |"
        in body
    )
    assert "| `deepseek-v4-flash` | recipe | unavailable | — | — | — |" in body
    assert "PRIVATE_SECRET" not in body
    assert states(gh) == []


def test_nightly_report_partial_rerun_uses_exact_job_attempts_and_avoids_stale_fallback(
    tmp_path,
):
    from scripts.ci.ppu_pr_nightly import NightlyController

    for case, attempt, status, reason, score, micro in (
        ("minimax-m3", 1, "pass", "not_applicable", 0.91, "pass"),
        ("qwen3.8-27b-810e", 1, "pass", "not_applicable", 0.92, "pass"),
        ("glm-5.3", 1, "fail", "server_startup_failed", None, None),
        ("glm-5.3", 2, "pass", "not_applicable", 0.93, "pass"),
        ("deepseek-v4-flash", 1, "fail", "gsm8k_gate_failed", 0.50, None),
        ("glm-5.3-flash", 1, "pass", "not_applicable", 0.94, "pass"),
        ("glm-5.3-flash", 3, "pass", "not_applicable", 0.95, "pass"),
        ("qwen3.8-flash-next", 1, "fail", "server_startup_failed", None, None),
        ("qwen3.8-flash-next", 2, "fail", "private_retention_failed", 0.96, "pass"),
    ):
        artifact = tmp_path / f"ppu-recipe-model_sanity-{case}-900-{attempt}"
        artifact.mkdir()
        (artifact / "summary.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "failure_reason": reason,
                    "gsm8k": {"score": score, "evaluated_samples": 1319},
                    "micro_e2e": micro,
                }
            )
        )

    def job(case, attempt, conclusion, hardware="zhenwu_m890"):
        return {
            "name": f"PR Nightly Recipe ({hardware}) / Model sanity & micro-E2E {case}",
            "started_at": f"2026-01-01T0{attempt}:00:00Z",
            "completed_at": f"2026-01-01T0{attempt}:10:00Z",
            "conclusion": conclusion,
        }

    def report(case_spec, outcome, *snapshots):
        current, gh, _ = make_controller(
            {"inputs": {**INPUTS, "case_id": case_spec}},
            {
                "NEEDS": json.dumps(
                    {
                        "select": {
                            "result": "success",
                            "outputs": {"recipe_models": case_spec},
                        },
                        "build": {"result": "success"},
                        "recipe": {"result": outcome},
                    }
                ),
                "SUMMARY_DIR": str(tmp_path),
                "GITHUB_RUN_ATTEMPT": str(len(snapshots)),
            },
        )
        paths = []
        for number, jobs in enumerate(snapshots if len(snapshots) > 1 else (), 1):
            path = f"/actions/runs/900/attempts/{number}/jobs"
            paths.append(ROOT + path)
            if isinstance(jobs, Exception):
                gh.add("GET", ROOT + path, jobs, params={"per_page": 100, "page": 1})
                break
            else:
                # Even carried-over executions get new IDs and attempt numbers.
                gh.page(
                    path,
                    [
                        {**row, "id": 100 * number + i, "run_attempt": number}
                        if isinstance(row, dict)
                        else row
                        for i, row in enumerate(jobs)
                    ],
                    "jobs",
                )
        gh.page(COMMENTS, [])
        gh.add("POST", ROOT + COMMENTS, {})
        control = NightlyController(gh, current.event, current.env)
        if outcome == "success":
            control.report()
        else:
            with pytest.raises(
                module().Rejected,
                match={"cancelled": "Cancelled", "failure": "Failed"}[outcome],
            ):
                control.report()
        assert [path for _, path, *_ in gh.calls if path.endswith("/jobs")] == paths
        return reply(gh)

    minimax = job("minimax-m3", 1, "success")
    glm_failed = job("glm-5.3", 1, "failure")
    glm_passed = job("glm-5.3", 2, "success")
    deepseek_failed = job("deepseek-v4-flash", 1, "failure")
    setup_failed = job("deepseek-v4-flash", 2, "failure")
    flash = job("glm-5.3-flash", 1, "success")

    qwen = job("qwen3.8-27b-810e", 1, "success", "zhenwu_810e")
    body = report(
        "qwen3.8-27b-810e,glm-5.3",
        "success",
        [glm_failed, qwen],
        [glm_passed, qwen],
    )
    assert "(2/2 passed)" in body
    assert "| `qwen3.8-27b-810e` | recipe | pass | 92.00% (1319) | pass | — |" in body
    assert body.index("| `qwen3.8-27b-810e`") < body.index("| `glm-5.3`")

    # Attempt 1 reads its summary without querying the jobs API.
    assert "- GSM8K: 91.00% (1319 samples)" in report(
        "minimax-m3", "success", [minimax]
    )

    # Case A: An unchanged job (even with a null conclusion) proves reuse.
    for carried in (minimax, {**minimax, "conclusion": None}):
        body = report(
            "minimax-m3,glm-5.3",
            "success",
            [carried, glm_failed],
            [carried, glm_passed],
        )
        assert (
            f"PR Nightly `minimax-m3,glm-5.3` at `{SHA}` — **Passed** (2/2 passed)"
            in body
        )
        assert "| `minimax-m3` | recipe | pass | 91.00% (1319) | pass | — |" in body
        assert "| `glm-5.3` | recipe | pass | 93.00% (1319) | pass | — |" in body

    # Case B: deepseek-v4-flash was rerun in attempt 2 and cancelled before
    # uploading attempt-2 summary; must NOT fall back to attempt-1 failure summary.
    body = report(
        "minimax-m3,deepseek-v4-flash",
        "cancelled",
        [minimax, deepseek_failed],
        [minimax, job("deepseek-v4-flash", 2, "cancelled")],
    )
    assert "(1/2 passed)" in body
    assert "| `minimax-m3` | recipe | pass | 91.00% (1319) | pass | — |" in body
    assert "| `deepseek-v4-flash` | recipe | cancelled | — | — | — |" in body

    # Case C: Same lane partial rerun where one case passed on attempt 1 and a
    # sibling case failed on attempt 2 without an attempt-2 summary.
    body = report(
        "glm-5.3-flash,deepseek-v4-flash",
        "failure",
        [flash, deepseek_failed],
        [flash, setup_failed],
    )
    assert "(1/2 passed)" in body
    assert "| `glm-5.3-flash` | recipe | pass | 94.00% (1319) | pass | — |" in body
    assert "| `deepseek-v4-flash` | recipe | unavailable | — | — | — |" in body

    # Case D: Attempt 3 reuses the original pass and two different attempt-2 failures.
    retention_failed = job("qwen3.8-flash-next", 2, "failure")
    body = report(
        "minimax-m3,deepseek-v4-flash,qwen3.8-flash-next,glm-5.3-flash",
        "failure",
        [minimax, deepseek_failed, job("qwen3.8-flash-next", 1, "failure"), flash],
        [minimax, setup_failed, retention_failed, flash],
        [minimax, setup_failed, retention_failed, job("glm-5.3-flash", 3, "success")],
    )
    assert "(2/4 passed)" in body
    assert "| `minimax-m3` | recipe | pass | 91.00% (1319) | pass | — |" in body
    assert "| `deepseek-v4-flash` | recipe | unavailable | — | — | — |" in body
    assert (
        "| `qwen3.8-flash-next` | recipe | fail | 96.00% (1319) | pass | "
        "`private_retention_failed` |" in body
    )
    assert "| `glm-5.3-flash` | recipe | pass | 95.00% (1319) | pass | — |" in body

    # Case E: Malformed metadata invalidates the whole scan, even after a valid job.
    first = [minimax, deepseek_failed]
    for jobs in (
        *(
            [minimax, {**setup_failed, field: value}]
            for field, value in (
                ("conclusion", {"value": "failure"}),
                ("conclusion", ["failure"]),
                ("conclusion", 42),
                ("started_at", 123),
                ("completed_at", 123),
            )
        ),
        [minimax, minimax],
        [minimax, None],
    ):
        body = report("minimax-m3,deepseek-v4-flash", "success", first, jobs)
        assert "(0/2 passed)" in body
        assert "| `minimax-m3` | recipe | unavailable | — | — | — |" in body
        assert "| `deepseek-v4-flash` | recipe | unavailable | — | — | — |" in body
        body = report("minimax-m3", "success", first, jobs)
        assert "**Passed**" in body and "GSM8K:" not in body

    # Case F: API failures or a missing latest job cannot prove a historical pass.
    first = [minimax, glm_failed]
    for snapshots in (
        (http_error(503), [job("minimax-m3", 2, "success"), glm_passed]),
        (first, http_error(503)),
        (first, [glm_passed]),
    ):
        body = report("minimax-m3,glm-5.3", "success", *snapshots)
        assert "**Passed** (1/2 passed)" in body
        assert "| `minimax-m3` | recipe | unavailable | — | — | — |" in body
        assert "| `glm-5.3` | recipe | pass | 93.00% (1319) | pass | — |" in body
        body = report("minimax-m3", "success", *snapshots)
        assert "**Passed**" in body and "GSM8K:" not in body

    # A successful empty snapshot does not authorize even a current summary.
    body = report("glm-5.3", "success", first, [])
    assert "**Passed**" in body and "GSM8K:" not in body

    # Missing timestamps cannot prove reuse, and absent jobs do not count.
    incomplete = {key: deepseek_failed[key] for key in ("name", "conclusion")}
    body = report(
        "minimax-m3,deepseek-v4-flash", "failure", [minimax, incomplete], [incomplete]
    )
    assert "| `minimax-m3` | recipe | unavailable | — | — | — |" in body
    assert "| `deepseek-v4-flash` | recipe | unavailable | — | — | — |" in body


@pytest.mark.parametrize(
    ("labels", "expected_run_all"),
    [
        ([{"name": "ready"}], "false"),
        ([{"name": "ready-run-all-tests"}], "true"),
        ([{"name": "ready"}, {"name": "ready-run-all-tests"}], "true"),
    ],
)
def test_validate_emits_run_all_tests_and_changed_files_for_selector(
    labels, expected_run_all, github_output
):
    files = [
        {
            "filename": "tests/ppu/policy/models/glm-5.3-decode.yaml",
            "status": "modified",
        },
        {
            "filename": "tests/ppu/README.md",
            "previous_filename": "tests/ppu/OLD_README.md",
            "status": "renamed",
        },
    ]
    control, gh, _ = executor_setup()
    gh.add(
        "GET",
        ROOT + "/pulls/7",
        {**PR, "labels": labels, "changed_files": len(files)},
    )
    gh.page("/pulls/7/files", files)
    gh.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"
    assert outputs["run_all_tests"] == expected_run_all
    if expected_run_all == "true":
        assert outputs["changed_files"] == ""
        assert not any(path.endswith("/pulls/7/files") for _, path, _, _ in gh.calls)
        return
    assert json.loads(outputs["changed_files"]) == [
        "tests/ppu/policy/models/glm-5.3-decode.yaml",
        "tests/ppu/README.md",
        "tests/ppu/OLD_README.md",
    ]


@pytest.mark.parametrize("extra_byte", [False, True])
def test_validate_bounds_changed_files_json(extra_byte, github_output):
    # Both names of a rename and JSON escaping contribute to the wire size.
    suffix = "源" * 80 + "/" + "a" * 21
    files = [
        {
            "filename": f"src/{i:02}/{suffix}",
            "previous_filename": f"old/{i:02}/{suffix}",
            "status": "renamed",
        }
        for i in range(32)
    ]
    if not extra_byte:
        files[-1]["filename"] = files[-1]["filename"][:-1]
    names = [f[k] for f in files for k in ("filename", "previous_filename")]
    encoded = json.dumps(names, separators=(",", ":"))
    assert len(encoded.encode()) == 32768 + int(extra_byte)
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": len(files)})
    gh.page("/pulls/7/files", files)
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"
    assert outputs["run_all_tests"] == ("true" if extra_byte else "false")
    assert outputs["changed_files"] == ("" if extra_byte else encoded)


def test_validate_rejects_control_char_repo_path(github_output):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "changed_files": 1})
    gh.page("/pulls/7/files", [{"filename": "docs/bad\nline.md", "status": "modified"}])
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["skip_ppu"] == "false"
    assert outputs["run_all_tests"] == "true"
    assert outputs["changed_files"] == ""


@pytest.mark.parametrize(
    "path", ["tests/ppu/README.md", "tests/upstream_reuse/modules/kv_cache.json"]
)
def test_validate_ready_run_all_tests_overrides_skip_ppu_and_over_300_files(
    path, github_output
):
    control1, gh1, _ = executor_setup()
    files = [{"filename": path, "status": "modified"}]
    gh1.add(
        "GET",
        ROOT + "/pulls/7",
        {
            **PR,
            "base": {**PR["base"], "ref": "main"},
            "labels": [{"name": "ready-run-all-tests"}],
            "changed_files": 1,
        },
    )
    gh1.page("/pulls/7/files", files)
    gh1.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    control1.validate()
    parsed1 = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert parsed1["skip_ppu"] == "false"
    assert parsed1["run_all_tests"] == "true"
    assert parsed1["upstream_reuse_only"] == "false"

    github_output.write_text("", encoding="utf-8")
    control2, gh2, _ = executor_setup()
    gh2.add(
        "GET",
        ROOT + "/pulls/7",
        {**PR, "labels": [{"name": "ready"}], "changed_files": 301},
    )
    gh2.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    control2.validate()
    parsed2 = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert parsed2["skip_ppu"] == "false"
    assert parsed2["run_all_tests"] == "true"
    assert parsed2["changed_files"] == ""


REUSE_LAUNCHER = "scripts/ci/ppu_upstream_reuse.sh"


@pytest.mark.parametrize(
    "extra_path,expected",
    [
        (None, "true"),
        ("tests/upstream_reuse/modules/prefix_caching.json", "true"),
        ("tests/upstream_reuse/modules/new_module.json", "true"),
        ("tests/upstream_reuse/modules/invalid-name.json", "false"),
        ("tests/upstream_reuse/modules/spec_decode.json.bak", "false"),
        ("tests/upstream_reuse/config_fixtures/org/model/config.json", "false"),
        ("tests/upstream_reuse/config_fixtures/helper.py", "false"),
        ("scripts/ci/ppu_reuse_pytest.py", "false"),
        ("scripts/ci/ppu_reuse_runner.py", "false"),
        ("tests/conftest.py", "false"),
        ("vllm_sail/platform.py", "false"),
        (".github/vllm-main-verified.commit", "false"),
        (".github/workflows/_ppu-upstream-reuse.yaml", "false"),
        (REUSE_LAUNCHER, "false"),
    ],
)
def test_validate_selects_upstream_reuse_only_for_module_lists(
    extra_path, expected, github_output
):
    control, gh, _ = executor_setup()
    files = [
        {"filename": "tests/upstream_reuse/modules/kv_cache.json", "status": "modified"}
    ]
    if extra_path:
        files.append({"filename": extra_path, "status": "modified"})
    gh.add(
        "GET",
        ROOT + "/pulls/7",
        {**PR, "base": {**PR["base"], "ref": "main"}, "changed_files": len(files)},
    )
    gh.page("/pulls/7/files", files)
    launcher_tree = tree_payload(
        [tree_entry(path) for path in module().REUSE_LAUNCHERS]
    )
    add_tree(gh, SHA, launcher_tree)
    add_tree(gh, ENV["GITHUB_SHA"], launcher_tree)
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["upstream_reuse_only"] == expected
    assert set(json.loads(outputs["changed_files"])) == {f["filename"] for f in files}
    assert outputs["skip_ppu"] == outputs["run_all_tests"] == "false"


@pytest.mark.parametrize(
    "candidate_tree",
    [
        pytest.param(
            tree_payload([tree_entry(REUSE_LAUNCHER, oid=OLD)]), id="old-launcher"
        ),
        pytest.param(
            tree_payload(
                [
                    tree_entry(p, oid=OLD if p.endswith(".commit") else BLOB)
                    for p in module().REUSE_LAUNCHERS
                ]
            ),
            id="stale-upstream-pin",
        ),
        pytest.param(
            tree_payload(
                [
                    tree_entry(p, oid=OLD if p.endswith("ppu_ci_deps.sh") else BLOB)
                    for p in module().REUSE_LAUNCHERS
                ]
            ),
            id="different-runtime",
        ),
        pytest.param(tree_payload([tree_entry(REUSE_LAUNCHER)]), id="missing-runner"),
        pytest.param(tree_payload([]), id="missing-launcher"),
        pytest.param(http_error(503), id="tree-unavailable"),
    ],
)
def test_validate_keeps_regular_ppu_lanes_when_reuse_launcher_cannot_be_verified(
    candidate_tree, github_output
):
    control, gh, _ = executor_setup()
    gh.add("GET", ROOT + "/pulls/7", {**PR, "base": {**PR["base"], "ref": "main"}})
    gh.page(
        "/pulls/7/files",
        [
            {
                "filename": "tests/upstream_reuse/modules/kv_cache.json",
                "status": "modified",
            }
        ],
    )
    add_tree(gh, SHA, candidate_tree)
    add_tree(
        gh,
        ENV["GITHUB_SHA"],
        tree_payload([tree_entry(p) for p in module().REUSE_LAUNCHERS]),
    )
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["upstream_reuse_only"] == outputs["skip_ppu"] == "false"


@pytest.mark.parametrize(
    "base,changed,previous_filename",
    [("release/next", 1, None), ("main", 2, None), ("main", 1, "tests/ut/case.py")],
)
def test_validate_keeps_other_ci_for_release_incomplete_or_mixed_scope(
    base, changed, previous_filename, github_output
):
    control, gh, _ = executor_setup()
    file = {
        "filename": "tests/upstream_reuse/modules/kv_cache.json",
        "status": "modified",
    }
    if previous_filename:
        file.update(status="renamed", previous_filename=previous_filename)
    gh.add(
        "GET",
        ROOT + "/pulls/7",
        {**PR, "base": {**PR["base"], "ref": base}, "changed_files": changed},
    )
    gh.page("/pulls/7/files", [file])
    control.validate()
    outputs = dict(
        line.split("=", 1) for line in github_output.read_text().splitlines()
    )
    assert outputs["upstream_reuse_only"] == outputs["skip_ppu"] == "false"


def test_skip_ppu_constants_synced_with_selector_neutral_companion_set():
    from scripts.ci import ppu_e2e_select

    mod = module()
    neutral = ppu_e2e_select._is_neutral_companion
    assert all(neutral(path) for path in mod.SKIP_PPU_FILES)
    assert all(neutral(prefix + "x") for prefix in mod.SKIP_PPU_PREFIXES)
    assert neutral("tests/ut/test_unlisted.py")
    assert not mod.plan.skip_ppu(["tests/ut/test_unlisted.py"])
    assert not neutral("vllm_sail/platform.py")
    assert "scripts/ci/ppu_ci_pyyaml.sh" in mod.CI_REUSE_FILES
    assert "scripts/ci/ppu_build_image.json" in mod.REUSE_LAUNCHERS
    assert "scripts/ci/ppu_build_image.json" in mod.CI_REUSE_FILES
    for helper in (
        "scripts/ci/ppu_k8s_recipe_collect.py",
        "scripts/ci/ppu_ci_images.py",
    ):
        assert helper in mod.REUSE_LAUNCHERS
        assert helper in mod.CI_REUSE_FILES


@pytest.mark.parametrize("mode", ["validate", "report"])
def test_cli_executor_modes_fall_back_to_env_when_event_file_missing(
    tmp_path, github_output, mode
):
    control, gh, _ = executor_setup()
    gh.routes.pop(("GET", ROOT, ()), None)
    gh.add(
        "GET",
        ROOT + "/pulls/7",
        {**PR, "base": {**PR["base"], "ref": "main"}},
    )
    env = {
        **control.env,
        "GITHUB_EVENT_PATH": str(tmp_path / "missing-event.json"),
        "INPUTS_JSON": json.dumps(INPUTS),
        "DEFAULT_BRANCH": "main",
    }
    assert module().main([mode], env=env, github=gh, sleep=lambda _: None) == 0
    assert not any(call[1] == ROOT for call in gh.calls)
    if mode == "validate":
        outputs = dict(
            line.split("=", 1) for line in github_output.read_text().splitlines()
        )
        assert outputs["run_cpu"] == "false"
        assert outputs["pr_head_ref"] == "feature/ci"
    else:
        assert gh.writes(f"/statuses/{SHA}")[-1][2]["state"] == "success"


def test_cli_validate_falls_back_to_api_default_branch_when_env_empty(tmp_path):
    control, gh, _ = executor_setup()
    env = {
        **control.env,
        "GITHUB_EVENT_PATH": str(tmp_path / "missing-event.json"),
        "INPUTS_JSON": json.dumps(INPUTS),
        "DEFAULT_BRANCH": "  ",
    }
    assert module().main(["validate"], env=env, github=gh, sleep=lambda _: None) == 0
    assert any(call[1] == ROOT for call in gh.calls)


@pytest.mark.parametrize("mode", ["command", "preview"])
def test_cli_event_modes_fail_closed_without_event_file(tmp_path, mode):
    env = {
        **ENV,
        "GITHUB_EVENT_PATH": str(tmp_path / "missing-event.json"),
        "INPUTS_JSON": json.dumps(INPUTS),
        "DEFAULT_BRANCH": "main",
    }
    with pytest.raises(FileNotFoundError):
        module().main([mode], env=env, github=FakeGitHub(), sleep=lambda _: None)


@pytest.mark.parametrize(
    "event_content,inputs_json",
    [
        *(pytest.param(None, value) for value in (None, "", "{bad", "[]", "null")),
        pytest.param(
            "{bad-json", json.dumps(INPUTS), id="corrupt-event-with-valid-inputs"
        ),
    ],
)
def test_cli_validate_fails_closed_on_invalid_event_or_inputs_json(
    tmp_path, event_content, inputs_json
):
    event_path = tmp_path / "event.json"
    if event_content is not None:
        event_path.write_text(event_content)
    summary = tmp_path / "summary.txt"
    env = {
        **ENV,
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    if inputs_json is not None:
        env["INPUTS_JSON"] = inputs_json
    assert module().main(["validate"], env=env, github=FakeGitHub()) == 1
    assert "validation failed" in summary.read_text().lower()


def wheel_donor_cli_env(event_path, **overrides):
    return {
        **ENV,
        "GITHUB_TOKEN": "fixture",
        "GITHUB_API_URL": "https://api.github.example",
        "CANDIDATE_SHA": SHA,
        "GITHUB_EVENT_PATH": str(event_path),
        **overrides,
    }


@pytest.mark.parametrize(
    "extra_env,event_branch,expect_root_call",
    [
        pytest.param({"DEFAULT_BRANCH": "main"}, None, False, id="environment"),
        pytest.param({}, None, True, id="repository-api"),
        pytest.param({"DEFAULT_BRANCH": ""}, "main", False, id="event-file"),
    ],
)
def test_wheel_donors_main_resolves_default_branch_before_lookup(
    tmp_path, github_output, extra_env, event_branch, expect_root_call
):
    from scripts.ci import ppu_wheel_donors

    event_path = tmp_path / "event.json"
    if event_branch is not None:
        event_path.write_text(
            json.dumps({"repository": {"default_branch": event_branch}})
        )
    gh = FakeGitHub()
    if expect_root_call:
        gh.add("GET", ROOT, {"default_branch": "main"})
    nightly_runs = f"/actions/workflows/{ppu_wheel_donors.NIGHTLY_WHEELS}/runs"
    gh.page(
        nightly_runs,
        [],
        "workflow_runs",
        limit=1,
        page_size=5,
        branch="main",
        event="schedule",
        status="completed",
    )
    gh.page(RUNS, [], "workflow_runs", event="workflow_dispatch", status="success")
    ppu_wheel_donors.main(env=wheel_donor_cli_env(event_path, **extra_env), github=gh)
    assert any(call[1] == ROOT for call in gh.calls) is expect_root_call
    assert any(call[1] == ROOT + nightly_runs for call in gh.calls)


def test_wheel_donors_main_fails_closed_on_corrupt_event_file(tmp_path):
    from scripts.ci import ppu_wheel_donors

    bad_event = tmp_path / "event.json"
    bad_event.write_text("{bad")
    with pytest.raises(json.JSONDecodeError):
        ppu_wheel_donors.main(
            env=wheel_donor_cli_env(bad_event, DEFAULT_BRANCH="main"),
            github=FakeGitHub(),
        )
