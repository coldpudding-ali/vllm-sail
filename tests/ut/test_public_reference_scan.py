# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from scripts.ci import public_reference_scan as scanner

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci/public_reference_scan.py"
WORKFLOW = ROOT / ".github/workflows/public-reference-scan.yaml"
TICKET_WORD = "Aone"
ARTIFACT_HOST = ".".join(("fixture-only-mirror", "eng", "t-head", "cn"))
CODE_HOST = ".".join(("fixture-only-code", "alibaba-inc", "com"))
QUERY = "git " r"config --system --get-regexp '^url\..*\.insteadof$'"


def patch(*lines, path="b/sample.txt"):
    return [
        f"diff --git a/sample.txt {path}\n",
        f"+++ {path}\n",
        "@@ -1 +1 @@\n",
        *lines,
    ]


@pytest.mark.parametrize("sep", ["#", " "])
def test_scan_detects_both_ticket_forms(sep):
    assert scanner.scan_diff(patch(f"+{TICKET_WORD}{sep}12345678\n")) == {
        scanner.WARNINGS[0]
    }


@pytest.mark.parametrize(
    "line",
    [
        f"FROM {ARTIFACT_HOST}:443/image:latest",
        f"https://{ARTIFACT_HOST}/wheel?signature=secret",
        f"https://{CODE_HOST}/team/project",
        "https://" + ".".join(("code", "alipay", "com")) + "/team/project",
        f"git@{CODE_HOST}:team/project.git",
    ],
)
def test_scan_detects_internal_artifacts_and_code_links(line):
    assert scanner.scan_diff(patch(f"+{line}\n")) == {scanner.WARNINGS[1]}


@pytest.mark.parametrize("sink", ["", " 2>/dev/null", " | cat", " | tee export.txt"])
def test_scan_flags_unfiltered_git_queries(sink):
    assert scanner.scan_diff(patch(f"+{QUERY}{sink}\n")) == {scanner.WARNINGS[2]}


@pytest.mark.parametrize(
    "args",
    [
        "--list",
        "-l",
        "list",
        "--show-origin --list",
        "--global -l | grep -i insteadOf",
        "list --show-scope",
        "--list | grep -i insteadOf",
        "--get-regexp '^url'",
        "--get-regexp '.*'",
        "get --show-names --regexp '^url'",
        "--system --name-only --get-regexp '^url'",
        "-zl",
    ],
)
def test_scan_flags_git_config_dumps(args):
    assert scanner.scan_diff(patch(f"+git config {args}\n")) == {scanner.WARNINGS[2]}


@pytest.mark.parametrize(
    "args",
    [
        "--get core.ignorecase",
        "get --all core.ignorecase",
        "--unset-all url.example.insteadOf",
        "unset --all url.example.insteadOf",
        "set url.example.insteadOf example",
        "--add url.example.insteadOf example",
        "--get alias.list",
    ],
)
def test_scan_allows_specific_reads_and_mutations(args):
    assert not scanner.scan_diff(patch(f"+git config {args}\n"))


def test_scan_ignores_deleted_and_context_lines_and_patch_headers():
    assert not scanner.scan_diff(
        patch(
            f"-{TICKET_WORD}#12345678\n",
            f" {ARTIFACT_HOST}\n",
            f" {QUERY}\n",
            "+a benign reference to a public artifact\n",
            path=f"b/{ARTIFACT_HOST}",
        )
    )
    assert scanner.scan_diff(patch(f"+++ {ARTIFACT_HOST}\n")) == {scanner.WARNINGS[1]}


def test_scan_redaction_exceptions_do_not_hide_other_references():
    suffix = ".".join(("eng", "t-head", "cn"))
    fixture = f"fixture-registry.{suffix}"
    path = "b/tests/ut/test_upstream_post_merge.py"
    assert not scanner.scan_diff(patch(f'+"{fixture}"\n', f'+"{suffix}",\n', path=path))
    assert scanner.scan_diff(patch(f"+{fixture}\n")) == {scanner.WARNINGS[1]}
    assert scanner.scan_diff(patch(f"+{fixture}, {ARTIFACT_HOST}\n", path=path)) == {
        scanner.WARNINGS[1]
    }
    redaction_rule = r'+r"(?:alibaba-inc\.com|t-head\.cn)"'
    assert not scanner.scan_diff(patch(redaction_rule))
    public_host = "download.t-head.cn"
    assert not scanner.scan_diff(patch(f"+https://{public_host}/public/image\n"))


def test_scan_allows_only_the_existing_consumed_git_queries():
    for path in (
        ".github/workflows/_ppu-build.yaml",
        ".github/workflows/upstream-canary.yaml",
    ):
        queries = [
            line.strip()
            for line in (ROOT / path).read_text().splitlines()
            if "git config" in line and "--get-regexp" in line
        ]
        assert queries
        for line in queries:
            assert not scanner.scan_diff(patch(f"+{line}\n", path=f"b/{path}"))
            assert scanner.scan_diff(patch(f"+{line}\n")) == {scanner.WARNINGS[2]}
    removal = "git config --system --unset-all 'url.https://github.com/.insteadOf'"
    assert not scanner.scan_diff(patch(f"+{removal}\n"))


def test_scan_warns_without_echoing_content_or_path():
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT)],
        input="".join(
            patch(
                f"+{TICKET_WORD}#12345678 ::error::inject\n",
                f"+https://{ARTIFACT_HOST}/pkg?signature=secret\n",
                f"+{QUERY}\n",
                path="b/secret-filename",
            )
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == {
        f"::warning::{msg}" for msg in scanner.WARNINGS
    }
    assert not result.stderr


def test_workflow_warns_when_trusted_base_has_no_scanner(tmp_path):
    workflow = WORKFLOW.read_text()
    assert "pull_request:\n    branches: [main]" in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "ref: ${{ github.event.pull_request.base.sha }}" in workflow
    assert "persist-credentials: false" in workflow
    command = dedent(workflow.split("        run: |\n", 1)[1])
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        result.stdout
        == "::warning::Public reference scan unavailable until the scanner lands on main.\n"
    )
    assert not result.stderr
