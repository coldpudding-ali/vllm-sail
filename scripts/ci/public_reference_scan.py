# SPDX-License-Identifier: Apache-2.0
"""Warn about public-facing references in the added lines of a Git diff."""

from __future__ import annotations

import re
import sys

TICKET = re.compile(r"\baone(?:[ \t]*#[ \t]*|[ \t]+)[0-9]+\b", re.IGNORECASE)
HOST = re.compile(
    r"(?<![a-z0-9.-])(?:[a-z0-9-]+\.)*"
    r"(?:alibaba-inc\.com|t-head\.cn|alipay\.net|code\.alipay\.com|aliyun-inc\.com)"
    r"(?![a-z0-9-]|\.[a-z0-9-])",
    re.IGNORECASE,
)
PUBLIC_HOST = "download.t-head.cn"
REDACTION_TEST = "b/tests/ut/test_upstream_post_merge.py"
FIXTURE_HOST = re.compile(
    r"fixture-(?:(?:registry|pypi)\.eng\.t-head\.cn|(?:artifact|ci)\.alibaba-inc\.com)"
)
# Exact assertions and bare-domain inputs used to exercise the redaction policy.
REDACTION_LINES = {
    '"eng.t-head.cn",',
    '"alibaba-inc.com",',
    '"bare_domain=eng.t-head.cn",',
    '"bare_corp=alibaba-inc.com",',
    'target_signature="eng.t-head.cn",',
    'assert "t-head.cn" not in txt.lower()',
}

GIT_CONFIG = re.compile(r"\bgit\s+(?:(?:--no-pager|-[cC]\s+\S+)\s+)*config\b[^|;&]*")
# A full list or a regular-expression lookup can print rewrite keys even
# when the command itself never mentions "url" or "insteadOf".
CONFIG_DUMP = re.compile(r"\s(?:list|--list|-z?lz?|--(?:get-)?regexp)\b")
MUTATION = re.compile(
    r"\s(?:--(?:unset(?:-all)?|add|replace-all|remove-section)|set|unset|remove-section)\b"
)
# These existing queries are consumed by a loop or an exit-status check, not logged.
CONSUMED_QUERIES = {
    "b/.github/workflows/_ppu-build.yaml": {
        r"done < <(git config --${scope} --get-regexp '^url\..*\.insteadof$' 2>/dev/null | "
        r"""awk '$2 ~ /github\.com/ {sub(/\.insteadof$/, "", $1); print $1}')""",
        r"if git config --${scope} --get-regexp '^url\..*\.insteadof$' 2>/dev/null | "
        r"awk '$2 ~ /github\.com/ {found=1} END {exit !found}'; then",
    },
    "b/.github/workflows/upstream-canary.yaml": {
        r"for key in $(git config --system --name-only --get-regexp '^url\..*\.insteadof$' 2>/dev/null || true); do",
    },
}
WARNINGS = (
    "Internal ticket reference detected in PR additions.",
    "Internal host or code link detected in PR additions.",
    "Unfiltered Git insteadOf query detected in PR additions.",
)


def unfiltered_query(line):
    for match in GIT_CONFIG.finditer(line):
        command = match[0].lower()
        if CONFIG_DUMP.search(command) or (
            "insteadof" in command and not MUTATION.search(command)
        ):
            return True
    return False


def scan_diff(lines):
    findings = set()
    path, in_hunk = "", False
    for raw in lines:
        if raw.startswith("diff --git "):
            path, in_hunk = "", False
        elif raw.startswith("@@ "):
            in_hunk = True
        elif not in_hunk and raw.startswith("+++ "):
            path = raw[4:].rstrip("\n")
        elif in_hunk and raw.startswith("+"):
            line = raw[1:].strip()
            if TICKET.search(line):
                findings.add(WARNINGS[0])
            redaction_test = path == REDACTION_TEST
            if not (redaction_test and line in REDACTION_LINES) and any(
                host[0].lower() != PUBLIC_HOST
                and not (redaction_test and FIXTURE_HOST.fullmatch(host[0].lower()))
                for host in HOST.finditer(line)
            ):
                findings.add(WARNINGS[1])
            if line not in CONSUMED_QUERIES.get(path, ()) and unfiltered_query(line):
                findings.add(WARNINGS[2])
    return findings


if __name__ == "__main__":
    for warning in sorted(scan_diff(sys.stdin)):
        print(f"::warning::{warning}")
