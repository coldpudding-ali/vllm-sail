# SPDX-License-Identifier: Apache-2.0
"""Collect deterministic git and GitHub evidence for vLLM SAIL Release Notes."""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_REPO = "vllm-project/vllm-sail"
PR_BATCH_SIZE = 25
MAX_ORIGIN_PRS = 40
WATCHED_FILES = (
    ".github/vllm-main-verified.commit",
    ".github/vllm-release-tag.commit",
    "vllm_sail/envs.py",
    "requirements/ppu.txt",
    "pyproject.toml",
    "docs/user_guide/supported_features.md",
    "docs/user_guide/configuration.md",
    "docs/getting_started/installation.md",
    "recipes/models/",
    "tests/ppu/policy/",
    "tests/e2e/models/_golden/",
    "scripts/ci/ppu_sanity_810e.json",
    "scripts/ci/ppu_sanity_890.json",
    "scripts/ci/ppu_e2e_models.json",
)


def run_cmd(cmd: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(cmd, text=True, cwd=cwd).strip()


def try_git_show(ref: str, path: str, *, cwd: Path) -> str | None:
    proc = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    return proc.stdout if proc.returncode == 0 else None


def parse_envs_source(source: str | None) -> dict[str, str]:
    """Parse runtime environment variable defaults from vllm_sail/envs.py via AST."""
    if not source:
        return {}
    tree = ast.parse(source)
    result: dict[str, str] = {}
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                value_node = node.value
        if target_name != "environment_variables" or not isinstance(
            value_node, ast.Dict
        ):
            continue
        for idx, key_node in enumerate(value_node.keys):
            val_node = value_node.values[idx]
            if not (
                isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)
            ):
                continue
            env_name = key_node.value
            if isinstance(val_node, ast.Call) and len(val_node.args) >= 2:
                result[env_name] = ast.unparse(val_node.args[1])
            else:
                result[env_name] = ast.unparse(val_node)
    return result


def diff_envs(old_src: str | None, new_src: str | None) -> dict[str, Any]:
    old_map = parse_envs_source(old_src)
    new_map = parse_envs_source(new_src)
    added = {k: new_map[k] for k in sorted(new_map) if k not in old_map}
    removed = {k: old_map[k] for k in sorted(old_map) if k not in new_map}
    changed = {
        k: {"old": old_map[k], "new": new_map[k]}
        for k in sorted(new_map)
        if k in old_map and old_map[k] != new_map[k]
    }
    return {"added": added, "removed": removed, "changed": changed}


def parse_requirements(text: str | None) -> list[str]:
    if not text:
        return []
    items: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return items


def diff_requirements(
    old_text: str | None, new_text: str | None
) -> dict[str, list[str]]:
    old_set = set(parse_requirements(old_text))
    new_set = set(parse_requirements(new_text))
    return {
        "added": sorted(new_set - old_set),
        "removed": sorted(old_set - new_set),
    }


def extract_template_section(body: str, heading_regex: str) -> str:
    match = re.search(heading_regex + r"[^\n]*\n(.*?)(?=\n### |\Z)", body, re.S | re.I)
    if not match:
        return ""
    cleaned = re.sub(r"<!--.*?-->", "", match.group(1), flags=re.S).strip()
    return cleaned


def classify_pr(title: str, labels: list[str]) -> str:
    label_set = {lbl.lower() for lbl in labels}
    if "breaking-change" in label_set:
        return "breaking"
    if "model" in label_set:
        return "model"
    if "perf" in label_set or "kernel-perf" in label_set:
        return "perf"
    if "documentation" in label_set:
        return "doc"
    if "ci" in label_set:
        return "ci"

    prefixes = [p.lower() for p in re.findall(r"\[([^\]]+)\]", title)]
    low = title.lower()
    if any(p in ("backport",) for p in prefixes):
        return "backport"
    if any(p in ("ci", "test") for p in prefixes) or low.startswith(
        ("feat(ci)", "ci(")
    ):
        return "ci"
    if any(p in ("build", "upstream", "tooling") for p in prefixes):
        return "build"
    if any(p in ("doc", "docs") for p in prefixes):
        return "doc"
    if any(p in ("feature", "feat") for p in prefixes) or low.startswith("feat"):
        return "feature"
    if any(p in ("perf",) for p in prefixes):
        return "perf"
    if any(p in ("bugfix", "fix") for p in prefixes) or low.startswith("fix"):
        return "bugfix"
    if any(p in ("refactor",) for p in prefixes):
        return "refactor"
    if "bug" in label_set or "accuracy" in label_set:
        return "bugfix"
    if "enhancement" in label_set or "feature" in label_set:
        return "feature"
    return "other"


def extract_referenced_prs(pr: dict[str, Any], repo: str) -> list[int]:
    """Find same-repo PR numbers referenced in backport/sync PR titles or bodies."""
    title_low = pr["title"].lower()
    is_bundle = any(
        token in title_low
        for token in ("backport", "sync", "cherry-pick", "conflict resolved", "pr#")
    )
    if not is_bundle:
        return []
    text = f"{pr['title']}\n{pr['body']}"
    refs: set[int] = set()
    repo_esc = re.escape(repo)
    for match in re.finditer(rf"github\.com/{repo_esc}/pull/(\d{{1,6}})\b", text):
        num = int(match.group(1))
        if num != pr["number"]:
            refs.add(num)
    for match in re.finditer(r"(?<![A-Za-z0-9_/-])(?:PR\s*#|#)(\d{1,6})\b", text):
        prefix_window = text[max(0, match.start() - 32) : match.start()]
        if re.search(r"[A-Za-z0-9_-]+(?:for-sail|/[A-Za-z0-9_.-]+)\s+$", prefix_window):
            continue
        num = int(match.group(1))
        if num != pr["number"]:
            refs.add(num)
    return sorted(refs)


def fetch_prs_graphql(
    repo: str, pr_numbers: list[int], *, allow_missing: bool = False
) -> list[dict[str, Any]]:
    if not pr_numbers:
        return []
    owner, name = repo.split("/", 1)
    records: list[dict[str, Any]] = []
    for start in range(0, len(pr_numbers), PR_BATCH_SIZE):
        batch = pr_numbers[start : start + PR_BATCH_SIZE]
        if allow_missing:
            fields = [
                (
                    f"pr{num}: issueOrPullRequest(number: {num}) {{ "
                    "__typename ... on PullRequest { "
                    "number title url state mergedAt "
                    "author { login } "
                    "labels(first: 20) { nodes { name } } "
                    "body } }"
                )
                for num in batch
            ]
        else:
            fields = [
                (
                    f"pr{num}: pullRequest(number: {num}) {{ "
                    "number title url state mergedAt "
                    "author { login } "
                    "labels(first: 20) { nodes { name } } "
                    "body }"
                )
                for num in batch
            ]
        query = (
            f'query {{ repository(owner: "{owner}", name: "{name}") '
            f"{{ {' '.join(fields)} }} }}"
        )
        proc = subprocess.run(
            ["gh", "api", "graphql", "-f", f"query={query}"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 and not (
            allow_missing and proc.stdout.strip().startswith("{")
        ):
            raise RuntimeError(f"GraphQL PR fetch failed: {proc.stderr.strip()}")
        payload = json.loads(proc.stdout)
        repo_data = (payload.get("data") or {}).get("repository") or {}
        for num in batch:
            pr = repo_data.get(f"pr{num}")
            if not pr or (allow_missing and pr.get("__typename") != "PullRequest"):
                continue
            body = (pr.get("body") or "").replace("\r\n", "\n")
            labels = [n["name"] for n in (pr.get("labels") or {}).get("nodes", [])]
            uf = extract_template_section(
                body, r"###\s+Does this PR introduce[^\n]*user-facing change\??"
            )
            tested = extract_template_section(
                body, r"###\s+How was this patch tested\??"
            )
            records.append(
                {
                    "number": pr["number"],
                    "title": pr["title"],
                    "url": pr["url"],
                    "mergedAt": pr.get("mergedAt"),
                    "author": (pr.get("author") or {}).get("login", "unknown"),
                    "labels": labels,
                    "category": classify_pr(pr["title"], labels),
                    "user_facing": uf,
                    "tested": tested,
                    "body": body,
                }
            )
    return records


def load_manifest(
    repo: str,
    to_tag: str,
    manifest_arg: Path | None,
    output_dir: Path,
    *,
    offline: bool,
) -> dict[str, Any] | None:
    target = output_dir / "release-manifest.json"
    if manifest_arg is not None:
        shutil.copyfile(manifest_arg, target)
        return json.loads(target.read_text(encoding="utf-8"))
    if offline:
        return None
    proc = subprocess.run(
        [
            "gh",
            "release",
            "download",
            to_tag,
            "--repo",
            repo,
            "--pattern",
            "release-manifest.json",
            "--dir",
            str(output_dir),
            "--clobber",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not target.exists():
        print(
            f"[warn] Could not download release-manifest.json for {to_tag}: "
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def render_summary(context: dict[str, Any]) -> str:
    lines: list[str] = []
    from_tag = context["from_tag"]
    to_tag = context["to_tag"]
    lines.append(f"# Release Evidence Summary: {from_tag} -> {to_tag}")
    lines.append("")

    # 1. L0 Pins & Manifest
    lines.append("## 1. L0 Version & Build Facts")
    lines.append(
        f"- **SAIL tag commits:** `{from_tag}` (`{context['git']['from_commit'][:12]}`) -> `{to_tag}` (`{context['git']['to_commit']}`)"
    )
    lines.append(
        f"- **Upstream vLLM pin:** `{context['git']['upstream_pin_from']}` ({context['git']['upstream_tag_from']}) -> "
        f"`{context['git']['upstream_pin_to']}` ({context['git']['upstream_tag_to']})"
    )
    manifest = context.get("manifest")
    if manifest:
        cfg = manifest.get("configuration", {})
        lines.append(
            "- **Build matrix (`release-manifest.json`):** "
            f"OS=`{cfg.get('os_version')}`, Python=`{cfg.get('python_version')}`, "
            f"Runtime=`{cfg.get('runtime_version')}`, Torch=`{cfg.get('torch_version')}`, "
            f"SDK=`{cfg.get('sdk_version')}`"
        )
        for pkg, info in sorted((manifest.get("wheels") or {}).items()):
            lines.append(
                f"- **Wheel `{pkg}`:** `{info.get('file')}` (`sha256:{info.get('sha256')}`)"
            )
    else:
        lines.append(
            "- **Build matrix:** `[MISSING: release-manifest.json not available]`"
        )
    lines.append("")

    # 2. Env var diff
    lines.append("## 2. Runtime Environment Variable Changes (`vllm_sail/envs.py`)")
    env_diff = context["envs_diff"]
    if env_diff["changed"]:
        lines.append("### Default Value Changed (HIGH PRIORITY FOR UPGRADE ACTIONS)")
        for name, pair in env_diff["changed"].items():
            lines.append(f"- `{name}`: `{pair['old']}` -> `{pair['new']}`")
    if env_diff["removed"]:
        lines.append("### Removed Variables")
        for name, val in env_diff["removed"].items():
            lines.append(f"- `{name}` (was `{val}`)")
    if env_diff["added"]:
        lines.append("### Added Variables")
        for name, val in env_diff["added"].items():
            lines.append(f"- `{name}` (default: `{val}`)")
    if not any(env_diff.values()):
        lines.append("- None.")
    lines.append("")

    # 3. Requirements diff
    lines.append("## 3. Runtime Requirements Changes (`requirements/ppu.txt`)")
    req_diff = context["requirements_diff"]
    for item in req_diff["added"]:
        lines.append(f"- **Added:** `{item}`")
    for item in req_diff["removed"]:
        lines.append(f"- **Removed:** `{item}`")
    if not req_diff["added"] and not req_diff["removed"]:
        lines.append("- None.")
    lines.append("")

    # 4. PR overview
    prs = context.get("prs", [])
    lines.append(f"## 4. Pull Requests ({len(prs)} total)")
    if prs:
        cat_counts = Counter(p["category"] for p in prs)
        lines.append(
            "- **Category breakdown:** "
            + ", ".join(f"`{k}`={v}" for k, v in cat_counts.most_common())
        )
        label_counts = Counter(lbl for p in prs for lbl in p["labels"])
        if label_counts:
            lines.append(
                "- **GitHub labels:** "
                + ", ".join(f"`{k}`={v}" for k, v in label_counts.most_common())
            )
        uf_count = sum(1 for p in prs if p["user_facing"])
        lines.append(f"- **Template `user-facing` filled:** {uf_count}/{len(prs)}")
        lines.append("")
        for category in (
            "breaking",
            "model",
            "feature",
            "perf",
            "bugfix",
            "backport",
            "refactor",
            "build",
            "doc",
            "ci",
            "other",
        ):
            bucket = [p for p in prs if p["category"] == category]
            if not bucket:
                continue
            lines.append(f"### {category.upper()} ({len(bucket)})")
            for pr in bucket:
                lbl_str = f" [{', '.join(pr['labels'])}]" if pr["labels"] else ""
                lines.append(
                    f"- #{pr['number']} (@{pr['author']}){lbl_str}: {pr['title']}"
                )
                if pr["user_facing"]:
                    snippet = " ".join(pr["user_facing"].split())[:260]
                    lines.append(f"  - *User-facing:* {snippet}")
            lines.append("")

    origin_prs = context.get("referenced_origin_prs", [])
    if origin_prs:
        lines.append(f"## 5. Referenced Origin PRs from Backports ({len(origin_prs)})")
        for pr in origin_prs:
            lines.append(f"- #{pr['number']} (@{pr['author']}): {pr['title']}")
            if pr["user_facing"]:
                snippet = " ".join(pr["user_facing"].split())[:220]
                lines.append(f"  - *User-facing:* {snippet}")
        lines.append("")

    # 6. Manual inputs
    manual_text = context.get("manual_inputs")
    if manual_text:
        lines.append("## 6. Manual Internal Verification Inputs (810E / Performance)")
        lines.append(manual_text.strip())
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-tag", required=True, help="Baseline release tag (e.g. v0.31.0)"
    )
    parser.add_argument(
        "--to-tag", required=True, help="Target release tag (e.g. v0.33.0)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory outside the repository",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository in owner/name form (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional local path to release-manifest.json",
    )
    parser.add_argument(
        "--manual-inputs",
        type=Path,
        default=None,
        help="Optional Markdown/text file with manual 810E and performance test results",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip GitHub API calls and collect local git evidence only",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(run_cmd(["git", "rev-parse", "--show-toplevel"]))
    output_dir: Path = args.output_dir.resolve()
    if output_dir.is_relative_to(repo_root.resolve()):
        print(
            "[error] --output-dir must be outside the git repository.",
            file=sys.stderr,
        )
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    from_commit = run_cmd(
        ["git", "rev-parse", f"{args.from_tag}^{{commit}}"], cwd=repo_root
    )
    to_commit = run_cmd(
        ["git", "rev-parse", f"{args.to_tag}^{{commit}}"], cwd=repo_root
    )
    git_log_lines = run_cmd(
        ["git", "log", "--oneline", f"{args.from_tag}..{args.to_tag}"], cwd=repo_root
    ).splitlines()

    old_envs = try_git_show(args.from_tag, "vllm_sail/envs.py", cwd=repo_root)
    new_envs = try_git_show(args.to_tag, "vllm_sail/envs.py", cwd=repo_root)
    old_reqs = try_git_show(args.from_tag, "requirements/ppu.txt", cwd=repo_root)
    new_reqs = try_git_show(args.to_tag, "requirements/ppu.txt", cwd=repo_root)

    watched_changed = run_cmd(
        [
            "git",
            "diff",
            "--name-status",
            f"{args.from_tag}..{args.to_tag}",
            "--",
            *WATCHED_FILES,
        ],
        cwd=repo_root,
    ).splitlines()

    manifest = load_manifest(
        args.repo, args.to_tag, args.manifest, output_dir, offline=args.offline
    )

    generate_notes_body = ""
    prs: list[dict[str, Any]] = []
    origin_prs: list[dict[str, Any]] = []
    if not args.offline:
        gen_raw = run_cmd(
            [
                "gh",
                "api",
                f"repos/{args.repo}/releases/generate-notes",
                "-X",
                "POST",
                "-f",
                f"tag_name={args.to_tag}",
                "-f",
                f"previous_tag_name={args.from_tag}",
            ]
        )
        gen_data = json.loads(gen_raw)
        generate_notes_body = gen_data.get("body", "")
        (output_dir / "generate_notes.md").write_text(
            generate_notes_body.rstrip() + "\n", encoding="utf-8"
        )

        pr_nums = sorted(
            {int(m) for m in re.findall(r"/pull/(\d+)", generate_notes_body)}
        )
        prs = fetch_prs_graphql(args.repo, pr_nums)

        known = {p["number"] for p in prs}
        referenced: set[int] = set()
        for pr in prs:
            for ref_num in extract_referenced_prs(pr, args.repo):
                if ref_num not in known:
                    referenced.add(ref_num)
        if referenced:
            origin_nums = sorted(referenced)[:MAX_ORIGIN_PRS]
            origin_prs = fetch_prs_graphql(args.repo, origin_nums, allow_missing=True)

    manual_inputs_text: str | None = None
    if args.manual_inputs is not None:
        manual_inputs_text = args.manual_inputs.read_text(encoding="utf-8")
        (output_dir / "manual_inputs.md").write_text(
            manual_inputs_text, encoding="utf-8"
        )

    context: dict[str, Any] = {
        "repo": args.repo,
        "from_tag": args.from_tag,
        "to_tag": args.to_tag,
        "git": {
            "from_commit": from_commit,
            "to_commit": to_commit,
            "commit_count": len(git_log_lines),
            "commits": git_log_lines,
            "upstream_pin_from": (
                try_git_show(
                    args.from_tag, ".github/vllm-main-verified.commit", cwd=repo_root
                )
                or ""
            ).strip(),
            "upstream_pin_to": (
                try_git_show(
                    args.to_tag, ".github/vllm-main-verified.commit", cwd=repo_root
                )
                or ""
            ).strip(),
            "upstream_tag_from": (
                try_git_show(
                    args.from_tag, ".github/vllm-release-tag.commit", cwd=repo_root
                )
                or ""
            ).strip(),
            "upstream_tag_to": (
                try_git_show(
                    args.to_tag, ".github/vllm-release-tag.commit", cwd=repo_root
                )
                or ""
            ).strip(),
            "watched_changed": watched_changed,
        },
        "envs_diff": diff_envs(old_envs, new_envs),
        "requirements_diff": diff_requirements(old_reqs, new_reqs),
        "manifest": manifest,
        "generate_notes_body": generate_notes_body,
        "prs": prs,
        "referenced_origin_prs": origin_prs,
        "manual_inputs": manual_inputs_text,
    }

    (output_dir / "context.json").write_text(
        json.dumps(context, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = render_summary(context)
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"Wrote evidence bundle to {output_dir}")
    print(
        f"Commits: {len(git_log_lines)} | PRs: {len(prs)} | "
        f"Backport origins: {len(origin_prs)} | "
        f"Env added/changed/removed: {len(context['envs_diff']['added'])}/"
        f"{len(context['envs_diff']['changed'])}/{len(context['envs_diff']['removed'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
