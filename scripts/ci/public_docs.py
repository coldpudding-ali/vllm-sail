# SPDX-License-Identifier: Apache-2.0
"""Render, preview, and stage the two generated public references."""

from __future__ import annotations

import argparse
import difflib
import html
import itertools
import posixpath
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from scripts.ci import ppu_recipe
from tools import render_env_docs

ROOT = ppu_recipe.REPO_ROOT
REPO_URL = "https://github.com/vllm-project/vllm-sail"
MATRIX_PAGE = "PPU-Recipe-CI-Matrix.md"
ENVS_PAGE = "Runtime-Environment-Variables.md"
PAGES = {
    MATRIX_PAGE: Path("tests/ppu/README.md"),
    ENVS_PAGE: Path("docs/user_guide/environment_variables.md"),
}
MARKER = "<!-- Managed by vLLM SAIL public docs CI. -->"
LINK = re.compile(r"\]\((?P<url>[^()\s]+)\)")
SOURCE_LINE = re.compile(
    r"^Generated from \[reviewed source `[a-f0-9]{12}`\]"
    rf"\({re.escape(REPO_URL)}/commit/([a-f0-9]{{40}})\)\.$",
    re.M,
)


def _public(text: str) -> str:
    ppu_recipe.redact_and_verify_public_payload(text)
    return text


def render_pages() -> dict[str, str]:
    with ppu_recipe._clean_diff_env():
        matrix = ppu_recipe.render_ci_matrix_markdown()
    return {
        MATRIX_PAGE: _public(matrix),
        ENVS_PAGE: _public(render_env_docs.render()),
    }


def wiki_page(text: str, entry: Path, sha: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("Expected a full source commit SHA")
    blob = f"{REPO_URL}/blob/{sha}"

    def rewrite(match: re.Match[str]) -> str:
        url = urlsplit(match["url"])
        if url.scheme or url.netloc or not url.path:
            return match[0]
        path = posixpath.normpath(
            posixpath.join(entry.parent.as_posix(), unquote(url.path))
        )
        if path.startswith(("/", "../")) or not (ROOT / path).is_file():
            raise ValueError(f"Invalid generated source link in {entry}")
        fragment = "#" + url.fragment if url.fragment else ""
        query = "?" + url.query if url.query else ""
        return f"]({blob}/{quote(path)}{query}{fragment})"

    body = LINK.sub(rewrite, text)
    intro = f"Generated from [reviewed source `{sha[:12]}`]({REPO_URL}/commit/{sha})."
    return _public(f"{MARKER}\n\n{intro}\n\n{body}")


def stage_wiki(directory: Path, pages: dict[str, str], sha: str) -> None:
    rendered = {
        name: wiki_page(pages[name], entry, sha) for name, entry in PAGES.items()
    }
    unchanged = []
    for name, entry in PAGES.items():
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Wiki page already exists outside automation: {name}")
        if not path.exists():
            continue
        prior = path.read_text(encoding="utf-8")
        if not prior.startswith(MARKER + "\n"):
            raise ValueError(f"Wiki page already exists outside automation: {name}")
        source = SOURCE_LINE.search(prior)
        if source and prior == wiki_page(pages[name], entry, source[1]):
            unchanged.append(name)
    if len(unchanged) == len(PAGES):
        return
    for name, text in rendered.items():
        (directory / name).write_text(text, encoding="utf-8")


def _preview(lines: Iterator[str]) -> str:
    # Bound both row count and row length, including after HTML escaping.
    selected = list(itertools.islice(lines, 81))
    excerpt = "\n".join(
        line[:300] + (" …" if len(line) > 300 else "") for line in selected[:80]
    )
    suffix = "\n…" if len(selected) > 80 else ""
    return f"<pre>{html.escape(excerpt)}{suffix}</pre>\n\n"


def summarize(directory: Path, base: Path) -> str:
    sections = [
        "### Generated references\n\n"
        "Full Markdown and resolved command diff are in the **public-docs** artifact.\n\n"
    ]
    for name in PAGES:
        current = _public((directory / name).read_text(encoding="utf-8"))
        prior = base / name
        old = _public(prior.read_text(encoding="utf-8")) if prior.is_file() else ""
        sections.append(f"#### {name.removesuffix('.md').replace('-', ' ')}\n\n")
        if current == old:
            sections.append("Generated Markdown matches the PR base.\n\n")
        else:
            sections.append(
                _preview(
                    difflib.unified_diff(
                        old.splitlines(),
                        current.splitlines(),
                        fromfile="base",
                        tofile="proposed",
                        lineterm="",
                    )
                )
            )
    resolved = _public(
        (directory / "resolved-command-diff.md").read_text(encoding="utf-8")
    )
    if len(resolved.encode("utf-8")) <= 48_000:
        sections.append(resolved)
    else:
        sections.append("### Resolved Command Diff (excerpt)\n\n")
        sections.append(_preview(iter(resolved.splitlines())))
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("render", "summary", "stage-wiki"):
        action = sub.add_parser(command)
        action.add_argument("directory", type=Path)
        if command == "summary":
            action.add_argument("--base", type=Path, required=True)
        if command == "stage-wiki":
            action.add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.command == "summary":
        print(summarize(args.directory, args.base), end="")
    elif args.command == "stage-wiki":
        stage_wiki(args.directory, render_pages(), args.sha)
    else:
        pages = render_pages()
        args.directory.mkdir(parents=True, exist_ok=True)
        for name, text in pages.items():
            (args.directory / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
