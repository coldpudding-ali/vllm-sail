#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare live SAIL patch targets across two exact upstream Git revisions."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PIN_PATH = ".github/vllm-main-verified.commit"
ADDITIVE = "additive"
MISSING = "missing"
sys.path.append(str(ROOT))

from tests.support.upstream import (  # noqa: E402
    BLOCK_NODES,
    DEF_NODES,
    _names_in_body,
    imported_module_name,
    module_file,
    resolve_symbol,
)
from tools._common import PatchEnvironmentError, load_patch_records  # noqa: E402


def opaque_target_id(target: str) -> str:
    """Return a deterministic, public-safe opaque identifier for a patch target."""
    return f"t_{hashlib.sha256(target.encode('utf-8')).hexdigest()[:24]}"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


def _commit(repo: Path, sha: str, label: str, *, fetch_missing: bool) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"{label} must be a full vLLM commit SHA")
    try:
        actual = _git(repo, "rev-parse", "--verify", f"{sha}^{{commit}}")
    except subprocess.CalledProcessError as exc:
        if not fetch_missing:
            raise ValueError(
                f"{label} {sha} is unavailable in the vLLM repository"
            ) from exc
        _git(repo, "fetch", "--quiet", "--no-tags", "--depth=1", "origin", sha)
        actual = _git(repo, "rev-parse", "--verify", f"{sha}^{{commit}}")
    if actual != sha:
        raise ValueError(f"{label} {sha} is not the expected vLLM commit")
    return actual


def _extract_sources(repo: Path, sha: str, destination: Path) -> None:
    # Only regular Python blobs are needed. Avoid following Git symlinks or
    # reading local working-tree edits when materializing either revision.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), "archive", sha, "vllm"],
            stdout=archive,
            stderr=subprocess.PIPE,
            check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tree:
            for entry in tree:
                path = Path(entry.name)
                if not entry.isfile() or path.suffix != ".py":
                    continue
                if path.parts[0] != "vllm" or ".." in path.parts:
                    raise ValueError("unexpected path in vLLM source archive")
                output = destination / path
                output.parent.mkdir(parents=True, exist_ok=True)
                with tree.extractfile(entry) as source:
                    output.write_bytes(source.read())
    if not (destination / "vllm" / "__init__.py").is_file():
        raise ValueError(f"vLLM package source is unavailable at {sha}")


@lru_cache(maxsize=256)
def _source_file(file: Path) -> tuple[list[str], ast.Module]:
    text = file.read_text(encoding="utf-8")
    return text.splitlines(keepends=True), ast.parse(text, filename=str(file))


def _definition_variants(
    body: list[ast.stmt], path: tuple[str, ...]
) -> list[tuple[ast.AST, tuple[str, ...], str]]:
    """Keep bindings and their guards in lexical order before following imports."""
    variants = []
    for node in body:
        if isinstance(node, DEF_NODES) and node.name == path[0]:
            if len(path) == 1:
                variants.append((node, path, ""))
            elif isinstance(node, ast.ClassDef):
                variants.extend(_definition_variants(node.body, path[1:]))
        elif (
            isinstance(node, ast.Import | ast.ImportFrom)
            or (len(path) == 1 and isinstance(node, ast.Assign | ast.AnnAssign))
        ) and path[0] in _names_in_body([node]):
            variants.append((node, path, ""))
        elif isinstance(node, BLOCK_NODES):
            guard = type(node).__name__
            if isinstance(node, ast.If):
                guard = ast.dump(node.test)
            elif isinstance(node, ast.ExceptHandler) and node.type:
                guard += ast.dump(node.type)
            for field in ("body", "orelse", "handlers", "finalbody"):
                variants.extend(
                    (definition, local_path, f"{guard}:{field}\n{context}")
                    for definition, local_path, context in _definition_variants(
                        getattr(node, field, []), path
                    )
                )
    return variants


def _definition_text(node: ast.AST, lines: list[str]) -> str:
    first_line = min(
        [
            node.lineno,
            *(decorator.lineno for decorator in getattr(node, "decorator_list", ())),
        ]
    )
    return "".join(lines[first_line - 1 : node.end_lineno])


def _body(
    root: Path,
    target: str,
    *,
    seen: frozenset[str] = frozenset(),
    require_attribute: bool = False,
) -> str | None:
    if target in seen:
        raise ValueError(f"cyclic upstream alias for {target}")
    file, attributes = module_file(root, target, require_attribute=require_attribute)
    if file is None or not attributes:
        return None
    lines, tree = _source_file(file)
    path = tuple(attributes)
    variants = _definition_variants(tree.body, path)
    if not variants:
        # Inherited and generated dataclass methods have no lexical binding here.
        resolved = resolve_symbol(root, target, require_attribute=require_attribute)
        if resolved.node is None:
            return None
        file, path = resolved.file, resolved.symbol_path
        lines, tree = _source_file(file)
        variants = _definition_variants(tree.body, path) or [(resolved.node, path, "")]
    seen = seen | {target}
    body = ""
    has_source = False
    opaque_import = False
    for binding, local_path, context in variants:
        body += context + _definition_text(binding, lines)
        if isinstance(binding, ast.Import):
            opaque_import = True
            continue
        if isinstance(binding, ast.ImportFrom):
            module = imported_module_name(root, file, binding)
            name = next(
                alias.name
                for alias in binding.names
                if (alias.asname or alias.name) == local_path[0]
            )
            imported = ".".join((module, name, *local_path[1:]))
            provider = _body(root, imported, seen=seen, require_attribute=True)
            if provider is None:
                # FlashMLA's optional submodule may be absent from the archive.
                # Keep the import guard and continue to its local fallback.
                opaque_import |= not module.startswith("vllm.")
                continue
            body += provider
        has_source = True
        # Follow the provider in every branch, including local fallback stubs.
        if isinstance(binding, ast.Assign | ast.AnnAssign) and isinstance(
            binding.value, ast.Name
        ):
            parts = file.relative_to(root).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            provider = _body(root, f"{module}.{binding.value.id}", seen=seen)
            if provider is None:
                raise ValueError(f"unresolved upstream assignment for {target}")
            body += provider
    if not has_source:
        if opaque_import:
            raise ValueError(f"upstream provider source is unavailable for {target}")
        return None
    return f"{file.relative_to(root)}:{'.'.join(path)}\n{body}"


def _fingerprints(
    records: list[Any], reference: Path, candidate: Path
) -> tuple[dict[str, str], dict[str, str]]:
    baseline, current = {}, {}
    for record in records:
        if record.conditional_rebind:
            continue
        target = record.target
        before = _body(reference, target)
        after = _body(candidate, target)
        if before is None and after is None:
            if not record.was_missing:
                raise ValueError(f"upstream source could not be resolved for {target}")
            owner = target.rsplit(".", 1)[0]
            for root in (reference, candidate):
                file, attributes = module_file(root, owner)
                if file is None or (attributes and _body(root, owner) is None):
                    raise ValueError(
                        f"upstream additive owner could not be resolved for {target}"
                    )
            baseline[target] = current[target] = ADDITIVE
            continue
        # A removed symbol is a deterministic change. A target that has no
        # source on either side needs an explicit additive registry record.
        baseline[target] = (
            MISSING if before is None else hashlib.sha256(before.encode()).hexdigest()
        )
        current[target] = (
            MISSING if after is None else hashlib.sha256(after.encode()).hexdigest()
        )
    if not current:
        raise ValueError("no SAIL patch targets available for source comparison")
    return baseline, current


def _read_mapping_file(path: Path, label: str) -> dict[str, str] | None:
    return _read_previous(path, label)[0]


def _read_previous(path: Path, label: str) -> tuple[dict[str, str] | None, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{label} is missing: {path}") from exc
    green = None
    if isinstance(data, dict):
        for envelope_key in ("opaque_fingerprints", "patch_fingerprints"):
            if isinstance(data.get(envelope_key), dict):
                if envelope_key == "patch_fingerprints":
                    green = _accepted_cpu_revision(data)
                data = data[envelope_key]
                break
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in data.items()
    ):
        raise ValueError(f"{label} must map target strings to hashes")
    return (data or None), green


def _accepted_cpu_revision(cursor: dict[str, Any]) -> str | None:
    """Find the cursor's recorded successful CPU revision, excluding failures."""
    green = cursor.get("last_cpu_green_sha")
    if not isinstance(green, str) or not re.fullmatch(r"[0-9a-f]{40}", green):
        return None
    # RC qualification can revoke a pass without changing probe history.
    failed = cursor.get("shared_cpu_failed_shas", [])
    if not isinstance(failed, list) or any(
        not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha)
        for sha in failed
    ):
        return None
    if green in failed:
        return None
    checked = cursor.get("last_cpu_checked_sha")
    status = cursor.get("last_cpu_status")
    if checked == green and status in ("fail", "infra_error"):
        return None
    history = cursor.get("probe_history")
    records = [cursor.get("last_probe_record")]
    if isinstance(history, list):
        records.extend(history)
    # History is newest first. A revocation takes precedence over an older pass.
    for record in records:
        if isinstance(record, dict) and record.get("upstream_sha") == green:
            return green if record.get("cpu_status") == "pass" else None
    return green if checked == green and status == "pass" else None


def _previous_hash(previous: dict[str, str], target: str) -> str | None:
    # An opaque entry can have been refreshed while an old named entry survives
    # a merge. Always use the refreshed form when both are present.
    return previous.get(opaque_target_id(target), previous.get(target))


def _legacy_source_hash(root: Path, target: str) -> str | None:
    """Reconstruct a legacy inspect hash only for an unambiguous direct body."""
    file, attributes = module_file(root, target)
    if file is None or not attributes:
        return None
    lines, tree = _source_file(file)
    scope = tree.body
    for attribute in attributes:
        bindings = [
            (stmt, binding)
            for stmt in scope
            if (binding := _names_in_body([stmt]).get(attribute)) is not None
        ]
        if len(bindings) != 1:
            return None
        statement, definition = bindings[0]
        if statement is not definition or not isinstance(definition, DEF_NODES):
            return None
        scope = definition.body
    return hashlib.sha256(_definition_text(definition, lines).encode()).hexdigest()


def _migrate_legacy(
    previous: dict[str, str],
    baseline: dict[str, str],
    current: dict[str, str],
    candidate_root: Path,
    accepted_source: Callable[[], Path],
) -> dict[str, str]:
    eligible = [
        target
        for target, fingerprint in current.items()
        if fingerprint not in (MISSING, ADDITIVE)
        and baseline[target] not in (MISSING, fingerprint)
        and (prior := _previous_hash(previous, target)) is not None
        and prior != fingerprint
        and _legacy_source_hash(candidate_root, target) == prior
    ]
    if not eligible:
        return previous
    try:
        accepted_root = accepted_source()
    except (subprocess.CalledProcessError, OSError, ValueError, tarfile.TarError):
        print(
            "WARNING: Accepted CPU source unavailable for legacy cursor migration.",
            file=sys.stderr,
        )
        return previous

    migrated = previous.copy()
    for target in eligible:
        try:
            source = _body(accepted_root, target)
            legacy = _legacy_source_hash(accepted_root, target)
        except (OSError, ValueError, SyntaxError):
            continue
        # Old maps could retain entries from older probes. Require the stored
        # hash to describe this exact target at the successful revision as well.
        if (
            source is not None
            and legacy == _previous_hash(previous, target)
            and hashlib.sha256(source.encode()).hexdigest() == current[target]
        ):
            migrated[opaque_target_id(target)] = current[target]
    return migrated


def _describe(record: Any) -> str:
    return f"reason={record.reason}; remove when={record.remove_when}"


def _read_acceptance(path: Path, verified: str) -> dict[str, str]:
    """Only exact, reviewed body fingerprints for this verified pin apply."""

    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate field in patch drift acceptance")
        return fields

    entries = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields
    )
    if not isinstance(entries, list):
        raise ValueError("patch drift acceptance must be a list")
    accepted = {}
    seen = set()
    for index, entry in enumerate(entries):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"verified_commit", "target", "fingerprint", "reason"}
            or not all(isinstance(v, str) and v.strip() for v in entry.values())
            or not re.fullmatch(r"[0-9a-f]{40}", entry["verified_commit"])
            or not re.fullmatch(r"vllm(?:\.[A-Za-z_]\w*)+", entry["target"])
            or not re.fullmatch(r"[0-9a-f]{64}", entry["fingerprint"])
        ):
            raise ValueError(f"invalid patch drift acceptance entry {index}")
        key = (entry["verified_commit"], entry["target"])
        if key in seen:
            raise ValueError(f"duplicate patch drift acceptance entry {index}")
        seen.add(key)
        if entry["verified_commit"] == verified:
            accepted[entry["target"]] = entry["fingerprint"]
    return accepted


def evaluate_drift(
    current: dict[str, str],
    baseline: dict[str, str],
    previous: dict[str, str] | None = None,
    *,
    accepted: dict[str, str] | None = None,
) -> dict[str, Any]:
    added = sorted(target for target, value in baseline.items() if value == MISSING)
    removed = sorted(target for target, value in current.items() if value == MISSING)
    drifted = sorted(
        target
        for target in current.keys() & baseline.keys()
        if current[target] != baseline[target]
        and target not in added
        and target not in removed
    )
    reviewed = set()
    incremental_drifted = []
    known_soft_drifted = []
    for target in drifted:
        if accepted and accepted.get(target) == current[target]:
            reviewed.add(target)
        elif (
            previous
            and not (accepted and target in accepted)
            and _previous_hash(previous, target) == current[target]
        ):
            known_soft_drifted.append(target)
        else:
            incremental_drifted.append(target)
    if not (added or removed or drifted):
        status = "clean"
    elif added or removed or incremental_drifted:
        status = "incremental_drift"
    elif known_soft_drifted:
        status = "known_soft_drift"
    else:
        status = "reviewed_drift"
    # A policy exception must not become a permanent cursor allowance after
    # revocation or a pin change. Keep the full inventory in the local report.
    opaque = dict(
        sorted(
            (opaque_target_id(k), v)
            for k, v in current.items()
            if v != MISSING and k not in reviewed
        )
    )
    return {
        "status": status,
        "targets_count": len(current),
        "added": added,
        "removed": removed,
        "drifted": drifted,
        "incremental_drifted": incremental_drifted,
        "known_soft_drifted": known_soft_drifted,
        "reviewed_drifted": sorted(reviewed),
        "fingerprints": current,
        "opaque_fingerprints": opaque,
    }


def compare(
    records: list[Any],
    baseline: dict[str, str],
    current: dict[str, str],
    *,
    previous: dict[str, str] | None = None,
    allow_known_soft_drift: bool = False,
    accepted: dict[str, str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    report = evaluate_drift(current, baseline, previous=previous, accepted=accepted)
    by_target = {record.target: record for record in records}
    added = report["added"]
    removed = report["removed"]
    drifted = report["drifted"]

    if not (added or removed or drifted):
        print(
            f"OK: {report['targets_count']} patch targets match the verified vLLM source"
        )
        return False, report

    for target in report["reviewed_drifted"]:
        print(f"REVIEWED {target}")
    if report["status"] == "reviewed_drift":
        return False, report
    if (
        allow_known_soft_drift
        and previous is not None
        and report["status"] == "known_soft_drift"
    ):
        print(
            f"KNOWN_SOFT_DRIFT: {len(report['known_soft_drifted'])} target(s) "
            "unchanged from accepted CPU fingerprints:"
        )
        for target in report["known_soft_drifted"]:
            print(f"SOFT    {target}")
        return False, report

    print("Patch drift detected. Review each target against the pinned upstream:")
    for target in added:
        print(f"ADDED   {target}")
        print(f"        {_describe(by_target[target])}")
    for target in removed:
        print(f"REMOVED {target}")
        print(f"        {_describe(by_target[target])}")
    for target in drifted:
        if target in report["reviewed_drifted"]:
            continue
        prefix = (
            "SOFT   "
            if previous is not None and target in report["known_soft_drifted"]
            else "DRIFTED"
        )
        print(f"{prefix} {target} sha256={current[target]}")
        print(f"        {_describe(by_target[target])}")
    return True, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-src", type=Path, required=True, help="vLLM Git repository"
    )
    parser.add_argument(
        "--candidate-commit", required=True, help="full commit of the installed vLLM"
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--verified-commit", help="full upstream commit from a trusted SAIL pin"
    )
    reference.add_argument(
        "--reference-sail-ref",
        help="SAIL ref to read the pin from (default: refs/remotes/origin/main)",
    )
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="fetch missing exact commits from the vLLM origin",
    )
    parser.add_argument(
        "--acceptance-file",
        type=Path,
        help="reviewed, pin-scoped body changes from trusted SAIL main",
    )
    parser.add_argument(
        "--previous-baseline",
        type=Path,
        default=None,
        help="accepted CPU cursor or previous revision-source fingerprints JSON",
    )
    parser.add_argument(
        "--allow-known-soft-drift",
        action="store_true",
        help="exit 0 when drift matches --previous-baseline with no new/removed targets",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="write structured drift evaluation JSON to this file",
    )
    args = parser.parse_args(argv)
    try:
        verified = args.verified_commit or _git(
            ROOT,
            "show",
            f"{args.reference_sail_ref or 'refs/remotes/origin/main'}:{PIN_PATH}",
        )
        candidate = _commit(
            args.vllm_src,
            args.candidate_commit,
            "candidate",
            fetch_missing=args.fetch_missing,
        )
        verified = _commit(
            args.vllm_src,
            verified,
            "verified reference",
            fetch_missing=args.fetch_missing,
        )
        accepted = (
            _read_acceptance(args.acceptance_file, verified)
            if args.acceptance_file
            else {}
        )
        _verify_installed_candidate(candidate)
        records = load_patch_records("patch drift checking")
        previous, green = (
            _read_previous(args.previous_baseline, "--previous-baseline")
            if args.previous_baseline is not None
            else (None, None)
        )
        with tempfile.TemporaryDirectory(prefix="sail-drift-") as tmp:
            reference_root = Path(tmp) / "reference"
            candidate_root = (
                reference_root if candidate == verified else Path(tmp) / "candidate"
            )
            _extract_sources(args.vllm_src, verified, reference_root)
            if candidate != verified:
                _extract_sources(args.vllm_src, candidate, candidate_root)
            baseline, current = _fingerprints(records, reference_root, candidate_root)
            if previous and green:

                def accepted_source() -> Path:
                    # Reuse an archive only after the cursor proves its SHA passed.
                    if green == candidate:
                        return candidate_root
                    if green == verified:
                        return reference_root
                    accepted = _commit(
                        args.vllm_src,
                        green,
                        "accepted CPU revision",
                        fetch_missing=args.fetch_missing,
                    )
                    accepted_root = Path(tmp) / "accepted"
                    _extract_sources(args.vllm_src, accepted, accepted_root)
                    return accepted_root

                previous = _migrate_legacy(
                    previous,
                    baseline,
                    current,
                    candidate_root,
                    accepted_source,
                )
        failed, report = compare(
            records,
            baseline,
            current,
            previous=previous,
            allow_known_soft_drift=args.allow_known_soft_drift,
            accepted=accepted,
        )
        report.update(verified_commit=verified, candidate_commit=candidate)
        print(f"Compared verified vLLM {verified} with candidate {candidate}")
        if args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        return 1 if failed else 0
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: Git source lookup failed: {exc.stderr}", file=sys.stderr)
        return 2
    except (
        PatchEnvironmentError,
        ValueError,
        OSError,
        SyntaxError,
        tarfile.TarError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _verify_installed_candidate(expected: str) -> None:
    try:
        from vllm_sail.compat import _installed_vllm_commit, installed_vllm_version

        actual = _installed_vllm_commit(installed_vllm_version())
    except (ImportError, OSError) as exc:
        raise PatchEnvironmentError(
            "cannot verify the installed vLLM candidate"
        ) from exc
    if actual != expected:
        raise ValueError(
            f"installed vLLM commit {actual or 'unknown'} does not match candidate {expected}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
